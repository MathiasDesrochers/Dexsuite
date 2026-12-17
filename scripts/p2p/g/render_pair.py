"""Lane G: two recorded Play rollouts (transfer_eval.py --record / isaac_lift_eval.py --record) drawn side by side by
Genesis' renderer, kinematically: the robot's joints, the block and the goal set from each recording, no physics stepped.
So both halves look the same and only what each sim's physics did differs.

  python -m scripts.p2p.g.render_pair --left g.npz --left-label "Genesis 0.4.3" --right i.npz --right-label "Isaac 5.1"
      --title "..." --out clip.mp4 [--every 4] [--still still.png]
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

GREEN, RED, WHITE, GREY = (60, 200, 60), (230, 70, 60), (255, 255, 255), (200, 200, 200)


def outcome(reason: str, lifted: bool, held: bool) -> tuple[str, tuple]:
    if reason == "fall":
        return ("lifted, then dropped off the table", RED) if lifted else ("knocked off the table", RED)
    if reason == "hand_far":
        return ("hand too far (ended)", RED)
    if lifted:
        return ("lifted, held to the end", GREEN) if held else ("lifted, then dropped on the table", GREY)
    return ("never lifted", GREY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--left-label", default="left")
    ap.add_argument("--right-label", default="right")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=4, help="draw every Nth control step (60 Hz): 2 = real time at 30 fps")
    ap.add_argument("--hold", type=int, default=24, help="frames to hold each episode's end")
    ap.add_argument("--res", type=int, nargs=2, default=(640, 480))
    ap.add_argument("--eye", type=float, nargs=3, default=(0.75, -0.75, 1.0))
    ap.add_argument("--lookat", type=float, nargs=3, default=(0.0, 0.1, 0.6))
    ap.add_argument("--fov", type=float, default=45.0)
    ap.add_argument("--episodes", type=int, default=0)
    ap.add_argument("--card", nargs="*", default=[], help="lines for the closing card (after the episodes)")
    ap.add_argument("--still", default="", help="write only the first frame to this png (camera check)")
    args = ap.parse_args()
    import cv2
    import genesis as gs
    import imageio

    gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu, logging_level="warning")
    from dexsuite.environments.p2p import _franka_leap as fl
    from dexsuite.environments.p2p.play import TABLE_SIZE

    recs = [np.load(p, allow_pickle=True) for p in (args.left, args.right)]
    K = min(len(r["frames"]) for r in recs)
    if args.episodes:
        K = min(K, args.episodes)
    sizes = [np.asarray(r["size"]) if "size" in r.files else None for r in recs]
    if sizes[1] is None:  # Isaac's recording has the normalized scales: the same pool when they equal Genesis'
        assert np.allclose(recs[0]["scale"][:K], recs[1]["scale"][:K], atol=1e-5), "the two sims' blocks differ"
        sizes[1] = sizes[0]

    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=1 / 120), show_viewer=False,
                     vis_options=gs.options.VisOptions(show_world_frame=False))
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(gs.morphs.Box(size=TABLE_SIZE, pos=(0.0, 0.0, 0.38), fixed=True),
                     surface=gs.surfaces.Default(color=(0.55, 0.55, 0.6)))
    robot = fl.add_franka_leap(scene, 1, fl.BASE_POS, fl.BASE_QUAT)
    far = (0.0, 0.0, -5.0)
    blocks, ghosts = [], []
    for s in range(2):
        for k in range(K):
            sz = tuple(float(v) for v in sizes[s][k])
            blocks.append(scene.add_entity(gs.morphs.Box(size=sz, pos=far, collision=False),
                                           material=gs.materials.Rigid(gravity_compensation=1.0),
                                           surface=gs.surfaces.Default(color=(0.55, 0.27, 0.07))))
            ghosts.append(scene.add_entity(gs.morphs.Box(size=sz, pos=far, collision=False),
                                           material=gs.materials.Rigid(gravity_compensation=1.0),
                                           surface=gs.surfaces.Default(color=(0.1, 0.8, 0.1), opacity=0.35)))
    cam = scene.add_camera(res=tuple(args.res), pos=tuple(args.eye), lookat=tuple(args.lookat), fov=args.fov, GUI=False)
    scene.build()
    r = fl.finish_franka_leap(robot)
    dev = gs.device

    def t(x):
        return torch.as_tensor(np.asarray(x, dtype=np.float32), device=dev)

    def draw(s, k, row):
        q = row[:23]
        r.arm.set_dofs_position(t(q[:7]), dofs_idx_local=r.arm_dofs, zero_velocity=True)
        r.hand.set_dofs_position(t(q[7:]), dofs_idx_local=r.hand_dofs, zero_velocity=True)
        b, g = blocks[s * K + k], ghosts[s * K + k]
        b.set_pos(t(row[23:26]), zero_velocity=True)
        b.set_quat(t(row[26:30]), zero_velocity=True)
        g.set_pos(t(row[30:33]), zero_velocity=True)
        g.set_quat(t(row[33:37]), zero_velocity=True)
        rgb = cam.render(rgb=True, force_render=True)[0]
        rgb = rgb[0] if getattr(rgb, "ndim", 3) == 4 else rgb
        img = np.ascontiguousarray(np.asarray(rgb.cpu() if torch.is_tensor(rgb) else rgb)[..., :3]).astype(np.uint8)
        b.set_pos(t(far), zero_velocity=True)
        g.set_pos(t(far), zero_velocity=True)
        return img

    def text(img, s, xy, color=WHITE, scale=0.6, thick=2):
        (w, h), b = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        x, y = xy
        x0, y0, x1, y1 = max(0, x - 4), max(0, y - h - 5), min(img.shape[1], x + w + 4), min(img.shape[0], y + b + 3)
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)
        cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

    labels = (args.left_label, args.right_label)
    tally = [{"lift": 0, "off": 0} for _ in range(2)]
    frames = []
    W, H = args.res
    for k in range(K):
        eps = [np.asarray(recs[s]["frames"][k], dtype=np.float64) for s in range(2)]
        # held at the end: the block still 7 cm or more above the table top (0.53 m)
        ends = [outcome(str(recs[s]["reason"][k]), bool(recs[s]["lifted"][k]), float(eps[s][-1][25]) > 0.60)
                for s in range(2)]
        n = max(len(e) for e in eps)
        idx = list(range(0, n, args.every)) + [n - 1] * args.hold
        for j, i in enumerate(idx):
            halves = []
            for s in range(2):
                e = eps[s]
                row = e[min(i, len(e) - 1)]
                img = draw(s, k, row)
                text(img, labels[s], (12, 30), WHITE, 0.75)
                text(img, f"episode {k + 1}/{K}   t = {min(i, len(e) - 1) / 60:4.1f} s", (12, 58), GREY, 0.55, 1)
                if row[37] > 0.5:
                    text(img, "has lifted", (W - 135, 30), GREEN, 0.7)
                if i >= len(e) - 1:
                    msg, col = ends[s]
                    text(img, msg, (12, H - 50), col, 0.7)
                tl = tally[s]
                if k: text(img, f"so far: lifted {tl['lift']}/{k}, off the table {tl['off']}/{k}", (12, H - 18), WHITE, 0.5, 1)
                halves.append(img)
            frame = np.concatenate([halves[0], np.full((H, 6, 3), 255, np.uint8), halves[1]], axis=1)
            if args.title:
                bar = np.zeros((40, frame.shape[1], 3), np.uint8)
                text(bar, args.title, (12, 27), WHITE, 0.62, 1)
                frame = np.concatenate([bar, frame], axis=0)
            frames.append(frame)
            if args.still:
                imageio.imwrite(args.still, frame)
                print("STILL", args.still)
                return
        for s in range(2):
            tally[s]["lift"] += int(bool(recs[s]["lifted"][k]))
            tally[s]["off"] += int(str(recs[s]["reason"][k]) == "fall")
    fh, fw = frames[-1].shape[:2]
    card = np.zeros((fh, fw, 3), np.uint8)
    lines = [f"These {K} episodes:"] + [f"  {labels[s]}: lifted {tally[s]['lift']}/{K}, knocked off the table {tally[s]['off']}/{K}"
                                         for s in range(2)] + [""] + list(args.card)
    for li, line in enumerate(lines):
        text(card, line, (24, 50 + 34 * li), WHITE, 0.62, 1)
    frames += [card] * 120
    imageio.mimwrite(args.out, frames, fps=30, codec="libx264", quality=8, macro_block_size=8)
    print(f"CLIP {args.out} frames={len(frames)} episodes={K} tally={tally}")


if __name__ == "__main__":
    main()
