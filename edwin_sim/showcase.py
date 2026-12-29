"""Showcase media of a scene: a clean still, then a captioned clip of scripted moves (mp4, and a small GIF).

    python -m edwin_sim.showcase --scene tictactoe --calls calls/show_tictactoe.jsonl \
        --out ~/edwin-coord/showcase/tictactoe --view corner --every 12

Writes in ``--out``: ``still.png`` (the scene as built, 1280 x 720), ``frames/still_###.png`` (candidate stills
every ``--still-every`` s of sim time, to pick a mid-move picture), ``top.png`` (straight down, after the moves),
``detail_start.png`` and ``detail.png`` (a close-up before and after the moves, with ``--detail``), ``action_<k>.png``
(move k's frame with the gripper lowest over its target),
``reach_top.png`` (straight down before the moves, each place coloured by the arms that reach it),
``clip.mp4`` (1280 x 720, H.264), ``clip.gif`` (small) and ``result.json`` (each call's ok, reason, placement
error, sim time). The moves are the same scripted ``do_move`` the LLMs will call: no LLM here.

A frame is rendered every ``--every`` physics steps (dt 0.01 s) and played at ``--fps``: speed = every x 0.01 x fps.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

VIEWS = {
    # (camera position, look-at point), metres, table centre at the origin, arm 1 at -y
    "corner": ((0.52, -0.60, 0.88), (0.0, 0.0, 0.03)),
    "corner_far": ((0.62, -0.70, 1.00), (0.0, 0.0, 0.05)),
    "corner_low": ((0.60, -0.62, 0.58), (0.0, 0.0, 0.08)),
    "side": ((0.0, -0.80, 0.70), (0.0, 0.0, 0.05)),
    "high": ((0.0, -0.36, 1.18), (0.0, -0.01, 0.0)),
    # far enough back that the captions hide no arm's camera
    "show": ((0.28, -0.58, 1.30), (0.0, 0.02, 0.14)),      # all four risers, the board between the arms
    "rack": ((0.46, -0.46, 1.22), (-0.01, 0.01, 0.14)),    # square to Connect Four's diagonal rack
    "tower": ((0.45, -0.55, 0.70), (0.0, 0.0, 0.10)),      # low, for the Jenga tower
    # close-ups for the detail stills
    "board_top": ((0.0, 0.0, 0.62), (0.0, 0.0, 0.0)),      # straight down on the board and the supply corners
    "rack_face": ((0.40, -0.40, 0.48), (0.0, 0.0, 0.06)),  # Connect Four's rack, face on
    "tower_close": ((0.30, -0.36, 0.30), (0.0, 0.0, 0.09)),
}

NAMES = {
    "shape": "Shape game (team build), 5x5 grid",
    "tictactoe": "Tic-tac-toe 2 vs 2, 3x3",
    "tictactoe4": "Tic-tac-toe 2 vs 2, 4x4",
    "connect4": "Connect Four, 7x6 rack",
    "jenga": "Jenga, 6 layers on a stand",
    "jenga_leaning": "Jenga, leaning variant",
}


def parse_view(v):
    if v in VIEWS:
        return VIEWS[v]
    n = [float(x) for x in v.split(",")]
    return tuple(n[:3]), tuple(n[3:6])


def set_view(cam, v):
    pos, look = parse_view(v)
    flat = abs(pos[0] - look[0]) + abs(pos[1] - look[1]) < 1e-6      # straight down: "up" is +y (arm 3's side)
    cam.set_pose(pos=pos, lookat=look, up=(0.0, 1.0, 0.0) if flat else (0.0, 0.0, 1.0))


def caption(img, lines_tl, line_bl=None, tr=None):
    import cv2

    out = img.copy()
    h, w = out.shape[:2]
    s = w / 1280.0
    font = cv2.FONT_HERSHEY_DUPLEX

    def band(x0, y0, x1, y1):
        roi = out[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]
        roi[:] = (roi * 0.35).astype(np.uint8)

    def text(x, y, t, scale, color=(255, 255, 255), th=1):
        cv2.putText(out, t, (x, y), font, scale * s, color, max(1, int(round(th * s))), cv2.LINE_AA)

    y = int(34 * s)
    if lines_tl:
        wmax = max(cv2.getTextSize(t, font, sc * s, 1)[0][0] for t, sc in lines_tl)
        band(0, 0, int(wmax + 28 * s), int((14 + 34 * len(lines_tl)) * s))
        for t, sc in lines_tl:
            text(int(14 * s), y, t, sc, th=1 if sc < 0.8 else 2)
            y += int(34 * s)
    if tr:
        tw = cv2.getTextSize(tr, font, 0.7 * s, 1)[0][0]
        band(int(w - tw - 28 * s), 0, w, int(46 * s))
        text(int(w - tw - 14 * s), int(32 * s), tr, 0.7)
    if line_bl:
        t, color = line_bl
        tw = cv2.getTextSize(t, font, 0.85 * s, 2)[0][0]
        band(0, int(h - 56 * s), int(tw + 28 * s), h)
        text(int(14 * s), int(h - 18 * s), t, 0.85, color=color, th=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--calls", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--view", default="corner")
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--every", type=int, default=12, help="physics steps per video frame")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--still-every", type=float, default=2.0, help="s of sim time between candidate stills")
    ap.add_argument("--gif-width", type=int, default=400)
    ap.add_argument("--gif-step", type=int, default=3, help="every Nth video frame goes in the GIF")
    ap.add_argument("--hold", type=float, default=0.6, help="s the video holds on the start, each result, the end")
    ap.add_argument("--config", default="{}")
    ap.add_argument("--title", default=None)
    ap.add_argument("--detail", default=None, help="a close-up view: detail_start.png and detail.png")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import imageio
    import cv2

    from edwin_sim import api

    t0 = time.time()
    W, H = (int(x) for x in a.res.split("x"))
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    tab = api.load(a.scene, seed=a.seed, cameras=True, scene_res=(W, H), **json.loads(a.config))
    cam = tab.cams["scene"]
    if tab.reach:
        from edwin_sim.reach import draw_loaded

        imageio.imwrite(os.path.join(a.out, "reach_top.png"), draw_loaded(tab))
    if a.detail:
        set_view(cam, a.detail)
        imageio.imwrite(os.path.join(a.out, "detail_start.png"), tab.render("scene"))
    set_view(cam, a.view)
    title = a.title or NAMES.get(a.scene, a.scene)
    speed = a.every * tab.world.dt * a.fps
    speed_txt = f"x{speed:g} speed" if abs(speed - 1) > 1e-6 else "real time"
    head = [(title, 0.9), ("4 SO-101, sim (Genesis). Scripted do_move(arm, piece, target): no LLM yet", 0.62)]

    still = tab.render("scene")
    imageio.imwrite(os.path.join(a.out, "still.png"), still)

    calls = [json.loads(l) for l in open(a.calls) if l.strip() and not l.strip().startswith("#")]
    st = {"line": ("all arms at home", (255, 255, 255))}
    writer = imageio.get_writer(os.path.join(a.out, "clip.mp4"), fps=a.fps, codec="libx264", quality=7,
                                macro_block_size=8, ffmpeg_log_level="error")
    gif_frames = []
    n_written = [0]
    still_k = [0]
    next_still = [0.0]

    def emit(img, times=1):
        frame = caption(img, head, st["line"], speed_txt)
        for _ in range(times):
            writer.append_data(frame)
            n_written[0] += 1
            if n_written[0] % a.gif_step == 0:
                gw = a.gif_width
                gif_frames.append(cv2.resize(frame, (gw, int(gw * H / W)), interpolation=cv2.INTER_AREA))

    act = {"arm": None, "xy": None, "best": None}    # per move: the frame where the gripper is lowest over the target

    def rec(k):
        if k % a.every:
            return
        img = tab.render("scene")
        if act["arm"] is not None and act["xy"] is not None:
            g = np.asarray(tab.arms[act["arm"]].grip_pose()[0], float)
            if np.linalg.norm(g[:2] - act["xy"]) < 0.02 and (act["best"] is None or g[2] < act["best"][0]):
                act["best"] = (float(g[2]), img)
        simt = tab.world.t * tab.world.dt
        if simt >= next_still[0]:
            imageio.imwrite(os.path.join(a.out, "frames", f"still_{still_k[0]:03d}.png"), img)
            still_k[0] += 1
            next_still[0] = simt + a.still_every
        emit(img)

    hold = max(1, int(round(a.hold * a.fps)))
    emit(still, times=hold)           # a moment on the scene as built
    tab.world.recorders.append(rec)
    results = []
    for i, c in enumerate(calls):
        team = next((k for k, v in tab.teams.items() if c["arm"] in v), None)
        who = f"arm {c['arm']}" + (f" (team {team})" if team and a.scene.startswith(("tictactoe", "connect4")) else "")
        st["line"] = (f"move {i + 1}/{len(calls)}: {who} takes {c['piece']}, puts it on {c['to']}", (255, 255, 255))
        pl = tab.places.get(c["to"])
        act.update(arm=c["arm"], xy=None if pl is None else np.asarray(pl.xy, float)[:2], best=None)
        r = api.do_move(c["arm"], c["piece"], c["to"])
        if act["best"] is not None:
            imageio.imwrite(os.path.join(a.out, f"action_{i + 1}.png"), act["best"][1])
        act["arm"] = None
        err = tab.log[-1].get("error_m")
        res = {"call": c, "ok": r["ok"], "reason": r["reason"], "error_mm": None if err is None else round(err * 1000, 1),
               "sim_s": tab.log[-1].get("sim_s")}
        results.append(res)
        print(json.dumps(res), flush=True)
        if r["ok"]:
            msg = f"move {i + 1}: done" + (f", piece {res['error_mm']:.1f} mm from its spot" if err is not None else "")
            st["line"] = (msg, (140, 255, 140))
        else:
            st["line"] = (f"move {i + 1} refused or failed: {r['reason'][:70]}", (120, 160, 255))
        emit(tab.render("scene"), times=hold)      # a moment on the result
    tab.world.recorders.remove(rec)
    st["line"] = ("all moves done" if all(r["ok"] for r in results) else "end", (255, 255, 255))
    emit(tab.render("scene"), times=2 * hold)
    writer.close()
    imageio.imwrite(os.path.join(a.out, "still_end.png"), tab.render("scene"))
    if a.detail:
        set_view(cam, a.detail)
        imageio.imwrite(os.path.join(a.out, "detail.png"), tab.render("scene"))
    set_view(cam, "0,0,1.25,0,0,0")
    imageio.imwrite(os.path.join(a.out, "top.png"), tab.render("scene"))
    if gif_frames:
        imageio.mimsave(os.path.join(a.out, "clip.gif"), gif_frames, duration=a.gif_step / a.fps, loop=0)
    out = {"scene": a.scene, "calls": a.calls, "view": a.view, "speed": speed, "results": results,
           "frames": n_written[0], "video_s": round(n_written[0] / a.fps, 1), "wall_s": round(time.time() - t0, 1)}
    json.dump(out, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "results"}))


if __name__ == "__main__":
    main()
