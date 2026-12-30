"""A picture of the table with three arms, for people: from above, the shared arm in both its looks at once (each half
see-through), the waiting places in their player's colour, the two camera places; beside it, what its camera sees in each.

    python -m edwin_sim.twolooks_draw --scene tictactoe4 --out three_arms_4x4.png

Drawn by MuJoCo from the arm's own model at the numbers of ``three_arms.json``. A drawing: no physics, no real picture.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from edwin_sim import gen3lite as G
from edwin_sim import layout_gen3_lite as L
from edwin_sim import lookpose as P
from edwin_sim.twolooks import ARMS, SHARED, numbers, table

RED, BLUE = (0.86, 0.20, 0.18), (0.13, 0.33, 0.85)                       # the teams, as the pieces
OF = {1: (0.95, 0.62, 0.60), 2: (0.25, 0.45, 0.95), 3: (0.97, 0.78, 0.50), 4: (0.55, 0.88, 0.95)}     # a player's places


def build(t, scene, q2, per_player):
    import mujoco

    box_, s = mujoco.mjtGeom.mjGEOM_BOX, mujoco.MjSpec()
    s.visual.global_.offwidth, s.visual.global_.offheight = 1600, 1200
    s.visual.headlight.ambient, s.visual.headlight.diffuse = [0.45] * 3, [0.35] * 3
    s.stat.extent = 2.0                    # the near and far limits of the drawing go with it, not with the floor
    w = s.worldbody
    w.add_light(pos=[-0.6, 0.5, 2.2], dir=[0.25, -0.2, -1], diffuse=[0.5] * 3, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)

    def box(size, pos, rgb, a=1.0, R=np.eye(3)):
        w.add_geom(type=box_, size=[x / 2 for x in size], pos=list(pos), quat=list(G.mat_to_quat(R)), rgba=[*rgb, a], contype=0, conaffinity=0)

    box((80, 80, 0.01), (0, 0, -0.75), (0.93, 0.93, 0.94))
    box((L.TABLE_SIZE, L.TABLE_SIZE, L.TABLE_THICK), (0, 0, -L.TABLE_THICK / 2), (0.90, 0.84, 0.74))
    from edwin_sim.moves_gen3 import resting

    cells = [k for k, p in t.places.items() if p.kind == "cell"]
    if cells:
        n = int(round(math.sqrt(len(cells))))
        span = n * L.SIZES["ttt_pitch"][n] + L.SIZES["board_rim"]
        box((span, span, 0.001), (0, 0, 0.0005), (0.25, 0.25, 0.27))
        for k in cells:
            box((L.SIZES["cell_mark"][n],) * 2 + (0.001,), (*t.places[k].xy, 0.0015), (0.93, 0.93, 0.90))
    for name, k in t.solids.items():                                    # the rack; its walls are see-through
        if "wall" in name:
            continue
        box(k.size, k.pos, L.LOOK["rack"][:3], 1.0, k.R)

    def piece(place, rgb):
        k = resting(t, place)
        if k.shape == "box":
            box(k.size, np.asarray(k.pos) + [0, 0, 0.002], rgb)
        else:
            w.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[k.size[0] / 2, k.size[1] / 2, 0], pos=list(k.pos),
                       quat=list(G.mat_to_quat(k.R)), rgba=[*rgb, 1.0], contype=0, conaffinity=0)

    for k, p in t.places.items():
        if p.kind == "slot":
            box((0.056, 0.056, 0.002), (*p.xy, 0.001), OF[p.owner])
            if int(k.split("_")[1]) <= per_player:
                piece(k, RED if p.owner in (1, 3) else BLUE)
    for k, rgb in zip(cells[::max(1, len(cells) // 4)], (RED, BLUE, RED, BLUE)):
        piece(k, rgb)
    columns = [k for k, p in t.places.items() if p.kind == "column"]
    if columns:                                                         # some discs in the rack, to see if they can be read
        from edwin_sim.scenes import c4_frame

        c, (_, nn) = t.config["c4"], c4_frame(t)
        R = np.column_stack([[0, 0, 1.0], np.cross([*nn, 0.0], [0, 0, 1.0]), [*nn, 0.0]])
        for k, stack in zip(columns, ("R", "BR", "RBR", "BRBRB", "RB", "BB", "R")):
            for row, one in enumerate(stack):
                w.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[c["disc_d"] / 2, c["disc_t"] / 2, 0],
                           pos=[*t.places[k].xy, c["base_h"] + c["disc_d"] * (row + 0.5)], quat=list(G.mat_to_quat(R)),
                           rgba=[*(RED if one == "R" else BLUE), 1.0], contype=0, conaffinity=0)
    for a in ARMS:
        child = mujoco.MjSpec.from_file(G.model_path(RED if a != SHARED else BLUE))
        pos, yaw = L.arm_base_pose(a)
        f = w.add_frame(pos=list(pos), quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        f.attach_body(next(b for b in child.bodies if b.name == "base_link"), f"a{a}_", "")
    m = s.compile()
    d = mujoco.MjData(m)
    for a in ARMS:
        q, g = (q2, G.GRIP_OPEN) if a == SHARED else (L.HOME_Q, G.GRIP_CLOSED)
        for i, n in enumerate(G.JOINTS):
            d.qpos[m.joint(f"a{a}_{n}").qposadr[0]] = q[i]
        for n, v in zip(G.FINGERS, (g, -g, G.tip_angle(g), G.tip_angle(g))):
            d.qpos[m.joint(f"a{a}_{n}").qposadr[0]] = v
    mujoco.mj_forward(m, d)
    return m, d


def shoot(m, d, T, fov, size):
    """From a camera frame ``T`` (x right, y up, looking along -z)."""
    import mujoco

    m.vis.global_.fovy = fov
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    opt.sitegroup[:] = 0
    with mujoco.Renderer(m, size[1], size[0]) as r:
        r.update_scene(d, mujoco.MjvCamera(), opt)
        for c in r.scene.camera:
            c.pos[:], c.forward[:], c.up[:] = T[:3, 3], -T[:3, 2], T[:3, 1]
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        return r.render().copy()


def main():
    from PIL import Image, ImageDraw, ImageFont

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--pieces", type=int, help="pieces a player (3, 4 or 6)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    nums = numbers(a.scene)
    n = a.pieces or {"tictactoe": 3, "tictactoe4": 4}.get(a.scene, 6)
    t, arm = table(a.scene, nums["waiting"]), P.Arm()
    pos, yaw = L.arm_base_pose(SHARED)
    rack = any(p.kind == "column" for p in t.places.values())      # its looks stand outside the table
    H, up, fov = 1.95, 1000, 37.0 if rack else 28.0
    top = np.eye(4)
    top[2, 3] = H
    views, cams, above = {}, {}, []
    for side in ("right", "left"):
        k = nums["looks"][side]
        q = np.asarray(k["q_rad"], float)
        _, T = arm.camera(q)
        W = np.eye(4)
        W[:3, :3], W[:3, 3] = G.rotz(yaw) @ T[:3, :3], pos + G.rotz(yaw) @ T[:3, 3]
        m, d = build(t, a.scene, q, n)
        img = shoot(m, d, W, P.FOV_V, (960, 540))
        views[side] = img[::-1, ::-1] if k["fingers"] == "high" else img        # upside down in the hand
        above.append(shoot(m, d, top, fov, (up, up)).astype(float))
        cams[side] = W
    font = lambda s: ImageFont.load_default(s)
    out = Image.new("RGB", (up + 30 + 880, up + 60), "white")
    out.paste(Image.fromarray((sum(above) / 2).astype(np.uint8)), (0, 60))
    g = ImageDraw.Draw(out)
    f = up / 2 / math.tan(math.radians(fov / 2))
    at = lambda p: (up / 2 + f * p[0] / (H - p[2]), 60 + up / 2 - f * p[1] / (H - p[2]))
    g.text((12, 14), f"{a.scene}: three arms, the shared arm in both looks", fill="black", font=font(28))
    for side, who in (("right", 2), ("left", 4)):
        W = cams[side]
        c, e = at(W[:3, 3]), at(W[:3, 3] - 0.16 * W[:3, 2])
        g.line([c, e], fill="black", width=5)
        g.ellipse([c[0] - 13, c[1] - 13, c[0] + 13, c[1] + 13], fill="yellow", outline="black", width=3)
        x = c[0] + 22
        g.text((x, c[1] - 14), f"camera, player {who}", fill="black", font=font(24), stroke_width=3, stroke_fill="white")
    for who in (1, 2, 3, 4):
        xy = np.mean([p.xy for p in t.places.values() if p.kind == "slot" and p.owner == who], 0)
        if who in (1, 3):
            xy = np.array([0.16, math.copysign(0.262, xy[1])])
        else:
            xy = np.array([-0.355, math.copysign(0.10, xy[1])])
        g.text(at(np.r_[xy, 0.0]), f"player {who}'s places", fill="black", font=font(22), stroke_width=3, stroke_fill="white", anchor="lm")
    for i, (side, who) in enumerate((("left", 4), ("right", 2))):
        y = 60 + i * (up // 2)
        k = nums["looks"][side]
        g.text((up + 30, y - 2 if i else y - 46), f"turned {side}, for player {who}: board {100 * k['board_share']:.0f} % of the picture, air {k['air_mm']} mm{' or more' if k['air_mm'] >= 150 else ''}",
               fill="black", font=font(24))
        out.paste(Image.fromarray(views[side]).resize((800, 450)), (up + 30, y + 32 if i else y - 10))
    out.save(a.out)
    print("written", a.out)


if __name__ == "__main__":
    main()
