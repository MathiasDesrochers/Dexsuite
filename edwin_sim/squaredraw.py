"""Pictures of the table as it was built (``table: square``), for people: from above, turned as somebody at its long side sees it, and
from its short side; four arms, the board at 45 degrees, a cube on every waiting place. Beside them what each player's camera sees.

    python -m edwin_sim.squaredraw --scene tictactoe4 --out square_4x4.png        # and square_4x4_looks.png

Drawn by MuJoCo from the arm's own model at the numbers of ``three_arms_square.json``. A drawing: no physics, no real picture.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from edwin_sim import gen3lite as G
from edwin_sim import lookpose as P
from edwin_sim import three_arms as T
from edwin_sim.squarelooks import TABLE, stand
from edwin_sim.twolooks_draw import BLUE, OF, RED, shoot

REAL = {1: 2, 2: 4, 3: 3}                       # the lab's: which real arm is the table's 1, 2 and 3 (edwin_real/tables.py)


def build(t, poses, board=()):
    """``poses``: {arm of the table: its joints}, the others wait. ``board``: [(cell, colour)]."""
    import mujoco

    L, s = t.L, mujoco.MjSpec()
    s.visual.global_.offwidth, s.visual.global_.offheight = 1920, 1200
    s.visual.headlight.ambient, s.visual.headlight.diffuse = [0.45] * 3, [0.35] * 3
    s.stat.extent = 2.0
    w = s.worldbody
    w.add_light(pos=[-0.6, 0.5, 2.2], dir=[0.25, -0.2, -1], diffuse=[0.5] * 3, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)

    def box(size, pos, rgb, deg=0.0):
        a = math.radians(deg) / 2
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[x / 2 for x in size], pos=list(pos), quat=[math.cos(a), 0, 0, math.sin(a)], rgba=[*rgb, 1.0],
                   contype=0, conaffinity=0)

    size, mid, turned = L.TABLE_BOX
    box((80, 80, 0.01), (0, 0, -0.75), (0.93, 0.93, 0.94))
    box((*size, L.TABLE_THICK), (*mid, -L.TABLE_THICK / 2), (0.62, 0.47, 0.36), turned["euler"][2])
    cells = [k for k, p in t.places.items() if p.kind == "cell"]
    n = round(math.sqrt(len(cells)))
    box((n * L.SIZES["ttt_pitch"][n] + L.SIZES["board_rim"],) * 2 + (0.001,), (0, 0, 0.0005), (0.25, 0.25, 0.27))
    for k in cells:
        box((L.SIZES["cell_mark"][n],) * 2 + (0.001,), (*t.places[k].xy, 0.0015), (0.93, 0.93, 0.90))
    side = next(p.size[0] for p in t.pieces.values() if p.movable)
    cube = lambda k, rgb: box((side,) * 3, (*t.places[k].xy, side / 2 + 0.002), rgb)
    for k, p in t.places.items():
        if p.kind == "slot":
            box((0.050, 0.050, 0.002), (*p.xy, 0.001), OF[p.owner])
            cube(k, RED if p.owner in (1, 3) else BLUE)
    for k, rgb in board:
        cube(k, rgb)
    arms = {a: (*L.arm_base_pose(a), np.asarray(poses.get(a, L.HOME_Q)), G.GRIP_OPEN if a in poses else G.GRIP_CLOSED) for a in T.ARMS}
    arms |= {9 + i: (pos, yaw, q, G.GRIP_OPEN) for i, (pos, yaw, q, _) in enumerate(T.still(TABLE).values())}
    for a, (pos, yaw, _, _) in arms.items():
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.05, pos[2] / 2, 0], pos=[pos[0], pos[1], pos[2] / 2], rgba=[0.08, 0.08, 0.09, 1.0],
                   contype=0, conaffinity=0)
        child = mujoco.MjSpec.from_file(G.model_path({1: RED, 2: BLUE, 3: RED}.get(a, (0.45, 0.45, 0.45))))
        if a not in T.ARMS:                                  # the broken arm has no camera on (the planners keep its room all the same)
            for b in [b for b in child.bodies if b.name == "camera_link"]:
                child.delete(b)
        f = w.add_frame(pos=list(pos), quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        f.attach_body(next(b for b in child.bodies if b.name == "base_link"), f"a{a}_", "")
    m = s.compile()
    d = mujoco.MjData(m)
    for a, (_, _, q, g) in arms.items():
        for i, name in enumerate(G.JOINTS):
            d.qpos[m.joint(f"a{a}_{name}").qposadr[0]] = q[i]
        for name, v in zip(G.FINGERS, (g, -g, G.tip_angle(g), G.tip_angle(g))):
            d.qpos[m.joint(f"a{a}_{name}").qposadr[0]] = v
    mujoco.mj_forward(m, d)
    return m, d


def looking(eye, at, up=(0, 0, 1.0)):
    """A camera's frame (x right, y up, looking along -z)."""
    z = np.asarray(eye, float) - at
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = np.column_stack([x, np.cross(z, x), z]), eye
    return out


def main():
    from PIL import Image, ImageDraw, ImageFont

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = stand(a.scene)
    font = lambda s: ImageFont.load_default(s)
    words = dict(fill="black", stroke_width=3, stroke_fill="white")
    m, d = build(t, {})
    _, mid, turned = t.L.TABLE_BOX
    b = math.radians(turned["euler"][2])                       # the table's own axes: x to the right, y up, from above
    X, Y, mid = np.array([math.cos(b), math.sin(b), 0]), np.array([-math.sin(b), math.cos(b), 0]), np.array([*mid, 0.0])
    wide, high, fov, H = 1000, 1200, 40.0, 1.95
    above = looking(mid + [0, 0, H], mid, Y)
    end = looking(mid + 1.25 * Y + [0, 0, 0.95], mid - 0.12 * Y)                      # from the end where the table goes on farthest
    out = Image.new("RGB", (2 * wide + 20, high + 50), "white")
    g = ImageDraw.Draw(out)
    names = {REAL[k]: np.asarray(t.L.arm_base_pose(k)[0]) for k in T.ARMS} | {1: next(iter(T.still(TABLE).values()))[0]}
    for i, (V, what) in enumerate(((above, "from above"), (end, "from the short side, arms 3 and 4 in front"))):
        img = shoot(m, d, V, fov, (wide, high))
        out.paste(Image.fromarray(img), (i * (wide + 20), 50))
        g.text((i * (wide + 20) + 10, 10), what, fill="black", font=font(28))
        f = high / 2 / math.tan(math.radians(fov / 2))

        def at(p):
            c = (np.asarray(p, float) - V[:3, 3]) @ V[:3, :3]
            return i * (wide + 20) + wide / 2 - f * c[0] / c[2], 50 + high / 2 + f * c[1] / c[2]

        for k, p in names.items():
            g.text(at(p + (0.0, 0.0, 0.02)), f"arm {k}" + (" (off)" if k == 1 else ""), font=font(30), anchor="mm", **words)
        if i == 0:
            for who in T.PLAYERS:
                p = np.mean([x.xy for x in t.places.values() if x.kind == "slot" and x.owner == who], 0)
                p = p + (np.array([-0.13, 0.0]) if who in (1, 3) else np.array([0.0, 0.075 * np.sign(p[1])]))      # beside its cubes
                g.text(at((*p, 0.0)), f"player {who}", font=font(24), anchor="mm", **words)
    out.save(a.out)
    print("written", a.out)
    # what each player sees
    cells = [k for k, p in t.places.items() if p.kind == "cell"]
    some = list(zip(cells[:: max(1, len(cells) // 4)], (RED, BLUE, RED, BLUE, RED)))
    cam, tiles = P.Arm(), Image.new("RGB", (2 * 960 + 20, 2 * 590), "white")
    g = ImageDraw.Draw(tiles)
    for i, who in enumerate(T.PLAYERS):
        arm, k = T.arm_of(who), T.look_name(who, TABLE)
        q = T.look_q(a.scene, k, TABLE)
        pos, yaw = t.L.arm_base_pose(arm)
        _, C = cam.camera(q)
        W = np.eye(4)
        W[:3, :3], W[:3, 3] = G.rotz(yaw) @ C[:3, :3], pos + G.rotz(yaw) @ C[:3, 3]
        img = shoot(*build(t, {arm: q}, some), W, P.FOV_V, (960, 540))
        x, y = (i % 2) * 980, (i // 2) * 590
        tiles.paste(Image.fromarray(np.ascontiguousarray(img[::-1, ::-1]) if W[2, 1] < 0 else img), (x, y + 45))
        turned_ = T.look_of(who)
        g.text((x + 8, y + 8), f"player {who}: arm {REAL[arm]}" + (f", turned {turned_}" if turned_ else ""), fill="black", font=font(26))
    tiles.save(a.out.replace(".png", "_looks.png"))
    print("written", a.out.replace(".png", "_looks.png"))


if __name__ == "__main__":
    main()
