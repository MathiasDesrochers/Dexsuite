"""Where one SO-101 stands on the table, and its joints' zeros made better, from four marks touched by hand.

The motors are off: somebody holds the arm by the gripper and puts the flat end of the closed fingers on each mark, straight
down, the two fingers lined up with one of the cross's lines. Each touch says six things (three of place, two of leaning, one
of turning), four touches 24; what's looked for is eight: the base's place (3) and turn (1), and the zeros of the lift, elbow,
wrist and roll joints, which a travel's middle only gives to a few degrees (the first joint's zero and the base's turn are one
and the same thing).

    python -m edwin_real.so101.place         # how good it is, on made-up marks read with 2 mm of noise, and with play
"""

from __future__ import annotations

import math
import os
import time

import numpy as np

from edwin_real.place import BadMarks, Place
from edwin_real.so101 import folder, model, sheet

DEG = model.DEG
TOUCH = 0.002                # m: how well a mark is touched by hand
LEANS = 4.0 * DEG            # how straight the fingers are held, and how well they're lined up
ZERO = np.array([4.0, 4.0, 4.0, 6.0]) * DEG      # how far off a zero from the travel's middle can be, usually
MOST = 12.0 * DEG            # a zero further off than this is something else
CHECK = 4                    # the mark the three others must foresee
CHECK_OFF = 0.010            # m
FIT_OFF = 0.005              # m: what the four together may leave on one mark
TURNED = 5.0 * DEG           # the base may be turned this much from facing the middle of the table
AWAY = 0.030                 # m: and stand this far from its place in the sim


def path(arm: int) -> str:
    return os.path.join(folder(), f"arm{arm}_place.json")


def nominal(arm: int, height: float | None = None) -> Place:
    """Where the sim has it, ``height`` m over the table (a ruler's number; the sim's 0.130 if not given)."""
    from edwin_sim import layout as L

    pos, yaw = L.arm_base_pose(arm)
    return Place(arm, np.r_[pos[:2], pos[2] if height is None else height], float(yaw))


def on_table(k) -> np.ndarray:
    return np.array([*sheet.MARKS[k], 0.0]) / 1000


def _residuals(x, Q, M, prior=True):
    """What each touch disagrees with, in units of how good it is."""
    q = Q.copy()
    q[:, 1:5] += x[4:]
    R, p = model.frames(q)
    c, s = math.cos(x[3]), math.sin(x[3])
    Z = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    foot = (p[:, 4] + R[:, 4] @ model.FOOT) @ Z.T + x[:3]
    G = Z @ R[:, 4]
    turn = np.arctan2(G[:, 1, 0], G[:, 0, 0])
    turn = (turn + np.pi / 4) % (np.pi / 2) - np.pi / 4              # along either line of the cross
    r = np.r_[((foot - M) / TOUCH).ravel(), (G[:, :2, 2] / LEANS).ravel(), turn / LEANS]
    return np.r_[r, x[4:] / ZERO] if prior else r


def _fit(Q, M, x0, n=8):
    """The best fit; ``n`` 4: the base only, the zeros left as they are."""
    x = np.asarray(x0, float).copy()
    for _ in range(30):
        r = _residuals(x, Q, M)
        J = np.stack([(_residuals(x + d, Q, M) - r) / 1e-6 for d in 1e-6 * np.eye(8)[:n]], axis=1)
        dx = np.linalg.solve(J.T @ J + 1e-9 * np.eye(n), -J.T @ r)
        x[:n] += dx
        if np.abs(dx).max() < 1e-7:
            break
    return x


def _feet(x, Q):
    return (_residuals(x, Q, np.zeros((len(Q), 3)), prior=False)[:3 * len(Q)] * TOUCH).reshape(-1, 3)


def solve(arm: int, touched: dict, start: Place | None = None) -> tuple[Place, np.ndarray, dict]:
    """(place, what to add to the five joints' angles (rad), how well it fits) from {mark: the five angles read there}.
    Raises ``BadMarks``, with the likely reason, if they don't fit together."""
    if set(touched) != set(sheet.MARKS):
        raise BadMarks(f"needs the marks {sorted(sheet.MARKS)}, has {sorted(touched)}")
    n = start or nominal(arm)
    x0 = np.r_[n.pos, n.yaw, np.zeros(4)]
    ks = list(sheet.MARKS)
    Q = np.array([np.asarray(touched[k], float)[:5] for k in ks])
    M = np.array([on_table(k) for k in ks])
    three = [i for i, k in enumerate(ks) if k != CHECK]
    x3 = _fit(Q[three], M[three], x0)
    i = ks.index(CHECK)
    foresaw = float(np.linalg.norm(_feet(x3, Q[[i]])[0] - M[i]))
    x = _fit(Q, M, x0)
    left = np.linalg.norm(_feet(x, Q) - M, axis=1)
    if foresaw > CHECK_OFF or left.max() > FIT_OFF:
        k = ks[int(left.argmax())]
        raise BadMarks(f"the marks don't fit together: mark {k} is {1000 * left.max():.0f} mm off, and the three first ones put mark "
                       f"{CHECK} {1000 * foresaw:.0f} mm from where it is. Was one touched in another order, or with the fingers "
                       "leaning? Did the sheet or the base move? Touch them again")
    add = np.r_[0.0, x[4:]]
    if np.abs(add).max() > MOST:
        j = int(np.abs(add).argmax())
        raise BadMarks(f"{model.JOINTS[j]} would be {add[j] / DEG:.0f} deg off its zero: that's not a calibration's error. Do the "
                       "poses again")
    pos, yaw = x[:3], float((x[3] + np.pi) % (2 * np.pi) - np.pi)
    turned = abs((yaw - n.yaw + np.pi) % (2 * np.pi) - np.pi)
    away = float(np.linalg.norm(pos[:2] - n.pos[:2]))
    if turned > TURNED or away > AWAY:
        raise BadMarks(f"the base stands {1000 * away:.0f} mm from arm {arm}'s place, turned by {turned / DEG:.0f} deg; "
                       f"{1000 * AWAY:.0f} mm and {TURNED / DEG:.0f} deg are the most. Move it, then touch the marks again")
    p = Place(arm, pos, yaw, foresaw, 0.0, time.strftime("%Y-%m-%d %H:%M"), {k: _base_foot(Q[j] + add) for j, k in enumerate(ks)})
    return p, add, {"left_mm": np.round(1000 * left, 1).tolist(), "foresaw_mm": round(1000 * foresaw, 1),
                    "zeros_deg": np.round(add / DEG, 2).tolist()}


def _base_foot(q):
    return model.point(q)


def touch(arm, reads: int = 15) -> np.ndarray:
    """The five angles while the closed fingertips are on a mark: read ``reads`` times, held still."""
    qs = []
    for _ in range(reads):
        s = arm.read()
        if s.on.any():
            raise BadMarks("the motors are on: for the marks they're off, and you hold the arm")
        if model.width(s.q[5]) > 0.005:
            raise BadMarks(f"the fingers must be closed: they're {1000 * model.width(s.q[5]):.0f} mm open. Pinch them shut")
        qs.append(s.q[:5])
        arm.clock.sleep(0.03)
    qs = np.array(qs)
    if np.ptp(qs, axis=0).max() > 1.0 * DEG:
        raise BadMarks("it moved while I read it: try again")
    q = np.median(qs, axis=0)
    lean = model.tilt(q)
    if lean > 25 * DEG:
        raise BadMarks(f"the fingers lean {lean / DEG:.0f} deg: hold them straight down, the flat end flat on the paper")
    return q


# ---- how good it is, on paper -----------------------------------------------------------------------------------------------
def by_hand(planner, k: int, rng, touch_mm: float, lean_deg: float):
    """The joint angles of somebody who touches mark ``k`` with this much clumsiness: the arm's true angles."""
    from edwin_sim import so101

    for _ in range(20):                                      # out of reach that way: held a bit differently
        lean = rng.normal(0, lean_deg) * DEG
        at = on_table(k) + rng.normal(0, touch_mm / 1000, 3)
        base = math.atan2(*(planner.pan_axis() - at[:2])[::-1])
        for turn in sorted(np.arange(4) * np.pi / 2, key=lambda y: abs(so101.wrap(y - base - np.pi / 2))):
            # its joints only let the hand lean toward the arm or away from it
            q = so101.quat_tilted(turn + rng.normal(0, lean_deg) * DEG, lean, base + np.pi)
            got, ok, *_ = planner.ik(at, 0.0, model.FOOT, quat=q, init_q=planner.ready_q(0.0), tol_rot=0.05)
            if ok:
                return got[:5]
    raise RuntimeError(f"mark {k} is out of this arm's reach")


def study(touch_mm: float = 2.0, lean_deg: float = 3.0, zero_deg: float = 3.0, n: int = 200, arm: int = 1, seed: int = 0,
          refine: bool = True, play_deg: float = 0.0) -> dict:
    """``n`` made-up arms: the base a bit off, the zeros off by ``zero_deg``, the marks touched ``touch_mm`` off on each axis
    and ``lean_deg`` off straight. How far off the base comes out, and what counts: the fingertips over the block's spots.

    ``play_deg``: each joint also ends anywhere within +- that much of where its motor says. Then ``side``, ``across``: how far
    off the open fingers come down around the cube, along their opening and across it; ``cube``: how far from its target the
    cube ends. Along the opening, closing puts it right in the hand; across it, what was off stays."""
    from edwin_real.so101.move import Planner

    rng = np.random.default_rng(seed)
    out = {"base": [], "turn": [], "height": [], "tip": [], "tip_z": [], "yaw": [], "zeros": [], "side": [], "across": [],
           "cube": [], "refused": 0}
    nom = nominal(arm)
    while len(out["base"]) + out["refused"] < n:
        true = Place(arm, nom.pos + rng.uniform(-0.01, 0.01, 3), nom.yaw + rng.uniform(-3, 3) * DEG)
        pl = Planner(true)
        off = np.r_[0.0, rng.normal(0, zero_deg, 4) * DEG]
        try:
            Q = {k: by_hand(pl, k, rng, touch_mm, lean_deg) - off for k in sheet.MARKS}
            if refine:
                p, add, _ = solve(arm, Q)
            else:                                            # the base alone, for comparison
                x = _fit(np.array(list(Q.values())), np.array([on_table(k) for k in Q]), np.r_[nom.pos, nom.yaw, np.zeros(4)], 4)
                p, add = Place(arm, x[:3], float(x[3])), np.zeros(5)
        except BadMarks:
            out["refused"] += 1
            continue
        out["base"].append(np.linalg.norm((p.pos - true.pos)[:2]))
        out["turn"].append(abs(p.yaw - true.yaw))
        out["height"].append(abs(p.pos[2] - true.pos[2]))
        out["zeros"].append(np.abs(add - off)[1:4].max())
        # ask for a spot, by what was found; see where the true arm goes
        mine = Planner(p)
        worst, hand = [], []
        for x, y in sheet.SPOTS.values():
            at = np.array([x / 1000, y / 1000, 0.012])
            q, ok, *_ = mine.ik(at, p.yaw + np.pi / 2, model.FOOT, init_q=mine.ready_q(0.0))
            really = q[:5] - add + off + rng.uniform(-play_deg, play_deg, 5) * DEG
            R, _ = model.frames(really)
            g = true.R @ R[0, 4]
            d = true.to_table(model.point(really)) - at
            hand.append(g[:2, :2].T @ d[:2])                 # the hand points down: its x is the fingers' opening
            worst.append((np.hypot(d[0], d[1]), abs(d[2]), abs((math.atan2(g[1, 0], g[0, 0]) - p.yaw - np.pi / 2 + np.pi) %
                                                             (2 * np.pi) - np.pi)))
        w = np.max(worst, axis=0)
        for key, v in zip(("tip", "tip_z", "yaw"), w):
            out[key].append(v)
        out["side"].append(abs(hand[0][0]))
        out["across"].append(abs(hand[0][1]))
        out["cube"].append(np.hypot(hand[1][0], hand[1][1] - hand[0][1]))
    return {k: v if k == "refused" else np.array(v) for k, v in out.items()}


def main():
    for t, z in ((1.0, 3.0), (2.0, 3.0), (3.0, 3.0), (2.0, 6.0)):
        r = study(t, 3.0, z)
        a = {k: np.percentile(v, [50, 95]) for k, v in r.items() if k != "refused"}
        print(f"marks touched {t:.0f} mm off on each axis, zeros {z:.0f} deg off (half the time under / 95 % under): base "
              f"{1000 * a['base'][0]:.1f} / {1000 * a['base'][1]:.1f} mm, turn {a['turn'][0] / DEG:.1f} / {a['turn'][1] / DEG:.1f} deg, "
              f"height {1000 * a['height'][0]:.1f} / {1000 * a['height'][1]:.1f} mm; fingertips over a spot {1000 * a['tip'][0]:.1f} / "
              f"{1000 * a['tip'][1]:.1f} mm, their height {1000 * a['tip_z'][0]:.1f} / {1000 * a['tip_z'][1]:.1f} mm, turned "
              f"{a['yaw'][0] / DEG:.1f} / {a['yaw'][1] / DEG:.1f} deg; {r['refused']} of 200 refused", flush=True)
    from edwin_real.so101.move import SIDE_GAP, TIP_GAP

    for t, play in ((2.0, 0.0), (0.0, 0.5), (1.0, 0.5), (2.0, 0.5), (2.0, 1.0)):
        r = study(t, 3.0 if t else 0.0, 3.0, play_deg=play)
        a = {k: 1000 * np.percentile(r[k], [50, 95]) for k in ("side", "across", "tip_z", "cube")}
        fits = np.mean((r["side"] < SIDE_GAP) & (r["tip_z"] < TIP_GAP))
        print(f"marks {t:.0f} mm off, {play} deg of play in every joint: around the cube {a['side'][0]:.1f} / {a['side'][1]:.1f} mm "
              f"along the opening, {a['across'][0]:.1f} / {a['across'][1]:.1f} across, height {a['tip_z'][0]:.1f} / "
              f"{a['tip_z'][1]:.1f}; the fingers fit around it {100 * fits:.0f} % of the time; the cube ends {a['cube'][0]:.1f} / "
              f"{a['cube'][1]:.1f} mm from its target", flush=True)


if __name__ == "__main__":
    main()
