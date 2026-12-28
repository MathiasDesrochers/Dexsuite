"""The Gen3 lite's look pose for one game: the joint angles that show the most of the board, the same for the four arms.

    python -m edwin_sim.lookfind --scene tictactoe [--config '{...}'] --out look.json [--write]

No physics and no pictures here: the game's places come from the scene's own builder, the poses from ``lookpose.Arm``,
and what the arm would touch from the planner that moves it (``gen3lite_plan.Planner``: the other three arms at home,
every piece, the table, the rack, the arm's own body). ``viewcheck`` then checks the pose on real pictures.

A pose counts when, from each of the four seats:
- the whole board is in the picture (every place with a piece on it; the rack's 8 corners), 3 % of each half side free;
- every piece of the arm's own supply is in it, and nothing of the arm hides any of this;
- the joints stay 5 deg inside Kinova's limits, nothing is touched, and there is a way there from home;
- the view is from the arm's own side: at most 65 deg steep (90 = straight down), from the board's centre. Steeper, the
  board is a little bigger in the picture (11 % wider at best), but it's nearly the view from above, turned: the pieces
  show only their tops and the arm's own shadow falls on the board.
The best one has the board biggest in the picture; among those within 10 % of it (5 % in width), the one the arm reaches
soonest.
If no pose shows the whole supply, the most pieces of it come first; the file says how many.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from edwin_sim import lookpose as P
from edwin_sim.armview import LOOK_FILE, hull_area
from edwin_sim.gen3lite import GRIP_CLOSED, rotz

KEEP = 0.97                        # of each half side of the picture
NEAR = 0.90                        # as good as the best: at least this share of its board size
ENOUGH = 60                        # poses worked out before choosing
STEEP = 65.0                       # deg, at most


def seen_from(t, arm):
    """The points one seat has to see, in its arm's own frame (x ahead of the base, z up): (board (n, 3), what gives
    the board's size in the picture (m, 3), {own piece: (k, 3)}, {own empty slot: (k, 3)})."""
    pos, yaw = t.L.arm_base_pose(arm)
    R = rotz(yaw)
    own = lambda pts: (np.asarray(pts, float) - pos) @ R
    size = next(p.size for p in t.pieces.values() if p.movable)
    high = size[0] if len(size) == 2 else size[-1]
    half = max(size[:2]) / 2
    corners = np.array([[a * half, b * half, c * high] for a in (-1, 1) for b in (-1, 1) for c in (0, 1)])
    place = lambda pl: np.r_[pl.xy, pl.z] + corners
    if any(pl.kind == "column" for pl in t.places.values()):
        g = t.config["c4"]
        a = math.radians(g["angle_deg"])
        u, v = np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
        w, th = g["cols"] * (g["cell_w"] + g["sep"]) + g["sep"], g["gap"] + 2 * g["wall_t"]
        h = g["base_h"] + g["rows"] * g["disc_d"] + g["top_margin"]
        up = np.array([0.0, 0.0, 1.0])
        board = np.array([x * w / 2 * u + y * th / 2 * v + z * h * up for x in (-1, 1) for y in (-1, 1) for z in (0, 1)])
        side = 1.0 if float(np.dot(pos, v)) > 0 else -1.0
        face = np.array([x * w / 2 * u + side * th / 2 * v + z * h * up for x in (-1, 1) for z in (0, 1)])
    else:
        board = np.concatenate([place(pl) for pl in t.places.values() if pl.kind in ("spot", "cell")])
        face = board[board[:, 2] < 1e-3 + min(pl.z for pl in t.places.values())]
    pieces = {pid: own(place(t.places[t.piece_place(pid)])) for pid, p in t.pieces.items() if p.movable and p.owner == arm}
    full = {t.piece_place(pid) for pid in pieces}
    slots = {i: own(place(pl)) for i, pl in t.places.items() if pl.kind == "slot" and pl.owner == arm and i not in full}
    return own(board), own(face), pieces, slots


def solids(t):
    """{piece: its body for the planner}: the discs stand on their edge in the supply (a stand-in table keeps no turn)."""
    from edwin_sim.gen3lite_plan import Solid
    from edwin_sim.moves_gen3 import around

    out = around(t, None)
    for pid, s in out.items():
        if t.pieces[pid].kind == "disc":
            x = np.array([1.0, 0, 0]) if t.places[t.piece_place(pid)].extra.get("axis_x") else np.array([0, 1.0, 0])
            z = np.array([0, 0, 1.0])
            out[pid] = Solid("cylinder", s.size, s.pos, np.column_stack([np.cross(z, x), z, x]))
    return out


def size_in_picture(R, lens, face):
    """The board's share of the picture."""
    xy, _ = P.project(R, lens, face)
    return hull_area(xy) / 4.0


def candidates(seats, D, grid, pitch_step, steep=STEEP):
    """Every camera place whose picture holds the board from the four seats: [(own pieces in it, board's size, x, z,
    pitch, flip)], the best first."""
    out = []
    for x in np.arange(D - 0.56, D + 0.021, grid):
        for z in np.arange(0.30, 0.95, grid):
            if math.degrees(math.atan2(z, D - x)) > steep:
                continue
            for p in np.arange(30.0, 90.1, pitch_step):
                R, lens = P.camera_axes(p, False), np.array([x, 0.0, z])
                if not all(P.in_picture(R, lens, s[0], KEEP).all() for s in seats.values()):
                    continue
                n = min(sum(bool(P.in_picture(R, lens, q, KEEP).all()) for q in s[2].values()) for s in seats.values())
                size = min(size_in_picture(R, lens, s[1]) for s in seats.values())
                out += [(n, size, float(x), float(z), float(p), f) for f in (False, True)]
    return sorted(out, key=lambda c: (-c[0], -c[1]))


def find(t, grid=0.02, pitch_step=2.5, steep=STEEP, say=print):
    from edwin_sim.gen3lite_arm import table_solid
    from edwin_sim.gen3lite_plan import Planner

    L, t0 = t.L, time.time()
    seats = {a: seen_from(t, a) for a in L.ARM_DIRS}
    arm = P.Arm()
    bases = {a: L.arm_base_pose(a) for a in L.ARM_DIRS}
    plans = {a: Planner(a, bases, L.HOME_Q, table_solid(L), t.solids) for a in L.ARM_DIRS}
    for pl in plans.values():
        pl.hold(None)
        pl.set_pieces(solids(t))
    home = np.asarray(L.HOME_Q, float)
    cs = candidates(seats, L.D_ARM, grid, pitch_step, steep)
    n_own = min(len(s[2]) for s in seats.values())
    say(f"{len(cs)} camera places hold the board, {sum(c[0] == n_own for c in cs)} with all {n_own} own pieces "
        f"({time.time() - t0:.0f} s)")
    good, why = [], {}
    for n, size, x, z, p, flip in cs:
        if good and (n < good[0]["own_pieces_seen"] or len(good) >= ENOUGH or size < 0.8 * good[0]["board_share"]):
            break
        R, lens = P.camera_axes(p, flip), np.array([x, 0.0, z])
        for q in sorted(arm.solve(lens, R), key=P.strain):
            bad = "" if not (arm.touching(q) - arm.always) else "touches itself"
            for a, pl in plans.items() if not bad else ():
                h = pl.hits(q, GRIP_CLOSED)
                bad = bad or "; ".join(h)
            arm.fingers("closed")
            for s in seats.values() if not bad else ():
                pts = np.concatenate([s[0]] + [v for v in s[2].values() if P.in_picture(R, lens, v, KEEP).all()])
                if arm.hidden(q, lens, pts).any():
                    bad = "the arm is in front"
            if bad:
                why[bad] = why.get(bad, 0) + 1
                continue
            go = [_way(pl, home, q) for pl in plans.values()]
            if any(g is None for g in go):
                why["no way there"] = why.get("no way there", 0) + 1
                continue
            slots = {a: sum(bool(P.in_picture(R, lens, v, KEEP).all()) for v in s[3].values()) for a, s in seats.items()}
            good.append({"q": [round(float(v), 4) for v in q], "q_deg": [round(math.degrees(v), 1) for v in q],
                         "own_pieces_seen": n, "own_pieces": n_own, "own_empty_slots_seen": slots,
                         "board_share": round(size, 4), "seconds_one_way": round(max(go), 2),
                         "camera_mm_behind_centre": round(1000 * (L.D_ARM - x)), "camera_mm_up": round(1000 * z),
                         "pitch_deg": p, "fingers": "high" if flip else "low",
                         "steep_deg": round(math.degrees(math.atan2(z, L.D_ARM - x)), 1)})
            break
    say(f"{len(good)} poses worked out ({time.time() - t0:.0f} s); refused: {why}")
    if not good:
        return None, why
    best = max(g["board_share"] for g in good)
    pick = min((g for g in good if g["board_share"] >= NEAR * best), key=lambda g: g["seconds_one_way"])
    return dict(pick, best_share=best, poses=len(good)), why


def _way(pl, home, q):
    """Seconds from home to ``q``, or None."""
    path, _ = pl.connect(home, q, GRIP_CLOSED)
    if path is None:
        return None
    tr, _ = pl.timed([path], GRIP_CLOSED)
    return None if tr is None else tr.duration


def main():
    from edwin_game.board import stand_in

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--config", default="{}")
    ap.add_argument("--grid", type=float, default=0.02)
    ap.add_argument("--pitch", type=float, default=2.5)
    ap.add_argument("--steep", type=float, default=STEEP)
    ap.add_argument("--out")
    ap.add_argument("--write", action="store_true", help="put the pose in look_poses.json")
    a = ap.parse_args()
    t = stand_in(a.scene, {"robot": "gen3_lite", **json.loads(a.config)})
    best, why = find(t, a.grid, a.pitch, a.steep, say=lambda s: print(s, flush=True))
    out = {"scene": a.scene, "base_mm": round(1000 * t.L.D_ARM), "pose": best, "refused": why}
    print(json.dumps(out, indent=1))
    if a.out:
        with open(a.out, "w", newline="\n") as f:
            json.dump(out, f, indent=1)
    if a.write and best:
        with open(LOOK_FILE) as f:
            poses = json.load(f)
        poses.setdefault("gen3_lite", {})[a.scene] = best["q"]
        line = lambda k, v: f'  {json.dumps(k)}: ' + ("{\n" + ",\n".join(
            f"    {json.dumps(i)}: {json.dumps(q)}" for i, q in v.items()) + "\n  }" if isinstance(v, dict) else json.dumps(v))
        with open(LOOK_FILE, "w", newline="\n") as f:
            f.write("{\n" + ",\n".join(line(k, v) for k, v in poses.items()) + "\n}\n")
        print("written to", os.path.relpath(LOOK_FILE))


if __name__ == "__main__":
    main()
