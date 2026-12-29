"""The Gen3 lite's look pose for one game: the joint angles that show the most of the board, the same for the four arms.

    python -m edwin_sim.lookfind --scene tictactoe [--config '{...}'] --out look.json [--write]

No physics and no pictures here: the game's places come from the scene's own builder, the poses from ``lookpose.Arm``,
and what the arm would touch from the planner that moves it (``gen3lite_plan.Planner``: the other three arms at home,
every piece, the table, the rack, the arm's own body). ``viewcheck`` then checks the pose on real pictures.

A pose counts when, from each of the four seats:
- the whole board is in the picture (every place with a piece on it; the rack's 8 corners), 3 % of each half side free,
  and nothing of the arm hides any of it, its fingers wide open (the camera is right beside them: closed, they'd be in
  front of the board);
- the joints stay 5 deg inside Kinova's limits, and the camera, its plug and its collar 10 mm off the arm's own links;
- nothing is touched, and there is a way there from home and back, with room for the fingers to open before the picture
  and to close after it;
- the view is from the arm's own side: at most 65 deg steep (90 = straight down), from the board's centre. Steeper, the
  board is a little bigger in the picture (11 % wider at best), but it's nearly the view from above, turned: the pieces
  show only their tops and the arm's own shadow falls on the board.
The best ones show the most pieces of the arm's own supply: a piece counts when at least 60 % of it is in the picture
with nothing of the arm in front, twice what ``armview`` asks to call it seen; then the least seen of them shows most, in
steps of 10 %, up to 80 %. Among them, the board biggest in the picture; among those within 10 % of it (5 % in width),
the one the arm reaches soonest.
(Changed on 28 Dec, when the collar's real pose came. Before, all of every own piece had to show, and the camera stood in
the upright plane through the base and the centre. The real camera sits between the open fingers, which stand in front of
the outermost slots; from up to 80 mm to one side, turned up to 6 deg, it sees past them.)
The search: a coarse grid, then a fine one around its best pose.

Jenga (``--scene jenga``): the board is the tower with room for 3 more layers on top. Its size in the picture is that of
the bottom layer on the two sides turned to the arm (the tower is turned 45 deg, so each arm has a corner in front), the
smaller of the two: the blocks an arm sees worst. Instead of the 65 deg rule, the camera looks at the top layer from at
least 20 deg above it, so its three places are seen.
(The size was first the outline of the two whole sides. That let in the tower's top, and gave a pose nearly straight
above, where the sides are seen edge-on: changed on 28 Dec after the first pictures.)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from edwin_sim import lookpose as P
from edwin_sim.armview import LOOK_FILE, hull_area, look_trip
from edwin_sim.gen3lite import GRIP_OPEN, rotz

KEEP = 0.97                        # of each half side of the picture
NEAR = 0.90                        # as good as the best: at least this share of its board size
ENOUGH = 60                        # poses worked out before choosing
STEEP = 65.0                       # deg, at most
OWN_SHARE, OWN_MOST = 0.60, 0.80   # of an own piece, in the picture and not hidden: to count, and no better past it
ROOM = 0.010                       # m, between what the gripper carries and the arm's own links
SIDE, TURN = 0.08, 6.0             # m and deg: how far to one side the camera may stand, and how far turned
MORE_LAYERS = 3                    # Jenga: room above the tower
OVER_TOP = 20.0                    # deg, Jenga: the camera above the top layer's far edge, at least


def tower_of(t):
    """(the tower's box (l, l, height with the layers to come), its yaw) of a Jenga scene, or None."""
    j = t.config.get("jenga")
    if not j:
        return None
    return j["l"], j["stand"] + (j["layers"] + MORE_LAYERS) * j["h"], j["yaw"]


def tower_points(t, pos):
    """(the 8 corners of the tower's box, the 6 of its two sides turned to a base at ``pos``)."""
    l, h, yaw = tower_of(t)
    R = rotz(yaw)
    c = np.asarray(t.config["jenga"]["center"], float)
    corners = [np.r_[c, 0.0] + R @ np.array([a * l / 2, b * l / 2, 0.0]) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    near = sorted(corners, key=lambda p: float(np.linalg.norm(p[:2] - np.asarray(pos)[:2])))[:3]
    up = np.array([0.0, 0.0, h])
    return np.array([p + k * up for p in corners for k in (0, 1)]), np.array([p + k * up for p in near for k in (0, 1)])


def low_layer(t, pos):
    """(2, 4, 3): the outline of the bottom layer on each of the two sides turned to a base at ``pos``."""
    _, near = tower_points(t, pos)
    j = t.config["jenga"]
    lo, hi = j["stand"] * np.array([0.0, 0.0, 1.0]), (j["stand"] + j["h"]) * np.array([0.0, 0.0, 1.0])
    a, b, c = near[::2]                                    # the nearest corner, then the two beside it
    return np.array([[a + lo, o + lo, o + hi, a + hi] for o in (b, c)])


def seen_from(t, arm):
    """The points one seat has to see, in its arm's own frame (x ahead of the base, z up): (board (n, 3), what gives
    the board's size in the picture (m, 3), {own piece: (k, 3)}, {own empty slot: (k, 3)})."""
    pos, yaw = t.L.arm_base_pose(arm)
    R = rotz(yaw)
    own = lambda pts: (np.asarray(pts, float) - pos) @ R
    if tower_of(t):
        return own(tower_points(t, pos)[0]), own(low_layer(t, pos)), {}, {}
    size = next(p.size for p in t.pieces.values() if p.movable)
    high = size[0] if len(size) == 2 else size[-1]
    half = max(size[:2]) / 2
    corners = np.array([[a * half, b * half, c * high] for a in (-1, 1) for b in (-1, 1) for c in (0, 1)])
    place = lambda pl: np.r_[pl.xy, pl.z] + corners
    s = np.linspace(-half, half, 5)
    body = np.array([[a, b, c * high] for a in s for b in s for c in (0, 1)])
    filled = lambda pl: np.r_[pl.xy, pl.z] + body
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
    pieces = {pid: own(filled(t.places[t.piece_place(pid)])) for pid, p in t.pieces.items() if p.movable and p.owner == arm}
    full = {t.piece_place(pid) for pid in pieces}
    slots = {i: own(filled(pl)) for i, pl in t.places.items() if pl.kind == "slot" and pl.owner == arm and i not in full}
    return own(board), own(face), pieces, slots


def fixed(t) -> dict:
    """What stands still for the planner: the scene's own fixed parts, and Jenga's tower as one block to stay out of."""
    from edwin_sim.gen3lite_plan import Solid

    if not tower_of(t):
        return t.solids
    l, h, yaw = tower_of(t)
    c = np.asarray(t.config["jenga"]["center"], float)
    return {**t.solids, "the tower": Solid("box", (l, l, h), np.r_[c, h / 2], rotz(yaw))}


def solids(t) -> dict:
    """{piece: its body for the planner}: the discs stand on their edge in the supply (a stand-in table keeps no turn)."""
    from edwin_sim.gen3lite_plan import Solid
    from edwin_sim.moves_gen3 import around

    if tower_of(t):
        return {}
    out = around(t, None)
    for pid, s in out.items():
        if t.pieces[pid].kind == "disc":
            x = np.array([1.0, 0, 0]) if t.places[t.piece_place(pid)].extra.get("axis_x") else np.array([0, 1.0, 0])
            z = np.array([0, 0, 1.0])
            out[pid] = Solid("cylinder", s.size, s.pos, np.column_stack([np.cross(z, x), z, x]))
    return out


def size_in_picture(R, lens, face):
    """The board's share of the picture; of several faces, the smallest one's."""
    return min(hull_area(P.project(R, lens, f)[0]) / 4.0 for f in (face if face.ndim == 3 else [face]))


def _angle_ok(seats, D, x, z, steep, tower):
    if tower is None:
        return math.degrees(math.atan2(z, D - x)) <= steep
    far, top = max(float(s[0][:, 0].max()) for s in seats.values()), tower[1]
    return math.degrees(math.atan2(z - top, far - x)) >= OVER_TOP


def grade(shares) -> tuple:
    """(pieces that count, how much the least seen one shows, in tenths): what to have most of, worst seat first."""
    if not shares or not shares[0]:
        return 0, 0
    return (min(sum(v >= OWN_SHARE for v in s) for s in shares),
            int(10 * min(OWN_MOST, *(min(s) for s in shares)) + 1e-6))


def views_near(at, steps, spans):
    """Every (x, y, z, pitch, yaw) of a grid around ``at``."""
    axes = [c + np.arange(-round(w / s), round(w / s) + 1) * s if s else np.array([c]) for c, s, w in zip(at, steps, spans)]
    return [tuple(float(v) for v in p) for p in np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(at))]


def candidates(seats, D, places, steep=STEEP, tower=None):
    """Every camera place whose picture holds the board from the four seats: [(grade of the own pieces if nothing hid
    them, board's size, (x, y, z, pitch, yaw), flip)], the best first."""
    out = []
    for at in places:
        x, y, z, p, yaw = at
        if not (0.30 <= z <= 0.95 and D - 0.56 <= x <= D + 0.02 and 30.0 <= p <= 90.0 and abs(y) <= SIDE + 1e-9
                and abs(yaw) <= TURN + 1e-9 and _angle_ok(seats, D, x, z, steep, tower)):
            continue
        R, lens = rotz(math.radians(yaw)) @ P.camera_axes(p, False), np.array([x, y, z])
        if not all(P.in_picture(R, lens, s[0], KEEP).all() for s in seats.values()):
            continue
        own = grade([[P.in_picture(R, lens, q, KEEP).mean() for q in s[2].values()] for s in seats.values()])
        size = min(size_in_picture(R, lens, s[1]) for s in seats.values())
        out += [(own, size, at, f) for f in (False, True)]
    return sorted(out, key=lambda c: (-c[0][0], -c[0][1], -c[1]))


class Search:
    """The poses of one table that count, best first (this file's top)."""

    def __init__(self, t, steep=STEEP, say=print):
        from edwin_sim.gen3lite_arm import table_solid
        from edwin_sim.gen3lite_plan import Planner

        L = self.L = t.L
        self.t, self.steep, self.say, self.t0 = t, steep, say, time.time()
        self.seats = {a: seen_from(t, a) for a in L.ARM_DIRS}
        self.arm = P.Arm()
        bases = {a: L.arm_base_pose(a) for a in L.ARM_DIRS}
        self.plans = {a: Planner(a, bases, L.HOME_Q, table_solid(L), fixed(t)) for a in L.ARM_DIRS}
        for pl in self.plans.values():
            pl.hold(None)
            pl.set_pieces(solids(t))
        self.why: dict = {}

    def poses(self, places) -> list:
        """The poses that count among these camera places, all with the best grade found."""
        L, arm = self.L, self.arm
        cs = candidates(self.seats, L.D_ARM, places, self.steep, tower_of(self.t))
        self.say(f"{len(cs)} camera places hold the board ({time.time() - self.t0:.0f} s)")
        good, best = [], (-1, 0)
        for most, size, at, flip in cs:
            if most < best or (most == best and (len(good) >= ENOUGH or size < 0.8 * good[0]["board_share"])):
                break
            R, lens = rotz(math.radians(at[4])) @ P.camera_axes(at[3], flip), np.array(at[:3])
            for q in sorted(arm.solve(lens, R), key=P.strain):
                bad, own, shares = self._look(q, lens, R)
                if not bad and own < best:
                    bad = "less of the own pieces shows"
                go = []
                for pl in self.plans.values() if not bad else ():
                    trip, bad = look_trip(pl, np.asarray(L.HOME_Q, float), q)
                    if trip is None:
                        bad = "no way there: " + bad
                        break
                    go.append(trip[0].duration)
                if bad:
                    self.why[bad] = self.why.get(bad, 0) + 1
                    continue
                if own > best:
                    good, best = [], own
                good.append(self._row(q, at, flip, size, own, shares, max(go)))
                break
        self.say(f"{len(good)} poses worked out ({time.time() - self.t0:.0f} s)")
        return good

    def _look(self, q, lens, R):
        """(why the pose doesn't count, its grade, {seat's own piece or slot: how much of it shows})."""
        arm = self.arm
        arm.fingers(GRIP_OPEN)
        if arm.touching(q) - arm.always:
            return "touches itself", None, None
        if arm.room(q) < ROOM:
            return "the camera is too near the arm", None, None
        for pl in self.plans.values():
            h = pl.hits(q, GRIP_OPEN)
            if h:
                return "; ".join(h), None, None
        arm.fingers(GRIP_OPEN)
        shares = {}
        for a, s in self.seats.items():
            if arm.hidden(q, lens, s[0]).any():
                return "the arm is in front", None, None
            shares[a] = {k: float((P.in_picture(R, lens, v, KEEP) & ~arm.hidden(q, lens, v)).mean()) for k, v in {**s[2], **s[3]}.items()}
        return "", grade([[shares[a][k] for k in s[2]] for a, s in self.seats.items()]), shares

    def _row(self, q, at, flip, size, own, shares, seconds):
        x, y, z, p, yaw = at
        D, deg = self.L.D_ARM, lambda v: round(math.degrees(v), 1)
        return {"q": [round(float(v), 4) for v in q], "q_deg": [deg(v) for v in q], "at": at,
                "own_pieces_seen": own[0], "own_pieces": min(len(s[2]) for s in self.seats.values()),
                "own_pieces_show": {k: round(v, 2) for k, v in shares[1].items() if k in self.seats[1][2]},
                "own_empty_slots_show": {k: round(v, 2) for k, v in shares[1].items() if k in self.seats[1][3]},
                "board_share": round(size, 5), "seconds_one_way": round(seconds, 2), "camera_room_mm": round(1000 * self.arm.room(q), 1),
                "camera_mm_behind_centre": round(1000 * (D - x)), "camera_mm_to_its_left": round(1000 * y), "camera_mm_up": round(1000 * z),
                "pitch_deg": p, "yaw_deg": yaw, "fingers": "high" if flip else "low", "steep_deg": deg(math.atan2(z, D - x))}


def pick(good):
    top = max(g["board_share"] for g in good)
    return min((g for g in good if g["board_share"] >= NEAR * top), key=lambda g: g["seconds_one_way"])


def find(t, steep=STEEP, say=print):
    """(the pose, what was refused and how often)."""
    s = Search(t, steep, say)
    own = s.seats[1][2]                                    # Jenga has no own pieces: no need to stand to one side
    side, turn = (SIDE, TURN) if own else (0.0, 0.0)
    good = s.poses(views_near((0.05, 0.0, 0.62, 60.0, 0.0), (0.04, 0.04, 0.04, 5.0, 6.0), (0.32, side, 0.32, 30.0, turn)))
    if not good:
        return None, s.why
    at = pick(good)["at"]
    say(f"the coarse grid's best: {pick(good)}")
    fine = s.poses(views_near(at, (0.02, 0.02, 0.02, 2.5, 3.0), (0.04, 0.04 if side else 0.0, 0.04, 5.0, 3.0 if turn else 0.0)))
    out = pick(fine or good)
    return dict(out, poses=len(fine or good)), s.why


def main():
    from edwin_game.board import _stand_in

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--config", default="{}")
    ap.add_argument("--steep", type=float, default=STEEP)
    ap.add_argument("--out")
    ap.add_argument("--write", action="store_true", help="put the pose in look_poses.json")
    a = ap.parse_args()
    blocks = {"block_seed": 0} if a.scene.startswith("jenga") else {}
    t = _stand_in(a.scene, json.dumps({"robot": "gen3_lite", **blocks, **json.loads(a.config)}, sort_keys=True))
    best, why = find(t, a.steep, say=lambda s: print(s, flush=True))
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
