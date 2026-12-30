"""The table with three arms: from where the shared arm (2) looks for each of its two players, and whether both players'
pieces can be reached. On paper only: the arm's planner and its camera's numbers, no physics, no picture, no robot.

    python -m edwin_sim.twolooks look --scene tictactoe4 --out look.json          # the two looks, most air first
    python -m edwin_sim.twolooks check --scene tictactoe4 [--looks look.json] [--part look|2|1|3] --out check.json

The numbers it checks are those of ``three_arms.json`` (``--looks`` / ``--waiting f.json``: try others first).
Turned to its right the camera stands on arm 1's side of the board (player 2), to its left on arm 3's (player 4).

Words, fixed before the first run (sheet S17):
- A look counts when the whole board, a piece on every cell (the rack's 8 corners), is in the picture with 3 % of each
  half side free and nothing of the arm in front, the fingers open; the joints 5 deg inside Kinova's limits; the camera
  10 mm off the arm's own links; the planner finds nothing touched; at most 65 deg steep; a way there from home and back.
- "Air" (C2): the smallest distance between the shared arm in its look, its camera and collar included, and the two
  folded arms, a piece on every waiting place and every cell, and the rack. Between the shapes' convex hulls, by ``gap``.
- The board's share: how much of the picture its outline fills (``lookfind.size_in_picture``).
- The two looks are searched together: the same distance, height, tilt and offset on the two sides, so the two players'
  pictures are as good as each other. The place wins whose smaller air, of the two sides, is largest, the board filling
  at least ``SHARE`` of the picture. (The rack stands on the diagonal: its two looks are half a turn apart instead.)
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time

import numpy as np

from edwin_sim import layout_gen3_lite as L
from edwin_sim import lookfind as F
from edwin_sim import lookpose as P
from edwin_sim.gen3lite import GRIP_CLOSED, GRIP_OPEN, rotz

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "three_arms.json")
SHARED, ARMS, PLAYERS = 2, (1, 2, 3), {"right": 2, "left": 4}
SIDE = {"left": 1.0, "right": -1.0}            # the camera's side, in the arm's own frame (y to its left)
SHARE = 0.35
FAR = 0.15                                     # m: more air than this isn't measured


# ====================================================================== the table
def numbers(scene, file=FILE):
    with open(file, encoding="utf-8") as f:
        return json.load(f)["boards"][scene]


def table(scene, waiting):
    """The scene as its builder makes it, with players 2's and 4's waiting places (``waiting``: {"2": [xy], "4": [xy]})
    both at the shared arm. Places ``s2_1``..., ``s4_1``...; arms 1 and 3 keep their nine."""
    from edwin_sim.plancheck_gen3 import PaperTable

    today, order = L.corner_slots, L.C4["supply_slots"]
    slots = {**today(), **{int(k): [tuple(xy) for xy in v] for k, v in waiting.items()}}
    dirs = L.ARM_DIRS[4]
    try:
        L.corner_slots = lambda *a, **k: slots
        L.ARM_DIRS[4] = L.ARM_DIRS[SHARED]     # a disc's flat side turns to the arm that takes it
        L.C4["supply_slots"] = {}              # filled in the order given
        t = PaperTable(scene)
    finally:
        L.corner_slots, L.ARM_DIRS[4], L.C4["supply_slots"] = today, dirs, order
    return t


def planner(t, arm):
    from edwin_sim.gen3lite_arm import table_solid
    from edwin_sim.gen3lite_plan import Planner

    pl = Planner(arm, {a: L.arm_base_pose(a) for a in ARMS}, L.HOME_Q, table_solid(L), t.solids)
    # MuJoCo sorts whole bodies by their own margin first, and the planner only sets its shapes': without this it can
    # miss a part that is near but doesn't touch (found by S16: 14 % of the poses 2 to 60 mm from another arm)
    np.maximum.at(pl.m.body_margin, pl.m.geom_bodyid, pl.m.geom_margin)
    return pl


def everything(t):
    """A piece on every place: {place: Solid}."""
    from edwin_sim.moves_gen3 import resting

    return {k: resting(t, k) for k, p in t.places.items() if p.kind != "column"}


# ====================================================================== the ruler
def hull_points(m, d, g):
    """The corners of a geom's convex shape, in the world."""
    import mujoco

    kind = m.geom_type[g]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        v = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * m.geom_size[g]
    else:
        r, h = m.geom_size[g][:2]
        a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        v = np.array([[r * np.cos(x), r * np.sin(x), z] for x in a for z in (-h, h)])
    return v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]


def gap(A, B, n=300):
    """The distance between the convex hulls of two point sets (the shortest vector of A - B, Wolfe's way)."""
    x = A.mean(0) - B.mean(0)
    x = A[np.argmin(A @ x)] - B[np.argmax(B @ x)]
    S, lam = [x], np.array([1.0])
    for _ in range(n):
        s = A[np.argmin(A @ x)] - B[np.argmax(B @ x)]
        if x @ x - x @ s < 1e-9:
            break
        S.append(s)
        lam = np.r_[lam, 0.0]
        while True:
            M, k = np.array(S), len(S)
            K = np.block([[M @ M.T + 1e-12, np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
            y = np.linalg.lstsq(K, np.r_[np.zeros(k), 1.0], rcond=None)[0][:k]
            if (y > 1e-10).all():
                lam = y
                break
            neg = y <= 1e-10
            th = min(1.0, float(np.min(lam[neg] / np.maximum(lam[neg] - y[neg], 1e-15))))
            lam = (1 - th) * lam + th * y
            keep = lam > 1e-10
            if keep.all():
                break
            S, lam = [v for v, k_ in zip(S, keep) if k_], lam[keep] / lam[keep].sum()
        x = lam @ np.array(S)
        if x @ x < 1e-10:
            return 0.0
    return float(np.linalg.norm(x))


class Air:
    """How far the arm of a planner is from everything that stands around it, but the table under it. Its base doesn't
    count: it never moves."""

    def __init__(self, pl, home, kinds=("arm", "piece", "fixed")):
        self.pl = pl
        pl._pose(home, GRIP_CLOSED)
        self.me = [g for g, w in pl.what.items() if w == "me" and pl.m.geom_contype[g] and pl.link[g] != "base_link"]
        around = [g for g, w in pl.what.items() if w in kinds and pl.d.geom_xpos[g][2] > -1.0]
        self.around = []
        for g in around:
            pts = hull_points(pl.m, pl.d, g)
            c = pts.mean(0)
            self.ids = getattr(self, "ids", []) + [g]
            self.around.append((pl.link[g], pts, c, float(np.linalg.norm(pts - c, axis=1).max())))

    def __call__(self, q, g=GRIP_OPEN, far=FAR):
        """(m, "link - what"), ``far`` at most."""
        pl, best = self.pl, (far, "nothing near")
        pl._pose(np.asarray(q, float), g)
        near = []
        for a in self.me:
            A = hull_points(pl.m, pl.d, a)
            c = A.mean(0)
            r = float(np.linalg.norm(A - c, axis=1).max())
            near += [(float(np.linalg.norm(c - cb)) - r - rb, i, a, A) for i, (_, _, cb, rb) in enumerate(self.around)]
        for low, i, a, A in sorted(near, key=lambda v: v[0]):
            if low >= best[0]:
                break
            v = gap(A, self.around[i][1])
            if v < best[0]:
                best = (v, f"{pl.link[a]} - {self.around[i][0]}")
        return best


    def fast(self, q, g, far):
        """The same by MuJoCo's own distance, for the many poses of a path: ``far`` at most."""
        pl = self.pl
        pl._pose(np.asarray(q, float), g)
        x, r = pl.d.geom_xpos, pl.m.geom_rbound
        out = far
        for a in self.me:
            for b in self.ids:
                if np.linalg.norm(x[a] - x[b]) - r[a] - r[b] < out:
                    out = min(out, pl.mj.mj_geomDistance(pl.m, pl.d, a, b, out, None))
        return out


# ====================================================================== a camera place, on one side
def camera_at(side, r, shift, z, pitch, turn):
    """(lens, axes) in the arm's own frame: ``r`` from the board's centre to that side, ``shift`` farther from the base,
    looking across the board, ``turn`` deg toward the base."""
    s = SIDE[side]
    return np.array([L.D_ARM + shift, s * r, z]), rotz(-s * (math.pi / 2 + math.radians(turn)))


class Side:
    """The shared arm's look to one side."""

    def __init__(self, scene, side, waiting):
        from scipy.spatial import cKDTree

        from edwin_real import model as M

        self.t = t = table(scene, waiting)
        self.side, self.pl = side, planner(t, SHARED)
        self.pl.hold(None)
        self.pl.set_pieces(everything(t))
        self.air = Air(self.pl, np.asarray(L.HOME_Q, float))
        self.one = P.Arm()
        self.board, self.face = F.seen_from(t, SHARED)[:2]
        self.rack = any(p.kind == "column" for p in t.places.values())
        if self.rack:                          # the face turned to the camera, not the one turned to the base
            self.face = self._face()
        self.Tc, self.lens_h = self.one.cam["T"][:3, :3], np.asarray(self.one.cam["lens"], float)
        rng = np.random.default_rng(0)         # starts for the joints: random poses, looked up by where the camera is
        self.lim = P.LIMITS - P.LIMIT_KEEP
        Q = rng.uniform(-self.lim, self.lim, (700_000, 6))
        R, p = M.frames(Q)
        p, Rc = p[:, 5] + R[:, 5] @ self.lens_h, R[:, 5] @ self.Tc
        keep = (p[:, 2] > 0.25) & (p[:, 2] < 1.0) & (Rc[:, 2, 2] > 0.3) & (SIDE[side] * p[:, 1] > -0.05)
        self.Q = Q[keep]
        self.tree = cKDTree(np.hstack([p[keep] / 0.10, Rc[keep][:, :, 0] / 0.35, Rc[keep][:, :, 2] / 0.35]))

    def _face(self):
        g, (pos, yaw) = self.t.config["c4"], L.arm_base_pose(SHARED)
        a = math.radians(g["angle_deg"])
        u, v = np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
        s = 1.0 if self.side == "left" else -1.0                       # v points to arm 3's side
        th, w = g["gap"] + 2 * g["wall_t"], g["width"]
        pts = np.array([x * w / 2 * u + s * th / 2 * v + z * g["height"] * np.array([0, 0, 1.0]) for x in (-1, 1) for z in (0, 1)])
        return (pts - pos) @ rotz(yaw)

    def view(self, at):
        """(share, lens, axes for the two ways up) of a camera place that holds the board, or None."""
        r, shift, z, pitch, turn = at
        lens, Rz = camera_at(self.side, *at)
        d = math.hypot(r, shift)
        if math.degrees(math.atan2(z, d)) > F.STEEP:
            return None
        R = Rz @ P.camera_axes(pitch, False)
        if not P.in_picture(R, lens, self.board, F.KEEP).all():
            return None
        return F.size_in_picture(R, lens, self.face), lens, [(f, Rz @ P.camera_axes(pitch, f)) for f in (False, True)]

    def joints(self, lens, R):
        f = np.r_[lens / 0.10, R[:, 0] / 0.35, R[:, 2] / 0.35]
        Rg = R @ self.Tc.T
        pg, pl, out = lens - Rg @ self.lens_h, self.pl, []
        for i in self.tree.query(f, k=10)[1]:
            q = pl.solve(pl.base_pos + pl.base_R @ pg, pl.base_R @ Rg, self.Q[i])
            if q is not None and np.all(np.abs(q) <= self.lim) and not any(np.max(np.abs(q - o)) < 0.05 for o in out):
                out.append(q)
        return out

    def refuse(self, q, lens):
        one = self.one
        one.fingers(GRIP_OPEN)
        if one.touching(q) - one.always:
            return "touches itself"
        if one.room(q) < F.ROOM:
            return "the camera is too near the arm"
        h = self.pl.hits(q, GRIP_OPEN)
        if h:
            return "touches " + ", ".join(sorted({x.split(" - ")[1] for x in h}))
        one.fingers(GRIP_OPEN)
        if one.hidden(q, lens, self.board).any():
            return "the arm is in front of the board"
        return ""

    def best(self, at, why):
        """Every way to hold the camera there that counts, the most air first (the way there isn't looked for yet)."""
        v = self.view(at)
        if v is None:
            return []
        out = []
        for flip, R in v[2]:
            qs = self.joints(v[1], R)
            if not qs:
                why["no joint angles reach it"] = why.get("no joint angles reach it", 0) + 1
            for q in qs:
                bad = self.refuse(q, v[1])
                if bad:
                    why[bad] = why.get(bad, 0) + 1
                    continue
                a, what = self.air(q)
                out.append({"q": q.tolist(), "flip": flip, "air": a, "nearest": what, "share": float(v[0])})
        return sorted(out, key=lambda k: -k["air"])

    def trip(self, q):
        """((seconds there, the least air on the way and to what), why not)."""
        from edwin_sim.armview import look_trip

        go, bad = look_trip(self.pl, np.asarray(L.HOME_Q, float), np.asarray(q, float))
        if go is None:
            return None, bad
        return (go[0].duration, go[1].duration, min((self.air(v, GRIP_CLOSED) for v in go[0].q[::12]), key=lambda x: x[0])), ""

    def places_seen(self, q, at):
        """{waiting place: how much of a piece there is in the picture with nothing of the arm in front}."""
        lens, Rz = camera_at(self.side, *at)
        R = Rz @ P.camera_axes(at[3], False)
        pos, yaw = L.arm_base_pose(SHARED)
        self.one.fingers(GRIP_OPEN)
        out = {}
        for k, s in everything(self.t).items():
            if self.t.places[k].kind != "slot":
                continue
            h = s.half() if s.shape == "box" else np.array([s.size[0] / 2, s.size[0] / 2, s.size[1] / 2])
            g = np.linspace(-1, 1, 5)
            pts = np.array([[a, b, c] for a in g for b in g for c in (-1, 1) if s.shape == "box" or math.hypot(a, b) <= 1.01]) * h
            pts = (pts @ s.R.T + s.pos - pos) @ rotz(yaw)
            out[k] = float((P.in_picture(R, lens, pts, F.KEEP) & ~self.one.hidden(np.asarray(q), lens, pts)).mean())
        return out

    def arms_in_front(self, q, at):
        """Board points with a folded arm between them and the lens."""
        import mujoco

        pl, (pos, yaw) = self.pl, L.arm_base_pose(SHARED)
        lens, _ = camera_at(self.side, *at)
        lens, pts = pos + rotz(yaw) @ lens, pos + self.board @ rotz(yaw).T
        pl._pose(np.asarray(q, float), GRIP_OPEN)
        n = 0
        for g, w in pl.what.items():
            if w != "arm":
                continue
            for p in pts:
                v = p - lens
                if pl.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    d = mujoco.mj_rayMesh(pl.m, pl.d, g, lens, v, None)
                else:
                    d = mujoco.mju_rayGeom(pl.d.geom_xpos[g], pl.d.geom_xmat[g], pl.m.geom_size[g], lens, v, pl.m.geom_type[g], None)
                n += 0 <= d < 1.0
        return n


# ====================================================================== the search
def grid(at=None, fine=False):
    if at is None:
        ax = [np.arange(0.08, 0.441, 0.02), np.arange(-0.12, 0.121, 0.04), np.arange(0.30, 0.701, 0.02),
              np.arange(35.0, 90.1, 2.5), (-6.0, 0.0, 6.0)]
    else:
        st = (0.01, 0.01, 0.01, 2.5, 3.0) if fine else (0.02, 0.02, 0.02, 2.5, 3.0)
        n = (1, 1, 1, 1, 1) if fine else (1, 1, 1, 2, 1)
        ax = [c + s * np.arange(-k, k + 1) for c, s, k in zip(at, st, n)]
    return [tuple(round(float(v), 4) for v in p) for p in np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 5)]


_S: dict = {}


def _start(scene, waiting):
    _S.update(scene=scene, waiting=waiting)


def _side(side):
    if side not in _S:
        _S[side] = Side(_S["scene"], side, _S["waiting"])
    return _S[side]


def _work(job):
    side, places, share = job
    s, why, out = _side(side), {}, {}
    for at in places:
        v = s.view(at)
        if v is not None and v[0] >= share:
            b = s.best(at, why)
            if b:
                out[at] = b
    return side, out, why


def _finish(job):
    side, at, looks = job
    s, last, ways = _side(side), "no pose", []
    for k in looks[:6]:                        # as good as the most air (10 mm): the one it reaches soonest
        if ways and k["air"] < ways[0][0]["air"] - 0.010:
            break
        go, last = s.trip(k["q"])
        if go is not None:
            ways.append((k, go))
    for k, go in sorted(ways, key=lambda v: v[1][0]):
        seen = s.places_seen(k["q"], at)
        return dict(k, at=at, seconds_there=go[0], seconds_back=go[1], air_on_the_way=go[2][0], nearest_on_the_way=go[2][1],
                    places_seen=seen, board_points_behind_folded_arms=s.arms_in_front(k["q"], at)), ""
    return None, last


def twin(scene, at):
    """The other side's place: mirrored; for the rack half a turn away."""
    return at if scene != "connect4" else (at[0], -at[1], at[2], at[3], -at[4])


def search(scene, waiting, share, pool, say):
    def both(places):
        chunks = [places[i::4] for i in range(4)]
        res = pool.map(_work, [(s, [twin(scene, at) if s == "left" else at for at in c], share) for c in chunks for s in SIDE], chunksize=1)
        got, why = {"left": {}, "right": {}}, {"left": {}, "right": {}}
        for side, out, w in res:
            got[side].update(out)
            for k, v in w.items():
                why[side][k] = why[side].get(k, 0) + v
        ok = [(min(got["right"][at][0]["air"], got["left"][twin(scene, at)][0]["air"]), at) for at in got["right"]
              if twin(scene, at) in got["left"]]
        ok.sort(key=lambda v: (-round(v[0], 4), v[1]))
        return ok, got, why

    def finish(ok, got, most=12):
        for air, at in ok[:most]:
            jobs = [("right", at, got["right"][at]), ("left", twin(scene, at), got["left"][twin(scene, at)])]
            r, l = pool.map(_finish, jobs, chunksize=1)
            if r[0] and l[0]:
                return min(r[0]["air"], l[0]["air"]), at, {"right": r[0], "left": l[0]}
            say(f"  {at}: air {1000 * air:.0f} mm, but no way there: {r[1] or l[1]}"[:260])
        return None

    ok, got, why = both(grid())
    say(f"coarse: right {len(got['right'])} places, left {len(got['left'])}, both {len(ok)}; best {[(round(1000 * a), at) for a, at in ok[:3]]}")
    say(f"  refused right {sorted(why['right'].items(), key=lambda v: -v[1])[:5]}")
    say(f"  refused left  {sorted(why['left'].items(), key=lambda v: -v[1])[:5]}")
    top = finish(ok, got)
    alone = {s: sorted(((round(1000 * v[0]["air"]), round(v[0]["share"], 3), at) for at, v in got[s].items()), reverse=True)[:5] for s in SIDE}
    if top is None:
        return None, why, alone
    for fine in (False, True):
        say(f"  now {1000 * top[0]:.1f} mm at {top[1]}, share {top[2]['right']['share']:.3f} / {top[2]['left']['share']:.3f}")
        ok, got, _ = both(grid(top[1], fine))
        better = finish(ok, got)
        if better and better[0] > top[0]:
            top = better
    say(f"  end {1000 * top[0]:.1f} mm at {top[1]}, share {top[2]['right']['share']:.3f} / {top[2]['left']['share']:.3f}")
    return top, why, alone


def main_look(a, say):
    if a.scene == "connect4":
        raise SystemExit("the rack's looks are lower than this grid: python -m edwin_sim.twolooks_rack")
    waiting = json.load(open(a.waiting)) if a.waiting else numbers(a.scene)["waiting"]
    with mp.get_context("spawn").Pool(a.jobs, _start, (a.scene, waiting)) as pool:
        top, why, alone = search(a.scene, waiting, a.share, pool, say)
    out = {"scene": a.scene, "share_at_least": a.share, "looks": top and top[2], "refused": why, "best_of_each_side_alone": alone}
    for side, k in (top[2] if top else {}).items():
        say(f"{side}: air {1000 * k['air']:.1f} mm ({k['nearest']}), on the way {1000 * k['air_on_the_way']:.0f} ({k['nearest_on_the_way']}), "
            f"share {k['share']:.3f}, {k['seconds_there']:.1f} s there, q {np.round(np.degrees(k['q']), 1).tolist()}, "
            f"seen {({p: round(v, 2) for p, v in k['places_seen'].items() if v >= 0.05 and p[1] in '24'})}")
    if not top:
        say(f"no pair of looks; each side alone: {alone}")
    return out


# ====================================================================== the checks
def _moves(job):
    scene, waiting, arm, owner, slots = job
    from edwin_sim.moves_gen3 import plan, resting, spec, stand_of

    t = table(scene, waiting)
    pl, rows = planner(t, arm), []
    air = Air(pl, np.asarray(L.HOME_Q, float), ("arm",))
    pid = next(k for k, p in t.pieces.items() if p.movable)
    board = [k for k, p in t.places.items() if p.kind != "slot"]
    for s in slots:
        for b in board:
            piece = resting(t, s)
            others = {f"the piece on {k}": resting(t, k) for k, p in t.places.items() if k not in (s, b) and p.kind != "column"}
            grasp, goal, yaws, over = spec(t, pid, b, piece)
            mv, why = plan(pl, pid, piece, others, grasp, goal, yaws, over, stand=stand_of(t, s))
            row = {"player": owner, "arm": arm, "from": s, "to": b, "s": mv and round(mv.seconds, 1), "why": why[:240]}
            if mv:                             # the planner's yes, measured again: the least air to the two folded arms
                least, worst = 0.05, None
                for tr, g in ((mv.to_piece, grasp.g_open), (mv.carry, grasp.g_hold), (mv.back, grasp.g_open)):
                    last = None
                    for q in tr.q:
                        if last is None or np.max(np.abs(q - last)) > 0.06:
                            last, v = q, air.fast(q, g, least)
                            if v < least:
                                least, worst = v, (q, g)
                true = air(*worst, 0.08) if worst else (0.05, "nothing near")
                row.update(air_mm=round(1000 * true[0], 1), nearest=true[1], air_fast_mm=round(1000 * least, 1))
            rows.append(row)
    return rows


def main_check(a, say):
    nums = numbers(a.scene)
    waiting = json.load(open(a.waiting)) if a.waiting else nums["waiting"]
    out = {"scene": a.scene, "waiting": waiting}
    parts = a.part.split(",")
    if "look" in parts:
        looks = json.load(open(a.looks))["looks"] if a.looks else nums["looks"]
        for side, k in looks.items():
            q = np.asarray(k.get("q") or k["q_rad"], float)
            s = Side(a.scene, side, waiting)
            lens, T = s.one.camera(q)
            R = T[:3, :3]
            own = s.board
            s.one.fingers(GRIP_OPEN)
            gone = int((~P.in_picture(R, lens, own, F.KEEP) | s.one.hidden(q, lens, own)).sum())
            go, bad = s.trip(q)
            air, what = s.air(q)
            row = {"board_points_missing": gone, "of": len(own), "refused": s.refuse(q, lens), "air_mm": round(1000 * air, 1), "nearest": what,
                   "share": round(F.size_in_picture(R, lens, s.face), 3), "trip": go and [round(go[0], 1), round(go[1], 1)], "no_trip": bad,
                   "air_on_the_way_mm": go and round(1000 * go[2][0], 1), "nearest_on_the_way": go and go[2][1]}
            out.setdefault("looks", {})[side] = row
            say(f"{side}: {json.dumps(row)}")
    t = table(a.scene, waiting)
    jobs = []
    for owner in (1, 2, 3, 4):
        if str(owner) not in parts:
            continue
        slots = [k for k, p in t.places.items() if p.kind == "slot" and p.owner == owner]
        n = min(a.jobs, len(slots))
        jobs += [(a.scene, waiting, SHARED if owner == 4 else owner, owner, slots[i::n]) for i in range(n)]
    if jobs:
        with mp.get_context("spawn").Pool(a.jobs) as pool:
            rows = [r for rs in pool.map(_moves, jobs, chunksize=1) for r in rs]
        out["moves"] = rows
        for owner in sorted({r["player"] for r in rows}):
            mine = [r for r in rows if r["player"] == owner]
            bad = [r for r in mine if r["s"] is None]
            say(f"player {owner} (arm {mine[0]['arm']}): {len(mine) - len(bad)}/{len(mine)} moves planned, "
                f"{len({r['from'] for r in mine})} places, longest {max((r['s'] for r in mine if r['s']), default=0)} s, "
                f"least air to a folded arm {min(((r['air_mm'], r['nearest'], r['from'], r['to']) for r in mine if r['s']), default=None)} (50 = more)"
                + (f"; places that fail: {({s: sum(r['from'] == s for r in bad) for s in sorted({r['from'] for r in bad})})}" if bad else ""))
            for r in bad[:6]:
                say(f"   {r['from']} -> {r['to']}: {r['why'][:150]}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("look", "check"))
    ap.add_argument("--scene", required=True)
    ap.add_argument("--share", type=float, default=SHARE, help="look: the least the board may fill of the picture")
    ap.add_argument("--waiting", help="a file with {\"2\": [[x, y]...], \"4\": [...]} instead of three_arms.json's")
    ap.add_argument("--looks", help="check: a file written by ``look`` instead of three_arms.json's")
    ap.add_argument("--part", default="look,1,2,3,4", help="check: look, and the players whose moves are planned")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    say = lambda s: print(f"[{time.time() - t0:4.0f} s] {s}", flush=True)
    out = (main_look if a.what == "look" else main_check)(a, say)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", newline="\n") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
