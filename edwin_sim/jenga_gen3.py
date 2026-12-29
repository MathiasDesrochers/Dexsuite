"""Jenga with Kinova Gen3 lite arms: take a block out (one finger pushes it, the gripper pulls it), put it on top.

The game's real blocks, 75 x 25 x 15 mm, 18 layers, straight on the table, the tower turned 45 deg (``scenes.JENGA_GEN3``).

- **Push**: the gripper opened wide and tilted, so that one finger alone enters the 15 mm slot behind the block, up to
  27 mm; the other finger stays in front of the tower's face. Nothing is added to the gripper. Each arm pushes from the
  two corners of the table next to it.
- **Pull**: the end that sticks out on the far side is gripped by the block's two long sides, the hand pitched down, and
  drawn out along the block's own axis; the same grip lays it flat on the table.
- **Put on top**: the block is gripped by its two ENDS (75 mm; the gripper opens to 108), so the fingers stay outside the
  tower and a block goes between two others too.
- **Feel**: during the push and the pull the arm looks at the other blocks; if one moves more than ``FEEL_PUSH`` or ``FEEL_TOL`` the block
  is tight: the arm stops, backs off, and the block stays where it is.

Most layers have one block a little shorter than its neighbours, so a loose one: which, and how much, comes from the scene's
seed and changes from tower to tower.

    do_move(arm, block, "out")          # the arm pushes, reaches round and pulls; an arm on the far side pulls if it can't
    do_move(arm, block, "top:<slot>")   # 0..2: completes the top layer, or starts a new one across it
    python -m edwin_sim.jenga_gen3 --paper           # every block, no physics: which arm can push, pull, lay down
    python -m edwin_sim.jenga_gen3 --takes L10b:1,L7a:2 [--top] [--clip DIR]    # takes in physics, a fresh tower each
    python -m edwin_sim.jenga_gen3 --still 30        # the tower alone: how far its blocks move by themselves
    python -m edwin_sim.jenga_gen3 --game --out g.json    # one tower played for as long as it stands
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from edwin_sim import gen3lite as G
from edwin_sim.gen3lite_plan import MARGIN, Planner, Solid, Traj

# One finger into the slot: depth in mm -> [(driven finger angle, the hand's tilt from the push direction in deg, the
# fingertip along the push and the slot's middle across it, mm from the gripper's frame), ...]. From the convex hulls of
# the finger's meshes (what both simulators use): over that depth the finger is 13.1 mm thick at 27 mm, 12.3 at 24, 10.8
# at 18, and 23 mm wide, in a slot of 15 x 25 mm. With the gripper fully open it hangs 41 to 45 mm on one side of the
# slot and 136 on the other, whichever way up suits; the second choice is more compact.
PUSH = {27: [(0.96, 14, 167.6, 29.9)], 24: [(0.96, 12, 166.6, 34.8), (0.68, 16, 169.8, 9.1)],
        18: [(0.96, 10, 165.3, 40.0), (0.44, 18, 167.2, -11.5)]}
DEPTHS = (27, 24, 18)
BEFORE = 0.030         # m: the fingertip waits this far in front of the block's end
PITCHES = (60, 50, 70, 40, 80, 30)   # deg below level, the hand that pulls
PAD_HALF = 0.012       # m: half the fingers' width
TIP_UP = 0.0025        # m: the pads' lowest corner above the block's underside, so that it can be laid on the table
OFF_FACE = 0.0032      # m: the pads off the tower's face
CLEAR = 0.014          # m: pulled until its inner end is this far out of the tower
V_PUSH, V_PULL = 0.030, 0.040        # m/s
FEEL_PUSH = 0.001      # m: another block moving more than this during a push: tight (behind a loose one they move 0.05 mm)
FEEL_TOL = 0.003       # m: the same during a pull, where the grip itself nudges the tower a little
FALL_TOL = 0.020       # m: another block moved more than this: the tower fell (partly)
TOP_GAP = 0.001        # m between two blocks laid side by side on top
STOP_S = 0.15          # s to come to rest when a path is stopped; a finger behind a tight block stops in half of it
BACK = 0.060           # m: the hand comes in, and leaves, along its own fingers


# ====================================================================== planning: MuJoCo only, nothing moves
class TowerPlanner(Planner):
    """The arm's planner, with how near given links may come to given blocks: ``close[(link, block)]`` in metres
    (block "*": any), where ``MARGIN`` is too much (a finger in a slot, a block between two others)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.close: dict = {}

    def hits(self, q, g, skip=(), extra=0.0):
        q = np.asarray(q, float)
        if np.any(q[:6] < self.lo) or np.any(q[:6] > self.hi):
            return ["a joint limit"]
        self._pose(q, g)
        out = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            w1, w2 = self.what[g1], self.what[g2]
            if w1 not in ("me", "held") or (w1 == "me" and w2 == "held"):
                g1, g2, w1, w2 = g2, g1, w2, w1
            a, b = self.link[g1], self.link[g2]
            if w2 == "me":
                if tuple(sorted((a, b))) in self.always:
                    continue
                need = MARGIN["self"]
            elif w1 == "held":
                need = MARGIN["held-table"] if w2 == "table" else max(MARGIN["held"], MARGIN["arm"] if w2 == "arm" else 0.0)
            else:
                need = MARGIN[w2]
            if w2 == "piece":
                if b in skip:
                    continue
                need = self.close.get((a, b), self.close.get((a, "*"), need))
            if c.dist < need + (0.0 if w2 == "table" else extra):
                out.add(f"{a} - {b}")
        return sorted(out)

    def poses(self, pos, R, most=6, tries=12):
        """Different joint poses for the hand at world (pos, R), any heading; the quickest from home first."""
        v = self.base_R.T @ (np.asarray(pos, float) - self.base_pos)
        pan = math.atan2(v[1], v[0])
        rng = np.random.default_rng(0)
        seeds = [np.array([np.clip(pan + dp, self.lo[0], self.hi[0]), a, c, w, e, r]) for dp in (0.0, math.pi)
                 for a, c, w, e, r in ((-0.5, 1.5, 1.57, 1.0, 0), (-0.5, 1.5, -1.57, -1.0, 0), (0.5, 1.5, 1.57, -1.0, 0),
                                       (0.5, 1.5, -1.57, 1.0, 0))][:8]
        seeds += [rng.uniform(self.lo, self.hi) for _ in range(tries)]
        out = []
        for s in seeds:
            q = self.solve(pos, R, s)
            if q is not None and not any(np.max(np.abs(q - o)) < 0.15 for o in out):
                out.append(q)
                if len(out) >= most:
                    break
        return sorted(out, key=lambda q: float(np.max(np.abs(q - self.home) / G.QD_MAX)))


def unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def level(v):
    """A direction laid flat."""
    return unit([v[0], v[1], 0.0])


@dataclass
class Push:
    arm: int
    d: np.ndarray            # the push direction, world
    depth: float             # m, the way the block is to be pushed
    g: float
    go: Traj                 # home to in front of the slot, the gripper closed; it opens there
    push: Traj               # into the slot
    way: list                # the joint poses of ``go``, for the way home
    finger: str = ""


@dataclass
class Pull:
    arm: int
    d: np.ndarray            # the pull direction, world (away from the tower)
    g_open: float
    go: Traj                 # home to around the end that sticks out
    pull: Traj
    carry: Traj              # from out of the tower to the table
    off: Traj                # away, and home
    spot: Solid              # where the block will lie
    pitch: float = 0.0
    note: dict = field(default_factory=dict)


def fingers(side):
    return (f"{side}_finger_dist_link", f"{side}_finger_prox_link")


def push_side(pl: Planner, block: Solid):
    """The direction this arm can push ``block`` in: along its axis, away from the arm."""
    ax = level(block.R[:, 0])
    return ax if float(ax @ (np.asarray(block.pos) - pl.base_pos)) > 0 else -ax


def plan_push(pl: TowerPlanner, tower: dict, pid: str, depth: int = DEPTHS[0]) -> tuple:
    """One finger behind ``pid`` and ``depth`` mm into its slot, from the arm's side. (Push or None, why)."""
    b = tower[pid]
    d = push_side(pl, b)
    up = b.R[:, 2] if b.R[2, 2] > 0 else -b.R[:, 2]
    d3 = unit(d - up * float(d @ up))
    face = np.asarray(b.pos) - d3 * b.size[0] / 2
    pl.hold(None)
    pl.set_pieces(tower)
    why = ""
    found = []
    for (g, deg, along, across), fin, s in itertools.product(PUSH[depth], (1, -1), (1, -1)):
        th = math.radians(deg)
        dd, n = np.array([0, fin * math.sin(th), math.cos(th)]), np.array([0, fin * math.cos(th), -math.sin(th)])
        lp = (dd * along + n * across) * 1e-3
        nw = s * up
        R = np.column_stack([d3, nw, np.cross(d3, nw)]) @ np.column_stack([dd, n, np.cross(dd, n)]).T
        for q in pl.poses(face - d3 * BEFORE - R @ lp, R):
            found.append((float(np.max(np.abs(q - pl.home) / G.QD_MAX)), "left" if fin > 0 else "right", R, lp, q, g))
    if not found:
        return None, f"arm {pl.id}: {pid}'s end is out of reach"
    for _, side, R, lp, q, g in sorted(found, key=lambda f: f[0]):
        pl.close = {(k, "*"): 0.0003 for k in fingers(side)}
        h = pl.hits(q, g, (pid,))
        if h:
            why = why or "in front of the slot: " + "; ".join(h)
            continue
        way, w = pl.line(q, face + d3 * depth * 1e-3 - R @ lp, R, g, (pid,), step=0.004)
        if way is None:
            why = why or "into the slot: " + w
            continue
        pl.close = {}
        h = next((h for h in (pl.hits(q, x) for x in np.linspace(G.GRIP_CLOSED, g, 9)) if h), None)
        if h:
            why = why or "opening in front of the slot: " + "; ".join(h)
            continue
        there, w = pl.connect(pl.home, q, G.GRIP_CLOSED)
        if there is None:
            why = why or "going there: " + w
            continue
        go, w = pl.timed([there], G.GRIP_CLOSED)
        pl.close = {(k, "*"): 0.0003 for k in fingers(side)}
        push, w2 = pl.timed([way], g, (pid,), slow=(1.0, V_PUSH))
        pl.close = {}
        if go is None or push is None:
            why = why or (w or w2)
            continue
        return Push(pl.id, d3, depth * 1e-3, g, go, push, there, side), ""
    pl.close = {}
    return None, f"arm {pl.id}: {why}"


def pads_low(g, pitch):
    """How far the pads' lowest corner is below, and their nearest point to the tower ahead of, the hand's frame, the
    hand pitched ``pitch`` rad down: from the finger meshes' reach and width."""
    tip = G.Grip.tip_z(g)
    return tip * math.sin(pitch) + PAD_HALF * math.cos(pitch), tip * math.cos(pitch) + PAD_HALF * math.sin(pitch)


def spots(d, b: Solid, taken=()):
    """Places on the table for a block pulled out along ``d``: beside the tower, on the way out."""
    side = np.array([-d[1], d[0], 0.0])
    h = b.size[2]
    out = []
    for r in (0.200, 0.225, 0.175, 0.250):
        for o in (0.0, 0.045, -0.045, 0.09, -0.09):
            p = np.r_[(d * r + side * o)[:2], h / 2]
            if all(float(np.linalg.norm(p[:2] - np.asarray(q)[:2])) > 0.06 for q in taken):
                out.append(p)
    return out


def flat(b: Solid):
    """The block's rotation once it lies flat, its heading kept."""
    a = math.atan2(b.R[1, 0], b.R[0, 0])
    return G.rotz(a)


def plan_pull(pl: TowerPlanner, tower: dict, pid: str, d, loose=(), face=None) -> tuple:
    """Grip the end of ``pid`` that sticks out along ``d``, draw it out, lay it on the table, go home.
    ``loose``: blocks already on the table. (Pull or None, why)."""
    b = tower[pid]
    up = b.R[:, 2] if b.R[2, 2] > 0 else -b.R[:, 2]
    d3 = unit(np.asarray(d, float) - up * float(np.asarray(d, float) @ up))
    w = np.cross(up, d3)
    L, W, H = b.size
    others = {k: s for k, s in tower.items() if k != pid}
    if face is None:
        face = far_face(others, b, d3, loose)
    end = float(np.asarray(b.pos) @ d3) + L / 2
    stick = end - face
    if stick < 0.012:
        return None, f"{pid} sticks out only {stick * 1000:.0f} mm"
    why = ""
    hold = [("the held piece", "*"), -0.0012]
    g_hold = G.Grip.angle_for(W, 0.146, 0.158)
    g_open = G.Grip.angle_for(W + 0.012, 0.140, 0.158)
    centre = np.asarray(b.pos, float)
    for pitch in PITCHES:
        a = math.radians(pitch)
        z = -math.cos(a) * d3 - math.sin(a) * up
        low, ahead = pads_low(g_hold, a)
        # the hand's frame: along d3 and up, from the block's middle
        u = face + OFF_FACE + ahead - float(centre @ d3)
        v = -H / 2 + TIP_UP + low
        if face + OFF_FACE + 2 * PAD_HALF * math.sin(a) * 0.35 > end:
            why = why or f"too little sticks out ({stick * 1000:.0f} mm)"
            continue
        p = centre + d3 * u + up * v
        for s in (1, -1):
            y = s * w
            R = np.column_stack([np.cross(y, z), y, z])
            pl.hold(None)
            pl.set_pieces(tower)
            for q in pl.poses(p, R, most=5):
                pl.close = {(k, pid): 0.0002 for side in ("left", "right") for k in fingers(side)}
                h = pl.hits(q, g_open)
                if h:
                    why = why or f"around the end: {'; '.join(h)}"
                    continue
                into, w1 = pl.line(q, p - z * BACK, R, g_open)
                if into is None:
                    why = why or "coming in: " + w1
                    continue
                into = into[::-1]
                held = Solid("box", b.size, R.T @ (centre - p), R.T @ b.R)
                pl.set_pieces(others)
                pl.hold(held)
                pl.close = {tuple(hold[0]): hold[1]}
                travel = L - stick + CLEAR
                out, w1 = pl.line(q, p + d3 * travel, R, g_hold)
                if out is None:
                    why = why or "pulling: " + w1
                    pl.hold(None)
                    continue
                pl.close = {}
                got = _lay(pl, tower, others, pid, b, d3, p + d3 * travel, R, held, out, g_hold, g_open, loose)
                pl.hold(None)
                if isinstance(got, str):
                    why = why or got
                    continue
                carry, off, spot = got
                pl.hold(None)
                pl.set_pieces(tower)
                pl.close = {(k, pid): 0.0002 for side in ("left", "right") for k in fingers(side)}
                go, w1 = pl.connect(pl.home, into[0], g_open)
                go, w1 = pl.timed([go, into], g_open, slow=(0.030, 0.08)) if go is not None else (None, w1)
                pl.close = {}
                if go is None:
                    why = why or "going there: " + w1
                    continue
                pull, w1 = pl.timed([out], None, slow=(1.0, V_PULL))
                return Pull(pl.id, d3, g_open, go, pull, carry, off, spot, pitch,
                            {"stick_mm": round(stick * 1000, 1)}), ""
    pl.close = {}
    pl.hold(None)
    return None, f"arm {pl.id}: {why}"


def _lay(pl, tower, others, pid, b, d3, p0, R0, held, out, g_hold, g_open, loose):
    """From out of the tower to a free place on the table, let go, home. (carry, off, spot) or why not."""
    why = "no free place on the table"
    c0 = p0 + R0 @ held.pos
    taken = [others[k].pos for k in loose if k in others]
    Rf = flat(b)
    turn0 = Rf @ b.R.T                                # levels a block that came out slightly tilted
    for spot in spots(d3, b, taken):
        for turn in (0.0, 0.35, -0.35, 0.7, -0.7):
            Rt = G.rotz(turn) @ turn0
            R1 = Rt @ R0
            c1 = spot + np.array([0, 0, 0.0015])
            p1 = c1 - R1 @ held.pos
            pl.set_pieces(others)
            pl.hold(held)
            q0 = out[-1]
            hover = np.array([0, 0, 0.030])
            way, w = pl.line(q0, p1 + hover, R1, g_hold, step=0.02)
            if way is None:                           # around, by joint moves
                for qh in pl.poses(p1 + hover, R1, most=3):
                    if pl.hits(qh, g_hold):
                        continue
                    way, w = pl.connect(q0, qh, g_hold)
                    if way is not None:
                        break
            if way is None:
                why = "carrying: " + w
                continue
            down, w = pl.line(way[-1], p1, R1, g_hold)
            if down is None:
                why = "laying it down: " + w
                continue
            carry, w = pl.timed([way, down], g_hold, slow=(0.025, 0.08))
            if carry is None:
                why = "carrying: " + w
                continue
            pl.hold(None)
            put = Solid("box", b.size, spot, G.rotz(turn) @ Rf)
            pl.set_pieces({**others, pid: put})
            pl.close = {(k, pid): 0.0002 for side in ("left", "right") for k in fingers(side)}
            away, w = pl.line(down[-1], p1 - R1[:, 2] * BACK, R1, g_open)
            if away is None:
                pl.close = {}
                why = "leaving it: " + w
                continue
            home, w = pl.connect(away[-1], pl.home, g_open)
            off, w = pl.timed([away, home], g_open, slow=(0.030, 0.08)) if home is not None else (None, w)
            pl.close = {}
            if off is None:
                why = "going home: " + w
                continue
            return carry, off, put
    return why


def far_face(others: dict, b: Solid, d3, loose=()):
    """How far along ``d3`` the tower reaches, around the block ``b``: the ends of the blocks beside, above and below."""
    out = -1.0
    for k, s in others.items():
        if k in loose or abs(float(s.pos[2] - b.pos[2])) > 0.045:
            continue
        h = np.asarray(s.size) / 2
        out = max(out, float(s.pos @ d3) + float(np.sum(np.abs(s.R.T @ d3) * h)))
    return out


TILTS = (0, 25, -25, 40, -40)       # deg off straight down, about the block's own axis: how the hand holds a block's ends
END_LOW, END_ROOM = 0.004, 0.008    # m: the pads' lowest corner over the block's underside; each finger's way back from its end
HOVER = 0.060                       # m: over the block, and over its place
LAND = 0.001                        # m: let go this high over where it will rest


@dataclass
class Top:
    arm: int
    g_open: float
    go: Traj                 # home to over the block, the gripper closed; it opens there
    down: Traj
    carry: Traj              # up, over the tower, down onto it
    up: Traj                 # off it; the gripper closes there
    home: Traj
    tilt: float = 0.0

    @property
    def seconds(self):
        return sum(x.duration for x in (self.go, self.down, self.carry, self.up, self.home))


def end_holds(size):
    """Ways to hold a block by its two ends, in the block's own frame (x along it, z up): (hand's rotation, position, tilt)."""
    L, W, H = size
    tip = G.Grip.tip_z(G.Grip.angle_for(L, 0.150, 0.158))
    for deg in TILTS:
        t = math.radians(deg)
        z = np.array([0.0, math.sin(t), -math.cos(t)])
        s = (tip * math.cos(t) + PAD_HALF * math.sin(abs(t)) + END_LOW - H / 2) / math.cos(t)
        for sg in (1.0, -1.0):
            y = np.array([sg, 0.0, 0.0])
            yield np.column_stack([np.cross(y, z), y, z]), -z * s, deg


def _sweep(pl, q, g0, g1, skip=()):
    return next((h for h in (pl.hits(q, x, skip) for x in np.linspace(g0, g1, 9)) if h), None)


def plan_top(pl: TowerPlanner, tower: dict, pid: str, centre, yaw, near=()) -> tuple:
    """Take ``pid`` from where it lies by its two ends and lay it with its middle at ``centre``, its axis at ``yaw``;
    ``near``: the blocks it will touch or stand beside. (Top or None, why)."""
    from edwin_sim.moves_gen3 import _raised_carry, _time

    b = tower[pid]
    others = {k: s for k, s in tower.items() if k != pid}
    L, W, H = b.size
    g_open, g_hold = G.Grip.angle_for(L + 2 * END_ROOM, 0.140, 0.158), G.Grip.angle_for(L, 0.146, 0.158)
    tips = [k for side in ("left", "right") for k in fingers(side)]
    own = {(k, pid): 0.0002 for k in tips}
    by = {**{(k, n): 0.0003 for k in ("the held piece", *tips) for n in near}, **own}
    c0, goal, up = np.asarray(b.pos, float), np.asarray(centre, float) + [0, 0, LAND], np.array([0, 0, HOVER])
    why, slow = "", dict(slow=(0.030, 0.06))

    def no(w):
        nonlocal why
        why = why or w

    try:
        for Rh, ph, deg in end_holds(b.size):
            R0, p0 = b.R @ Rh, c0 + b.R @ ph
            held = Solid("box", b.size, Rh.T @ -ph, Rh.T)
            pl.close = {}
            picks = pl.poses(p0 + up, R0, most=4)
            if not picks:
                no("the block is out of reach")
                continue
            places = [(q, G.rotz(y) @ Rh, goal + G.rotz(y) @ ph) for y in (yaw, yaw + math.pi)
                      for q in pl.poses(goal + G.rotz(y) @ ph + up, G.rotz(y) @ Rh, most=4)]
            if not places:
                no("the place is out of reach")
                continue
            lands, downs = {}, {}
            for _, i, k in sorted((_time(pl.home, a) + _time(a, x[0]) + _time(x[0], pl.home), i, k)
                                  for i, a in enumerate(picks) for k, x in enumerate(places)):
                qa, (qb, R1, p1) = picks[i], places[k]
                if i not in downs:                    # over the block: open, and down around its ends
                    pl.hold(None)
                    pl.set_pieces(tower)
                    pl.close = dict(own)
                    h = _sweep(pl, qa, G.GRIP_CLOSED, g_open)
                    downs[i], w = (None, "; ".join(h)) if h else pl.line(qa, p0, R0, g_open)
                    if downs[i] is None:
                        no("over the block: " + w)
                if k not in lands:                    # down onto the tower with it
                    pl.set_pieces(others)
                    pl.hold(held)
                    pl.close = dict(by)
                    h = pl.hits(qb, g_hold)
                    lands[k], w = (None, "; ".join(h)) if h else pl.line(qb, p1, R1, g_hold)
                    if lands[k] is None:
                        no("over the place: " + w)
                if downs[i] is None or lands[k] is None:
                    continue
                pl.set_pieces(others)
                pl.hold(held)
                pl.close = {}
                lift, w = pl.line(downs[i][-1], p0 + up, R0, g_hold)
                if lift is None:
                    no("lifting: " + w)
                    continue
                way, w = _raised_carry(pl, lift[-1], lands[k][0], g_hold)
                if way is None:
                    no("carrying: " + w)
                    continue
                pl.close = dict(by)
                carry, w = pl.timed([lift, way, lands[k]], g_hold, **slow)
                if carry is None:
                    no("carrying: " + w)
                    continue
                pl.hold(None)
                pl.set_pieces({**others, pid: Solid("box", b.size, np.asarray(centre, float), R1 @ Rh.T)})
                h = _sweep(pl, lands[k][-1], g_hold, g_open)
                off, w = (None, "; ".join(h)) if h else pl.line(lands[k][-1], p1 + up, R1, g_open)
                if off is None:
                    no("leaving it: " + w)
                    continue
                h = _sweep(pl, off[-1], g_open, G.GRIP_CLOSED)
                back, w = (None, "; ".join(h)) if h else pl.connect(off[-1], pl.home, G.GRIP_CLOSED)
                if back is None:
                    no("going home: " + w)
                    continue
                pl.set_pieces(tower)
                pl.close = {}
                there, w = pl.connect(pl.home, qa, G.GRIP_CLOSED)
                if there is None:
                    no("going there: " + w)
                    continue
                go, _ = pl.timed([there], G.GRIP_CLOSED)
                home, _ = pl.timed([back], None)
                down, _ = pl.timed([downs[i]], None, **slow)
                rise, _ = pl.timed([off], None, **slow)
                if go is None:
                    no("going there: the rounded path")
                    continue
                return Top(pl.id, g_open, go, down, carry, rise, home, deg), ""
        return None, why or "no way found"
    finally:
        pl.close = {}
        pl.hold(None)


def planner_for(arm_id, L, solids=None) -> TowerPlanner:
    from edwin_sim.gen3lite_arm import table_solid

    return TowerPlanner(arm_id, {a: L.arm_base_pose(a) for a in L.ARM_DIRS}, L.HOME_Q, table_solid(L), solids or {})


# ====================================================================== the tower as built
def layout_blocks(j, seed=0):
    """Every block of the tower as built: {id: dict(size, pos, yaw, layer, slot)}. The shorter blocks come from the seed;
    never one that the weight of a leaning tower needs under it."""
    rng = np.random.default_rng(1000 + int(seed))
    l, w, h = j["l"], j["w"], j["h"]
    z, out = j["stand"], {}
    for k in range(j["layers"]):
        psi = j["yaw"] + (k % 2) * math.pi / 2
        perp = np.array([-math.sin(psi), math.cos(psi)])
        hs, ws = np.full(3, h), w - np.abs(rng.normal(0.0, 0.00005, 3))
        draw, order, less = rng.random(), rng.permutation(3), rng.uniform(*j["short"])
        if draw < j["loose"]:
            off = float(np.asarray(j["lean_xy"]) @ perp) * (j["layers"] - k) / 2    # the weight above, off this layer's middle
            keep = [i for i in order if not (i == 0 and off < -w / 2 + 0.003) and not (i == 2 and off > w / 2 - 0.003)]
            hs[keep[0]] -= less
        for i in range(3):
            xy = np.asarray(j["center"]) + perp * (i - 1) * (w + j["gap"]) + np.asarray(j["lean_xy"]) * k
            out[f"L{k + 1}{'abc'[i]}"] = {"size": (l, float(ws[i]), float(hs[i])), "yaw": psi, "layer": k, "slot": i,
                                          "pos": (float(xy[0]), float(xy[1]), float(z + hs[i] / 2 - 1e-6))}
        z += float(hs.max()) - 1e-6                   # touching: with a gap, each layer would drop onto the one below
    return out


def paper_tower(j, seed=0) -> dict:
    return {k: Solid("box", b["size"], np.asarray(b["pos"]), G.rotz(b["yaw"])) for k, b in layout_blocks(j, seed).items()}


# ====================================================================== in the sim
def jcfg(t):
    return t.config["jenga"]


def planner(t, arm_id) -> TowerPlanner:
    arm = t.arms[arm_id]
    if not isinstance(arm._planner, TowerPlanner):
        arm._planner = planner_for(arm_id, t.L, t.solids)
    return arm._planner


def blocks_now(t) -> dict:
    from edwin_sim.moves_gen3 import solid_of

    return {pid: solid_of(p) for pid, p in t.pieces.items() if p.kind == "block"}


def loose_blocks(t):
    return [pid for pid, p in t.pieces.items() if p.kind == "block" and getattr(p, "out", False)]


class Eye:
    """Where the tower's blocks are, read at once; how far the farthest has moved since."""

    def __init__(self, t, exclude=()):
        self.t = t
        self.ids = [k for k, p in t.pieces.items() if p.kind == "block" and k not in exclude and not getattr(p, "out", False)]
        self.ix = [int(t.pieces[k].ent.links[0].idx) for k in self.ids]
        self.p0 = self.now()

    def now(self):
        x = self.t.world.scene.rigid_solver.get_links_pos().cpu().numpy().astype(float)
        return x.reshape(-1, 3)[self.ix]

    def moved(self):
        """(m, which block)."""
        m = np.linalg.norm(self.now() - self.p0, axis=1)
        i = int(np.argmax(m))
        return float(m[i]), self.ids[i]


def drive(arm, traj: Traj, look=None, every=5, settle=0.1, stop_s=STOP_S):
    """Play a timed path; ``look()``, every few steps, may give a reason to stop: the arm then slows down on its path
    and rests there. Returns (how much of the path was done, 0 to 1, why it stopped or '')."""
    from edwin_sim.gen3lite_arm import LAG

    dt, T = arm.world.dt, float(traj.t[-1])
    if T <= 0:
        return 1.0, ""
    qd = np.gradient(traj.q, traj.t, axis=0) if len(traj.t) > 2 else np.zeros_like(traj.q)
    s, rate, k, why = 0.0, 1.0, 0, ""
    while s < T - 1e-9:
        if why:
            rate -= dt / stop_s
            if rate <= 0:
                break
        s = min(s + rate * dt, T)
        q = np.array([np.interp(s, traj.t, traj.q[:, i]) for i in range(6)])
        v = np.array([np.interp(s, traj.t, qd[:, i]) for i in range(6)]) * rate
        arm.target = q
        arm.ent.control_dofs_position_velocity(q, v, arm.ja)
        arm._step()
        k += 1
        if k % every == 0 and not why:
            off = arm._watch()
            if off > LAG:
                why = f"held back ({off:.2f} rad off the path)" + arm._touch()
            elif look is not None:
                why = look()
    arm._hold()
    arm._step(int(round(settle / dt)))
    arm._watch()
    return s / T, why


def back_along(arm, pl, traj: Traj, done, speed=0.08):
    """From where a path was left, back to its start."""
    s = done * float(traj.t[-1])
    ts = np.linspace(s, 0.0, max(3, int(s / 0.05)))
    way = [np.array([np.interp(x, traj.t, traj.q[:, i]) for i in range(6)]) for x in ts]
    way[0] = arm.target.copy()
    tr, _ = pl.timed([way], None, slow=(1.0, speed))
    return drive(arm, tr)


def close_up(arm):
    arm.grip(G.GRIP_CLOSED, 0.3, settle=0.05)


def plan_out(t, arm_id, pid, who, depths=DEPTHS):
    """The push, as deep as it goes, with an arm that can draw the block out after it: nothing moves unless both are
    there. (Push or None, that arm, why not)."""
    pl, tower, why = planner(t, arm_id), blocks_now(t), ""
    loose = loose_blocks(t)
    for depth in depths:
        mv, w = plan_push(pl, tower, pid, depth)
        if mv is None:
            why = why or w
            continue
        b = tower[pid]
        then = {**tower, pid: Solid("box", b.size, np.asarray(b.pos) + mv.d * mv.depth, b.R)}
        for a in pull_arms(t, arm_id, mv.d, who):
            pu, w = plan_pull(planner(t, a), then, pid, mv.d, loose)
            if pu is not None:
                return mv, a, ""
            why = why or w
    return None, None, why


def do_push(t, arm_id, pid, mv: Push, tol=FEEL_PUSH):
    """One finger pushes ``pid`` along its axis, away from the arm, then the arm goes home."""
    pl, arm = planner(t, arm_id), t.arms[arm_id]
    b0 = blocks_now(t)[pid]
    eye = Eye(t, (pid,))
    force = [0.0]
    tip = arm.ent.get_link(fingers(mv.finger)[0])

    def look():
        f = tip.get_net_contact_force() if hasattr(tip, "get_net_contact_force") else None
        if f is None:
            f = arm.ent.get_links_net_contact_force()[tip.idx_local]
        force[0] = max(force[0], float(np.linalg.norm(np.asarray(f.cpu().numpy(), float).reshape(-1)[:3])))
        m, k = eye.moved()
        return f"{pid} is tight: {k} moved {m * 1000:.1f} mm with it" if m > tol else ""

    done, why = drive(arm, mv.go, every=10)
    if why:
        arm.go_home()
        return {"ok": False, "reason": f"arm {arm_id} going to {pid}: {why}", "moved": True}
    arm.grip(mv.g, 0.6)
    done, why = drive(arm, mv.push, look, every=2, stop_s=STOP_S / 2)
    m_push, _ = eye.moved()
    back_along(arm, pl, mv.push, done)
    arm.grip(G.GRIP_CLOSED, 0.6, settle=0.05)
    home, _ = pl.timed([mv.way[::-1]], None)
    drive(arm, home, every=10)
    b1 = blocks_now(t)[pid]
    m_end, _ = eye.moved()
    went = float((np.asarray(b1.pos) - np.asarray(b0.pos)) @ mv.d)
    return {"ok": not why, "reason": why or "done", "moved": True, "arm": arm_id, "planned_mm": round(mv.depth * 1000),
            "went_mm": round(went * 1000, 1), "force_n": round(force[0], 2), "finger": mv.finger, "d": mv.d.tolist(),
            "others_mm": [round(m_push * 1000, 2), round(m_end * 1000, 2)]}


def do_pull(t, arm_id, pid, d, tol=FEEL_TOL):
    """The end of ``pid`` that sticks out along ``d`` gripped, the block drawn out and laid on the table."""
    pl, arm, p = planner(t, arm_id), t.arms[arm_id], t.pieces[pid]
    tower = blocks_now(t)
    loose = loose_blocks(t)
    mv, why = plan_pull(pl, tower, pid, d, loose)
    if mv is None:
        return {"ok": False, "reason": why, "moved": False}
    eye = Eye(t, (pid,))
    mm = {}

    def look():
        m, k = eye.moved()
        return f"{pid} is tight: {k} moved {m * 1000:.1f} mm with it" if m > tol else ""

    def quit_(why, open_first=True):
        if open_first:
            arm.let_go(mv.g_open)
        arm.go_home()
        close_up(arm)
        m, _ = eye.moved()
        return {"ok": False, "reason": why, "moved": True, "arm": arm_id, "others_mm": mm | {"end": round(m * 1000, 2)}}

    arm.grip(mv.g_open, 0.3, wait=False)
    done, why = drive(arm, mv.go, every=10)
    if why:
        return quit_("going to it: " + why)
    arm.grip(G.GRIP_CLOSED, 0.6)
    mm["gripped"] = round(eye.moved()[0] * 1000, 2)
    ok, why = arm.holds(p)
    if not ok:
        return quit_(f"grasp of {pid} missed: {why}")
    arm.weld(p)
    done, why = drive(arm, mv.pull, look)
    mm["pulled"] = round(eye.moved()[0] * 1000, 2)
    if why:
        return quit_(why)
    b = blocks_now(t)
    clear = float(np.asarray(b[pid].pos) @ mv.d) - b[pid].size[0] / 2 - far_face({k: s for k, s in b.items() if k != pid}, b[pid], mv.d, loose)
    done, why = drive(arm, mv.carry)
    if why:
        return quit_("carrying: " + why)
    arm.let_go(mv.g_open)
    done, why = drive(arm, mv.off)
    if why:
        arm.go_home()
    close_up(arm)
    t.world.step(20)
    m, _ = eye.moved()
    mm["end"] = round(m * 1000, 2)
    pos, q = p.pose()
    lies = abs(pos[2] - p.size[2] / 2) < 0.004 and abs(G.quat_to_mat(q)[2, 2]) > 0.98
    out = clear > 0.004 and pos[2] < 0.03
    if out:
        p.out = True
    return {"ok": bool(out), "reason": "done" if out else f"{pid} is not out", "moved": True, "arm": arm_id,
            "pitch": mv.pitch, **mv.note, "clear_mm": round(clear * 1000, 1), "flat_on_table": bool(lies),
            "off_spot_mm": round(float(np.linalg.norm(pos[:2] - mv.spot.pos[:2])) * 1000, 1), "others_mm": mm}


def pull_arms(t, arm_id, d, who="alone"):
    """Who may pull, in the order to try. "alone": the pusher first, then the arms on the far side; "two": the far side
    first (the team mate before the others), then the pusher."""
    far = sorted((a for a in t.L.ARM_DIRS if a != arm_id and float(np.dot(np.r_[t.L.ARM_DIRS[a], 0.0], d)) > 0.1),
                 key=lambda a: (not any(a in m and arm_id in m for m in t.teams.values()), a))
    return [arm_id] + far if who == "alone" else far + [arm_id]


def take_out(t, arm_id, pid, who=None):
    """``do_move(arm, block, "out")``."""
    who = who or jcfg(t).get("who", "alone")
    before = {a: x.q() for a, x in t.arms.items()}
    eye = Eye(t, (pid,))
    mv, first, why = plan_out(t, arm_id, pid, who)
    if mv is None:
        return {"ok": False, "moved": False, "pusher": arm_id, "puller": None, "reason": f"{why}; refused before moving"}
    r1 = do_push(t, arm_id, pid, mv)
    res = {"moved": True, "pusher": arm_id, "push": r1}
    r2, puller = None, None
    if r1["ok"]:
        for a in sorted(pull_arms(t, arm_id, mv.d, who), key=lambda a: a != first):
            if a != arm_id:
                t.arms[a].start_path()
            r2 = do_pull(t, a, pid, r1["d"])
            puller = a
            if r2["ok"] or r2["moved"]:
                break
    m, k = eye.moved()
    ok = bool(r2 and r2["ok"])
    why = "push: " + r1["reason"] if not r1["ok"] else ("done" if ok else "pull: " + (r2 or {}).get("reason", "no arm can"))
    bumped = [x for x in t.arms_still(arm_id, before)] if puller in (None, arm_id) else []
    if m > FALL_TOL:
        why += f"; the tower fell ({k} moved {m * 1000:.0f} mm)"
    if bumped:
        why += "; bumped arm " + ", ".join(bumped)
    res.update(ok=ok and m <= FALL_TOL, puller=puller, pull=r2, others_m=round(m, 4), fell=bool(m > FALL_TOL), reason=why)
    if puller not in (None, arm_id):                  # the puller's own joints, for the record and for the real arm
        x = t.arms[puller]
        res["puller_joints"] = joints_seen(x)
        res["puller_path"] = {"arm": puller, "t_s": [round(p_[0], 3) for p_ in x.path],
                              "q_rad": [[round(float(v), 5) for v in p_[1]] for p_ in x.path]} if t.paths else None
    return res


def joints_seen(arm):
    return {"qd_seen": np.round(arm.qd_seen, 3).tolist(), "reach_deg": np.round(arm.reach_deg, 1).tolist(), "lag_rad": round(arm.lag, 4)}


def top_target(t, pid, slot):
    """(middle (3,), yaw, layer, the blocks around it, why not) of top slot ``slot`` for ``pid``: a free slot of the top layer,
    or a new layer across it when it is full."""
    j = jcfg(t)
    now = blocks_now(t)
    tower = {k: s for k, s in now.items() if k != pid and not getattr(t.pieces[k], "out", False)}
    layers = {}
    for k in tower:
        layers.setdefault(t.pieces[k].layer, {})[t.pieces[k].slot] = k
    top = max(layers)
    tl = layers[top]
    pitch = j["w"] + TOP_GAP

    def frame(ids):
        """Middle of a layer, its blocks' axis, its top."""
        ax = level(sum(np.sign(tower[k].R[:, 0] @ tower[ids[0]].R[:, 0]) * tower[k].R[:, 0] for k in ids))
        side = np.array([-ax[1], ax[0], 0.0])
        s0 = np.sign(sum(float((tower[k].pos - np.mean([tower[i].pos for i in ids], axis=0)) @ side) * (t.pieces[k].slot - 1)
                         for k in ids)) or 1.0
        side = side * s0                              # slots 0, 1, 2 along +side
        c = np.mean([tower[k].pos - side * (t.pieces[k].slot - 1) * (j["w"] + j["gap"]) for k in ids], axis=0)
        return c, ax, side, max(float(tower[k].pos[2]) + tower[k].size[2] / 2 for k in ids)

    if len(tl) < 3:
        if slot in tl:
            return None, None, None, (), f"top:{slot} is taken in the top layer (layer {top + 1})"
        under = [k for k in layers.get(top - 1, {}).values()]
        c, ax, side, _ = frame(list(tl.values()))
        zt = max(float(tower[k].pos[2]) + tower[k].size[2] / 2 for k in under) if under else j["stand"]
        # beside its neighbours as they really lie
        s_at = float(c @ side) + (slot - 1) * pitch
        w = t.pieces[pid].size[1]
        lo = [float(tower[k].pos @ side) + tower[k].size[1] / 2 + TOP_GAP + w / 2 for s, k in tl.items() if s < slot]
        hi = [float(tower[k].pos @ side) - tower[k].size[1] / 2 - TOP_GAP - w / 2 for s, k in tl.items() if s > slot]
        if lo and hi:
            s_at = 0.5 * (max(lo) + min(hi))
        elif lo:
            s_at = max(s_at, max(lo))
        elif hi:
            s_at = min(s_at, min(hi))
        m = c + side * (s_at - float(c @ side))
        return (np.array([m[0], m[1], zt + t.pieces[pid].size[2] / 2]), math.atan2(ax[1], ax[0]), top,
                list(tl.values()) + under, "")
    c, ax, side, zt = frame(list(tl.values()))
    m = c + ax * (slot - 1) * pitch                   # across the layer below: its axis is the new layer's side
    return (np.array([m[0], m[1], zt + t.pieces[pid].size[2] / 2]), math.atan2(side[1], side[0]), top + 1,
            list(tl.values()), "")


def put_on_top(t, arm_id, pid, slot):
    """``do_move(arm, block, "top:<slot>")``: a block that was taken out, gripped by its ends and laid on top."""
    pl, arm, p = planner(t, arm_id), t.arms[arm_id], t.pieces[pid]
    goal, yaw, layer, near, why = top_target(t, pid, slot)
    if goal is None:
        return {"ok": False, "reason": why, "moved": False}
    mv, why = plan_top(pl, blocks_now(t), pid, goal, yaw, near)
    if mv is None:
        return {"ok": False, "reason": f"arm {arm_id}: {pid} to top:{slot}: {why}; refused before moving", "moved": False}
    before = {a: x.q() for a, x in t.arms.items()}
    eye = Eye(t, (pid,))
    mm = {}

    def stop(why):
        arm.let_go(mv.g_open)
        arm.go_home()
        close_up(arm)
        t.world.step(20)
        m, k = eye.moved()
        return {"ok": False, "reason": why + (f"; the tower fell ({k} moved {m * 1000:.0f} mm)" if m > FALL_TOL else ""),
                "moved": True, "others_mm": mm | {"end": round(m * 1000, 2)}, "others_m": round(m, 4), "fell": bool(m > FALL_TOL)}

    _, why = drive(arm, mv.go, every=10)
    if why:
        return stop("going to it: " + why)
    arm.grip(mv.g_open, 0.6)
    _, why = drive(arm, mv.down)
    if why:
        return stop("going down to it: " + why)
    arm.grip(G.GRIP_CLOSED, 0.8)
    ok, why = arm.holds(p)
    if not ok:
        return stop(f"grasp of {pid} missed: {why}")
    arm.weld(p)
    _, why = drive(arm, mv.carry, every=10)
    mm["laid"] = round(eye.moved()[0] * 1000, 2)
    if why:
        return stop("carrying: " + why)
    arm.let_go(mv.g_open, 0.5)
    mm["let go"] = round(eye.moved()[0] * 1000, 2)
    _, why = drive(arm, mv.up)
    arm.grip(G.GRIP_CLOSED, 0.6, settle=0.05)
    if not why:
        _, why = drive(arm, mv.home, every=10)
    if why:
        arm.go_home()
    close_up(arm)
    t.world.step(50)
    m, k = eye.moved()
    mm["end"] = round(m * 1000, 2)
    pos, q = p.pose()
    err = float(np.linalg.norm(pos[:2] - goal[:2]))
    tilt = math.degrees(math.acos(float(np.clip(abs(G.quat_to_mat(q)[2, 2]), 0, 1))))
    reasons = []
    if err > 0.008 or abs(pos[2] - goal[2]) > 0.006 or tilt > 10:
        reasons.append(f"{pid} ended {err * 1000:.0f} mm off top:{slot} (z {pos[2] * 1000:.0f} mm, tilted {tilt:.0f} deg)")
    else:
        p.out, p.layer, p.slot = False, layer, slot
    if m > FALL_TOL:
        reasons.append(f"the tower fell ({k} moved {m * 1000:.0f} mm)")
    hit = t.arms_still(arm_id, before)
    if hit:
        reasons.append("bumped arm " + ", ".join(hit))
    return {"ok": not reasons, "reason": "; ".join(reasons) or "done", "moved": True, "error_m": round(err, 4), "layer": layer + 1,
            "tilt_deg": round(tilt, 1), "hand_tilt_deg": mv.tilt, "others_mm": mm, "others_m": round(m, 4), "fell": bool(m > FALL_TOL)}


def reset_tower(t):
    """The tower as built and settled, each block in its own layer and slot again."""
    t.reset(40)
    for pid, p in t.pieces.items():
        if p.kind == "block":
            p.layer, p.slot, p.out = int(pid[1:-1]) - 1, "abc".index(pid[-1]), False


# ====================================================================== checks
def paper(a):
    """Every block of a tower as built, one pusher (the four are the same by symmetry): who can push, pull, lay down."""
    from edwin_sim import layout_gen3_lite as L
    from edwin_sim.scenes import jenga_gen3_config

    j = jenga_gen3_config(dict(json.loads(a.config)), leaning=a.scene == "jenga_leaning")
    tower = paper_tower(j, a.seed)
    pls = {k: planner_for(k, L) for k in L.ARM_DIRS}
    ids = [k for k in tower if int(k[1:-1]) < j["layers"]]
    lo, hi = (int(x) for x in (a.part or f"0:{len(ids)}").split(":"))
    rows, t0 = [], time.time()
    for pid in ids[lo:hi] if not a.top else ():
        row = {"block": pid, "z_mm": round(tower[pid].pos[2] * 1000), "pusher": a.arm, "depth": None, "pull": {}}
        why = ""
        for depth in DEPTHS:
            mv, w = plan_push(pls[a.arm], tower, pid, depth)
            if mv is None:
                why = why or w
                continue
            row.update(depth=depth, push_s=round(mv.go.duration + mv.push.duration, 1))
            moved = {**tower, pid: Solid("box", tower[pid].size, tower[pid].pos + mv.d * mv.depth, tower[pid].R)}
            for k, pl in pls.items():
                pu, w = plan_pull(pl, moved, pid, mv.d)
                row["pull"][k] = [pu.pitch, round(pu.go.duration + pu.pull.duration + pu.carry.duration + pu.off.duration, 1)] if pu else w
            break
        row["why"] = why if row["depth"] is None else ""
        rows.append(row)
        print(json.dumps(row), flush=True)
    top = {}
    if a.top:
        lo = 0
    b = Solid("box", (j["l"], j["w"], j["h"]), np.array([0.141, 0.141, j["h"] / 2]), G.rotz(math.pi / 4))
    zt = max(s.pos[2] + s.size[2] / 2 for s in tower.values())
    if lo == 0:
        for extra in range(0, 10):
            for k in (3, 1):
                mv, w = plan_top(pls[k], {**tower, "X": b}, "X", [0, 0, zt + extra * j["h"] + j["h"] / 2], j["yaw"] + (extra % 2) * math.pi / 2,
                                 [f"L{j['layers']}{c}" for c in "abc"])
                top[f"arm {k}, underside at {1000 * (zt + extra * j['h']):.0f} mm"] = [mv.tilt, round(mv.seconds, 1)] if mv else w
        print(json.dumps(top, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"rows": rows, "top": top, "wall_s": round(time.time() - t0, 1)}, f, indent=1)


class Clip:
    """Frames of the scene while the sim runs, into one mp4: ``every`` steps of 10 ms between frames, played at 25 a second."""

    def __init__(self, t, path, every=8, cam="scene"):
        import imageio

        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.t, self.cam, self.every, self.n, self.on, self.path, self.small = t, cam, every, 0, True, path, []
        self.w = imageio.get_writer(path, fps=25, codec="libx264", quality=7, macro_block_size=8)
        t.world.recorders.append(self.frame)

    def frame(self, k):
        if self.on and k % self.every == 0:
            im = np.asarray(self.t.render(self.cam))[..., :3]
            self.w.append_data(im)
            if self.n % 12 == 0:
                self.small.append(im[::2, ::2].copy())
            self.n += 1

    def close(self):
        import imageio

        self.t.world.recorders.remove(self.frame)
        self.w.close()
        if self.small:                                # a sheet of 16 of its frames, to look at quickly
            f = [self.small[i] for i in np.linspace(0, len(self.small) - 1, 16).astype(int)]
            imageio.imwrite(self.path[:-4] + ".png", np.vstack([np.hstack(f[i:i + 4]) for i in range(0, 16, 4)]))


def side_view(t, pid=None):
    """The scene camera beside the tower, from the corner of the table that sees both ends of ``pid`` (the near corner
    on the left, without one): between two arms, so that neither the one that pushes nor the one that pulls hides it."""
    s = -1.0
    if pid is not None:
        ax = blocks_now(t)[pid].R[:, 0]
        s = -1.0 if ax[0] * ax[1] < 0 else 1.0        # look along the other diagonal
    t.cams["scene"].set_pose(pos=(0.86 * s, -0.86, 0.60), lookat=(0.0, 0.0, 0.13), up=(0.0, 0.0, 1.0))


def build(a, cameras=False):
    from edwin_sim.scene import Table

    t0 = time.time()
    t = Table.build(a.scene, robot="gen3_lite", seed=a.seed, cameras=cameras, scene_res=(1280, 960), **json.loads(a.config))
    print(f"built in {time.time() - t0:.0f} s; tower {max(s.pos[2] + s.size[2] / 2 for s in blocks_now(t).values()) * 1000:.0f} mm high", flush=True)
    return t


def still(a):
    """Check 2: the tower alone, arms at home."""
    t = build(a, cameras=bool(a.clip))
    if a.clip:
        side_view(t)
        t.save("scene", os.path.join(a.clip, f"{a.scene}_{a.seed}_start.png"))
    eye, curve = Eye(t), []
    w0, s0 = time.time(), t.world.t
    while len(curve) * 2 < a.still:
        t.world.step(200)
        m, k = eye.moved()
        curve.append([round(m * 1000, 3), k])
    out = {"scene": a.scene, "seed": a.seed, "still_s": a.still, "moved_mm": curve[-1][0], "block": curve[-1][1], "curve": curve,
           "wall_per_sim_s": round((time.time() - w0) / ((t.world.t - s0) * t.world.dt), 2), "config": {k: v for k, v in jcfg(t).items()}}
    if a.clip:
        t.save("scene", os.path.join(a.clip, f"{a.scene}_{a.seed}_end.png"))
    print(json.dumps(out), flush=True)
    dump(a.out, out)


def dump(path, d):
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path + ".new", "w") as f:
            json.dump(d, f, indent=1)
        os.replace(path + ".new", path)


def one_take(t, pid, arm, who, top=None):
    """A take on the tower as it stands, and the block laid on top after it. A row for the results."""
    w0 = time.time()
    snap = Eye(t, (pid,))
    b = blocks_now(t)[pid]
    jcfg(t)["who"] = who
    r = t.do_move(arm, pid, "out")
    t.world.step(100)
    m, k = snap.moved()
    push, pull = r.get("push") or {}, r.get("pull") or {}
    row = {"scene": t.name, "seed": jcfg(t)["block_seed"], "block": pid, "layer": t.pieces[pid].layer + 1, "slot": "abc"[t.pieces[pid].slot],
           "height_off_mm": round((b.size[2] - jcfg(t)["h"]) * 1000, 3), "arm": arm, "who": who, "puller": r.get("puller"),
           "out": bool(r["ok"]), "standing": bool(m <= FALL_TOL), "others_mm": round(m * 1000, 2), "most": k, "reason": r["reason"],
           "push": {k_: v for k_, v in push.items() if k_ not in ("d", "moved", "ok")}, "pull": {k_: v for k_, v in pull.items() if k_ not in ("moved", "ok")},
           "sim_s": r["sim_s"], "qd_seen": r.get("qd_seen"), "reach_deg": r.get("reach_deg"), "lag_rad": r.get("lag_rad"),
           "puller_joints": r.get("puller_joints")}
    if top is not None and row["out"] and row["standing"]:
        slot, arms = top
        snap = Eye(t, (pid,))
        tried = []
        for x in arms:
            rt = t.do_move(x, pid, f"top:{slot}")
            if rt["moved"]:
                break
            tried.append(rt["reason"])
        t.world.step(100)
        m, k = snap.moved()
        row["top"] = {"arm": x, "slot": slot, "ok": bool(rt["ok"]), "reason": rt["reason"], "refused": tried, "standing": bool(m <= FALL_TOL),
                      "others_mm": round(m * 1000, 2), "error_mm": round(1000 * rt["error_m"], 1) if rt.get("error_m") is not None else None,
                      "by_stage": rt.get("others_mm"), "sim_s": rt["sim_s"], "qd_seen": rt.get("qd_seen"), "reach_deg": rt.get("reach_deg")}
    row["wall_s"] = round(time.time() - w0, 1)
    return row


def takes(a):
    """Checks 3 and 4: takes on a fresh tower each, "L10b:1" (block : arm that pushes; if it can't, the next one), a top
    slot after it if asked."""
    t = build(a, cameras=bool(a.clip))
    rows = []
    for i, item in enumerate(a.takes.split(",")):
        pid, arm = item.split(":")
        arm = int(arm)
        reset_tower(t)
        if a.clip:
            side_view(t, pid)
        clip = Clip(t, os.path.join(a.clip, f"{t.name}_{jcfg(t)['block_seed']}_{pid}_arm{arm}.mp4"), a.every) if a.clip else None
        top = None
        if a.top:
            order = [x for x in (3, 4, 1, 2)]
            top = ((i + a.seed) % 3, order[i % 4:] + order[:i % 4])
        try:
            refused = []
            for x in [arm] + [1 + (arm + n) % 4 for n in range(3)]:       # refused before moving: the next arm tries
                row = one_take(t, pid, x, a.who, top)
                if not row["reason"].endswith("refused before moving"):
                    break
                refused.append(row["reason"])
            row["refused"] = refused
        except Exception as e:                        # the solver gave up: say so, and leave
            row = {"block": pid, "arm": arm, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        finally:
            if clip:
                clip.close()
        rows.append(row)
        print(json.dumps(row), flush=True)
        dump(a.out, {"config": jcfg(t), "rows": rows})
        if "error" in row:
            raise SystemExit(4)


# ====================================================================== a whole game
def spare(t, tower, pid):
    """m: with ``pid`` gone, how far inside each layer's blocks the weight above it stays; the smallest over the layers."""
    layers = {}
    for k, s in tower.items():
        layers.setdefault(t.pieces[k].layer, []).append(k)
    worst = 1.0
    for n in sorted(layers)[:-1]:
        base = [k for k in layers[n] if k != pid]
        if not base:
            return -1.0
        above = [k for m, ks in layers.items() if m > n for k in ks if k != pid]
        v = np.array([np.prod(tower[k].size) for k in above])
        com = (np.array([tower[k].pos for k in above]) * v[:, None]).sum(0) / v.sum()
        ax = level(tower[base[0]].R[:, 0])
        side = np.array([-ax[1], ax[0], 0.0])
        a, w = [float(tower[k].pos @ ax) for k in base], [float(tower[k].pos @ side) for k in base]
        l2, w2 = tower[base[0]].size[0] / 2, tower[base[0]].size[1] / 2
        ca, cs = float(com @ ax), float(com @ side)
        worst = min(worst, cs - (min(w) - w2), max(w) + w2 - cs, ca - (min(a) - l2), max(a) + l2 - ca)
    return worst


def may_take(t, room=0.006):
    """The blocks the game lets a player take (below the highest full layer) that the tower can spare: {id: spare}."""
    tower = {k: s for k, s in blocks_now(t).items() if not getattr(t.pieces[k], "out", False)}
    n = {}
    for k in tower:
        n[t.pieces[k].layer] = n.get(t.pieces[k].layer, 0) + 1
    full = max((x for x, c in n.items() if c == 3), default=0)
    out = {k: spare(t, tower, k) for k in tower if t.pieces[k].layer < full}
    return {k: v for k, v in out.items() if v >= room}


def free_slot(t):
    n = {}
    for p in t.pieces.values():
        if p.kind == "block" and not getattr(p, "out", False):
            n.setdefault(p.layer, set()).add(p.slot)
    top = n[max(n)]
    return next(s for s in (1, 0, 2) if len(top) == 3 or s not in top)


def tower_state(t):
    return {k: {"pos": [float(x) for x in p.pose()[0]], "quat": [float(x) for x in p.pose()[1]], "layer": int(p.layer), "slot": int(p.slot),
                "out": bool(getattr(p, "out", False))} for k, p in t.pieces.items() if p.kind == "block"}


def set_tower(t, state):
    for k, s in state.items():
        p = t.pieces[k]
        p.ent.set_pos(np.array(s["pos"]))
        p.ent.set_quat(np.array(s["quat"]))
        p.ent.zero_all_dofs_velocity()
        p.layer, p.slot, p.out = s["layer"], s["slot"], s["out"]
    t.world.step(20)


def game(a):
    """Check 5: one tower, the arms in turn (1, 2, 3, 4): a block at random among those the tower can spare, out and on top;
    a tight block is left where it is and another one tried. ``--out`` keeps the game: the same command plays on from there,
    ``--minutes`` at a time, until the tower falls or nobody can move."""
    w0 = time.time()
    g = {"scene": a.scene, "seed": a.seed, "who": a.who, "config": json.loads(a.config), "turn": 0, "moves": 0, "over": "", "rows": [], "left": [], "blocks": None}
    if a.out and os.path.exists(a.out):
        with open(a.out) as f:
            g = json.load(f)
    if g["over"]:
        print("GAME OVER", g["over"])
        return
    t = build(a, cameras=bool(a.clip))
    if g["blocks"]:
        set_tower(t, g["blocks"])
    clip = None
    if a.clip:
        side_view(t)
        clip = Clip(t, os.path.join(a.clip, f"game_{a.scene}_{a.seed}_{len(g['rows']):03d}.mp4"), a.every)
    slowest = 0.0
    while not g["over"] and time.time() - w0 + slowest < a.minutes * 60:
        t1 = time.time()
        arm = 1 + g["turn"] % 4
        rng = np.random.default_rng([a.seed, g["turn"], len(g["rows"])])
        can = may_take(t)
        pick = [k for k in rng.permutation(sorted(can)) if f"{k}:{arm}" not in g["left"]]
        row = None
        for pid in pick:
            slot = free_slot(t)
            order = [arm] + [x for x in (3, 4, 1, 2) if x != arm]
            row = one_take(t, str(pid), arm, a.who, (slot, order))
            row.update(turn=g["turn"], spare_mm=round(can[pid] * 1000, 1))
            if row["reason"].endswith("refused before moving"):
                g["left"].append(f"{pid}:{arm}")
                continue
            break
        else:
            g["over"] = f"arm {arm} has no block it can take ({len(can)} the tower can spare)"
            break
        top = row.get("top") or {}
        g["rows"].append(row)
        if not row["standing"] or (top and not top["standing"]):
            g["over"] = "the tower fell: " + (row["reason"] if not row["standing"] else top["reason"])
        elif row["out"] and top.get("ok"):
            g["moves"] += 1
            g["turn"] += 1
            g["left"] = []
        elif row["out"]:                              # out, but not on top: it stays on the table; the game goes on
            g["turn"] += 1
            g["left"] = []
        else:                                         # tight, or the grasp missed: another block
            g["left"].append(f"{row['block']}:{arm}")
        g["blocks"] = tower_state(t)
        g["high_mm"] = round(1000 * max(s.pos[2] + s.size[2] / 2 for s in blocks_now(t).values()))
        slowest = max(slowest, time.time() - t1)
        print(json.dumps({k: row.get(k) for k in ("turn", "block", "arm", "puller", "out", "standing", "others_mm", "spare_mm", "reason", "sim_s", "wall_s")}
                         | {"top": {k: top.get(k) for k in ("ok", "arm", "slot", "others_mm", "error_mm", "reason")} if top else None, "moves": g["moves"], "high_mm": g["high_mm"]}), flush=True)
        dump(a.out, g)
    if clip:
        clip.close()
    dump(a.out, g)
    print("GAME OVER " + g["over"] if g["over"] else "GAME GOES ON", g["moves"], "moves", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", action="store_true")
    ap.add_argument("--still", type=float, default=None)
    ap.add_argument("--takes", default=None)
    ap.add_argument("--who", default="alone", help="alone: the arm that pushed pulls too, another one only if it can't; two: the other way round")
    ap.add_argument("--game", action="store_true", help="one tower played for as long as it stands; --out keeps it")
    ap.add_argument("--minutes", type=float, default=13.0, help="--game: stop there, and play on with the same command")
    ap.add_argument("--top", action="store_true", help="and lay the block on top")
    ap.add_argument("--clip", default=None, help="a folder for the clips")
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--scene", default="jenga")
    ap.add_argument("--config", default="{}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", type=int, default=1)
    ap.add_argument("--part", default=None, help="first:last of the blocks")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.paper:
        paper(a)
    if a.still:
        still(a)
    if a.takes:
        takes(a)
    if a.game:
        game(a)


if __name__ == "__main__":
    main()
