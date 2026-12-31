"""``do_move(arm, piece, to)`` on the real arm: the sim's own planner, the sim's names, no camera.

    t = RealTable({1: link}, {1: place}, {"red1": Block("C2")})
    t.do_move(1, "red1", "C4")                   # {"ok", "reason", ...}

A move is planned whole (``edwin_sim.moves_gen3.plan``), written as the sim writes its joint paths, checked whole by
``guards.py``, then played leg by leg: to the piece, close, carry, open, back to Kinova's Home. ``replay`` plays such a
file, the sim's or ours. ``height``: the same move this much higher, over the table instead of on it.
"""

from __future__ import annotations

import contextlib
import math
import os
import threading
from dataclasses import dataclass, replace

import numpy as np

from edwin_real import model, shape
from edwin_real.guards import Refused
from edwin_real.paths import Path, legs, to_json
from edwin_real.place import Place

DEG = model.DEG
TIP_GAP = 0.010            # m: the fingertips stop this far above the table (4 mm in the sim, which knows its table)
SIDE_GAP = 0.012           # m: the fingers open this much wider than the piece, each side (6 mm in the sim)
LEAN_GAP = 0.008           # m: the same for a hand that leans. It has one way to turn, so on cells of 68 mm its fingers open between a cube and the next
#                            two: 7 mm to its own, 7.5 to theirs (with 12, 11 and under 4)
NEAR = 0.005               # m: the table's margin during a measured move
SQUEEZE = 0.010            # m: the fingers are asked to close this much past the piece's width, no more
WIDTH_OFF = 0.006          # m: what the fingers stopped on may be this much wider or narrower than the piece
AIR = (0.063, 0.043, 0.028)      # m: a move is planned this far from the other arms, the first of these that leaves it a way. The sim keeps
#                                  15 mm: it knows where they are. All moves of the 3x3 and the 4x4 have one at 43 mm (30 Dec 2026)


@dataclass
class Block:
    """A cube at a place of the sim's board, its sides along the table's axes."""

    at: str
    side: float = 0.040


class NoPlan(RuntimeError):
    """The planner found no way. Nothing moved."""


def _sim():
    """S5's planner, told where the arm's model is: asking DexSuite would load PyTorch and a simulator."""
    from edwin_sim import gen3lite, gen3lite_plan, moves_gen3

    if gen3lite.model_source is not _model:
        gen3lite.model_source = _model
        gen3lite.model_path.cache_clear()
    return gen3lite, gen3lite_plan, moves_gen3


def _model() -> str:
    return shape.MODEL


def places() -> dict:
    """The sim's places by name: {name: (x, y)} (m)."""
    from edwin_sim import layout_gen3_lite as L

    out = {k: np.array(v, float) for k, v in L.grid(5).items()}
    for a, sl in L.corner_slots().items():
        out.update({f"s{a}_{k + 1}": np.array(xy, float) for k, xy in enumerate(sl)})
    return out


def table_home() -> np.ndarray:
    """Where the arms of a table for four wait (rad): folded back behind their bases, out of each other's way. Kinova's
    own Home holds the hand out over the middle: fine for one arm, not for four."""
    from edwin_sim import layout_gen3_lite as L

    return np.asarray(L.HOME_Q, float)


_CLASS: dict = {}


def _planner_class():
    """The sim's planner, keeping more air from the other arms than the sim does: ``airs``, tried in that order."""
    P = _sim()[1]
    if P.Planner in _CLASS:
        return _CLASS[P.Planner]

    @contextlib.contextmanager
    def keeping(**air):
        was = {k: P.MARGIN[k] for k in air}
        P.MARGIN.update(air)
        try:
            yield
        finally:
            P.MARGIN.update(was)

    class Planner(P.Planner):
        """``airs``: from the other arms of the game. ``apart``: from the ``fixed`` ones (``others.Others.boxes``)."""

        def __init__(self, airs, apart, *a, **kw):
            from edwin_real.guards import Floor, Guards

            self.airs, self.air, self.apart = tuple(airs), max(airs), max(apart, P.MARGIN["fixed"])
            with keeping(arm=self.air, fixed=self.apart):
                super().__init__(*a, **kw)
            self._low = Guards(camera=True, floor=Floor(np.array([0.0, 0.0, -self.base_pos[2]]))).lowest

        def hits(self, q, g, *a, **kw):
            with keeping(arm=self.air, fixed=self.apart):
                hit = super().hits(q, g, *a, **kw)
            # the guards take the fingers as wide as they go: in a leaning hand they come 2 cm lower than the ones that hold a cube
            return hit or (["the hand - the table"] if self._low(q)[0][0] < NEAR + 0.001 else [])

        def way(self, q0, q1, g, **kw):
            """``connect``, with as much air as leaves it a way."""
            path, why = None, ""
            for self.air in self.airs:
                if self.air > min(self.airs) and (self.hits(q0, g) or self.hits(q1, g)):
                    continue
                path, why = self.connect(q0, q1, g, **kw)
                if path is not None:
                    break
            return path, why

    _CLASS[P.Planner] = Planner
    return Planner


def planner(place: Place, others: dict | None = None, home=None, keep: float = 0.0, beside: tuple = (), lean=0.0):
    """The sim's planner for this arm where it really stands. ``others``: {arm: Place} of the arms that stand by, at
    ``home`` (default: Kinova's Home), where this one goes back too. ``keep``: what the guards keep from them (m): a way nearer
    than that would only be refused. ``beside``: what else stands there and how far to stay from it (``others.Others.boxes``).
    ``lean``: how far the hand leans outward to take a cube and put it down (rad), or the ones it may try in order (``tables.leans``)."""
    P = _sim()[1]
    bases = {p.arm: (p.pos, p.yaw) for p in [place, *(others or {}).values()]}
    table = P.Solid("box", (1.6, 1.6, 0.03), np.array([0.0, 0.0, -0.015]))
    airs = [a for a in AIR if a > keep + 0.002] or [keep + 0.003]
    solids, apart = beside or ({}, 0.0)
    return _planner_class()(airs, apart + 0.002, place.arm, bases, model.HOME if home is None else home, table, solids, lean)


def planner_among(arm, place: Place, known: dict | None = None, home=None, lean=0.0):
    """The planner for this connected arm among those its guards know of. ``known``: {arm: Place} of the ones that wait at ``home``;
    any other is gone around where it is now."""
    o, known = arm.guards.others, known or {}
    return planner(place, known, home, o.keeps(known) if o else 0.0, o.boxes(place, known) if o else (), lean)


def solid(b: Block, height: float = 0.0, spots: dict | None = None):
    _, P, _ = _sim()
    x, y = (spots or places())[b.at]
    return P.Solid("box", (b.side,) * 3, np.array([x, y, height + b.side / 2]))


def plan_move(pl, pid: str, blocks: dict, to: str, now, height: float = 0.0, spots: dict | None = None) -> dict:
    """The whole move as a joint-path file (``paths.check_file``), planned from joint pose ``now``. ``spots``: the board's
    places, {name: (x, y)} (default: the shape board's). Raises ``NoPlan``."""
    G, P, M = _sim()
    where = spots or places()
    if pid not in blocks:
        raise NoPlan(f"there is no piece {pid}; there is {', '.join(sorted(blocks)) or 'none'}")
    if to not in where:
        raise NoPlan(f"there is no place {to}")
    taken = [k for k, b in blocks.items() if b.at == to]
    if taken:
        raise NoPlan(f"{to} is taken by {taken[0]}")
    b = blocks[pid]
    if any(pl.leans):
        grasps = [(v, M.cube_grasp(b.side, 0.0, lean=v, tip_gap=TIP_GAP, side_gap=LEAN_GAP)) for v in pl.leans]
    else:
        g = M.cube_grasp(b.side, 0.0)
        tip = g.up + b.side / 2 - M.TIP_GAP
        z = (max(tip + TIP_GAP - b.side, 0.120), tip - 0.004)
        g = replace(g, up=tip + TIP_GAP - b.side / 2, g_open=G.Grip.angle_for(b.side + 2 * SIDE_GAP, *z),
                    g_hold=G.Grip.angle_for(b.side, *z))
        grasps = [(0.0, g)]
    others = {k: solid(x, height, where) for k, x in blocks.items() if k != pid}
    goal = np.array([*where[to], height + b.side / 2 + M.DROP])
    yaws = [k * math.pi / 2 for k in range(-1, 3)]
    first = ""
    for pl.air, (pl.lean, g) in ((a, x) for a in pl.airs for x in grasps):
        mv, why = M.plan(pl, pid, solid(b, height, where), others, g, goal, yaws, q_start=np.asarray(now, float))
        if mv is not None:
            break
        first = first or why
    else:
        raise NoPlan(first if len(grasps) > 1 else why)
    return _file(pl.id, pid, to, mv, ratio(g.g_open), ratio(g.g_hold), b.side, height)


def ratio(g: float) -> float:
    """Kinova's gripper position (0 open, 1 closed) for the finger joint's angle."""
    G = _sim()[0]
    return float((G.GRIP_OPEN - g) / (G.GRIP_OPEN - G.GRIP_CLOSED))


def _file(arm, pid, to, mv, r_open, r_hold, side, height) -> dict:
    t, q, grip = [], [], []

    def add(tr, r):
        t0 = t[-1] + 0.01 if t else 0.0
        t.extend((tr.t - tr.t[0] + t0).tolist())
        q.extend(np.asarray(tr.q).tolist())
        grip.extend([r] * len(tr.t))

    def work(r):                                   # the arm stands still while the gripper works
        t.append(t[-1] + 0.5)
        q.append(q[-1])
        grip.append(r)

    add(mv.to_piece, r_open)
    work(r_hold)
    add(mv.carry, r_hold)
    work(r_open)
    add(mv.back, r_open)
    return to_json(dict(robot="gen3_lite", arm=arm, piece=pid, to=to, t_s=t, q_rad=q, grip=grip,
                        side_mm=round(1000 * side, 1), height_mm=round(1000 * height, 1)))


AT_HOME = 1.0 * DEG
FINGERS_CLOSED = 0.9       # Kinova's ratio: the planners take the arms that wait with their fingers closed


class RealTable:
    """One arm, or several on one table: then only one moves at a time, and before each move every other one is read: it
    must be home, still, its fingers closed and without a fault."""

    def __init__(self, links: dict, places_: dict, blocks: dict, say=print, spots: dict | None = None, lean: dict | None = None):
        """``links``: {arm: driver.Arm}; ``places_``: {arm: place.Place}; ``blocks``: {piece: Block}; ``spots``: the
        board's places, {name: (x, y)} (default: the shape board's); ``lean``: {arm: how far its hand may lean outward for a cube (rad)}, the square table's."""
        self.links, self.places, self.blocks, self.say, self.spots, self.lean = links, places_, dict(blocks), say, spots, dict(lean or {})
        among = len(links) > 1 or any(x.guards.others for x in links.values())
        self.home = table_home() if among else model.HOME             # one arm among others waits as they do
        self._planners: dict = {}
        self._one = threading.Lock()

    def away(self, arm: int) -> str:
        """Why this arm isn't waiting as it should, or ''."""
        s = self.links[arm].read()
        off = float(np.abs((s.q - self.home + np.pi) % (2 * np.pi) - np.pi).max())
        if s.faults:
            return f"arm {arm} is in fault ({', '.join(s.faults)})"
        if not s.still:
            return f"arm {arm} is moving"
        if off > AT_HOME:
            return f"arm {arm} isn't home ({off / DEG:.0f} deg off)"
        if s.grip < FINGERS_CLOSED:
            return f"arm {arm} waits with its fingers open"
        return ""

    def planner(self, arm: int):
        if arm not in self._planners:
            self._planners[arm] = planner_among(self.links[arm], self.places[arm], {a: p for a, p in self.places.items() if a != arm}, self.home,
                                                self.lean.get(arm, 0.0))
        return self._planners[arm]

    def do_move(self, arm: int, piece: str, to: str, height: float = 0.0, with_block: bool = True, speed: float = 1.0,
                keep: str | None = None) -> dict:
        """The same call as ``edwin_sim.api.do_move``. Never raises for a refusal: it says why. ``with_block`` False: the
        whole move with nothing in the fingers. ``keep``: the joint path is written there."""
        if arm not in self.links:
            return {"ok": False, "reason": f"arm {arm} isn't connected", "moved": False}
        if not self._one.acquire(blocking=False):
            return {"ok": False, "reason": "another arm is moving: one at a time", "moved": False}
        try:
            return self._do_move(arm, piece, to, height, with_block, speed, keep)
        finally:
            self._one.release()

    def _do_move(self, arm, piece, to, height, with_block, speed, keep):
        import json

        link = self.links[arm]
        try:
            for a in self.links:
                why = "" if a == arm else self.away(a)
                if why:
                    raise Refused(why)
            if len(self.links) > 1 and set(self.places) != set(self.links):
                raise Refused("every arm on the table must be connected and have its place")
            d = plan_move(self.planner(arm), piece, self.blocks, to, link.read().q, height, self.spots)
            if keep:
                with open(keep, "w") as f:
                    json.dump(d, f)
            out = replay(link, d, self.places[arm], with_block=with_block, speed=speed, say=self.say)
        except (NoPlan, Refused) as e:
            return {"ok": False, "reason": f"arm {arm}: {piece} to {to}: {e}; refused before moving", "moved": False}
        if out["ok"] and out["moved"] and with_block and not height:
            self.blocks[piece] = replace(self.blocks[piece], at=to)
        if len(self.links) > 1 and out["moved"]:
            link.gripper(1.0)                               # it waits with its fingers closed
        return out


@contextlib.contextmanager
def near_the_table(link, place: Place, needed: float):
    """The guards with this arm's own table, and its margin brought down for one move, if the table was measured."""
    g = link.guards
    old = (g.floor, g.margin)
    g.floor = place.floor()
    if needed < g.margin:
        if not place.measured:
            g.floor = old[0]
            raise Refused("this goes near the table, and nobody has measured where the table is: touch the marks first")
        g.margin = NEAR
    try:
        yield
    finally:
        g.floor, g.margin = old


def prepare(link, d: dict, place: Place, speed: float = 1.0, now=None):
    """Every leg of a joint-path file, checked in one go before the first one moves: [(Path, sent, gripper)], and the
    lowest point (m). Raises ``Refused``. Call inside ``near_the_table``."""
    mv = legs(d)
    out, low, at, grip = [], np.inf, now, mv.info["grip_start"]
    for k, (p, then) in enumerate(mv.legs):
        if p.seconds > 0 or len(p.q) > 1:
            fine, send = link.prepare(p, speed, at, grip)
            low = min(low, float(link.guards.lowest(fine.q)[0].min()))
            at = fine.q[-1]
            out.append((p, fine, then))
        else:
            out.append((p, None, then))
        grip = grip if then is None else then
    return out, low


def replay(link, d: dict, place: Place, with_block: bool = True, speed: float = 1.0, say=print) -> dict:
    """Play a joint-path file. Refused (nothing sent) if it doesn't start where the arm is or a guard says no to any part
    of it. If the fingers close on nothing it opens them, goes back the way it came and says so."""
    import time

    mv = legs(d)
    side = float(d.get("side_mm", 0.0)) / 1000
    now = link.read()
    R = link.guards.lowest(np.vstack([p.q for p, _ in mv.legs]))[0].min()
    with near_the_table(link, place, float(R) + place.pos[2]):
        plan, low = prepare(link, d, place, speed, now.q)
        seconds = sum(f.seconds for _, f, _ in plan if f is not None)
        out = {"ok": True, "reason": "done", "moved": False, "planned_s": round(seconds, 1), "lowest_mm": round(1000 * low, 1)}
        say(f"arm {d['arm']}: {d['piece']} to {d['to']}: checked whole, {len(plan)} legs, {seconds:.0f} s of motion, never "
            f"closer than {1000 * low:.0f} mm to the table")
        if not link.go:
            return dict(out, reason="checked, NOT sent (no --go)")
        t0, holding, faults = time.time(), False, []
        link.gripper(mv.info["grip_start"])
        out["moved"], g = True, mv.info["grip_start"]
        for k, (p, fine, then) in enumerate(plan):
            if fine is not None:
                rep = link.follow(replace_name(p, f"leg {k + 1} of {len(plan)}"), speed)
                faults.append(round(rep.off_path_deg, 1))
            if then is None:
                continue
            if then > g:                                        # closing
                ask = min(then, 1.0) if not side else min(1.0, model.grip_for(max(0.0, side - SQUEEZE)))
                got = link.gripper(ask)
                if with_block:
                    wrong = "" if got["holds"] else "the fingers closed on nothing"
                    if not wrong and side and abs(got["mm"] / 1000 - side) > WIDTH_OFF:
                        wrong = f"the fingers stopped at {got['mm']:.0f} mm, and the piece is {1000 * side:.0f} wide"
                    if wrong:
                        link.gripper(g)
                        link.follow(Path(p.t[-1] - p.t[::-1], p.q[::-1], "back the way it came"), speed)
                        return dict(out, ok=False, reason=f"{wrong}; it opened them and went back", s=round(time.time() - t0, 1))
                    holding = True
            else:
                link.gripper(then)
                holding = False
            g = then
        s = link.read()
        return dict(out, s=round(time.time() - t0, 1), off_path_deg=faults, holding=holding, end_q=np.round(s.q, 4).tolist())


def replace_name(p: Path, name: str) -> Path:
    return Path(p.t, p.q, name, dict(p.info))


# ---- the move in the sim's model: check 4 ----------------------------------------------------------------------------
def contacts(pl, d: dict, blocks: dict, height: float = 0.0, speed: float = 1.0, camera: bool = False,
             guards=None) -> dict:
    """The points really sent to the arm, replayed in the planner's model every half degree: everything it touches or
    comes nearer to than the planner's margins, but the block between its fingers. And the speeds it asks for."""
    from edwin_real import guards as gd
    from edwin_real.paths import Caps, pace, speeds, waypoints

    G, P, M = _sim()
    mv = legs(d)
    pid = d["piece"]
    side = blocks[pid].side
    rest = {k: solid(b, height) for k, b in blocks.items() if k != pid}
    piece = solid(blocks[pid], height)
    goal = np.array([*places()[d["to"]], height + side / 2])
    span = G.GRIP_OPEN - G.GRIP_CLOSED
    g, held, hits, looked, top = G.GRIP_OPEN - mv.info["grip_start"] * span, None, [], 0, {"joint": np.zeros(6), "hand": 0.0,
                                                                                           "accel": np.zeros(6)}
    seconds, trail = 0.0, []
    for k, (p, then) in enumerate(mv.legs):
        fine = pace(p, Caps.slow(speed), camera)
        send = waypoints(fine)
        v = speeds(send, camera)
        top = {"joint": np.maximum(top["joint"], v["joint"]), "hand": max(top["hand"], v["hand"]),
               "accel": np.maximum(top["accel"], v["accel"])}
        n = int(np.ceil(np.abs(np.diff(send.q, axis=0)).max(axis=1).sum() / (0.5 * DEG))) + 1
        t = np.linspace(0, send.seconds, n)
        pl.hold(held)
        pl.set_pieces(dict(rest, **({} if held is not None else {pid: piece})))
        for ti, q in zip(t, send.at(t)):
            looked += 1
            h = pl.hits(q, g)
            if h:
                hits.append((k + 1, round(float(ti), 2), h))
        trail.append((k + 1, seconds, send, g, held is not None))
        seconds += send.seconds
        if then is None:
            continue
        new = G.GRIP_OPEN - then * span
        pos, R = pl.fk(send.q[-1])
        if new < g:                                             # closed: the block goes with the hand
            held = M.held_solid(piece, pos, R)
        elif held is not None:                                  # opened: it stays where it is
            piece = P.Solid("box", (side,) * 3, pos + R @ held.pos, R @ held.R)
            held = None
        g = new
    off = 1000 * (piece.pos - goal)
    return {"hits": hits, "looked": looked, "seconds": seconds, "block_off_mm": np.round(off, 2).tolist(), "joint_deg_s":
            np.round(top["joint"] / DEG, 1).tolist(), "accel_deg_s2": np.round(top["accel"] / DEG, 1).tolist(),
            "hand_mm_s": round(1000 * top["hand"], 1), "trail": trail}


def save(d: dict, path: str):
    import json

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="\n") as f:
        json.dump(d, f)
