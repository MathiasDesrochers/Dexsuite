"""``plancheck`` for the Gen3 lite: every move planned exactly as ``moves_gen3.run_move`` plans it, no physics.

    python -m edwin_sim.plancheck --robot gen3_lite --scene shape --cells [--crowded] [--jobs 4] [--out f.json]
    python -m edwin_sim.plancheck --robot gen3_lite --scene shape --cells --set D_ARM=0.33 --set BASE_Z=0.03

The scene comes from the scene builders themselves, with a stand-in for Genesis: places, pieces and fixed parts can't
differ from the simulated ones. ``--crowded``: a piece on every other place, the most a game can put in the way (without
it: only the piece that moves). ``--set``: try another value of the layout, on paper.

``--cells``: per arm and board place, a piece brought there from one of the arm's three nearest supply slots, and (cubes)
taken back; from every own slot, one move to the board. Without it: ``--limit`` random (arm, from, to) moves an arm.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import random
import time

import numpy as np

from edwin_sim import gen3lite as G
from edwin_sim import layout_gen3_lite as LG
from edwin_sim import scenes
from edwin_sim.gen3lite_arm import table_solid
from edwin_sim.gen3lite_plan import Planner, Solid
from edwin_sim.moves_gen3 import plan, spec
from edwin_sim.scene import Piece, Table


class _Nothing:
    """Stands in for Genesis: takes every call, does nothing."""

    def __getattr__(self, _):
        return self

    def __call__(self, *a, **k):
        return self


class PaperPiece(Piece):
    at = None

    def pose(self):
        return self.at


class PaperTable(Table):
    """A scene's places, pieces (where the build puts them) and fixed parts."""

    def __init__(self, name, **config):
        super().__init__(name, dict(config, robot="gen3_lite"))
        getattr(scenes, "build_" + scenes.BUILDERS[name])(self, _Nothing(), _Nothing(), **config)
        self._load_reach()

    def add_piece(self, gs, sc, pid, kind, color, size, pos, euler=(0, 0, 0), owner=None, team=None, movable=True, **_):
        p = PaperPiece(pid, kind, color, size, None, owner, team, movable)
        x, y, z = (math.radians(a) for a in euler)
        R = (np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
             @ np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]]) @ G.rotz(z))
        p.at = (np.asarray(pos, float), G.mat_to_quat(R))
        self.pieces[pid] = p
        return p

    def add_marker(self, *a, **k):
        return None

    def planner(self, arm):
        L = self.L
        return Planner(arm, {a: L.arm_base_pose(a) for a in L.ARM_DIRS}, L.HOME_Q, table_solid(L), self.solids)

    def solid_at(self, place) -> Solid:
        """The scene's movable piece, standing on ``place`` as the build or a move would leave it."""
        p, pl = next(q for q in self.pieces.values() if q.movable), self.places[place]
        if p.kind == "disc":
            ax = np.array([1.0, 0.0, 0.0]) if pl.extra.get("axis_x") else np.array([0.0, 1.0, 0.0])
            side = np.array([0.0, 0.0, 1.0])
            return Solid("cylinder", p.size[:2], np.r_[pl.xy, p.size[0] / 2], np.column_stack([side, np.cross(ax, side), ax]))
        return Solid("box", p.size, np.r_[pl.xy, pl.z + p.size[2] / 2])


def one(t, pl, src, dst, crowded):
    """(seconds of the move or None, why)."""
    pid = next(k for k, p in t.pieces.items() if p.movable)
    piece = t.solid_at(src)
    others = {}
    if crowded:
        others = {f"the piece on {k}": t.solid_at(k) for k, p in t.places.items()
                  if k not in (src, dst) and p.kind != "column"}
    grasp, goal, yaws, over = spec(t, pid, dst, piece)
    mv, why = plan(pl, pid, piece, others, grasp, goal, yaws, over)
    return (mv.seconds, "") if mv else (None, why)


def cells(t, arm, crowded, tries=3):
    pl = t.planner(arm)
    own = [k for k, p in t.places.items() if p.kind == "slot" and p.owner == arm]
    board = [k for k, p in t.places.items() if p.kind != "slot"]
    column = t.places[board[0]].kind == "column"

    def near(xy):
        return sorted(own, key=lambda s: (round(float(np.linalg.norm(t.places[s].xy - xy)), 4), s))[:tries]

    def first(ps):
        why = ""
        for s, d in ps:
            sec, w = one(t, pl, s, d, crowded)
            if sec is not None:
                return True, round(sec, 1), ""
            why = why or f"{s} -> {d}: {w}"[:240]
        return False, None, why

    rows = []
    for b in board:
        xy = t.places[b].xy
        put, sp, why = first([(s, b) for s in near(xy)])
        take, st, wt = (None, None, "") if column else first([(b, s) for s in near(xy)])
        rows.append({"arm": arm, "place": b, "put": put, "take": take, "put_s": sp, "take_s": st, "why": why or wt})
    for i, s in enumerate(own):
        mid = [board[(i + k * (len(board) // 3 + 1)) % len(board)] for k in range(tries)]
        ok, sec, why = first([(s, d) for d in mid])
        rows.append({"arm": arm, "slot": s, "ok": ok, "s": sec, "why": why})
    return rows


def moves(t, arm, crowded, limit, seed):
    pl, rng = t.planner(arm), random.Random(seed * 10 + arm)
    can = [k for k in t.places if t.can_reach(arm, k)]
    mine = [k for k in can if t.places[k].kind != "slot" or t.places[k].owner == arm]
    src = [k for k in can if t.places[k].kind != "column"]
    if t.name == "connect4":
        src = [k for k in src if t.places[k].kind == "slot"]
    ps = [(s, d) for s in src for d in mine if s != d]
    if limit and len(ps) > limit:
        ps = rng.sample(ps, limit)
    rows = []
    for s, d in ps:
        sec, why = one(t, pl, s, d, crowded)
        rows.append({"arm": arm, "from": s, "to": d, "ok": sec is not None, "s": sec and round(sec, 1), "why": why[:240]})
    return rows


def _work(job):
    scene, arm, sets, crowded, do_cells, limit, seed = job
    apply_sets(sets)
    t = PaperTable(scene)
    return cells(t, arm, crowded) if do_cells else moves(t, arm, crowded, limit, seed)


def apply_sets(sets):
    for s in sets or ():
        k, v = s.split("=", 1)
        v = json.loads(v)
        at, keys = LG, k.split(".")
        if len(keys) == 1:
            if not hasattr(LG, k):
                raise SystemExit(f"no {k} in the layout")
            setattr(LG, k, v)
            continue
        at = getattr(LG, keys[0])
        for x in keys[1:-1]:
            at = at[int(x) if x.isdigit() else x]
        at[int(keys[-1]) if keys[-1].isdigit() else keys[-1]] = v


def main(a):
    arms = [int(x) for x in a.arms.split(",")]
    t0 = time.time()
    jobs = [(a.scene, arm, a.set, a.crowded, a.cells, a.limit, a.seed) for arm in arms]
    with mp.get_context("spawn").Pool(min(a.jobs, len(jobs))) as pool:
        res = pool.map(_work, jobs, chunksize=1)
    tag = {"scene": a.scene, "set": a.set or [], "crowded": a.crowded}
    for arm, rows in zip(arms, res):
        if a.cells:
            board, slots = [r for r in rows if "place" in r], [r for r in rows if "slot" in r]
            s = [r[k] for r in board for k in ("put_s", "take_s") if r[k]] + [r["s"] for r in slots if r["s"]]
            print(json.dumps({**tag, "arm": arm, "places": len(board), "put": sum(bool(r["put"]) for r in board),
                              "put_missing": [r["place"] for r in board if not r["put"]],
                              "take_missing": [r["place"] for r in board if r["take"] is False],
                              "own_slots": f"{sum(r['ok'] for r in slots)}/{len(slots)}",
                              "move_s": [round(float(f(s)), 1) for f in (np.mean, np.max)] if s else None}), flush=True)
        else:
            bad = [r for r in rows if not r["ok"]]
            for r in bad:
                print(json.dumps(r), flush=True)
            print(json.dumps({**tag, "arm": arm, "moves": len(rows), "ok": len(rows) - len(bad)}), flush=True)
    print(json.dumps({"wall_s": round(time.time() - t0, 1)}), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump({**tag, "rows": [r for rows in res for r in rows]}, open(a.out, "w"), indent=1)
