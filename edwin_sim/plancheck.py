"""Plan-only check of the scripted moves: every (arm, from, to) pair the reach table allows, planned the way
``scenes.move_cube`` / ``scenes.move_disc`` plan them (grasps, the way to the piece, lift, carry, descent), with
no physics: MuJoCo IK and the fixed-scene check only, no Genesis. Seconds per pair instead of the half minute a
simulated move takes, so a change to the carry planner can be tried on all pairs at once.

    python -m edwin_sim.plancheck --scene tictactoe [--arms 1,2] [--kinds slot] [--out f.json] [--limit 50]
    python -m edwin_sim.plancheck --scene tictactoe --cells [--out f.json]     # per arm: which board places work

``--cells`` ignores the reach table: for every arm and board place, a piece put there from one of the arm's three
nearest supply slots and (cubes) taken back to one of them; and from every own slot, one move to the board.

What it can't see: anything physical (a grasp that slips, a piece knocked over, a lagging arm grazing a riser);
those need the 200-move check (``edwin_sim.checks``).

The SO-101 plans with its camera on the gripper, as in the scenes (``so101_camera``); ``--bare``: without it.

``--robot gen3_lite``: the same questions on the Kinova arms (``plancheck_gen3``, which has more options).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np

from edwin_sim import layout as L
from edwin_sim import scenes, so101

HERE = os.path.dirname(os.path.abspath(__file__))


class PlanArm(so101.Arm):
    """An SO-101 for planning only: no Genesis entity; moves just set the target. ``camera``: with the D435i on its
    gripper (off by default: the real arms plan with this class, and carry none)."""

    def __init__(self, arm_id, camera=False):
        import mujoco

        bp, by = L.arm_base_pose(arm_id)
        self.world, self.ent, self.id, self.camera = None, None, arm_id, bool(camera)
        self.base_pos = np.asarray(bp, float)
        self.base_yaw = float(by)
        self.home = np.asarray(L.HOME_Q, float).copy()
        self.target = self.home.copy()
        m = mujoco.MjModel.from_xml_path(self.model())
        jn = [m.joint(i).name for i in range(m.njnt)]
        rng = np.array([m.jnt_range[jn.index(n)] for n in so101.JOINTS])
        self.q_lo, self.q_hi = rng[:, 0].copy(), rng[:, 1].copy()

    def pan_axis(self):
        return L.arm_pan_xy(self.id).astype(float)


class PlanTable:
    """The places of a scene (no pieces, no physics), and its reach table: the bare arm's, or the one of the arm with
    its ``camera``."""

    def __init__(self, scene, camera=False):
        self.name, self.robot, self.camera = scene, "so_101", bool(camera)
        self.arms = {}
        self.config = {}
        self.places = {}
        P = scenes.so101_place
        if scene == "shape":
            for sid, xy in L.grid(5).items():
                self.places[sid] = P(sid, "spot", xy)
        elif scene in ("tictactoe", "tictactoe4"):
            n = 4 if scene == "tictactoe4" else 3
            for sid, xy in L.grid(n, pitch=0.045).items():
                self.places[sid] = P(sid, "cell", xy)
        elif scene == "connect4":
            c = scenes.C4
            pitch, height, offs = scenes.c4_geometry()
            u, n = scenes.c4_frame()
            for i, o in enumerate(offs):
                self.places[f"c{i + 1}"] = P(f"c{i + 1}", "column", u * o, z=height,
                                             extra={"rows": c["rows"], "index": i})
            self.config["c4"] = dict(c, pitch=pitch, height=height, offs=offs,
                                     width=c["cols"] * pitch + c["sep"])
        disc = scene == "connect4"
        for a, sl in L.corner_slots().items():
            axis_x = abs(L.ARM_DIRS[a][1]) > 0.5
            for k, xy in enumerate(sl):
                sid = f"s{a}_{k + 1}"
                self.places[sid] = P(sid, "slot", xy, owner=a, extra={"disc": True, "axis_x": axis_x} if disc else None)
        self.reach = None
        path = os.path.join(HERE, "reach", f"{scene}.json")
        if camera:
            from edwin_sim.so101_camera import reach_path

            path = reach_path(scene)
        if os.path.exists(path):
            d = json.load(open(path))
            self.reach = {(int(r["arm"]), r["place"]): bool(r["reachable"]) for r in d["rows"]}

    def can_reach(self, arm, pid):
        if self.reach is not None and (arm, pid) in self.reach:
            return self.reach[(arm, pid)]
        return L.place_reach_ok(arm, self.places[pid].xy)


def _set(arm, qs):
    if qs:
        arm.target = np.asarray(qs[-1], float).copy()


def plan_go_to_first(arm, picks, xy, lp):
    """As ``scenes.go_to_first``, planning only. Leaves arm.target at the approach pose."""
    why = "no candidate"
    for c in picks:
        point = np.r_[xy[:2], c[3]]
        q_t, ok, pe, _ = arm.ik(point, c[0], lp, init_q=arm.ready_q(0.0))
        if not ok:
            why = f"IK at {np.round(point, 3).tolist()} ({pe*1000:.1f} mm)"
            continue
        qr = arm.ready_q(q_t[0])
        p0, R0 = arm.fk_world(qr, lp)
        y0 = math.atan2(R0[1, 0], R0[0, 0])
        qs, w = arm.plan_line(p0, point, y0, lp, step=0.012, yaw_to=c[0], q_start=qr)
        if qs is not None:
            _set(arm, qs)
            return c, ""
        bad = None
        for f in np.linspace(0.0, 1.0, 25)[1:]:
            hit = arm.hits(qr + (q_t - qr) * f)
            if hit:
                bad = f"{w}; a joint move there would hit {', '.join(hit)}"
                break
        if bad is None:
            arm.target = q_t.copy()
            return c, ""
        why = bad
    for c in picks:
        point = np.r_[xy[:2], c[3]]
        q_t, ok, _, _ = arm.ik(point, c[0], lp, init_q=arm.ready_q(0.0))
        if not ok:
            continue
        arm.target = arm.ready_q(q_t[0])
        p0, R0 = arm.fk_world(arm.target, lp)
        y0 = math.atan2(R0[1, 0], R0[0, 0])
        legs, w = scenes.plan_carry(arm, p0, point, y0, c[0], lp)
        if legs is not None:
            _set(arm, legs[-1][0])
            return c, ""
        why = why + "; through the carry planner: " + w
    return None, why


def plan_cube(t, arm, src, dst, cube_yaw=0.0, trace=None):
    """(stage, why) of the first planning failure of a cube move, or ('', ''). ``trace``: a dict that receives the
    carry's legs and the joint pose with the gripper down on the target (``camcover``)."""
    arm.target = arm.home.copy()
    h = w = L.CUBE
    cp = np.r_[t.places[src].xy, h / 2]
    cpl = np.r_[t.places[dst].xy, h / 2 + scenes.DROP_Z]
    lp = so101.grasp_local_point(w, h)
    picks = scenes.plan_grasp(arm, cp, scenes._prefer(arm, scenes._yaw_options(cube_yaw), cp), lp,
                              approach=scenes.LOW_CARRY_Z - cp[2], all_=True)
    if not picks:
        return "pick", "no top-down grasp solves"
    rel = so101.wrap(cube_yaw - picks[0][0])
    place_yaws = [so101.wrap(k * math.pi / 2 - rel) for k in range(4)]
    places = [scenes.plan_grasp(arm, cpl, [y], scenes.held_point(lp), approach=scenes.LOW_CARRY_Z - cpl[2])
              for y in scenes._prefer(arm, place_yaws, cpl)]
    places = [x for x in places if x is not None]
    if not places:
        return "place", "no release solves"
    za_t = places[0][3]
    pick, why = plan_go_to_first(arm, picks, cp, lp)
    if pick is None:
        return "go", why
    yaw_p, qa, qg, za_p = pick
    za = min(za_p, za_t)
    qs, why = arm.plan_line(np.r_[cp[:2], za_p], cp, yaw_p, lp, step=0.01)
    if qs is None:
        return "descend", why
    _set(arm, qs)
    qs, why = arm.plan_line(cp, np.r_[cp[:2], za], yaw_p, lp, step=0.02)
    if qs is None:
        return "lift", why
    _set(arm, qs)
    lph = scenes.held_point(lp) if hasattr(scenes, "held_point") else lp
    a0, a1 = arm.fk_world(arm.target, lph)[0], np.r_[cpl[:2], za]
    q_lift = arm.target.copy()
    legs, why, yaw_t = None, "", None
    if hasattr(scenes, "plan_cube_carry"):
        legs, yaw_t, why = scenes.plan_cube_carry(arm, a0, a1, yaw_p, places, lph, down=cpl)
    else:
        for pl in places:
            arm.target = q_lift.copy()
            legs, why = scenes.plan_carry(arm, a0, a1, yaw_p, pl[0], lp)
            if legs is not None:
                yaw_t = pl[0]
                break
    if legs is None:
        return "carry", why
    _set(arm, legs[-1][0])
    qs, why = arm.plan_line(a1, cpl, yaw_t, lph, step=0.02)
    if qs is None:
        return "lower", why
    _set(arm, qs)
    if trace is not None:
        trace.update(legs=legs, down=arm.target.copy())
    qs, why = arm.plan_line(cpl, a1, yaw_t, lph, step=0.01)
    if qs is None:
        return "leave", why
    return "", ""


def plan_disc(t, arm, src, dst, axis_yaw=None, trace=None):
    arm.target = arm.home.copy()
    g = t.config["c4"]
    sp = t.places[src]
    pos0 = np.r_[sp.xy, g["disc_d"] / 2 + 3e-4]
    if axis_yaw is None:
        axis_yaw = 0.0 if sp.extra.get("axis_x") else math.pi / 2
    lp = scenes.disc_grasp_lp(t)
    picks = scenes.plan_grasp(arm, pos0, scenes._prefer(arm, [axis_yaw, so101.wrap(axis_yaw + math.pi)], pos0), lp,
                              all_=True)
    if not picks:
        return "pick", "no grasp solves"
    tgt = t.places[dst]
    if tgt.kind == "column":
        u, n = scenes.c4_frame(t)
        rel = np.r_[tgt.xy, g["height"] - so101.LOW_Z + lp[2] + 0.003]
        ny = math.atan2(n[1], n[0])
        yaws_t = [ny, so101.wrap(ny + math.pi)]
        approach = 0.025
    else:
        rel = np.array([tgt.xy[0], tgt.xy[1], g["disc_d"] / 2 + scenes.DROP_Z])
        ay = 0.0 if tgt.extra.get("axis_x") else math.pi / 2
        yaws_t = [ay, so101.wrap(ay + math.pi)]
        approach = None
    places = [scenes.plan_grasp(arm, rel, [y], lp, approach=approach) for y in scenes._prefer(arm, yaws_t, rel)]
    places = [x for x in places if x is not None]
    if not places:
        return "place", "no release solves"
    za_t = places[0][3]
    pick, why = plan_go_to_first(arm, picks, pos0, lp)
    if pick is None:
        return "go", why
    yaw_p, qa, qg, za_p = pick
    qs, why = arm.plan_line(np.r_[pos0[:2], za_p], pos0, yaw_p, lp, step=0.02)
    if qs is None:
        return "descend", why
    _set(arm, qs)
    qs, why = arm.plan_line(pos0, np.r_[pos0[:2], za_p], yaw_p, lp, step=0.02)
    if qs is None:
        return "lift", why
    _set(arm, qs)
    plan = getattr(scenes, "plan_disc_carry", None)
    if plan is not None:
        lph = scenes.held_point(lp) if hasattr(scenes, "held_point") else lp
        r = plan(t, arm, arm.fk_world(arm.target, lph)[0], rel, yaw_p, places, lph)
        if r[0] is None:
            return "carry", r[1]
        legs, a1, yaw_t, pre = r
        _set(arm, legs[-1][0])
        lp = lph
    else:
        a0 = np.r_[pos0[:2], za_p]
        a1 = np.r_[rel[:2], za_t]
        if abs(za_t - a0[2]) > 1e-3:
            hi = max(za_t, a0[2])
            if hi > a0[2] + 1e-3:
                qs, why = arm.plan_line(a0, np.r_[a0[:2], hi], yaw_p, lp, step=0.02)
                if qs is None:
                    return "rise", why
                _set(arm, qs)
                a0 = np.r_[a0[:2], hi]
            a1 = np.r_[rel[:2], hi]
        q0 = arm.target.copy()
        legs = None
        for pl in places:
            arm.target = q0.copy()
            legs, why = scenes.plan_carry(arm, a0, a1, yaw_p, pl[0], lp)
            if legs is not None:
                yaw_t = pl[0]
                break
        if legs is None:
            return "carry", why
        _set(arm, legs[-1][0])
    qs, why = arm.plan_line(a1, rel, yaw_t, lp, step=0.01)
    if qs is None:
        return "lower", why
    if trace is not None:
        trace.update(legs=legs, down=np.asarray(qs[-1], float).copy())
    return "", ""


def pairs(t, arm_id, kinds=None):
    """(src, dst) pairs a 200-move check can draw for this arm: a source the arm reaches, a target on the board or
    in its own slots that it reaches."""
    disc = t.name == "connect4"
    srcs, dsts = [], []
    for pid, pl in t.places.items():
        if not t.can_reach(arm_id, pid):
            continue
        if disc:
            if pl.kind == "slot":
                srcs.append(pid)
                if pl.owner == arm_id:
                    dsts.append(pid)
            elif pl.kind == "column":
                dsts.append(pid)
        else:
            srcs.append(pid)
            if pl.kind != "slot" or pl.owner == arm_id:
                dsts.append(pid)
    out = [(s, d) for s in srcs for d in dsts if s != d]
    if kinds == "slot":
        out = [(s, d) for s, d in out if t.places[s].kind == "slot" or t.places[d].kind == "slot"]
    return out


def cells(t, arm_id, tries=3):
    """One arm's rows for ``--cells``: {"place", "put", "take", "why"} per board place, {"slot", "ok"} per own slot."""
    disc = t.name == "connect4"
    f = plan_disc if disc else plan_cube
    arm = PlanArm(arm_id, t.camera)
    own = [pid for pid, pl in t.places.items() if pl.kind == "slot" and pl.owner == arm_id]
    board = [pid for pid, pl in t.places.items() if pl.kind != "slot"]

    def near(xy):
        return sorted(own, key=lambda s: (float(np.linalg.norm(t.places[s].xy - np.asarray(xy))), s))[:tries]

    def first(pairs_):
        why = "out of the radius filter"
        for s, d in pairs_:
            stage, w = f(t, arm, s, d)
            if stage == "":
                return True, ""
            why = f"{s} -> {d}: {stage}: {w}"[:200]
        return False, why

    rows = []
    for pid in board:
        xy = t.places[pid].xy
        if not disc and not L.place_reach_ok(arm_id, xy):
            rows.append({"arm": arm_id, "place": pid, "put": False, "take": False, "why": "out of the radius filter"})
            continue
        put, why = first([(s, pid) for s in near(xy)])
        take, why_t = (None, "") if disc else first([(pid, s) for s in near(xy)])
        rows.append({"arm": arm_id, "place": pid, "put": put, "take": take, "why": why or why_t})
    for s in own:
        mid = sorted(board, key=lambda p: abs(np.linalg.norm(t.places[p].xy - L.arm_pan_xy(arm_id)) - 0.15))[:tries]
        ok, why = first([(s, d) for d in mid])
        rows.append({"arm": arm_id, "slot": s, "ok": ok, "why": why})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--arms", default="1,2,3,4")
    ap.add_argument("--kinds", default=None)
    ap.add_argument("--limit", type=int, default=0, help="sample this many pairs per arm (0: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs", default=None, help="only these pairs: 'arm:src:dst,...'")
    ap.add_argument("--out", default=None)
    ap.add_argument("--noreach", action="store_true", help="ignore the reach table (the layout's radius filter only)")
    ap.add_argument("--cells", action="store_true", help="per arm, which board places and own slots work")
    ap.add_argument("--bare", action="store_true", help="the SO-101 without its camera")
    ap.add_argument("--robot", default="so_101")
    ap.add_argument("--crowded", action="store_true", help="Gen3 lite: a piece on every other place")
    ap.add_argument("--set", action="append", help="Gen3 lite: another value of the layout, NAME=value")
    ap.add_argument("--three", action="store_true", help="Gen3 lite: three arms (arms: 3); --arms then names players, 1 to 4")
    ap.add_argument("--jobs", type=int, default=4, help="Gen3 lite: arms worked out side by side")
    a = ap.parse_args()
    if a.robot != "so_101":
        from edwin_sim.plancheck_gen3 import main as gen3

        return gen3(a)
    t = PlanTable(a.scene, camera=not a.bare)
    if a.noreach:
        t.reach = None
    rng = random.Random(a.seed)
    res = []
    t0 = time.time()
    if a.cells:
        t.reach = None
        for arm_id in [int(x) for x in a.arms.split(",")]:
            rows = cells(t, arm_id)
            res += rows
            board = [r for r in rows if "place" in r]
            slots = [r for r in rows if "slot" in r]
            print(json.dumps({"scene": a.scene, "arm": arm_id, "places": len(board),
                              "put": sum(bool(r["put"]) for r in board),
                              "put_missing": [r["place"] for r in board if not r["put"]],
                              "take_missing": [r["place"] for r in board if r["take"] is False],
                              "own_slots": f"{sum(r['ok'] for r in slots)}/{len(slots)}",
                              "wall_s": round(time.time() - t0, 1)}), flush=True)
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump({"scene": a.scene, "camera": t.camera, "cells": res}, open(a.out, "w"), indent=1)
        return
    wanted = None
    if a.pairs:
        wanted = [(int(x.split(":")[0]), x.split(":")[1], x.split(":")[2]) for x in a.pairs.split(",")]
    for arm_id in [int(x) for x in a.arms.split(",")]:
        arm = PlanArm(arm_id, t.camera)
        ps = pairs(t, arm_id, a.kinds)
        if wanted is not None:
            ps = [(s, d) for (aa, s, d) in wanted if aa == arm_id]
        elif a.limit and len(ps) > a.limit:
            ps = rng.sample(ps, a.limit)
        nok = 0
        for s, d in ps:
            t1 = time.time()
            f = plan_disc if a.scene == "connect4" else plan_cube
            stage, why = f(t, arm, s, d)
            ok = stage == ""
            nok += ok
            r = {"arm": arm_id, "from": s, "to": d, "ok": ok, "stage": stage, "why": why,
                 "s": round(time.time() - t1, 2)}
            res.append(r)
            if not ok:
                print(json.dumps(r), flush=True)
        print(json.dumps({"arm": arm_id, "pairs": len(ps), "ok": nok, "wall_s": round(time.time() - t0, 1)}),
              flush=True)
    summ = {"scene": a.scene, "n": len(res), "ok": sum(r["ok"] for r in res), "rows": res}
    print(json.dumps({k: v for k, v in summ.items() if k != "rows"}))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(summ, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
