"""Jenga with SO-101 grippers: take a block out (poke from one end, pull from the other), put it on top.

The honest part. A Jenga slot is 13 mm high (our blocks: 66 x 22 x 13 mm, 12 layers). The SO-101's fingers point
down and are about 25 mm thick across their closed tips, so a gripper cannot enter the tower: it can only push a
block's end while its own body stays outside the tower, until it meets the layer above. The take here is:

1. poke: the arm on the block's axis (even layers lie along x: arms 2 and 4; odd layers along y: arms 1 and 3)
   tilts its closed gripper toward the tower, sets the fingertips on the block's end face at mid-height, and pushes
   along the block's axis as far as it goes;
2. pull: the opposite arm grips the end that now sticks out on its side (top-down, across the block's 22 mm
   width) and draws the block out along its axis;
3. top: any arm that reaches it puts the block on the top layer, crossed with the layer below.

``do_move(arm, block, "out")`` runs 1 then 2 (the arm given pokes; the opposite arm pulls);
``do_move(arm, block, "top:<slot>")`` runs 3. ``python -m edwin_sim.jenga --takes`` runs scripted takes from
different layers and slots, a fresh tower each time, and writes how often a block came out with the tower standing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from edwin_sim import layout as L
from edwin_sim import scenes, so101

TOWER_MOVE_TOL = 0.004   # m: another block moving more than this = the tower was disturbed
FALL_TOL = 0.02          # m: a block moving more than this = the tower fell (partly)


def block_axis(t, pid):
    p = t.pieces[pid]
    _, q = p.pose()
    m = so101.quat_to_mat(q)
    ax = m[:, 0] if p.size[0] > p.size[1] else m[:, 1]
    return np.array([ax[0], ax[1]]) / max(np.linalg.norm(ax[:2]), 1e-9)


def arms_on_axis(t, pid):
    """(pusher candidates) the two arms whose reach direction is along the block's long axis."""
    ax = block_axis(t, pid)
    out = []
    for a, d in L.ARM_DIRS.items():
        if abs(abs(np.dot(ax, d)) - 1.0) < 0.2:
            out.append(a)
    return out


def tower_snapshot(t, exclude=None):
    return {pid: p.pose()[0] for pid, p in t.pieces.items() if p.kind == "block" and pid != exclude}


def tower_motion(t, snap):
    d = {pid: float(np.linalg.norm(t.pieces[pid].pose()[0] - p0)) for pid, p0 in snap.items()}
    return max(d.values()) if d else 0.0, d


POKE_OPEN = 1.0     # rad: the moving jaw swung up and aside, out of the tower's way


def poke(t, arm_id, pid, depth=0.040, tilts=(30, 20, 40, 50, 60)):
    """Push block ``pid`` along its axis from arm ``arm_id``'s side. Returns dict with the block's travel."""
    arm = t.arms[arm_id]
    p = t.pieces[pid]
    pos0, _ = p.pose()
    d_arm = -np.array(L.ARM_DIRS[arm_id])            # from the arm toward the centre
    ax = block_axis(t, pid)
    d = ax if np.dot(ax, d_arm) > 0 else -ax          # push direction: away from this arm
    half = max(p.size[0], p.size[1]) / 2.0
    face = pos0[:2] - d * half
    az = math.atan2(d[1], d[0])
    before = {a: x.q() for a, x in t.arms.items()}
    plan = None
    # Two ways to hold the gripper: the closing axis along the push, the fixed jaw on the tower's side (the only one
    # with IK solutions: 20-30 deg of tilt, every layer; scratch/jprobe.py), then across the push (none found).
    variants = [(az + math.pi, np.array([-0.014, 0.0, so101.TIP_Z + 0.004]))]
    variants += [(az + sgn * math.pi / 2, np.array([-0.014, -0.0075 * sgn, so101.TIP_Z + 0.004])) for sgn in (1, -1)]
    for tilt in tilts:
        for yaw, lp in variants:
            quat = so101.quat_tilted(yaw, math.radians(tilt), az)
            start = np.r_[face - d * 0.012, pos0[2]]
            end = np.r_[face + d * depth, pos0[2]]
            q0, ok, pe, re = arm.ik(start, yaw, lp, init_q=arm.ready_q(0.0), quat=quat)
            if not ok:
                continue
            qs, why = arm.plan_line(start, end, yaw, lp, step=0.004, q_start=q0, quat=quat)
            if qs is not None:
                plan = (tilt, quat, start, end, q0, yaw, lp)
                break
        if plan:
            break
    if plan is None:
        return {"ok": False, "reason": f"arm {arm_id}: no tilted poke at {pid}'s end solves (IK)", "travel_m": 0.0}
    tilt, quat, start, end, q0, az, POKE_LP = plan
    arm.set_gripper(POKE_OPEN, 0.3, 0.05)
    hi = np.r_[start[:2], start[2] + 0.05]
    qh, okh, _, _ = arm.ik(hi, az, POKE_LP, init_q=q0, quat=quat)
    if arm.at_home():
        arm.move_q(arm.unfold_q())
        arm.move_q(arm.ready_q(0.0))
    arm.move_q(arm.ready_q((qh if okh else q0)[0]))
    arm.move_q(qh if okh else q0)
    arm.move_line(hi, start, az, POKE_LP, step=0.005, speed=0.05, quat=quat) if okh else None
    snap = tower_snapshot(t, exclude=pid)
    ok, why = arm.move_line(start, end, az, POKE_LP, step=0.004, speed=0.02, quat=quat)
    t.world.step(30)
    pos1, _ = p.pose()
    travel = float(np.dot(pos1[:2] - pos0[:2], d))
    arm.move_line(arm.fk_world(arm.target, POKE_LP)[0], start, az, POKE_LP, step=0.005, speed=0.04, quat=quat)
    arm.move_q(arm.ready_q(arm.target[0]))
    arm.go_home()
    t.world.step(40)
    moved, _ = tower_motion(t, snap)
    return {"ok": True, "reason": why or "done", "travel_m": round(travel, 4), "tilt_deg": tilt,
            "tower_moved_m": round(moved, 4), "blocked": bool(not ok)}


def pull(t, arm_id, pid, need=0.017):
    """Grip the end of ``pid`` that sticks out on arm ``arm_id``'s side and draw the block out."""
    arm = t.arms[arm_id]
    p = t.pieces[pid]
    pos0, q0 = p.pose()
    d_arm = -np.array(L.ARM_DIRS[arm_id])
    ax = block_axis(t, pid)
    d = ax if np.dot(ax, d_arm) < 0 else -ax          # toward this arm
    j = t.config["jenga"]
    half = max(p.size[0], p.size[1]) / 2.0
    c = np.asarray(j["center"])
    tower_edge = float(np.dot(c, d)) + j["l"] / 2.0
    end = float(np.dot(pos0[:2], d)) + half
    out = end - tower_edge
    if out < need:
        return {"ok": False, "reason": f"{pid} sticks out {out*1000:.0f} mm on arm {arm_id}'s side "
                                       f"(the jaws need {need*1000:.0f})", "out_m": round(out, 4)}
    # grip point: the middle of the part that sticks out, top-down, closing across the block's width
    gp = np.r_[pos0[:2] + d * (half - out / 2.0), pos0[2]]
    w, h = min(p.size[0], p.size[1]), p.size[2]
    lp = so101.grasp_local_point(w, h)
    yaw = math.atan2(-d[0], d[1])     # closing axis across the block
    before = {a: x.q() for a, x in t.arms.items()}
    others0 = t.others_snapshot(pid)
    pick = scenes.plan_grasp(arm, gp, scenes._prefer(arm, [yaw, so101.wrap(yaw + math.pi)], gp), lp, approach=0.03)
    if pick is None:
        return {"ok": False, "reason": f"arm {arm_id}: no grasp of {pid}'s end solves (IK)", "out_m": round(out, 4)}
    yaw, qa, qg, za = pick
    snap = tower_snapshot(t, exclude=pid)
    arm.set_gripper(so101.q_for_gap(w + so101.FIXED_SIDE_GAP + 0.004), 0.3, 0.05)
    ok, why = arm.go_to(np.r_[gp[:2], za], yaw, lp)
    ok, why = arm.move_line(np.r_[gp[:2], za], gp, yaw, lp, step=0.005, speed=0.04)
    arm.set_gripper(so101.GRIP_Q_LO, 0.45, 0.25)
    okg, whyg = scenes.grasp_ok(t, arm, p)
    if not okg:
        scenes._abort(t, arm, "", before, others0, pid)
        return {"ok": False, "reason": f"grip on {pid}'s end missed: {whyg}", "out_m": round(out, 4)}
    scenes.weld(t, arm, p)
    pull_to = np.r_[gp[:2] + d * (2 * half - out + 0.012), gp[2]]
    ok, why = arm.move_line(gp, pull_to, yaw, lp, step=0.004, speed=0.03)
    t.world.step(20)
    moved, _ = tower_motion(t, snap)
    gpos = p.pose()[0]
    free = float(np.dot(gpos[:2], d)) - half - tower_edge
    # set it down on the table where it is (outside the tower, on this arm's side), then home
    held = arm.local_to_world(lp)
    down = np.r_[held[:2], h / 2.0 + 0.0015]
    if held[2] > down[2] + 0.002:
        arm.move_line(held, down, yaw, lp, step=0.01, speed=0.05)
    scenes.unweld(t)
    arm.set_gripper(so101.q_for_gap(w + so101.FIXED_SIDE_GAP + 0.004), 0.35, 0.2)
    up = arm.fk_world(arm.target, lp)[0]
    arm.move_line(up, up + np.array([0, 0, 0.03]), yaw, lp, step=0.01)
    arm.come_back(lp)
    t.world.step(30)
    return {"ok": bool(ok and free > 0.0), "reason": why or ("done" if free > 0 else "still in the tower"),
            "out_m": round(out, 4), "free_m": round(free, 4), "tower_moved_m": round(moved, 4), "held_by": arm_id}


def put_on_top(t, arm_id, pid, slot):
    """Put block ``pid`` (held after a pull, or lying free) on top of the tower at ``slot`` 0..2."""
    arm = t.arms[arm_id]
    p = t.pieces[pid]
    j = t.config["jenga"]
    c = np.asarray(j["center"])
    blocks = [q for q in t.pieces.values() if q.kind == "block" and q.id != pid]
    top_z = max(q.pose()[0][2] for q in blocks) + j["h"] / 2.0
    top_layer = [q for q in blocks if abs(q.pose()[0][2] + j["h"] / 2.0 - top_z) < 0.004]
    along_x_below = block_axis(t, top_layer[0].id)[0] ** 2 > 0.5 if top_layer else True
    new_ax = np.array([0.0, 1.0]) if along_x_below else np.array([1.0, 0.0])
    across = np.array([-new_ax[1], new_ax[0]])
    target = np.r_[c + across * (slot - 1) * (j["w"] + j["gap"]), top_z + j["h"] / 2.0 + 0.002]
    w, h = min(p.size[0], p.size[1]), p.size[2]
    held = getattr(t, "_weld", None) is not None
    lp = so101.grasp_local_point(w, h)
    before = {a: x.q() for a, x in t.arms.items()}
    others0 = t.others_snapshot(pid)
    yaw_t = math.atan2(across[1], across[0])
    if not held:
        pos0, _ = p.pose()
        ax = block_axis(t, pid)
        yaw_p = math.atan2(-ax[1], ax[0]) if False else math.atan2(ax[0], -ax[1])
        pick = scenes.plan_grasp(arm, pos0, scenes._prefer(arm, [yaw_p, so101.wrap(yaw_p + math.pi)], pos0), lp,
                                 approach=0.05)
        if pick is None:
            return {"ok": False, "reason": f"arm {arm_id}: no grasp of {pid} solves (IK)"}
        yaw_p, qa, qg, za = pick
        arm.set_gripper(so101.q_for_gap(w + so101.FIXED_SIDE_GAP + 0.004), 0.3, 0.05)
        arm.go_to(np.r_[pos0[:2], za], yaw_p, lp)
        arm.move_line(np.r_[pos0[:2], za], pos0, yaw_p, lp, step=0.01)
        arm.set_gripper(so101.GRIP_Q_LO, 0.45, 0.25)
        okg, whyg = scenes.grasp_ok(t, arm, p)
        if not okg:
            scenes._abort(t, arm, "", before, others0, pid)
            return {"ok": False, "reason": f"grasp of {pid} missed: {whyg}"}
        scenes.weld(t, arm, p)
    gp_, gq_ = arm.grip_pose()
    off = so101.quat_to_mat(gq_).T @ (p.pose()[0] - gp_)
    cur = arm.local_to_world(off)
    up = np.r_[cur[:2], target[2] + 0.04]
    arm.move_line(cur, up, so101.yaw_of_quat(gq_), off, step=0.01)
    yaws = [yaw_t, so101.wrap(yaw_t + math.pi)]
    ok, why = False, "no carry"
    for y in yaws:
        ok, why = scenes.carry(arm, up, np.r_[target[:2], up[2]], so101.yaw_of_quat(arm.grip_pose()[1]), y, off,
                               speed=0.08)
        if ok:
            yaw_t = y
            break
    if not ok:
        scenes._abort(t, arm, "", before, others0, pid)
        return {"ok": False, "reason": "carrying to the top: " + why}
    ok, why = arm.move_line(np.r_[target[:2], up[2]], target, yaw_t, off, step=0.005, speed=0.03)
    scenes.unweld(t)
    arm.set_gripper(so101.q_for_gap(w + so101.FIXED_SIDE_GAP + 0.004), 0.35, 0.2)
    arm.move_line(target, np.r_[target[:2], target[2] + 0.04], yaw_t, off, step=0.01)
    arm.come_back(off)
    t.world.step(60)
    pf, _ = p.pose()
    err = float(np.linalg.norm(pf[:2] - target[:2]))
    on_top = abs(pf[2] - (top_z + j["h"] / 2.0)) < 0.006
    return {"ok": bool(err < 0.006 and on_top), "reason": "done" if (err < 0.006 and on_top) else
            f"{pid} ended {err*1000:.0f} mm off top:{slot} (z {pf[2]*1000:.0f} mm)", "error_m": round(err, 4)}


def take_out(t, arm_id, pid):
    """The take behind ``do_move(arm, block, "out")``: arm ``arm_id`` pokes, the opposite arm pulls."""
    cands = arms_on_axis(t, pid)
    if arm_id not in cands:
        return {"ok": False, "reason": f"{pid} lies across arm {arm_id}'s reach: arms {cands} can push it",
                "moved": False}
    other = [a for a in cands if a != arm_id][0]
    snap = tower_snapshot(t, exclude=pid)
    r1 = poke(t, arm_id, pid)
    if not r1.get("ok"):
        return {"ok": False, "reason": "poke: " + r1["reason"], "moved": True, "poke": r1}
    r2 = pull(t, other, pid)
    moved, _ = tower_motion(t, snap)
    ok = bool(r2.get("ok"))
    if ok:
        p = t.pieces[pid]
        p.out = True
    reason = "done" if ok else "pull: " + r2["reason"]
    if moved > FALL_TOL:
        reason += f"; the tower moved {moved*1000:.0f} mm (fell)"
    elif moved > TOWER_MOVE_TOL:
        reason += f"; the tower moved {moved*1000:.0f} mm"
    if not ok and not t.arms[other].at_home():
        scenes.unweld(t)
        t.arms[other].come_back(np.array([0.0, 0.0, -0.09]))
    return {"ok": ok, "reason": reason, "moved": True, "poke": r1, "pull": r2, "tower_moved_m": round(moved, 4)}


# ---------------------------------------------------------------------- scripted takes
def reset_tower(t):
    t.reset(80)


def run_takes(scene="jenga", out=None, layers=None):
    from edwin_sim.scene import Table

    t = Table.build(scene, cameras=False)
    n = t.config["jenga"]["layers"]
    layers = layers or list(range(1, n - 1))   # every layer but the bottom and the top
    rows = []
    t0 = time.time()
    for k in layers:
        for s in "abc":
            pid = f"L{k + 1}{s}"
            if pid not in t.pieces:
                continue
            reset_tower(t)
            snap = tower_snapshot(t)
            arms = arms_on_axis(t, pid)
            r = take_out(t, arms[0], pid)
            moved, per = tower_motion(t, {k_: v for k_, v in snap.items() if k_ != pid})
            row = {"block": pid, "layer": k + 1, "slot": s, "pusher": arms[0], "puller": arms[1],
                   "out": bool(r["ok"]), "reason": r["reason"],
                   "poke_travel_m": (r.get("poke") or {}).get("travel_m"),
                   "poke_tilt_deg": (r.get("poke") or {}).get("tilt_deg"),
                   "stuck_out_m": (r.get("pull") or {}).get("out_m"),
                   "tower_moved_m": round(moved, 4), "tower_fell": bool(moved > FALL_TOL),
                   "out_and_standing": bool(r["ok"] and moved <= FALL_TOL)}
            if r["ok"]:
                rt = put_on_top(t, row["puller"], pid, 1)
                row["top"] = rt["ok"]
                row["top_reason"] = rt["reason"]
            print(json.dumps(row), flush=True)
            rows.append(row)
    summ = {"scene": scene, "takes": len(rows), "out": sum(r["out"] for r in rows),
            "out_and_standing": sum(r["out_and_standing"] for r in rows),
            "tower_fell": sum(r["tower_fell"] for r in rows),
            "poke_travel_mm": {"mean": round(1000 * float(np.mean([r["poke_travel_m"] or 0 for r in rows])), 1),
                               "max": round(1000 * float(np.max([r["poke_travel_m"] or 0 for r in rows])), 1)},
            "rows": rows, "wall_s": round(time.time() - t0, 1)}
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        json.dump(summ, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "rows"}))
    return summ


def run_tops(scene="jenga", out=None, block="L6b"):
    """The second half on its own: a block lying on the table in front of each arm (moved there by hand, a test
    set-up: the middle block of layer 6, whose removal leaves the tower standing) put on top by that arm, in each
    of the 3 top slots. Says whether an arm could finish a take if the take-out worked."""
    from edwin_sim.scene import Table

    t = Table.build(scene, cameras=False)
    p = t.pieces[block]
    rows = []
    t0 = time.time()
    for arm_id in sorted(t.arms):
        for slot in range(3):
            t.reset(60)
            xy = L.arm_frame(arm_id, 0.085, 0.0)
            f = -np.array(L.ARM_DIRS[arm_id])
            yaw = math.atan2(f[1], f[0]) + math.pi / 2      # the block's long axis across the arm's reach
            p.ent.set_pos(np.r_[xy, p.size[2] / 2 + 5e-4])
            p.ent.set_quat(np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]))
            t.world.step(40)
            snap = tower_snapshot(t, exclude=block)
            p.out = True
            r = put_on_top(t, arm_id, block, slot)
            moved, _ = tower_motion(t, snap)
            row = {"arm": arm_id, "slot": slot, "ok": bool(r["ok"]), "reason": r["reason"],
                   "error_m": r.get("error_m"), "tower_moved_m": round(moved, 4)}
            print(json.dumps(row), flush=True)
            rows.append(row)
    summ = {"scene": scene, "tries": len(rows), "ok": sum(r["ok"] for r in rows), "rows": rows,
            "wall_s": round(time.time() - t0, 1)}
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        json.dump(summ, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "rows"}))
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", action="store_true")
    ap.add_argument("--tops", action="store_true")
    ap.add_argument("--scene", default="jenga")
    ap.add_argument("--layers", default=None, help="comma list of 0-based layers")
    ap.add_argument("--out", default=os.path.expanduser("~/edwin-coord/runs/jenga/takes.json"))
    a = ap.parse_args()
    if a.takes:
        run_takes(a.scene, a.out, [int(x) for x in a.layers.split(",")] if a.layers else None)
    if a.tops:
        run_tops(a.scene, a.out.replace("takes", "tops"))


if __name__ == "__main__":
    main()
