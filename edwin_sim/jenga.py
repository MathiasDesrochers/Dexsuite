# Jenga needs bare arms, Table.build(scene, arm_camera=False). With the camera on its bracket (S14, tried once on each
# tower) do_move refuses the push, 'no hook pose solves': in every push pose the bracket is in the next arm's riser.
# Nothing here was run again since the first cameras came off (S1d).
"""Jenga with SO-101 grippers: take a block out (hook push from one end, grip and pull from the other), put it on top.

Why this shape (S1b, measured in MuJoCo on the collision model, ``~/edwin-coord/scratch/s1b/probe*.py``):
- A gripper pointing down cannot enter a Jenga slot: tilted toward the tower by t, its jaw tip goes into a slot of
  height h by at most about (h - 11 mm x sin t) x tan t (about 4 mm for the old 13 mm blocks), and the arm can't tilt
  far at the tower's end face (0.13 m from its pan axis: the wrist would have to fold over its own shoulder).
  Also, with the closing axis along the push the gripper can only have its MOVING jaw toward the tower: the other
  way needs the wrist roll at 180 deg, outside its range (-2.74 to 2.84 rad). That is why the old poke never solved.
- The SO-101's moving jaw opens to 100 deg. Opened to about 90 deg (q 1.5-1.75 rad) with the gripper upright, it is
  a horizontal finger 13-17 mm thick and 83 mm long, in front of the palm: it slides into a 20 mm slot and pushes
  the block 40-45 mm through. That is the 'hook' push here: an honest use of the real jaw, nothing added.
- The hooked gripper's body sits 0.10-0.17 m behind the contact (the D435i box at the back), and the fixed jaw hangs
  about 70 mm below the slot. So the tower stands on a 65 mm stand (a fixed wooden block) and is turned 45 deg: the
  blocks point at the table's corners, where no riser is, and every arm can push from its side of the tower.
- The pull: an arm on the far side grips the 40-57 mm that stick out (top-down, across the block, the palm and the
  D435i clear of the tower), gripping its upper part with the gripper's torque capped low so the closing jaws don't
  pitch or roll the block, and
  draws the block out along its axis, then sets it down on the table beside the stand. The weld that holds a gripped
  piece while carrying (scenes.weld) is used after the real grasp (both jaws touching), as in the other scenes.
- Feel: the push and the pull go in steps of 3-4 mm and watch the other blocks; if they move more than 1.2 mm in one
  step (or 6 mm in all) the block is tight, the arm stops and backs off (the block stays partly pushed, the tower stands). In the scene the
  middle block of each layer is 0.4 mm thinner (scenes.JENGA "loose"), so middle blocks are loose and side blocks
  carry the layer above and are tight, as in a real tower where some blocks are loose and others are not.

``do_move(arm, block, "out")``: the given arm pushes from its side; an arm on the far side pulls.
``do_move(arm, block, "top:<slot>")``: the given arm puts a taken block on the top layer (it completes the top layer
first; a full top layer gets a new layer crossed with it).
``python -m edwin_sim.jenga --takes`` / ``--tops``: scripted takes over layers and slots (a fresh tower each time).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time

import numpy as np

from edwin_sim import layout as L
from edwin_sim import scenes, so101

TOWER_MOVE_TOL = 0.004   # m: another block moving more than this = the tower was disturbed
FALL_TOL = 0.02          # m: a block moving more than this = the tower fell (partly)
PUSH_WANT = 0.036        # m: how far the hook pushes a block through: just short of the block's middle passing the
                         # far face (past that a loose block tips, its inner end lifts the layer above and the pull
                         # drags the tower: measured with 50-58 mm pushes)
FEEL_JUMP = 0.0012       # m: the tower moving more than this during one 3-4 mm step of a push or pull = tight block
FEEL_TOL = 0.006         # m: ... or more than this in all (a loose block's push moves it 2-3 mm, measured)
PULL_JUMP = float(os.environ.get("JENGA_PULL_JUMP", FEEL_JUMP))   # m: the same for one 4-5 mm step of the pull
FEEL_STEP = 1            # planned points (3-4 mm) between two looks at the tower
PUSH_ENOUGH = 0.030      # m: a push stopped by the feel after this much travel still leaves enough sticking out
BACK_OFF = 0.025         # m: the hook's tip waits this far in front of the end face before and after the push


# ---------------------------------------------------------------------- MuJoCo check with the tower in it
class JengaCheck:
    """One arm's IK and collision check in MuJoCo, with the fixed scene (risers 8 mm, table, other arms at home 4 mm,
    as mjik.SceneCheck) plus the tower's blocks and stand as boxes (1 mm margin). Built per move from the blocks'
    poses in the sim."""

    TOWER_MARGIN = 0.001

    def __init__(self, arm_id, boxes, margin=None, camera=False):
        import mujoco

        from edwin_sim import so101_camera
        from edwin_sim.mjik import SO101IK, own_camera

        self.mj = mujoco
        path = so101_camera.model_path() if camera else so101.model_path()
        bp, by = L.arm_base_pose(arm_id)
        self.bp, self.by = np.asarray(bp, float), float(by)
        c, s = math.cos(-by), math.sin(-by)
        self.Rinv = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        spec = mujoco.MjSpec.from_file(path)
        wb = spec.worldbody

        def add(name, pos_w, half, margin, yaw_w=0.0):
            g = wb.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size = list(half)
            g.pos = list(self.Rinv @ (np.asarray(pos_w, float) - self.bp))
            g.quat = [math.cos((yaw_w - by) / 2), 0.0, 0.0, math.sin((yaw_w - by) / 2)]
            g.margin = margin
            g.contype = 1
            g.conaffinity = 1

        for a in L.ARM_DIRS:
            cc, size = L.riser_pose(a)
            add(f"riser {a}", cc, np.asarray(size) / 2, 0.008)
        add("table", (0, 0, -L.TABLE_THICK / 2), (L.TABLE_SIZE / 2, L.TABLE_SIZE / 2, L.TABLE_THICK / 2), 0.0)
        for name, cc, half, yaw in boxes:
            add("tower " + name, cc, half, self.TOWER_MARGIN if margin is None else margin, yaw)
        for a in L.ARM_DIRS:
            if a == arm_id:
                continue
            obp, oby = L.arm_base_pose(a)
            child = mujoco.MjSpec.from_file(path)
            rel = oby - by
            fr = wb.add_frame(pos=list(self.Rinv @ (np.asarray(obp, float) - self.bp)),
                              quat=[math.cos(rel / 2), 0.0, 0.0, math.sin(rel / 2)])
            fr.attach_body(child.worldbody.first_body(), f"o{a}_", "")
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        jn = [self.m.joint(i).name for i in range(self.m.njnt)]
        self.qadr = [self.m.jnt_qposadr[jn.index(n)] for n in so101.JOINTS]
        for a in L.ARM_DIRS:
            if a == arm_id:
                continue
            for k, n in enumerate(so101.JOINTS):
                self.d.qpos[self.m.jnt_qposadr[jn.index(f"o{a}_{n}")]] = L.HOME_Q[k]
        self.label = {}
        for gi in range(self.m.ngeom):
            nm = self.m.geom(gi).name
            body = self.m.body(self.m.geom_bodyid[gi]).name
            if nm.startswith(("riser ", "table", "tower ")):
                self.label[gi] = nm
            elif body.startswith("o") and "_" in body and body[1:body.index("_")].isdigit():
                self.label[gi] = f"arm {body[1:body.index('_')]}"
                self.m.geom_margin[gi] = 0.004
            else:
                self.label[gi] = None
        self.cam = own_camera(self.m, self.label)
        self.grip_bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        m0 = mujoco.MjModel.from_xml_path(path)
        names = [m0.joint(i).name for i in range(m0.njnt)]
        lo = np.array([m0.jnt_range[names.index(n)][0] for n in so101.JOINTS])
        hi = np.array([m0.jnt_range[names.index(n)][1] for n in so101.JOINTS])
        self.ik = SO101IK(path, so101.JOINTS, lo, hi)

    def hits(self, q6):
        m, d = self.m, self.d
        for k, a in enumerate(self.qadr):
            d.qpos[a] = q6[k]
        self.mj.mj_fwdPosition(m, d)
        from edwin_sim.mjik import camera_on_self, too_far

        out = camera_on_self(m, d, self.label, self.cam) if self.cam else set()
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            l1, l2 = self.label[g1], self.label[g2]
            if (l1 is None) == (l2 is None):
                continue
            go, gr = (g1, g2) if l1 is not None else (g2, g1)
            if self.label[go] == "table" and c.dist > -0.0005 or too_far(m, c, gr, go, self.cam):
                continue
            out.add(f"{m.body(m.geom_bodyid[gr]).name} - {self.label[go]}")
        return sorted(out)

    def corners(self, gname, qgrip):
        """8 corners of one of the gripper's collision boxes, in the gripper frame, at gripper angle qgrip."""
        m, d = self.m, self.d
        for k in range(5):
            d.qpos[self.qadr[k]] = 0.0
        d.qpos[self.qadr[5]] = qgrip
        self.mj.mj_kinematics(m, d)
        gi = self.mj.mj_name2id(m, self.mj.mjtObj.mjOBJ_GEOM, gname)
        R = d.geom_xmat[gi].reshape(3, 3)
        p = d.geom_xpos[gi]
        Rg = d.xmat[self.grip_bid].reshape(3, 3)
        pg = d.xpos[self.grip_bid]
        h = m.geom_size[gi]
        return np.array([Rg.T @ (p + R @ (h * np.array(s)) - pg) for s in itertools.product((-1, 1), repeat=3)])

    def solve(self, pos_w, quat_w, lp, seeds, qgrip):
        pb = self.Rinv @ (np.asarray(pos_w, float) - self.bp)
        qb = so101.quat_mul(np.array([math.cos(-self.by / 2), 0.0, 0.0, math.sin(-self.by / 2)]), quat_w)
        q5, pe, re = self.ik.solve(pb, qb, np.asarray(lp, float), [np.asarray(s, float) for s in seeds])
        return bool(pe < 1.5e-3 and re < 0.02), np.r_[q5, qgrip], pe, re

    def line(self, p0, p1, quat, lp, qgrip, q_start, step=0.004):
        """IK points along a straight line, each clear of the scene. (qs or None, why)."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / step)))
        qs, qp = [], np.asarray(q_start, float)
        for i in range(1, n + 1):
            p = p0 + (p1 - p0) * i / n
            ok, q, pe, re = self.solve(p, quat, lp, [qp], qgrip)
            if not ok:
                ok, q, pe, re = self.solve(p, quat, lp, SEEDS, qgrip)
            if not ok:
                return None, f"IK fails at {np.round(p, 3).tolist()} ({pe*1000:.1f} mm, {re:.3f} rad)"
            if np.max(np.abs(q[:5] - qp[:5])) > 0.5:
                return None, f"IK jumps branches at {np.round(p, 3).tolist()}"
            hit = self.hits(q)
            if hit:
                return None, f"the arm would hit {', '.join(hit)} at {np.round(p, 3).tolist()}"
            qs.append(q)
            qp = q
        return qs, ""

    def line_yaw(self, p0, p1, y0, y1, lp, qgrip, q_start, step=0.006):
        """Fingers-down line with the yaw turning from y0 to y1, each point clear of the scene. (qs or None, why)."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        dy = so101.wrap(y1 - y0)
        n = max(1, int(math.ceil(max(np.linalg.norm(p1 - p0) / step, abs(dy) / 0.1))))
        qs, qp = [], np.asarray(q_start, float)
        for i in range(1, n + 1):
            p = p0 + (p1 - p0) * i / n
            quat = so101.quat_down(y0 + dy * i / n)
            ok, q, pe, re = self.solve(p, quat, lp, [qp], qgrip)
            if not ok:
                ok, q, pe, re = self.solve(p, quat, lp, SEEDS, qgrip)
            if not ok:
                return None, f"IK fails at {np.round(p, 3).tolist()}"
            if np.max(np.abs(q[:5] - qp[:5])) > 0.5:
                return None, f"IK jumps branches at {np.round(p, 3).tolist()}"
            hit = self.hits(q)
            if hit:
                return None, f"the arm would hit {', '.join(hit)} at {np.round(p, 3).tolist()}"
            qs.append(q)
            qp = q
        return qs, ""

    def joint_clear(self, qa, qb, n=24):
        for f in np.linspace(0.0, 1.0, n + 1)[1:]:
            hit = self.hits(np.asarray(qa) + (np.asarray(qb) - np.asarray(qa)) * f)
            if hit:
                return hit
        return []


SEEDS = [L.HOME_Q] + [np.array([0, a, b, c, r, 0]) for a in (0.3, 0.8, -0.3, 1.2) for b in (0.3, 0.8, 1.3, -0.3)
                      for c in (1.2, 0.3, -0.5) for r in (0, 1.5, -1.5)]
SEEDS_FEW = SEEDS[::6]


# ---------------------------------------------------------------------- the tower in the sim
def jcfg(t):
    return t.config["jenga"]


def block_axis(t, pid):
    _, q = t.pieces[pid].pose()
    m = so101.quat_to_mat(q)
    ax = m[:2, 0]
    return ax / max(np.linalg.norm(ax), 1e-9)


def block_yaw(t, pid):
    ax = block_axis(t, pid)
    return math.atan2(ax[1], ax[0])


def tower_blocks(t, exclude=()):
    return [pid for pid, p in t.pieces.items() if p.kind == "block" and pid not in exclude
            and not getattr(p, "out", False)]


def tower_boxes(t, exclude=()):
    j = jcfg(t)
    out = []
    for pid in tower_blocks(t, exclude):
        p = t.pieces[pid]
        pos, _ = p.pose()
        out.append((pid, pos, np.array(p.size) / 2.0, block_yaw(t, pid)))
    if j.get("stand", 0) > 0:
        s = j["stand_size"]
        out.append(("stand", np.r_[j["center"], j["stand"] / 2], np.array([s / 2, s / 2, j["stand"] / 2]),
                    j["yaw"]))
    return out


def tower_snapshot(t, exclude=None):
    return {pid: t.pieces[pid].pose()[0] for pid in tower_blocks(t, () if exclude is None else (exclude,))}


def tower_motion(t, snap):
    d = {pid: float(np.linalg.norm(t.pieces[pid].pose()[0] - p0)) for pid, p0 in snap.items()}
    return (max(d.values()) if d else 0.0), d


def arm_side(arm_id, d):
    """> 0 when arm ``arm_id`` stands on the +d side of the tower."""
    return float(np.dot(np.array(L.ARM_DIRS[arm_id]), d))


def push_dirs(t, arm_id, pid):
    """Push direction for this arm (away from it, along the block's axis)."""
    ax = block_axis(t, pid)
    return -ax if arm_side(arm_id, ax) > 0 else ax


def pullers(t, d, pusher):
    """Arms on the far side (+d), the one more along d first."""
    c = [a for a in L.ARM_DIRS if a != pusher and arm_side(a, d) > 0.1]
    return sorted(c, key=lambda a: -arm_side(a, d))


# ---------------------------------------------------------------------- moving an arm along planned joint points
def _follow(arm, qs, dist, speed):
    arm.follow(qs, max(dist, 0.005), speed)
    err = float(np.max(np.abs(arm.q()[:5] - arm.target[:5])))
    if err > 0.08:
        hit = arm.touching()
        return False, (f"blocked on the way ({err:.2f} rad off the commanded joints"
                       + (f"; touching {', '.join(hit)}" if hit else "") + ")")
    return True, ""


def _grip_sweep_hits(chk, q, g0, g1, n=8):
    for g in np.linspace(g0, g1, n + 1):
        qq = np.asarray(q, float).copy()
        qq[so101.GRIP_DOF] = g
        hit = chk.hits(qq)
        if hit:
            return hit
    return []


def _unfold_at(arm, pan):
    q = arm.unfold_q()
    q[0] = pan
    return q


def _legs_clear(chk, qs):
    for qa, qb in zip(qs[:-1], qs[1:]):
        qa, qb = np.asarray(qa, float).copy(), np.asarray(qb, float).copy()
        qa[so101.GRIP_DOF] = qb[so101.GRIP_DOF] = 0.0
        if chk.joint_clear(qa, qb, n=30):
            return False
    return True


def _to_ready(arm, chk, pan, speed=1.3):
    """Home to ready turned to ``pan``, the way that clears the tower: unfold, ready ahead, turn (as Arm.to_ready);
    or unfold, turn while folded, then reach out to ready (the unfolding wrist can graze a leaning tower's top)."""
    if not arm.at_home():
        arm.move_q(arm.ready_q(arm.target[0]), speed=speed)
        arm.move_q(arm.ready_q(pan), speed=speed)
        return
    a = [arm.home, arm.unfold_q(), arm.ready_q(0.0), arm.ready_q(pan)]
    b = [arm.home, arm.unfold_q(), _unfold_at(arm, pan), arm.ready_q(pan)]
    way = a if _legs_clear(chk, a) or not _legs_clear(chk, b) else b
    for q in way[1:]:
        q = np.asarray(q, float).copy()
        q[so101.GRIP_DOF] = arm.target[so101.GRIP_DOF]
        arm.move_q(q, speed=speed)


def _home(arm, chk, speed=1.3):
    """From ready (any pan) home, the way that clears the tower (the reverse of _to_ready's two ways)."""
    if arm.at_home():
        return
    pan = arm.target[0]
    a = [arm.ready_q(pan), arm.ready_q(0.0), arm.unfold_q(), arm.home]
    b = [arm.ready_q(pan), _unfold_at(arm, pan), arm.unfold_q(), arm.home]
    way = a if _legs_clear(chk, a) or not _legs_clear(chk, b) else b
    for q in way[1:]:
        q = np.asarray(q, float).copy()
        q[so101.GRIP_DOF] = arm.target[so101.GRIP_DOF]
        arm.move_q(q, speed=speed)


def _enter(arm, chk, q_entry, grip=None):
    """From home to joint pose q_entry: ready turned toward it, a joint move checked against the tower with the
    gripper as it is, then the gripper set to ``grip`` there (its sweep checked too)."""
    q = np.asarray(q_entry, float).copy()
    g_now = float(arm.target[so101.GRIP_DOF])
    q[so101.GRIP_DOF] = g_now
    qr = arm.ready_q(q[0])
    qr[so101.GRIP_DOF] = g_now
    hit = chk.joint_clear(qr, q)
    if not hit and grip is not None:
        hit = _grip_sweep_hits(chk, q, g_now, grip)
    if hit:
        return False, "the way in would hit " + ", ".join(hit)
    _to_ready(arm, chk, q[0])
    arm.move_q(q, speed=1.0)
    if grip is not None:
        arm.set_gripper(grip, 0.5, 0.1)
    return True, ""


def _retreat(arm, chk, lp, quat):
    """From a low pose near the tower back home without touching it: straight up (as far as it plans), then the
    joint move to ready if it is clear, else from higher up."""
    cur = arm.fk_world(arm.target, lp)[0]
    g = arm.target[so101.GRIP_DOF]
    qs_up, _ = chk.line(cur, cur + np.array([0, 0, 0.03]), quat, lp, g, arm.target, step=0.01)
    if qs_up is not None:
        _follow(arm, qs_up, 0.03, 0.06)
    for up in (0.03, 0.06, 0.09):
        cur = arm.fk_world(arm.target, lp)[0]
        qr = arm.ready_q(arm.target[0])
        if not chk.joint_clear(arm.target, qr):
            break
        qs, _ = chk.line(cur, cur + np.array([0, 0, 0.03]), quat, lp, g, arm.target, step=0.01)
        if qs is None:
            break
        _follow(arm, qs, 0.03, 0.06)
    arm.move_q(arm.ready_q(arm.target[0]), speed=1.0)
    _home(arm, chk)


def _leave(arm, chk, close_to=None):
    """From where the arm is: the gripper set to ``close_to``, back to ready (joint move) and home."""
    if close_to is not None:
        arm.set_gripper(close_to, 0.4, 0.05)
    qr = arm.ready_q(arm.target[0])
    hit = chk.joint_clear(arm.target, qr)
    arm.move_q(qr, speed=1.0)
    _home(arm, chk)
    return hit


# ---------------------------------------------------------------------- 1. the hook push
def plan_hook(t, arm_id, pid, d, want=PUSH_WANT, chk=None):
    """Find a hook pose (tilt, jaw opening, yaw offset, lateral offset) for arm ``arm_id`` to push ``pid`` along d.

    Returns a plan dict, or (None, why)."""
    j = jcfg(t)
    p = t.pieces[pid]
    pos, _ = p.pose()
    l, w, h = p.size
    chk = chk or JengaCheck(arm_id, tower_boxes(t, exclude=(pid,)), camera=t.arms[arm_id].camera)
    pan = L.arm_pan_xy(arm_id)
    face = pos[:2] - d * l / 2
    floor = pos[2] - h / 2
    az = math.atan2(d[1], d[0])
    perp = np.array([-d[1], d[0]])
    # side blocks: the jaw keeps toward the open side; the middle block: straight
    centre = np.asarray(j["center"]) + np.asarray(j.get("lean_xy", (0, 0))) * getattr(p, "layer", 0)
    side = float(np.dot(pos[:2] - centre, perp))
    if abs(side) < 0.005:
        combos = [(0, 0.0)] + [(dy, la) for dy in (-6, 6) for la in (0.0,)]
    else:
        sg = 1.0 if side > 0 else -1.0
        combos = [(sg * dy, sg * la) for dy, la in ((0, 0.007), (0, 0.004), (0, 0.0), (6, 0.007), (10, 0.007),
                                                   (10, 0.004), (6, 0.0), (-6, 0.007))]
    best, why_best = None, "no hook pose solves (IK) or every one hits the tower or a riser"
    for tilt in (0, 10, -10):
        for qg in (1.55, 1.5, 1.6, 1.65, 1.7, 1.745):
            for dyaw, lat in combos:
                yaw = az + math.radians(dyaw)
                g_xy = face - d * 0.09
                paz = math.atan2(g_xy[1] - pan[1], g_xy[0] - pan[0])
                quat = so101.quat_tilted(yaw, math.radians(tilt), paz)
                R = so101.quat_to_mat(quat)
                ct = chk.corners("moving_jaw_tip", qg)
                cm = chk.corners("moving_jaw_main", qg)
                wt = ct @ R.T
                idx = np.argsort(wt[:, :2] @ d)[-4:]
                lp = ct[idx].mean(0)                      # centre of the jaw tip's forward end
                cw = lp @ R.T
                allc = np.vstack([wt, cm @ R.T])
                ent = allc[(allc[:, :2] @ d - cw[:2] @ d) > -(want + 0.004)]
                thick = float(ent[:, 2].max() - ent[:, 2].min())
                if thick > h - 0.0015:
                    continue
                zc = floor + 0.0012 + (cw[2] - ent[:, 2].min())
                f_l = face + perp * lat
                start = np.r_[f_l - d * 0.006, zc]
                back = np.r_[f_l - d * BACK_OFF, zc]
                ok, q0, pe, re = chk.solve(start, quat, lp, SEEDS_FEW, qg)
                if not ok or chk.hits(q0):
                    continue
                # the push line, as deep as it goes
                qs_in, qp, P = [], q0, -0.006
                while P < want - 1e-9:
                    P2 = min(want, P + 0.003)
                    ok2, q2, _, _ = chk.solve(np.r_[f_l + d * P2, zc], quat, lp, [qp], qg)
                    if not ok2 or np.max(np.abs(q2[:5] - qp[:5])) > 0.5 or chk.hits(q2):
                        break
                    qs_in.append(q2)
                    qp, P = q2, P2
                if P < 0.025:
                    continue
                # the way in: back-off point at the slot's height, from a point above it
                qs_back, _ = chk.line(start, back, quat, lp, qg, q0)
                if qs_back is None:
                    continue
                q_back = qs_back[-1]
                via = None
                for up in (0.03, 0.06, 0.10):
                    hi = back + np.array([0, 0, up])
                    qs_up, _ = chk.line(back, hi, quat, lp, qg, q_back, step=0.006)
                    if qs_up is None:
                        continue
                    qh0 = qs_up[-1].copy()
                    qh0[so101.GRIP_DOF] = 0.0
                    qr = arm_ready(t, arm_id, qh0[0])
                    qr[so101.GRIP_DOF] = 0.0
                    if not chk.joint_clear(qr, qh0) and not _grip_sweep_hits(chk, qh0, 0.0, qg):
                        via = (hi, qs_up)
                        break
                if via is None:
                    why_best = "the way in to the hook pose would hit something"
                    continue
                cand = {"tilt": tilt, "qg": qg, "dyaw": dyaw, "lat": lat, "quat": quat, "lp": lp, "zc": zc,
                        "start": start, "back": back, "hi": via[0], "q_hi": via[1][-1],
                        "qs_down": list(reversed(via[1][:-1])) + [q_back], "qs_fwd": list(reversed(qs_back[:-1])) + [q0],
                        "qs_in": qs_in, "qs_back": qs_back, "qs_up": via[1], "q0": q0, "P": P,
                        "thick_mm": round(thick * 1000, 1)}
                if best is None or cand["P"] > best["P"] + 1e-6:
                    best = cand
                if best["P"] >= want - 1e-6:
                    return best, ""
    return (best, "") if best else (None, why_best)


def arm_ready(t, arm_id, pan):
    return t.arms[arm_id].ready_q(pan)


def hook_push(t, arm_id, pid, d, want=PUSH_WANT):
    """Push block ``pid`` along d with arm ``arm_id``'s opened moving jaw. Returns dict with the block's travel."""
    arm = t.arms[arm_id]
    p = t.pieces[pid]
    pos0, _ = p.pose()
    chk = JengaCheck(arm_id, tower_boxes(t, exclude=(pid,)), camera=t.arms[arm_id].camera)
    plan, why = plan_hook(t, arm_id, pid, d, want, chk)
    if plan is None:
        return {"ok": False, "reason": f"arm {arm_id}: {why} (hook push of {pid})", "travel_m": 0.0}
    snap_p = tower_snapshot(t, exclude=pid)
    m_push = 0.0
    ok, why = _enter(arm, chk, plan["q_hi"], grip=plan["qg"])
    if not ok:
        arm.go_home()
        return {"ok": False, "reason": f"arm {arm_id}: {why}", "travel_m": 0.0}
    st = {"entered": round(tower_motion(t, snap_p)[0] * 1000, 1)}
    ok, why = _follow(arm, plan["qs_down"], float(plan["hi"][2] - plan["back"][2]), 0.05)
    st["down"] = round(tower_motion(t, snap_p)[0] * 1000, 1)
    if ok:
        ok, why = _follow(arm, plan["qs_fwd"], BACK_OFF - 0.006, 0.03)
    st["at_face"] = round(tower_motion(t, snap_p)[0] * 1000, 1)
    travel = 0.0
    tight = False
    if ok:
        # push in steps of 3 mm, feeling for the tower: if the other blocks move more than FEEL_TOL the block is
        # tight (it carries the layer above): stop and back out, as a player does
        qs_all = plan["qs_in"]
        step_d = (plan["P"] + 0.006) / max(len(qs_all), 1)
        m_prev = tower_motion(t, snap_p)[0]
        for k0 in range(0, len(qs_all), FEEL_STEP):
            chunk = qs_all[k0:k0 + FEEL_STEP]
            ok, why = _follow(arm, chunk, step_d * len(chunk), 0.02)
            m_now = tower_motion(t, snap_p)[0]
            jump, m_prev = m_now - m_prev, m_now
            if not ok or jump > FEEL_JUMP or m_now > FEEL_TOL:
                tight = jump > FEEL_JUMP or m_now > FEEL_TOL
                if tight:
                    why = (f"{pid} is tight: the tower moved {m_now*1000:.1f} mm after "
                           f"{float(np.dot(p.pose()[0][:2] - pos0[:2], d))*1000:.0f} mm of push; stopped")
                    ok = False
                break
        t.world.step(20)
        travel = float(np.dot(p.pose()[0][:2] - pos0[:2], d))
        m_push = tower_motion(t, snap_p)[0]
        # back out the same way: to the start, the back-off point, up
        i_now = int(np.argmin([np.max(np.abs(np.asarray(q)[:5] - arm.target[:5])) for q in plan["qs_in"]]))
        arm.follow(list(reversed(plan["qs_in"][:i_now])) + [plan["q0"]], plan["P"] + 0.006, 0.04)
    arm.follow(plan["qs_back"], BACK_OFF - 0.006, 0.04)
    arm.follow(plan["qs_up"], float(plan["hi"][2] - plan["back"][2]), 0.06)
    _leave(arm, chk, close_to=0.0)
    t.world.step(30)
    # stopped by the feel late in the push (the block's middle past the far face, so it tips a little and touches the
    # layer above): far enough for the pull if it went PUSH_ENOUGH and the tower barely moved
    enough = bool(tight and travel >= PUSH_ENOUGH and m_push <= FEEL_TOL)
    if enough:
        why = f"stopped at {travel*1000:.0f} mm (the tower started to move {m_push*1000:.1f} mm): far enough"
    return {"ok": bool((ok or enough) and travel > 0.02), "reason": why or "done", "travel_m": round(travel, 4),
            "tight": bool(tight and not enough),
            "planned_m": round(plan["P"], 4), "tower_mm_after_push": round(m_push * 1000, 1), "tower_mm_before": st,
            "tower_mm_after_leaving": round(tower_motion(t, snap_p)[0] * 1000, 1), "hook": {k: plan[k] for k in ("tilt", "qg", "dyaw", "lat", "thick_mm")}}


# ---------------------------------------------------------------------- 2. the pull
def plan_pull(t, arm_id, pid, d, chk=None, extra=0.025):
    j = jcfg(t)
    p = t.pieces[pid]
    pos, _ = p.pose()
    l, w, h = p.size
    chk = chk or JengaCheck(arm_id, tower_boxes(t, exclude=(pid,)), camera=t.arms[arm_id].camera)
    pan = L.arm_pan_xy(arm_id)
    # how far the block sticks out past the far face of the tower (its neighbours in the layer, or the layer's
    # place when it is alone)
    far = far_face(t, pid, d)
    out = float(np.dot(pos[:2], d)) + l / 2 - far
    lp = pull_lp(w, h)
    qo = so101.q_for_gap(w + PULL_SIDE_GAP + 0.006)
    yaws = (math.atan2(d[0], -d[1]), math.atan2(-d[0], d[1]))
    why = f"{pid} sticks out {out*1000:.0f} mm: no grip of that end solves"
    stage = 0
    # the jaws are 14-18 mm wide along the block and the palm 48 mm: gripped 8-9 mm from its end, a block sticking
    # out 36 mm keeps the palm 1.5 mm off the tower face with the gripper upright (measured on the collision model)
    for e in (out - 0.0085, out - 0.0095, out - 0.012, out - 0.016):
        if e < 0.010:
            continue
        gp = np.r_[pos[:2] + d * (l / 2 - out + e), pos[2]]
        paz = math.atan2(gp[1] - pan[1], gp[0] - pan[0])
        for tilt in (0, 5, -5, 10, -10, 20, -20):
            for yaw in yaws:
                quat = so101.quat_tilted(yaw, math.radians(tilt), paz)
                ok, qg_, _, _ = chk.solve(gp, quat, lp, SEEDS_FEW, qo)
                if not ok or chk.hits(qg_):
                    continue
                above = gp + np.array([0, 0, 0.035])
                qs_dn, _ = chk.line(gp, above, quat, lp, qo, qg_, step=0.007)
                if qs_dn is None:
                    continue
                qa0 = qs_dn[-1].copy()
                qa0[so101.GRIP_DOF] = 0.0
                qr = t.arms[arm_id].ready_q(qa0[0])
                qr[so101.GRIP_DOF] = 0.0
                if chk.joint_clear(qr, qa0) or _grip_sweep_hits(chk, qa0, 0.0, qo):
                    continue
                dist = (l - out) + 0.012 + extra
                pull_to = gp + np.r_[d * dist, 0.0]
                qs_pull, wp = chk.line(gp, pull_to, quat, lp, so101.q_for_gap(w + PULL_SIDE_GAP), qg_, step=0.005)
                if qs_pull is None:
                    if stage <= 1:
                        why, stage = f"pulling (grip e {e*1000:.0f} mm, tilt {tilt}): {wp}", 1
                    continue
                perp = np.array([-d[1], d[0]])
                qs_low, wl = None, ""
                for k_, m_ in ((0.0, 0.0), (0.0, 0.025), (0.0, -0.025), (0.02, 0.0), (-0.015, 0.0),
                               (0.02, 0.03), (0.02, -0.03), (0.0, 0.045), (0.0, -0.045), (-0.015, 0.03),
                               (-0.015, -0.03)):
                    spot = np.r_[pull_to[:2] + d * k_ + perp * m_, pull_to[2]]
                    # leave the block where a gripper can take it again: 2 cm from every riser
                    cb = spot[:2] - d * (l / 2 - out + e)          # the block's centre (gripped e from its end)
                    corners = [cb + d * sa * l / 2 + perp * sb * w / 2 for sa in (-1, 1) for sb in (-1, 1)]
                    if min(L.rect_dist(c_, rc, rh) for c_ in corners for rc, rh in L.riser_rects()) < 0.02:
                        continue
                    down = np.r_[spot[:2], h / 2 + 0.0015]
                    qs_a = [] if (k_ == 0.0 and m_ == 0.0) else None
                    if qs_a is None:
                        qs_a, wl = chk.line(pull_to, spot, quat, lp, so101.q_for_gap(w + PULL_SIDE_GAP), qs_pull[-1], step=0.006)
                        if qs_a is None:
                            continue
                    qs_b, wl = chk.line(spot, down, quat, lp, so101.q_for_gap(w + PULL_SIDE_GAP), (qs_a or qs_pull)[-1], step=0.008)
                    if qs_b is not None:
                        qs_low = qs_a + qs_b
                        break
                if qs_low is None:
                    why, stage = f"setting it down: {wl}", 2
                    continue
                return {"gp": gp, "above": above, "quat": quat, "lp": lp, "qo": qo, "tilt": tilt, "yaw": yaw,
                        "e": e, "out": out, "q_above": qs_dn[-1], "qs_down": list(reversed(qs_dn[:-1])) + [qg_],
                        "qs_pull": qs_pull, "pull_to": pull_to, "down": down, "qs_low": qs_low}, ""
    return None, why


PULL_MARGIN = float(os.environ.get("JENGA_PULL_MARGIN", 0.0015))   # m: the puller keeps this far from the tower
PULL_GRIP_FORCE = float(os.environ.get("JENGA_PULL_GRIP", 0.25))   # Nm cap on the gripper while it closes on a block
PULL_SIDE_GAP = 0.001   # m: the fixed jaw comes down this close to the block's side (3 mm, as for loose pieces,
                        # makes the closing jaw shove the half-pulled block sideways and twist the layers above)


# m: the jaw tips this far over the block's bottom when gripping a half-pushed block: with 4 mm (as for loose pieces)
# the closing jaws pitch it 0.6 deg, its inner end touches the layer above and the pull drags the tower 1.5-2.5 mm a
# step (the leaning tower: 0 of 4 pulls); with 8 mm, 3 of 3 (measured)
PULL_TIP = float(os.environ.get("JENGA_PULL_TIP", 0.008))


def pull_lp(w, h):
    lp = so101.grasp_local_point(w, h)
    lp[0] += PULL_SIDE_GAP - so101.FIXED_SIDE_GAP
    lp[2] += PULL_TIP - so101.TIP_CLEARANCE
    return lp


def far_face(t, pid, d):
    """Position along d of the tower's far face at the block's layer (from the other blocks of that layer, else the
    layer below)."""
    p = t.pieces[pid]
    j = jcfg(t)
    lay = getattr(p, "layer", None)
    same = [q for q in tower_blocks(t, (pid,)) if getattr(t.pieces[q], "layer", None) == lay]
    if same:
        return max(float(np.dot(t.pieces[q].pose()[0][:2], d)) + t.pieces[q].size[0] / 2 for q in same)
    pos0 = t._initial[pid][0]
    return float(np.dot(pos0[:2], d)) + p.size[0] / 2


def pull(t, arm_id, pid, d):
    arm = t.arms[arm_id]
    p = t.pieces[pid]
    l, w, h = p.size
    chk = JengaCheck(arm_id, tower_boxes(t, exclude=(pid,)), camera=t.arms[arm_id].camera, margin=PULL_MARGIN)
    plan, why = None, ""
    for ex in (0.045, 0.025, 0.0):
        plan, w_ = plan_pull(t, arm_id, pid, d, chk, extra=ex)
        why = why or w_
        if plan is not None:
            break
    if plan is None:
        return {"ok": False, "reason": f"arm {arm_id}: {why}", "held": False}
    snap0 = tower_snapshot(t, exclude=pid)
    stages = {}

    z_b0 = float(p.pose()[0][2])

    def stage(name):
        m_, per = tower_motion(t, snap0)
        worst = max(per, key=per.get) if per else None
        pb, qb = p.pose()
        tilt_b = math.degrees(math.acos(np.clip(so101.quat_to_mat(qb)[2, 2], -1, 1)))
        stages[name] = [round(m_ * 1000, 1), worst, round((pb[2] - z_b0) * 1000, 2), round(tilt_b, 1)]

    ok, why = _enter(arm, chk, plan["q_above"], grip=plan["qo"])
    stage("above")
    if not ok:
        arm.go_home()
        return {"ok": False, "reason": f"arm {arm_id}: {why}", "held": False}
    ok, why = _follow(arm, plan["qs_down"], 0.035, 0.04)
    if not ok:
        _leave(arm, chk, close_to=0.0)
        return {"ok": False, "reason": f"arm {arm_id} going down to {pid}'s end: {why}", "held": False}
    stage("down")
    # a gentle close (the gripper's torque capped low: a full squeeze rolls the half-pulled block a few degrees and
    # its edge lifts the layer above), the weld as soon as both jaws touch, then the pull along the block's axis
    # exactly as the block lies now
    arm.ent.set_dofs_force_range(np.array([-PULL_GRIP_FORCE]), np.array([PULL_GRIP_FORCE]),
                                 dofs_idx_local=[so101.GRIP_DOF])
    arm.set_gripper(so101.q_for_gap(w + PULL_SIDE_GAP) - 0.15, 0.5, 0.15)
    okg, whyg = scenes.grasp_ok(t, arm, p)
    stage("closed")
    if okg:
        scenes.weld(t, arm, p)
    arm.ent.set_dofs_force_range(np.array([-so101.GRIP_FORCE]), np.array([so101.GRIP_FORCE]),
                                 dofs_idx_local=[so101.GRIP_DOF])
    if not okg:
        arm.set_gripper(plan["qo"], 0.3, 0.1)
        arm.follow([plan["q_above"]], 0.035, 0.05)
        _leave(arm, chk, close_to=0.0)
        return {"ok": False, "reason": f"grip on {pid}'s end missed: {whyg}", "held": False}
    snap = tower_snapshot(t, exclude=pid)
    ax_now = block_axis(t, pid)
    d_now = ax_now if np.dot(ax_now, d) > 0 else -ax_now
    cur = arm.fk_world(arm.target, plan["lp"])[0]
    pos_now, _ = p.pose()
    dist = float(np.linalg.norm(plan["pull_to"][:2] - plan["gp"][:2]))
    qs_pull, wp = chk.line(cur, cur + np.r_[d_now * dist, 0.0], plan["quat"], plan["lp"], arm.target[so101.GRIP_DOF],
                           arm.target, step=0.004)
    if qs_pull is None:
        qs_pull = plan["qs_pull"]
    tight = False
    n_ = len(qs_pull)
    m_prev = 0.0
    for k0 in range(0, n_, FEEL_STEP):
        chunk = qs_pull[k0:k0 + FEEL_STEP]
        ok, why = _follow(arm, chunk, dist * len(chunk) / max(n_, 1), 0.02)
        m_now = tower_motion(t, snap)[0]
        jump, m_prev = m_now - m_prev, m_now
        if not ok or jump > PULL_JUMP or m_now > FEEL_TOL:
            if jump > PULL_JUMP or m_now > FEEL_TOL:
                tight, ok = True, False
                why = f"{pid} drags the tower ({m_now*1000:.1f} mm): let go"
            break
    t.world.step(10)
    stage("pulled")
    if tight or not ok:
        scenes.unweld(t)
        arm.set_gripper(plan["qo"], 0.3, 0.1)
        _retreat(arm, chk, plan["lp"], plan["quat"])
        moved, _ = tower_motion(t, snap)
        return {"ok": False, "reason": why, "held": True, "tower_moved_m": round(moved, 4),
                "stuck_out_m": round(plan["out"], 4), "tower_mm_by_stage": stages}
    # (re)plan the setting down from where the hand is
    cur = arm.fk_world(arm.target, plan["lp"])[0]
    qs_low, _ = chk.line(cur, plan["down"] + (cur - plan["pull_to"]) * np.array([1, 1, 0]), plan["quat"], plan["lp"],
                         arm.target[so101.GRIP_DOF], arm.target, step=0.008)
    if qs_low is not None:
        plan["qs_low"] = qs_low
    moved, _ = tower_motion(t, snap)
    pos, _ = p.pose()
    inner = float(np.dot(pos[:2], d)) - l / 2
    clear = inner - far_face(t, pid, d)
    ok2, why2 = _follow(arm, plan["qs_low"], float(plan["pull_to"][2] - plan["down"][2]) + 0.03, 0.06)
    stage("lowered")
    scenes.unweld(t)
    arm.set_gripper(plan["qo"], 0.35, 0.2)
    stage("released")
    _retreat(arm, JengaCheck(arm_id, tower_boxes(t, exclude=(pid,)), camera=t.arms[arm_id].camera, margin=0.004), plan["lp"], plan["quat"])
    t.world.step(40)
    stage("home")
    pf, qf = p.pose()
    on_table = abs(pf[2] - h / 2) < 0.004
    ok_all = bool(ok and clear > 0.0)
    return {"ok": ok_all, "reason": (why or why2 or "done") if ok_all else (why or f"{pid} still in the tower"),
            "stuck_out_m": round(plan["out"], 4), "grip_e_m": round(plan["e"], 4), "clear_m": round(clear, 4),
            "on_table": bool(on_table), "tower_moved_m": round(moved, 4), "pull_tilt": plan["tilt"],
            "tower_mm_by_stage": stages}


# ---------------------------------------------------------------------- the take: push then pull
def take_out(t, arm_id, pid):
    """``do_move(arm, block, "out")``: arm ``arm_id`` pushes ``pid`` from its side with the hook; an arm on the far
    side grips the end that sticks out and pulls it out, then sets it down on the table."""
    d = push_dirs(t, arm_id, pid)
    snap = tower_snapshot(t, exclude=pid)
    r1 = hook_push(t, arm_id, pid, d)
    res = {"pusher": arm_id, "push": r1}
    if not r1.get("ok"):
        moved, _ = tower_motion(t, snap)
        res.update(ok=False, reason="push: " + r1["reason"] + _fell(moved), moved=True, tower_moved_m=round(moved, 4))
        return res
    r2, puller = None, None
    for a in pullers(t, d, arm_id):
        r2 = pull(t, a, pid, d)
        puller = a
        if r2.get("ok") or r2.get("held", True):
            break
    moved, _ = tower_motion(t, snap)
    ok = bool(r2 and r2.get("ok"))
    if ok:
        t.pieces[pid].out = True
    res.update(ok=ok and moved <= FALL_TOL, puller=puller, pull=r2, tower_moved_m=round(moved, 4), moved=True,
               reason=("done" if ok else "pull: " + (r2["reason"] if r2 else "no arm on the far side")) + _fell(moved))
    return res


def _fell(moved):
    if moved > FALL_TOL:
        return f"; the tower moved {moved*1000:.0f} mm (fell)"
    if moved > TOWER_MOVE_TOL:
        return f"; the tower moved {moved*1000:.0f} mm"
    return ""


# ---------------------------------------------------------------------- 3. put on top
def top_target(t, pid, slot):
    """(centre (3,), yaw of the block's axis) of top slot ``slot`` for block ``pid``: the top layer's free slot if it
    is not full, else a new layer crossed with it."""
    j = jcfg(t)
    blocks = tower_blocks(t, (pid,))
    layers = {}
    for q in blocks:
        layers.setdefault(t.pieces[q].layer, []).append(q)
    top = max(layers)
    tl = layers[top]
    ref = t.pieces[tl[0]]
    psi = block_yaw(t, tl[0])
    ax = np.array([math.cos(psi), math.sin(psi)])
    perp = np.array([-ax[1], ax[0]])
    pos_ref, _ = ref.pose()
    lay_c = pos_ref[:2] - perp * (ref.slot - 1) * (j["w"] + j["gap"])
    top_z = max(t.pieces[q].pose()[0][2] for q in tl) + j["h"] / 2
    if len(tl) < 3:
        if any(t.pieces[q].slot == slot for q in tl):
            return None, None, None, f"top:{slot} is taken in the top layer (layer {top + 1})"
        c = np.r_[lay_c + perp * (slot - 1) * (j["w"] + j["gap"]), top_z - j["h"] / 2]
        return c, psi, top, ""
    psi2 = psi + math.pi / 2
    ax2 = np.array([math.cos(psi2), math.sin(psi2)])
    perp2 = np.array([-ax2[1], ax2[0]])
    c = np.r_[lay_c + perp2 * (slot - 1) * (j["w"] + j["gap"]), top_z + j["h"] / 2 + 2e-4]
    return c, psi2, top + 1, ""


def put_on_top(t, arm_id, pid, slot):
    """Put block ``pid`` (lying on the table after a take) on the top of the tower at ``slot`` 0..2.

    Every leg is planned in MuJoCo against the tower and the stand (JengaCheck): grip the block's outer half, slide
    it 3 cm away from the stand, lift it over the top, turn and carry it there, set it down, back away."""
    arm = t.arms[arm_id]
    p = t.pieces[pid]
    j = jcfg(t)
    l, w, h = p.size
    tgt, psi, layer, why = top_target(t, pid, slot)
    if tgt is None:
        return {"ok": False, "reason": why, "moved": False}
    lp = so101.grasp_local_point(w, h)
    gopen = so101.q_for_gap(w + so101.FIXED_SIDE_GAP + 0.004)
    gq = so101.q_for_gap(w)          # the jaws as they hold the block (planning with them shut would put the moving
                                     # jaw's tip through the block and below it)
    before = {a: x.q() for a, x in t.arms.items()}
    others0 = t.others_snapshot(pid)
    pos0, _ = p.pose()
    snap0 = tower_snapshot(t, exclude=pid)
    stages = {}

    def stage(name):
        m_, per = tower_motion(t, snap0)
        stages[name] = [round(m_ * 1000, 1), max(per, key=per.get) if per else None,
                        [round(float(x) * 1000) for x in p.pose()[0]], round(float(arm.q()[so101.GRIP_DOF]), 2)]

    ax = block_axis(t, pid)
    c = np.asarray(j["center"])
    o = ax if np.dot(pos0[:2] - c, ax) > 0 else -ax           # along the block, away from the tower
    yaw_p0 = math.atan2(ax[0], -ax[1])                        # closing axis across the block
    place_z = tgt[2] + 0.0015
    top_now = max(t.pieces[q].pose()[0][2] for q in tower_blocks(t, (pid,))) + j["h"] / 2
    carry_z = max(place_z + 0.010, top_now + h / 2 + 0.006)
    chk = JengaCheck(arm_id, tower_boxes(t, exclude=(pid,)), camera=t.arms[arm_id].camera, margin=0.003)
    plan, why = None, "no grip of the block solves"
    yaws_t = [so101.wrap(psi + math.pi / 2), so101.wrap(psi - math.pi / 2)]
    for shift in (0.015, 0.0, 0.025, 0.03, -0.015):       # 0.03: about where the puller held it
        if plan:
            break
        gp = np.r_[pos0[:2] + o * shift, pos0[2]]
        for yaw in (yaw_p0, so101.wrap(yaw_p0 + math.pi)):
            qd = so101.quat_down(yaw)
            ok, qg_, _, _ = chk.solve(gp, qd, lp, SEEDS_FEW, gopen)
            if not ok or chk.hits(qg_):
                continue
            qs_dn, w1 = chk.line(gp, gp + np.array([0, 0, 0.04]), qd, lp, gopen, qg_, step=0.008)
            if qs_dn is None:
                why = "above the block: " + w1
                continue
            qa0 = qs_dn[-1].copy()
            qa0[so101.GRIP_DOF] = 0.0
            qr = arm.ready_q(qa0[0])
            qr[so101.GRIP_DOF] = 0.0
            if chk.joint_clear(qr, qa0) or _grip_sweep_hits(chk, qa0, 0.0, gopen):
                why = "the way to the block would hit the tower"
                continue
            # from here on the planned point is the block's centre (gripped ``shift`` off it)
            lpc = lp + so101.quat_to_mat(qd).T @ np.r_[-o * shift, 0.0]
            p0c = np.r_[pos0[:2], pos0[2]]
            p1 = p0c + np.array([0, 0, 0.006])
            p2 = np.r_[p1[:2] + o * 0.03, p1[2]]
            p3 = np.r_[p2[:2], carry_z]
            qs_a, w2 = chk.line(p0c, p1, qd, lpc, gq, qg_, step=0.006)
            qs_b, w2 = chk.line(p1, p2, qd, lpc, gq, qs_a[-1], step=0.006) if qs_a else (None, w2)
            qs_c, w2 = chk.line(p2, p3, qd, lpc, gq, qs_b[-1], step=0.01) if qs_b else (None, w2)
            if qs_c is None:
                why = "lifting it: " + w2
                continue
            for yt in yaws_t:
                above_t = np.r_[tgt[:2], carry_z]
                qs_d, w3 = chk.line_yaw(p3, above_t, yaw, yt, lpc, gq, qs_c[-1], step=0.008)
                if qs_d is None:
                    why = "carrying it over the top: " + w3
                    continue
                qs_e, w4 = chk.line(above_t, np.r_[tgt[:2], place_z], so101.quat_down(yt), lpc, gq, qs_d[-1],
                                    step=0.003)
                if qs_e is None:
                    why = "setting it on the top: " + w4
                    continue
                plan = dict(gp=gp, yaw=yaw, yt=yt, lpc=lpc, qs_dn=list(reversed(qs_dn[:-1])) + [qg_], q_above=qs_dn[-1],
                            lift=qs_a + qs_b + qs_c, carry=qs_d, down=qs_e, p3=p3, above_t=above_t)
                break
            if plan:
                break
    if plan is None:
        return {"ok": False, "reason": f"arm {arm_id}: {why} (top:{slot})", "moved": False}
    ok, why = _enter(arm, chk, plan["q_above"], grip=gopen)
    if not ok:
        arm.go_home()
        return {"ok": False, "reason": f"arm {arm_id}: {why}", "moved": False}
    ok, why = _follow(arm, plan["qs_dn"], 0.04, 0.05)
    arm.set_gripper(so101.GRIP_Q_LO, 0.45, 0.25)
    okg, whyg = scenes.grasp_ok(t, arm, p)
    if not okg:
        return scenes._abort(t, arm, f"grasp of {pid} missed: " + whyg, before, others0, pid)
    scenes.weld(t, arm, p)
    stage("grasped")
    legs = ((plan["lift"], 0.04 + carry_z - pos0[2], 0.05),
            (plan["carry"], float(np.linalg.norm(plan["above_t"] - plan["p3"])), 0.06),
            (plan["down"], carry_z - place_z, 0.015))
    for k_, (qs, dist, sp) in enumerate(legs):
        qs = [np.r_[q[:5], arm.target[so101.GRIP_DOF]] for q in qs]
        ok, why = _follow(arm, qs, dist, sp)
        stage(("lifted", "carried", "down")[k_])
        if not ok:
            return scenes._abort(t, arm, ("lifting", "carrying to the top", "setting down")[k_] + ": " + why,
                                 before, others0, pid)
    scenes.unweld(t)
    arm.set_gripper(gopen, 0.35, 0.2)
    stage("released")
    # back away: the jaws open wide, the fixed jaw steps 2 mm off the block's side, then the jaws slide off the block
    # along its length (moving across it, or with the jaws just ajar, dragged it 34 mm: measured), then to ready
    g_wide = 0.9
    if not _grip_sweep_hits(chk, arm.target, arm.target[so101.GRIP_DOF], g_wide):
        arm.set_gripper(g_wide, 0.3, 0.1)
    g = arm.target[so101.GRIP_DOF]
    ax2 = np.array([math.cos(psi), math.sin(psi)])
    xg = np.array([math.cos(plan["yt"]), math.sin(plan["yt"])])     # the gripper's closing axis: fixed jaw on -x
    pan = L.arm_pan_xy(arm_id)
    sg0 = 1.0 if np.dot(pan - tgt[:2], ax2) > 0 else -1.0
    cur = np.r_[tgt[:2], place_z]
    done = False
    for sg in (sg0, -sg0):
        qs1, _ = chk.line(cur, cur + np.array([0, 0, 0.005]), so101.quat_down(plan["yt"]), plan["lpc"], g, arm.target,
                          step=0.005)
        if qs1 is None:
            qs1 = []
        c1 = cur + np.array([0, 0, 0.005 if qs1 else 0.0])
        c1b = c1 + np.r_[-xg * 0.002, 0.0]
        qs1b, _ = chk.line(c1, c1b, so101.quat_down(plan["yt"]), plan["lpc"], g, qs1[-1] if qs1 else arm.target,
                           step=0.002)
        if qs1b is None:
            qs1b, c1b = [], c1
        qs1 = qs1 + qs1b
        qs2, _ = chk.line(c1b, c1b + np.r_[ax2 * sg * (l / 2 + 0.02), 0.0], so101.quat_down(plan["yt"]), plan["lpc"], g,
                          qs1[-1] if qs1 else arm.target, step=0.006)
        if qs2 is None:
            continue
        qr = arm.ready_q(qs2[-1][0])
        qr[so101.GRIP_DOF] = g
        if chk.joint_clear(qs2[-1], qr):
            continue
        arm.follow(qs1 + qs2, l / 2 + 0.025, 0.04)
        arm.move_q(qr, speed=1.0)
        _home(arm, chk)
        done = True
        break
    if done:
        stage("home")
    # else back the way it came: up off the block, over to above the spot it lifted from, then to ready from the
    # first point on the way down whose joint move to ready is clear
    back = [] if done else list(reversed(plan["down"][:-1])) + [plan["carry"][-1]]
    back += [] if done else list(reversed(plan["carry"][:-1])) + [plan["lift"][-1]]
    if not done:
        arm.follow([np.r_[q[:5], g] for q in back], carry_z - place_z + float(np.linalg.norm(plan["above_t"] - plan["p3"])),
               0.06)
    down_pts = [] if done else list(reversed(plan["lift"]))
    for q in down_pts:
        qq = np.r_[q[:5], g]
        qr = arm.ready_q(qq[0])
        qr[so101.GRIP_DOF] = g
        if not chk.joint_clear(qq, qr):
            if np.max(np.abs(qq[:5] - arm.target[:5])) > 1e-6:
                arm.follow([qq], 0.03, 0.05)
            break
    if not done:
        arm.move_q(np.r_[arm.ready_q(arm.target[0])[:5], g], speed=1.0)
        _home(arm, chk)
        stage("home")
    probs = scenes._finish(t, arm, before, others0, pid)
    t.world.step(30)
    pf, qf = p.pose()
    err = float(np.linalg.norm(pf[:2] - tgt[:2]))
    on_top = abs(pf[2] - tgt[2]) < 0.006
    tilt = math.degrees(math.acos(np.clip(so101.quat_to_mat(qf)[2, 2], -1, 1)))
    ok = bool(err < 0.008 and on_top and tilt < 10)
    if ok:
        p.out = False
        p.layer = layer
        p.slot = slot
    reasons = [] if ok else [f"{pid} ended {err*1000:.0f} mm off top:{slot} (z {pf[2]*1000:.0f} mm, "
                             f"tilted {tilt:.0f} deg)"]
    return {"ok": ok, "reason": "; ".join(reasons + probs) if (reasons or probs) else "done", "moved": True,
            "error_m": round(err, 4), "layer": layer + 1, "tower_mm_by_stage": stages}


# ---------------------------------------------------------------------- scripted takes
def reset_tower(t):
    """The tower as built (Table.reset), each block back in its own layer and slot."""
    t.reset(80)
    for pid, p in t.pieces.items():
        if p.kind == "block":
            p.layer, p.slot = int(pid[1:-1]) - 1, "abc".index(pid[-1])


def run_takes(scene="jenga", out=None, layers=None, slots="abc", arms=None, seed=0, with_top=True, config=None):
    from edwin_sim.scene import Table

    t = Table.build(scene, seed=seed, cameras=False, **(config or {}))
    n = jcfg(t)["layers"]
    layers = layers or list(range(1, n - 1))   # every layer but the bottom and the top (0-based)
    rows = []
    t0 = time.time()
    k_take = 0
    for k in layers:
        for s in slots:
            pid = f"L{k + 1}{s}"
            if pid not in t.pieces:
                continue
            reset_tower(t)
            snap = tower_snapshot(t)
            ax = block_axis(t, pid)
            near = [a for a in L.ARM_DIRS if abs(arm_side(a, ax)) > 0.1]
            pusher = (arms or near)[k_take % len(arms or near)]
            k_take += 1
            tt = time.time()
            r = take_out(t, pusher, pid)
            moved, per = tower_motion(t, {k_: v for k_, v in snap.items() if k_ != pid})
            push = r.get("push") or {}
            pl = r.get("pull") or {}
            row = {"scene": scene, "lean_xy_m": [round(x, 4) for x in jcfg(t)["lean_xy"]], "block": pid, "layer": k + 1, "slot": s, "pusher": pusher, "puller": r.get("puller"),
                   "out": bool(r["ok"]), "reason": r["reason"],
                   "push_travel_m": push.get("travel_m"), "push_planned_m": push.get("planned_m"),
                   "hook": push.get("hook"), "stuck_out_m": pl.get("stuck_out_m"), "clear_m": pl.get("clear_m"),
                   "on_table": pl.get("on_table"), "push_mm": [push.get("tower_mm_after_push"), push.get("tower_mm_after_leaving")],
                   "push_mm_before": push.get("tower_mm_before"),
                   "pull_stages_mm": pl.get("tower_mm_by_stage"),
                   "tower_moved_m": round(moved, 4), "tower_fell": bool(moved > FALL_TOL),
                   "out_and_standing": bool(r["ok"] and moved <= FALL_TOL), "wall_s": round(time.time() - tt, 1)}
            top_slot = (k_take - 1) % 3
            if r["ok"] and with_top:
                snap2 = tower_snapshot(t, exclude=pid)
                tried = []
                for top_arm in [r.get("puller")] + [a for a in L.ARM_DIRS if a != r.get("puller")]:
                    rt = put_on_top(t, top_arm, pid, top_slot)
                    tried.append(f"{top_arm}: {rt['reason']}")
                    if rt["ok"] or rt.get("moved"):
                        break
                rt["tried"] = tried
                m2, _ = tower_motion(t, snap2)
                row.update(top_arm=top_arm, top_slot=top_slot, top=bool(rt["ok"]), top_reason=rt["reason"], top_error_m=rt.get("error_m"),
                           top_stages_mm=rt.get("tower_mm_by_stage"), top_tried=rt.get("tried"),
                           top_tower_moved_m=round(m2, 4))
            print(json.dumps(row), flush=True)
            rows.append(row)
            if out:
                _dump(out, scene, rows, t0)
    return _dump(out, scene, rows, t0)


def _dump(out, scene, rows, t0):
    tv = [r["push_travel_m"] or 0 for r in rows]
    summ = {"scene": scene, "takes": len(rows), "out": sum(r["out"] for r in rows),
            "out_and_standing": sum(r["out_and_standing"] for r in rows),
            "tower_fell": sum(r["tower_fell"] for r in rows),
            "tops": sum(1 for r in rows if "top" in r), "tops_ok": sum(1 for r in rows if r.get("top")),
            "push_travel_mm": {"mean": round(1000 * float(np.mean(tv)), 1) if tv else None,
                               "min": round(1000 * float(np.min(tv)), 1) if tv else None,
                               "max": round(1000 * float(np.max(tv)), 1) if tv else None},
            "tower_moved_mm_max": round(1000 * max([r["tower_moved_m"] for r in rows] or [0]), 1),
            "rows": rows, "wall_s": round(time.time() - t0, 1)}
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        json.dump(summ, open(out, "w"), indent=1)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", action="store_true")
    ap.add_argument("--scene", default="jenga")
    ap.add_argument("--layers", default=None, help="comma list of 0-based layers")
    ap.add_argument("--slots", default="abc")
    ap.add_argument("--arms", default=None, help="comma list of pushers to cycle through")
    ap.add_argument("--no-top", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="{}", help='scene config, e.g. {"lean": 0.003}')
    ap.add_argument("--out", default=os.path.expanduser("~/edwin-coord/runs/s1b/takes.json"))
    a = ap.parse_args()
    if a.takes:
        s = run_takes(a.scene, a.out, [int(x) for x in a.layers.split(",")] if a.layers else None, a.slots,
                      [int(x) for x in a.arms.split(",")] if a.arms else None, a.seed, not a.no_top,
                      json.loads(a.config))
        print(json.dumps({k: v for k, v in s.items() if k != "rows"}))


if __name__ == "__main__":
    main()
