"""Inverse kinematics for one SO-101, solved in MuJoCo on the same MJCF, in the arm's own base frame.

Why not Genesis' IK: in Genesis 0.4.3 ``RigidEntity.inverse_kinematics`` indexes its per-entity buffer
``_IK_delta_qpos`` (sized to the entity's 6 dofs) with the solver's global dof indices
(``engine/solvers/rigid/abd/inverse_kinematics.py``, "IK_delta_qpos uses the original indexing"). With four
arms in one scene, IK on arms 2 to 4 writes past that buffer on the CPU backend and corrupts other state: arm 1's
joints moved by more than 1 rad while only arm 3 was being solved (measured). MuJoCo's forward kinematics matches
Genesis' on this model to 5e-8 m (model_check), so the joint angles found here drive the Genesis arm directly.

Damped least squares on the 5 arm joints, position of a point on the gripper plus the gripper's orientation,
joint limits clamped, several seeds.
"""

from __future__ import annotations

import math

import numpy as np

_MODEL = {}


def _model(path):
    import mujoco

    if path not in _MODEL:
        m = mujoco.MjModel.from_xml_path(path)
        d = mujoco.MjData(m)
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        names = [m.joint(i).name for i in range(m.njnt)]
        _MODEL[path] = (m, d, bid, names)
    return _MODEL[path]


def _quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _rotvec(R):
    """Axis-angle vector of a rotation matrix."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    ang = math.acos(c)
    if ang < 1e-9:
        return np.zeros(3)
    if abs(ang - math.pi) < 1e-6:
        w, v = np.linalg.eigh((R + np.eye(3)) / 2)
        axis = v[:, np.argmax(w)]
        return axis * ang
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(ang))
    return v * ang


class SO101IK:
    def __init__(self, model_path, joint_names, lo, hi):
        import mujoco

        self.mj = mujoco
        self.m, self.d, self.bid, names = _model(model_path)
        self.qadr = [self.m.jnt_qposadr[names.index(n)] for n in joint_names[:5]]
        self.dadr = [self.m.jnt_dofadr[names.index(n)] for n in joint_names[:5]]
        self.lo = np.asarray(lo[:5], float)
        self.hi = np.asarray(hi[:5], float)

    def fk(self, q5, local_point):
        d = self.d
        d.qpos[:] = 0
        for k, a in enumerate(self.qadr):
            d.qpos[a] = q5[k]
        self.mj.mj_kinematics(self.m, d)
        self.mj.mj_comPos(self.m, d)
        R = d.xmat[self.bid].reshape(3, 3).copy()
        p = d.xpos[self.bid] + R @ local_point
        return p, R

    def solve(self, pos, quat, local_point, seeds, rot_weight=0.3, iters=120, tol_pos=2e-4, tol_rot=2e-3):
        """Target ``local_point`` of the gripper at ``pos`` with orientation ``quat`` (base frame).

        Returns (q5, pos_err m, rot_err rad) of the best seed.
        """
        Rt = _quat_to_mat(quat)
        lp = np.asarray(local_point, float)
        best = None
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        for seed in seeds:
            q = np.clip(np.asarray(seed, float)[:5], self.lo, self.hi)
            lam = 0.02
            for _ in range(iters):
                p, R = self.fk(q, lp)
                ep = pos - p
                er = _rotvec(Rt @ R.T)
                pe, re = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
                if pe < tol_pos and re < tol_rot:
                    break
                self.mj.mj_jac(self.m, self.d, jacp, jacr, p, self.bid)
                J = np.vstack([jacp[:, self.dadr], rot_weight * jacr[:, self.dadr]])
                e = np.r_[ep, rot_weight * er]
                dq = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), e)
                n = float(np.max(np.abs(dq)))
                if n > 0.3:
                    dq *= 0.3 / n
                q = np.clip(q + dq, self.lo, self.hi)
            p, R = self.fk(q, lp)
            pe = float(np.linalg.norm(pos - p))
            re = float(np.linalg.norm(_rotvec(Rt @ R.T)))
            if best is None or pe + 0.05 * re < best[1] + 0.05 * best[2]:
                best = (q.copy(), pe, re)
            if pe < tol_pos * 5 and re < tol_rot * 5:
                break
        return best


OWN_GAP = 0.003      # m: the camera on the gripper keeps this far from the arm's own links
# MuJoCo 3 takes the larger of two shapes' margins, MuJoCo 4 their sum. An arm's own shapes have none, but its camera has
# OWN_GAP: against an obstacle the obstacle's own margin counts (``too_far``), in both.


def own_camera(m, label) -> set:
    """The solid shapes of the camera an arm carries (none on the bare arm), and their margin set to ``OWN_GAP``."""
    from edwin_sim.so101_camera import BODIES

    out = {g for g in range(m.ngeom) if label[g] is None and m.body(m.geom_bodyid[g]).name in BODIES and m.geom_contype[g]}
    for g in out:
        m.geom_margin[g] = OWN_GAP
    return out


def camera_on_self(m, d, label, cam) -> set:
    """'wrist_d435i - own lower_arm' for every contact of the camera with the arm that carries it. MuJoCo leaves out the
    wrist and the moving finger (one joint away): measured apart, 2 mm clear or more at every angle."""
    out = set()
    for i in range(d.ncon):
        g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
        if (g1 in cam) != (g2 in cam) and label[g1] is None and label[g2] is None:
            a, b = (g1, g2) if g1 in cam else (g2, g1)
            out.add(f"{m.body(m.geom_bodyid[a]).name} - own {m.body(m.geom_bodyid[b]).name}")
    return out


def too_far(m, c, own, obstacle, cam) -> bool:
    """A contact of the camera with an obstacle that is still outside the obstacle's own margin."""
    return own in cam and c.dist > m.geom_margin[obstacle]


class SceneCheck:
    """Collision check of one arm's joint pose against the fixed scene, in MuJoCo on the same collision shapes
    Genesis uses (meshes as convex hulls, the jaw and palm boxes): the four risers, the table top and the other
    three arms standing at home (whole SO-101 models attached at their base poses). Built in this arm's base frame.
    Pieces, the Connect Four rack and the Jenga tower are not in it.

    ``hits(q6)`` -> list of 'link - obstacle' for every contact between this arm and an obstacle closer than the
    obstacle's margin (risers 8 mm: the arm lags its commanded path by a few mm while moving, and with 3 mm a low
    carry that planned clear still grazed a riser; the other arms 4 mm: 8 mm refused reaches toward the centre that
    clear a neighbour's home pose in sim; the table only when a geom goes 0.5 mm into it). With a camera on the
    gripper, also for the camera or its bracket within 3 mm of the arm's own links.
    """

    MARGIN = 0.008       # risers
    ARM_MARGIN = 0.004   # the other arms at home

    def __init__(self, model_path, joint_names, base_pos, base_yaw, risers, table, other_arms, home_q):
        import mujoco

        self.mj = mujoco
        base_pos = np.asarray(base_pos, float)
        c, s = math.cos(-base_yaw), math.sin(-base_yaw)
        Rinv = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        qyaw = [math.cos(-base_yaw / 2), 0.0, 0.0, math.sin(-base_yaw / 2)]
        spec = mujoco.MjSpec.from_file(model_path)
        wb = spec.worldbody

        def add(name, pos_w, half, margin):
            g = wb.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size = list(half)
            g.pos = list(Rinv @ (np.asarray(pos_w, float) - base_pos))
            g.quat = list(qyaw)
            g.margin = margin
            g.contype = 1
            g.conaffinity = 1
            g.group = 4

        for k, (center, half) in risers.items():
            add(f"riser {k}", center, half, self.MARGIN)
        add("table", table[0], table[1], 0.0)
        for a, (bp, by) in other_arms.items():
            child = mujoco.MjSpec.from_file(model_path)
            rel = by - base_yaw
            fr = wb.add_frame(pos=list(Rinv @ (np.asarray(bp, float) - base_pos)),
                              quat=[math.cos(rel / 2), 0.0, 0.0, math.sin(rel / 2)])
            fr.attach_body(child.worldbody.first_body(), f"o{a}_", "")
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        jn = [self.m.joint(i).name for i in range(self.m.njnt)]
        self.qadr = [self.m.jnt_qposadr[jn.index(n)] for n in joint_names[:6]]
        for a in other_arms:
            for k, n in enumerate(joint_names[:6]):
                self.d.qpos[self.m.jnt_qposadr[jn.index(f"o{a}_{n}")]] = home_q[k]
        self.m.geom_margin[:] = np.where(self.m.geom_margin > 0, self.m.geom_margin, 0.0)
        self.label = {}      # geom -> obstacle label, or None for this arm's own geoms
        for gi in range(self.m.ngeom):
            nm = self.m.geom(gi).name
            body = self.m.body(self.m.geom_bodyid[gi]).name
            if nm.startswith(("riser ", "table")):
                self.label[gi] = nm
            elif body.startswith("o") and "_" in body and body[1:body.index("_")].isdigit():
                self.label[gi] = f"arm {body[1:body.index('_')]}"
                self.m.geom_margin[gi] = self.ARM_MARGIN
            else:
                self.label[gi] = None
        self.cam = own_camera(self.m, self.label)

    def hits(self, q6):
        m, d = self.m, self.d
        for k, a in enumerate(self.qadr):
            d.qpos[a] = q6[k]
        self.mj.mj_fwdPosition(m, d)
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
