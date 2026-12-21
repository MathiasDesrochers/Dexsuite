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
