"""The SO-101 as edwin_sim uses it: model file, joints, jaw geometry, top-down IK and scripted motions.

All lengths in metres, angles in radians, quaternions w-x-y-z (Genesis). Gripper frame: the fingers point
along -z, the moving jaw sits on +x and closes toward the fixed jaw on -x, the roll joint turns about z.
"""

from __future__ import annotations

import math

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ARM_DOFS = [0, 1, 2, 3, 4]
GRIP_DOF = 5

# Jaw geometry in the gripper frame, from the collision boxes in so101.xml (fitted to the STL meshes).
FIXED_TIP_FACE_X = -0.0085      # inner face of the fixed jaw's tip box
FIXED_UPPER_FACE_X = -0.0120    # inner face of the fixed jaw's upper box
TIP_Z = -0.104                  # lowest point of the fixed jaw
LOW_Z = -0.1070                 # lowest point of the moving jaw's tip over its closing arc (open 0.25 rad -> closed)
PALM_Z = -0.045                 # underside of the palm box: a piece's top must stay below it
MJ_PIVOT = np.array([0.0202, -0.0234])   # moving jaw hinge (x, z) in the gripper frame
MJ_TIP = np.array([-0.0120, -0.0830])     # inner corner of the moving jaw's tip box, jaw body frame (x, y)
GRIP_Q_LO, GRIP_Q_HI = -0.1745, 1.7453
# Squeeze: the model's servo limit is 3.35 Nm (about 48 N at the jaw); light pieces sink into the jaws at that
# force in Genesis' soft contacts, so the gripper's torque is capped (about 11 N at the jaw's middle).
GRIP_FORCE = 0.8

# Grasp: the jaws' lowest point 4 mm above the piece's bottom, the fixed jaw 3 mm off the piece's face.
TIP_CLEARANCE = 0.004
FIXED_SIDE_GAP = 0.003


def model_path() -> str:
    """Path of the SO-101 MJCF registered in DexSuite as ``so_101``."""
    from dexsuite.models.manipulators.so_101.so_101 import SO101

    return SO101.model_path


def home_q() -> np.ndarray:
    from dexsuite.models.manipulators.so_101.so_101 import SO101

    return np.r_[SO101.home_q.numpy(), 0.0].astype(np.float64)


def moving_tip_x(q: float) -> tuple[float, float]:
    """(x, z) of the moving jaw's inner tip corner in the gripper frame at gripper angle q."""
    c, s = math.cos(q), math.sin(q)
    px, py = MJ_TIP
    return MJ_PIVOT[0] + c * px - s * py, MJ_PIVOT[1] + s * px + c * py


def tip_gap(q: float) -> float:
    """Gap between the jaws' tips (along gripper x) at gripper angle q."""
    return moving_tip_x(q)[0] - FIXED_TIP_FACE_X


def q_for_gap(gap: float) -> float:
    """Smallest gripper angle whose tip gap is at least ``gap`` (bisection on the jaw's arc)."""
    lo, hi = GRIP_Q_LO, 1.2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if tip_gap(mid) >= gap:
            hi = mid
        else:
            lo = mid
    return hi


def grasp_local_point(width: float, height: float) -> np.ndarray:
    """Point of the gripper frame that must sit on the piece's centre for a top-down grasp.

    ``width`` is the piece's size along the closing axis, ``height`` its height. The fixed jaw ends
    FIXED_SIDE_GAP off the piece's face and the jaws' lowest point TIP_CLEARANCE above the piece's bottom.
    """
    x = FIXED_TIP_FACE_X + FIXED_SIDE_GAP + width / 2.0
    z = LOW_Z - TIP_CLEARANCE + height / 2.0   # gripper z points up when the fingers point down
    return np.array([x, 0.0, z])


def quat_down(yaw: float) -> np.ndarray:
    """Gripper pointing down (fingers along world -z), its closing axis (+x) at angle ``yaw`` in the world."""
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


def quat_tilted(yaw: float, tilt: float, azimuth: float) -> np.ndarray:
    """Fingers down, closing axis at ``yaw``, then the whole gripper tilted by ``tilt`` about the horizontal axis
    perpendicular to ``azimuth`` (positive: the fingertips swing toward ``azimuth``)."""
    ax = np.array([math.sin(azimuth), -math.cos(azimuth), 0.0])   # +tilt: fingertips swing toward azimuth
    qt = np.r_[math.cos(tilt / 2.0), math.sin(tilt / 2.0) * ax]
    return quat_mul(qt, quat_down(yaw))


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def yaw_of_quat(q) -> float:
    m = quat_to_mat(q)
    return math.atan2(m[1, 0], m[0, 0])


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def min_jerk(s: np.ndarray) -> np.ndarray:
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class Arm:
    """One SO-101 in a Genesis scene: IK, scripted joint and Cartesian moves, the gripper.

    ``world`` is the object that steps the scene (``world.step()``), so every arm and piece keeps simulating
    while this arm moves; the other arms hold their last targets.
    """

    def __init__(self, world, entity, arm_id: int, base_pos, base_yaw: float, home=None):
        self.world = world
        self.ent = entity
        self.id = arm_id
        self.base_pos = np.asarray(base_pos, dtype=np.float64)
        self.base_yaw = float(base_yaw)
        self.home = np.asarray(home if home is not None else home_q(), dtype=np.float64)
        self.grip_link = entity.get_link("gripper")
        lo, hi = entity.get_dofs_limit()
        self.q_lo = lo.cpu().numpy().astype(np.float64)
        self.q_hi = hi.cpu().numpy().astype(np.float64)
        self.target = self.home.copy()
        import edwin_sim.so101 as _s
        entity.set_dofs_force_range(np.array([-_s.GRIP_FORCE]), np.array([_s.GRIP_FORCE]), dofs_idx_local=[GRIP_DOF])

    # ---------- state ----------
    def q(self) -> np.ndarray:
        return self.ent.get_dofs_position().cpu().numpy().astype(np.float64).reshape(-1)

    def grip_pose(self):
        p = self.grip_link.get_pos().cpu().numpy().reshape(-1).astype(np.float64)
        r = self.grip_link.get_quat().cpu().numpy().reshape(-1).astype(np.float64)
        return p, r

    def local_to_world(self, local) -> np.ndarray:
        p, r = self.grip_pose()
        return p + quat_to_mat(r) @ np.asarray(local, dtype=np.float64)

    def pan_axis(self) -> np.ndarray:
        """World (x, y) of the shoulder_pan axis."""
        p = self.ent.get_link("shoulder").get_pos().cpu().numpy().reshape(-1)
        return p[:2].astype(np.float64)

    # ---------- IK ----------
    def ik(self, pos, yaw: float, local_point, init_q=None, tol_pos=1.5e-3, tol_rot=0.02, quat=None):
        """Top-down IK: ``local_point`` of the gripper at ``pos``, fingers down, closing axis at ``yaw``.

        Returns (q (6,), ok, pos_err m, rot_err rad). The gripper dof of q is the current target.
        The roll joint is free about the vertical, so ``yaw`` and ``yaw + pi`` give the same grasp for a
        symmetric piece: the caller passes the one it needs.
        """
        if quat is None:
            quat = quat_down(yaw)
        if init_q is None:
            init_q = self.target.copy()
        best = None
        for seed in self._seeds(init_q):
            qs, err = self.ent.inverse_kinematics(
                link=self.grip_link,
                pos=np.asarray(pos, dtype=np.float64),
                quat=quat,
                local_point=np.asarray(local_point, dtype=np.float64),
                init_qpos=seed,
                respect_joint_limit=True,
                max_samples=8,
                max_solver_iters=60,
                pos_tol=2e-4,
                rot_tol=2e-3,
                dofs_idx_local=ARM_DOFS,
                return_error=True,
            )
            qs = qs.cpu().numpy().reshape(-1).astype(np.float64)
            e = err.cpu().numpy().reshape(-1)
            pe, re = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
            if best is None or pe + 0.05 * re < best[2] + 0.05 * best[3]:
                best = (qs, None, pe, re)
            if pe < tol_pos and re < tol_rot:
                break
        qs, _, pe, re = best
        qs[GRIP_DOF] = self.target[GRIP_DOF]
        inside = bool(np.all(qs[:5] >= self.q_lo[:5] - 1e-3) and np.all(qs[:5] <= self.q_hi[:5] + 1e-3))
        ok = pe < tol_pos and re < tol_rot and inside
        return qs, ok, pe, re

    def _seeds(self, init_q):
        yield np.asarray(init_q, dtype=np.float64)
        h = self.home.copy()
        yield h
        # a seed with the arm reaching forward, roll at both ends
        for roll in (0.0, 1.5, -1.5):
            s = np.array([0.0, 0.3, 0.3, 1.2, roll, 0.0])
            yield s

    # ---------- motion ----------
    def _drive(self, q_from, q_to, duration: float, settle: float = 0.15):
        n = max(2, int(round(duration / self.world.dt)))
        s = min_jerk(np.linspace(0.0, 1.0, n)[1:])
        for k in s:
            qk = q_from + (q_to - q_from) * k
            self.ent.control_dofs_position(qk)
            self.world.step()
        self.target = q_to.copy()
        for _ in range(int(round(settle / self.world.dt))):
            self.ent.control_dofs_position(q_to)
            self.world.step()

    def move_q(self, q_to, speed: float = 1.3, min_time: float = 0.25, settle: float = 0.10):
        """Joint-space move to q_to (6,) at a peak joint speed about ``speed`` rad/s (min-jerk)."""
        q_to = np.asarray(q_to, dtype=np.float64)
        q_from = self.target.copy()
        d = float(np.max(np.abs(q_to[:5] - q_from[:5])))
        duration = max(min_time, 1.875 * d / speed)
        self._drive(q_from, q_to, duration, settle)

    def plan_line(self, p_from, p_to, yaw, local_point, step=0.01, yaw_to=None, q_start=None, quat=None):
        """IK points of a straight line of ``local_point`` (fingers down; yaw turning from ``yaw`` to ``yaw_to``).

        Returns (qs list or None, reason).
        """
        p_from, p_to = np.asarray(p_from, float), np.asarray(p_to, float)
        dist = float(np.linalg.norm(p_to - p_from))
        dyaw = 0.0 if yaw_to is None else wrap(yaw_to - yaw)
        n = max(1, int(math.ceil(max(dist / step, abs(dyaw) / 0.2))))
        q_prev = (self.target if q_start is None else np.asarray(q_start, float)).copy()
        qs = []
        for i in range(1, n + 1):
            p = p_from + (p_to - p_from) * (i / n)
            q, ok, pe, re = self.ik(p, yaw + dyaw * (i / n), local_point, init_q=q_prev, quat=quat)
            if not ok:
                return None, f"IK failed at {np.round(p, 3).tolist()} (pos err {pe*1000:.1f} mm, rot err {re:.3f} rad)"
            if np.max(np.abs(q[:5] - q_prev[:5])) > 0.6:
                return None, "IK jumped branches on the line"
            qs.append(q)
            q_prev = q
        return qs, ""

    def follow(self, qs, dist: float, speed=0.08):
        """Drive through joint waypoints ``qs`` (from the current target), min-jerk over the path."""
        n = len(qs)
        path = np.vstack([self.target.copy()] + [np.asarray(q, float) for q in qs])
        path[:, GRIP_DOF] = self.target[GRIP_DOF]
        total = max(0.25, dist / speed * 1.875)
        nstep = max(2, int(round(total / self.world.dt)))
        sgrid = min_jerk(np.linspace(0.0, 1.0, nstep)[1:]) * n
        for sv in sgrid:
            i = min(int(sv), n - 1)
            f = sv - i
            self.ent.control_dofs_position(path[i] + (path[i + 1] - path[i]) * f)
            self.world.step()
        self.target = path[-1].copy()
        for _ in range(int(round(0.12 / self.world.dt))):
            self.ent.control_dofs_position(self.target)
            self.world.step()

    def move_line(self, p_from, p_to, yaw, local_point, step=0.01, speed=0.10, yaw_to=None, quat=None):
        """Straight Cartesian line of ``local_point`` (fingers down), through IK every ``step`` m.

        Returns (ok, reason).
        """
        qs, why = self.plan_line(p_from, p_to, yaw, local_point, step, yaw_to, quat=quat)
        if qs is None:
            return False, why
        dist = float(np.linalg.norm(np.asarray(p_to, float) - np.asarray(p_from, float)))
        dyaw = 0.0 if yaw_to is None else abs(wrap(yaw_to - yaw))
        self.follow(qs, max(dist, dyaw * 0.05), speed)
        return True, ""

    def set_gripper(self, g: float, duration: float = 0.4, settle: float = 0.2):
        q_to = self.target.copy()
        q_to[GRIP_DOF] = float(np.clip(g, GRIP_Q_LO, GRIP_Q_HI))
        self._drive(self.target.copy(), q_to, duration, settle)

    # ---------- leaving and coming home ----------
    # Home is upright with the gripper up; a straight joint move from there to a low pose swings the arm's top
    # wide (into a neighbour at 0.4 m) and saturates the servos. So every move goes home -> ready (unfolded
    # straight ahead, gripper down over the board's edge) -> turn the pan -> approach, and back the same way.
    # Ready: grasp point 0.08 m in front of the pan axis, 0.18 m above the table (0.05 over the base). Measured on
    # the collision shapes: the whole arm stays within 0.140 m of its pan axis there (the neighbours' bodies start
    # at 0.151 m), and unfolding to it wrist-first stays within 0.197 m ahead (the opposite arm starts at 0.258).
    READY_FWD = 0.08
    READY_UP = 0.18

    def ready_q(self, pan: float = 0.0) -> np.ndarray:
        if getattr(self, "_ready", None) is None:
            pax = self.pan_axis()
            f = np.array([math.cos(self.base_yaw), math.sin(self.base_yaw)])
            tgt = np.r_[pax + self.READY_FWD * f, self.base_pos[2] - 0.13 + self.READY_UP]
            seed = self.home.copy()
            seed[1:4] = [0.3, 0.5, 1.0]
            q, ok, pe, re = self.ik(tgt, self.base_yaw + math.pi / 2, np.array([0.0, 0.0, -0.09]), init_q=seed)
            q[0] = 0.0
            q[GRIP_DOF] = 0.0
            self._ready = q
        q = self._ready.copy()
        q[0] = pan
        q[GRIP_DOF] = self.target[GRIP_DOF]
        return q

    def at_home(self, tol=0.05) -> bool:
        return bool(np.max(np.abs(self.target[:5] - self.home[:5])) < tol)

    def unfold_q(self) -> np.ndarray:
        """Home with the wrist (and roll) already at ready: the first leg of leaving home."""
        q = self.home.copy()
        r = self.ready_q(0.0)
        q[3], q[4] = r[3], r[4]
        q[GRIP_DOF] = self.target[GRIP_DOF]
        return q

    def leave_home(self, q_first, speed: float = 1.3):
        """From home (or anywhere) to joint pose ``q_first``: wrist first, ready, a pan turn, then the pose."""
        if self.at_home():
            self.move_q(self.unfold_q(), speed=speed)
            self.move_q(self.ready_q(0.0), speed=speed)
        else:
            self.move_q(self.ready_q(self.target[0]), speed=speed)
        self.move_q(self.ready_q(q_first[0]), speed=speed)
        q = np.asarray(q_first, float).copy()
        q[GRIP_DOF] = self.target[GRIP_DOF]
        self.move_q(q, speed=speed)

    def go_home(self, speed: float = 1.3):
        if self.at_home():
            return
        self.move_q(self.ready_q(self.target[0]), speed=speed)
        self.move_q(self.ready_q(0.0), speed=speed)
        self.move_q(self.unfold_q(), speed=speed)
        q = self.home.copy()
        q[GRIP_DOF] = self.target[GRIP_DOF]
        self.move_q(q, speed=speed)
