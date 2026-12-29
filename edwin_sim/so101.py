"""The SO-101 as edwin_sim uses it: model file, joints, jaw geometry, top-down IK and scripted motions.

All lengths in metres, angles in radians, quaternions w-x-y-z (Genesis). Gripper frame: the fingers point
along -z, the moving jaw sits on +x and closes toward the fixed jaw on -x, the roll joint turns about z.
"""

from __future__ import annotations

import heapq
import itertools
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

    n = 5              # joints, the gripper not counted
    camera = False     # True: the D435i on its bracket is on the gripper (``so101_camera``)

    def __init__(self, world, entity, arm_id: int, base_pos, base_yaw: float, home=None, camera: bool = False):
        self.world = world
        self.camera = bool(camera)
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

    def model(self) -> str:
        """The model file this arm plans with."""
        if not self.camera:
            return model_path()
        from edwin_sim import so101_camera

        return so101_camera.model_path()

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
    def ik(self, pos, yaw: float, local_point, init_q=None, tol_pos=1.5e-3, tol_rot=0.02, quat=None, near=False):
        """IK: ``local_point`` of the gripper at world ``pos``; fingers down with the closing axis at ``yaw``
        (or the world orientation ``quat``). Solved in MuJoCo on the same model, in this arm's base frame
        (``edwin_sim.mjik``: Genesis 0.4.3's IK corrupts other arms' state when several arms share a scene).

        ``near``: only from ``init_q``, not from the other starting poses too.
        Returns (q (6,), ok, pos_err m, rot_err rad). The gripper dof of q is the current target.
        """
        from edwin_sim.mjik import SO101IK

        if getattr(self, "_mjik", None) is None:
            self._mjik = SO101IK(self.model(), JOINTS, self.q_lo, self.q_hi)
        if quat is None:
            quat = quat_down(yaw)
        if init_q is None:
            init_q = self.target.copy()
        c, s_ = math.cos(-self.base_yaw), math.sin(-self.base_yaw)
        Rinv = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        pb = Rinv @ (np.asarray(pos, float) - self.base_pos)
        qb = quat_mul(np.array([math.cos(-self.base_yaw / 2), 0.0, 0.0, math.sin(-self.base_yaw / 2)]),
                      np.asarray(quat, float))
        q5, pe, re = self._mjik.solve(pb, qb, np.asarray(local_point, float),
                                      [np.asarray(init_q, float)] if near else list(self._seeds(init_q)))
        qs = np.r_[q5, self.target[GRIP_DOF]]
        inside = bool(np.all(qs[:5] >= self.q_lo[:5] - 1e-3) and np.all(qs[:5] <= self.q_hi[:5] + 1e-3))
        ok = pe < tol_pos and re < tol_rot and inside
        return qs, ok, pe, re

    def hits(self, q):
        """What the arm at joint pose ``q`` (6,) would hit in the fixed scene (mjik.SceneCheck): [] if nothing."""
        if getattr(self, "_scene_check", None) is None:
            from edwin_sim import layout as L
            from edwin_sim.mjik import SceneCheck

            risers = {}
            for a in L.ARM_DIRS:
                c, size = L.riser_pose(a)
                risers[a] = (np.asarray(c), np.asarray(size) / 2.0)
            table = (np.array([0.0, 0.0, -L.TABLE_THICK / 2]), np.array([L.TABLE_SIZE / 2, L.TABLE_SIZE / 2,
                                                                         L.TABLE_THICK / 2]))
            others = {a: L.arm_base_pose(a) for a in L.ARM_DIRS if a != self.id}
            self._scene_check = SceneCheck(self.model(), JOINTS, self.base_pos, self.base_yaw, risers, table, others,
                                           self.home)
        return self._scene_check.hits(np.asarray(q, float))

    def _seeds(self, init_q):
        yield np.asarray(init_q, dtype=np.float64)
        h = self.home.copy()
        yield h
        # seeds with the arm reaching forward, roll at both ends
        for roll in (0.0, 1.5, -1.5):
            yield np.array([init_q[0], 0.3, 0.3, 1.2, roll, 0.0])
            yield np.array([init_q[0], 0.8, 0.5, 0.3, roll, 0.0])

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

    def plan_line(self, p_from, p_to, yaw, local_point, step=0.01, yaw_to=None, q_start=None, quat=None,
                  check=True):
        """IK points of a straight line of ``local_point`` (fingers down; yaw turning from ``yaw`` to ``yaw_to``).

        Every point is checked against the fixed scene (``hits``) unless ``check`` is false.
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
            # a line goes on from where the arm is; with the camera many more lines get tried, so no other start for them
            q, ok, pe, re = self.ik(p, yaw + dyaw * (i / n), local_point, init_q=q_prev, quat=quat, near=self.camera)
            if not ok:
                return None, f"IK failed at {np.round(p, 3).tolist()} (pos err {pe*1000:.1f} mm, rot err {re:.3f} rad)"
            if np.max(np.abs(q[:5] - q_prev[:5])) > 0.6:
                return None, "IK jumped branches on the line"
            if check:
                hit = self.hits(q)
                if hit:
                    return None, f"the arm would hit {', '.join(hit)} at {np.round(p, 3).tolist()}"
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
        err = float(np.max(np.abs(self.q()[:5] - self.target[:5])))
        if err > 0.08:
            hit = self.touching()
            return False, (f"blocked on the way ({err:.2f} rad off the commanded joints"
                           + (f"; touching {', '.join(hit)}" if hit else "") + ")")
        return True, ""

    def touching(self) -> list:
        """What this arm touches now (World.touching): one line per link and the thing it touches."""
        f = getattr(self.world, "touching", None)
        return f(self.ent) if f is not None else []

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
    # With the camera on, the gripper is half a turn round: the camera is on the outer side, over the board. The other
    # way pushes it into the arm's own shoulder.
    READY_FWD = 0.08
    READY_UP = 0.18

    def ready_q(self, pan: float = 0.0) -> np.ndarray:
        if getattr(self, "_ready", None) is None:
            pax = self.pan_axis()
            f = np.array([math.cos(self.base_yaw), math.sin(self.base_yaw)])
            tgt = np.r_[pax + self.READY_FWD * f, self.base_pos[2] - 0.13 + self.READY_UP]
            seed = self.home.copy()
            seed[1:4] = [0.3, 0.5, 1.0]
            yaw = self.base_yaw + math.pi / 2
            if self.camera:
                seed[4], yaw = -1.5, self.base_yaw - math.pi / 2
            q, ok, pe, re = self.ik(tgt, yaw, np.array([0.0, 0.0, -0.09]), init_q=seed)
            q[0] = 0.0
            q[GRIP_DOF] = 0.0
            self._ready = q
        q = self._ready.copy()
        q[0] = pan
        q[GRIP_DOF] = self.target[GRIP_DOF]
        return q

    def fk_world(self, q, local_point):
        """World position and rotation of ``local_point`` of the gripper at joint pose ``q`` (MuJoCo FK)."""
        from edwin_sim.mjik import SO101IK

        if getattr(self, "_mjik", None) is None:
            self._mjik = SO101IK(self.model(), JOINTS, self.q_lo, self.q_hi)
        p, R = self._mjik.fk(np.asarray(q, float)[:5], np.asarray(local_point, float))
        c, s_ = math.cos(self.base_yaw), math.sin(self.base_yaw)
        Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        return self.base_pos + Rz @ p, Rz @ R

    def go_to(self, point, yaw, local_point, speed: float = 1.3):
        """From home (or ready) to ``local_point`` at ``point`` (fingers down, closing axis ``yaw``): unfold to
        ready, turn the pan toward the point, then a straight line in the arm's own vertical plane. The line (or, if
        it has no IK, a joint move) is planned and checked against the fixed scene before anything moves.

        Returns (ok, reason); not ok means the arm did not move."""
        q_t, ok, pe, re = self.ik(point, yaw, local_point, init_q=self.ready_q(0.0))
        if not ok:
            return False, f"IK at {np.round(point, 3).tolist()} ({pe*1000:.1f} mm)"
        qr = self.ready_q(q_t[0])
        p0, R0 = self.fk_world(qr, local_point)
        y0 = math.atan2(R0[1, 0], R0[0, 0])
        qs, why = self.plan_line(p0, point, y0, local_point, step=0.012, yaw_to=yaw, q_start=qr)
        if qs is None:
            for f in np.linspace(0.0, 1.0, 25)[1:]:
                hit = self.hits(qr + (q_t - qr) * f)
                if hit:
                    return False, f"{why}; a joint move there would hit {', '.join(hit)}"
        if self.at_home():
            self.move_q(self.unfold_q(), speed=speed)
            self.move_q(self.ready_q(0.0), speed=speed)
        else:
            self.move_q(self.ready_q(self.target[0]), speed=speed)
        self.move_q(qr, speed=speed)
        if qs is None:
            self.move_q(q_t, speed=speed)
        else:
            self.follow(qs, float(np.linalg.norm(np.asarray(point) - p0)), 0.12)
        return True, ""

    def to_ready(self, pan: float, speed: float = 1.3):
        """From home (or anywhere near ready) to the ready pose turned to ``pan``."""
        if self.at_home():
            self.move_q(self.unfold_q(), speed=speed)
            self.move_q(self.ready_q(0.0), speed=speed)
        else:
            self.move_q(self.ready_q(self.target[0]), speed=speed)
        self.move_q(self.ready_q(pan), speed=speed)

    # Lowest height of the grasp point at (x, y) on the way back, beside not going below where it starts (the Connect
    # Four rack: set by ``scenes.plan_disc_carry``).
    over = None

    def way_back(self, local_point, q_start=None):
        """With the camera on: joint poses from ``q_start`` (just off the place, fingers down) to a ready pose, every one
        clear of the fixed scene and of the arm itself; None if there is no such way.

        The gripper mostly has to turn half round on the way, and the camera swings wide with it: into a neighbour's
        shoulder if it turns beside one. So the straight joint move first, then the shortest way through a grid of poses
        between the two: how far the arm is folded back, where the pan points, how far the gripper has turned."""
        q0 = (self.target if q_start is None else np.asarray(q_start, float)).copy()
        qr = self.ready_q(q0[0])
        z0 = min(self.fk_world(q0, local_point)[0][2], self.fk_world(qr, local_point)[0][2]) - 0.002

        def clear(q):
            if self.hits(q):
                return False
            p = self.fk_world(q, local_point)[0]
            return p[2] >= max(z0, (self.over(p[0], p[1]) if self.over else 0.0) - 1e-3)

        def leg(qa, qb):
            n = max(1, int(math.ceil(float(np.max(np.abs(qb[:5] - qa[:5]))) / 0.05)))
            qs = [qa + (qb - qa) * (k / n) for k in range(1, n + 1)]
            return qs if all(clear(q) for q in qs) else None

        qs = leg(q0, qr)
        if qs is not None:
            return qs
        FOLD, PAN, ROLL = 6, 6, 8          # steps of the grid

        def pose(c):
            f, p, r = c[0] / FOLD, c[1] / PAN, c[2] / ROLL
            q = q0 + (qr - q0) * f
            q[0], q[4], q[GRIP_DOF] = q0[0] * (1 - p), q0[4] + (qr[4] - q0[4]) * r, q0[GRIP_DOF]
            return q

        done, best, back, free = set(), {(0, 0, 0): 0.0}, {}, {}
        heap = [(0.0, (0, 0, 0))]
        while heap:
            cost, c = heapq.heappop(heap)
            if c in done:
                continue
            done.add(c)
            if c[0] == FOLD and c[2] == ROLL:              # ready, turned to some pan: home from there is clear
                way = [c]
                while way[-1] in back:
                    way.append(back[way[-1]])
                qs = []
                for a, b in zip(way[:0:-1], way[-2::-1]):
                    qs += leg(pose(a), pose(b))
                return qs
            qc = pose(c)
            for d in itertools.product((-1, 0, 1), repeat=3):
                n = tuple(x + y for x, y in zip(c, d))
                if n in done or not (0 <= n[0] <= FOLD and 0 <= n[1] <= PAN and 0 <= n[2] <= ROLL):
                    continue
                qn = pose(n)
                if n not in free:
                    free[n] = clear(qn)
                if not free[n]:
                    continue
                new = cost + float(np.max(np.abs(qn[:5] - qc[:5]))) + 0.01
                if new < best.get(n, 1e9) and leg(qc, qn) is not None:
                    best[n], back[n] = new, c
                    heapq.heappush(heap, (new, n))
        return None

    def come_back(self, local_point, speed: float = 1.3):
        """From wherever the gripper is (fingers down) straight back to ready, then home."""
        if self.camera:
            qs = self.way_back(local_point)
            if qs is not None:
                self.follow(qs, 0.05 * len(qs), speed)
                self.go_home(speed)
                return
        qr = self.ready_q(self.target[0])
        p0 = self.fk_world(self.target, local_point)[0]
        p1, R1 = self.fk_world(qr, local_point)
        _, R0 = self.fk_world(self.target, local_point)
        y0 = math.atan2(R0[1, 0], R0[0, 0])
        y1 = math.atan2(R1[1, 0], R1[0, 0])
        qs, why = self.plan_line(p0, p1, y0, local_point, step=0.012, yaw_to=y1)
        if qs is not None:
            self.follow(qs, float(np.linalg.norm(p1 - p0)), 0.12)
        self.go_home(speed)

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
