"""The Kinova Gen3 lite as edwin_sim uses it: its model with the camera on, its gripper, IK, the collision check the
planner uses, and joint paths timed inside Kinova's own limits. No Genesis here: ``gen3lite_arm.py`` drives the arm.

Lengths in metres, angles in radians, quaternions w-x-y-z. The gripper's frame is Kinova's ``gripper_base_link``:
origin at the last joint, z toward the fingertips, y along the fingers' opening, x out of the broad side with the camera.

Where the numbers come from: "guide" is Kinova's user guide (KINOVA Gen3 lite, tables 12, 16, 25 to 28); "mesh" was
measured on the model's meshes, not on a real arm.
"""

from __future__ import annotations

import functools
import hashlib
import math
import os
import tempfile

import numpy as np

from edwin_sim import meshes
from edwin_sim.gen3lite_camera import camera_on_gripper

JOINTS = [f"joint_{i}" for i in range(1, 7)]
FINGERS = ["right_finger_bottom_joint", "left_finger_bottom_joint", "right_finger_tip_joint", "left_finger_tip_joint"]
HAND = "gripper_base_link"
HAND_BODIES = (HAND, "right_finger_prox_link", "right_finger_dist_link", "left_finger_prox_link", "left_finger_dist_link")

# Guide, tables 25 to 27. The model's own ranges are 0.1 to 0.6 deg inside the guide's, and are the ones used.
GUIDE_LIMIT_DEG = np.array([154.1, 150.1, 150.1, 148.98, 144.97, 148.98])
QD_MAX = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.57])      # rad/s
# rad/s2. For joint 3 the guide says "22.92 deg/s2 (0.5 rad/s2)", which don't agree: the lower one, 0.4, is used.
QDD_MAX = np.array([1.0, 0.5, 0.4, 1.0, 10.0, 10.0])
HAND_SPEED = 0.25                                         # m/s at the gripper's centre, high-level control (guide)
# Joint torques: the ``effort`` of Kinova's own description, already in the model as actuatorfrcrange (N m).
TORQUE = np.array([10.0, 14.0, 10.0, 7.0, 7.0, 7.0])
USE = 0.95                                                # share of every speed and acceleration limit that is used

# ---------------------------------------------------------------------- the gripper (mesh)
GRIP_CLOSED, GRIP_OPEN = -0.09, 0.96     # rad, the driven finger joint
CENTRE_Z = 0.130                         # the gripper's centre (guide: last actuator to gripper centre, 130 mm)
GRIP_TORQUE = 1.2                        # N m at the driven joint: about 15 N at the pads (Kinova gives no force)


def tip_angle(g: float) -> float:
    """The fingertip joints' angle for the driven joint's: the coupling in Kinova's description."""
    return 0.149 - 0.676 * g


def model_source() -> str:
    from dexsuite.models.manipulators.gen3_lite.gen3_lite import Gen3Lite

    return Gen3Lite.model_path


@functools.lru_cache(maxsize=16)
def model_path(collar_rgb: tuple = (0.45, 0.45, 0.47)) -> str:
    """DexSuite's Gen3 lite with the camera and its collar on the gripper (simple shapes that collide, the real ones
    drawn), and Kinova's own torques and ranges on the motors. Written once to the temp folder (its name carries what's
    in it); returns the file's path."""
    import mujoco

    src = model_source()
    spec = mujoco.MjSpec.from_file(src)
    hand = next(b for b in spec.bodies if b.name == HAND)
    link = hand.add_body(name="camera_link")
    camera = camera_on_gripper()
    for s in camera["solids"]:                            # what collides and weighs: simple shapes, never drawn
        g = link.add_geom(name=s["name"])
        if s["shape"] == "box":
            g.type, g.size = mujoco.mjtGeom.mjGEOM_BOX, list(np.asarray(s["size"]) / 2)
        else:
            g.type, g.size = mujoco.mjtGeom.mjGEOM_CYLINDER, [float(s["size"][0]), float(s["size"][1]) / 2, 0.0]
        g.pos, g.quat = list(s["pos"]), list(mat_to_quat(s["R"]))
        g.mass = max(float(s["mass"]), 1e-3)
        g.contype, g.conaffinity, g.group = 1, 1, 3
    # what is drawn instead (Genesis draws only the shapes that don't collide): the real collar, in the arm's or team's
    # colour, and a D435i whose colour lens is at the camera file's lens
    lens = camera["T"]
    meshes.draw(spec, link, meshes.COLLAR, tint=collar_rgb)
    meshes.draw(spec, link, meshes.D435I, lens[:3, 3] - lens[:3, :3] @ meshes.LENS, lens[:3, :3])
    for g in spec.geoms:            # the navy fingertips: Genesis drew some navy and some grey, differently on each arm
        if g.rgba[2] > 0.5 and g.rgba[0] < 0.05:
            g.rgba = [0.5, 0.5, 0.5, 1.0]
    rng = {j.name: list(j.range) for j in spec.joints}
    for a in spec.actuators:
        j = a.target
        if j in JOINTS:
            t = float(TORQUE[JOINTS.index(j)])
            a.ctrlrange, a.forcerange = rng[j], [-t, t]
        else:
            a.forcerange = [-GRIP_TORQUE, GRIP_TORQUE]
    spec.meshdir = os.path.join(os.path.dirname(os.path.abspath(src)), "assets")
    spec.compile()
    xml = spec.to_xml()
    d = os.path.join(tempfile.gettempdir(), f"edwin_sim_{os.getuid() if hasattr(os, 'getuid') else 'u'}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"gen3_lite_{hashlib.sha1(xml.encode()).hexdigest()[:12]}.xml")
    if not os.path.exists(path):
        tmp = path + f".{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(xml)
        os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------- small rotations
def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R) -> np.ndarray:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def rotz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def hand_down(yaw: float) -> np.ndarray:
    """The gripper pointing straight down, its camera side (x) toward ``yaw`` in the world; the fingers then open
    along ``yaw`` + 90 deg."""
    c, s = math.cos(yaw), math.sin(yaw)
    x, z = np.array([c, s, 0.0]), np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, np.cross(z, x), z])


def hand_leaning(yaw: float, lean: float, out: float) -> np.ndarray:
    """``hand_down(yaw)`` leaning by ``lean`` about the line through the two finger pads, so that the fingertips point toward
    ``out`` (a yaw in the world) as well as down. The pads stay flat on a cube only if the fingers open square to ``out``:
    ``yaw`` must be ``out`` or half a turn from it."""
    s = math.cos(yaw - out)
    if abs(abs(s) - 1.0) > 1e-3:
        raise ValueError("a hand leans about the line through its fingers: its camera's side must be toward or away from where it leans")
    s = math.copysign(1.0, s)
    u, up = np.array([math.cos(out), math.sin(out), 0.0]), np.array([0.0, 0.0, 1.0])
    z = math.sin(lean) * u - math.cos(lean) * up
    x = s * (math.cos(lean) * u + math.sin(lean) * up)
    return np.column_stack([x, np.cross(z, x), z])


def rotvec(R) -> np.ndarray:
    import mujoco

    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, mat_to_quat(R), 1.0)
    return v


# ---------------------------------------------------------------------- the gripper's opening (mesh)
class Grip:
    """The gap between the two pads and where they are, from the finger meshes (their convex hulls, as both simulators
    use them), for a driven-joint angle."""

    ANGLES = np.linspace(GRIP_CLOSED, GRIP_OPEN, 43)
    Z = np.arange(0.120, 0.1601, 0.002)

    @classmethod
    @functools.lru_cache(maxsize=1)
    def table(cls):
        """(gap[angle, height], lowest fingertip point[angle], outer half width[angle, height])."""
        import mujoco
        from scipy.spatial import ConvexHull

        m = mujoco.MjModel.from_xml_path(model_source())
        d = mujoco.MjData(m)
        hand = m.body(HAND).id
        gs = {n: next(g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] == m.body(n).id)
              for n in ("right_finger_dist_link", "left_finger_dist_link")}
        gap = np.full((len(cls.ANGLES), len(cls.Z)), np.nan)
        outer = gap.copy()
        tip = np.zeros(len(cls.ANGLES))
        for i, a in enumerate(cls.ANGLES):
            for n, v in zip(FINGERS, (a, -a, tip_angle(a), tip_angle(a))):
                d.qpos[m.joint(n).qposadr[0]] = v
            mujoco.mj_kinematics(m, d)
            face = {}
            for n, g in gs.items():
                me = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me] + m.mesh_vertnum[me]]
                w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
                p = (w - d.xpos[hand]) @ d.xmat[hand].reshape(3, 3)
                tip[i] = max(tip[i], p[:, 2].max())
                eq = ConvexHull(p).equations
                for k, z in enumerate(cls.Z):      # the hull cut by the line x = 0, height z: its two y ends
                    b = eq[:, 2] * z + eq[:, 3]
                    up, dn = eq[:, 1] > 1e-9, eq[:, 1] < -1e-9
                    hi, lo = np.min(-b[up] / eq[up, 1]), np.max(-b[dn] / eq[dn, 1])
                    if lo <= hi:
                        face[(n, k)] = (lo, hi)
            for k in range(len(cls.Z)):
                r, lf = face.get(("right_finger_dist_link", k)), face.get(("left_finger_dist_link", k))
                if r and lf:
                    gap[i, k] = lf[0] - r[1]
                    outer[i, k] = lf[1]
        return gap, tip, outer

    @classmethod
    @functools.lru_cache(maxsize=8)
    def low(cls, lean: float, upto: float = 0.6) -> float:
        """How far below the hand's frame the fingers reach when the hand leans by ``lean`` about the line through its pads, the
        driven joint anywhere from closed to ``upto`` (a held cube, and the same fingers opened to let it go)."""
        import mujoco

        m = mujoco.MjModel.from_xml_path(model_source())
        d = mujoco.MjData(m)
        hand, out = m.body(HAND).id, 0.0
        gs = [g for g in range(m.ngeom) if m.geom_contype[g] and "finger" in m.body(m.geom_bodyid[g]).name]
        for a in np.linspace(0.0, upto, 13):
            for n, v in zip(FINGERS, (a, -a, tip_angle(a), tip_angle(a))):
                d.qpos[m.joint(n).qposadr[0]] = v
            mujoco.mj_kinematics(m, d)
            for g in gs:
                k = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                p = (d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T - d.xpos[hand]) @ d.xmat[hand].reshape(3, 3)
                out = max(out, float((p[:, 2] * math.cos(lean) + np.abs(p[:, 0]) * math.sin(lean)).max()))
        return out

    @classmethod
    def tip_z(cls, g: float) -> float:
        """How far the fingertips reach along the gripper's z at angle ``g``."""
        return float(np.interp(g, cls.ANGLES, cls.table()[1]))

    @classmethod
    def gap(cls, g: float, z_lo: float, z_hi: float) -> float:
        """The narrowest gap between the pads over the heights z_lo to z_hi of the gripper's frame."""
        gap = cls.table()[0]
        k = [i for i, z in enumerate(cls.Z) if z_lo - 1e-9 <= z <= z_hi + 1e-9]
        k = k or [int(np.argmin(np.abs(cls.Z - (z_lo + z_hi) / 2)))]
        v = [np.interp(g, cls.ANGLES[~np.isnan(gap[:, i])], gap[~np.isnan(gap[:, i]), i]) for i in k]
        return float(min(v))

    @classmethod
    def angle_for(cls, width: float, z_lo: float, z_hi: float) -> float:
        """The driven-joint angle whose narrowest gap over z_lo..z_hi is ``width``."""
        lo, hi = GRIP_CLOSED, GRIP_OPEN
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if cls.gap(mid, z_lo, z_hi) >= width else (mid, hi)
        return hi


# ---------------------------------------------------------------------- IK
class IK:
    """Damped least squares on the six joints, in MuJoCo on the same model, in the arm's base frame. (Genesis 0.4.3's
    own IK moves the other arms of the scene: see ``mjik.py``.)"""

    def __init__(self):
        import mujoco

        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(model_source())
        self.d = mujoco.MjData(self.m)
        self.hand = self.m.body(HAND).id
        self.lo = self.m.jnt_range[:6, 0].copy()
        self.hi = self.m.jnt_range[:6, 1].copy()

    def fk(self, q):
        """(position, rotation) of the gripper's frame."""
        self.d.qpos[:6] = q[:6]
        self.mj.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.hand].copy(), self.d.xmat[self.hand].reshape(3, 3).copy()

    def solve(self, pos, R, seed, iters=80, tol_pos=5e-5, tol_rot=5e-4, limit_margin=0.01):
        """Joint angles that put the gripper's frame at (pos, R), from ``seed``: (q, error m, error rad)."""
        q = np.clip(np.asarray(seed, float)[:6], self.lo + limit_margin, self.hi - limit_margin)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        w = 0.25                                 # metres a radian counts for
        pe = re = 1e9
        for _ in range(iters):
            p, Rq = self.fk(q)
            ep, er = pos - p, rotvec(R @ Rq.T)
            pe, re = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            if pe < tol_pos and re < tol_rot:
                break
            self.mj.mj_comPos(self.m, self.d)
            self.mj.mj_jac(self.m, self.d, jp, jr, p, self.hand)
            J = np.vstack([jp[:, :6], w * jr[:, :6]])
            e = np.r_[ep, w * er]
            lam = 1e-3 + 0.05 * float(np.linalg.norm(e))
            dq = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), e)
            n = float(np.max(np.abs(dq)))
            q = np.clip(q + dq * min(1.0, 0.35 / max(n, 1e-9)), self.lo + limit_margin, self.hi - limit_margin)
        return q, pe, re
