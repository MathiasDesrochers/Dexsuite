"""The SO-101 on paper: its joints, its shape, its weight, and where its fingertips are. The same model file as the sim.

Angles are the sim's (rad): ``shoulder_pan`` to ``wrist_roll``, then ``gripper``. Lengths in m, in the base's own frame: x
ahead of the arm, y to its left, z up from the underside of its base.
"""

from __future__ import annotations

import os
import threading
from functools import lru_cache

import numpy as np

DEG = np.pi / 180
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
IDS = (1, 2, 3, 4, 5, 6)                       # LeRobot's numbers, base to gripper
FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "dexsuite", "models",
                    "manipulators", "so_101", "assets", "so101.xml")

LO = np.array([-110.0, -100.0, -96.83, -95.0, -157.21, -10.0]) * DEG      # the model's limits (a test compares them)
HI = np.array([110.0, 100.0, 96.83, 95.0, 162.79, 100.0]) * DEG
HOME = np.array([0.0, -1.50, 0.90, -1.55, 0.0])                           # the sim's: upright, the gripper up and back
REST = np.array([0.0, -95.0, 90.0, 45.0, 0.0]) * DEG                      # folded on itself: the motors can go off
CLOSED, WIDE = LO[5], 60.0 * DEG

# The closed gripper touches the paper with the end of its fixed finger, a flat square of 5.4 mm (from its mesh).
FOOT = np.array([-0.0106, -0.0002, -0.1044])
FOOT_WIDE = 0.0054
LINKS = ("shoulder", "upper arm", "forearm", "wrist", "gripper", "moving finger")
_BODY = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")

# Feetech's figures: 19.5 kg.cm at 7.4 V, 30 kg.cm at 12 V. What a motor can do goes with its voltage.
STALL = {"7.4 V": (1.91, 7.4), "12 V": (2.94, 12.0)}


@lru_cache(maxsize=1)
def mj():
    import mujoco

    m = mujoco.MjModel.from_xml_path(FILE)
    return mujoco, m, mujoco.MjData(m)


@lru_cache(maxsize=1)
def _chain():
    """Each joint's link: its place and turn in the link before it, its points, its mass and centre of mass."""
    mujoco, m, _ = mj()
    P, R, pts, mass, com = [], [], [], [], []
    rng = np.random.default_rng(0)
    u = rng.normal(size=(400, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    for b in _BODY:
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, m.body_quat[i])
        P.append(m.body_pos[i].copy())
        R.append(r.reshape(3, 3).copy())
        mass.append(float(m.body_mass[i]))
        com.append(m.body_ipos[i].copy())
        v = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != i or m.geom_group[g] != 2:           # the real shapes, not the sim's boxes
                continue
            k = m.geom_dataid[g]
            a, n = m.mesh_vertadr[k], m.mesh_vertnum[k]
            r = np.zeros(9)
            mujoco.mju_quat2Mat(r, m.geom_quat[g])
            v.append(m.mesh_vert[a:a + n] @ r.reshape(3, 3).T + m.geom_pos[g])
        v = np.vstack(v)
        pts.append(v[np.unique((v @ u.T).argmax(axis=0))])              # its outermost points
    return np.array(P), np.array(R), pts, np.array(mass), np.array(com)


def full(q, grip: float = CLOSED) -> np.ndarray:
    """(N, 6): the five joints with the gripper's angle added if it isn't there."""
    q = np.atleast_2d(np.asarray(q, float))
    return q if q.shape[1] == 6 else np.c_[q, np.full(len(q), grip)]


def frames(q) -> tuple[np.ndarray, np.ndarray]:
    """(N, 6, 3, 3) and (N, 6, 3): each link's turn and place in the base's frame, for (N, 5 or 6) angles."""
    q = full(q)
    P, R0, *_ = _chain()
    n = len(q)
    R, p = np.zeros((n, 6, 3, 3)), np.zeros((n, 6, 3))
    r, x = np.broadcast_to(np.eye(3), (n, 3, 3)), np.zeros((n, 3))
    for j in range(6):
        x = x + r @ P[j]
        c, s = np.cos(q[:, j]), np.sin(q[:, j])
        z = np.zeros((n, 3, 3))
        z[:, 0, 0] = z[:, 1, 1] = c
        z[:, 0, 1], z[:, 1, 0], z[:, 2, 2] = -s, s, 1.0
        r = r @ R0[j] @ z
        R[:, j], p[:, j] = r, x
    return R, p


def point(q, at=FOOT) -> np.ndarray:
    """Where a point of the gripper is (default: the foot of the closed fingertips), (3,) or (N, 3)."""
    R, p = frames(q)
    x = p[:, 4] + R[:, 4] @ np.asarray(at, float)
    return x[0] if np.ndim(q) == 1 else x


def tilt(q) -> float:
    """How far the fingers are from straight down (rad)."""
    R, _ = frames(q)
    return float(np.arccos(np.clip(R[0, 4][2, 2], -1, 1)))


def outline(q) -> list[np.ndarray]:
    """For each link, its outermost points in the base's frame, (N, k, 3)."""
    R, p = frames(q)
    return [p[:, j, None] + np.einsum("nij,kj->nki", R[:, j], v) for j, v in enumerate(_chain()[2])]


def weight_torque(q) -> np.ndarray:
    """(N, 5): what each joint's motor holds against the arm's own weight (Nm)."""
    R, p = frames(q)
    _, _, _, mass, com = _chain()
    c = p + np.einsum("njab,jb->nja", R, com)
    F = np.zeros((6, 3))
    F[:, 2] = -9.81 * mass
    out = np.zeros((len(p), 5))
    for j in range(5):
        arm = c[:, j:] - p[:, j, None]
        out[:, j] = np.einsum("na,na->n", np.cross(arm, F[None, j:]).sum(axis=1), R[:, j, :, 2])
    return out


# ---- the gripper: its angle and the gap between the fingertips, as the sim counts it --------------------------------------
def width(angle: float) -> float:
    from edwin_sim import so101

    return max(0.0, so101.tip_gap(float(angle)))


def angle_for(gap: float) -> float:
    from edwin_sim import so101

    if not 0.0 <= gap <= 0.080:
        raise ValueError(f"the fingertips open from 0 to 80 mm, not {1000 * gap:.0f}")
    return float(so101.q_for_gap(gap)) if gap > 0 else float(CLOSED)


# ---- does it touch itself, or what it stands on? ---------------------------------------------------------------------------
_PART = {"base": 0, "shoulder": 1, "upper_arm": 2, "lower_arm": 3, "wrist": 4, "gripper": 5, "moving_jaw_so101_v1": 5}
_WORD = ("the base", "the shoulder", "the upper arm", "the forearm", "the wrist", "the gripper")


class SelfCheck:
    """The arm against itself, on the sim's solid shapes: each printed part as the skin stretched around it, so a bit
    fatter than the real one. A folded arm therefore 'touches' itself: what already touches when a path starts may go on
    touching until it comes free (``guards.py``)."""

    def __init__(self):
        self.mujoco, self.m, _ = mj()
        self.d = self.mujoco.MjData(self.m)
        self._one = threading.Lock()                         # several arms, several threads, maybe one of these

    def hits(self, q6) -> set[str]:
        with self._one:
            return self._hits(q6)

    def _hits(self, q6):
        self.d.qpos[:6] = q6
        self.mujoco.mj_fwdPosition(self.m, self.d)
        out = set()
        for c in self.d.contact[:self.d.ncon]:
            a, b = sorted(_PART.get(self.m.body(self.m.geom_bodyid[g]).name, 0) for g in (c.geom1, c.geom2))
            if b - a > 1:
                out.add(f"{_WORD[b]} - {_WORD[a]}")
        return out


# ---- a pose in words, for somebody who looks at the arm -------------------------------------------------------------------
def words(q) -> str:
    """What this pose looks like: to compare with the real arm at a glance."""
    q = np.asarray(q, float)
    R, p = frames(q)
    R, p = R[0], p[0]

    def up(v):
        return np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))

    ahead = np.array([np.cos(q[0]), -np.sin(q[0]), 0.0])
    upper, fore, fingers = p[2] - p[1], p[3] - p[2], -R[4][:, 2]
    turn = q[0] / DEG
    side = "straight ahead" if abs(turn) < 5 else f"turned {abs(turn):.0f} deg to its {'right' if turn > 0 else 'left'}"

    def lean(v, name):
        e = up(v)
        way = "" if abs(e) > 80 else (" ahead" if v @ ahead > 0 else " back")
        if e > 80:
            return f"{name} straight up"
        if e < -80:
            return f"{name} straight down"
        if abs(e) < 8:
            return f"{name} level,{way}"
        return f"{name} {abs(e):.0f} deg {'up' if e > 0 else 'down'} from level,{way}"

    jaw = R[4][:, 0]
    k = int(np.argmax(np.abs([jaw[2], jaw @ ahead, jaw @ np.array([ahead[1], -ahead[0], 0.0])])))
    jaw = ([jaw[2], jaw @ ahead, jaw @ np.array([ahead[1], -ahead[0], 0.0])][k] > 0, k)
    face = {(True, 0): "on top", (False, 0): "underneath", (True, 1): "on the far side", (False, 1): "toward the base",
            (True, 2): "on its right", (False, 2): "on its left"}[jaw]
    g = q[5] if len(q) > 5 else CLOSED
    gap = "closed" if width(g) < 0.004 else f"open by {1000 * width(g):.0f} mm"
    return (f"{side}; {lean(upper, 'upper arm')}; {lean(fore, 'forearm')}; {lean(fingers, 'fingers')}; the moving finger "
            f"{face}; gripper {gap}")
