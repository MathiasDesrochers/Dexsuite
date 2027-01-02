"""A Kinova Gen3 lite on paper: its limits, where its parts are for given joint angles, how wide the gripper is.

No robot, no simulator: numpy only, so the checks in ``guards.py`` don't lean on the planner they check.

Sources: Kinova's Gen3 lite user guide UG-017 R03 (limits: tables 25 to 27; frames: figure 62 and table 49), and the
arm's description in this repo (``fourarms/arm``), itself made from Kinova's.
Angles are radians here; Kinova's API speaks degrees (``driver.py`` converts). Base frame: Kinova's, origin at the
middle of the base's underside, z up, x away from the connector panel.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
JOINTS = tuple(f"joint_{i}" for i in range(1, 7))
DEG = math.pi / 180.0

LIMIT = np.array([154.1, 150.1, 150.1, 148.98, 144.97, 148.98]) * DEG        # each way, table 25
SPEED = np.array([57.3, 57.3, 57.3, 57.3, 57.3, 90.0]) * DEG                 # table 26
# Table 27. Joint 3 is printed as 22.92 deg/s2 and as 0.5 rad/s2, which disagree: the lower one, which is also what
# Kinova's ROS package has (0.4 rad/s2).
ACCEL = np.array([57.3, 28.65, 22.92, 57.3, 572.95, 572.95]) * DEG
HAND_SPEED = 0.25          # m/s, high-level control (table 16)
# What the arm's own check of a path of points allows, joint by joint: lower than the tables above. Asked with paths that were
# too fast, the same on three arms with firmware 2.3.4 (30 Dec 2026).
PATH_SPEED = np.array([28.6, 28.6, 28.6, 45.8, 45.8, 91.7]) * DEG
PATH_ACCEL = np.array([51.6, 25.8, 20.6, 51.6, 515.7, 515.7]) * DEG

# Kinova's two named poses, from its ROS package (gen3_lite_gen3_lite_2f.srdf). The arm holds its own copy (the actions
# "Home" and "Retract"): that one wins when connected. The keyframes "home" and "retract" of this repo's gen3_lite.xml
# are not these: they are the bigger Gen3's, and put a Gen3 lite's hand behind its base.
HOME = np.array([0.0, -16.0, 75.0, 0.0, -60.0, 0.0]) * DEG
RETRACT = np.array([-0.0522, 0.3664, 2.53, -1.536, -0.6981, -1.5184])
# The same fold with the wrist on its other side, as it is where an arm of the table waits: going there the camera and its cable
# don't go round (Kinova's turns joint 4 by 198 deg and joint 6 by 153). Joint 1 stays where it is. Two real arms that lost their
# power sank into it by themselves (joints 3 to 6 at 161, 82, 35, 65 deg).
FOLD = np.array([0.0, 21.0, 145.0, 105.0, 35.0, 65.0]) * DEG

TOOL_Z = 0.130             # m, last joint to the gripper's centre
LINKS = ("shoulder", "upper arm", "forearm", "lower wrist", "upper wrist", "hand")


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


# Where each joint's frame stands in the one before it, at angle 0 (figure 62). Every joint turns about its own z.
_STEP = (
    (np.eye(3), (0.0, 0.0, 0.12825)),
    (_rx(math.pi / 2), (0.0, -0.030, 0.115)),
    (_rx(math.pi), (0.0, 0.280, 0.0)),
    (_rx(math.pi / 2), (0.0, -0.140, 0.020)),
    (_ry(math.pi / 2), (0.0285, 0.0, 0.105)),
    (_ry(-math.pi / 2), (-0.105, 0.0, 0.0285)),
)


def frames(q) -> tuple[np.ndarray, np.ndarray]:
    """(R, p) of the six moving links in the base frame, for one pose or many: q (..., 6) -> R (..., 6, 3, 3),
    p (..., 6, 3). The last one is the hand: Kinova's ``gripper_base_link``, origin at the last joint, z toward the
    fingertips."""
    q = np.asarray(q, float)
    n = q.shape[:-1]
    R, p = np.broadcast_to(np.eye(3), n + (3, 3)).copy(), np.zeros(n + (3,))
    Rs, ps = [], []
    for i, (R0, p0) in enumerate(_STEP):
        c, s = np.cos(q[..., i]), np.sin(q[..., i])
        Z = np.zeros(n + (3, 3))
        Z[..., 0, 0], Z[..., 0, 1], Z[..., 1, 0], Z[..., 1, 1], Z[..., 2, 2] = c, -s, s, c, 1.0
        p = p + R @ np.asarray(p0)
        R = R @ R0 @ Z
        Rs.append(R)
        ps.append(p)
    return np.stack(Rs, axis=-3), np.stack(ps, axis=-2)


def hand_point(q, local=(0.0, 0.0, TOOL_Z)) -> np.ndarray:
    """A point fixed to the hand, in the base frame (default: the gripper's centre)."""
    R, p = frames(q)
    return p[..., 5, :] + R[..., 5, :, :] @ np.asarray(local, float)


# ---- the arm's outline -------------------------------------------------------------------------------------------
_SHAPE: dict = {}


def outline(camera: bool = False) -> list[np.ndarray]:
    """Per moving link, the points that stick out the most, in the link's own frame (m): the lowest point of a link is
    always one of them, to about 1 mm. The hand's cover the fingers from open to closed. ``camera``: with the camera
    and its collar on the hand (``fourarms/arm/camera.json``)."""
    if "links" not in _SHAPE:
        with open(os.path.join(HERE, "shape.json")) as f:
            d = json.load(f)
        _SHAPE["links"] = [np.array(d["links_mm"][k], float) / 1000.0 for k in LINKS]
    pts = list(_SHAPE["links"])
    if camera:
        if "camera" not in _SHAPE:
            _SHAPE["camera"] = camera_points()
        pts[5] = np.vstack([pts[5], _SHAPE["camera"]])
    return pts


def camera_solids(tilt: float | None = None) -> list[dict]:
    """The camera, its ring and the ring's arm on the hand: the simple solids of ``fourarms/arm`` (m, kg). ``tilt``: how the camera leans, if not as on
    an arm that moves (``arm.mount``)."""
    from fourarms import arm as A

    return [dict(name=n, shape=s, pos=p, R=R, size=z, mass=g / 1000) for n, s, p, R, z, g in A.mount(A.LEANING if tilt is None else tilt)["solids"]]


def camera_points() -> np.ndarray:
    out = []
    for s in camera_solids():
        if s["shape"] == "box":
            h = np.asarray(s["size"]) / 2
            c = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * h
        else:                                     # a ring: radius, height
            r, hh = s["size"][0], s["size"][1] / 2
            a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
            c = np.array([[r * math.cos(x), r * math.sin(x), z] for x in a for z in (-hh, hh)])
        out.append(np.asarray(s["pos"]) + c @ np.asarray(s["R"]).T)
    return np.vstack(out)


def camera_weight() -> tuple[float, np.ndarray]:
    """(kg, centre of mass in the hand's frame) of the camera with its collar."""
    s = [x for x in camera_solids() if x["mass"] > 0]
    m = sum(x["mass"] for x in s)
    return m, sum(x["mass"] * np.asarray(x["pos"]) for x in s) / m


# ---- the gripper -------------------------------------------------------------------------------------------------
# Fingertip gap (mm, 10 mm from the tips) and tip distance from the last joint (mm) against Kinova's gripper position
# (0 open, 1 closed), read off the model's meshes with ``shape.py``. The link between the finger joint and Kinova's 0 to
# 1 is from Kinova's ROS package (0.96 rad open, -0.09 closed). NOT YET MEASURED on a real arm.
GRIP_RATIO = np.array([0.0, 0.0571, 0.1524, 0.2476, 0.3429, 0.4381, 0.5333, 0.6286, 0.7238, 0.8190, 0.9143, 1.0])
GRIP_GAP = np.array([122.7, 116.3, 105.3, 93.9, 82.2, 70.8, 58.7, 46.6, 34.6, 22.9, 11.4, 1.4])
GRIP_TIP = np.array([156.1, 157.8, 160.1, 162.0, 163.3, 164.1, 164.4, 164.1, 163.2, 161.9, 160.0, 157.8])
FINGER_WIDE = 0.0236       # m, a finger's width, across the opening
TIP_CLOSED = GRIP_TIP[-1] / 1000.0


def grip_for(width: float) -> float:
    """Kinova's gripper position (0 open, 1 closed) for a gap of ``width`` metres between the fingertips."""
    w = 1000.0 * float(width)
    if not 0.0 <= w <= GRIP_GAP[0]:
        raise ValueError(f"the gripper opens 0 to {GRIP_GAP[0]:.0f} mm, not {w:.0f}")
    return float(np.interp(w, GRIP_GAP[::-1], GRIP_RATIO[::-1]))


def width_for(ratio: float) -> float:
    return float(np.interp(ratio, GRIP_RATIO, GRIP_GAP)) / 1000.0


def tip_z(ratio: float) -> float:
    """How far the fingertips are from the last joint (m): they reach 7 mm farther half open than closed."""
    return float(np.interp(ratio, GRIP_RATIO, GRIP_TIP)) / 1000.0
