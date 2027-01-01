"""What an arm's own fingers and hand cover of its camera's picture: worked out from the arm's model, once for each opening."""

from __future__ import annotations

import functools
import math

import numpy as np

from fourarms import arm as A

HIGH, WIDE = 72, 128
FAR = 0.30                       # m: nothing of the hand is farther from the lens


@functools.lru_cache(maxsize=8)
def mask(grip: float, tilt: float = A.LEANING) -> np.ndarray:
    """(HIGH, WIDE), True where the hand is in front. ``grip``: Kinova's, 0 open to 1 closed. ``tilt``: how the camera leans (``arm.mount``)."""
    import mujoco

    m = A.spec(tilt=tilt).compile()
    d = mujoco.MjData(m)
    for j, v in zip(A.FINGERS, A.finger_angles(A.GRIP_OPEN + grip * (A.GRIP_CLOSED - A.GRIP_OPEN))):
        d.qpos[m.joint(j).qposadr[0]] = v
    mujoco.mj_forward(m, d)
    hand = m.body(A.HAND).id
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = d.xmat[hand].reshape(3, 3), d.xpos[hand]
    T = T @ A.mount(tilt)["T"]
    group = np.zeros(6, np.uint8)
    group[[A.DRAWN, A.SOLID]] = 1
    f, hit, out = HIGH / 2 / math.tan(math.radians(A.FOV_V / 2)), np.zeros(1, np.int32), np.zeros((HIGH, WIDE), bool)
    mine = {i for i in range(m.nbody) if (m.body(i).name or "").find("finger") >= 0} | {hand}
    for i in range(HIGH):
        for j in range(WIDE):
            v = T[:3, :3] @ np.array([(j + 0.5 - WIDE / 2) / f, -(i + 0.5 - HIGH / 2) / f, -1.0])
            v /= np.linalg.norm(v)
            far = mujoco.mj_ray(m, d, T[:3, 3] + 0.006 * v, v, group, 1, m.body("camera_link").id if "camera_link" in _names(m) else -1, hit)
            out[i, j] = 0 <= far < FAR and m.geom_bodyid[hit[0]] in mine
    return out


def _names(m) -> set:
    return {m.body(i).name for i in range(m.nbody)}


@functools.lru_cache(maxsize=16)
def _wider(grip: float, room: float, tilt: float) -> np.ndarray:
    m = mask(grip, tilt)
    k = int(math.ceil(room * HIGH))
    p = np.pad(m, k, mode="edge")
    return np.any([np.roll(p, (i, j), (0, 1)) for i in range(-k, k + 1) for j in range(-k, k + 1) if i * i + j * j <= k * k], 0)[k:-k, k:-k] if k else m


def covered(uv, size, grip: float, room: float = 0.0, tilt: float = A.LEANING) -> np.ndarray:
    """Which of these points (px in a picture of ``size``) the hand covers, or lie less than ``room`` (share of the picture's height) from it."""
    m, uv = _wider(round(float(grip), 2), round(float(room), 4), tilt), np.asarray(uv, float)
    c, r = np.floor(uv[..., 0] / size[0] * WIDE).astype(int), np.floor(uv[..., 1] / size[1] * HIGH).astype(int)
    ok = (c >= 0) & (c < WIDE) & (r >= 0) & (r < HIGH)
    return ok & m[np.clip(r, 0, HIGH - 1), np.clip(c, 0, WIDE - 1)]


def area(grip: float, room: float = 0.02, tilt: float = A.LEANING) -> np.ndarray:
    """A map of the whole picture, True where its own hand is, ``room`` wider (``fourarms.camera.same``)."""
    return _wider(round(float(grip), 2), round(float(room), 4), tilt)


def hidden(grip: float, room: float = 0.02, tilt: float = A.LEANING):
    """For ``boardfind``: which points of its picture its own hand covers."""
    return lambda uv, size: covered(uv, size, grip, room, tilt)
