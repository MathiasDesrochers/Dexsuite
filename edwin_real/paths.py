"""Joint paths: read and write the sim's files, slow them down for a real arm, cut them where the gripper acts.

One JSON file per move: ``robot``, ``arm``, ``piece``, ``to``, ``joints`` (``joint_1`` to ``joint_6``), ``t_s``,
``q_rad`` (one row per time), ``grip`` (0 open, 1 closed; one per time).

``pace`` keeps the path and gives it new times: from rest to rest, every joint and the hand under the asked speeds,
the turns slowed enough for the joints' accelerations, and never faster than the times the file came with.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from edwin_real import model

FINE = 0.5 * model.DEG       # rad: how finely a path is cut before its times are worked out
WAYPOINT_DT = 0.2            # s between the points sent to the arm


class BadPath(ValueError):
    """The file isn't a joint path this code can use."""


@dataclass
class Path:
    t: np.ndarray                    # (N,) s, from 0
    q: np.ndarray                    # (N, 6) rad
    name: str = ""
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.t = np.asarray(self.t, float)
        self.q = np.asarray(self.q, float)
        if self.q.ndim != 2 or self.q.shape[1] != 6 or len(self.t) != len(self.q) or len(self.t) < 1:
            raise BadPath(f"a path needs one row of 6 joints per time, not {self.q.shape} for {len(self.t)} times")

    @property
    def seconds(self) -> float:
        return float(self.t[-1] - self.t[0])

    def at(self, t) -> np.ndarray:
        return np.stack([np.interp(t, self.t, self.q[:, j]) for j in range(6)], axis=-1)


@dataclass
class Move:
    """A whole move: legs of motion, and what the gripper does at the end of each (None, or 0 open to 1 closed)."""

    legs: list[tuple[Path, float | None]]
    info: dict

    @property
    def seconds(self) -> float:
        return sum(p.seconds for p, _ in self.legs)


def load(path: str) -> dict:
    """A move's joint path as written by the sim, checked for what a file can get wrong."""
    with open(path) as f:
        d = json.load(f)
    return check_file(d)


def check_file(d: dict) -> dict:
    missing = [k for k in ("robot", "arm", "piece", "to", "joints", "t_s", "q_rad", "grip") if k not in d]
    if missing:
        raise BadPath(f"no {', '.join(missing)} in the file")
    if d["robot"] != "gen3_lite":
        raise BadPath(f"a path for {d['robot']}, not for a gen3_lite")
    if list(d["joints"]) != list(model.JOINTS):
        raise BadPath(f"the joints are {d['joints']}, not {list(model.JOINTS)}")
    t, q, g = np.asarray(d["t_s"], float), np.asarray(d["q_rad"], float), np.asarray(d["grip"], float)
    if q.ndim != 2 or q.shape[1] != 6 or len(t) != len(q) or len(g) != len(t) or len(t) < 2:
        raise BadPath(f"{len(t)} times, {q.shape} joint rows, {g.shape} gripper values: they don't fit together")
    if not (np.isfinite(t).all() and np.isfinite(q).all() and np.isfinite(g).all()):
        raise BadPath("a value that isn't a number")
    if (np.diff(t) <= 0).any():
        raise BadPath("the times don't go up")
    if g.min() < -0.01 or g.max() > 1.01:
        raise BadPath("a gripper value outside 0 (open) to 1 (closed)")
    return dict(d, t_s=t - t[0], q_rad=q, grip=np.clip(g, 0, 1))


def to_json(d: dict) -> dict:
    out = {k: d[k] for k in ("robot", "arm", "piece", "to")}
    out["joints"] = list(model.JOINTS)
    out["t_s"] = [round(float(x), 4) for x in d["t_s"]]
    out["q_rad"] = [[round(float(x), 6) for x in r] for r in np.asarray(d["q_rad"])]
    out["grip"] = [round(float(x), 4) for x in d["grip"]]
    out.update({k: v for k, v in d.items() if k not in out})
    return out


def legs(d: dict, still: float = 0.5 * model.DEG, eps: float = 0.02) -> Move:
    """Cut a file's path where the gripper moves: the real arm stands still while its gripper works.

    Refuses a file in which the arm moves more than ``still`` rad while the gripper opens or closes."""
    d = check_file(d)
    t, q, g = d["t_s"], d["q_rad"], d["grip"]
    changing = np.abs(np.diff(g)) > 1e-6
    out, i, n = [], 0, len(t)
    k = 0
    while k < n - 1:
        if not changing[k]:
            k += 1
            continue
        a = k
        while k < n - 1 and changing[k]:
            k += 1
        if abs(g[k] - g[a]) < eps:
            continue
        moved = float(np.abs(q[a:k + 1] - q[a]).max())
        if moved > still:
            raise BadPath(f"the arm moves {moved / model.DEG:.1f} deg while the gripper works, at {t[a]:.1f} s")
        out.append((Path(t[i:a + 1] - t[i], q[i:a + 1], f"leg {len(out) + 1}"), float(g[k])))
        i = k
    out.append((Path(t[i:] - t[i], q[i:], f"leg {len(out) + 1}"), None))
    info = {k: d[k] for k in ("robot", "arm", "piece", "to")}
    info["grip_start"] = float(g[0])
    return Move(out, info)


def line(q0, q1, name: str = "") -> Path:
    """Straight in joint angles from one pose to another; ``pace`` gives it its real times."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    n = max(2, int(np.ceil(np.abs(q1 - q0).max() / FINE)) + 1)
    f = np.linspace(0, 1, n)[:, None]
    return Path(np.linspace(0, 1e-3 * (n - 1), n), q0 + f * (q1 - q0), name, {"no_times": True, "straight": True})


@dataclass(frozen=True)
class Caps:
    """How fast the real arm may go."""

    joint: np.ndarray                # rad/s, per joint
    accel: np.ndarray                # rad/s2, per joint
    hand: float                      # m/s

    @staticmethod
    def slow(speed: float = 1.0) -> "Caps":
        """``speed`` 1: 10 deg/s per joint, 50 mm/s at the hand. Up to 4: 40 deg/s and 200 mm/s, or what the arm accepts in a
        path if that's less (``model.PATH_SPEED``, ``PATH_ACCEL``: shoulder and elbow 29 deg/s, the elbow 21 deg/s2)."""
        if not 0.05 <= speed <= 4.0:
            raise ValueError(f"speed goes from 0.05 to 4, not {speed}")
        up = np.full(6, 10.0 * model.DEG) * speed
        return Caps(np.minimum(up, 0.97 * model.PATH_SPEED),
                    np.minimum(up, (0.55 + 0.38 * max(0.0, speed - 1.0) / 3.0) * model.PATH_ACCEL), 0.050 * speed)


def _resample(q, t):
    """Even steps along the path (largest joint move per step ``FINE``), the standing-still rows dropped.
    Returns (q, seconds the file gave each step)."""
    keep = np.r_[True, np.abs(np.diff(q, axis=0)).max(axis=1) > 1e-7]
    q, t = q[keep], t[keep]
    if len(q) < 2:
        return q, np.zeros(0)
    s = np.r_[0.0, np.cumsum(np.abs(np.diff(q, axis=0)).max(axis=1))]
    n = max(3, int(np.ceil(s[-1] / FINE)) + 1)
    si = np.linspace(0, s[-1], n)
    qi = np.stack([np.interp(si, s, q[:, j]) for j in range(6)], axis=1)
    return qi, np.diff(np.interp(si, s, t))


def pace(p: Path, caps: Caps, camera: bool = False) -> Path:
    """The same path with times the real arm can take: see the top of this file. Rows every ``FINE`` or so."""
    q, given = _resample(p.q, p.t)
    if len(q) < 2:
        return Path(np.zeros(1), p.q[:1], p.name, dict(p.info))
    d = np.diff(q, axis=0)
    ds = np.abs(d).max(axis=1)                                   # step length, rad
    hand = _hand_moves(q, camera)
    if p.info.get("no_times") and p.info.get("straight"):
        return _smooth(p, q, hand, caps)
    vmax = np.minimum((caps.joint / np.maximum(np.abs(d), 1e-12)).min(axis=1) * ds,
                      caps.hand / np.maximum(hand, 1e-12) * ds)
    if not p.info.get("no_times"):
        vmax = np.minimum(vmax, ds / np.maximum(given, 1e-9))
    return _bent(p, q, ds, vmax / np.maximum(ds, 1e-12), hand, caps, camera)


SOFT = 0.24                  # s: the speed along a bent path is smoothed over this long, so that no joint is jolted


def _bent(p: Path, q, ds, most, hand, caps: Caps, camera: bool) -> Path:
    """A path with bends, from rest to rest. ``most``: at each step, the most steps a second. At every row a joint's acceleration
    is what the bend takes, which grows with the speed squared, plus what speeding up or slowing down takes: together under
    ``caps``. Fastest first (one pass forward, one back), then smoothed, then slowed as a whole until every limit holds."""
    from scipy.interpolate import CubicSpline

    n = len(q)
    s = np.r_[0.0, np.cumsum(ds)]
    along, bend = _bends(q, s, 5)                                # the path's direction and bend at each row, from 2.5 deg each way
    sharp = np.maximum(np.abs(bend), np.abs(_bends(q, s, 2)[1]))                              # and from 1 deg, for a corner
    v = most * ds                                                # rad/s along the path, at each step
    x = np.r_[0.0, np.minimum(v[:-1], v[1:]), 0.0] ** 2          # speed squared, at each row
    A = 0.9 * caps.accel
    x = np.minimum(x, (A / np.maximum(sharp, 1e-9)).min(axis=1))
    size, way = np.maximum(np.abs(along), 1e-6), np.sign(along)
    for i in range(n - 1):
        up = ((A - way[i] * bend[i] * x[i]) / size[i]).min()
        x[i + 1] = min(x[i + 1], x[i] + 2 * ds[i] * max(up, 0.0))
    for i in range(n - 2, -1, -1):
        down = ((A + way[i + 1] * bend[i + 1] * x[i + 1]) / size[i + 1]).min()
        x[i] = min(x[i], x[i + 1] + 2 * ds[i] * max(down, 0.0))
    r = np.sqrt(x)
    dt = np.maximum(2 * ds / np.maximum(r[:-1] + r[1:], 1e-6), 1.0 / np.maximum(most, 1e-9))
    t = np.r_[0.0, np.cumsum(dt)]
    if t[-1] <= 0:
        return Path(np.zeros(1), q[:1], p.name, dict(p.info))
    fine = 0.01
    m = max(2, int(np.ceil(SOFT / fine / 2)))
    u = np.arange(0, t[-1] + fine, fine)
    speed = np.diff(np.interp(u, t, s))
    box = np.ones(m) / m
    speed = np.convolve(np.convolve(speed, box), box)            # the same way in all, SOFT s longer
    at = np.r_[0.0, np.cumsum(speed)]
    at *= s[-1] / at[-1]
    T = fine * np.arange(len(at))
    out = CubicSpline(s, q)(at)                                  # through the rows without the small corners between them
    out[0], out[-1] = q[0], q[-1]
    keep = {a: b for a, b in p.info.items() if a not in ("no_times", "straight")}
    z = Path(T, out, p.name, keep)
    for _ in range(4):
        slow = 1.0
        for w in (speeds(waypoints(z), camera), speeds(Path(z.t[::4], z.q[::4]), camera)):
            slow = max(slow, (w["joint"] / caps.joint).max(), w["hand"] / caps.hand, np.sqrt((w["accel"] / caps.accel).max()))
        if slow <= 1.0:
            break
        z = Path(z.t * slow * 1.002, z.q, p.name, keep)
    i = np.arange(0, len(z.t), 4)                                # a row every 40 ms or so, the last one exact
    i = np.r_[i[:-1], len(z.t) - 1] if len(i) > 1 else np.array([0, len(z.t) - 1])
    return Path(z.t[i], z.q[i], p.name, keep)


def _bends(q, s, k: int):
    """(dq/ds, d2q/ds2) at each row, from the rows ``k`` before and after it."""
    n = len(q)
    k = max(1, min(k, (n - 1) // 2))
    i = np.clip(np.arange(n), k, n - 1 - k)
    h, g = np.maximum(s[i + k] - s[i], 1e-9)[:, None], np.maximum(s[i] - s[i - k], 1e-9)[:, None]
    return (q[i + k] - q[i - k]) / (h + g), 2 * ((q[i + k] - q[i]) / h - (q[i] - q[i - k]) / g) / (h + g)


def _smooth(p: Path, q, hand, caps: Caps) -> Path:
    """A straight way in joints, from rest to rest with no jolt: it gathers speed gently, keeps it, slows down gently, and all
    joints start and end together. As fast as ``caps`` lets the slowest joint. The arm's own check refuses a sharp turn from
    speeding up to slowing down long before its limits; this passes right under them."""
    way = np.maximum(np.abs(q[-1] - q[0]), 1e-9)
    v = min((caps.joint / way).min(), caps.hand / max((hand * (len(q) - 1)).max(), 1e-9))        # ways a second
    a = (caps.accel / way).min()
    ramp = 1.5 * v / a                                    # the speed goes up as 3x2 - 2x3, steepest in its middle
    if v * ramp > 1.0:                                    # too short to get that fast
        v = math.sqrt(a / 1.5)
        ramp = 1.0 / v
    seconds = 1.0 / v + ramp
    t = np.linspace(0, seconds, max(3, int(np.ceil(seconds / 0.02)) + 1))

    def gone(t):
        y = np.minimum(t / ramp, 1.0)
        return v * ramp * (y ** 3 - y ** 4 / 2) + v * np.maximum(t - ramp, 0.0)

    k = np.where(t <= seconds / 2, gone(np.minimum(t, seconds / 2)), 1.0 - gone(np.minimum(seconds - t, seconds / 2)))
    k[0], k[-1] = 0.0, 1.0
    return Path(t, q[0] + k[:, None] * (q[-1] - q[0]), p.name, {a: b for a, b in p.info.items() if a != "no_times"})


def _hand_moves(q, camera):
    """How far the fastest point of the hand goes at each step (m)."""
    R, pos = model.frames(q)
    pts = model.outline(camera)[5]
    w = pos[:, 5, None, :] + np.einsum("nij,kj->nki", R[:, 5], pts)
    return np.linalg.norm(np.diff(w, axis=0), axis=2).max(axis=1)


def waypoints(p: Path, dt: float = WAYPOINT_DT) -> Path:
    """The points to send: one every ``dt`` or a little less, the first and the last exact."""
    if p.seconds <= 0:
        return p
    n = max(2, int(np.ceil(p.seconds / dt)) + 1)
    t = np.linspace(0, p.seconds, n)
    return Path(t, p.at(t), p.name, dict(p.info))


def every_ms(p: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(t, q, speeds, accelerations) of a paced path at every millisecond, smooth, from rest to rest: what an arm with older
    firmware wants. It ends up to a millisecond later than the path."""
    from scipy.interpolate import CubicSpline

    n = int(np.ceil(1000 * p.seconds - 1e-6))
    t = np.arange(n + 1) * 1e-3
    c = CubicSpline(p.t - p.t[0], p.q, bc_type="clamped")
    k = p.seconds / t[-1]
    return t, c(t * k), c(t * k, 1) * k, c(t * k, 2) * k * k


def speeds(p: Path, camera: bool = False) -> dict:
    """The fastest each joint (rad/s) and the hand (m/s) go on a path, and the joints' accelerations (rad/s2)."""
    if len(p.t) < 2:
        z = np.zeros(6)
        return {"joint": z, "hand": 0.0, "accel": z}
    dt = np.diff(p.t)
    v = np.diff(p.q, axis=0) / dt[:, None]
    vv = np.vstack([np.zeros(6), v, np.zeros(6)])
    gap = np.r_[dt[0], 0.5 * (dt[:-1] + dt[1:]), dt[-1]]
    return {"joint": np.abs(v).max(axis=0), "hand": float((_hand_moves(p.q, camera) / dt).max()),
            "accel": np.abs(np.diff(vv, axis=0) / gap[:, None]).max(axis=0)}
