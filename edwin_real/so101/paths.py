"""Joint paths for an SO-101: slowed down for a real arm, and the file of a whole move.

The same ideas and the same file as the Gen3 lite's (``edwin_real/paths.py``), for five joints: ``robot`` is ``so_101``,
``joints`` are the sim's names, ``grip`` goes from 0 (open as wide as the move needs, ``grip_rad[0]``) to 1 (closed on the
piece, ``grip_rad[1]``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from edwin_real.paths import BadPath
from edwin_real.so101 import model

DEG = model.DEG
FINE = 0.4 * DEG


@dataclass
class Path:
    t: np.ndarray                    # (N,) s
    q: np.ndarray                    # (N, 5) rad
    name: str = ""

    def __post_init__(self):
        self.t, self.q = np.asarray(self.t, float), np.asarray(self.q, float)
        if self.q.ndim != 2 or self.q.shape[1] != 5 or len(self.t) != len(self.q) or len(self.t) < 1:
            raise BadPath(f"a path needs one row of 5 joints per time, not {self.q.shape} for {len(self.t)} times")

    @property
    def seconds(self) -> float:
        return float(self.t[-1] - self.t[0])

    def at(self, t) -> np.ndarray:
        return np.stack([np.interp(t, self.t, self.q[:, j]) for j in range(5)], axis=-1)


@dataclass(frozen=True)
class Caps:
    """How fast the real arm may go."""

    joint: float                     # rad/s
    accel: float                     # rad/s2
    hand: float                      # m/s

    @staticmethod
    def slow(speed: float = 1.0) -> "Caps":
        """``speed`` 1: 15 deg/s per joint, 50 mm/s at the hand. Up to 4: 60 deg/s and 200 mm/s; the sim goes at 75."""
        if not 0.05 <= speed <= 4.0:
            raise ValueError(f"speed goes from 0.05 to 4, not {speed}")
        return Caps(15.0 * DEG * speed, 30.0 * DEG * speed, 0.050 * speed)


def line(q0, q1, name: str = "") -> Path:
    """Straight in joint angles from one pose to another."""
    return through([q0, q1], name)


def through(qs, name: str = "") -> Path:
    """Through these poses, straight in joint angles between them; ``pace`` gives it its times."""
    qs = np.asarray(qs, float)
    return Path(np.arange(len(qs)) * 1e-3, qs, name)


def _hand_moves(q) -> np.ndarray:
    """How far the fastest point of the hand goes at each step (m), the moving finger half open."""
    pts = model.outline(np.c_[q, np.full(len(q), 0.5)])[4:]
    return np.max([np.linalg.norm(np.diff(w, axis=0), axis=2).max(axis=1) for w in pts], axis=0)


def pace(p: Path, caps: Caps) -> Path:
    """The same way through space, from rest to rest: every joint and the hand under the asked speeds, slower where it
    turns. A row every ``FINE`` or so."""
    q = p.q[np.r_[True, np.abs(np.diff(p.q, axis=0)).max(axis=1) > 1e-7]]
    if len(q) < 2:
        return Path(np.zeros(1), p.q[:1], p.name)
    s = np.r_[0.0, np.cumsum(np.abs(np.diff(q, axis=0)).max(axis=1))]
    n = max(3, int(np.ceil(s[-1] / FINE)) + 1)
    si = np.linspace(0, s[-1], n)
    q = np.stack([np.interp(si, s, q[:, j]) for j in range(5)], axis=1)
    d = np.diff(q, axis=0)
    ds = np.abs(d).max(axis=1)
    keep = ds > 1e-9
    if not keep.all():
        q = q[np.r_[True, keep]]
        d, ds = np.diff(q, axis=0), ds[keep]
    vmax = np.minimum(caps.joint, caps.hand / np.maximum(_hand_moves(q), 1e-12) * ds)
    v = np.r_[0.0, np.minimum(vmax[:-1], vmax[1:]), 0.0]
    u = d / ds[:, None]
    turn = np.abs(np.diff(u, axis=0)) / (0.5 * (ds[:-1] + ds[1:]))[:, None]
    v[1:-1] = np.minimum(v[1:-1], np.sqrt((0.5 * caps.accel / np.maximum(turn, 1e-9)).min(axis=1)))
    a = (0.5 * caps.accel / np.maximum(np.abs(u), 1e-9)).min(axis=1)
    for i in range(len(ds)):
        v[i + 1] = min(v[i + 1], np.sqrt(v[i] ** 2 + 2 * a[i] * ds[i]))
    for i in range(len(ds) - 1, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a[i] * ds[i]))
    dt = np.maximum(2 * ds / np.maximum(v[:-1] + v[1:], 1e-9), ds / np.maximum(vmax, 1e-12))
    return Path(np.r_[0.0, np.cumsum(dt)], q, p.name)


def speeds(p: Path) -> dict:
    """The fastest each joint (rad/s) and the hand (m/s) go on a path."""
    if len(p.t) < 2:
        return {"joint": np.zeros(5), "hand": 0.0}
    dt = np.diff(p.t)
    return {"joint": np.abs(np.diff(p.q, axis=0) / dt[:, None]).max(axis=0), "hand": float((_hand_moves(p.q) / dt).max())}


# ---- a whole move ----------------------------------------------------------------------------------------------------
@dataclass
class Move:
    """Legs of motion, and what the gripper does at the end of each: None, or its angle (rad)."""

    legs: list[tuple[Path, float | None]]
    info: dict = field(default_factory=dict)     # arm, piece, to, side (m), height (m), grip_start (rad)


def to_file(m: Move) -> dict:
    """The sim's file for a move, with real times at ``speed`` 1."""
    t, q, g, now = [], [], [], 0
    end = 0.0
    for p, then in m.legs:
        f = pace(p, Caps.slow(1.0))
        t += (f.t + end).tolist()
        q += f.q.tolist()
        g += [now] * len(f.t)
        end = t[-1] + 0.01
        if then is not None:
            now = 1 - now
            end += 0.5
    i = m.info
    return {"robot": "so_101", "arm": i["arm"], "piece": i["piece"], "to": i["to"], "joints": list(model.JOINTS[:5]),
            "t_s": [round(x, 4) for x in t], "q_rad": [[round(x, 6) for x in r] for r in q], "grip": g,
            "grip_rad": [i["grip_start"], next(a for _, a in m.legs if a is not None)],
            "side_mm": round(1000 * i["side"], 1), "height_mm": round(1000 * i["height"], 1), "from": i["from"]}


def from_file(d: dict) -> Move:
    missing = [k for k in ("robot", "arm", "piece", "to", "joints", "t_s", "q_rad", "grip", "grip_rad") if k not in d]
    if missing:
        raise BadPath(f"no {', '.join(missing)} in the file")
    if d["robot"] != "so_101":
        raise BadPath(f"a path for {d['robot']}, not for an so_101")
    if list(d["joints"]) != list(model.JOINTS[:5]):
        raise BadPath(f"the joints are {d['joints']}, not {list(model.JOINTS[:5])}")
    t, q, g = (np.asarray(d[k], float) for k in ("t_s", "q_rad", "grip"))
    if q.ndim != 2 or q.shape[1] != 5 or not len(t) == len(q) == len(g) >= 2:
        raise BadPath(f"{len(t)} times, {q.shape} joint rows, {g.shape} gripper values: they don't fit together")
    if not all(np.isfinite(x).all() for x in (t, q, g)):
        raise BadPath("a value that isn't a number")
    if (np.diff(t) <= 0).any():
        raise BadPath("the times don't go up")
    if not np.isin(g, (0, 1)).all():
        raise BadPath("the gripper is open (0) or closed (1) in these files, nothing between")
    cut = np.nonzero(np.diff(g))[0]
    legs, i = [], 0
    for k in cut:
        if np.abs(q[k + 1] - q[k]).max() > 0.5 * DEG:
            raise BadPath(f"the arm moves while the gripper works, at {t[k]:.1f} s")
        legs.append((Path(t[i:k + 1], q[i:k + 1], f"leg {len(legs) + 1}"), float(d["grip_rad"][int(g[k + 1])])))
        i = k + 1
    legs.append((Path(t[i:], q[i:], f"leg {len(legs) + 1}"), None))
    return Move(legs, {"arm": d["arm"], "piece": d["piece"], "to": d["to"], "from": d.get("from", ""),
                       "side": d.get("side_mm", 0.0) / 1000, "height": d.get("height_mm", 0.0) / 1000,
                       "grip_start": float(d["grip_rad"][int(g[0])])})
