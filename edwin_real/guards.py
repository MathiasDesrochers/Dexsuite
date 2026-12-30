"""What a path must pass before the real arm gets it. The checks are in the code, so nobody has to remember them.

``Guards.check`` returns every reason to refuse, in plain words; ``Guards.require`` raises ``Refused`` with them. Kinova's
controller has its own limits on top. It does NOT check the table in a joint move: its protection zones only work in
Cartesian moves (guide, "Protection zones"), so the table is checked here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from edwin_real import model
from edwin_real.paths import Path, speeds

DEG = model.DEG
FOLDED = 15.0 * DEG              # switched off, an arm comes to rest folded on itself, its elbow past the limit by up to this


class Refused(RuntimeError):
    """A guard said no. Nothing was sent to the arm."""


@dataclass
class Floor:
    """The table's top as the arm sees it: the plane through ``point`` with the normal ``up``, in the base frame (m).

    Before the three marks are done: the base's own underside, which is at the table's height or above it."""

    point: np.ndarray = field(default_factory=lambda: np.zeros(3))
    up: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    measured: bool = False

    def height(self, pts) -> np.ndarray:
        return (np.asarray(pts) - self.point) @ self.up


@dataclass
class Guards:
    margin: float = 0.050            # m: nothing but the base comes closer to the table than this
    joint_margin: float = 3.0 * DEG  # kept off Kinova's joint limits
    start: float = 1.0 * DEG         # a path starts where the arm is, to this
    jump: float = 5.0 * DEG          # a bigger step between two rows is a hole in the path
    joint_speed: np.ndarray = field(default_factory=lambda: 0.8 * model.SPEED)
    hand_speed: float = 0.8 * model.HAND_SPEED
    accel: np.ndarray = field(default_factory=lambda: model.ACCEL.copy())
    floor: Floor = field(default_factory=Floor)
    camera: bool = False
    body: object = None              # a body.SelfCheck, or None: not checked (and ``check`` says so)
    min_margin: float = 0.002        # m: no command may ask for less than this
    others: object = None            # an others.Others: the arms around the same table, where they are now

    def __post_init__(self):
        if self.margin < self.min_margin:
            raise ValueError(f"the table's margin can't go under {1000 * self.min_margin:.0f} mm")
        if self.joint_margin < 0.5 * DEG:
            raise ValueError("the joint limits' margin can't go under 0.5 deg")

    # ---- one pose --------------------------------------------------------------------------------------------------
    def lowest(self, q) -> tuple[np.ndarray, np.ndarray]:
        """(height above the table of the arm's lowest point (m), which link) for each pose. The shoulder is left out:
        it only turns on the base."""
        q = np.atleast_2d(np.asarray(q, float))
        R, p = model.frames(q)
        h = []
        for i, pts in enumerate(model.outline(self.camera)):
            if i == 0:
                continue
            w = p[:, i, None, :] + np.einsum("nij,kj->nki", R[:, i], pts)
            h.append(self.floor.height(w).min(axis=1))
        h = np.stack(h, axis=1)
        k = h.argmin(axis=1)
        return h[np.arange(len(q)), k], k + 1

    # ---- a whole path ----------------------------------------------------------------------------------------------
    def check(self, p: Path, now=None, grip: float = 0.0, sent: Path | None = None) -> list[str]:
        """Every reason to refuse this path; empty if there is none. ``now``: where the arm is (rad). ``sent``: the
        points the arm gets, when ``p`` is the same path cut finer: the speeds are then taken between those."""
        no = []
        if not (np.isfinite(p.q).all() and np.isfinite(p.t).all()):
            return ["a value that isn't a number"]
        if (np.diff(p.t) <= 0).any():
            no.append("the times don't go up")
        if now is not None:
            off = np.abs(p.q[0] - np.asarray(now, float))
            j = int(off.argmax())
            if off[j] > self.start:
                no.append(f"it starts {off[j] / DEG:.1f} deg from where the arm is (joint {j + 1})")
        step = np.abs(np.diff(p.q, axis=0))
        if len(step) and step.max() > self.jump:
            i, j = np.unravel_index(step.argmax(), step.shape)
            no.append(f"joint {j + 1} jumps {step[i, j] / DEG:.0f} deg at {p.t[i]:.1f} s")
            return no                                   # the checks below would look past the hole
        no += self._joints(p)
        no += self._table(p)
        if len(p.t) > 1 and not no:
            v = speeds(sent or p, self.camera)
            for j in range(6):
                if v["joint"][j] > self.joint_speed[j] * 1.001:
                    no.append(f"joint {j + 1} goes {v['joint'][j] / DEG:.0f} deg/s, over {self.joint_speed[j] / DEG:.0f}")
                if v["accel"][j] > self.accel[j] * 1.001:
                    no.append(f"joint {j + 1} speeds up at {v['accel'][j] / DEG:.0f} deg/s2, over "
                              f"{self.accel[j] / DEG:.0f}")
            if v["hand"] > self.hand_speed * 1.001:
                no.append(f"the hand goes {1000 * v['hand']:.0f} mm/s, over {1000 * self.hand_speed:.0f}")
        no += self._self(p, grip)
        if self.others is not None and not no:
            no += self.others.check(p, grip)
        return no

    def require(self, p: Path, now=None, grip: float = 0.0, sent: Path | None = None):
        no = self.check(p, now, grip, sent)
        if no:
            raise Refused(f"{p.name or 'this path'}: " + "; ".join(no))

    def _joints(self, p):
        """Inside the limits with the margin. An arm that starts in the margin, or folded as it is after being switched off
        (the first real one: elbow at 162 deg, limit 150), may only move out of it."""
        no = []
        top = model.LIMIT - self.joint_margin
        for j in range(6):
            a = np.abs(p.q[:, j])
            bad = a > top[j] + 1e-9
            i = 0
            while i < len(a) and bad[i] and (i == 0 or a[i] <= a[i - 1] + 1e-6) and a[i] <= model.LIMIT[j] + FOLDED:
                i += 1
            if bad[i:].any():
                k = i + int(np.argmax(np.where(bad[i:], a[i:], -1)))
                no.append(f"joint {j + 1} goes to {p.q[k, j] / DEG:.0f} deg; it stops at {top[j] / DEG:.0f} "
                          f"(Kinova's {model.LIMIT[j] / DEG:.0f} less the margin)")
        return no

    def _table(self, p):
        """Never under the margin. An arm that starts under it (touching a mark, holding a block) may only go up."""
        h, k = self.lowest(p.q)
        bad = h < self.margin
        i = 0
        while i < len(h) and bad[i] and (i == 0 or h[i] >= h[i - 1] - 2e-4):
            i += 1
        if bad[i:].any():
            m = i + int(np.argmin(h[i:]))
            what = f"{1000 * h[m]:.0f} mm above the table" if h[m] >= 0 else f"{-1000 * h[m]:.0f} mm INTO the table"
            return [f"the {model.LINKS[k[m]]} comes {what} at {p.t[m]:.1f} s; the margin is {1000 * self.margin:.0f}"]
        return []

    def _self(self, p, grip):
        """Never against itself. An arm that starts folded on itself may only come off: what touches at the start presses no
        harder and lets go, nothing else touches, and at the end nothing does."""
        if self.body is None:
            return ["the arm against itself wasn't checked (no mujoco here)"]
        n = max(2, int(np.ceil(np.abs(np.diff(p.q, axis=0)).max(axis=1).sum() / (1.0 * DEG))) + 1) if len(p.q) > 1 else 1
        rows, before = np.unique(np.linspace(0, len(p.q) - 1, min(n, len(p.q))).astype(int)), None
        for i in rows:
            hit = self.body.touching(p.q[i], grip)
            before = hit if before is None else before
            bad = [k for k, far in hit.items() if far < before.get(k, np.inf) - 0.0005 or i == rows[-1]]
            if bad:
                return [f"the arm hits itself at {p.t[i]:.1f} s: {', '.join(sorted(bad))}"]
            before = hit
        return []


def make(camera: bool = False, **kw) -> Guards:
    """Guards with the self-contact check on (needs mujoco)."""
    from edwin_real.body import SelfCheck

    return Guards(camera=camera, body=SelfCheck(camera), **kw)
