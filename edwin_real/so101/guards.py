"""What a path must pass before a real SO-101 gets it. A motor does what it's told, whatever is in the way: nothing in the
arm itself checks any of this.

``Guards.check`` returns every reason to refuse, in plain words; ``require`` raises ``Refused`` with them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from edwin_real.guards import Floor, Refused
from edwin_real.so101 import model
from edwin_real.so101.paths import Path, speeds

DEG = model.DEG
STRONG = 0.65                # the arm's own weight may take this part of a motor's strength


@dataclass
class Guards:
    margin: float = 0.030            # m: nothing of the arm comes closer to the table than this
    joint_margin: float = 3.0 * DEG
    start: float = 2.0 * DEG         # a path starts where the arm is, to this
    jump: float = 5.0 * DEG
    joint_speed: float = 60.0 * DEG
    hand_speed: float = 0.200
    floor: Floor = field(default_factory=Floor)      # before the marks: the underside of the arm's own base
    body: object = None              # a model.SelfCheck
    lo: np.ndarray = field(default_factory=lambda: model.LO.copy())      # with the motors' own limits, once connected
    hi: np.ndarray = field(default_factory=lambda: model.HI.copy())
    stall: float = 1.91 * 5.0 / 7.4  # Nm, what a motor can do on this supply

    def __post_init__(self):
        if self.margin < 0.002:
            raise ValueError("the table's margin can't go under 2 mm")
        if self.joint_margin < 1.0 * DEG:
            raise ValueError("the joint limits' margin can't go under 1 deg")

    def lowest(self, q, grip: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """(height above the table of the arm's lowest point (m), which link) for each pose. Not the shoulder: it only
        turns on the base."""
        h = np.stack([self.floor.height(w).min(axis=1) for w in model.outline(model.full(q, grip))[1:]], axis=1)
        k = h.argmin(axis=1)
        return h[np.arange(len(h)), k], k + 1

    def check(self, p: Path, now=None, grip: float = 0.0) -> list[str]:
        """Every reason to refuse this path (with its real times); empty if there is none. ``now``: where the arm is."""
        if not (np.isfinite(p.q).all() and np.isfinite(p.t).all()):
            return ["a value that isn't a number"]
        no = []
        if (np.diff(p.t) <= 0).any():
            no.append("the times don't go up")
        if now is not None:
            off = np.abs(p.q[0] - np.asarray(now, float)[:5])
            j = int(off.argmax())
            if off[j] > self.start:
                no.append(f"it starts {off[j] / DEG:.1f} deg from where the arm is ({model.JOINTS[j]})")
        step = np.abs(np.diff(p.q, axis=0))
        if len(step) and step.max() > self.jump:
            i, j = np.unravel_index(step.argmax(), step.shape)
            return [*no, f"{model.JOINTS[j]} jumps {step[i, j] / DEG:.0f} deg at {p.t[i]:.1f} s"]
        no += self._joints(p) + self._table(p, grip) + self._strength(p)
        if len(p.t) > 1 and not no:
            v = speeds(p)
            for j in range(5):
                if v["joint"][j] > self.joint_speed * 1.001:
                    no.append(f"{model.JOINTS[j]} goes {v['joint'][j] / DEG:.0f} deg/s, over {self.joint_speed / DEG:.0f}")
            if v["hand"] > self.hand_speed * 1.001:
                no.append(f"the hand goes {1000 * v['hand']:.0f} mm/s, over {1000 * self.hand_speed:.0f}")
        return no + self._self(p, grip)

    def require(self, p: Path, now=None, grip: float = 0.0):
        no = self.check(p, now, grip)
        if no:
            raise Refused(f"{p.name or 'this path'}: " + "; ".join(no))

    def _joints(self, p):
        """Inside the limits with the margin. An arm that starts in the margin may only come out of it."""
        no = []
        for j in range(5):
            lo, hi, a = self.lo[j] + self.joint_margin, self.hi[j] - self.joint_margin, p.q[:, j]
            out = np.maximum(lo - a, a - hi)
            bad = out > 1e-9
            i = 0
            while i < len(a) and bad[i] and (i == 0 or out[i] <= out[i - 1] + 1e-6):
                i += 1
            if bad[i:].any():
                k = i + int(out[i:].argmax())
                no.append(f"{model.JOINTS[j]} goes to {a[k] / DEG:.0f} deg; it may go from {lo / DEG:.0f} to {hi / DEG:.0f}")
        return no

    def _table(self, p, grip):
        """Never under the margin. An arm that starts under it (at a mark, on a piece) may only go up."""
        h, k = self.lowest(p.q, grip)
        bad = h < self.margin
        i = 0
        while i < len(h) and bad[i] and (i == 0 or h[i] >= h[i - 1] - 3e-4):
            i += 1
        if bad[i:].any():
            m = i + int(np.argmin(h[i:]))
            what = "the table" if self.floor.measured else "the level of its base (where the table is hasn't been measured)"
            where = f"{1000 * h[m]:.0f} mm above" if h[m] >= 0 else f"{-1000 * h[m]:.0f} mm UNDER"
            return [f"the {model.LINKS[k[m]]} comes {where} {what} at {p.t[m]:.1f} s; the margin is {1000 * self.margin:.0f}"]
        return []

    def _strength(self, p):
        w = np.abs(model.weight_torque(p.q))
        i, j = np.unravel_index(w.argmax(), w.shape)
        if w[i, j] > STRONG * self.stall:
            return [f"the arm is too stretched for its motors at {p.t[i]:.1f} s: its weight takes {100 * w[i, j] / self.stall:.0f} % "
                    f"of {model.JOINTS[j]}'s strength on this supply; {100 * STRONG:.0f} is the most"]
        return []

    def _self(self, p, grip):
        if self.body is None:
            return ["the arm against itself wasn't checked"]
        n = max(2, int(np.ceil(np.abs(np.diff(p.q, axis=0)).max(axis=1).sum() / (1.0 * DEG))) + 1) if len(p.q) > 1 else 1
        may = None
        for i in np.unique(np.linspace(0, len(p.q) - 1, min(n, len(p.q))).astype(int)):
            hit = self.body.hits([*p.q[i], grip])
            may = hit if may is None else may & hit              # folded at the start: free to unfold
            if hit - may:
                return [f"the arm hits itself at {p.t[i]:.1f} s: {', '.join(sorted(hit - may))}"]
        return []


def make(**kw) -> Guards:
    return Guards(body=model.SelfCheck(), **kw)
