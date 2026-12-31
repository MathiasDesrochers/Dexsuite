"""From one joint pose to another. Straight there if that passes the guards; else by one pose between.

Straight in joints, a folded arm can hit itself on its way to another fold, or come near the arm beside it, though there's
plenty of room around. So a pose between is looked for: some joints first and the others after, then any other. The one
that's soonest there wins. Every part is checked as the guards check it, before the first one is sent.
"""

from __future__ import annotations

import itertools
import time

import numpy as np

from edwin_real import model
from edwin_real.guards import Guards, Refused
from edwin_real.paths import Caps, line, pace

DEG = model.DEG
WIDE = 40.0 * DEG            # a pose between may be this far outside the two ends, joint by joint
PATIENCE = 20.0              # s to look for one
AFTER = 1.5                  # s to look for a better one
THERE = 0.05 * DEG           # it stands there: a way that short lasts less than the arm takes for a point
OUT = 10.0 * DEG             # a joint that comes out of the fold stops this far inside its limit


def blocked(a, b, guards: Guards, grip: float) -> str:
    """Why the straight way from ``a`` to ``b`` won't do; '' if nothing says no. Quick: what it says is checked again by
    ``guards.check`` before anything moves."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.abs(b - a).max() / (2.5 * DEG)) + 1)
    q = a + np.linspace(0, 1, n)[:, None] * (b - a)
    top = model.LIMIT - guards.joint_margin
    over = np.abs(q[1:]) > np.maximum(top, np.abs(a) + 1e-6)
    if over.any():
        return f"joint {int(np.argmax(over.any(axis=0))) + 1} would go past its limit"
    h, k = guards.lowest(q)
    if h[1:].min() < min(guards.margin + 0.002, h[0] - 0.0002):
        return f"the {model.LINKS[k[1:][h[1:].argmin()]]} would come {1000 * h[1:].min():.0f} mm from the table"
    if guards.body is not None:
        before = guards.body.touching(q[0], grip)
        for i, x in enumerate(q[1:]):
            hit = guards.body.touching(x, grip)
            bad = [w for w, far in hit.items() if far < before.get(w, np.inf) - 0.0005 or i == len(q) - 2]
            if bad:
                return f"the arm would hit itself: {bad[0]}"
            before = hit
    if guards.others is not None:
        no = guards.others.check(line(a, b), grip)
        if no:
            return no[0]
    return ""


def find(now, goal, guards: Guards, grip: float = 1.0, speed: float = 1.0, patience: float = PATIENCE) -> list[np.ndarray]:
    """The poses to go to, one after the other, straight in joints each time; the last one is ``goal``. Raises ``Refused``
    with what's in the way of the straight one, if there's no other."""
    a, b = np.asarray(now, float), np.asarray(goal, float)
    why = blocked(a, b, guards, grip)
    if not why:
        return [b]
    hit = guards.body.hits(b, grip) if guards.body is not None else []
    if hit:
        raise Refused(f"in that pose the arm hits itself: {hit[0]}" + (". Close the gripper first" if grip < 0.9 and not guards.body.hits(b, 1.0) else ""))
    caps, best, t0 = Caps.slow(speed), None, time.monotonic()

    def seconds(x, y):
        return pace(line(x, y), caps, guards.camera).seconds

    def between():
        for first in itertools.product((False, True), repeat=6):         # some joints first, the others after
            if any(first) and not all(first):
                yield np.where(first, b, a)
        rng, top = np.random.default_rng(0), model.LIMIT - guards.joint_margin - 1.0 * DEG
        lo, hi = np.maximum(np.minimum(a, b) - WIDE, -top), np.minimum(np.maximum(a, b) + WIDE, top)
        while True:
            yield rng.uniform(lo, hi)

    found = np.inf
    for m in between():
        if time.monotonic() > min(t0 + patience, found + AFTER):
            break
        if min(np.abs(m - a).max(), np.abs(m - b).max()) < 0.5 * DEG:
            continue
        s = seconds(a, m) + seconds(m, b)
        if best is not None and s >= best[0]:
            continue
        if blocked(m, b, guards, grip) or blocked(a, m, guards, grip):
            continue
        no = [x for x0, x1 in ((a, m), (m, b)) for x in guards.check(pace(line(x0, x1), caps, guards.camera), x0, grip)]
        if not no:
            best, found = (s, m), min(found, time.monotonic())
    if best is None:
        raise Refused(f"no way there: {why}, and no pose between helps")
    return [best[1], b]


def go(arm, goal, speed: float = 1.0, what: str = "") -> list:
    """The arm goes there, by a pose between if it must. ``goal``: a joint pose, or f(where the arm is, its gripper) -> the
    poses to go through. An arm that lies folded past a limit, as one does once it was switched off, first comes out of it.
    Returns the driver's reports. Without ``go`` only the first part can be asked to the arm: it isn't where the others start."""
    out = [r for r in [unfold(arm)] if r]
    if out and not arm.go:
        return out
    s = arm.read()
    grip = float(np.clip(np.nan_to_num(s.grip), 0, 1))
    ways = goal(s.q, grip) if callable(goal) else find(s.q, goal, arm.guards, grip, speed)
    if len(ways) > 1:
        arm.say(f"{what or 'there'}: not straight, by {np.round(ways[0] / DEG).astype(int).tolist()} deg")
    if len(ways) == 1 and np.abs(ways[0] - s.q).max() < THERE:
        arm.say(f"{what or 'there'}: it's there already")
        return out
    for k, q in enumerate(ways if arm.go else ways[:1]):
        out.append(arm.go_to(q, speed, what + (f", {k + 1} of {len(ways)}" if len(ways) > 1 else "")))
    return out


def unfold(arm):
    """Folded past one joint's limit, the arm takes no path: that joint alone comes out of it, slowly (its elbow, on the three
    arms seen so far: 22 degrees). None: it isn't folded that way."""
    q = arm.read().q
    past = np.flatnonzero(np.abs(q) > model.LIMIT)
    if not len(past):
        return None
    if len(past) > 1:
        raise Refused(f"joints {' and '.join(str(j + 1) for j in past)} lie past their limits: switch it off, place it by hand, switch it on")
    j = int(past[0])
    arm.say(f"it lies folded, joint {j + 1} past its limit: that one first, slowly")
    return arm.joint(j + 1, float((np.sign(q[j]) * (model.LIMIT[j] - OUT) - q[j]) / DEG), 1.0)
