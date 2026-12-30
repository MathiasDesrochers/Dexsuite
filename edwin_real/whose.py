"""Which camera is on which arm? One arm after the other opens its fingers: in the picture of the camera on that hand they move
right in front of it, in the others' barely. Each camera then has its arm's seat, by its serial number.

    ./edwin --go match

Only fingers move, one hand at a time. The cameras must be on the hands and plugged in, and the fingers free to open: in the
pose where the cameras are put on (``holder``) they are.
"""

from __future__ import annotations

import numpy as np

from edwin_real import seats
from edwin_real.webcam import CameraError

SEEN = 0.03              # this much of its picture must change for a camera to be on that hand
CLEAR = 3.0              # and this many times more than any other camera's
AJAR = 0.35              # how far the fingers stay closed when they open for this
LEVEL = 18               # of 255: a smaller change of a spot is noise
SPOT = 8                 # pixels: the pictures are compared by spots of this size


def changed(a: np.ndarray, b: np.ndarray) -> float:
    """How much of the picture isn't the same, 0 to 1."""
    def spots(x):
        g = np.asarray(x, np.float32).mean(axis=2)
        h, w = (n // SPOT for n in g.shape)
        return g[:h * SPOT, :w * SPOT].reshape(h, SPOT, w, SPOT).mean(axis=(1, 3))

    return float((np.abs(spots(a) - spots(b)) > LEVEL).mean())


def match(links: dict, found: list, shoot, say=print) -> dict:
    """{arm: its camera (``camfind.Found``)}, for the arms that are sure. ``links``: {number: ``driver.Arm``}. ``shoot``:
    f(camera) -> its picture, or None. Every hand ends closed."""
    def pictures():
        out = {}
        for f in found:
            try:
                x = shoot(f)
            except CameraError as e:
                say(f"{f.name} {f.serial}: {e}")
                x = None
            if x is not None:
                out[f.serial] = x
        return out

    by, whose = {f.serial: f for f in found}, {}
    for arm in links.values():
        if arm.read().grip < 0.97:
            arm.gripper(1.0)
    try:
        before = pictures()
        for n, arm in links.items():
            arm.gripper(AJAR)
            after = pictures()
            much = sorted(((changed(before[s], after[s]), s) for s in after if s in before), reverse=True)
            before = after
            say(f"arm {n} opens its fingers: " + (", ".join(f"{100 * x:.1f}% of {s}'s picture changes" for x, s in much) or "no picture at all"))
            if not much or much[0][0] < SEEN:
                say(f"  no camera sees arm {n}'s fingers")
            elif len(much) > 1 and much[0][0] < CLEAR * much[1][0]:
                say(f"  two cameras see arm {n}'s fingers: not sure which one is its own")
            elif much[0][1] in [f.serial for f in whose.values()]:
                say(f"  that camera is another arm's already: not sure of arm {n}")
            else:
                whose[n] = by[much[0][1]]
    finally:
        for arm in links.values():
            if arm.link and not arm.read().faults:
                arm.gripper(1.0)
    return whose


def give_seats(whose: dict) -> list[str]:
    """Each camera has its arm's seat from now on."""
    out = []
    for n, f in whose.items():
        seats.give("camera", f.serial, n, replace=True)
        out.append(f"{f.name} {f.serial} is arm {n}'s camera")
    return out
