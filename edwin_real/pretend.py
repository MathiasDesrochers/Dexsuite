"""What lies on the pretend table: pretend arms (``standin.py``) close their fingers on a cube only where one really is, and it stays where they let go of it.

    cubes = Cubes({"blue1": "4-1", ...}, {4: place, ...})            # place: where that arm truly stands, which its marks only nearly say
    cubes.join(4, standin)
    cubes.where()                                                    # {cube: its pocket, or None: it lies somewhere else}

No weight, no friction: a cube let go within ``IN`` of a pocket's middle falls into it (the drops in physics say so), else it lies where it fell.
"""

from __future__ import annotations

import math
import threading

import numpy as np

from edwin_real import model
from fourarms.board import CUBE, POCKETS

IN = 6.0            # mm: a pocket takes a cube let go this near its middle (5 mm in the drops: all of them sat)
BETWEEN = 10.0      # mm: from the hand's line to a cube's middle, as high as its top: still between the fingers. They hold it by its top edges (plan.AHEAD)
WIDE = CUBE / 1000


class Cubes:
    def __init__(self, at: dict, places: dict):
        self.places = dict(places)
        self.at = {c: np.array([*POCKETS[p], CUBE / 2]) if isinstance(p, str) else np.asarray(p, float) for c, p in at.items()}      # mm, its middle
        self.held: dict = {}                     # {arm: (cube, its middle and its upward side in the hand's frame (m))}
        self.slips: list = []                    # for the next cubes taken, one each: after how many seconds of motion it slips (None: it doesn't)
        self._lock = threading.RLock()

    def join(self, arm: int, standin):
        standin.cubes, standin.arm = self, arm

    def where(self) -> dict:
        with self._lock:
            return {c: self._pocket(p) for c, p in self.at.items()}

    @staticmethod
    def _pocket(p):
        k = min(POCKETS, key=lambda k: math.dist(POCKETS[k], p[:2]))
        return k if math.dist(POCKETS[k], p[:2]) <= IN and p[2] < CUBE else None

    def _hand(self, arm, q):
        R, p = model.frames(np.asarray(q, float))
        T = self.places[arm]
        return T.R @ R[5], T.to_table(p[5])

    # ---- what the pretend arm asks
    def take(self, arm: int, q) -> tuple | None:
        """(how wide what's between the closing fingers is (m), after how long it slips), or None: nothing there."""
        with self._lock:
            R, p = self._hand(arm, q)
            down = R[:, 2]
            if down[2] > -0.5 or p[2] + down[2] * model.tip_z(0.7) > 0.030:                 # the fingertips aren't down beside anything
                return None
            x = 1000 * (p + down * (p[2] - CUBE / 1000) / -down[2])
            free = [c for c in self.at if c not in [h[0] for h in self.held.values()]]
            c = min(free, key=lambda c: math.dist(self.at[c][:2], x[:2]), default=None)
            if c is None or math.dist(self.at[c][:2], x[:2]) > BETWEEN:
                return None
            self.held[arm] = c, R.T @ (self.at[c] / 1000 - p), R[2]
            return WIDE, self.slips.pop(0) if self.slips else None

    def leave(self, arm: int, q):
        """The fingers opened, or it slipped: it falls."""
        with self._lock:
            if arm not in self.held:
                return
            c, off, up = self.held.pop(arm)
            R, p = self._hand(arm, q)
            x = 1000 * (p + R @ off)
            under = (x - CUBE / 2 * (R @ up))[:2]                                           # its underside's middle
            k = min(POCKETS, key=lambda k: math.dist(POCKETS[k], under))
            sits = math.dist(POCKETS[k], under) <= IN and not any(o != c and math.dist(self.at[o][:2], POCKETS[k]) < 20 for o in self.at)
            self.at[c] = np.array([*(POCKETS[k] if sits else x[:2]), CUBE / 2])
