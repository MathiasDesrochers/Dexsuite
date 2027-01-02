"""The board when only some of the printed grid's four pieces lie on the paper: where a piece is missing, the paper's own grey squares are the board.

    grid, found = find(rgb, near)       # which pieces are there, and where the camera was. Raises boardfind.NotFound
    in_words(grid.parts)                # "the grid's pieces between arms 2 and 4 and between arms 4 and 3 are there; the rest is bare paper"

The grid is a pinwheel: each piece has six pockets of the board and five waiting ones, one of them has the middle pocket too. A bare square is 40 mm wide
and flat; a pocket lets 36.5 of it show, cut by its near walls. So each piece changes where its squares' edges lie by 2 to 4 pixels: every set of pieces
is fitted from the same place, and the one that meets the most edges, the most closely, is what lies there.

Nothing straightens a cube on a bare square: whoever plays on one looks at each cube after it's put down.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from edwin_real import boardfind as F
from edwin_real.sheet import SQUARE
from fourarms import board as B

PIECES = {"A": "arms 4 and 3", "B": "arms 3 and 1", "C": "arms 1 and 2", "D": "arms 2 and 4"}      # each lies in the corner between two arms
MIDDLE = "M"                                 # the middle pocket comes with one of the four, whichever
WHOLE = "ABCDM"
SETS = ["".join(c) for n in range(4, -1, -1) for c in itertools.combinations(PIECES, n)]
LESS = 10                                    # so many more places it's begun from when the first doesn't fit
SURE = 0.80                                  # the share of the whole grid's points that are met when it is the whole grid: with less, the pieces are looked for


def piece_of(pocket: str) -> str:
    """Which piece a pocket belongs to."""
    (x, y), h = B.POCKETS[pocket], B.PITCH / 2
    if abs(x) < h and abs(y) < h:
        return MIDDLE
    for p in PIECES:
        if x < h < y:
            return p
        x, y = -y, x                         # the next piece is this one turned clockwise by 90 degrees
    raise ValueError(pocket)


class PartGrid(F.Grid):
    """``parts``: the letters of the pieces that are there, with "M" for the middle pocket. All of them: the whole grid."""

    def __init__(self, parts: str, game: str = "connect5"):
        super().__init__(game)
        self.parts = "".join(p for p in WHOLE if p in parts)
        self.bare = np.array([piece_of(p) not in self.parts for p in self.names])
        near = np.abs(self.ribs[:, None, :2] - self.at[None]).max(2)                                   # the white between two squares: on the paper where both are bare
        self.ribs[self.bare[near.argmin(1)] & self.bare[np.argsort(near, 1)[:, 1]], 2] = 0.0

    def seen(self, eye) -> tuple:
        low, high, mouth, rim = super().seen(eye)
        h = SQUARE / 2 * F.MM
        for a, d in ((low, -h), (mouth, -h), (high, h), (rim, h)):
            a[self.bare] = self.at[self.bare] + d
        return low, high, mouth, rim


def _close(seen, size, hidden) -> float:
    """How well a set of pieces fits: the edges it meets, each for as much as it's near, less those on plain white or plain grey. Their number alone isn't
    enough: in a hard shadow a pocket's walls are as grey as the paper, and plastic looks like bare paper seen from 2 to 4 cm further."""
    see = seen["inside"] & seen["first"]
    if hidden is not None:
        see &= ~hidden(seen["uv"], size)
    far = max(1.5, 2.5 * size[1] / 1080)                                # px: where ``_fit`` stops to call it met
    return float(np.where(seen["met"] & see, 1 - (seen["r"] / far) ** 2, 0.0).sum()) - 5.0 * float((seen["wrong"] & see).sum())


def find(rgb, near, spread: tuple = (math.radians(7), 0.06), hidden=None, seed: int = 0, glass: F.Glass = F.BOOK, most: tuple = F.LOOSE,
         game: str = "connect5") -> tuple:
    """(``PartGrid``: what lies there, ``Found``: where the camera was). As ``boardfind.find``, for a grid that isn't whole. Raises ``NotFound``."""
    g, strong = F._gray(rgb), F._strong(rgb)
    size = (g.shape[1], g.shape[0])
    k = max(1, round(size[1] / 360))
    maps = [(F._box(F._white_or_grey(g, strong, small * k), soft) if soft else F._white_or_grey(g, strong, small * k), small * k) for small, soft in ((4, 2), (2, 1), (1, 0))]
    rng, f, lens = np.random.default_rng(seed), F.focal(glass.fov, size[1]), np.asarray(glass.lens) * size[1] / 1080
    grids = {s: PartGrid(s, game) for s in SETS}
    near = np.asarray(near, float)
    T, _ = F._cloud(maps, near, f, size, grids[""], spread, rng)
    best = None                                                         # (how well it fits, what was fitted, the pieces)

    def tried(S, sets, start=None):
        nonlocal best
        f0, lens0 = (f, lens) if start is None else start
        for s in sets:
            grid = grids.setdefault(s, PartGrid(s, game))
            got = F._fit(g, strong, S, f0, size, grid, lens=lens0, glass=glass)
            if got is not None and (best is None or _close(got[3], size, hidden) > best[0]):
                best = _close(got[3], size, hidden), got, s
        return best is not None and F._share(best[1][3], size, hidden) >= F.MET and best[0] > 0

    if not tried(T, SETS):
        for S in (near, *F.turned(T[None], rng.normal(size=(LESS, 6)) * np.r_[[0.02] * 3, [0.012] * 3])):
            if tried(S, ("", "AB", "CD") if best is None else {best[2], ""}):
                break
    if best is None:
        raise F.NotFound("the grid isn't in the picture, nor the paper's grey squares")
    step = B.PITCH * F.MM
    T, s = best[1][0], best[2]
    for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):             # one square further looks nearly the same
        S = T.copy()
        S[:2, 3] += x * step, y * step
        tried(S, (s,))
    for _ in range(3):                                                  # a piece more, a piece less, from where it fits best now
        was = best[2]
        tried(best[1][0], ["".join(p for p in WHOLE if (p in was) != (p == q)) for q in WHOLE], (best[1][1], best[1][2]))
        if best[2] == was:
            break
    grid = grids[best[2]]
    got = F._settled(g, strong, best[1], size, grid, hidden, glass)
    return grid, F._judge(*got, grid, size, hidden, glass, most)


def in_words(parts: str) -> str:
    there = [PIECES[p] for p in PIECES if p in parts]
    if len(there) == 4:
        return "the whole grid is there"
    if not there:
        return "no piece of the grid is there, the board is bare paper"
    return f"the grid's piece{'s' * (len(there) > 1)} between {' and between '.join(there)} {'are' if len(there) > 1 else 'is'} there; the rest of the board is bare paper"
