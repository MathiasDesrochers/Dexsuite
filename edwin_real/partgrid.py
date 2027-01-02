"""The board when only some of the printed grid's four pieces lie on the paper: where a piece is missing, the paper's own grey squares are the board.

    grid, found = find(rgb, near)       # which pieces are there, and where the camera was. Raises boardfind.NotFound
    in_words(grid.parts)                # "the grid's pieces between arms 2 and 4 and between arms 4 and 3 are there; the rest is bare paper"

The grid is a pinwheel: each piece has six pockets of the board and five waiting ones, one of them has the middle pocket too. A bare square is 40 mm wide
and flat; a pocket lets 36.5 of it show, cut by its near walls. So each piece changes where its squares' edges lie by 2 to 4 pixels: every set of pieces
is fitted from the same place, and the one that meets the most edges, the most closely, is what lies there.

Plastic in a cube's colour has hardly any edges to go by (on 1 Jan 2027 one piece was printed partly in orange). But paper is white, and no cube is as long as
the rib between two rows of pockets: where that is all one colour, a piece lies there (``in_colour``).

Nothing straightens a cube on a bare square: whoever plays on one looks at each cube after it's put down.
"""

from __future__ import annotations

import contextlib
import itertools
import math

import numpy as np

from edwin_real import boardfind as F
from edwin_real.place import marks_seen, printed
from edwin_real.sheet import MARKS, SQUARE
from fourarms import board as B

PIECES = {"A": "arms 4 and 3", "B": "arms 3 and 1", "C": "arms 1 and 2", "D": "arms 2 and 4"}      # each lies in the corner between two arms
MIDDLE = "M"                                 # the middle pocket comes with one of the four, whichever
WHOLE = "ABCDM"
SETS = ["".join(c) for n in range(4, -1, -1) for c in itertools.combinations(PIECES, n)]
LESS = 10                                    # so many more places it's begun from when the first doesn't fit
SURE = 0.80                                  # the share of the whole grid's points that are met when it is the whole grid: with less, the pieces are looked for
NEARLY = 0.85                                # so much of the best fit is enough for one piece more: where none lies it's 0.79 at most (126 pictures)
AROUND = 4.0                                 # mm: colour that near a standing cube is that cube's
TINT = 0.45                                  # a colour weaker than that can be a lamp's on the grey squares (0.34 in the lab before the light is set). A cube's is 0.6 and more
WHITE = 0.75                                 # a pocket's floor that's brighter than so much of the white plastic is something white. Empty ones: 0.61 at most in the lab
TOP = 2.5                                    # mm: where the plastic has a cube's colour, nothing is told so near to its flat top
SLID = 0.003, 0.003, math.radians(1.0)       # m, m, rad: how far off the sheet's middle somebody puts the grid (one sigma)
TRIED = 0.002, 0.002, math.radians(0.7)      # m, m, rad: and how far apart the ways it may lie are that are begun from
STRETCH = 37.0, 7.0                          # mm: half of a piece of rib between two pockets' corners: longer than two cubes. All in a cube's colour: it's the plastic's
TABS, TAB = (90.0, 155.0), (6.0, 8.0)        # mm: a piece's two puzzle tabs: how far from the middle, along its edge. Half as wide, and how far each goes into the next piece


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
    """``parts``: the letters of the pieces that are there, with "M" for the middle pocket. All of them: the whole grid. ``paper``: how large the sheet under it
    came out, 1 = as drawn (``place.printed``): on a smaller one the grey squares lie nearer to the middle than the pockets, and white paper shows beside them.
    ``lies``: how the sheet lies under the grid (m to the right, m up, rad to the left): who puts the grid down does it by eye."""

    def __init__(self, parts: str, game: str = "connect5", paper: float = 1.0, lies: tuple = (0.0, 0.0, 0.0)):
        super().__init__(game)
        self.paper, self.lies = paper, tuple(map(float, lies))
        self.squares = self.at * paper @ _turned(self.lies[2]) + self.lies[:2]                          # where the middle of each grey square is
        self.parts = "".join(p for p in WHOLE if p in parts)
        self.bare = np.array([piece_of(p) not in self.parts for p in self.names])
        near = np.abs(self.ribs[:, None, :2] - self.at[None]).max(2)                                   # the white between two squares: on the paper where both are bare
        self.ribs[self.bare[near.argmin(1)] & self.bare[np.argsort(near, 1)[:, 1]], 2] = 0.0

    def seen(self, eye) -> tuple:
        low, high, mouth, rim = super().seen(eye)
        lo, hi = self.sheets(low, high)
        h = SQUARE / 2 * F.MM * self.paper
        for a, edge, own, far in ((low, mouth, lo, -h), (high, rim, hi, h)):
            a[own] = edge[own] = (self.squares + far)[own]
        return low, high, mouth, rim

    def sheets(self, low, high) -> tuple:
        """Where the grey ends at the square's own edge, before any plastic: one sharp edge. (Of the low corners (n, 2), of the high ones.)"""
        h = SQUARE / 2 * F.MM * self.paper
        return self.bare[:, None] | (self.squares - h > low), self.bare[:, None] | (self.squares + h < high)


def whole(game: str = "connect5") -> F.Grid:
    """All of the grid, on the sheet as it came out of the printer, and as it lies if somebody has kept that."""
    return F.Grid(game) if printed() == 1.0 else PartGrid(WHOLE, game, printed(), lying())


def lying() -> tuple:
    """How the sheet lies under the grid (``PartGrid``), by its corner marks as the arms' cameras saw them beside it (``place.marks_seen``). Not kept: right under it."""
    seen = marks_seen()
    if len(seen) < 2:
        return 0.0, 0.0, 0.0
    a, b = np.array([MARKS[k] for k in seen]) * printed() * F.MM, np.array([*seen.values()], float) * F.MM
    (x, y), (u, v) = (a - a.mean(0)).T, (b - b.mean(0)).T
    turn = math.atan2((x * v - y * u).sum(), (x * u + y * v).sum())
    return *(b.mean(0) - a.mean(0) @ _turned(turn)).tolist(), turn


def apart(a: tuple, b: tuple) -> float:
    """How far (mm) a pocket is on the sheet at most from where it is for somebody who takes the sheet to lie as ``b`` when it lies as ``a``."""
    at = np.array([*B.POCKETS.values()])
    return float(np.linalg.norm(at @ _turned(a[2]) + np.array(a[:2]) / F.MM - at @ _turned(b[2]) - np.array(b[:2]) / F.MM, axis=1).max())


def _turned(a: float) -> np.ndarray:
    """What turns rows of places (x, y) to the left by ``a`` (rad)."""
    return np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])


def inside(rgb, grid: F.Grid, found: F.Found, hidden=None) -> dict:
    """As ``boardfind.inside``, and two pockets it gets wrong. Where a cube's top would be, coloured plastic can show behind an empty one, and then it can't tell: but who
    sees all of a pocket's grey floor sees no cube in it. And a white thing in a pocket isn't its floor, which is half as bright as the plastic around: nobody can tell
    what that is (the white cube of 2 January 2027 passed for an empty pocket)."""
    out = F.inside(rgb, grid, found, hidden)
    g, strong, size = F._gray(rgb), F._strong(rgb), (np.shape(rgb)[1], np.shape(rgb)[0])
    low, high, _, _ = grid.seen(found.T[:3, 3])
    at, inner = lambda pts: F.project(found.T, F.focal(found.fov, size[1]), pts, size, np.asarray(found.lens) * size[1] / found.size[1]), np.linspace(0.1, 0.9, 9)          # noqa: E731
    c, r = np.clip(at(grid.ribs)[0].astype(int), 0, np.array(size) - 1).T
    white, plain = g[r, c], strong[r, c] < F.COLOUR
    light = float(np.median(white[plain])) if plain.any() else 255.0                          # how bright the white plastic is
    for k, p in enumerate(grid.names):
        if not out[p]:
            uv, z = at(np.array([[*(low[k] + (high[k] - low[k]) * (x, y)), 0.0] for x in inner for y in inner]))
            ok = (z > 0.05) & (uv > 2).all(1) & (uv < np.array(size) - 3).all(1) & (True if hidden is None else ~hidden(uv, size))
            c, r = uv[ok].astype(int).T
            if out[p] is None:
                if ok.all() and (strong[r, c] < TINT).mean() > 0.95 and (g[r, c] < 0.8 * light).mean() > 0.95:
                    out[p] = ""
            elif ok.any():
                near = plain & (np.linalg.norm(grid.ribs[:, :2] - grid.at[k], axis=1) < 0.6 * B.PITCH * F.MM)
                if np.median(g[r, c]) > WHITE * max(light, float(np.median(white[near])) if near.any() else 0.0):
                    out[p] = None
    return out


def unlidded(grid: F.Grid) -> F.Grid:
    """The same pieces on the same sheet, all their pockets open."""
    return PartGrid(grid.parts, "connect5", grid.paper, grid.lies) if isinstance(grid, PartGrid) else F.Grid("connect5")


def lidded(rgb, grid: F.Grid, found: F.Found, hidden=None) -> bool:
    """Are Meeting point's nine lids in? What their pockets show tells it: a lid is as white as the plastic around it, and without one there's the grey floor, or a
    cube. Which grid fits better doesn't tell: the one with its lids is the same with nine pockets less to go wrong (on 2 Jan 2027 it fitted better, without any lid)."""
    nine = inside(rgb, unlidded(grid), found, hidden)
    return sum(nine[p] is not None for p in B.LIDS) < 3


def _close(seen, size, hidden) -> float:
    """How well a set of pieces fits: the edges it meets, each for as much as it's near, less those on plain white or plain grey. Their number alone isn't
    enough: in a hard shadow a pocket's walls are as grey as the paper, and plastic looks like bare paper seen from 2 to 4 cm further."""
    see = seen["inside"] & seen["first"]
    if hidden is not None:
        see &= ~hidden(seen["uv"], size)
    far = max(1.5, 2.5 * size[1] / 1080)                                # px: where ``_fit`` stops to call it met
    return float(np.where(seen["met"] & see, 1 - (seen["r"] / far) ** 2, 0.0).sum()) - 5.0 * float((seen["wrong"] & see).sum())


# ---- plastic in a cube's colour ----------------------------------------------------------------------------------------
def outline(found: F.Found, size: tuple, at, more: float, low: float = 0.0) -> list:
    """[(column, row)]: the outline of a cube that stands at ``at`` (mm), ``more`` mm bigger all around, from ``low`` mm over the table up."""
    from scipy.spatial import ConvexHull

    h = B.CUBE / 2 + more
    uv = np.array(_flat(found, size, [(at[0] + i * h, at[1] + j * h) for i in (-1, 1) for j in (-1, 1)], low) +
                  _flat(found, size, [(at[0] + i * h, at[1] + j * h) for i in (-1, 1) for j in (-1, 1)], B.CUBE + more))
    return [tuple(q) for q in uv[ConvexHull(uv).vertices]]


def _flat(found: F.Found, size: tuple, corners, z: float) -> list:
    """[(column, row)] of places (mm) on the board, ``z`` mm over the table."""
    pts = np.array([[x, y, z] for x, y in corners]) / 1000
    return [tuple(q) for q in F.project(found.T, F.focal(found.fov, size[1]), pts, size, np.asarray(found.lens) * size[1] / found.size[1])[0]]


def mouth(found: F.Found, size: tuple, pocket: str, more: float = 0.0) -> list:
    """[(column, row)]: a pocket's mouth in the plastic's flat top, ``more`` mm bigger all around."""
    (x, y), h = B.POCKETS[pocket], B.POCKET_MOUTH / 2 + more
    return _flat(found, size, [(x + i * h, y + j * h) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], B.GRID_HIGH)


def standing(found: F.Found, size: tuple, pockets) -> np.ndarray:
    """Where in the photo a cube in one of these pockets is, and its colour around it."""
    from PIL import Image, ImageDraw

    im = Image.new("1", size)
    for p in pockets:
        ImageDraw.Draw(im).polygon(outline(found, size, B.POCKETS[p], AROUND), fill=1)
    return np.asarray(im)


def in_colour(found: F.Found, hue, free, parts: str = WHOLE) -> tuple:
    """({1 orange, 2 blue: where in the photo plastic of that colour is}, the pieces it's on). With its walls, its tabs, and ``TOP`` mm more.
    ``hue``: ``boardfind.colours``; ``free``: f([(column, row)]) -> where neither a standing cube nor the hand hides it; ``parts``: the pieces it's looked for on."""
    from PIL import Image, ImageDraw

    size, h, high = (hue.shape[1], hue.shape[0]), B.PITCH / 2, B.GRID_HIGH
    im, out, arm, like = Image.new("L", size), B.GRID["outline"]["out"] + TOP, B.GRID["outline"]["arm"] + TOP, {}
    draw = ImageDraw.Draw(im)

    def paint(n: int, p: str, x0: float, y0: float, x1: float, y1: float):
        c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for _ in range(WHOLE.index(p) % 4):
            c = [(y, -x) for x, y in c]                              # the next piece is this one turned clockwise
        for z in (0, high):
            draw.polygon(_flat(found, size, c, z), fill=n)

    for n, p in enumerate(WHOLE, 1):
        for box in () if p not in parts else ((-h, -h, h, h),) if p == MIDDLE else ((-out, h, h, arm), (-arm, h, h, out)):
            paint(n, p, *box)
    holes = []
    for half, z in ((B.POCKET_MOUTH / 2 - TOP, high), (B.POCKET_LOW / 2 - TOP / 2, 0)):                              # what's seen of the paper in a pocket
        holes.append(Image.new("1", size))
        for x, y in B.POCKETS.values():
            ImageDraw.Draw(holes[-1]).polygon(_flat(found, size, [(x + i * half, y + j * half) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], z), fill=1)
    piece = np.asarray(im)
    along, across = (v.ravel() for v in np.meshgrid(np.linspace(-STRETCH[0], STRETCH[0], 25), np.linspace(-STRETCH[1], STRETCH[1], 5)))
    for a in (-120, -60, 0, 60, 120):                                # the ribs, from one corner between pockets to the next, both ways
        for b in (-150, -90, -30, 30, 90, 150):
            for xy in (np.c_[a + along, b + across], np.c_[b + across, a + along]):
                uv = np.array(_flat(found, size, xy, high)).astype(int)
                uv = uv[((uv >= 0) & (uv < size)).all(1)]
                uv = uv[(piece[uv[:, 1], uv[:, 0]] > 0) & free(uv)]
                if len(uv) > 0.6 * along.size:
                    on = np.bincount(piece[uv[:, 1], uv[:, 0]], minlength=6) / len(uv)                                    # it reaches a little over the corners
                    for n in (1, 2):
                        if (hue[uv[:, 1], uv[:, 0]] == n).mean() > 0.95:
                            like.setdefault(n, {5}).update(k for k in range(1, 5) if on[k] > 0.2)                         # 5: the middle pocket comes with one of them
    for n in sorted({k for which in like.values() for k in which} - {5}):                                                 # the tabs of these lie in the next piece
        for t in TABS:
            paint(n, WHOLE[n - 1], -t - TAB[0] - TOP, h - TAB[1] - TOP, -t + TAB[0] + TOP, h)
    piece = np.asarray(im)
    return ({n: np.isin(piece, [*which]) & ~(np.asarray(holes[0]) & np.asarray(holes[1])) for n, which in like.items()},
            "".join(p for k, p in enumerate(PIECES, 1) if any(k in which for which in like.values())))


# ---- asked -----------------------------------------------------------------------------------------------------------
def _slid(got, grid) -> np.ndarray:
    """How much further the sheet has slid and turned under the grid than ``grid.lies`` has it, from what's left over at the squares' own edges."""
    v = got[3]
    low, high, _, _ = F.Grid.seen(grid, got[0][:3, 3])
    lo, hi = grid.sheets(low, high)
    i = (np.abs(v["out"][:, 1]) > 0.5).astype(int)                       # which way the edge looks: 0 along x, 1 along y
    own = np.where(v["out"][np.arange(len(i)), i] < 0, lo[v["pocket"], i], hi[v["pocket"], i])
    (x, y), (a, b) = v["pts"][:, :2].T, v["out"][:, :2].T
    K = (own * v["px"])[:, None] * np.c_[a, b, b * x - a * y]            # how each of these edges moves in the picture (px), per m, m and rad
    w = np.hypot(v["W"][7], v["W"][8])                                   # what each point counts
    C, loose = v["W"] @ K, np.diag(1 / np.square(SLID))
    N = (K * w[:, None]).T @ K + loose - C.T @ np.linalg.solve(v["A"], C)                                # the camera's place moves along with it
    return np.linalg.solve(N, (K * w[:, None]).T @ np.where(w > 0, v["r"], 0.0) - loose @ np.array(grid.lies))


def find(rgb, near, spread: tuple = (math.radians(7), 0.06), hidden=None, seed: int = 0, glass: F.Glass = F.BOOK, most: tuple = F.LOOSE,
         game: str = "connect5", paper: float = 1.0) -> tuple:
    """(``PartGrid``: what lies there, ``Found``: where the camera was). As ``boardfind.find``, for a grid that isn't whole. Raises ``NotFound``."""
    g, strong = F._gray(rgb), F._strong(rgb)
    size = (g.shape[1], g.shape[0])
    k = max(1, round(size[1] / 360))
    maps = [(F._box(F._white_or_grey(g, strong, small * k), soft) if soft else F._white_or_grey(g, strong, small * k), small * k) for small, soft in ((4, 2), (2, 1), (1, 0))]
    rng, f, lens = np.random.default_rng(seed), F.focal(glass.fov, size[1]), np.asarray(glass.lens) * size[1] / 1080
    lies, grids, near = (0.0, 0.0, 0.0), {}, np.asarray(near, float)
    T, _ = F._cloud(maps, near, f, size, PartGrid("", game, paper), spread, rng)
    others = near, *F.turned(T[None], rng.normal(size=(LESS, 6)) * np.r_[[0.02] * 3, [0.012] * 3])

    # ``best``, here: (how well it fits, what was fitted, the pieces)
    def better(best, S, sets, start=None):
        """The best of these sets from there, or what was better already."""
        f0, lens0 = (f, lens) if start is None else start
        for s in sets:
            if s not in grids:
                grids[s] = PartGrid(s, game, paper, lies)
            got = F._fit(g, strong, S, f0, size, grids[s], lens=lens0, glass=glass)
            if got is not None and (best is None or _close(got[3], size, hidden) > best[0]):
                best = _close(got[3], size, hidden), got, s
        return best

    def fits(best) -> bool:
        return best is not None and F._share(best[1][3], size, hidden) >= F.MET and best[0] > 0

    def one_more_or_less(best, sure):
        for _ in range(3):
            was = best[2]
            best = better(best, best[1][0], ["".join(p for p in WHOLE if (p in was) != (p == q)) for q in WHOLE if q not in sure], best[1][1:3])
            if best[2] == was:
                break
        return best

    def fuller(best):
        """With each piece that fits nearly as well: one that isn't there makes the fit much worse. Where it hardly does, its edges are only hard to see, in a cube's colour or a shadow."""
        top = best[0]
        while len(best[2].replace(MIDDLE, "")) < len(PIECES):
            more = None
            for p in PIECES:
                if p not in best[2]:
                    sets = ["".join(q for q in WHOLE if q in best[2].replace(MIDDLE, "") + p + m) for m in (MIDDLE, "")]
                    more = better(more, best[1][0], sets, best[1][1:3])
            if more is None or more[0] < NEARLY * top:
                break
            best, top = more, max(top, more[0])
        return best

    def slid(best, sure):
        """The same, with the sheet as it really lies under the grid. With that, a piece more or less may fit better."""
        nonlocal lies, grids
        for again in range(2):
            lo, hi = grids[best[2]].sheets(*F.Grid.seen(grids[best[2]], best[1][0][:3, 3])[:2])
            if (lo | hi).all() or not (lo | hi).any():                   # nothing but paper, or no edge of it to be seen
                return best
            for at in itertools.product((0, -1, 1), (0, -1, 1), (0, -1, 1)) if not again else ():                     # edges 2 mm off are left out as wrong ones: so from several
                grid = PartGrid(best[2], game, paper, np.array(at) * TRIED)
                got = F._fit(g, strong, best[1][0], best[1][1], size, grid, (8, 5, 4, 3, 3), best[1][2], glass=glass)
                if got is not None and _close(got[3], size, hidden) > best[0]:
                    best, lies, grids = (_close(got[3], size, hidden), got, best[2]), grid.lies, {best[2]: grid}
            for _ in range(8):
                more = _slid(best[1], grids[best[2]])
                grid = PartGrid(best[2], game, paper, np.add(grids[best[2]].lies, more))
                got = F._fit(g, strong, best[1][0], best[1][1], size, grid, (8, 5, 4, 3, 3), best[1][2], glass=glass)
                if got is None or _close(got[3], size, hidden) < best[0] - 5:
                    break
                best, lies, grids = (_close(got[3], size, hidden), got, best[2]), grid.lies, {best[2]: grid}
                if np.abs(more[:2]).max() < 1e-4 and abs(more[2]) < 5e-4:
                    break
            was, best = best[2], one_more_or_less(best, sure)
            if best[2] == was:
                break
        return best

    def search(sure: str = "", near_it=None):
        """The best of all sets that have these pieces. ``near_it``: one that fits without them."""
        sets = [s for s in SETS if set(sure) <= set(s)]
        best = better(None, T, sets)
        if near_it is not None:
            best = better(best, near_it[1][0], sets, near_it[1][1:3])
        for S in () if fits(best) else others:
            best = better(best, S, (sure, *(s for s in ("AB", "CD") if not sure)) if best is None else {best[2], sure})
            if fits(best):
                break
        if best is None:
            return None
        S, s, step = best[1][0], best[2], B.PITCH * F.MM
        for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):         # one square further looks nearly the same
            there = S.copy()
            there[:2, 3] += x * step, y * step
            best = better(best, there, (s,))
        return fuller(slid(fuller(one_more_or_less(best, sure)), sure))

    def told(best) -> tuple:
        grid = grids[best[2]]
        return grid, F._judge(*F._settled(g, strong, best[1], size, grid, hidden, glass), grid, size, hidden, glass, most)

    best = search()
    if best is None:
        raise F.NotFound("the grid isn't in the picture, nor the paper's grey squares")
    grid, found = told(best)
    cubes = standing(found, size, [p for p, c in inside(rgb, grid, found, hidden).items() if c])
    _, sure = in_colour(found, F.colours(rgb), lambda uv: ~cubes[uv[:, 1], uv[:, 0]] & (True if hidden is None else ~hidden(uv, size)))
    if set(sure) - set(best[2]):                                        # coloured plastic where it looks like bare paper
        again = search(sure, best)
        if again is not None and again[0] > NEARLY * best[0]:
            with contextlib.suppress(F.NotFound):
                grid, found = told(again)
    return grid, found


def in_words(parts: str) -> str:
    there = [PIECES[p] for p in PIECES if p in parts]
    if len(there) == 4:
        return "the whole grid is there"
    if not there:
        return "no piece of the grid is there, the board is bare paper"
    return f"the grid's piece{'s' * (len(there) > 1)} between {' and between '.join(there)} {'are' if len(there) > 1 else 'is'} there; the rest of the board is bare paper"
