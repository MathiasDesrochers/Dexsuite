"""The printed grid found in one picture, and from it where the camera was; then what stands in each pocket. numpy only.

    grid = Grid()                       # Grid("meeting"): with that game's lids in
    f = find(rgb, grid, near=T)         # near: about where the camera should be. Raises NotFound if the grid can't be read well enough
    f.T, f.fov, f.within                # the camera on the table (x right, y up, looking along -z), its field of view, how wrong it can be
    inside(rgb, grid, f)                # {pocket: "orange", "blue", "", or None: can't be told}

Under each pocket lies a grey square, in white plastic. What a camera sees of an empty one is known exactly: a rectangle on the paper, cut by
the pocket's near walls. A camera place is right when the edges of all those rectangles, drawn from there, fall on edges of the picture that
go from grey to white. It's looked for in three steps: a cloud of places around the expected one, on a small blurred picture, that closes in
on the best; then the edges are followed point by point, and the place is the one that fits them all best (the grid one pocket further looks
nearly the same: that's tried too); then it's judged: how many points were met, how far off they are, where there's plain white or plain grey
instead of an edge, and what that leaves open. A pocket with a cube in it shows colour: its points say nothing and don't count. At least 16 of
the 45 pockets are always empty. Colours are told by the photo's own white (``white``), whatever the lamp's.

The camera's zoom isn't taken for granted (Intel gives it to a degree or so, and one percent is 9 mm at this distance), nor that its lens
sits in front of the picture's very middle: both are found with the place, held near the camera's own numbers, else near the book's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from fourarms import board as B

FOV = 42.0                        # deg: the book's, the picture's height
ZOOM_OFF = 0.012                  # how far from the book the zoom usually is (one sigma)
LENS_OFF = 6.0                    # px at 1080 rows: how far from the picture's middle the lens's is, each way (one sigma)
ALONG = (-0.011, -0.0055, 0.0, 0.0055, 0.011)             # m from the middle of an edge: where it's looked at
ONE_EDGE = 0.0006                 # m: two edges nearer to each other than that are seen as one
TOGETHER = 2.5                    # px: nearer than that they run into each other in the picture, and are looked for together
EDGE = 0.10                       # from grey to white, in shares of the white: less is no edge
DARK = 0.6, 0.3                   # its white, in shares of the usual: darker is the rim of something dark, an arm's. While it's looked for, and once it's there: a hard shadow's is half as bright
COLOUR = 0.30                     # a colour stronger than that is a cube, not plastic or paper
AGAIN = 8                         # so many more places it's begun from when the first two don't fit
MET = 0.60                        # the share of the points that can be seen, and have no cube, that must be met
LEAST = 90, 8                     # so many points, in so many pockets, must be met to say anything
PLAIN = 0.12                      # more than this share of them on plain white or plain grey: the grid isn't where it's said to be
PARTS = 0.0004, 0.05              # m, deg: how far off each quarter of the printed grid lies, put together by hand (one sigma, each way)
BEST = 0.035, 1.5                 # m, deg: it says it can't rather than give a place that may be more wrong than that
LOOSE = 0.080, 4.0                # the same where something else says how high the camera is: straight down, a picture can't tell height from zoom
PIXEL = 0.35                      # px: an edge is never trusted better than that (lens, plastic that isn't quite flat)
MM = 1e-3


@dataclass(frozen=True)
class Glass:
    """A camera's own numbers: how wide it sees up and down (deg), how far its lens is from the picture's middle (px at 1080 rows), and how well both
    are known (one sigma; the zoom's as a share). Without more: the book's. ``camfind.glass`` reads the ones the factory wrote in it."""

    fov: float = FOV
    lens: tuple = (0.0, 0.0)
    zoom_off: float = ZOOM_OFF
    lens_off: float = LENS_OFF


BOOK = Glass()


class NotFound(RuntimeError):
    """The grid can't be read well enough in this picture: what's wrong, in words."""


@dataclass
class Found:
    """What a picture says. ``T`` (4, 4), ``fov`` (deg), ``lens`` (px from the picture's middle): the camera. ``within``: (m, deg) it's surely
    within (2 sigma). ``met``: the share of the points met; ``off_px``: how far from the edges they lie."""

    T: np.ndarray
    fov: float
    within: tuple
    met: float
    off_px: float
    size: tuple
    lens: tuple = (0.0, 0.0)
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))

    def pixels(self, pts) -> np.ndarray:
        """(column, row) of points of the table (m) in its picture."""
        return project(self.T, focal(self.fov, self.size[1]), np.asarray(pts, float), self.size, self.lens)[0]


# ---- what to look for ------------------------------------------------------------------------------------------------
class Grid:
    """The 45 pockets, less those with a lid in them."""

    def __init__(self, game: str = "connect5"):
        lids = B.LIDS if game == "meeting" else ()
        self.game, self.names = game, [p for p in B.POCKETS if p not in lids]
        self.at = np.array([B.POCKETS[p] for p in self.names]) * MM
        n = B.PITCH / 2
        ribs = {(round(x + a, 1), round(y + b, 1)) for x, y in B.POCKETS.values() for a, b in ((n, 0), (-n, 0), (0, n), (0, -n))}
        self.ribs = np.array([(x * MM, y * MM, B.GRID_HIGH * MM) for x, y in ribs if max(abs(x), abs(y)) < B.GRID["outline"]["out"] - 2])
        self.middles = np.array([[*(c + (a, b)), 0.0] for c in self.at for a in (-.008, .008) for b in (-.008, .008)])
        r, a = B.GRID["outline"]["out"] * MM, B.GRID["outline"]["arm"] * MM
        self.corners = np.array([[x, y, B.GRID_HIGH * MM] for x, y in ((-a, -r), (a, -r), (r, -a), (r, a), (a, r), (-a, r), (-r, a), (-r, -a))])

    def seen(self, eye) -> tuple:
        """What an eye at ``eye`` (m) sees of each pocket, laid flat on the paper: (low corner of its grey floor (n, 2), its high corner (n, 2), the
        same two of its mouth)."""
        low, high = [], []
        for z, h in ((0.0, B.POCKET_LOW / 2), (B.GRID["pocket"]["wall"], B.POCKET_LOW / 2), (B.GRID_HIGH, B.POCKET_MOUTH / 2)):
            k = eye[2] / (eye[2] - z * MM)
            low.append(eye[:2] + (self.at - h * MM - eye[:2]) * k)
            high.append(eye[:2] + (self.at + h * MM - eye[:2]) * k)
        low, high = np.array(low), np.array(high)
        return low.max(0), high.min(0), low[2], high[2]

    def points(self, eye) -> tuple:
        """Points on the edges of what's seen of each pocket: (where (n, 3), the way out of the grey (n, 3), its pocket's number, how far the next
        edge is (m), whether it's the first edge, where the grey ends). A near wall hides its own foot: there the grey ends at the white top, one
        sharp edge. A far wall shows, in the shade: the grey ends at its foot and the white begins at its rim, two edges a few pixels apart."""
        low, high, mouth, rim = self.seen(np.asarray(eye, float))
        mid, s = (low + high) / 2, np.array(ALONG)
        n, m = len(low), len(s)
        out = []
        for first, lo, hi in ((True, low, high), (False, mouth, rim)):
            for i, x, other, d in ((0, lo, mouth if first else low, (-1, 0)), (0, hi, rim if first else high, (1, 0)),
                                   (1, lo, mouth if first else low, (0, -1)), (1, hi, rim if first else high, (0, 1))):
                p = np.zeros((n, m, 3))
                p[:, :, i] = x[:, None, i]
                p[:, :, 1 - i] = mid[:, None, 1 - i] + s
                gap = np.abs(x[:, i] - other[:, i])
                keep = np.ones(n, bool) if first else gap > ONE_EDGE
                gap = np.where(gap > ONE_EDGE, gap, 1.0)
                out.append((p[keep].reshape(-1, 3), np.tile([*d, 0.0], (keep.sum() * m, 1)), np.repeat(np.arange(n)[keep], m), np.repeat(gap[keep], m), np.full(keep.sum() * m, first)))
        return tuple(np.concatenate(v) for v in zip(*out))


# ---- the picture -----------------------------------------------------------------------------------------------------
def _gray(rgb) -> np.ndarray:
    return np.asarray(rgb, np.float32) @ np.array([0.30, 0.59, 0.11], np.float32)


def white(rgb) -> np.ndarray:
    """(3,): what a photo's red, green and blue have to be multiplied by for its white to be white. A lamp's colour, or a camera held at another lamp's,
    else makes white plastic pass for something coloured: with the numbers they're held at first, the lab's see it 1.5 times as red as green (1 Jan 2027).
    The white is what's brightest in its weakest colour, around the picture's middle: no cube is, and no wood."""
    h, w = rgb.shape[:2]
    k = max(1, h // 180)
    mid = np.asarray(rgb[h // 8:h - h // 8:k, w // 5:w - w // 5:k], np.float32).reshape(-1, 3)
    weakest = mid.min(1)
    c = np.median(mid[weakest >= np.percentile(weakest, 92)], 0)
    return np.clip(c.mean() / np.maximum(c, 1), 0.5, 2.0).astype(np.float32)


def _strong(rgb) -> np.ndarray:
    """How strong each pixel's colour is, 0 to 1; nothing for what's nearly black."""
    a = np.asarray(rgb, np.float32) * white(rgb)
    top = a.max(2)
    return np.where(top > 45, (top - a.min(2)) / np.maximum(top, 1), 0.0).astype(np.float32)


def _box(a, r: int) -> np.ndarray:
    """The mean over (2r+1) x (2r+1) pixels."""
    for ax in (0, 1):
        p = np.pad(a, [(r + 1, r) if i == ax else (0, 0) for i in (0, 1)], mode="edge").cumsum(ax, dtype=np.float64)
        n = a.shape[ax]
        a = ((np.take(p, np.arange(2 * r + 1, 2 * r + 1 + n), ax) - np.take(p, np.arange(n), ax)) / (2 * r + 1)).astype(np.float32)
    return a


def _smaller(a, k: int) -> np.ndarray:
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3))


def _most(a, r: int) -> np.ndarray:
    """The brightest within ``r`` pixels, each way."""
    for ax in (0, 1):
        done = 0
        while done < r:
            s = min(r - done, max(1, done))
            p = np.pad(a, [(s, s) if i == ax else (0, 0) for i in (0, 1)], mode="edge")
            n = a.shape[ax]
            a = np.maximum(a, np.maximum(np.take(p, np.arange(n), ax), np.take(p, np.arange(2 * s, 2 * s + n), ax)))
            done += s
    return a


def _white_or_grey(g, strong, k: int) -> np.ndarray:
    """The picture ``k`` times smaller: 1 where it's as white as the whitest around, -1 where it's grey, 0 where it's coloured or nearly black."""
    a, c = _smaller(g, k), _smaller(strong, k)
    t = a / np.maximum(_box(_most(np.where(c < COLOUR, a, 0), max(2, round(0.07 * a.shape[0]))), 2), 20)
    return np.where((c > COLOUR) | (t < 0.28), 0.0, np.clip((t - 0.78) / 0.13, -1, 1)).astype(np.float32)


# ---- the camera ------------------------------------------------------------------------------------------------------
def project(T, f, pts, size, lens=(0.0, 0.0)):
    """(column, row), depth; ``T`` (..., 4, 4), ``f`` (...)."""
    c = np.einsum("...mi,...ij->...mj", pts - T[..., None, :3, 3], T[..., :3, :3])
    z = np.maximum(-c[..., 2], 1e-3)
    f = np.asarray(f)[..., None]
    return np.stack([size[0] / 2 + lens[0] + f * c[..., 0] / z, size[1] / 2 + lens[1] - f * c[..., 1] / z], -1), -c[..., 2]


def turned(T, d):
    """``T`` moved by ``d`` (..., 6): (turn (rad), move (m)) in the camera's own axes."""
    w, v = d[..., :3], d[..., 3:]
    a = np.linalg.norm(w, axis=-1)[..., None, None]
    k = w / np.maximum(a[..., 0], 1e-12)
    K = np.zeros((*k.shape[:-1], 3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 2], k[..., 1], k[..., 2], -k[..., 0], -k[..., 1], k[..., 0]
    R = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
    out = np.zeros((*d.shape[:-1], 4, 4))
    out[..., :3, :3], out[..., :3, 3], out[..., 3, 3] = T[..., :3, :3] @ R, T[..., :3, 3] + np.einsum("...ij,...j->...i", T[..., :3, :3], v), 1
    return out


def focal(fov: float, high: int) -> float:
    return high / 2 / math.tan(math.radians(fov / 2))


def fov_of(f: float, high: int) -> float:
    return 2 * math.degrees(math.atan(high / 2 / f))


def _cloud(maps, T0, f, size, grid, spread, rng, first=None, n=5000):
    """The best place of a cloud that closes in. ``maps``: [(where the picture is white or grey, how much smaller it is)], coarse to fine.
    ``spread``: (rad, m) of the first cloud; ``first``: places to begin with instead."""
    top, score = T0[None], None
    rounds = [(0, 1.0), (0, 0.6), (0, 0.36), (1, 0.2), (1, 0.12), (1, 0.07), (2, 0.04), (2, 0.02)]
    for k, (level, s) in enumerate(rounds):
        img, small = maps[level]
        if k == 0 and first is not None:
            Ts = first
        else:
            d = rng.normal(size=(n if k < 3 else n // 2, 6)) * np.r_[[spread[0] * s] * 3, [spread[1] * s] * 3]
            d[:len(top)] = 0
            Ts = turned(top[np.arange(len(d)) % len(top)], d)
        score = np.empty(len(Ts))
        for i in range(0, len(Ts), 1000):
            v = []
            for pts in (grid.middles, grid.ribs):
                uv, z = project(Ts[i:i + 1000], np.full(len(Ts[i:i + 1000]), f), pts, size)
                c, r = np.floor(uv[..., 0] / small).astype(int), np.floor(uv[..., 1] / small).astype(int)
                ok = (z > 0.05) & (c >= 0) & (c < img.shape[1]) & (r >= 0) & (r < img.shape[0])
                v.append(np.where(ok, img[np.clip(r, 0, img.shape[0] - 1), np.clip(c, 0, img.shape[1] - 1)], 0.0).mean(-1))
            score[i:i + 1000] = v[1] - v[0]
        top = Ts[np.argsort(-score)[: (60, 40, 30, 20, 12, 8, 4, 1)[k]]]
    return top[0], float(score.max())


def _at(a, x, y):
    h, w = a.shape
    i, j = np.clip(y, 0, h - 2).astype(int), np.clip(x, 0, w - 2).astype(int)
    u, v = np.clip(y, 0, h - 2) - i, np.clip(x, 0, w - 2) - j
    return (a[i, j] * (1 - u) + a[i + 1, j] * u) * (1 - v) + (a[i, j + 1] * (1 - u) + a[i + 1, j + 1] * u) * v


def _across(g, strong, uv, n, reach: float, one: float, near=None, pair=None):
    """Along ``n`` (out of the grey), around ``uv`` (px): how far the edge from grey to white lies, how strong it is, whether there's colour on
    one side of it, and whether all of it is plain white or plain grey. ``one``: the size of a pixel of 1080 rows. Out of the picture: nan.
    ``near``: (px, each) the edge is no farther than that: one that doesn't peak in there is none. ``pair``: (px, each) a second edge lies that
    much farther out: the two are looked for together, so that one isn't taken for the other."""
    step = 0.5
    more = 0.0 if pair is None else float(np.ceil(pair.max(initial=0.0)))
    side = max(3, int(round((4.0 if near is None else 1.5) * one / step)))       # samples on each side of an edge that are compared
    s = np.arange(-reach - side * step - 1, reach + more + side * step + 1 + 1e-6, step)
    x, y = uv[:, None, 0] + s * n[:, None, 0] - 0.5, uv[:, None, 1] + s * n[:, None, 1] - 0.5
    h, w = g.shape
    ok = ((x >= 1) & (x < w - 2) & (y >= 1) & (y < h - 2)).all(1)
    p = _at(g, x, y)
    c = np.cumsum(np.pad(p, ((0, 0), (1, 0))), axis=1)
    k = np.arange(side, len(s) - side)
    mean = lambda lo, hi: (c[:, hi] - c[:, lo]) / (hi - lo)[None]                                          # noqa: E731
    within, out = mean(k - side, k), mean(k + 1, k + 1 + side)
    e = (out - within) / (out + 8.0)
    if more:
        j = np.minimum(np.arange(len(k))[None] + np.round(pair / step).astype(int)[:, None], len(k) - 1)
        e, out = (e + np.take_along_axis(e, j, 1)) / 2, np.take_along_axis(out, j, 1)
    e = np.where(np.abs(s[k])[None] <= (reach if near is None else np.minimum(near, reach)[:, None]), e, -1)
    row, m = np.arange(len(p)), e.argmax(1)
    m1 = np.clip(m, 1, e.shape[1] - 2)
    y0, y1, y2 = e[row, m1 - 1], e[row, m1], e[row, m1 + 1]
    bend = y0 - 2 * y1 + y2
    d = np.where((bend < -1e-9) & (m == m1) & (y0 > -1) & (y2 > -1), 0.5 * (y0 - y2) / np.where(bend < -1e-9, bend, -1), 0.0)
    far = s[k][m] + np.clip(d, -1, 1) * step
    if near is not None:
        ok = ok & ~((near < reach) & ((y0 <= -1) | (y2 <= -1)))
    hue = np.zeros(len(p))
    for side_ in (-2.5 * one, 2.5 * one):
        q = uv + (far + side_)[:, None] * n - 0.5
        hue = np.maximum(hue, _at(strong, q[:, 0], q[:, 1]))
    plain = (p.max(1) - p.min(1) < EDGE * (p.max(1) + 8)) & (_at(strong, uv[:, 0] - 0.5, uv[:, 1] - 0.5) < COLOUR)
    return np.where(ok, far, np.nan), np.where(ok, e[row, m], -1), hue > COLOUR, ok & plain, np.where(ok, out[row, m], 0), p.mean(1)


def _fit(g, strong, T, f, size, grid, reaches=(14, 9, 6, 4, 3, 3, 3), lens=(0.0, 0.0), same: bool = False, glass: Glass = BOOK):
    """The place that fits the edges best, from one that's near: (T, f, lens, what's needed to judge it). None: no grid there.
    ``same``: the zoom and the lens are known already, only the place is looked for."""
    f0, lens, seen, one = focal(glass.fov, size[1]), np.asarray(lens, float), None, size[1] / 1080
    lens0 = np.asarray(glass.lens) * one
    for reach in reaches:
        if T[2, 3] < 0.1:
            return None
        pts, out, pocket, gap, first = grid.points(T[:3, 3])
        fine = reach <= 4                                                # near enough to tell a far wall's two edges apart
        two = gap < 1.0
        if not fine:                                                     # looked for together
            pts, out, pocket, gap, first, two = (v[first] for v in (pts, out, pocket, gap, first, two))
        uv, z = project(T, f, pts, size, lens)
        n = project(T, f, pts + 0.002 * out, size, lens)[0] - uv
        long = np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        n /= long
        wide = gap * long[:, 0] / 0.002                                  # px to the next edge
        if fine:
            close = two & (wide < TOGETHER)                              # from straight over it a wall shows two pixels of itself: its foot says it for both
            pts, out, pocket, first, uv, z, n, long, wide, two, close = (v[first | ~close] for v in (pts, out, pocket, first, uv, z, n, long, wide, two, close))
            trust = np.where(two & first & ~close, 0.05, 1.0)            # a far wall's foot: in its own shade
        else:
            close, trust = two, np.ones(len(pts))
        inside = (z > 0.05) & (uv[:, 0] > 4) & (uv[:, 0] < size[0] - 4) & (uv[:, 1] > 4) & (uv[:, 1] < size[1] - 4)
        if inside.sum() < 40:
            return None
        d, e, hue, plain, white, level = (np.full(len(pts), v) for v in (np.nan, -1.0, True, False, 0.0, 0.0))
        d[inside], e[inside], hue[inside], plain[inside], white[inside], level[inside] = _across(
            g, strong, uv[inside], n[inside], reach, one, np.where(close, np.inf, 0.5 * wide)[inside] if fine else None, np.where(close, wide, 0.0)[inside])
        ok = inside & (e > np.where(first, EDGE, EDGE / 3)) & ~hue & np.isfinite(d)
        if ok.sum() < 40:
            return None
        light = float(np.median(white[ok]))
        ok &= white > DARK[int(fine)] * light                            # the rim of something dark, an arm's, isn't the grid
        J = np.empty((len(pts), 9))                                      # how each point moves across its edge, per turn, move, zoom and lens
        for i in range(6):
            v = np.zeros(6)
            v[i] = 1e-5
            J[:, i] = ((project(turned(T, v), f, pts, size, lens)[0] - uv) * n).sum(1) / 1e-5
        J[:, 6] = ((project(T, f * 1.0001, pts, size, lens)[0] - uv) * n).sum(1) / 1e-4
        J[:, 7:] = n
        x, known, book = np.zeros(9), np.zeros(9), np.zeros(9)
        known[6], known[7:] = 1 / glass.zoom_off ** 2, 1 / (glass.lens_off * one) ** 2
        book[6], book[7:] = f0 / f - 1, lens0 - lens
        if same:
            known[6:], book[6:] = 1e12, 0.0
        D, use = np.where(np.isfinite(d), d, 0), np.isfinite(d)[:, None]
        for _ in range(12):                                              # those far from what the others say count less and less
            r = d - J @ x
            s = max(PIXEL, 1.48 * float(np.median(np.abs(r[ok] - np.median(r[ok])))))
            c = max(1.2, 3.5 * s)
            w = np.where(ok & (np.abs(r) < c), (1 - np.minimum(1, (r / c) ** 2)) ** 2, 0.0) * trust
            A = (J * (w / s ** 2)[:, None]).T @ np.where(use, J, 0) + np.diag(known)
            if (w > 0).sum() < 30 or np.linalg.cond(A[:6, :6]) > 1e13:
                return None
            x = np.linalg.solve(A, (J * (w / s ** 2)[:, None]).T @ D + known * book)
        T, f, lens = turned(T, x[:6]), f * (1 + x[6]), lens + x[7:]
        r = d - J @ x
        met = ok & (np.abs(r) < max(1.5, 2.5 * one))
        # wrong: no edge within reach, and all of it as white as the plastic or as grey as the paper
        seen = dict(pts=pts, out=out, pocket=pocket, first=first, uv=uv, inside=inside, met=met, wrong=plain & ~met & (level > 0.4 * light), cube=hue & inside, r=r, A=A,
                    W=(J * (w / s ** 2)[:, None]).T, px=long[:, 0] / 0.002)
    return T, f, lens, seen


def _judge(T, f, lens, seen, grid, size, hidden, glass: Glass = BOOK, most: tuple = BEST) -> Found:
    met, wrong, pts, out = seen["met"], seen["wrong"], seen["pts"], seen["out"]
    see = seen["inside"] & ~seen["cube"] & seen["first"]
    if hidden is not None:
        see &= met | ~hidden(seen["uv"], size)
    r = seen["r"][met]
    off = float(np.sqrt(np.mean(r ** 2))) if len(r) else math.inf
    share, pockets = _share(seen, size, hidden), np.unique(seen["pocket"][met])
    if (met & see).sum() < LEAST[0] or len(pockets) < LEAST[1]:
        raise NotFound(f"too few of the grid's empty pockets can be seen ({len(pockets)})")
    if wrong[see].sum() > PLAIN * see.sum():
        raise NotFound("some of the grid's pockets aren't where they should be: is it the whole grid, with the lids this game wants?")
    if share < MET:
        raise NotFound(f"only {100 * share:.0f} % of the grid's empty pockets can be seen well")
    if np.ptp(grid.at[pockets], axis=0).min() < 2.9 * B.PITCH * MM:
        raise NotFound("too small a part of the grid can be seen")
    # Points of one edge a few px apart see the same blur and the same bend of the plastic: count them as a fifth as many
    known = np.diag(np.r_[np.zeros(6), 1 / glass.zoom_off ** 2, [1 / (glass.lens_off * size[1] / 1080) ** 2] * 2])
    C = np.linalg.inv((seen["A"] - known) / 5 + known)
    # and the parts it's printed in: what belongs to one is off together
    Q, along = np.linalg.inv(seen["A"]), np.abs(out[:, 0]) > 0.5
    for q in range(4):
        here = ((pts[:, 0] > 0) == bool(q & 1)) & ((pts[:, 1] > 0) == bool(q & 2))
        mid = pts[here, :2].mean(0)
        turn = (pts[:, 0] - mid[0]) * out[:, 1] - (pts[:, 1] - mid[1]) * out[:, 0]
        for by, how in ((here * out[:, 0] * along, PARTS[0]), (here * out[:, 1] * ~along, PARTS[0]), (here * turn, math.radians(PARTS[1]))):
            v = Q @ (seen["W"] @ (by * seen["px"])) * how
            C = C + np.outer(v, v)
    within = 2 * math.sqrt(np.trace(C[3:6, 3:6])), 2 * math.degrees(math.sqrt(np.trace(C[:3, :3])))
    if within[0] > most[0] or within[1] > most[1]:
        raise NotFound(f"the grid is seen, but not well enough: the camera could be {1000 * within[0]:.0f} mm or {within[1]:.1f} degrees off")
    return Found(T, fov_of(f, size[1]), within, share, off, size, (float(lens[0]), float(lens[1])), seen["uv"][met])


# ---- asked -----------------------------------------------------------------------------------------------------------
def find(rgb, grid: Grid, near, spread: tuple = (math.radians(7), 0.06), places=None, hidden=None, seed: int = 0, glass: Glass = BOOK,
         most: tuple = BEST) -> Found:
    """Where the camera was. ``near``: about where it should be (4, 4); ``spread``: how far from there to begin with, (rad, m); ``places``: a
    cloud of places to begin with instead (n, 4, 4). ``hidden``: f(points (px), size) -> which ones the arm's own fingers cover: they aren't
    counted as missed. ``most``: (m, deg) how wrong it may be at most. Raises ``NotFound``."""
    g, strong = _gray(rgb), _strong(rgb)
    size = (g.shape[1], g.shape[0])
    k = max(1, round(size[1] / 360))                                  # the same steps in a big picture and a small one
    maps = [(_box(_white_or_grey(g, strong, small * k), soft) if soft else _white_or_grey(g, strong, small * k), small * k) for small, soft in ((4, 2), (2, 1), (1, 0))]
    rng, f, lens = np.random.default_rng(seed), focal(glass.fov, size[1]), np.asarray(glass.lens) * size[1] / 1080
    near = np.asarray(near, float)
    T, _ = _cloud(maps, near, f, size, grid, spread, rng, None if places is None else np.asarray(places, float))
    best = None

    def tried(S):
        got = _fit(g, strong, S, f, size, grid, lens=lens, glass=glass)
        if got is None:
            return None
        got = _settled(g, strong, got, size, grid, hidden, glass)
        return _worth(got[3], size, hidden), got

    # The edges can also be caught half a pocket off, leaning to fit: from there no step leads on. So it's begun in more than one place, until one fits
    for S in (T, near, *turned(T[None], rng.normal(size=(AGAIN, 6)) * np.r_[[0.02] * 3, [0.012] * 3])):
        best = max((v for v in (best, tried(S)) if v is not None), key=lambda v: v[0], default=None)
        if best is not None and _share(best[1][3], size, hidden) >= MET and best[0] > 0:
            break
    if best is None:
        raise NotFound("the grid isn't in the picture, or its pockets can't be told from the rest")
    step, T = B.PITCH * MM, best[1][0]
    for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        S = T.copy()
        S[:2, 3] += x * step, y * step
        best = max((v for v in (best, tried(S)) if v is not None), key=lambda v: v[0])
    return _judge(*best[1], grid, size, hidden, glass, most)


def _share(seen, size, hidden) -> float:
    """The share of the points that can be seen, and have no cube, that are met."""
    see = seen["inside"] & ~seen["cube"] & seen["first"]
    if hidden is not None:
        see &= seen["met"] | ~hidden(seen["uv"], size)
    return float((seen["met"] & see).sum() / max(1, see.sum()))


def _worth(seen, size, hidden) -> float:
    """How well a place fits: the points met, less those on plain white or plain grey, which are none at the right one."""
    see = seen["inside"] & seen["first"]
    if hidden is not None:
        see &= ~hidden(seen["uv"], size)
    return float((seen["met"] & see).sum()) - 5.0 * float((seen["wrong"] & see).sum())


def _settled(g, strong, got, size, grid, hidden, glass):
    """Fitted again from where it ended, until it stays there."""
    for _ in range(4):
        again = _fit(g, strong, got[0], got[1], size, grid, (8, 5, 4, 3, 3), got[2], glass=glass)
        if again is None or _worth(again[3], size, hidden) < _worth(got[3], size, hidden) - 10:
            break
        far = np.linalg.norm(again[0][:3, 3] - got[0][:3, 3])
        got = again
        if far < 0.0003:
            break
    return got


def follow(rgb, grid: Grid, last: Found, reach: int = 40, hidden=None, glass: Glass = BOOK, most: tuple = BEST) -> Found:
    """The same, a moment later, from where it was. ``reach``: how far an edge is looked for, px at 1080 rows. Raises ``NotFound``."""
    g, strong, size = _gray(rgb), _strong(rgb), (rgb.shape[1], rgb.shape[0])
    k = size[1] / 1080
    got = _fit(g, strong, last.T, focal(last.fov, size[1]), size, grid, [max(3, reach * k), max(3, reach * k / 2), 9, 5, 3, 3], np.asarray(last.lens) * size[1] / last.size[1], glass=glass)
    if got is None:
        raise NotFound("the grid isn't where it was, or something stands in front of it")
    return _judge(*got, grid, size, hidden, glass, most)


def shifted(rgb, grid: Grid, first: Found, hidden=None) -> float:
    """How far (px at 1080 rows) the grid's corners are from where they were at ``first``, for a camera that shouldn't have moved, with any
    number of cubes on the board. Raises ``NotFound``: the grid can't be seen there."""
    g, strong, size = _gray(rgb), _strong(rgb), (rgb.shape[1], rgb.shape[0])
    k, why = size[1] / 1080, None
    lens = np.asarray(first.lens) * size[1] / first.size[1]
    for reach in (14, 30, 60):
        got = _fit(g, strong, first.T, focal(first.fov, size[1]), size, grid, [max(3, x * k) for x in (reach, reach / 2, 9, 5, 3, 3)], lens, True)
        if got is not None:
            try:
                return moved(first, _judge(*got, grid, size, hidden), grid.corners)
            except NotFound as e:
                why = e
    raise why or NotFound("the grid isn't where it was in the picture, or something stands in front of it")


def moved(a: Found, b: Found, points, size: tuple = (1920, 1080)) -> float:
    """How far (px at 1080 rows) the ``points`` of the table went in the picture between two finds."""
    f = [project(x.T, focal(x.fov, size[1]), np.asarray(points, float), size, np.asarray(x.lens) * size[1] / x.size[1])[0] for x in (a, b)]
    return float(np.linalg.norm(f[0] - f[1], axis=1).max())


# ---- what stands in each pocket --------------------------------------------------------------------------------------
HUES = {"orange": (5, 48), "blue": (190, 262)}                            # deg
_TOP = np.array([[x, y, B.CUBE * MM] for x in np.linspace(-.012, .012, 6) for y in np.linspace(-.012, .012, 6)])


def colours(rgb) -> np.ndarray:
    """For each colour (..., 3): 1 orange, 2 blue, 3 white or grey, 0 none of these. A whole photo (high, wide, 3) is told by its own white."""
    a = np.asarray(rgb, float)
    if a.ndim == 3:
        a = a * white(a)
    top, low = a.max(-1), a.min(-1)
    c = top - low
    k = np.where(c > 0, c, 1)
    r, g, b = (a[..., i] for i in range(3))
    hue = 60 * np.where(top == r, ((g - b) / k) % 6, np.where(top == g, (b - r) / k + 2, (r - g) / k + 4))
    out = np.where((c < COLOUR * np.maximum(top, 1)) & (top > 45), 3, 0)
    strong = (c > 0.40 * np.maximum(top, 1)) & (top > 45)
    for n, (lo, hi) in enumerate(HUES.values(), 1):
        out = np.where(strong & (hue >= lo) & (hue <= hi), n, out)
    return out


def inside(rgb, grid: Grid, found: Found, hidden=None, names=None) -> dict:
    """{pocket: "orange", "blue", "" when it's empty, None when it can't be told from here}. A cube's top is looked at where it would be, 35 mm up,
    and the pocket's grey floor."""
    a = np.asarray(rgb)
    size, out, even = (a.shape[1], a.shape[0]), {}, white(a)
    low, high, _, _ = grid.seen(found.T[:3, 3])
    f, lens = focal(found.fov, size[1]), np.asarray(found.lens) * size[1] / found.size[1]
    t = np.linspace(0.14, 0.86, 6)
    for k, p in enumerate(grid.names):
        if names is not None and p not in names:
            continue
        floor = np.array([[*(low[k] + (high[k] - low[k]) * (x, y)), 0.0] for x in t for y in t])
        seen = []
        for pts in (_TOP + [*grid.at[k], 0], floor):
            uv, z = project(found.T, f, pts, size, lens)
            ok = (z > .05) & (uv > 2).all(1) & (uv < np.array(size) - 3).all(1)
            if hidden is not None:
                ok &= ~hidden(uv, size)
            i, j = np.clip(uv[:, 1], 0, size[1] - 1).astype(int), np.clip(uv[:, 0], 0, size[0] - 1).astype(int)
            seen.append(np.where(ok, colours(a[i, j] * even), -1))
        top, bottom = seen
        out[p] = None
        for n, c in enumerate(HUES, 1):
            if (top == n).mean() > 0.75 and (bottom == 3).mean() < 0.35:
                out[p] = c
        if (bottom == 3).mean() > 0.55 and max((top == 1).mean(), (top == 2).mean()) < 0.5:
            out[p] = ""
    return out
