"""The printed board (``mat.py``) found in one picture, and from it where the camera was. numpy only.

    f = find(rgb, lines, near=T)        # near: about where the camera should be; None if the board can't be read well enough
    f.T, f.fov, f.within                # the camera on the table (x right, y up, looking along -z), its field of view, how wrong it can be

The board is known: black lines on white paper. A camera place is right when every line of the board, drawn from there, falls on a dark thin
line of the picture. It's looked for in three steps: a cloud of places around the expected one, on a small blurred picture, that closes in on
the best; then the lines are followed at their real width, point by point, and the place is the one that fits them all best (the board one
cell further looks nearly the same: that's tried too); then it's judged: how many points of the lines were met, how far off they are, where
there's bare paper instead of a line, and what that leaves open. Points hidden by a cube, a finger or an arm aren't met and don't count.

The camera's zoom isn't taken for granted (Intel gives it to a degree or so, and one percent is 9 mm at this distance), nor that its lens
sits in front of the picture's very middle: both are found with the place, held near the book's values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

FOV = 42.0                        # deg: the book's, the picture's height
ZOOM_OFF = 0.012                  # how far from the book the zoom usually is (one sigma)
LENS_OFF = 6.0                    # px at 1080 rows: how far from the picture's middle the lens's is, each way (one sigma)
EVERY = 0.006                     # m between two points looked at on a line
CROSS = 0.007                     # m: nearer than that to another line, a point says nothing: both are dark
MET = 0.30                        # the share of the lines' points in the picture that must be met: on a full board the cubes hide most
BARE, BARE_ALL = 0.5, 0.10        # a line with more of it on bare paper than this isn't where the board is said to be; all of them together
SHEETS = 0.0004, 0.09              # m, deg: how far off each printed sheet lies, cut and taped by hand (one sigma, each way)
BEST = 0.010, 1.0                 # m, deg: it says it can't rather than give a place that may be more wrong than that
SEEN, GONE = 60, 0.25              # so many points of the lines must show to say anything; more than this share of them gone: it shifted
PIXEL = 0.35                      # px: a line's middle is never trusted better than that (lens, paper that isn't quite flat)
THIN = 0.0012                     # m: a line's width


@dataclass
class Found:
    """What a picture says. ``T`` (4, 4), ``fov`` (deg), ``lens`` (px from the picture's middle): the camera. ``within``: (m, deg) it's surely within (2 sigma). ``met``: the share of the
    lines' points met; ``off_px``: how far from the lines they lie."""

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
        return _project(self.T, focal(self.fov, self.size[1]), np.asarray(pts, float), self.size, self.lens)[0]


class NotFound(RuntimeError):
    """The board can't be read well enough in this picture: what's wrong, in words."""


# ---- what to look for ------------------------------------------------------------------------------------------------
def grid_lines(t) -> np.ndarray:
    """(n, 2, 2): both ends (m) of each line of a board of square cells, from the scene's own cells."""
    from edwin_sim.eyecut import corners

    cells = np.array([p.xy for p in t.places.values() if p.kind == "cell"])
    (x0, y0), (x1, y1) = corners(t)[0, :2], corners(t)[2, :2]
    mid = lambda v: [(a + b) / 2 for a, b in zip(v, v[1:])]                                              # noqa: E731
    xs = [x0, *mid(np.unique(np.round(cells[:, 0], 5))), x1]
    ys = [y0, *mid(np.unique(np.round(cells[:, 1], 5))), y1]
    return np.array([[[x, y0], [x, y1]] for x in xs] + [[[x0, y], [x1, y]] for y in ys])


def _samples(lines, every=EVERY):
    """(points on the lines (m), the direction across each, points between the lines where nothing is drawn)."""
    pts, across = [], []
    for k, (a, b) in enumerate(lines):
        n = max(2, int(np.linalg.norm(b - a) / every))
        p = a + (np.arange(n) + 0.5)[:, None] / n * (b - a)
        u = (b - a) / np.linalg.norm(b - a)
        keep = np.ones(n, bool)
        for j, (c, d) in enumerate(lines):
            v = (d - c) / np.linalg.norm(d - c)
            if j != k and abs(u @ v) < 0.5:
                keep &= np.abs((p - c) @ np.array([-v[1], v[0]])) > CROSS
        pts.append(p[keep])
        across.append(np.repeat([[-u[1], u[0]]], keep.sum(), 0))
    xs, ys = np.unique(np.round(lines[:, :, 0], 5)), np.unique(np.round(lines[:, :, 1], 5))
    fifth = lambda v: np.concatenate([a + np.array([0.2, 0.35, 0.65, 0.8]) * (b - a) for a, b in zip(v, v[1:])])          # noqa: E731
    X, Y = np.meshgrid(fifth(xs), fifth(ys), indexing="ij")
    z = lambda p: np.c_[p, np.zeros(len(p))]                                                             # noqa: E731
    return z(np.concatenate(pts)), z(np.concatenate(across)), z(np.c_[X.ravel(), Y.ravel()])


# ---- the picture -----------------------------------------------------------------------------------------------------
def _gray(rgb) -> np.ndarray:
    a = np.asarray(rgb, np.float32)
    return a if a.ndim == 2 else a @ np.array([0.30, 0.59, 0.11], np.float32)


def _box(a, r: int) -> np.ndarray:
    """The mean over (2r+1) x (2r+1) pixels."""
    for ax in (0, 1):
        p = np.pad(a, [(r + 1, r) if i == ax else (0, 0) for i in (0, 1)], mode="edge").cumsum(ax, dtype=np.float64)
        n = a.shape[ax]
        a = ((np.take(p, np.arange(2 * r + 1, 2 * r + 1 + n), ax) - np.take(p, np.arange(n), ax)) / (2 * r + 1)).astype(np.float32)
    return a


def _dark_lines(g, wide: int) -> np.ndarray:
    """Where the picture is darker than right around it, in shares of the light there: thin dark lines, 0 to 1."""
    around, here = _box(g, wide), _box(g, 1) if wide > 6 else g
    return np.clip((around - here) / (around + 8.0) * 3.0, 0, 1)


def _smaller(a, k: int) -> np.ndarray:
    """The brightest of each k x k block: a thin line isn't lost."""
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k).max((1, 3))


# ---- the camera ------------------------------------------------------------------------------------------------------
def _project(T, f, pts, size, lens=(0.0, 0.0)):
    """(column, row), depth; ``T`` (..., 4, 4), ``f`` (...)."""
    c = np.einsum("...mi,...ij->...mj", pts - T[..., None, :3, 3], T[..., :3, :3])
    z = np.maximum(-c[..., 2], 1e-3)
    f = np.asarray(f)[..., None]
    return np.stack([size[0] / 2 + lens[0] + f * c[..., 0] / z, size[1] / 2 + lens[1] - f * c[..., 1] / z], -1), -c[..., 2]


def _turned(T, d):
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


turned = _turned


def focal(fov: float, high: int) -> float:
    return high / 2 / math.tan(math.radians(fov / 2))


def fov_of(f: float, high: int) -> float:
    return 2 * math.degrees(math.atan(high / 2 / f))


def _cloud(maps, T0, f, size, on, off, spread, rng, first=None, n=5000):
    """The best place of a cloud that closes in. ``maps``: [(the picture's dark lines, how much smaller it is)], coarse to fine. ``spread``: (rad, m)
    of the first cloud; ``first``: places to begin with instead."""
    on, off = on[::max(1, len(on) // 220)], off[::max(1, len(off) // 110)]
    top, score = T0[None], None
    rounds = [(0, 1.0), (0, 0.6), (0, 0.36), (1, 0.2), (1, 0.12), (1, 0.07), (2, 0.04), (2, 0.02)]
    for k, (level, s) in enumerate(rounds):
        img, small = maps[level]
        if k == 0 and first is not None:
            Ts = first
        else:
            d = rng.normal(size=(n if k < 3 else n // 2, 6)) * np.r_[[spread[0] * s] * 3, [spread[1] * s] * 3]
            d[:len(top)] = 0
            Ts = _turned(top[np.arange(len(d)) % len(top)], d)
        score = np.empty(len(Ts))
        for i in range(0, len(Ts), 1000):
            v = []
            for pts in (on, off):
                uv, z = _project(Ts[i:i + 1000], np.full(len(Ts[i:i + 1000]), f), pts, size)
                c, r = np.floor(uv[..., 0] / small).astype(int), np.floor(uv[..., 1] / small).astype(int)
                ok = (z > 0.05) & (c >= 0) & (c < img.shape[1]) & (r >= 0) & (r < img.shape[0])
                x = np.where(ok, img[np.clip(r, 0, img.shape[0] - 1), np.clip(c, 0, img.shape[1] - 1)], 0.0)
                v.append(x.mean(-1))
            score[i:i + 1000] = v[0] - 0.7 * v[1]
        best = np.argsort(-score)[: (60, 40, 30, 20, 12, 8, 4, 1)[k]]
        top = Ts[best]
    return top[0], float(score.max())


def _across(g, uv, n, reach: float, wide: float):
    """How far from ``uv`` (px, along ``n``) the dark line lies, how dark it is against both sides, how light it is around. (nan: out of the picture)"""
    step = 0.5
    s = np.arange(-reach - wide - 3, reach + wide + 3 + 1e-6, step)
    x, y = uv[:, None, 0] + s * n[:, None, 0] - 0.5, uv[:, None, 1] + s * n[:, None, 1] - 0.5
    h, w = g.shape
    ok = ((x >= 1) & (x < w - 2) & (y >= 1) & (y < h - 2)).all(1)
    x, y = np.clip(x, 0, w - 2), np.clip(y, 0, h - 2)
    i, j = y.astype(int), x.astype(int)
    a, b = y - i, x - j
    p = (g[i, j] * (1 - a) + g[i + 1, j] * a) * (1 - b) + (g[i, j + 1] * (1 - a) + g[i + 1, j + 1] * a) * b
    half = max(1, int(round(max(wide, 1.6) / 2 / step)))                # the line's own width, seen through a lens that isn't sharp
    gap = half + int(round(1.5 / step))
    c = np.cumsum(np.pad(p, ((0, 0), (1, 0))), axis=1)
    k = np.arange(gap + half, len(s) - gap - half)
    mean = lambda lo, hi: (c[:, hi] - c[:, lo]) / (hi - lo)[None]                                          # noqa: E731
    mid = mean(k - half, k + half + 1)
    left, right = mean(k - gap - half, k - gap + 1), mean(k + gap, k + gap + half + 1)
    dark = (np.minimum(left, right) - mid) / (np.maximum(left, right) + 8.0)                              # both sides brighter: a line, not an edge
    dark = np.where(np.abs(s[k])[None] <= reach, dark, -1)
    m = dark.argmax(1)
    row = np.arange(len(p))
    m1 = np.clip(m, 1, dark.shape[1] - 2)
    y0, y1, y2 = dark[row, m1 - 1], dark[row, m1], dark[row, m1 + 1]
    bend = y0 - 2 * y1 + y2
    d = np.where((bend < -1e-9) & (m == m1) & (y0 > -1) & (y2 > -1), 0.5 * (y0 - y2) / np.where(bend < -1e-9, bend, -1), 0.0)
    return np.where(ok, s[k][m] + np.clip(d, -1, 1) * step, np.nan), np.where(ok, dark[row, m], -1), np.where(ok, p.min(1), 0)


DARK = 0.045                       # a line is at least this much darker than the paper on both its sides


def _fit(g, T, f, size, pts, across, reaches=(14, 9, 6, 4, 3, 3, 3), lens=(0.0, 0.0), same: bool = False):
    """The place that fits the lines' points best, from one that's near: (T, f, lens, what's needed to judge it). None: no lines there.
    ``same``: the zoom and the lens are known already, only the place is looked for."""
    f0, lens, seen, one = focal(FOV, size[1]), np.asarray(lens, float), None, size[1] / 1080
    for reach in reaches:
        uv, z = _project(T, f, pts, size, lens)
        uv2, _ = _project(T, f, pts + 0.002 * across, size, lens)
        n = uv2 - uv
        long = np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        n /= long
        wide = f * THIN / np.median(z)
        inside = (z > 0.05) & (uv[:, 0] > 4) & (uv[:, 0] < size[0] - 4) & (uv[:, 1] > 4) & (uv[:, 1] < size[1] - 4)
        if inside.sum() < 40:
            return None
        d, dark, light = np.full(len(pts), np.nan), np.zeros(len(pts)), np.zeros(len(pts))
        d[inside], dark[inside], light[inside] = _across(g, uv[inside], n[inside], reach, wide)
        ok = inside & (dark > DARK) & np.isfinite(d)
        if ok.sum() < 40:
            return None
        J = np.empty((len(pts), 9))                                      # how each point moves across its line, per turn, move, zoom and lens
        for i in range(6):
            e = np.zeros(6)
            e[i] = 1e-5
            J[:, i] = ((_project(_turned(T, e), f, pts, size, lens)[0] - uv) * n).sum(1) / 1e-5
        J[:, 6] = ((_project(T, f * 1.0001, pts, size, lens)[0] - uv) * n).sum(1) / 1e-4
        J[:, 7:] = n
        x, known, book = np.zeros(9), np.zeros(9), np.zeros(9)
        known[6], known[7:] = 1 / ZOOM_OFF ** 2, 1 / (LENS_OFF * one) ** 2
        book[6], book[7:] = f0 / f - 1, -lens
        if same:
            known[6:], book[6:] = 1e12, 0.0
        D, use = np.where(np.isfinite(d), d, 0), np.isfinite(d)[:, None]
        for _ in range(12):                                              # those far from what the others say count less and less
            r = d - J @ x
            s = max(PIXEL, 1.48 * float(np.median(np.abs(r[ok] - np.median(r[ok])))))
            c = max(1.2, 3.5 * s)
            w = np.where(ok & (np.abs(r) < c), (1 - np.minimum(1, (r / c) ** 2)) ** 2, 0.0)
            A = (J * (w / s ** 2)[:, None]).T @ np.where(use, J, 0) + np.diag(known)
            if (w > 0).sum() < 30 or np.linalg.cond(A[:6, :6]) > 1e13:
                return None
            x = np.linalg.solve(A, (J * (w / s ** 2)[:, None]).T @ D + known * book)
        T, f, lens = _turned(T, x[:6]), f * (1 + x[6]), lens + x[7:]
        r = d - J @ x
        met = ok & (np.abs(r) < max(1.5, 0.75 * wide))
        # bare: no line within reach, and all as light as the paper beside the lines that were met
        seen = dict(uv=uv, inside=inside, met=met, bare=inside & ~met & (dark < DARK) & (light > 0.8 * _paper(g, uv, n, met, wide)), r=r, A=A, W=(J * (w / s ** 2)[:, None]).T, px=long[:, 0] / 0.002)
    return T, f, lens, seen


def _paper(g, uv, n, met, wide) -> float:
    """How light the paper is beside the lines that were met."""
    if not met.any():
        return 1e9
    p = uv[met] + (wide + 3) * n[met]
    i, j = np.clip(p[:, 1].astype(int), 0, g.shape[0] - 1), np.clip(p[:, 0].astype(int), 0, g.shape[1] - 1)
    return float(np.median(g[i, j]))


def _judge(T, f, lens, seen, lines, pts, across, size, hidden) -> Found:
    met, inside = seen["met"], seen["inside"]
    see = inside if hidden is None else inside & (met | ~hidden(seen["uv"], size))
    share = float(met.sum() / max(1, see.sum()))
    r = seen["r"][met]
    off = float(np.sqrt(np.mean(r ** 2))) if len(r) else math.inf
    if share < MET:
        raise NotFound(f"only {100 * share:.0f} % of the board's lines can be seen")
    on = [_on(pts, a, b) for a, b in lines]
    ways = [sum((met & k).sum() >= 6 for k, (a, b) in zip(on, lines) if abs((b - a)[i]) < 1e-6) for i in (0, 1)]
    if min(ways) < 2:
        raise NotFound("too few of the board's lines can be seen")
    bare = seen["bare"] & see
    if bare.sum() > max(12, BARE_ALL * (met.sum() + bare.sum())) or any((bare & k).sum() > max(6, BARE * (see & k).sum()) for k in on):
        raise NotFound("some of the board's lines aren't where they should be: is it the board for this game?")
    # Two points of a line a few px apart see the same blur and the same bend of the paper: count the points as a sixth as many
    known = np.diag(np.r_[np.zeros(6), 1 / ZOOM_OFF ** 2, [1 / (LENS_OFF * size[1] / 1080) ** 2] * 2])
    C = np.linalg.inv((seen["A"] - known) / 6 + known)
    within = 2 * math.sqrt(np.trace(C[3:6, 3:6])), 2 * math.degrees(math.sqrt(np.trace(C[:3, :3])))
    # and the sheets it's printed on: the lines of one are off together
    B, along = np.linalg.inv(seen["A"]), np.abs(across[:, 0]) > 0.5
    for q in range(4):
        one = (pts[:, 0] > 0) == bool(q & 1), (pts[:, 1] > 0) == bool(q & 2)
        here, mid = one[0] & one[1], pts[one[0] & one[1], :2].mean(0)
        turn = (pts[:, 0] - mid[0]) * across[:, 1] - (pts[:, 1] - mid[1]) * across[:, 0]
        for by, how in ((here & along, SHEETS[0]), (here & ~along, SHEETS[0]), (here * turn, math.radians(SHEETS[1]))):
            v = B @ (seen["W"] @ (by * seen["px"])) * how
            C = C + np.outer(v, v)
    if within[0] > BEST[0] or within[1] > BEST[1]:
        raise NotFound(f"the board is seen, but not well enough: the camera could be {1000 * within[0]:.0f} mm or {within[1]:.1f} degrees off")
    within = 2 * math.sqrt(np.trace(C[3:6, 3:6])), 2 * math.degrees(math.sqrt(np.trace(C[:3, :3])))
    return Found(T, fov_of(f, size[1]), within, share, off, size, (float(lens[0]), float(lens[1])), seen["uv"][met])


def _on(pts, a, b) -> np.ndarray:
    u = (b - a) / np.linalg.norm(b - a)
    return np.abs((pts[:, :2] - a) @ np.array([-u[1], u[0]])) < 1e-4


# ---- asked -----------------------------------------------------------------------------------------------------------
def find(rgb, lines, near, spread: tuple = (math.radians(7), 0.06), places=None, hidden=None, seed: int = 0, fov: float = FOV) -> Found:
    """Where the camera was. ``near``: about where it should be (4, 4); ``spread``: how far from there to begin with, (rad, m); ``places``: a cloud
    of places to begin with instead (n, 4, 4). ``hidden``: f(points (px), size) -> which ones the arm's own fingers cover: they
    aren't counted as missed. Raises ``NotFound``."""
    g = _gray(rgb)
    size = (g.shape[1], g.shape[0])
    k = max(1, round(size[1] / 360))                                  # the same steps in a big picture and a small one
    thin = _dark_lines(g, 4 * k)
    maps = []
    for small, soft in ((4 * k, 3), (2 * k, 2), (k, 1)):
        m = _box(_smaller(thin, small), soft)
        maps.append((m / max(1e-6, float(np.percentile(m, 99.5))), small))
    pts, across, off = _samples(np.asarray(lines, float))
    rng, f = np.random.default_rng(seed), focal(fov, size[1])
    T, _ = _cloud(maps, np.asarray(near, float), f, size, pts, off, spread, rng, None if places is None else np.asarray(places, float))
    best, step = None, np.unique(np.round(np.asarray(lines)[:, 0], 5), axis=0)
    dx, dy = (float(np.diff(np.unique(step[:, i])).min()) for i in (0, 1))
    for x, y in ((0, 0), (dx, 0), (-dx, 0), (0, dy), (0, -dy), (dx, dy), (dx, -dy), (-dx, dy), (-dx, -dy)):
        S = T.copy()
        S[:2, 3] += x, y
        got = _fit(g, S, f, size, pts, across)
        if got is not None:
            v = int(got[3]["met"].sum()) - 2 * int(got[3]["bare"].sum())
            if best is None or v > best[0]:
                best = v, got
    if best is None:
        raise NotFound("the board isn't in the picture, or its lines can't be told from the rest")
    return _judge(*best[1], lines, pts, across, size, hidden)


def follow(rgb, lines, last: Found, reach: int = 40, hidden=None) -> Found:
    """The same, a moment later, from where it was. ``reach``: how far a line is looked for, px at 1080 rows. Raises ``NotFound``."""
    g, size, pts, across, lens = _again(rgb, lines, last)
    k = size[1] / 1080
    got = _fit(g, last.T, focal(last.fov, size[1]), size, pts, across, [max(3, reach * k), max(3, reach * k / 2), 9, 5, 3, 3], lens)
    if got is None:
        raise NotFound("the board isn't where it was, or something stands in front of it")
    return _judge(*got, lines, pts, across, size, hidden)


def _again(rgb, lines, last):
    g = _gray(rgb)
    size = (g.shape[1], g.shape[0])
    return (g, size, *_samples(np.asarray(lines, float))[:2], np.asarray(last.lens) * size[1] / last.size[1])


def shifted(rgb, lines, first: Found, corners, limit: float = 4.0) -> float:
    """How far (px at 1080 rows) the board's ``corners`` are from where they were at ``first``, for a camera that shouldn't have moved, with any
    number of cubes on the board. Over ``limit`` it's only about right. Raises ``NotFound``: the board can't be seen there."""
    g, size, pts, across, lens = _again(rgb, lines, first)
    k, f = size[1] / 1080, focal(first.fov, size[1])
    # where the lines were: still there, somewhere near, or bare paper now?
    uv, z = _project(first.T, f, pts, size, lens)
    n = _project(first.T, f, pts + 0.002 * across, size, lens)[0] - uv
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    wide = f * THIN / np.median(z)
    d, dark, light = _across(g, uv, n, max(3.0, 2 * limit * k), wide)
    there = (dark > DARK) & (np.abs(d) <= max(1.5, 0.75 * limit * k))
    gone = ((dark > DARK) & ~there) | ((dark >= 0) & (dark < DARK) & (light > 0.8 * _paper(g, uv, n, there, wide)))
    enough = there.sum() + gone.sum() >= SEEN
    quiet = enough and gone.sum() < GONE * (there.sum() + gone.sum())
    # and by how much: the place that fits best now
    far, met = None, 0
    for reach in (14, 40, 90):
        got = _fit(g, first.T, f, size, pts, across, [max(3, x * k) for x in (reach, reach / 2, 9, 5, 3, 3)], lens, True)
        if got is not None:
            T, _, _, seen = got
            met, bare = int(seen["met"].sum()), int(seen["bare"].sum())
            if met >= SEEN and bare < GONE * met:
                now = Found(T, first.fov, (0, 0), 0, 0, size, tuple(lens))
                far = moved(first, now, corners)
                break
    # Too little of the board shows to say more than: the lines are where they were. Not if more of them are met somewhere else: a board that
    # slides along half of its lines leaves those where they were.
    if quiet and (far is None or (there.sum() < 2.5 * SEEN and met <= there.sum() + 0.2 * SEEN)):
        return min(limit, far if far is not None else 0.0)
    if far is None:
        raise NotFound("the board isn't where it was in the picture, or something stands in front of it")
    return far


def moved(a: Found, b: Found, points, size: tuple = (1920, 1080)) -> float:
    """How far (px at 1080 rows) the board's ``points`` went in the picture between two finds."""
    f = [_project(x.T, focal(x.fov, size[1]), np.asarray(points, float), size, np.asarray(x.lens) * size[1] / x.size[1])[0] for x in (a, b)]
    return float(np.linalg.norm(f[0] - f[1], axis=1).max())
