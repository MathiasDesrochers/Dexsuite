"""The one camera the four players see through, each from its own side of the board. Written down here and nowhere else.

The arms wait with their own cameras at that place (``look`` in ``poses.json``), but a real one is never quite there: a base stands a few millimetres
off, a camera sits a degree askew in its holder, somebody stood arm 1 up by hand. And each sees more than the board: its own fingers, the wood. So no
player gets its camera's photo. It gets what this camera would have taken from there (``same``):

- turned to the same direction and the same zoom: exact, however high what it shows stands;
- moved those few millimetres: right for what stands ``PLANE`` over the table, under a pixel off between the paper and a cube's top;
- cut to ``SIZE``: nothing is left but the paper, the grid, its cubes and the signs;
- in the same light: the grid's white is ``WHITE`` all over, in the four.

So a pocket that is a player's row 2, column 4 is at the same pixels for each of the four. The drawn tables' pictures go through here too. The photo
itself stays beside it (``Picture.raw``), for the log and for people.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from fourarms import views
from fourarms.board import CUBE, GRID_HIGH, PITCH, turned
from fourarms.scene import PAPER_EDGE
from fourarms.tables import Camera, Picture

AT, DOWN = (0.0, -250.0, 650.0), 72.0          # mm and degrees, from the seat's own side: x to its right, y away from it, z up. It looks away from it and down
ZOOM = 937.83                                  # px: an arm's camera at 1280 x 720 has the same
SIZE, AXIS = (648, 580), (323.5, 325.5)        # px, wide and high; where its axis meets the picture. A pixel's middle has whole numbers
PLANE = CUBE / 2                               # mm over the table
WHITE = 235.0                                  # of 255
NEAR = 80.0                                    # mm: a lens farther than that from the place (a camera on a stand) is turned and zoomed, not moved
EDGE, WRITTEN = 2.5 * PITCH - 9.0, 165.0       # mm: the cells end at the first; the numbers, on the seat's left and along its own side, at the second

# mm, from the seat's own side: where the grid is white, and the paper, and no cube in a pocket hides it: along the ribs that run away from the seat
RIBS = [(x, y) for x in (-90, -30, 30, 90) for y in range(-150, 151, 30)] + [(x, y) for x in (-157, 157) for y in range(-120, 121, 30)]
CORNERS = [(s * x, y) for s in (-1, 1) for x, y in ((235, 165), (235, 195), (232, 222), (205, 226), (165, 228), (212, -165), (211, -185), (165, -211))]


class NotWhole(Exception):
    """Part of the board isn't in the photo, or the arm's own hand is in front of it."""


# ---------------------------------------------------------------------- where it is
def _own(seat: int) -> np.ndarray:
    """(3, 3): the board's axes -> the seat's own."""
    T = np.eye(3)
    T[:2, :2] = np.array([turned(seat, 1, 0), turned(seat, 0, 1)])
    return T


@functools.lru_cache(maxsize=None)
def common(seat: int) -> Camera:
    """The camera, from that seat's side, in the board's axes."""
    a = math.radians(DOWN)
    R = np.array([[1, 0, 0], [0, -math.sin(a), -math.cos(a)], [0, math.cos(a), -math.sin(a)]])
    return Camera(np.array([[ZOOM, 0, AXIS[0]], [0, ZOOM, AXIS[1]], [0, 0, 1.0]]), R @ _own(seat), -R @ np.array(AT))


def off(eye, seat: int) -> float:
    """mm: how far a lens (mm, the board's axes) is from the place."""
    return float(np.linalg.norm(_own(seat) @ np.asarray(eye, float) - AT))


def _for(photo: Camera, seat: int) -> Camera:
    """The common camera, or, for a lens far from its place, one of the same size that looks at the board from where that lens is: from another place a
    cube shows other sides, and nothing can make the two the same."""
    if off(photo.eye, seat) <= NEAR:
        return common(seat)
    own = _own(seat)
    eye = own @ photo.eye
    z = -eye / np.linalg.norm(eye)
    x = np.cross(z, [0, 0, 1.0])
    R = np.stack([x / np.linalg.norm(x), np.cross(z, x) / np.linalg.norm(x), z])
    edge = [max(abs(v) for box in views.covers(()) for v in box[:4])] * 2
    p = (np.array([(i * edge[0], j * edge[1], h) for i in (-1, 1) for j in (-1, 1) for h in (0, views.HIGH)]) - eye) @ R.T
    p = p[:, :2] / p[:, 2:]
    lo, hi = p.min(0), p.max(0)
    k = ((np.array(SIZE) - 8) / (hi - lo)).min()
    c = (np.array(SIZE) - 1) / 2 - k * (lo + hi) / 2
    return Camera(np.array([[k, 0, c[0]], [0, k, c[1]], [0, 0, 1.0]]), R @ own, -R @ eye)


# ---------------------------------------------------------------------- the photo, seen from there
def _plane(c: Camera, high: float = PLANE) -> np.ndarray:
    """(3, 3): a point (x, y, 1) of the board's axes that lies ``high`` over the table -> its pixel."""
    R = np.asarray(c.R, float)
    return np.asarray(c.K, float) @ np.column_stack([R[:, 0], R[:, 1], R[:, 2] * high + np.asarray(c.t)])


def _taken(im, back: np.ndarray, wide: int, high: int, how):
    """A Pillow picture that shows all of a photo of ``wide`` by ``high``, however big it is itself, as the new picture. ``back``: from a pixel of that
    one to one of the photo. Black where it shows nothing."""
    from PIL import Image

    half = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])   # Pillow counts from a pixel's corner
    m = np.diag([im.width / wide, im.height / high, 1]) @ half @ back @ np.linalg.inv(half)
    return im.transform(SIZE, Image.PERSPECTIVE, (m / m[2, 2]).ravel()[:8], how)


def same(picture: Picture, seat: int, hidden: np.ndarray | None = None) -> Picture:
    """What the common camera would have taken, made from the photo of that seat's own. ``hidden``: a map of the whole photo, of any size, True where
    the arm's own hand is. Where the photo shows nothing, outside the board, there's white paper. Raises ``NotWhole``."""
    from PIL import Image

    photo = np.ascontiguousarray(picture.image)
    high, wide = photo.shape[:2]
    to = _for(picture.camera, seat)
    back = _plane(picture.camera) @ np.linalg.inv(_plane(to))                    # a pixel of the new picture -> of the photo
    shows = np.ones((1, 1), bool) if hidden is None else ~np.asarray(hidden, bool)
    lost = np.asarray(_taken(Image.fromarray(shows.astype(np.uint8)), back, wide, high, Image.NEAREST)) == 0
    if to is not common(seat):
        lost |= ~_on_paper(to)
    if lost.any() and (lost & _needed(to, seat)).any():
        raise NotWhole("part of the board is out of its picture, or its own hand is in front of it")

    im, s = Image.fromarray(photo), to.K[0, 0] / picture.camera.K[0, 0]
    if s < 0.9:                                              # a photo with more pixels than that: made smaller first, all its light kept
        im = im.resize((round(s * wide), round(s * high)), Image.LANCZOS)
    a, paper = even(np.asarray(_taken(im, back, wide, high, Image.BICUBIC), np.float32), to, seat, lost)
    a[lost] = paper
    return Picture(np.clip(a + 0.5, 0, 255).astype(np.uint8), to, photo)


def _on_paper(to: Camera) -> np.ndarray:
    """(high, wide): the paper, and what stands on it. All there is for the common camera; from elsewhere the wood shows beside it."""
    from PIL import Image, ImageDraw

    x, y, cut = PAPER_EDGE
    edge = [(i * a, j * b) for a, b in ((x, cut - x), (cut - y, y)) for i in (-1, 1) for j in (-1, 1)]
    m = Image.new("1", SIZE)
    ImageDraw.Draw(m).polygon(views.hull(to.pixels([(*p, 0.0) for p in edge])), fill=1)
    return np.asarray(m)


def _needed(to: Camera, seat: int) -> np.ndarray:
    """(high, wide): the cells, up to a cube's height, and the numbers beside them. What lies farther out is under a cover, or white."""
    from PIL import Image, ImageDraw

    m = Image.new("1", SIZE)
    for low, high in ((EDGE, CUBE), (WRITTEN, GRID_HIGH)):
        (a, b), (c, d) = turned(seat, -low, -low), turned(seat, EDGE, EDGE)
        ImageDraw.Draw(m).polygon(views.outline(to, (min(a, c), max(a, c), min(b, d), max(b, d), high), 0.0), fill=1)
    return np.asarray(m)


# ---------------------------------------------------------------------- the light
@functools.lru_cache(maxsize=1)
def _bend() -> np.ndarray:
    """(high, wide, 6): what the light may be made of across the picture: level, sloped, bent."""
    v, u = np.mgrid[0:SIZE[1], 0:SIZE[0]]
    return _terms(u, v).astype(np.float32)


def _terms(u, v) -> np.ndarray:
    x, y = 2 * np.asarray(u, float) / (SIZE[0] - 1) - 1, 2 * np.asarray(v, float) / (SIZE[1] - 1) - 1
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)


def even(a: np.ndarray, to: Camera, seat: int, lost: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(the picture with the light evened out, the colour of its paper then). The grid is white plastic: how bright and how white it is between the
    pockets says how the light falls there. A lamp on one side, a warm one, one camera's shade: gone. A sharp shadow stays what it is."""
    own = RIBS + CORNERS
    at = to.pixels([(*turned(seat, x, y), GRID_HIGH if k < len(RIBS) else 0.0) for k, (x, y) in enumerate(own)])
    c, r = np.round(at).astype(int).T
    d = np.arange(-4, 5)
    there = (c > 4) & (r > 4) & (c < SIZE[0] - 5) & (r < SIZE[1] - 5)
    rows, cols = np.clip(r, 4, SIZE[1] - 5)[:, None, None] + d[:, None], np.clip(c, 4, SIZE[0] - 5)[:, None, None] + d
    if lost is not None:
        there &= ~lost[rows, cols].any((1, 2))
    seen = np.log(np.maximum(np.percentile(a[rows, cols].reshape(len(own), -1, 3), 60, axis=1), 1.0))
    on_paper = np.arange(len(own)) >= len(RIBS)
    hue = seen - seen.mean(1, keepdims=True)
    there &= np.abs(hue - np.median(hue[there], 0)).max(1) < 0.25 if there.any() else False          # a cube stands there
    if there.sum() < 24:
        return a, np.full(3, WHITE, np.float32)
    A, y = np.column_stack([_terms(at[:, 0], at[:, 1]), on_paper])[there], seen[there]
    hold = np.diag([0, 0, 0, 1, 1, 1, 1]) * 0.002 * len(A)                                           # bent only as far as the white says so
    best = -1.0, None
    for bright in (0.5, 0.9):                                                                        # begun from the middle of them, then from the brightest:
        w = np.ones(len(A))                                                                          # a shadow only ever darkens
        for k in range(30):
            q = np.linalg.solve(A.T @ (A * w[:, None]) + hold, A.T @ (y * w[:, None]))
            r = y - A @ q
            off = np.abs(r).max(1)
            if k < 15:
                w = np.where(r.mean(1) > 0, bright, 1 - bright) / np.maximum(off, 0.01)
            else:                                                                                    # what's in a shadow doesn't count
                w = np.clip(1 - (off / max(0.04, 4.5 * np.median(off))) ** 2, 0, None) ** 2
        best = max(best, (float(np.clip(1 - (off / 0.04) ** 2, 0, None).sum()), q), key=lambda b: b[0])          # the one the most of them agree with
    q = best[1]
    light = np.exp(_bend() @ q[:6].astype(np.float32))
    level = light.mean(2, keepdims=True)
    # how bright it is there and what colour: each held on its own. In one limit, a strong lamp's colour leaves nothing for its dark side
    fit = np.clip(WHITE / level, 0.4, 3.0) * np.clip(level / light, 0.4, 2.5)
    return a * fit, np.clip(WHITE * np.exp(q[6]), 0, 250).astype(np.float32)
