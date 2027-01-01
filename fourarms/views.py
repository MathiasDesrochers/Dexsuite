"""What one seat sees: which cells, in words, and how the rest of its arm's picture is covered.

What a view hides is hidden for good: the words don't have it, and in the picture a cell that isn't shown is covered up to the height of a
cube. The cubes that still wait are covered in every picture: they'd tell who lost a turn, or who ran out.
"""

from __future__ import annotations

import functools
import random

import numpy as np

from fourarms.board import CELLS, CUBE, CUBES, GRID_HIGH, N, PITCH, PLATES, POCKET_MOUTH, SEATS, WAITING, WAITING_ROW, cell, colour, own, turned
from fourarms.tables import Camera, Picture

COVER = (66, 66, 70)                  # darker than an empty pocket, so that a covered one can't pass for it
HIGH = CUBE + 3.0                       # a cover is a little higher than a cube, and wider: a real one may stand on a pocket's edge
WIDE = POCKET_MOUTH / 2 + 1.0
LABEL_AT = 2.5 * PITCH + 5.0            # between the board and the waiting rows


def shown(seat: int, view: str, seed: int, index: int) -> frozenset[str]:
    """The cells a seat sees, all along one game."""
    if view == "whole":
        return frozenset(CELLS)
    if view == "nearest":
        return frozenset(cell(seat, r, c) for r in (1, 2) for c in range(1, N + 1))
    if view == "random":
        return frozenset(random.Random(f"{seed}/{index}/{seat}/cells").sample(sorted(CELLS), 12))
    return frozenset()


def seen(where: dict[str, str], cells) -> dict[str, str | None]:
    """{cell: the colour of its cube, or None}, of the cells that are shown."""
    on = {p: colour(c) for c, p in where.items()}
    return {k: on.get(k) for k in sorted(cells)}


def on_plates(where: dict[str, str]) -> dict[str, list[str]]:
    """{plate: the colours of its cubes}"""
    on = {p: colour(c) for c, p in where.items()}
    return {p: sorted(on[k] for k in spots.values() if k in on) for p, spots in PLATES.items()}


# ---------------------------------------------------------------------- the picture
def hull(p: np.ndarray) -> list[tuple[float, float]]:
    """The convex outline of 2D points."""
    p = sorted(map(tuple, p))

    def half(points):
        out = []
        for q in points:
            while len(out) > 1 and (out[-1][0] - out[-2][0]) * (q[1] - out[-2][1]) <= (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0]):
                out.pop()
            out.append(q)
        return out[:-1]

    return half(p) + half(p[::-1])


@functools.lru_cache(maxsize=None)
def _box(x0, x1, y0, y1, high) -> np.ndarray:
    """Points all over the edges of a box: enough of them that what is behind the camera can simply be left out."""
    s = np.linspace(0, 1, 21)
    e = [(x0 + s * (x1 - x0), 0 * s + y, 0 * s + z) for y in (y0, y1) for z in (0, high)]
    e += [(0 * s + x, y0 + s * (y1 - y0), 0 * s + z) for x in (x0, x1) for z in (0, high)]
    e += [(0 * s + x, 0 * s + y, s * high) for x in (x0, x1) for y in (y0, y1)]
    return np.concatenate([np.column_stack(k) for k in e])


def outline(camera: Camera, box: tuple, grow: float = 2.0) -> list | None:
    """The outline of a box of the board (x0, x1, y0, y1, high) in the picture, ``grow`` pixels wider; None if it isn't in front."""
    p = _box(*box)
    p = p[(p @ np.asarray(camera.R)[2] + camera.t[2]) > 20.0]
    if not len(p):
        return None
    uv = camera.pixels(p)
    grown = (uv[:, None] + grow * np.array([(-1, -1), (-1, 1), (1, -1), (1, 1)])).reshape(-1, 2)
    return hull(grown)


def covers(cells) -> list[tuple]:
    """The boxes that hide everything but these cells."""
    out = [(x - WIDE, x + WIDE, y - WIDE, y + WIDE, HIGH) for k, (x, y) in CELLS.items() if k not in cells]
    for s in SEATS:
        a, b = turned(s, -2 * PITCH - WIDE, -WAITING_ROW - WIDE), turned(s, 2 * PITCH + WIDE, -WAITING_ROW + WIDE)
        out.append((min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1]), HIGH))
    return out


def font(size: float):
    from PIL import ImageFont

    return ImageFont.load_default(max(8, round(size)))


def edge_names(seat: int, cells: str) -> dict[tuple[float, float], str]:
    """{a point beside the board: what is written there}: the rows on the seat's left, the columns along its own edge."""
    out = {}
    for k in range(1, N + 1):
        row, column = (str(k), str(k))
        if cells == "shared":                             # the letter or the number that the whole row, the whole column has
            row = (set(cell(seat, k, 1)) & set(cell(seat, k, 2))).pop()
            column = (set(cell(seat, 1, k)) & set(cell(seat, 2, k))).pop()
        out[turned(seat, -LABEL_AT, (k - 3) * PITCH)] = row
        out[turned(seat, (k - 3) * PITCH, -LABEL_AT)] = column
    return out


def dress(picture: Picture, seat: int, cells, game: str, naming: str = "own", labels: bool = True) -> np.ndarray:
    """The picture as the LLM gets it: covered, then labelled."""
    from PIL import Image, ImageDraw

    im = Image.fromarray(np.ascontiguousarray(picture.image)).convert("RGB")
    d = ImageDraw.Draw(im)
    for box in covers(cells):
        if (p := outline(picture.camera, box)) is not None:
            d.polygon(p, fill=COVER)
    if labels and game == "connect5":
        cam = picture.camera
        a, b = cam.pixels([(*turned(seat, -LABEL_AT, -PITCH / 2), GRID_HIGH), (*turned(seat, -LABEL_AT, PITCH / 2), GRID_HIGH)])
        f = font(0.42 * float(np.linalg.norm(b - a)))
        for at, text in edge_names(seat, naming).items():
            d.text(tuple(cam.pixels([(*at, GRID_HIGH)])[0]), text, fill=(20, 20, 20), font=f, anchor="mm", stroke_width=2, stroke_fill=(255, 255, 255))
    return np.asarray(im)


# ---------------------------------------------------------------------- the picture read by its colours alone
def is_orange(rgb):
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    return (r > 110) & (r - b > 70) & (r - g > 35)


def is_blue(rgb):
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    return (b > 70) & (b - r > 40) & (b - g > 15)


def read_colours(image: np.ndarray, camera: Camera, cells) -> dict[str, str | None]:
    """{cell: the colour of the cube on it, or None}, from the picture's colours alone: at each cell, the top of the cube that would stand
    there. No LLM, and nothing the table knows but where the camera is."""
    from PIL import Image, ImageDraw

    out = {}
    h = 0.35 * CUBE
    for k in sorted(cells):
        x, y = CELLS[k]
        uv = camera.pixels([(x + a * h, y + b * h, CUBE) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        lo, hi = np.floor(uv.min(0)).astype(int), np.ceil(uv.max(0)).astype(int) + 1
        if (lo < 0).any() or hi[0] > image.shape[1] or hi[1] > image.shape[0]:
            out[k] = None                                 # out of the picture: nothing to read
            continue
        m = Image.new("1", tuple(int(v) for v in hi - lo))
        ImageDraw.Draw(m).polygon([tuple(p) for p in (uv - lo).tolist()], fill=1)
        part = image[lo[1]:hi[1], lo[0]:hi[0]][np.asarray(m)]
        some = {"orange": is_orange(part).mean(), "blue": is_blue(part).mean()}
        best = max(some, key=some.get)
        out[k] = best if some[best] > 0.6 else None
    return out


def places_of(where: dict[str, str]) -> str:
    """One line for people: which cube is where."""
    return ", ".join(f"{c} {where[c]}" for c in CUBES if where[c] not in WAITING)


def own_view(seat: int, board: dict[str, str | None]) -> dict[tuple[int, int], str | None]:
    """The same view with the seat's own rows and columns."""
    return {own(seat, k): v for k, v in board.items()}
