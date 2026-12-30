"""Pretend cameras: the same face as ``webcam.Webcam``, for tests and dry games.

Each one draws its seat and the time in its picture, for people and as a row of black and white squares that ``read_code``
reads back: a picture from another camera, or an old one, shows. In a dry game it also draws the cubes where they stand,
seen from where the pretend arm's hand really is at that moment (``Eyes``): a picture taken too early, or by the wrong arm,
shows another board.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from edwin_real.webcam import Frame

CELL, MARK, BITS = 14, (1, 0, 1, 1, 0, 0, 1, 0), 40          # px; what starts the row; how many bits of milliseconds
CODES = {1: 1, 2: 2, 3: 3, 4: 4, "table": 5}
GREY = 205


def draw_code(img: np.ndarray, seat, t: float):
    ms = int(round(1000 * t))
    bits = [*MARK, *(CODES[seat] >> k & 1 for k in (2, 1, 0)), *(ms >> k & 1 for k in range(BITS - 1, -1, -1))]
    row = np.repeat(np.array(bits, np.uint8) * 255, CELL)
    img[:CELL, :len(row)] = row[None, :, None]


def read_code(rgb: np.ndarray):
    """(seat, time (s), was it turned half around?) written in a pretend camera's picture, or None."""
    for turned, a in ((False, rgb), (True, rgb[::-1, ::-1])):
        n = len(MARK) + 3 + BITS
        bits = (a[CELL // 2, CELL // 2:n * CELL:CELL].astype(int).mean(-1) > 127).astype(int)
        if tuple(bits[:len(MARK)]) == MARK:
            whole = lambda b: int("".join(map(str, b)), 2)                                                 # noqa: E731
            code = whole(bits[len(MARK):len(MARK) + 3])
            seat = next((s for s, c in CODES.items() if c == code), None)
            return seat, whole(bits[len(MARK) + 3:]) / 1000, turned
    return None


class PretendCam:
    def __init__(self, seat, size: tuple, fps: int):
        from PIL import Image, ImageDraw

        self.seat, self.size, self.fps, self.n = seat, tuple(size), fps, 0
        self.fault, self.light = "", {"exposure": 0, "gain": 0, "white_balance": 0}
        w, h = self.size
        im = Image.new("RGB", self.size, (GREY,) * 3)
        words = f"PRETEND CAMERA OF {'THE TABLE' if seat == 'table' else f'ARM {seat}'}"
        ImageDraw.Draw(im).text((10, h - 20), words, fill=(90, 90, 90))
        self.empty = np.asarray(im)
        self.base = self.empty
        self.next = time.monotonic()

    def show(self, shapes: list):
        """``shapes``: [(corners in the picture, (r, g, b))], the farthest first."""
        from PIL import Image, ImageDraw

        im = Image.fromarray(self.empty)
        d = ImageDraw.Draw(im)
        for pts, rgb in shapes:
            d.polygon([tuple(p) for p in pts], fill=tuple(rgb))
        self.base = np.asarray(im)

    def frame(self, wait: float = 1.0) -> Frame | None:
        while self.fault == "hang":                      # it doesn't even answer: only killing its program helps
            time.sleep(1)
        now = time.monotonic()
        if self.fault == "silent" or self.next - now > wait:
            time.sleep(wait)
            return None
        time.sleep(max(0.0, self.next - now))
        self.next = max(self.next + 1 / self.fps, time.monotonic())
        t = time.monotonic()
        img = self.base.copy()
        draw_code(img, self.seat, t)
        self.n += 1
        return Frame(t, self.n, img.tobytes(), "RGB3", self.size)

    def lock(self, light: dict) -> dict:
        self.light = {k: light[k] for k in ("exposure", "gain", "white_balance")}
        return dict(self.light)

    def close(self):
        pass


# ---- what the pretend cameras see ------------------------------------------------------------------------------------
def cubes(blocks: dict, spots: dict, colours: dict, T, size, fov_v: float) -> list:
    """The cubes as shapes for ``PretendCam.show``, seen by a camera at ``T`` (x right, y up, looking along -z)."""
    from edwin_sim.armview import to_pixels

    out = []
    for pid, b in blocks.items():
        if b.at is None:
            continue
        x, y = spots[b.at]
        s = b.side
        top = np.array([[x + i * s / 2, y + j * s / 2, s] for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        low = top - [0, 0, s]
        uv, z = to_pixels(T, np.vstack([low, top]), size, fov_v)
        if (z < 0.05).any():
            continue
        c = np.array(colours[pid]) * 255
        for k in range(4):                                       # the sides, darker, then the top over them
            out.append((-z.mean(), uv[[k, (k + 1) % 4, 4 + (k + 1) % 4, 4 + k]].tolist(), (0.75 * c).astype(int).tolist()))
        out.append((-z.mean() + 1e-6, uv[4:].tolist(), c.astype(int).tolist()))
    return [x[1:] for x in sorted(out, key=lambda x: x[0])]


class Eyes(threading.Thread):
    """Keeps the pretend cameras' pictures true to the pretend arms: 20 times a second, each one is told what it sees from
    where its hand is now."""

    def __init__(self, mirror, cams):
        super().__init__(daemon=True)
        self.m, self.cams, self.end, self.last = mirror, cams, threading.Event(), {}
        self.colours = {p: mirror.game.board0.t.L.COLORS[x.color] for p, x in mirror.game.board0.t.pieces.items() if x.movable}

    def run(self):
        while not self.end.wait(0.05):
            self.once()

    def once(self):
        from edwin_game.picread import camera
        from edwin_real import look, model

        t = self.m.table
        at = tuple((k, b.at) for k, b in t.blocks.items())
        for seat in CODES:
            if seat == "table":
                if not getattr(self.m, "has_wide", True):
                    continue
                key = at
            elif seat in self.m.pretend:
                q = np.round(self.m.pretend[seat].q, 1)
                key = (at, tuple(q))
            else:
                continue
            if self.last.get(seat) == key:
                continue
            size = self.cams.size(seat)
            if seat == "table":
                T, fov = camera(self.m.game.board0.t, self.m.game.scene, 1, "world_picture")
            else:
                T, fov = look.camera_on_table(q * model.DEG, t.places[seat]), look.FOV_V
            self.cams.tell(seat, ("show", cubes(t.blocks, t.spots, self.colours, T, size, fov)))
            self.last[seat] = key

    def stop(self):
        self.end.set()
        if self.is_alive():
            self.join(2)
