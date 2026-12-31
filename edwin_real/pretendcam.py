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
        self.fault, self.paper, self.light = "", None, {"exposure": 0, "gain": 0, "white_balance": 0}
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

    def photo(self, paper: "Paper", T, fov: float, shapes: list, hides):
        """What the camera of the arm that only looks sees: the printed board too. ``paper``: drawn once."""
        if self.paper is None or not np.array_equal(self.paper.what[0], paper.what[0]):
            self.paper = paper
        self.base = self.paper.photo(T, fov, self.size, shapes, hides)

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
        self.m, self.cams, self.end, self.last, self.one = mirror, cams, threading.Event(), {}, threading.Lock()
        self.eye_q = self.paper = None                            # the arm that only looks: how it stands, if there's one
        if getattr(mirror, "looks_only", None):
            from edwin_real import eye

            self.eye_q, self.paper = eye.plan(), Paper(mirror.game.board0.t)
        self.colours = {p: mirror.game.board0.t.L.COLORS[x.color] for p, x in mirror.game.board0.t.pieces.items() if x.movable}

    def run(self):
        while not self.end.wait(0.05):
            self.once()

    def once(self):
        with self.one:
            self._once()

    def _once(self):
        from edwin_game.picread import camera
        from edwin_real import look, model

        t = self.m.table
        at = tuple((k, b.at) for k, b in t.blocks.items())
        for seat in CODES:
            if self.eye_q is not None and seat == self.m.looks_only:
                self._eye(seat, at)
                continue
            if seat not in getattr(self.cams, "keepers", CODES):
                continue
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

    def _eye(self, seat, at):
        """The arm that only looks sees the printed board too: its camera is how anybody knows where it is."""
        from edwin_real import eye

        key = (at, tuple(np.round(self.eye_q, 5)))
        if self.last.get(seat) != key:
            t = self.m.table
            self.cams.tell(seat, eye.eye_photo(self.paper, self.eye_q, self.cams.size(seat), eye.fingers_now(), t.blocks, t.spots, self.colours))
            self.last[seat] = key

    def stop(self):
        self.end.set()
        if self.is_alive():
            self.join(2)


# ---- the printed board, for the camera that has to find it -----------------------------------------------------------
class Paper:
    """The sheets ``mat.py`` prints, lying on the table, as a camera sees them: the board's lines, the waiting squares, white paper on
    a darker table. ``photo`` takes a picture of them."""

    DOT = 0.0004                                                 # m per pixel of the drawing

    def __init__(self, t):
        from edwin_real.boardfind import grid_lines

        side = next(p.size[0] for p in t.pieces.values() if p.movable)
        self.what = grid_lines(t), [(np.asarray(p.xy, float), p.owner) for p in t.places.values() if p.kind == "slot"], side
        self.im = None

    def __getstate__(self):                                      # small to send: it's drawn again where it's needed
        return {"what": self.what, "im": None}

    def _draw(self):
        from PIL import Image, ImageDraw

        lines, slots, side = self.what
        xy = np.concatenate([lines.reshape(-1, 2), *[x + side * np.array([[-1, -1], [1, 1]]) for x, _ in slots]])
        self.lo, hi = xy.min(0) - 0.012, xy.max(0) + 0.012
        w, h = np.ceil((hi - self.lo) / self.DOT).astype(int)
        im = Image.new("RGB", (int(w), int(h)), (236, 236, 232))
        d, at = ImageDraw.Draw(im), lambda p: tuple(((np.asarray(p) - self.lo) / self.DOT * [1, -1] + [0, h]).tolist())       # noqa: E731
        for a, b in lines:
            d.line([at(a), at(b)], fill=(25, 25, 25), width=3)
        for x, owner in slots:
            c = [at(x + side / 2 * np.array(s)) for s in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
            d.line(c, fill=(70, 70, 70), width=1)
            d.text(at(x + [-0.012, 0.002]), f"player {owner}", fill=(128, 128, 128))
        c = np.zeros(2)
        for v in ([0.005, 0], [0, 0.005]):
            d.line([at(c - v), at(c + v)], fill=(60, 60, 60), width=1)
        self.im, self.h = im, int(h)

    def photo(self, T, fov: float, size: tuple, shapes: list = (), hides: np.ndarray | None = None, centre=(0.0, 0.0), table=(120, 112, 104), fine: int = 2):
        """(rows, columns, 3): seen by a camera at ``T`` (x right, y up, looking along -z). ``shapes``: over it, as ``PretendCam.show``'s;
        ``hides``: what the camera's own fingers cover; ``centre``: (px) how far the lens's middle is from the picture's."""
        import math

        from PIL import Image, ImageDraw

        if self.im is None:
            self._draw()
        W, H = fine * size[0], fine * size[1]
        f, T = H / 2 / math.tan(math.radians(fov / 2)), np.asarray(T, float)
        R, c = T[:3, :3], T[:3, 3]
        # picture (column, row) -> a ray -> the table -> the drawing
        ray = R @ np.array([[1 / f, 0, -(W / 2 + fine * centre[0]) / f], [0, -1 / f, (H / 2 + fine * centre[1]) / f], [0, 0, -1.0]])
        floor = np.array([-c[2] * ray[0] + c[0] * ray[2], -c[2] * ray[1] + c[1] * ray[2], ray[2]])                           # x, y on the table, over w
        k = 1 / self.DOT
        M = np.array([k * (floor[0] - self.lo[0] * floor[2]), -k * (floor[1] - self.lo[1] * floor[2]) + self.h * floor[2], floor[2]])
        M = M / M[2, 2]
        im = self.im.transform((W, H), Image.Transform.PERSPECTIVE, M.ravel()[:8].tolist(), Image.Resampling.BILINEAR, fillcolor=tuple(table))
        if shapes:
            d = ImageDraw.Draw(im)
            for pts, rgb in shapes:
                d.polygon([(fine * (u + centre[0]), fine * (v + centre[1])) for u, v in pts], fill=tuple(rgb))
        a = np.asarray(im.reduce(fine) if fine > 1 else im)
        if hides is not None:
            m = np.asarray(Image.fromarray((hides * 255).astype(np.uint8)).resize(size, Image.Resampling.BILINEAR)) > 127
            a = np.where(m[..., None], np.uint8(28), a)
        return a
