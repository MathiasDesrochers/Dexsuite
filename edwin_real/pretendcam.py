"""Pretend cameras: the same face as ``webcam.Webcam``, for tests and dry games.

Each one draws its seat and the time in its picture, for people and as a row of black and white squares that ``read_code``
reads back: a picture from another camera, or an old one, shows. ``Drawn`` draws the table for them as it truly is, with the
pretend arms and the cubes where they are.
"""

from __future__ import annotations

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

    def photo(self, rgb: np.ndarray):
        """What it sees from now on: a picture ``Drawn`` made."""
        from PIL import Image

        a = np.asarray(rgb, np.uint8)
        self.base = a if a.shape[:2] == self.size[::-1] else np.asarray(Image.fromarray(a).resize(self.size))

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
class Drawn:
    """The table as ``fourarms/scene.py`` draws it, with the pretend arms where they truly are and the cubes where they truly lie, seen by any arm's
    camera. All of it is drawn on one thread (MuJoCo wants that)."""

    def __init__(self, game: str = "connect5"):
        from fourarms.drawn import Painter

        self._run, self.game = lambda f, *a: Painter.thread().submit(f, *a).result(), game
        self._run(self._make, game)

    def _make(self, game):
        import mujoco

        from fourarms import arm as A
        from fourarms import board as B
        from fourarms import scene

        scene.gl()
        spec = scene.build(game, False, helped=True)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 2000, 1160
        self.mj, self.A, self.m = mujoco, A, spec.compile()
        self.d = mujoco.MjData(self.m)
        self.cube = {c: int(self.m.body_mocapid[self.m.body(c).id]) for c in B.CUBES}
        self.joints = {s: [int(self.m.joint(f"{s} {n}").qposadr[0]) for n in A.JOINTS + A.FINGERS] for s in B.SEATS}
        self.base = {s: int(self.m.body_rootid[self.m.body(f"{s} {A.HAND}").id]) for s in B.SEATS}
        self.was = {s: (self.m.cam_pos[self.m.camera(f"eye {s}").id].copy(), self.m.cam_quat[self.m.camera(f"eye {s}").id].copy()) for s in B.SEATS}
        self.options = mujoco.MjvOption()
        self.options.geomgroup[:] = [k in (0, 2) for k in range(len(self.options.geomgroup))]
        self.options.sitegroup[:] = 0
        self.renderers: dict = {}

    def photo(self, seat: int, arms: dict, cubes: dict, size: tuple = (1280, 720), fov: float = 42.0, lens=(0, 0), held=None) -> np.ndarray:
        """``arms``: {arm: (joints (rad), Kinova's finger ratio, its base's place (m), its turn (rad))}. ``cubes``: {cube: its middle (mm)}, those not
        named are off the table. ``lens``: whole px from the picture's middle to the lens's. ``held``: (4, 4), how the camera sits in its holder."""
        return self._run(self._photo, seat, arms, cubes, tuple(size), fov, lens, held)

    def _photo(self, seat, arms, cubes, size, fov, lens, held):
        import math

        from fourarms import drawn
        from fourarms.drawn import renderer

        if self.m is None:                                                          # closed since: made again
            self._make(self.game)
        for s, (q, grip, pos, yaw) in arms.items():
            self.d.qpos[self.joints[s]] = [*q, *self.A.finger_angles(self.A.GRIP_OPEN + grip * (self.A.GRIP_CLOSED - self.A.GRIP_OPEN))]
            self.m.body_pos[self.base[s]], self.m.body_quat[self.base[s]] = pos, (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        for c, k in self.cube.items():
            self.d.mocap_pos[k] = np.asarray(cubes[c], float) / 1000 if c in cubes else (0, 0, -1)
        k, edge = self.m.camera(f"eye {seat}").id, int(max(abs(v) for v in lens))
        pos, quat = self.was[seat]
        if held is not None:
            R = np.zeros(9)
            self.mj.mju_quat2Mat(R, quat)
            pos, quat = pos + R.reshape(3, 3) @ held[:3, 3], np.array(self.A.quat(R.reshape(3, 3) @ held[:3, :3]))
        self.m.cam_pos[k], self.m.cam_quat[k] = pos, quat
        wide, high = size[0] + 2 * edge, size[1] + 2 * edge
        self.m.cam_fovy[k] = 2 * math.degrees(math.atan(math.tan(math.radians(fov / 2)) * high / size[1]))
        self.mj.mj_forward(self.m, self.d)
        if (wide, high) not in self.renderers:
            while len(self.renderers) > 1:                                          # each holds some 250 MB where the processor draws
                old = self.renderers.pop(next(iter(self.renderers)))
                old.close()
                drawn._ends[:] = [f for f in drawn._ends if getattr(f, "__self__", None) is not old]
            self.renderers[wide, high] = renderer(self.m, high, wide)
        r = self.renderers[wide, high]
        r.update_scene(self.d, k, self.options)
        a = r.render()
        x, y = edge - int(lens[0]), edge - int(lens[1])
        return np.ascontiguousarray(a[y:y + size[1], x:x + size[0]])

    def close(self):
        """Its memory goes back. The next picture, if there is one, makes it again."""
        from fourarms import drawn

        def end():
            while self.renderers:
                r = self.renderers.popitem()[1]
                r.close()
                drawn._ends[:] = [f for f in drawn._ends if getattr(f, "__self__", None) is not r]           # what's closed when the program ends
            self.m = self.d = None

        self._run(end)

    def camera(self, seat: int) -> np.ndarray:
        """(4, 4): where that arm's camera was in the last picture."""
        k, T = self.m.camera(f"eye {seat}").id, np.eye(4)
        T[:3, :3], T[:3, 3] = self.d.cam_xmat[k].reshape(3, 3), self.d.cam_xpos[k]
        return T


class Eyes:
    """The cameras of a pretend table, for the code that asks ``cameras.Cameras``: each picture is drawn when it's asked for, from where the pretend arm's
    hand truly is at that moment, with the cubes where they truly lie."""

    def __init__(self, game: str, standins: dict, places: dict, cubes, arm1_q, seed: int = 0):
        self.standins, self.places, self.cubes, self.arm1_q = standins, places, cubes, np.asarray(arm1_q, float)
        self.drawn, self.rng, self.n = Drawn(game), np.random.default_rng(seed), 0
        self.hands = {a: _slightly(self.rng) for a in (1, *standins)}               # how each camera sits in its holder
        self.blind: set = set()                                                     # cameras that give nothing

    def size(self, seat) -> tuple:
        return (1920, 1080) if seat == 1 else (1280, 720)

    def take(self, seat, wait: float = 0.0):
        from edwin_real import model
        from edwin_real.cameras import Shot
        from edwin_real.place import told
        from edwin_real.webcam import CameraError

        if seat in self.blind:
            raise CameraError(f"camera {seat} gives no picture")
        asked = time.time()
        arms = {a: (s.q * model.DEG, s.grip, self.places[a].pos, self.places[a].yaw) for a, s in self.standins.items()} | {1: (self.arm1_q, 1.0, *told(1))}
        rgb = self.drawn.photo(seat, arms, self.cubes.at, self.size(seat), held=self.hands[seat])
        self.n += 1
        return Shot(rough(rgb, self.rng), seat, asked, time.time(), {"n": self.n})

    def state(self) -> dict:
        return {str(a): {"state": "on"} for a in self.hands}

    def close(self):
        self.drawn.close()


def _slightly(rng, turn: float = 0.5, by: float = 0.001) -> np.ndarray:
    """(4, 4): a camera in its holder, up to half a degree and a millimetre off."""
    from edwin_real.boardfind import turned

    return turned(np.eye(4), np.r_[rng.uniform(-turn, turn, 3) * np.pi / 180, rng.uniform(-by, by, 3)])


def standing(arms: dict | None = None) -> dict:
    """For ``Drawn.photo``: every arm where the board has it, waiting, its fingers open; ``arms``: {arm: (joints (rad), finger ratio)} of those that
    don't, or with (base's place (m), its turn (rad)) too. Arm 1 stands as its plan has it, its fingers closed."""
    from edwin_real.place import told
    from fourarms import plan
    from fourarms.board import SEATS

    return {a: ((*x, *told(a)) if len(x) == 2 else tuple(x)) for a in SEATS for x in [(arms or {}).get(a, (plan.pose("still", a), 1.0) if a == 1 else (plan.pose("look", a), 0.0))]}


def rough(rgb: np.ndarray, rng, noise: float = 3.0, soft: float = 0.7) -> np.ndarray:
    """A picture as a real camera gives it: not quite sharp, not quite the right light and colour, noisy."""
    from PIL import Image, ImageFilter

    a = np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(soft)), np.float32)
    h, w = a.shape[:2]
    slope = rng.uniform(-0.12, 0.12, 2)
    light = rng.uniform(0.75, 1.08) * (1 + slope[0] * np.linspace(-1, 1, w)[None, :, None] + slope[1] * np.linspace(-1, 1, h)[:, None, None])
    a = a * light * rng.uniform(0.94, 1.06, 3) + rng.normal(0, noise, a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)
