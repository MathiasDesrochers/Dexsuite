"""The drawn table: each seat gets its own arm's picture, and a cube that moves is simply at its new place.

One computer needs one painter for all its games: MuJoCo draws from one thread. Nothing here needs a graphics card.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from fourarms import arm as A
from fourarms import board as B
from fourarms import scene
from fourarms.tables import Camera, Picture, TextTable

MM = scene.MM
SHOWN = (0, 2)                                                # the groups that are drawn
CV = np.diag([1.0, -1.0, -1.0])                              # MuJoCo's cameras look along -z with y up, this package's along z with y down


def lens(high: int = A.PICTURE[1], wide: int = A.PICTURE[0]) -> np.ndarray:
    """The camera's 3 x 3 matrix. A pixel's middle has whole numbers."""
    f = high / 2 / np.tan(np.radians(A.FOV_V / 2))
    return np.array([[f, 0, wide / 2 - 0.5], [0, f, high / 2 - 0.5], [0, 0, 1.0]])


def seen_from(seat: int, image: np.ndarray, K: np.ndarray, at, axes) -> Picture:
    """A MuJoCo camera's image as a Picture, turned upright: what is near the seat is at the bottom. ``at``, ``axes``: the camera's place and turn."""
    R = CV @ np.asarray(axes, float).reshape(3, 3).T
    x, y, _ = B.BASES[seat]
    if (R @ np.array([-x, -y, 0.0]))[1] > 0:                 # "away" points down: the camera hangs upside down
        h, w = image.shape[:2]
        R = np.diag([-1.0, -1.0, 1.0]) @ R
        K = np.array([[K[0, 0], 0, w - 1 - K[0, 2]], [0, K[1, 1], h - 1 - K[1, 2]], [0, 0, 1.0]])
        image = image[::-1, ::-1]
    return Picture(np.ascontiguousarray(image), Camera(K, R, -R @ (np.asarray(at, float) / MM)))


class Painter:
    """Draws the table as it is for one seat. Every call runs on the one thread that owns the drawing."""

    _thread = None
    _made: dict = {}
    _lock = threading.Lock()

    @classmethod
    def of(cls, game: str, signs: bool, helped: bool) -> "Painter":
        """The painter of this kind of table; it's made once."""
        with cls._lock:
            cls._thread = cls._thread or ThreadPoolExecutor(1, thread_name_prefix="painter")
            k = (game, signs, helped)
            if k not in cls._made:
                cls._made[k] = cls._thread.submit(cls, *k).result()
            return cls._made[k]

    def __init__(self, game: str, signs: bool, helped: bool):
        scene.gl()
        import mujoco

        self.mj = mujoco
        self.m = scene.compiled(scene.build(game, signs))
        self.d = mujoco.MjData(self.m)
        self.helped = helped
        self.cube = {c: int(self.m.body_mocapid[self.m.body(c).id]) for c in B.CUBES}
        self.joints = {s: [int(self.m.joint(f"{s} {n}").qposadr[0]) for n in A.JOINTS + A.FINGERS] for s in B.SEATS}
        self.pose = {s: {"wait": (scene.poses("still" if helped and s == 1 else "wait")[s], A.GRIP_CLOSED), "look": (scene.poses("look")[s], A.GRIP_OPEN)} for s in B.SEATS}
        self.K = lens()
        self.options = mujoco.MjvOption()
        self.options.geomgroup[:] = [k in SHOWN for k in range(len(self.options.geomgroup))]
        self.options.sitegroup[:] = 0
        self.renderer = renderer(self.m)

    def stand(self, looking: int | None) -> None:
        for s in B.SEATS:
            q, g = self.pose[s]["look" if s == looking else "wait"]
            self.d.qpos[self.joints[s]] = [*q, *A.finger_angles(g)]

    def put(self, where: dict[str, str]) -> None:
        for c, p in where.items():
            x, y = B.POCKETS[p]
            self.d.mocap_pos[self.cube[c]] = (x * MM, y * MM, B.CUBE / 2 * MM)

    def _look(self, seat: int, where: dict[str, str]) -> Picture:
        self.stand(seat)
        self.put(where)
        self.mj.mj_forward(self.m, self.d)
        k = self.m.camera(f"look {seat}").id
        self.renderer.update_scene(self.d, k, self.options)
        return seen_from(seat, self.renderer.render().copy(), self.K, self.d.cam_xpos[k], self.d.cam_xmat[k])

    def look(self, seat: int, where: dict[str, str]) -> Picture:
        return self._thread.submit(self._look, seat, dict(where)).result()


def renderer(model, high: int = A.PICTURE[1], wide: int = A.PICTURE[0]):
    """MuJoCo's renderer, or what to do when this computer can't draw."""
    import mujoco

    try:
        return mujoco.Renderer(model, high, wide)
    except Exception as e:
        raise SystemExit(f"This computer can't draw the table ({type(e).__name__}: {str(e)[:150]}).\nOn Linux without a screen: sudo apt install libegl1 libgl1-mesa-dri, "
                         "or libosmesa6 and MUJOCO_GL=osmesa.\n--table text needs no drawing.") from None


class DrawnTable(TextTable):
    def __init__(self, game: str = "connect5", plates: str = "signs", helped: bool = False, **_):
        super().__init__(helped=helped)
        self.painter = Painter.of(game, game == "meeting" and plates == "signs", helped)

    def picture(self, seat: int) -> Picture:
        return self.painter.look(seat, self.where())


__all__ = ["DrawnTable", "Painter"]
