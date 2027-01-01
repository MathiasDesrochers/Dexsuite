"""What a player gets on the real table (``RealTable.picture``), on pretend arms and drawn cameras: one picture for the four, each from its own side, and
the camera's own photo beside it in the log."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import can_draw  # noqa: E402

from edwin_real import boardfind, eye  # noqa: E402
from edwin_real.table import RealTable, Setup  # noqa: E402
from fourarms import board as B  # noqa: E402
from fourarms import camera, screen  # noqa: E402
from fourarms.log import Log, read  # noqa: E402
from fourarms.play import Game  # noqa: E402
from fourarms.settings import Settings  # noqa: E402

pytestmark = pytest.mark.skipif(not can_draw(), reason="this PC can't draw")


def common(seat) -> boardfind.Found:
    """The common camera, in ``boardfind``'s words."""
    c, T = camera.common(seat), np.eye(4)
    T[:3, :3], T[:3, 3] = c.R.T @ np.diag([1, -1, -1]), c.eye / 1000
    return boardfind.Found(T, boardfind.fov_of(camera.ZOOM, camera.SIZE[1]), (0, 0), 1, 0, camera.SIZE, tuple(np.array(camera.AXIS) + 0.5 - np.array(camera.SIZE) / 2))


def test_one_picture_for_the_four(tmp_path):
    t = RealTable("connect5", setup=Setup(say=lambda *_: None))
    try:
        g = Game(Settings(game="connect5", table="pictures", team="colours"), t, lambda *_: None, 0, Log(str(tmp_path), "0000"))
        g.head()
        g.before, grid = t.where(), boardfind.Grid()
        for seat in B.SEATS:
            p, size = t.picture(seat), (1080, 1920, 3) if seat == 1 else (720, 1280, 3)
            assert p.image.shape == (*camera.SIZE[::-1], 3) and p.raw.shape == size and p.real and p.camera is camera.common(seat)
            assert boardfind.shifted(p.image, grid, common(seat)) < 2.0, "the grid isn't where the common camera has it"
            turn = g.look(seat)
            assert turn.image.shape == p.image.shape and turn.raw.shape == size
            g.record(turn, "C3", [], "placed")
            kept, now = read(os.path.join(tmp_path, "games", "0000.jsonl"))[-1], screen.state(str(tmp_path))["seats"][seat]
            assert now["picture"] == kept["picture"]["file"] and now["photo"] == kept["camera_picture"]["file"]
            assert all(os.path.exists(os.path.join(tmp_path, kept[k]["file"])) for k in ("picture", "camera_picture"))
        t.cams.arm1_q = t.cams.arm1_q + [0, 0.0026, 0, 0, 0, 0]                                     # arm 1 sinks by less than stops a game: 0.15 degrees
        assert boardfind.shifted(t.picture(1).image, grid, common(1)) < 2.0
        assert 2.0 < t.watch.last < eye.SHIFT
    finally:
        t.close()
