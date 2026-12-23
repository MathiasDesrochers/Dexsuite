"""The clip recorder of ``SimMirror`` on a stand-in table (no Genesis): frames go to the file, none stay in memory, and the
clip plays even when a move raises."""

import gc
import sys
import types
import weakref

import numpy as np
import pytest

imageio = pytest.importorskip("imageio")


class Frame(np.ndarray):
    """An array we can count: how many are still alive."""


class FakeTable:
    def __init__(self):
        self.world = types.SimpleNamespace(recorders=[], dt=0.01)
        self.log, self.alive, self.most_alive, self.k = [], weakref.WeakSet(), 0, 0

    def render(self, cam):
        f = np.full((48, 64, 3), self.k % 255, np.uint8).view(Frame)
        self.alive.add(_Tag(f))
        return f


class _Tag:
    """Lives as long as its frame does."""

    def __init__(self, frame):
        frame.tag = self


def _mirror(monkeypatch, path, fail_at=None):
    tab, n = FakeTable(), [0]

    def do_move(arm, piece, to):
        n[0] += 1
        for i in range(100):
            tab.k += 1
            for f in tab.world.recorders:
                f(tab.k)
            tab.most_alive = max(tab.most_alive, len(tab.alive))
            if n[0] == fail_at and i == 50:
                raise RuntimeError("the arm broke")
        return {"ok": True, "reason": "done"}

    api = types.SimpleNamespace(load=lambda *a, **k: tab, do_move=do_move,
                                get_state=lambda: {"pieces": [], "places": []})
    pkg = types.ModuleType("edwin_sim")
    pkg.api = api
    monkeypatch.setitem(sys.modules, "edwin_sim", pkg)
    from edwin_game.sim import SimMirror

    return tab, SimMirror("fake", {}, 0, record=str(path))


def test_clip_is_written_as_it_comes(monkeypatch, tmp_path):
    tab, sim = _mirror(monkeypatch, tmp_path / "a.mp4")
    with sim:
        for _ in range(5):
            assert sim.do(1, "p", "x")["ok"]
    gc.collect()
    assert sim.n_frames == 125 and tab.most_alive <= 2
    assert sum(1 for _ in imageio.get_reader(str(tmp_path / "a.mp4"))) == 125
    sim.close()                                  # twice is fine


def test_clip_plays_when_a_move_raises(monkeypatch, tmp_path):
    tab, sim = _mirror(monkeypatch, tmp_path / "b.mp4", fail_at=2)
    with pytest.raises(RuntimeError):
        with sim:
            sim.do(1, "p", "x")
            sim.do(1, "p", "y")
    assert sim.n_frames > 25
    assert sum(1 for _ in imageio.get_reader(str(tmp_path / "b.mp4"))) == sim.n_frames
