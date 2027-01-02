"""The show for a video (``show.py``), on pretend arms: nothing real."""

from __future__ import annotations

import json
import os

import pytest

from edwin_real import home_folder, partgrid, show
from edwin_real.__main__ import main
from fourarms import board as B


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path / "home"))


@pytest.mark.parametrize("gone", ["", "A", "B", "C", "D"])
def test_every_cube_has_a_cell_of_its_own_on_the_pieces_that_are_there(gone):
    at, there = show.starts(3), "".join(x for x in partgrid.WHOLE if x not in gone)
    to = show.cells(at, there, "3-3")
    assert len(at) == 12 and set(to) == set(at) and len(set(to.values())) == 12
    assert all(partgrid.piece_of(c) in there for c in to.values())
    assert ("C3" in to.values()) == (partgrid.piece_of("C3") in there) and (to["orange8"] == "C3" or "C3" not in to.values())


def test_the_hands_take_arm_1s_cubes():
    assert {show.hand(p) for p in B.HOME.values()} == {2, 3, 4} and [show.hand(f"1-{k}") for k in (1, 2, 3)] == [2, 2, 3]


def test_there_and_back(home, capsys):
    assert main("show --each 1 --missing D --no-look".split()) == 0
    said = capsys.readouterr().out
    assert "8 of 8" in said and "nothing real" in said
    with open(os.path.join(home_folder(), "show_pretend.json")) as f:
        assert json.load(f)["at"] == show.starts(1)


def test_back_after_a_stop(home, capsys):
    with pytest.raises(SystemExit, match="nothing to bring back"):
        main("show --back".split())
    with open(os.path.join(home_folder(), "show_pretend.json"), "w") as f:
        json.dump({"at": {"orange1": "C2", "blue1": "4-1"}, "home": {"orange1": "2-1", "blue1": "4-1"}, "white": ""}, f)
    assert main("show --back --no-look".split()) == 0
    said = capsys.readouterr().out
    assert "1 of 1: C2 to 2-1" in said and "orange1 to" not in said


def test_the_fast_film_has_only_the_moves(tmp_path):
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    with av.open(str(tmp_path / "camera_table_120000.mp4"), "w") as out, open(tmp_path / "camera_table_120000.times", "w") as times:
        s = out.add_stream("libx264", rate=15)
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        for k in range(15 * 20):
            for p in s.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), k % 255, np.uint8), format="rgb24")):
                out.mux(p)
            times.write(f"{1000 + k / 15:.3f}\n")
        for p in s.encode():
            out.mux(p)
    path = show.faster(str(tmp_path), [(1002.0, 1008.0), (1011.0, 1017.0)], 4.0)
    with av.open(path) as film:
        n = sum(1 for _ in film.decode(video=0))
    assert 86 <= n <= 92                                         # 12 s of moves, 4 times as fast, 30 pictures a second
