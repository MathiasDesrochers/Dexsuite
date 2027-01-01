"""The real table behind the games' calls (``table.py``), on pretend arms, cubes and drawn cameras: what it does, what it refuses, when it stops."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import can_draw  # noqa: E402

from edwin_real import pretend, table  # noqa: E402
from edwin_real.table import RealTable, Setup  # noqa: E402
from fourarms import board as B  # noqa: E402
from fourarms.tables import TableStopped  # noqa: E402

draws = pytest.mark.skipif(not can_draw(), reason="this PC can't draw")


@pytest.fixture
def blind():
    """Pretend arms, nobody looks: quick."""
    said = []
    t = RealTable("connect5", setup=Setup(pictures=False, say=said.append))
    yield t
    t.close()


# ---- words, without a table
def test_what_several_cameras_say():
    a, b = {"C3": "orange", "B3": "", "A1": None}, {"C3": "orange", "B3": "blue", "A1": ""}
    v = table.put_together([a, b])
    assert v["C3"] == "orange" and v["B3"] is None and v["A1"] == "" and v["E5"] is None              # two that don't agree say nothing


def test_what_is_wrong_in_words():
    at = {"orange1": "C3", "blue1": "4-1"}
    seen = {"C3": "blue", "4-1": "blue", "D4": "orange", "E5": None}
    wrong = table.differences(seen, at)
    assert sorted(wrong) == [("C3", "orange", "blue"), ("D4", "", "orange")]
    w = table.in_words(wrong, ["E5"])
    assert "C3 should have an orange cube and has a blue cube" in w and "D4 should have nothing" in w and "what's in E5" in w


def test_who_is_who_by_colour():
    full = {p: "" for p in B.POCKETS} | {p: B.colour(c) for c, p in B.HOME.items()}
    assert table.sort_cubes(full) == B.HOME
    full[B.HOME["blue3"]], full["C3"] = "", "blue"
    got = table.sort_cubes(full)
    assert got["blue3"] == "C3" and sum(got[c] == p for c, p in B.HOME.items()) == 19
    full["D4"] = "blue"
    assert table.sort_cubes(full) is None                                                            # eleven blue ones


def test_a_speed_out_of_its_range():
    with pytest.raises(Exception, match="speed"):
        RealTable("connect5", setup=Setup(speed=9.0, pictures=False))


# ---- moves
def test_cubes_go_and_come_back(blind):
    t = blind
    a, b = t.put(4, "B3"), t.put(1, "D2")
    assert (a.arm, a.end) == (4, "B3") and b.arm in (2, 3) and b.cube in [f"blue{k}" for k in range(6, 11)], "arm 1's cubes are moved by arms 2 and 3"
    assert t.where() == t.cubes.where() and a.seconds > 0
    with pytest.raises(ValueError, match="taken"):
        t.put(2, "B3")
    with pytest.raises(ValueError, match="no such pocket"):
        t.put(2, "Z9")
    assert t.picture(4) is None                                                                      # nobody looks
    t.clear()
    assert t.where() == B.HOME == t.cubes.where() and "2 cubes put back" in t.s.say.__self__


def test_the_far_corners(blind):
    """There a hand leans the most, and holds a cube by its top edges."""
    for arm, cell in ((2, "A5"), (4, "E1"), (3, "A1")):
        assert blind.put(arm, cell).arm == arm
    blind.clear()
    assert blind.where() == B.HOME == blind.cubes.where()


def test_a_slip_is_tried_once_more_then_it_stops(blind):
    t = blind
    t.cubes.slips = [0.4]
    assert t.put(4, "B3").end == "B3" and any("Once more" in s for s in t.s.say.__self__)
    t.cubes.slips = [0.4, 0.4]
    with pytest.raises(TableStopped, match="twice: .*is in 2-"):
        t.put(2, "C4")
    assert t.where() == t.cubes.where()
    with pytest.raises(TableStopped, match="the table is stopped"):
        t.put(3, "D4")


def test_a_cube_lost_on_the_way_stops_at_once(blind):
    t = blind
    t.cubes.slips = [4.0]
    with pytest.raises(TableStopped, match="isn't in a pocket for sure: it's near"):
        t.put(4, "C3")


def test_an_arm_that_does_not_wait_stops_it(blind):
    t = blind
    t.standins[3].q = t.standins[3].q + [0, 0, 8, 0, 0, 0]
    with pytest.raises(TableStopped, match="still in .*arm 3 isn't where it waits"):
        t.put(4, "B3")


# ---- with its cameras
@draws
def test_it_looks_before_a_game_and_for_each_player(monkeypatch):
    said = []
    t = RealTable("connect5", setup=Setup(say=said.append))
    try:
        assert any("the 20 cubes are home" in s for s in said)
        p = t.picture(2)
        assert p.image.ndim == 3 and p.camera.K.shape == (3, 3)
        assert t.put(4, "B3").end == "B3"
        c = t.at["orange1"]
        t.cubes.at["orange1"][:2] = B.POCKETS["A1"]                                                  # somebody moved a cube
        with pytest.raises(TableStopped, match=f"{c} should have an orange cube and has nothing"):
            t.picture(2)
    finally:
        t.close()


@draws
def test_it_does_not_start_with_a_cube_missing(monkeypatch):
    home = dict(B.HOME)
    lost = home.pop("blue7")
    real = pretend.Cubes
    monkeypatch.setattr(pretend, "Cubes", lambda at, places: real(home, places))
    with pytest.raises(SystemExit, match=f"not started: .*aren't all home: {lost} should have a blue cube and has nothing"):
        RealTable("connect5", setup=Setup(say=lambda *_: None))


@draws
def test_nobody_moves_once_arm_1_has_sunk():
    t = RealTable("connect5", setup=Setup(say=lambda *_: None))
    try:
        t.cams.arm1_q = t.cams.arm1_q + [0, 0.02, 0, 0, 0, 0]                                        # a degree at joint 2
        with pytest.raises(TableStopped, match="Nobody moves"):
            t.put(4, "B3")
        assert t.where() == t.cubes.where() == B.HOME
    finally:
        t.close()
