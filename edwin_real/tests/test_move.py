"""do_move on the stand-in, planned by the sim's planner for a base that stands where the marks said."""

import json

import numpy as np
import pytest

from edwin_real import model as M
from edwin_real import move
from edwin_real.guards import Refused
from edwin_real.move import Block, RealTable
from edwin_real.paths import legs
from edwin_real.place import Place, nominal

DEG = M.DEG
HERE = Place(1, np.array([0.006, -0.305, 0.003]), 92.0 * DEG, 0.001, 0.0, "a test", {1: np.zeros(3)})


@pytest.fixture(scope="module")
def pl():
    return move.planner(HERE)


@pytest.fixture
def table(arm_on, pl):
    from contextlib import contextmanager

    @contextmanager
    def f(place=HERE, block=0.040, **kw):
        kw.setdefault("q", M.HOME)
        kw.setdefault("rate", 20)
        with arm_on(block=block, **kw) as (s, link):
            t = RealTable({1: link}, {1: place}, {"red1": Block("C2")}, say=lambda *_: None)
            t._planners[1] = pl
            yield s, t

    return f


def test_the_first_pick_and_place_touches_nothing_but_the_block(pl):
    """The sheet's check 4, in the sim's model, on the points that are really sent."""
    b = {"red1": Block("C2")}
    d = move.plan_move(pl, "red1", b, "C4", M.HOME)
    c = move.contacts(pl, d, b)
    assert c["looked"] > 300 and c["hits"] == []
    assert np.allclose(c["block_off_mm"], [0, 0, 1.5], atol=0.6)
    assert max(c["joint_deg_s"]) <= 10.1 and c["hand_mm_s"] <= 50.5
    assert (np.array(c["accel_deg_s2"]) * DEG <= M.ACCEL).all()


def test_that_check_can_fail(pl):
    """The same path with the block 15 mm away from its spot: the fingers come down on it."""
    b = {"red1": Block("C2")}
    d = move.plan_move(pl, "red1", b, "C4", M.HOME)
    real = move.solid
    try:
        move.solid = lambda x, h=0.0: _moved(real(x, h), [0.015, 0.015, 0])
        assert any("red1" in w for _, _, hit in move.contacts(pl, d, b)["hits"] for w in hit)
    finally:
        move.solid = real


def _moved(s, by):
    s.pos = s.pos + np.asarray(by, float)
    return s


def test_do_move(table):
    with table() as (s, t):
        r = t.do_move(1, "red1", "C4")
        assert r["ok"] and r["moved"], r
        assert t.blocks["red1"].at == "C4" and np.allclose(s.q * DEG, M.HOME, atol=0.5 * DEG)
        assert s.calls.count("ExecuteWaypointTrajectory") == 3 and s.calls.count("SendGripperCommand") == 3
        assert t.links[1].guards.margin == 0.050, "the guards' margin didn't come back up"
        r = t.do_move(1, "red1", "C2")                                # and back
        assert r["ok"] and t.blocks["red1"].at == "C2"


def test_high_and_without_a_block(table):
    with table(block=None, place=nominal(1)) as (s, t):               # high over the table: no marks needed
        t._planners.clear()
        r = t.do_move(1, "red1", "C4", height=0.15, with_block=False)
        assert r["ok"] and r["lowest_mm"] > 100 and t.blocks["red1"].at == "C2"


def test_near_the_table_only_once_it_is_measured(table):
    with table(place=nominal(1)) as (s, t):
        t._planners.clear()
        r = t.do_move(1, "red1", "C4")
        assert not r["ok"] and "touch the marks first" in r["reason"] and not r["moved"]
        assert "ExecuteWaypointTrajectory" not in s.calls and "SendGripperCommand" not in s.calls


def test_without_go_it_only_checks(table):
    with table(go=False) as (s, t):
        r = t.do_move(1, "red1", "C4")
        assert r["ok"] and not r["moved"] and "NOT sent" in r["reason"]
        assert "ExecuteWaypointTrajectory" not in s.calls


def test_nothing_in_the_fingers(table):
    with table(block=None) as (s, t):
        r = t.do_move(1, "red1", "C4")
        assert not r["ok"] and "closed on nothing" in r["reason"] and t.blocks["red1"].at == "C2"
        assert np.allclose(s.q * DEG, M.HOME, atol=0.6 * DEG) and s.grip < 0.5


def test_something_else_in_the_fingers(table):
    with table(block=0.055) as (s, t):
        t.blocks["red1"] = Block("C2", 0.040)
        r = t.do_move(1, "red1", "C4")
        assert not r["ok"] and "the piece is 40 wide" in r["reason"]


def test_what_is_refused_before_moving(table):
    with table() as (s, t):
        t.blocks["red2"] = Block("C4")
        for a, p, to, why in ((1, "red1", "C4", "taken by red2"), (1, "red1", "Z9", "no place Z9"), (2, "red1", "C3", "arm 2"),
                              (1, "blue1", "C3", "no piece blue1"), (1, "red1", "E1", "")):
            r = t.do_move(a, p, to)
            if to != "E1":                                            # E1 may or may not be in reach
                assert not r["ok"] and why in r["reason"] and not r["moved"], r
        assert s.calls.count("ExecuteWaypointTrajectory") in (0, 3)


def test_replaying_a_file_from_elsewhere(table, pl, tmp_path):
    """The sim's file format: refused if the arm isn't at its start, or if any leg breaks a guard; else played."""
    d = move.plan_move(pl, "red1", {"red1": Block("C2")}, "C4", M.HOME)
    with table() as (s, t):
        link = t.links[1]
        s.q = (M.HOME + [3 * DEG, 0, 0, 0, 0, 0]) / DEG
        with pytest.raises(Refused, match="starts 3.0 deg from where the arm is"):
            move.replay(link, d, HERE)
        s.q = M.HOME / DEG
        low = Place(1, HERE.pos - [0, 0, 0.012], HERE.yaw, 0.001, 0.0, "", HERE.marks)      # the base 12 mm lower
        with pytest.raises(Refused, match="the table"):
            move.replay(link, d, low)
        assert "ExecuteWaypointTrajectory" not in s.calls and "SendGripperCommand" not in s.calls
        assert move.replay(link, json.loads(json.dumps(d)), HERE)["ok"]
    assert len(legs(d).legs) == 3


def test_the_drawing(pl):
    from xml.etree import ElementTree

    from edwin_real import draw

    d = move.plan_move(pl, "red1", {"red1": Block("C2")}, "C4", M.HOME)
    s = draw.svg(d, HERE)
    ElementTree.fromstring(s)
    assert s.count("from the side") == s.count("from above") == 6 and "5. Down on C4" in s
    m = draw.moments(d)
    assert [x["t"] for x in m] == sorted(x["t"] for x in m)
