"""A cube from pocket to pocket on the stand-in, by ``fourarms/plan.py``'s ways, checked by the guards: what's sent, what's said, what's refused."""

import numpy as np
import pytest

from edwin_real import model as M
from edwin_real import move, others, pretend
from edwin_real.guards import Refused
from edwin_real.place import Place, nominal
from fourarms import board as B
from fourarms import plan

DEG = M.DEG
ARM = 4
TRUE = Place(ARM, nominal(ARM).pos + [0.006, -0.005, 0.003], nominal(ARM).yaw + 1.5 * DEG)
HERE = Place(ARM, TRUE.pos + [0.0005, 0.0004, -0.0004], TRUE.yaw, 0.001, 0.0, "a test", {1: np.zeros(3)})


@pytest.fixture(scope="module")
def pair():
    return others.Pair(True)


@pytest.fixture
def table(arm_on, pair, make_guards):
    """``with table() as (standin, link, planner, cubes)``: arm 4 with its marks done, all three where they wait, arm 1 as he left it."""
    from contextlib import contextmanager

    @contextmanager
    def f(place=HERE, at=None, **kw):
        kw.setdefault("rate", 20)
        g = make_guards()
        arms = {k: others.Seen(move.table_home(k), 0.0, ("marks", nominal(k).pos, nominal(k).yaw), others.KEEP_MARKS) for k in (2, 3)}
        arms[1] = others.Seen(plan.pose("left", 1), 1.0, ("told", nominal(1).pos, nominal(1).yaw), others.KEEP_TOLD, True, "31 Dec")
        g.others = others.Others(arms, (place.pos, place.yaw), pair)
        cubes = pretend.Cubes(dict(B.HOME if at is None else at), {ARM: TRUE})
        with arm_on(q=move.table_home(ARM), guards=g, **kw) as (s, link):
            s.grip = s._grip_to = 0.0
            cubes.join(ARM, s)
            yield s, link, move.planner(link, place), cubes

    return f


def sent(s):
    return s.calls.count("ExecuteWaypointTrajectory"), s.calls.count("SendGripperCommand")


def test_there_and_back(table):
    with table() as (s, link, pl, cubes):
        way = pl.way("blue1", "B3", dict(B.HOME))
        r = move.play(link, way, HERE, 3.0, True, pl, say=lambda *_: None)
        assert r["ok"] and r["moved"] and r["at"] == "B3" and cubes.where()["blue1"] == "B3", r
        assert np.allclose(s.q * DEG, move.table_home(ARM), atol=0.5 * DEG) and s.grip < 0.05 and move.away(ARM, link) == ""
        assert link.guards.margin == 0.050 and r["lowest_mm"] > 5, "the guards' margin didn't come back up"
        at = {**B.HOME, "blue1": "B3"}
        r = move.play(link, pl.way("blue1", "4-1", at, link.read().q), HERE, 3.0, True, pl, say=lambda *_: None)
        assert r["ok"] and cubes.where() == B.HOME


def test_it_neither_taps_nor_spins(table):
    """There, to the pocket, back, and that's all. The forearm and the hand stay turned about as they are where the arm waits, the camera with them."""
    with table() as (s, link, pl, cubes):
        for cube, end in (("blue1", "B3"), ("blue5", "E1"), ("blue3", "A5")):
            way = pl.way(cube, end, dict(B.HOME))
            assert [leg.name for leg in way.legs] == ["to the cube", "to the pocket", "back"]
            away = [np.abs(leg.q - pl.wait)[:, [3, 5]] for leg in way.legs]
            assert max(a[-1].max() for a in away) < plan.SPIN[0] and max(a.max() for a in away) < plan.SPIN[0] + 20 * DEG and not way.spins
        names = [leg.name for leg in pl.way("blue1", "B3", dict(B.HOME), touch=True).legs]
        assert names[:3] == ["to the cube", "to the pocket", "up"] and "onto the cube" in names and names[-1] == "back"


def test_a_tap_for_who_asks(table):
    with table() as (s, link, pl, cubes):
        r = move.play(link, pl.way("blue1", "B3", dict(B.HOME), touch=True), HERE, 3.0, True, pl, say=lambda *_: None)
        assert r["ok"] and cubes.where()["blue1"] == "B3" and s.grip < 0.05 and move.away(ARM, link) == ""


def test_fingers_that_do_not_open_over_the_pocket(table):
    """It stays down there and says so: where it waits, they'd let the cube fall from 30 cm once they open."""
    with table() as (s, link, pl, cubes):
        ask = link.gripper
        link.gripper = lambda ratio: {"at": s.grip, "mm": 35.0, "holds": True} if cubes.held and ratio < s.grip else ask(ratio)
        r = move.play(link, pl.way("blue1", "B3", dict(B.HOME)), HERE, 3.0, True, pl, say=lambda *_: None)
        assert not r["ok"] and "didn't open over B3" in r["reason"] and (r["at"], r["near"], r["holding"]) == (None, "B3", True)
        assert cubes.held and np.linalg.norm(move.hand_at(HERE, s.q * DEG)[:2] - B.POCKETS["B3"]) < 25


def test_without_go_it_only_checks(table):
    with table(go=False) as (s, link, pl, cubes):
        r = move.play(link, pl.way("blue1", "B3", dict(B.HOME)), HERE, 3.0, True, pl, say=lambda *_: None)
        assert r["ok"] and not r["moved"] and "NOT sent" in r["reason"] and sent(s) == (0, 0)


def test_near_the_table_only_once_it_is_measured(table):
    with table(place=nominal(ARM)) as (s, link, pl, cubes):
        with pytest.raises(Refused, match="touch the marks first"):
            move.play(link, pl.way("blue1", "B3", dict(B.HOME)), nominal(ARM), 3.0, True, pl)
        assert sent(s) == (0, 0)


def test_a_base_lower_than_its_marks_say_is_refused(table):
    """The ways are checked again by the guards, whose table is the marks': 12 mm lower, they say no before the first part is sent."""
    low = Place(ARM, HERE.pos - [0, 0, 0.012], HERE.yaw, 0.001, 0.0, "", HERE.marks)
    with table() as (s, link, pl, cubes):
        with pytest.raises(Refused, match="the table"):
            move.play(link, pl.way("blue1", "B3", dict(B.HOME)), low, 3.0, True, pl)
        assert sent(s) == (0, 0)


def test_it_starts_where_the_arm_is(table):
    with table() as (s, link, pl, cubes):
        way = pl.way("blue1", "B3", dict(B.HOME))
        s.q = s.q + [3, 0, 0, 0, 0, 0]
        with pytest.raises(Refused, match="from where the arm is"):
            move.play(link, way, HERE, 3.0, True, pl)
        assert sent(s) == (0, 0)


def test_nothing_in_the_fingers(table):
    with table(at={k: v for k, v in B.HOME.items() if k != "blue1"}) as (s, link, pl, cubes):
        r = move.play(link, pl.way("blue1", "B3", dict(B.HOME)), HERE, 3.0, True, pl, say=lambda *_: None)
        assert not r["ok"] and "closed on nothing" in r["reason"] and r["at"] == "4-1"
        assert np.allclose(s.q * DEG, move.table_home(ARM), atol=0.6 * DEG) and s.grip < 0.05


@pytest.mark.parametrize("after, at", [(0.4, "4-1"), (4.0, None)])
def test_a_cube_that_slips(table, after, at):
    """Just over its pocket it falls back in; on the way it lies somewhere, and it says near which pocket. The arm goes back either way."""
    with table() as (s, link, pl, cubes):
        cubes.slips = [after]
        rest = {c: p for c, p in B.HOME.items() if c != "blue1"}
        r = move.play(link, pl.way("blue1", "C3", dict(B.HOME)), HERE, 3.0, True, pl, rest, say=lambda *_: None)
        assert not r["ok"] and "slipped" in r["reason"] and r["at"] == at and r["near"] in B.POCKETS
        assert (cubes.where()["blue1"] == "4-1") == (at == "4-1")
        assert np.allclose(s.q * DEG, move.table_home(ARM), atol=0.6 * DEG) and s.grip < 0.05


def test_why_an_arm_does_not_wait(table):
    with table() as (s, link, pl, cubes):
        assert move.away(ARM, link) == ""
        s.grip = s._grip_to = 0.7
        assert "fingers closed" in move.away(ARM, link)
        s.grip = s._grip_to = 0.0
        s.q = s.q + [0, 0, 5, 0, 0, 0]
        assert "isn't where it waits" in move.away(ARM, link)


def test_out_of_the_way_and_back_over_the_board(table):
    """Behind its base its fingers have to be closed, where it waits they're open: they move where they have room."""
    with table() as (s, link, pl, cubes):
        move.go_aside(link, ARM, 3.0)
        assert np.allclose(s.q * DEG, plan.pose("aside", ARM), atol=0.5 * DEG) and s.grip > 0.95
        move.go_home(link, ARM, 3.0)
        assert move.away(ARM, link) == ""


def test_what_it_holds_does_not_fall_from_up_there(table):
    """A game stopped with a cube in the fingers. Over the board they'd let it fall from 30 cm: they stay closed, and it says so."""
    with table() as (s, link, pl, cubes):
        link.say = lambda *_: None
        way = pl.way("blue1", "B3", dict(B.HOME))
        with move.near_the_table(link, HERE, 0.0):
            todo, _ = move.prepare(link, way, 3.0, link.read().q)
            link.gripper(plan.ratio(way.fingers))
            link.follow(todo[0][0], 3.0)
            assert link.gripper(M.grip_for(plan.SIDE - move.SQUEEZE))["holds"] and cubes.held
            up = way.legs[1].q[:40]
            link.follow(move.Path(np.arange(len(up)) * 1e-2, up, "up"), 3.0)
        for f in (move.go_home, move.go_aside):
            with pytest.raises(Refused, match="something between its fingers"):
                f(link, ARM, 3.0)
            assert cubes.held and s.grip > 0.5
