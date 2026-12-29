"""Check 4: the first pick-and-place, planned and played on the stand-in, and what makes it give up."""

import json

import numpy as np
import pytest

from edwin_real.guards import Refused
from edwin_real.move import NoPlan
from edwin_real.so101 import model
from edwin_real.so101 import move as M
from edwin_real.so101 import place as P
from edwin_real.so101.move import Block, Planner, RealTable
from edwin_real.so101.paths import BadPath, from_file, to_file

DEG = model.DEG


def measured(arm=1):
    p = P.nominal(arm)
    p.marks, p.check, p.lean, p.when = {1: [0.0, 0.0, 0.0]}, 0.0, 0.0, "now"
    return p


@pytest.fixture(scope="module")
def planner():
    return Planner(measured(), {a: P.nominal(a) for a in (2, 3, 4)})


@pytest.fixture(scope="module")
def first(planner):
    b = {"red1": Block("C2")}
    m = M.plan_move(planner, "red1", b, "C4")
    return m, M.contacts(planner, m, b)


def test_the_first_move(first):
    """Check 4: nothing touched but the cube, inside speeds and limits, in the sim's model with the three others standing."""
    m, c = first
    assert c["hits"] == [] and c["looked"] > 1000
    assert max(c["joint_deg_s"]) <= 15.1 and c["hand_mm_s"] <= 50.5 and c["lowest_mm"] > 5
    assert np.abs(c["cube_off_mm"][:2]).max() < 0.5 and 0 < c["cube_off_mm"][2] < 3
    q = np.vstack([p.q for p, _ in m.legs])
    assert (q > model.LO[:5] + 3 * DEG).all() and (q < model.HI[:5] - 3 * DEG).all()
    assert np.abs(q[0] - model.HOME).max() < 1e-6 and np.abs(q[-1] - model.HOME).max() < 1e-6


def test_the_scene_does_see_contacts(planner, first):
    """So that "nothing touched" means something."""
    m, _ = first
    down = m.legs[1][0].q[-1]
    sc = planner.scene
    sc.pieces({"red1": Block("C2")}, M.places())
    assert sc.hits(down, model.CLOSED + 0.1) and not sc.hits(down, m.info["grip_start"], but="red1")
    assert any("red1" in x for x in sc.hits(down, model.CLOSED + 0.1))
    low = down + np.array([0, 6, 0, 0, 0]) * DEG
    assert any("the table" in x for x in sc.hits(low, m.info["grip_start"], but="red1"))
    across = np.array([-38, 45, -45, 0, 0]) * DEG            # reaching out over its neighbour
    assert any("arm" in x for a in np.arange(-90, 91, 10) for x in sc.hits(across * [0, 1, 1, 1, 1] + [a * DEG, 0, 0, 0, 0], 0.2))


def test_a_neighbour_cube_is_kept_clear_of(planner):
    b = {"red1": Block("C2"), "blue": Block("C3")}
    m = M.plan_move(planner, "red1", b, "C4")
    assert M.contacts(planner, m, b)["hits"] == []


def test_what_it_will_not_plan(planner):
    b = {"red1": Block("C2"), "blue": Block("C4"), "big": Block("C3", 0.05)}
    for pid, to, why in (("red1", "C4", "taken by blue"), ("red2", "C4", "no piece red2"), ("red1", "Z9", "no place Z9"),
                         ("big", "C1", "this gripper takes")):
        with pytest.raises(NoPlan, match=why):
            M.plan_move(planner, pid, b, to)


@pytest.fixture
def table(planner):
    def f(arm, **kw):
        t = RealTable({1: arm}, {1: measured()}, {"red1": Block("C2")}, say=lambda *_: None, **kw)
        t._planners[1] = planner
        return t

    return f


def test_do_move(rig, table):
    with rig() as (s, arm):
        s.block = 0.022
        t = table(arm)
        r = t.do_move(1, "red1", "C4")
        assert r["ok"] and r["moved"] and t.blocks["red1"].at == "C4" and max(r["tip_off_mm"]) < 2
        assert np.abs(s.q[:5] - model.HOME).max() < 1.5 * DEG
        r = t.do_move(1, "red1", "C4")
        assert not r["ok"] and not r["moved"] and "refused before moving" in r["reason"]


@pytest.mark.parametrize("block,why", ((None, "closed on nothing"), (0.031, "stopped at 31 mm")))
def test_the_wrong_thing_between_its_fingers(rig, table, block, why):
    with rig() as (s, arm):
        s.block = block
        t = table(arm)
        r = t.do_move(1, "red1", "C4")
        assert not r["ok"] and why in r["reason"] and t.blocks["red1"].at == "C2"
        assert np.abs(s.q[:5] - model.HOME).max() < 1.5 * DEG            # it went back


def test_not_without_go_not_from_elsewhere(rig, table):
    with rig(go=False) as (s, arm):
        r = table(arm).do_move(1, "red1", "C4")
        assert r["ok"] and not r["moved"] and not s.writes
    with rig(q=model.HOME + np.array([20, 0, 0, 0, 0]) * DEG) as (s, arm):
        r = table(arm).do_move(1, "red1", "C4")
        assert not r["ok"] and "isn't at Home" in r["reason"] and not s.writes
        assert "isn't connected" in table(arm).do_move(2, "red1", "C4")["reason"]


def test_near_the_table_only_once_it_is_measured(rig):
    with rig() as (s, arm):
        nom = P.nominal(1)
        t = RealTable({1: arm}, {1: nom}, {"red1": Block("C2")}, say=lambda *_: None)
        r = t.do_move(1, "red1", "C4")
        assert not r["ok"] and "nobody has measured where the table is" in r["reason"] and not s.writes
        assert t.do_move(1, "red1", "C4", height=0.06, with_block=False)["ok"]
        assert arm.guards.margin == 0.030                    # and the margin is back


def test_a_stop_in_the_middle_of_a_move(rig, table):
    from edwin_real.driver import ArmError
    from edwin_real.so101.driver import ask_stop

    with rig() as (s, arm):
        s.block = 0.022
        s.clock.at(s.clock.now() + 38, ask_stop)             # while it carries the cube
        with pytest.raises(ArmError, match="asked every arm"):
            table(arm).do_move(1, "red1", "C4")
        s.clock.sleep(3)
        s.step()
        assert all(s._get(k, "torque_on") for k in range(6)) and abs(model.width(s.q[5]) - 0.022) < 0.002


def test_the_file_there_and_back(first, tmp_path):
    m, _ = first
    d = json.loads(json.dumps(to_file(m)))
    b = from_file(d)
    assert [a for _, a in b.legs] == pytest.approx([a for _, a in m.legs if a is not None] + [None])
    assert np.allclose(b.legs[0][0].q[-1], m.legs[1][0].q[-1], atol=1e-5) and b.info["side"] == pytest.approx(0.022)
    for k, v in (("robot", "gen3_lite"), ("joints", ["a"]), ("t_s", [0, 1]), ("grip", [0.5] * len(d["grip"]))):
        with pytest.raises(BadPath):
            from_file({**d, k: v})


def test_a_replayed_file_passes_the_same_guards(rig, first):
    d = to_file(first[0])
    q = np.array(d["q_rad"])
    q[len(q) // 2, 1] += 0.4                                 # one row wrong: it dips into the table
    with rig() as (s, arm):
        with pytest.raises(Refused, match="UNDER the table"):
            M.play(arm, from_file({**d, "q_rad": q.tolist()}), measured(), say=lambda *_: None)
        assert not s.writes
