"""From one pose to another: straight if that passes, else by a pose between, every part checked before the first one is sent."""

import numpy as np
import pytest

from edwin_real import guards, look, model, move, others, way
from edwin_real.guards import Refused
from edwin_real.paths import Caps, line, pace
from fourarms import plan

DEG = model.DEG
FOLD = np.clip(model.RETRACT, -(model.LIMIT - 3.2 * DEG), model.LIMIT - 3.2 * DEG)
ASIDE = plan.pose("aside", 4)


@pytest.fixture(scope="module")
def pair():
    return others.Pair(True)


@pytest.fixture
def with_camera():
    return guards.make(camera=True)


def passes(ways, start, g, speed=1.0):
    return [g.check(pace(line(a, b), Caps.slow(speed), g.camera), a, 1.0) for a, b in zip([start, *ways], ways)] == [[]] * len(ways)


def test_straight_if_it_can(make_guards):
    to = model.HOME + np.array([20, 0, 0, 0, 0, 10]) * DEG
    ways = way.find(model.HOME, to, make_guards())
    assert len(ways) == 1 and np.allclose(ways[0], to)


def test_from_folded_out_of_the_way_and_back(with_camera):
    """Straight, the hand goes through the upper arm (seen on paper on 30 Dec, before the first arm was sent there)."""
    for a, b in ((FOLD, ASIDE), (ASIDE, FOLD)):
        assert "hit itself" in way.blocked(a, b, with_camera, 1.0)
        ways = way.find(a, b, with_camera, 1.0, 2.0)
        assert len(ways) == 2 and np.allclose(ways[-1], b) and passes(ways, a, with_camera, 2.0)


@pytest.mark.parametrize("arm", (2, 3, 4))
def test_folded_without_turning_its_camera(pair, with_camera, arm):
    """Folded to be switched off, and up again, with the other arms up or folded: its base and its hand stay turned as they are, so the camera's cable
    does too. Sunk without power, it's known as folded, and the hand isn't on its base before the elbow is past where arms come to rest."""
    from edwin_real import mend
    from edwin_real import place as P
    from edwin_real.driver import Arm
    from edwin_real.standin import StandIn

    waits, n = move.table_home(arm), P.nominal(arm)
    for folded in (False, True):
        rest = {k: others.Seen(np.r_[move.table_home(k)[0], model.FOLD[1:]] if folded else move.table_home(k), 0.0, ("told", *P.told(k)), others.KEEP_TOLD)
                for k in (2, 3, 4) if k != arm}
        with_camera.others, with_camera.floor = others.Others(rest, (n.pos, n.yaw), pair, {}), n.floor()
        with StandIn(q=waits, rate=10) as s, Arm(s.ip, ("a", "b"), with_camera, go=True, port=s.port, say=lambda *_: None) as link:
            assert len(move.fold(link, 4.0)) == 1                                       # straight there
            q = link.read().q
            assert np.abs(q - waits)[[0, 3, 5]].max() < 6 * DEG and mend.out_of_the_way(arm, q) == "folded"
            assert len(way.go(link, waits, 4.0)) == 1                                   # and straight back
    for j3 in (150, 155, 161, 164):
        q[2] = j3 * DEG
        assert mend.out_of_the_way(arm, q) == "folded" and not [x for x in with_camera.body.hits(q, 0.0) if "base" in str(x)]
    assert mend.out_of_the_way(arm, np.array([11.0, 20.0, 161.0, 82.0, 35.0, 65.0]) * DEG) == "folded" and not mend.out_of_the_way(arm, waits)


@pytest.mark.parametrize("arm", (2, 3, 4))
def test_to_where_it_waits(pair, with_camera, arm):
    """From behind its base and from folded, and back, the two others over the board already, arm 1 stood up: there's a way, every time."""
    from edwin_real.place import nominal

    at = {a: (nominal(a).pos, nominal(a).yaw) for a in (1, 2, 3, 4)}
    with_camera.others = others.Others({a: others.Seen(move.table_home(a), 0.0, ("marks", *at[a]), others.KEEP_MARKS) for a in (2, 3, 4) if a != arm}
                                       | {1: others.Seen(plan.pose("still", 1), 1.0, ("told", *at[1]), others.KEEP_TOLD, True, "", plan.A.STRAIGHT)}, at[arm], pair)
    home = move.table_home(arm)
    assert min(with_camera.others.spare(home, g) for g in (0.0, 0.5, 1.0)) > 0.035 and not any(with_camera.body.hits(home, g) for g in np.linspace(0, 1, 11))
    for a, b in ((ASIDE, home), (home, ASIDE), (FOLD, home), (home, FOLD)):
        ways = way.find(a, b, with_camera, 1.0, 2.0)
        assert np.allclose(ways[-1], b) and passes(ways, a, with_camera, 2.0)


def test_no_way_says_why(make_guards):
    low = model.HOME + np.array([0, -60, 0, 0, 0, 0]) * DEG
    with pytest.raises(Refused, match="from the table, and no pose between helps"):
        way.find(model.HOME, low, make_guards(), patience=1.0)


def test_another_arm_in_the_way(pair, with_camera):
    """Three arms around one board, all folded, their hands beside each other. One goes to the holder's pose: straight, its
    camera would pass 9 cm from the arm at the table's end; turning first while it's folded, it doesn't."""
    at = {k: (np.array([x, y, 0.0]), a * DEG) for k, (x, y, a) in {4: (-0.32, 0.32, 0), 3: (0.32, 0.32, 180), 2: (0, 0.64, -90)}.items()}
    with_camera.others = others.Others({k: others.Seen(FOLD, 1.0, ("told", *at[k]), others.KEEP_TOLD) for k in (4, 2)}, at[3], pair)
    b = look.COLLAR + np.array([-110, 0, 0, 0, 0, 0]) * DEG
    assert "arm 2" in way.blocked(FOLD, b, with_camera, 1.0)
    ways = way.find(FOLD, b, with_camera, 1.0, 2.0)
    assert len(ways) == 2 and np.allclose(ways[-1], b) and passes(ways, FOLD, with_camera, 2.0)


def test_the_arm_goes_part_by_part(arm_on):
    said = []
    with arm_on(q=FOLD, said=said) as (s, arm):
        with pytest.raises(Refused, match="hits itself: .*Close the gripper first"):
            way.go(arm, ASIDE)                                                   # its open fingers don't fit there
        arm.gripper(1.0)
        out = way.go(arm, ASIDE, 2.0, "aside")
        assert [r.sent for r in out] == [True, True] and np.allclose(s.q * DEG, ASIDE, atol=0.2 * DEG)
    assert any("not straight" in x for x in said) and any(x.startswith("aside, 2 of 2: done") for x in said)
    with arm_on(q=FOLD, go=False) as (s, arm):
        s.grip = s._grip_to = 1.0
        assert [r.sent for r in way.go(arm, ASIDE)] == [False]
        assert "ExecuteWaypointTrajectory" not in s.calls


def test_an_arm_that_was_switched_off_comes_out_of_its_fold_first(arm_on):
    q = FOLD.copy()
    q[2] = 162 * DEG
    with arm_on(q=q, rate=1) as (s, arm):
        out = way.go(arm, model.HOME, 4.0, "to Home")
        assert out[0].what.startswith("joint 3 by -22") and np.allclose(s.q * DEG, model.HOME, atol=0.2 * DEG)
        assert s.calls.count("ExecuteAction") == 1
    q[1] = -155 * DEG
    with arm_on(q=q) as (s, arm):
        with pytest.raises(Refused, match="joints 2 and 3 lie past their limits"):
            way.go(arm, model.HOME)
        assert "ExecuteAction" not in s.calls


# ---- to put the camera's holder on -----------------------------------------------------------------------------------
def test_the_holders_pose(with_camera):
    R, p = model.frames(look.COLLAR)
    assert R[5][2, 0] > 0.999 and abs(R[5][2, 2]) < 0.02, "the camera's side isn't up, or the hand isn't level"
    assert not look.upside_down(look.COLLAR), "its picture wouldn't be upright"
    assert p[5][2] > 0.35 and np.linalg.norm(p[5][:2]) > 0.3
    for grip in (0.0, 1.0):
        assert with_camera.body.hits(look.COLLAR, grip) == []


def test_the_holders_side(pair, with_camera, make_guards):
    """As on 30 Dec: arm 4 at the table's top left, arm 2 on its right, arm 3 across. It turns to its left, where nobody is."""
    place = {4: (-0.32, 0.32, 0), 3: (0.32, 0.32, 180), 2: (-0.32, -0.32, 0)}
    at = {k: (np.array([x, y, 0.0]), a * DEG) for k, (x, y, a) in place.items()}
    with_camera.others = others.Others({k: others.Seen(FOLD, 1.0, ("told", *at[k]), others.KEEP_TOLD) for k in (3, 2)}, at[4], pair)
    ways = look.collar_way(FOLD, with_camera, 1.0, 2.0)
    assert ways[-1][0] / DEG == pytest.approx(105) and passes(ways, FOLD, with_camera, 2.0)
    assert passes([*ways[-2::-1], FOLD], ways[-1], with_camera, 2.0), "it can't come back with the camera on"
    with pytest.raises(Refused, match="--camera"):
        look.collar_way(FOLD, make_guards())


def test_already_there(arm_on):
    """An arm that waits where it's asked to wait: nothing is sent. A way of a thousandth of a degree lasts less than the arm takes for a point."""
    said = []
    for off in (0.0, 0.0005, 0.02):
        with arm_on(q=move.table_home(4) + np.array([off, 0, 0, 0, 0, 0]) * DEG, said=said) as (s, arm):
            assert way.go(arm, move.table_home(4), 1.0, "to wait") == [] and "there already" in said[-1]
