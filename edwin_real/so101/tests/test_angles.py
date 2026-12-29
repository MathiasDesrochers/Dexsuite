"""Check 2: the sim's angles to the motors' steps and back, and the pose check that catches a wrong way or a wrong zero."""

import json

import numpy as np
import pytest

from edwin_real.guards import Refused
from edwin_real.so101 import angles as A
from edwin_real.so101 import model
from edwin_real.so101.angles import NAMES, POSES
from edwin_real.so101.standin import FastClock, StandIn

from .conftest import known

DEG = model.DEG
STEP = 360 / 4096


@pytest.mark.parametrize("way", (1, -1))
def test_there_and_back(way):
    """Every joint, both ways round, its whole travel: at most half a step off (0.044 deg)."""
    q = np.linspace(model.LO, model.HI, 2001)
    a = A.Angles(1, np.full(6, float(way)), np.array([2047.0, 1980.5, 2100.25, 2047, 2015, 1421]), {})
    s = np.array([a.to_steps(x) for x in q])
    back = np.array([a.to_q(x) for x in s])
    assert np.abs(back - q).max() / DEG <= STEP / 2 + 1e-9
    assert (a.to_steps(back[0]) == s[0]).all() and (np.array([a.to_steps(x) for x in back]) == s).all()
    assert (np.sign(np.diff(s, axis=0)).sum(axis=0) * way > 0).all()


@pytest.mark.parametrize("k", range(6))
def test_the_right_motor_and_way(rig, k):
    """The real thing, through the motors' protocol: a step up on a motor is a step up of the sim's joint, for each joint."""
    with rig(on=False) as (s, arm):
        q = np.r_[model.HOME, 0.3]
        s.hand(q)
        a = arm.read().q
        q[k] += 7 * DEG
        s.hand(q)
        b = arm.read().q
        assert np.abs(b - q).max() < 0.1 * DEG
        assert np.abs((b - a) / DEG - 7 * np.eye(6)[k]).max() < 0.1


def held(pose):
    want = POSES[pose][1]
    return np.clip(np.where(np.isnan(want), 0.3, want), model.LO, model.HI)


def test_the_poses_pass_on_a_right_arm():
    rng = np.random.default_rng(0)
    for p in POSES:
        for _ in range(50):                                  # held by eye: some degrees off
            assert A.check_pose(p, held(p) + rng.uniform(-9, 9, 6) * DEG).ok


@pytest.mark.parametrize("k", range(6))
def test_a_wrong_way_is_caught(k):
    """A motor mounted the other way round: found by at least one pose, named, and called a wrong way."""
    s = StandIn(clock=FastClock(), way=np.where(np.arange(6) == k, -1, 1))
    a = known(s)
    seen = [A.check_pose(p, read(s, a, held(p))) for p in POSES]
    assert any(NAMES[k] in r.flipped for r in seen), [r.wrong for r in seen]
    assert all(set(r.flipped + r.wrong) <= {NAMES[k]} for r in seen)
    a = A.flip(a, NAMES[k])                                  # noted: now every pose is right, and must be done again
    assert not a.checked
    assert all(A.check_pose(p, read(s, a, held(p))).ok for p in POSES)
    q = held(1)
    assert np.abs(read(s, a, q) - q).max() < 0.2 * DEG


def read(s, a, q):
    s.hand(q)
    s.step()
    s._tick(0.0)
    return a.to_q([s._steps(k) for k in range(6)])


@pytest.mark.parametrize("k", range(6))
@pytest.mark.parametrize("off", (-30, -22, 22, 30))
def test_a_wrong_zero_is_caught(k, off):
    s = StandIn(clock=FastClock())
    a = known(s)
    a.zero[k] += off / STEP
    seen = [A.check_pose(p, read(s, a, held(p))) for p in POSES]
    assert any(NAMES[k] in r.flipped + r.wrong for r in seen)


def test_two_motors_plugged_in_the_wrong_order():
    s = StandIn(clock=FastClock())
    a = known(s)
    for i, j in ((1, 2), (2, 3), (3, 4), (0, 1)):
        bad = []
        for p in POSES:
            q = read(s, a, held(p))
            q[[i, j]] = q[[j, i]]
            bad += A.check_pose(p, q).wrong + A.check_pose(p, q).flipped
        assert bad, (i, j)


# ---- what the motors hold -----------------------------------------------------------------------------------------------
def test_never_calibrated_and_badly_calibrated(rig):
    s = StandIn(clock=FastClock(), calibrated=False)
    with pytest.raises(A.BadAngles, match="never calibrated"):
        known(s)
    s = StandIn(clock=FastClock())
    s._set(2, "max_limit", s._get(2, "max_limit") - 400)
    with pytest.raises(A.BadAngles, match="elbow_flex was only moved"):
        known(s)


def test_an_arm_calibrated_again_is_refused(rig):
    with rig() as (s, arm):
        pass
    s2 = StandIn(clock=FastClock(), zero=[1500, 2300, 1900, 2600, 2047, 2150])
    old = known(s)
    no = old.same_arm({n: {k: s2._get(j, k) for k in ("offset", "min_limit", "max_limit")} for j, n in enumerate(NAMES)})
    assert len(no) == 1 and "gripper was calibrated again" in no[0]
    old.board = "A"
    assert "board" in old.same_arm(old.motors, "B")[0]


def test_the_file(home):
    a = known(StandIn(clock=FastClock()), arm=3)
    a.board, a.marks, a.zero[1] = "X1", "then", 1234.56
    a.save()
    b = A.Angles.load(3)
    assert b.checked and b.board == "X1" and b.marks == "then" and b.motors == a.motors and b.arm == 3
    assert np.allclose(b.zero, a.zero, atol=0.01) and (b.way == a.way).all()
    assert A.Angles.load(2) is None


def test_lerobots_file_there_and_back(tmp_path):
    m = known(StandIn(clock=FastClock())).motors
    f = tmp_path / "x.json"
    f.write_text(json.dumps(A.lerobot_file(m)))
    assert A.from_lerobot(json.loads(f.read_text())) == m
    d = A.lerobot_file(m)
    d["elbow_flex"]["id"] = 4
    for bad in (d, {}, {"shoulder_pan": 3}):
        with pytest.raises(A.BadAngles):
            A.from_lerobot(bad)


def test_a_calibration_is_never_written_with_the_motors_on(rig):
    with rig() as (s, arm):
        n = len(s.writes)
        with pytest.raises(Refused, match="motors are on"):
            A.write_motors(arm.bus, arm.motors)
        assert len(s.writes) == n
