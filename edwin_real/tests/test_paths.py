import numpy as np
import pytest

from edwin_real import model as M
from edwin_real.paths import BadPath, Caps, Path, check_file, legs, line, pace, speeds, to_json, waypoints

DEG = M.DEG


def a_file(**kw):
    """A small pick with one joint: turn 10 deg, close, turn 10 more, open, turn back."""
    turn = np.r_[np.linspace(0, 10, 11), np.full(5, 10), np.linspace(10, 20, 10), np.full(5, 20), np.linspace(20, 5, 10)]
    grip = np.r_[np.zeros(11), np.linspace(0.1, 0.5, 5), np.full(10, 0.5), np.linspace(0.4, 0, 5), np.zeros(10)]
    q = np.tile(M.HOME, (len(turn), 1))
    q[:, 0] = turn * DEG
    d = dict(robot="gen3_lite", arm=1, piece="b1", to="x", joints=list(M.JOINTS),
             t_s=(np.arange(len(turn)) * 0.1).tolist(), q_rad=q.tolist(), grip=grip.tolist())
    d.update(kw)
    return d


def test_a_file_is_cut_where_the_gripper_works():
    m = legs(a_file())
    assert [None if g is None else round(g, 3) for _, g in m.legs] == [0.5, 0.0, None]
    assert [p.q[-1, 0] / DEG for p, _ in m.legs] == pytest.approx([10, 20, 5])
    for (a, _), (b, _) in zip(m.legs, m.legs[1:]):
        assert np.allclose(a.q[-1], b.q[0], atol=0.5 * DEG)


def test_there_and_back():
    e = to_json(check_file(a_file(note="kept")))
    assert e["note"] == "kept" and check_file(e)["q_rad"].shape == (41, 6)


@pytest.mark.parametrize("bad, words", [
    (dict(robot="gen3"), "not for a gen3_lite"), (dict(joints=list(M.JOINTS)[::-1]), "the joints are"),
    (dict(t_s=[0.0] * 41), "don't go up"), (dict(grip=[0.0] * 40), "don't fit"), (dict(grip=[1.4] * 41), "outside 0"),
    (dict(q_rad=[[float("nan")] * 6] * 41), "isn't a number")])
def test_bad_files(bad, words):
    with pytest.raises(BadPath, match=words):
        check_file(a_file(**bad))


def test_missing_parts():
    d = a_file()
    del d["grip"]
    with pytest.raises(BadPath, match="no grip"):
        check_file(d)


def test_moving_while_gripping_is_refused():
    d = a_file()
    q = np.array(d["q_rad"])
    q[11:16, 0] += np.linspace(0, 3, 5) * DEG
    with pytest.raises(BadPath, match="while the gripper works"):
        legs(dict(d, q_rad=q.tolist()))


@pytest.mark.parametrize("speed", (0.5, 1.0, 2.0, 4.0))
def test_pace_keeps_the_speeds_and_the_shape(speed):
    rng, cap = np.random.default_rng(1), Caps.slow(speed)
    for _ in range(10):
        a, b, c = (rng.uniform(-0.5, 0.5, 6) * M.LIMIT for _ in range(3))
        q = np.vstack([line(a, b).q, line(b, c).q[1:]])
        p = pace(Path(np.arange(len(q)) * 1e-3, q), cap)
        for x in (p, waypoints(p)):
            v = speeds(x)
            assert (v["joint"] <= cap.joint * 1.001).all() and v["hand"] <= cap.hand * 1.01
            assert (v["accel"] <= M.ACCEL * 1.001).all(), v["accel"] / DEG
        d = np.abs(p.q[:, None] - q[None, ::20]).max(axis=2).min(axis=0)
        assert d.max() < 0.6 * DEG, "the path changed its shape"


def test_never_faster_than_the_file():
    p = line(M.HOME, M.HOME + [10 * DEG, 0, 0, 0, 0, 0])
    assert pace(Path(np.linspace(0, 30, len(p.q)), p.q), Caps.slow(4)).seconds >= 30


@pytest.mark.parametrize("speed", (1.0, 2.0, 4.0))
def test_a_straight_way_starts_and_stops_gently(speed):
    """The real arms refuse a sudden change from speeding up to slowing down long before their limits (30 Dec 2026)."""
    rng, cap = np.random.default_rng(2), Caps.slow(speed)
    for _ in range(20):
        a, b = (rng.uniform(-0.6, 0.6, 6) * M.LIMIT for _ in range(2))
        p = pace(line(a, b), cap)
        dt = np.diff(p.t)[:, None]
        acc = np.diff(np.diff(p.q, axis=0) / dt, axis=0) / dt[1:] / cap.accel
        assert np.allclose(p.q[[0, -1]], [a, b]) and np.abs(acc).max() < 1.02
        assert np.abs(np.diff(acc, axis=0)).max() < 0.3 and np.abs(acc[[0, -1]]).max() < 0.3, "a jolt"


def test_the_arms_own_limits_are_kept():
    """What its own check of a path allows is less than Kinova's tables."""
    for speed in (1.0, 2.5, 4.0):
        cap = Caps.slow(speed)
        assert (cap.joint < M.PATH_SPEED).all() and (cap.accel < 0.95 * M.PATH_ACCEL).all()
    assert (M.PATH_SPEED[:5] < M.SPEED[:5]).all() and (M.PATH_ACCEL < M.ACCEL).all()
