"""Every guard refuses what it must, on paper: no arm, no stand-in."""

import numpy as np
import pytest

from edwin_real import model as M
from edwin_real.guards import Floor, Guards
from edwin_real.paths import Caps, Path, line, pace

DEG = M.DEG
FAR_DOWN = Floor(point=np.array([0, 0, -2.0]))                   # the table out of the way


class Never:
    """No self-contact: for the tests that look at another guard."""

    def touching(self, q, grip):
        return {}


def slow(q0, q1, speed=1.0):
    return pace(line(q0, q1), Caps.slow(speed))


def one(no, *words):
    """Exactly one reason, with these words in it."""
    assert len(no) == 1, no
    for w in words:
        assert w in no[0], no


def reach_down(z, x=0.30):
    """Joint angles with the hand straight down over (x, 0), its closed fingertips at height z (m)."""
    from scipy.optimize import least_squares

    def err(q):
        R, p = M.frames(q)
        return np.r_[10 * (p[5] + R[5] @ [0, 0, M.TIP_CLOSED] - [x, 0, z]), R[5][:, 2] - [0, 0, -1], 1e-3 * (q - q0)]

    q0 = np.array([0, 0, 90, 90, 90, 0]) * DEG
    r = least_squares(err, q0)
    assert np.abs(r.fun[:6]).max() < 5e-3, r.fun
    return r.x


def test_an_ordinary_move_passes(make_guards):
    assert make_guards().check(slow(M.RETRACT, M.HOME), M.RETRACT) == []


@pytest.mark.parametrize("j", range(6))
@pytest.mark.parametrize("way", (-1, 1))
def test_every_joint_limit_with_its_margin(j, way):
    g = Guards(floor=FAR_DOWN, body=Never())
    q = np.zeros(6)
    ok, over = q.copy(), q.copy()
    ok[j] = way * (M.LIMIT[j] - 3.1 * DEG)
    over[j] = way * (M.LIMIT[j] - 2.9 * DEG)
    assert g.check(slow(q, ok), q) == []
    one(g.check(slow(q, over), q), f"joint {j + 1}", "it stops at")


def test_an_arm_inside_the_joint_margin_may_only_move_out():
    g = Guards(floor=FAR_DOWN, body=Never())
    q = np.zeros(6)
    q[3] = M.LIMIT[3] - 1 * DEG
    out, further = q.copy(), q.copy()
    out[3] -= 20 * DEG
    further[3] += 0.8 * DEG
    assert g.check(slow(q, out), q) == []
    one(g.check(slow(q, further), q), "joint 4")


def test_the_floor(make_guards):
    g = make_guards()
    high = reach_down(0.12)
    assert g.check(slow(M.HOME, high), M.HOME) == []
    one(g.check(slow(high, reach_down(0.04)), high), "hand", "above the table", "the margin is 50")
    one(g.check(slow(high, reach_down(-0.03)), high), "hand", "INTO the table")


def test_the_floor_is_where_the_marks_say(make_guards):
    """The base's underside can stand above the table, or the table can lean: the plane counts, not z = 0."""
    a, b = reach_down(0.12), reach_down(0.07)
    assert make_guards().check(slow(a, b), a) == []
    raised = make_guards(floor=Floor(point=np.array([0, 0, 0.03]), measured=True))
    one(raised.check(slow(a, b), a), "above the table")
    leaning = make_guards(floor=Floor(up=np.array([-np.sin(5 * DEG), 0, np.cos(5 * DEG)])))   # 26 mm up at the hand
    one(leaning.check(slow(a, b), a), "above the table")


def test_an_arm_under_the_margin_may_only_go_up(make_guards):
    g = make_guards()
    low, up = reach_down(0.010), reach_down(0.10)
    assert g.check(slow(low, up), low) == []
    one(g.check(slow(low, reach_down(0.005)), low), "INTO the table")       # the fingers half open reach 7 mm lower
    there_and_back = np.vstack([line(low, up).q, line(up, low).q[1:]])
    p = pace(Path(np.arange(len(there_and_back)) * 1e-3, there_and_back), Caps.slow())
    one(g.check(p, low), "above the table")


def test_the_camera_counts_as_part_of_the_hand():
    q = M.RETRACT
    bare, cam = Guards().lowest(q)[0][0], Guards(camera=True).lowest(q)[0][0]
    R, p = M.frames(q)
    pts = p[5] + M.camera_points() @ R[5].T
    assert cam == pytest.approx(min(bare, pts[:, 2].min()))


def test_a_path_starts_where_the_arm_is(make_guards):
    now = M.HOME.copy()
    now[2] += 1.5 * DEG
    one(make_guards().check(slow(M.HOME, M.RETRACT), now), "starts 1.5 deg from where the arm is", "joint 3")


def test_a_hole_in_the_path(make_guards):
    q = np.vstack([M.HOME, M.HOME + [6 * DEG, 0, 0, 0, 0, 0]])
    one(make_guards().check(Path([0, 1], q), M.HOME), "joint 1 jumps 6 deg")


def test_too_fast(make_guards):
    g = make_guards()
    p = slow(M.HOME, M.RETRACT, 4)
    assert g.check(p, M.HOME) == []
    fast = g.check(Path(p.t / 4, p.q), M.HOME)
    assert any("deg/s, over 46" in x for x in fast), fast
    assert any("mm/s, over 200" in x for x in fast), fast
    assert any("deg/s2" in x for x in fast), fast


def test_the_hand_alone_too_fast():
    """Arm stretched out: every joint under its limit, the hand over its own."""
    q0 = np.array([0, 60, 0, 0, 0, 0]) * DEG
    x = np.linspace(0, 1, 200)
    k = x ** 3 * (10 - 15 * x + 6 * x ** 2)                                  # joint 1 gets to 30 deg/s, gently
    p = Path(1.875 * 60 / 30 * x, q0 + k[:, None] * np.array([60 * DEG, 0, 0, 0, 0, 0]))
    one(Guards(body=Never()).check(p, q0), "the hand goes")


def test_times_that_go_back_and_numbers_that_are_not(make_guards):
    g = make_guards()
    p = slow(M.HOME, M.RETRACT)
    t = p.t.copy()
    t[5] = t[3]
    assert any("times don't go up" in x for x in g.check(Path(t, p.q), M.HOME))
    q = p.q.copy()
    q[4, 2] = np.nan
    one(g.check(Path(p.t, q), M.HOME), "isn't a number")


def test_the_arm_against_itself(make_guards):
    """Folded onto itself, inside its joint limits, no table: only this guard can see it."""
    g = make_guards(floor=FAR_DOWN)
    rng = np.random.default_rng(3)
    poses = rng.uniform(-1, 1, (300, 6)) * (M.LIMIT - 4 * DEG)
    q = next(q for q in poses if g.body.hits(q, 0.0))
    one(g.check(slow(np.zeros(6), q), np.zeros(6)), "hits itself")


def test_no_self_check_is_a_reason_to_refuse():
    one(Guards().check(slow(M.HOME, M.RETRACT), M.HOME), "wasn't checked")


def test_the_margins_have_a_bottom():
    with pytest.raises(ValueError):
        Guards(margin=0.0)
    with pytest.raises(ValueError):
        Guards(joint_margin=0.0)
