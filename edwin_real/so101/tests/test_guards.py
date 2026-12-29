"""Check 1, the paths: every guard refuses what it must, and lets a good path go."""

import numpy as np
import pytest

from edwin_real.guards import Floor, Refused
from edwin_real.so101 import model
from edwin_real.so101.paths import Caps, Path, line, pace, through

DEG = model.DEG
HOME = model.HOME


def path(*qs, dt=None):
    p = through([np.asarray(q, float) for q in qs], "p")
    return pace(p, Caps.slow(1.0)) if dt is None else Path(np.arange(len(p.t)) * dt, p.q, "p")


def deg(*x):
    return np.array(x, float) * DEG


@pytest.fixture
def g(so101_guards):
    return so101_guards()


def says(g, p, words, **kw):
    no = g.check(p, **kw)
    assert any(words in x for x in no), no
    with pytest.raises(Refused):
        g.require(p, **kw)


def test_a_good_path_goes(g):
    assert g.check(path(HOME, HOME + deg(30, 0, 0, 0, 40)), now=HOME) == []


@pytest.mark.parametrize("j", range(5))
@pytest.mark.parametrize("side", (-1, 1))
def test_every_joint_limit_with_its_margin(g, j, side):
    q = HOME.copy()
    q[j] = (model.LO, model.HI)[side > 0][j] - side * 2 * DEG      # inside the limit, inside the margin
    says(g, path(HOME, q), f"{model.JOINTS[j]} goes to")


def test_the_motors_own_limits_count_too(g):
    g.hi = model.HI.copy()
    g.hi[0] = 20 * DEG
    says(g, path(HOME, HOME + deg(30, 0, 0, 0, 0)), "shoulder_pan goes to")


def test_an_arm_in_the_margin_may_only_come_out(g):
    q = HOME.copy()
    q[0] = model.HI[0] - 1 * DEG
    assert g.check(path(q, HOME)) == []
    says(g, path(q, q + deg(0.8, 0, 0, 0, 0), HOME), "shoulder_pan goes to")


LOW = deg(0, 20, 20, 50, 90)                 # reaching down, under the level of its base


def test_the_table(g, so101_guards):
    says(g, path(HOME, LOW), "level of its base")
    measured = so101_guards(floor=Floor(np.array([0, 0, 0.02]), np.array([0, 0, 1.0]), True))
    says(measured, path(HOME, LOW), "the table")
    far = so101_guards(floor=Floor(np.array([0, 0, -0.60]), np.array([0, 0, 1.0]), True))
    assert not any("above" in x or "UNDER" in x for x in far.check(path(HOME, LOW)))


def test_an_arm_that_starts_low_may_only_go_up(g):
    p = path(HOME, LOW)
    up = Path(p.t, p.q[::-1], "up")
    assert not any("table" in x or "level" in x for x in g.check(up))


def test_it_starts_where_the_arm_is(g):
    p = path(HOME, HOME + deg(20, 0, 0, 0, 0))
    says(g, p, "from where the arm is", now=HOME + deg(0, 3, 0, 0, 0))
    assert g.check(p, now=HOME + deg(0, 1.5, 0, 0, 0)) == []


def test_no_jump_no_nonsense(g):
    says(g, Path(np.array([0.0, 1.0]), np.array([HOME, HOME + deg(20, 0, 0, 0, 0)]), "p"), "jumps")
    p = path(HOME, HOME + deg(20, 0, 0, 0, 0))
    says(g, Path(p.t[::-1], p.q, "p"), "times")
    q = p.q.copy()
    q[3, 2] = np.nan
    says(g, Path(p.t, q, "p"), "isn't a number")


def test_too_fast(g):
    ok = path(HOME, HOME + deg(0, 0, 0, 0, 60))
    says(g, Path(ok.t * 0.2, ok.q, "p"), "deg/s")
    ahead = deg(0, 0, 0, 0, 0)
    ok = pace(line(ahead, ahead + deg(40, 0, 0, 0, 0)), Caps.slow(1.0))
    fast = Path(ok.t * 0.2, ok.q, "p")               # under 60 deg/s, but the hand is far out
    says(g, fast, "the hand goes")


def test_too_stretched_for_a_weak_supply(g):
    flat = deg(0, 60, -60, 0, 0)
    g.stall = 0.8
    says(g, path(HOME, flat), "too stretched")


def test_the_arm_against_itself(g):
    says(g, path(HOME, HOME + deg(0, -12, 0, 0, 0), deg(0, -96, 93, 90, 0)), "hits itself")
    g.body = None
    says(g, path(HOME, HOME + deg(5, 0, 0, 0, 0)), "wasn't checked")


def test_the_margins_have_a_floor(so101_guards):
    for kw in ({"margin": 0.0}, {"joint_margin": 0.0}):
        with pytest.raises(ValueError):
            so101_guards(**kw)


def test_two_arms_may_share_one_check(so101_body):
    """The overview's finding on the Gen3 lite: two arms in one program overwrote each other's pose."""
    import threading

    rng = np.random.default_rng(0)
    qs = [rng.uniform(model.LO, model.HI) for _ in range(300)]
    want = [so101_body.hits(q) for q in qs]
    bad = []

    def go(k):
        for i in np.random.default_rng(k).permutation(len(qs)):
            if so101_body.hits(qs[i]) != want[i]:
                bad.append(i)

    ts = [threading.Thread(target=go, args=(k,)) for k in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not bad and any(want) and not all(want)
