"""The printed grid found in a picture, and from it where the camera was; what stands in each pocket. On drawn pictures, made worse as a real camera does."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import can_draw  # noqa: E402

from edwin_real import boardfind as F  # noqa: E402
from edwin_real import eye, fingers  # noqa: E402
from edwin_real import pretendcam as C  # noqa: E402
from fourarms import board as B  # noqa: E402

DEG = np.pi / 180
HD = (1920, 1080)
draws = pytest.mark.skipif(not can_draw(), reason="this PC can't draw")


@pytest.fixture(scope="module")
def drawn():
    d = C.Drawn()
    yield d
    d.close()


def cubes(at):
    return {c: (*B.POCKETS[p], B.CUBE / 2) for c, p in at.items()}


def some_board(rng, n):
    """The 20 cubes, n of them on the board."""
    at = dict(B.HOME)
    for c, k in zip(rng.permutation(B.CUBES)[:n], rng.permutation(list(B.CELLS))[:n]):
        at[str(c)] = str(k)
    return at


def off(a, b):
    e = eye._apart(a, b)
    return 1000 * np.linalg.norm(e[:3]), np.linalg.norm(e[3:]) / DEG


def test_an_empty_pocket_shows_a_rectangle():
    """From straight above the whole floor of the middle one shows, 36.5 mm; from arm 1's side the wall on that side hides some of it, and the
    far wall none: the grid stands 7 mm high."""
    g = F.Grid()
    c = list(g.names).index("C3")
    low, high, _, _ = g.seen(np.array([0.0, 0.0, 0.7]))
    assert np.allclose(low[c], -B.POCKET_LOW / 2000, atol=1e-4) and np.allclose(high[c], B.POCKET_LOW / 2000, atol=1e-4)
    low, high, _, _ = g.seen(np.array([0.5, 0.0, 0.6]))
    assert high[c][0] < B.POCKET_LOW / 2000 - 0.002 and low[c][0] == pytest.approx(-B.POCKET_LOW / 2000, abs=1e-4)

@draws
@pytest.mark.parametrize("seed, n", [(1, 0), (2, 9), (3, 20)])
def test_found_where_the_camera_was(drawn, seed, n):
    rng = np.random.default_rng(seed)
    at, q = some_board(rng, n), eye.plan() + rng.uniform(-2, 2, 6) * DEG
    zoom = 42 * (1 + rng.normal(0, .008))
    img = C.rough(drawn.photo(1, C.standing({1: (q, 1.0)}), cubes(at), HD, zoom, held=C._slightly(rng)), rng)
    T = drawn.camera(1)
    p = eye.Placing(False, F.Glass(zoom, (0.0, 0.0), .002, 1.0))
    try:
        f = p.find(img)
    except F.NotFound:
        f = p.find(img)                                                          # as the command does: again with the next picture
    mm, deg = off(f.T, T)
    assert mm < 5 and deg < 0.5 and mm <= 1000 * f.within[0] and deg <= f.within[1]
    seen = F.inside(img, p.grid, f, p.hidden)
    should = {k: "" for k in B.POCKETS} | {k: B.colour(c) for c, k in at.items()}
    assert all(v == should[k] for k, v in seen.items() if v is not None)
    assert all(seen[k] is not None for k in (*B.CELLS, *(f"1-{i}" for i in range(1, 6))))


@draws
def test_a_shadow_is_no_arm(drawn):
    """The arms that wait over the board can throw a hard shadow on it, under one strong lamp: half as bright, and everything is still there. Something nearly
    black in front of the same spot hides it, and then it says so."""
    rng = np.random.default_rng(4)
    img = drawn.photo(1, C.standing({1: (eye.plan(), 1.0)}), cubes(some_board(rng, 6)), HD)
    T, (v, u) = drawn.camera(1), np.mgrid[:1080, :1920]
    there = np.abs(v - 520 - 0.12 * (u - 960)) < 190
    shot = lambda what: C.rough(np.where(there[..., None], what, img).astype(np.uint8), rng)                    # noqa: E731
    f = eye.Placing().find(shot(img * 0.45))
    mm, deg = off(f.T, T)
    assert mm <= 1000 * f.within[0] and deg <= f.within[1] and f.met > 0.7
    w = eye.Watch(eye.Kept(f, eye.plan(), 0.0, ""), None)
    assert w.check(shot(img * 0.45)) < 1 and w.check(shot(img)) < 1               # and it isn't taken for a board that moved
    with pytest.raises(eye.Refused, match="stands in front of it"):
        w.check(shot(rng.integers(5, 70, (27, 48, 3)).repeat(40, 0).repeat(40, 1)))


@draws
def test_by_the_arms_own_looks(drawn):
    for a in (2, 3, 4):
        rng = np.random.default_rng(a)
        img = C.rough(drawn.photo(a, C.standing(), cubes(B.HOME), (1280, 720)), rng)                            # the other arms wait over the board too
        f = F.find(img, F.Grid(), drawn.camera(a), (2 * DEG, .015), hidden=fingers.hidden(0.0), most=F.LOOSE)
        seen = F.inside(img, F.Grid(), f, fingers.hidden(0.0))
        mine = {p: B.colour(c) for c, p in B.HOME.items() if p.startswith(f"{a}-")}
        assert all(seen[c] == "" for c in B.CELLS) and {p: seen[p] for p in mine} == mine


@draws
def test_it_says_when_it_can_not(drawn):
    rng = np.random.default_rng(0)
    grey = np.full((1080, 1920, 3), 120, np.uint8)
    with pytest.raises(F.NotFound):
        eye.Placing().find(C.rough(grey, rng))
    with pytest.raises(F.NotFound):                                               # a picture of something else: squares of light and dark
        eye.Placing().find(C.rough(rng.integers(40, 220, (27, 48, 3)).astype(np.uint8).repeat(40, 0).repeat(40, 1), rng))


@draws
def test_a_grid_that_moved_in_its_picture(drawn):
    """One degree at a joint is seen whatever lies on the board; no move isn't."""
    for n in (0, 10, 20):
        rng = np.random.default_rng(n)
        q, held = eye.plan() + rng.uniform(-1, 1, 6) * DEG, C._slightly(rng)
        shot = lambda q, at: C.rough(drawn.photo(1, C.standing({1: (q, 1.0)}), cubes(at), HD, held=held), rng)                # noqa: E731
        p = eye.Placing()
        try:
            f = p.find(shot(q, B.HOME))
        except F.NotFound:
            f = p.find(shot(q, B.HOME))
        w = eye.Watch(eye.Kept(f, q, 0.0, ""), None)
        assert w.check(shot(q, some_board(rng, n))) < eye.SHIFT / 2
        for j in (1, 2):
            with pytest.raises(eye.Refused, match="Nobody moves"):
                w.check(shot(q - DEG * np.eye(6)[j], some_board(rng, n)))
