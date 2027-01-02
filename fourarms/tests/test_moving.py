"""Arms that move, in physics (G5): every cube ends in its pocket and nothing else is touched, or the table stops and says so.

``FOURARMS_FULL=1`` plays whole games; without it a few moves, so that the tests stay quick.
"""

import os

import numpy as np
import pytest

from fourarms import board as B
from fourarms.play import run
from fourarms.settings import Settings
from fourarms.tables import TableStopped

FULL = bool(os.environ.get("FOURARMS_FULL"))


def table(game="connect5", helped=False):
    from fourarms.moving import MovingTable

    try:
        return MovingTable(game, helped=helped)
    except SystemExit as e:
        pytest.skip(str(e))


def sits(t, m):
    aside, up, tilt = t.world.off(m.cube, m.end)
    return aside < 1.3 and abs(up) < 0.5 and tilt < 1.0


def test_fingertips_as_scipy_has_them():
    """The planner's own way of measuring the fingers, with SciPy, gives the same numbers as the one used here without it."""
    pytest.importorskip("scipy")
    from fourarms import moving, plan

    def scipys(cls, source=plan.__file__):
        import ast

        tree = ast.parse(open(source, encoding="utf-8").read())
        f = next(x for c in tree.body if getattr(c, "name", "") == "Fingers" for x in c.body if getattr(x, "name", "") == "_table")
        f.decorator_list = []
        space = {"np": np}
        exec(compile(ast.Module([f], []), source, "exec"), space)
        return space["_table"](cls)

    gap, tip = scipys(plan.Fingers)
    moving.own_cut()
    mine, low = plan.Fingers._table()
    assert (np.isnan(gap) == np.isnan(mine)).all() and np.nanmax(abs(gap - mine)) < 1e-7 and abs(tip - low).max() < 1e-9


def test_a_closed_table_is_forgotten():
    """Game after game with arms that move: what each one draws with was kept until the program ended."""
    import gc
    import weakref

    t = table()
    draws = weakref.ref(t.world.renderer)
    t.close()
    gc.collect()
    assert draws() is None


def test_moves():
    t = table()
    for seat, pocket in ((2, "C3"), (1, "D4")) + (((4, "B5"), (3, "A4")) if FULL else ()):
        assert t.picture(seat).image.std() > 20
        m = t.put(seat, pocket)
        assert (m.arm, m.end, t.where()[m.cube]) == (seat, pocket, pocket) and sits(t, m) and m.seconds > 5
    # a cube somebody knocked over isn't called placed: the table stops. Off both ways: the fingers bring one back that's only off the way they close
    q = t.world.cq["orange2"]
    t.world.d.qpos[q:q + 2] += 0.02
    with pytest.raises(TableStopped):
        t.put(2, "B1")
    t.close()


def test_helped():
    t = table("meeting", helped=True)
    still = t.world.d.qpos[t.world.qa[1]].copy()
    a = t.picture(1)
    m = t.put(1, B.PLATES["E1"][1])
    assert m.arm in (2, 3) and m.cube.startswith("blue") and sits(t, m)
    n = t.move(m.cube, B.PLATES["E5"][1])
    assert n.arm in (2, 3) and sits(t, n)
    assert abs(t.world.d.qpos[t.world.qa[1]] - still).max() < 0.002                       # it never moved
    assert np.linalg.norm(a.camera.eye[:2]) < 400 and (a.image != t.picture(1).image).any()
    t.clear()
    assert t.where() == B.HOME
    t.close()
    t.close()


@pytest.mark.skipif(not FULL, reason="whole games: FOURARMS_FULL=1")
@pytest.mark.parametrize("game", ["connect5", "meeting"])
@pytest.mark.parametrize("arm1", ["plays", "helped"])
def test_whole_games(tmp_path, game, arm1):
    done = run(Settings(game=game, table="arms", team="colours", arm1=arm1, view="nearest" if game == "connect5" else "whole", seed=3), str(tmp_path))
    assert [o["status"] for o in done] == ["finished"]
