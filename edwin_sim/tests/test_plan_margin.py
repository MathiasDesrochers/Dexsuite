"""The Gen3 lite planner sees what is near, not only what touches: another arm within ``MARGIN["arm"]`` (15 mm) is a hit.
Measured on its own with MuJoCo's shape-to-shape distance. Needs MuJoCo; no physics."""

import importlib.util
import os

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from edwin_sim import gen3lite as G, layout_gen3_lite as LG  # noqa: E402
from edwin_sim.gen3lite_arm import table_solid  # noqa: E402
from edwin_sim.gen3lite_plan import MARGIN, Planner  # noqa: E402

FAR = 0.05
MODEL = os.path.join(os.path.dirname(LG.__file__), "..", "dexsuite", "models", "manipulators", "gen3_lite", "assets",
                     "gen3_lite.xml")


@pytest.fixture(scope="module")
def planner():
    with pytest.MonkeyPatch.context() as mp:
        if importlib.util.find_spec("torch") is None:        # DexSuite's package wants it, the arm's file doesn't
            mp.setattr(G, "model_source", lambda: os.path.abspath(MODEL))
        yield Planner(2, {a: LG.arm_base_pose(a) for a in (1, 2, 3)}, LG.HOME_Q, table_solid(LG))


def air(pl, q):
    """(the least distance from the arm to a folded one, m, at most FAR; between what), the planner's margins not used."""
    pl._pose(q, 0.0)
    mine = [g for g, w in pl.what.items() if w == "me" and pl.m.geom_contype[g]]
    theirs = [g for g, w in pl.what.items() if w == "arm"]
    return min((pl.mj.mj_geomDistance(pl.m, pl.d, a, b, FAR, None), f"{pl.link[a]} - {pl.link[b]}") for a in mine for b in theirs)


def test_every_body_has_the_margin_of_its_shapes(planner):
    m = planner.m
    for g in range(m.ngeom):
        assert m.body_margin[m.geom_bodyid[g]] >= m.geom_margin[g]


def test_near_another_arm_is_a_hit(planner):
    rng = np.random.default_rng(1)
    near, missed = 0, []
    for _ in range(4000):
        q = rng.uniform(planner.lo, planner.hi)
        d, what = air(planner, q)
        if 0.0005 < d < MARGIN["arm"] - 0.0005:               # near, not touching, and clear of the line by the ruler's error
            near += 1
            hits = planner.hits(q, 0.0)
            if not any(" - arm " in h for h in hits):
                missed.append((what, round(1000 * d, 1)))
        if near == 40:
            break
    assert near == 40
    assert not missed, f"{len(missed)} of {near} near poses not seen: {missed[:5]}"
