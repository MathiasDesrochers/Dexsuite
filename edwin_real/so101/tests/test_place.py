"""Check 3: the marks. How good they are with 2 mm of noise, and what they refuse."""

import numpy as np
import pytest

from edwin_real.so101 import model, sheet
from edwin_real.so101 import place as P
from edwin_real.so101.move import Planner

DEG = model.DEG


@pytest.fixture(scope="module")
def touched():
    """Arm 1 a bit off its place, its zeros 3 deg off, the marks touched 1 mm off."""
    nom = P.nominal(1)
    true = P.Place(1, nom.pos + [0.008, -0.006, 0.004], nom.yaw + 2 * DEG)
    off = np.array([0, 3, -3, 2, -3]) * DEG
    rng = np.random.default_rng(3)
    return true, off, {k: P.by_hand(Planner(true), k, rng, 1.0, 2.0) - off for k in sheet.MARKS}


def test_it_finds_the_base_and_the_zeros(touched):
    true, off, Q = touched
    p, add, fit = P.solve(1, Q)
    assert np.linalg.norm((p.pos - true.pos)[:2]) < 0.004 and abs(p.yaw - true.yaw) < 1.2 * DEG
    assert p.measured and np.abs(add - off)[1:4].max() < 2.5 * DEG and max(fit["left_mm"]) < 5


def test_without_noise_a_spot_is_found_to_a_millimetre():
    rng = np.random.default_rng(0)
    nom = P.nominal(1)
    off = np.array([0, 2, -4, 3, 5]) * DEG
    Q = {k: P.by_hand(Planner(nom), k, rng, 0.0, 0.0) - off for k in sheet.MARKS}
    p, add, _ = P.solve(1, Q)
    # The zeros are held a little toward 0, so they aren't exact, nor is the base. What counts is: ask for a spot, get there.
    for x, y in sheet.SPOTS.values():
        at = np.array([x / 1000, y / 1000, 0.012])
        q, ok, *_ = Planner(p).ik(at, p.yaw + np.pi / 2, model.FOOT, init_q=Planner(p).ready_q(0.0))
        assert ok and np.linalg.norm(nom.to_table(model.point(q[:5] - add + off)) - at) < 0.0015


def test_marks_in_another_order_or_a_slip(touched):
    _, _, Q = touched
    with pytest.raises(P.BadMarks, match="don't fit together"):
        P.solve(1, {1: Q[2], 2: Q[1], 3: Q[3], 4: Q[4]})
    slip = {k: v.copy() for k, v in Q.items()}
    slip[4][0] += 4 * DEG
    with pytest.raises(P.BadMarks, match="don't fit together"):
        P.solve(1, slip)
    with pytest.raises(P.BadMarks, match="needs the marks"):
        P.solve(1, {1: Q[1]})


def test_a_base_far_from_its_place():
    nom = P.nominal(1)
    away = P.Place(1, nom.pos + [0.04, 0, 0], nom.yaw)
    rng = np.random.default_rng(1)
    with pytest.raises(P.BadMarks, match="Move it"):
        P.solve(1, {k: P.by_hand(Planner(away), k, rng, 0.0, 0.0) for k in sheet.MARKS})


def test_touching(rig):
    with rig(on=False) as (s, arm):
        q = P.by_hand(Planner(P.nominal(1)), 1, np.random.default_rng(0), 0, 0)
        s.hand([*q, model.CLOSED])
        assert np.abs(P.touch(arm) - q).max() < 0.1 * DEG
        s.hand([*q, 0.6])
        with pytest.raises(P.BadMarks, match="closed"):
            P.touch(arm)
        s.hand([*model.HOME, model.CLOSED])
        with pytest.raises(P.BadMarks, match="straight down"):
            P.touch(arm)
        s.hand([*q, model.CLOSED])
        s.clock.at(s.clock.now() + 0.2, lambda: s.hand([*(q + 3 * DEG), model.CLOSED]))
        with pytest.raises(P.BadMarks, match="moved"):
            P.touch(arm)
    with rig() as (s, arm):
        with pytest.raises(P.BadMarks, match="motors are on"):
            P.touch(arm)


def test_two_mm_of_noise():
    """Check 3, on 60 made-up arms (``python -m edwin_real.so101.place`` does 200 of each)."""
    r = P.study(2.0, 3.0, 3.0, n=60)
    assert np.median(r["base"]) < 0.004 and np.median(r["tip"]) < 0.003 and np.percentile(r["tip"], 95) < 0.006
    assert r["refused"] <= 6


def test_the_sheet(tmp_path):
    a = sheet.MARKS
    assert {k: (abs(x), abs(y)) for k, (x, y) in a.items()} == dict.fromkeys(a, (65.0, 65.0))
    assert sheet.CUT < sheet.RISER < sheet.BASE              # cut, it lies between arms 2 and 4
    sheet.main(str(tmp_path))
    for p in ("letter", "a4"):
        assert (tmp_path / f"so101_marks_{p}.pdf").read_bytes().startswith(b"%PDF")


def test_the_base_is_where_the_sheet_says():
    mj, m, d = model.mj()
    mj.mj_forward(m, d)
    front = -1.0
    for g in range(m.ngeom):
        if m.body(m.geom_bodyid[g]).name in ("base", "world") and m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            front = max(front, (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 0].max())
    assert np.linalg.norm(P.nominal(1).pos[:2]) - front == pytest.approx(sheet.BASE / 1000, abs=0.0005)
