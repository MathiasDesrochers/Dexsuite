"""Where an arm stands, from the four points of the sheet it touches."""

import json

import numpy as np
import pytest

from edwin_real import model as M
from edwin_real import place as P
from edwin_real import sheet
from fourarms import plan

DEG = M.DEG
ARM = 4
KS = P.points(ARM)
TRUE = P.Place(ARM, P.nominal(ARM).pos + [0.012, -0.018, -0.006], P.nominal(ARM).yaw + 3.0 * DEG)


def touched(true=TRUE, arm=ARM, **moved):
    out = {k: true.to_base(P.on_table(k)) for k in P.points(arm)}
    for k, v in moved.items():
        out[int(k[1:])] = out[int(k[1:])] + np.asarray(v, float) / 1000
    return out


def test_perfect_marks_give_the_place():
    p = P.solve(ARM, touched())
    assert np.allclose(p.pos, TRUE.pos, atol=1e-9) and p.yaw == pytest.approx(TRUE.yaw)
    assert p.check < 1e-9 and p.lean < 1e-6 and p.measured


@pytest.mark.parametrize("arm", (2, 3, 4))
def test_any_side_of_the_table(arm):
    n = P.nominal(arm)
    p = P.solve(arm, touched(n, arm))
    assert np.allclose(p.pos, n.pos) and np.allclose(p.R, n.R)
    assert np.linalg.norm(p.to_table(p.to_base([0.1, 0.05, 0.02])) - [0.1, 0.05, 0.02]) < 1e-12


@pytest.mark.parametrize("arm", (2, 3, 4))
def test_one_mm_of_noise(arm):
    """The worst of the 25 cells is 2.4 mm off or less, 19 times of 20; its own row too. A pocket takes a cube 5 mm off (the drops)."""
    r = P.noise_study(arm, n=4000)
    assert np.percentile(r["board"], 95) < 0.0035 and np.percentile(r["row"], 95) < 0.0035 and np.percentile(r["base"], 50) < 0.003


def test_marks_that_do_not_fit():
    a, b, c, last = KS
    with pytest.raises(P.BadMarks, match=f"points {a} and {b} are"):
        P.solve(ARM, touched(**{f"m{b}": (8, 8, 0)}))
    with pytest.raises(P.BadMarks, match=rf"\({last}\) comes out"):
        P.solve(ARM, touched(**{f"m{last}": (4, 4, 0)}))
    t = touched()
    t[a], t[b] = t[b], t[a]
    with pytest.raises(P.BadMarks):
        P.solve(ARM, t)
    with pytest.raises(P.BadMarks, match="needs the points"):
        P.solve(ARM, {a: t[a]})


def test_a_leaning_base_is_refused():
    a = 2.5 * DEG
    lean = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    with pytest.raises(P.BadMarks, match="leans 2.5 deg"):
        P.solve(ARM, {k: lean @ v for k, v in touched().items()})


def test_kept_until_somebody_says_it_moved(tmp_path, monkeypatch):
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    f = tmp_path / f"place_{ARM}.json"
    p = P.solve(ARM, touched())
    p.save(str(f))
    q = P.kept(ARM)
    assert np.allclose(p.pos, q.pos, atol=1e-5) and p.yaw == pytest.approx(q.yaw, abs=1e-4) and q.measured
    assert q.floor().measured and q.floor().height([0.3, 0, -q.pos[2]]) == pytest.approx(0) and not P.nominal(ARM).floor().measured
    (tmp_path / "table.json").write_text(json.dumps({"table": "grid", "arms": {str(ARM): [-700, 0, 45]}}))                # it stands elsewhere since
    assert P.kept(ARM) is None
    (tmp_path / "table.json").write_text(json.dumps({"arms": {str(ARM): [-700, 0, 45]}}))                                  # a file about an older table
    assert P.kept(ARM) is not None
    d = json.loads(f.read_text())
    del d["sheet"]
    f.write_text(json.dumps(d))                                                                                            # marks of an older sheet
    assert P.kept(ARM) is None
    with pytest.raises(P.BadMarks, match="an older sheet's"):
        P.Place.load(str(f))


def test_touching_with_the_pretend_arm(arm_on):
    """The whole of it: the arm's joints on each point, read through the driver, give the place."""
    pl = plan.Planner(ARM, {ARM: (TRUE.pos, TRUE.yaw)}, {}, grid=False)
    with arm_on(q=M.HOME, go=False) as (s, arm):
        with pytest.raises(P.BadMarks, match="must be closed"):
            P.touch(arm)
        s.grip = s._grip_to = 1.0
        with pytest.raises(P.BadMarks, match="leans"):
            P.touch(arm)
        got = {}
        for k in KS:
            s.q = pl.solutions(P.on_table(k) + [0, 0, M.TIP_CLOSED], plan.hand(0.0, 0.0, pl.out))[0] / DEG
            got[k] = P.touch(arm, reads=3)
    p = P.solve(ARM, got)
    assert np.linalg.norm(p.pos - TRUE.pos) < 1e-3 and abs(p.yaw - TRUE.yaw) < 0.1 * DEG


def test_the_sheet_is_the_boards():
    from fourarms.board import POCKETS

    assert all(np.allclose(v, POCKETS[c]) for c, v in sheet.CELLS.items())
    assert sorted(map(tuple, np.round(sheet.GRID["pockets"], 1).tolist())) == sorted(tuple(map(float, v)) for v in POCKETS.values())


def test_a_sheet_that_came_out_smaller(tmp_path, monkeypatch):
    """Printed at 94.2 %, "fit to page": its marks are nearer to each other. Once the code knows, the place is as right as on a whole one; before, it says no."""
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    true = P.Place(4, np.array([-0.449, 0.006, 0.044]), 0.02)
    touched = {k: true.to_base(0.9417 * P.on_table(k)) for k in P.points(4)}
    with pytest.raises(P.BadMarks, match="printed ruler"):
        P.solve(4, touched)
    (tmp_path / "place_4.json").write_text("{}")
    assert P.paper(0.9417) == [4] and P.printed() == 0.9417 and not (tmp_path / "place_4.json").exists()
    assert P.paper(0.9417) == []
    got = P.solve(4, touched)
    assert np.allclose(got.pos, true.pos, atol=1e-6) and abs(got.yaw - true.yaw) < 1e-6
    with pytest.raises(P.BadMarks, match="print it again"):
        P.paper(0.8)
    assert P.printed() == 0.9417
