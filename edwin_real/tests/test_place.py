"""Where the arm stands, from the four marks; and the printed sheet is really 1:1."""

import re

import numpy as np
import pytest

from edwin_real import model as M
from edwin_real import place as P
from edwin_real import sheet

DEG = M.DEG
TRUE = P.Place(1, np.array([0.012, -0.318, 0.004]), 93.0 * DEG)


def touched(true=TRUE, **moved):
    out = {k: true.to_base(P.on_table(k)) for k in sheet.MARKS}
    for k, v in moved.items():
        out[int(k[1:])] = out[int(k[1:])] + np.asarray(v, float) / 1000
    return out


def test_perfect_marks_give_the_place():
    p = P.solve(1, touched())
    assert np.allclose(p.pos, TRUE.pos, atol=1e-9) and p.yaw == pytest.approx(TRUE.yaw)
    assert p.check < 1e-9 and p.lean < 1e-6 and p.measured


@pytest.mark.parametrize("arm", (1, 2, 3, 4))
def test_any_side_of_the_table(arm):
    n = P.nominal(arm)
    p = P.solve(arm, touched(n))
    assert np.allclose(p.pos, n.pos) and np.allclose(p.R, n.R)
    assert np.linalg.norm(p.to_table(p.to_base([0.1, 0.05, 0.02])) - [0.1, 0.05, 0.02]) < 1e-12


def test_one_mm_of_noise():
    """The sheet's check 3: about 2 mm."""
    r = P.noise_study(n=4000)["all four"]
    assert np.percentile(r["spots"], 95) < 0.002 and np.percentile(r["base"], 50) < 0.002


def test_marks_that_do_not_fit():
    with pytest.raises(P.BadMarks, match="marks 1 and 2 are"):
        P.solve(1, touched(m2=(8, 8, 0)))
    with pytest.raises(P.BadMarks, match="mark 4 comes out"):
        P.solve(1, touched(m4=(4, 4, 0)))
    t = touched()
    t[1], t[2] = t[2], t[1]
    with pytest.raises(P.BadMarks):
        P.solve(1, t)
    with pytest.raises(P.BadMarks, match="needs the marks"):
        P.solve(1, {1: t[1]})


def test_a_leaning_base_is_refused():
    a = 2.5 * DEG
    lean = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    with pytest.raises(P.BadMarks, match="leans 2.5 deg"):
        P.solve(1, {k: lean @ v for k, v in touched().items()})


def test_saved_and_read_back(tmp_path):
    p = P.solve(1, touched())
    p.save(str(tmp_path / "place.json"))
    q = P.Place.load(str(tmp_path / "place.json"))
    assert np.allclose(p.pos, q.pos, atol=1e-5) and p.yaw == pytest.approx(q.yaw, abs=1e-4) and q.measured
    assert q.floor().measured and q.floor().height([0.3, 0, -0.004]) == pytest.approx(0)
    assert not P.nominal(1).floor().measured


def test_touching_with_the_pretend_arm(arm_on):
    """The whole of it: the arm's joints on each mark, read through the driver, give the place."""
    from edwin_real import move

    G, pl = move._sim()[0], move.planner(TRUE)
    with arm_on(q=M.HOME, go=False) as (s, arm):
        with pytest.raises(P.BadMarks, match="must be closed"):
            P.touch(arm)
        s.grip = s._grip_to = 1.0
        with pytest.raises(P.BadMarks, match="leans"):
            P.touch(arm)
        got = {}
        for k in sheet.MARKS:
            q = pl.solutions(P.on_table(k) + [0, 0, M.TIP_CLOSED], G.hand_down(0.0))[0]
            s.q = q / DEG
            got[k] = P.touch(arm, reads=3)
    p = P.solve(1, got)
    assert np.linalg.norm(p.pos - TRUE.pos) < 1e-3 and abs(p.yaw - TRUE.yaw) < 0.1 * DEG


def test_the_spots_are_the_sims_places():
    from edwin_sim import layout_gen3_lite as L

    g = L.grid(5)
    for k, v in sheet.SPOTS.items():
        assert np.allclose(1000 * np.array(g[k]), v), "the sim's board changed: print a new sheet"
    for v in list(sheet.MARKS.values()) + list(sheet.SPOTS.values()):
        assert L.place_reach_ok(1, np.array(v) / 1000)


@pytest.mark.parametrize("paper", sheet.PAPER)
def test_the_sheet_is_one_to_one(paper):
    """The boxes in the file are where MARKS says, in printed millimetres; nothing in the printer's blank edge."""
    d = sheet.draw(paper).decode("latin-1")
    w, h = sheet.PAPER[paper]
    box = re.search(r"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", d)
    assert [float(x) / 72 * 25.4 for x in box.groups()] == pytest.approx([w, h], abs=0.01)
    assert "/PrintScaling /None" in d
    mm = 25.4 / 72
    boxes = [[float(v) * mm for v in m] for m in re.findall(r"([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re", d)]
    at = [(x + bw / 2 - w / 2, y + bh / 2 - h / 2) for x, y, bw, bh in boxes if abs(bw - 24) < 0.01]
    assert np.allclose(sorted(at), sorted(sheet.MARKS.values()), atol=0.01)
    lines = [[float(v) * mm for v in m] for m in re.findall(r"([\d.]+) ([\d.]+) m ([\d.]+) ([\d.]+) l", d)]
    longs = [L for L in lines if abs(np.hypot(L[2] - L[0], L[3] - L[1]) - 100) < 0.01]
    assert len(longs) == 2
    for L in lines:
        assert 6 < min(L[0], L[2]) and max(L[0], L[2]) < w - 6 and 6 < min(L[1], L[3]) and max(L[1], L[3]) < h - 6
