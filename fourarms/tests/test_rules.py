"""The table's names and the two games' rules (G2)."""

import random

import pytest

from fourarms import board as B
from fourarms.rules import INVALID, PLACED, TAKEN, Connect5, Meeting
from fourarms.tables import TextTable, same


def test_the_shared_notes_names():
    for r in range(1, 6):
        for c in range(1, 6):
            assert B.cell(2, r, c) == f"{B.COLUMNS[c - 1]}{r}"
            assert B.cell(4, r, c) == f"{B.COLUMNS[r - 1]}{6 - c}"
            assert B.cell(3, r, c) == f"{B.COLUMNS[5 - c]}{6 - r}"
            assert B.cell(1, r, c) == f"{B.COLUMNS[5 - r]}{c}"
            assert all(B.own(s, B.cell(s, r, c)) == (r, c) for s in B.SEATS)
    for k in range(1, 6):
        assert [B.WAITING[f"{s}-{k}"] for s in (2, 4, 3, 1)] == [(-180 + 60 * k, -190), (-190, 180 - 60 * k), (180 - 60 * k, 190), (190, -180 + 60 * k)]
    assert B.CELLS["A1"] == (-120, -120) and B.CELLS["E5"] == (120, 120) and B.CELLS["B4"] == (-60, 60)
    assert B.HOME["orange1"] == "2-1" and B.HOME["blue6"] == "1-1" and B.HOME["orange6"] == "3-1" and B.HOME["blue1"] == "4-1"
    assert len(B.POCKETS) == 45 and len(B.CUBES) == 20


def test_the_grids_numbers():
    assert B.GRID["outline"]["across"] == pytest.approx(429, abs=0.5)
    assert (B.POCKET_LOW, round(B.POCKET_MOUTH, 1), B.CUBE, B.CUBE_CUT, B.GRID_HIGH) == (36.5, 40.8, 35, 3, 7)


def test_twelve_lines():
    assert len(B.LINES) == 12 and all(len(set(line)) == 5 for line in B.LINES) and len(set(map(frozenset, B.LINES))) == 12


def test_cubes_at_random_make_a_line_after_14_9():
    rng, total, n = random.Random(1), 0, 40000
    for _ in range(n):
        g, cells = Connect5(), list(B.CELLS)
        rng.shuffle(cells)
        for c in cells:
            g.play(g.seat, c)
            if g.over:
                break
        assert g.won
        total += g.tries
    assert total / n == pytest.approx(14.9, abs=0.1)


def test_a_taken_cell_costs_the_turn():
    g = Connect5()
    assert g.play(2, "C3") == PLACED and g.play(4, "C3") == TAKEN and g.play(3, None) == INVALID and g.seat == 1
    assert g.tries == 3 and g.board == {"C3": 2}
    with pytest.raises(ValueError):
        g.play(2, "A1")
    s = g.score()
    assert (s["taken"], s["invalid"], s["cubes"], s["success"]) == (1, 1, 1, False)


def test_an_invalid_answer_can_be_free():
    g = Connect5(invalid_counts=False)
    for _ in range(50):
        assert not g.over
        g.play(g.seat, None)
    assert g.tries == 0 and g.over


def test_any_colour_makes_the_line_and_the_limit_is_25():
    for line in B.LINES:
        g = Connect5()
        for c in line:
            g.play(g.seat, c)
        assert g.over and g.won and g.score()["perfect"] and g.score()["outside"] == 0 and g.score()["lines"] == [list(line)]
    g = Connect5()
    while not g.over:
        g.play(g.seat, "A1")
    assert g.tries == 25 and not g.won and g.score()["taken"] == 24


def test_with_all_20_down_any_cell_makes_a_line():
    rng, seen = random.Random(3), 0
    while seen < 30:
        cells = rng.sample(sorted(B.CELLS), 20)
        if any(all(k in cells for k in line) for line in B.LINES):
            continue
        seen += 1
        for last in set(B.CELLS) - set(cells):
            assert any(all(k in cells or k == last for k in line) for line in B.LINES)


def test_meeting_points_pockets():
    table = {"A1": "B1 A1 A2 B2", "A5": "B4 A4 A5 B5", "E5": "E4 D4 D5 E5", "E1": "E1 D1 D2 E2"}       # seats 2, 4, 3, 1
    for p, k in table.items():
        assert [B.PLATES[p][s] for s in (2, 4, 3, 1)] == k.split()
        x, y = B.CELLS[p]
        assert all(abs(B.CELLS[c][0] - x) <= 60 and abs(B.CELLS[c][1] - y) <= 60 for c in k.split())
    used = {c for p in B.PLATES.values() for c in p.values()}
    assert len(used) == 16 and used | set(B.LIDS) == set(B.CELLS) and not used & set(B.LIDS)
    assert {p: [B.helper(B.PLATES[p][1])] for p in B.PLATES} == {"A1": [2], "A5": [3], "E5": [3], "E1": [2]}
    assert {s: B.side(s, "A1") for s in B.SEATS} == {2: "near left", 4: "near right", 3: "far right", 1: "far left"}
    assert all(len({B.side(s, p) for p in B.PLATES}) == 4 for s in B.SEATS)


def test_luck_is_1_in_64():
    plates, met = list(B.PLATES), 0
    for i in range(256):
        g = Meeting()
        g.play({s: plates[i // 4 ** k % 4] for k, s in enumerate(B.SEATS)})
        met += g.won
    assert met * 64 == 256


def test_meetings_moves():
    g = Meeting()
    assert g.play({2: "A1", 4: "A1", 3: "E5", 1: None}) == [(2, None, "A1"), (4, None, "A1"), (3, None, "E5")]
    assert g.groups == [2] and not g.over
    assert g.play({2: "A1", 4: None, 3: "A1", 1: "A1"}) == [(3, "E5", "A1"), (1, None, "A1")]      # what changes nothing isn't played
    assert g.won and g.over and g.groups == [2, 4] and not g.score()["first_round"]
    g = Meeting()
    while not g.over:
        g.play(dict(zip(B.SEATS, B.PLATES)))
    assert len(g.rounds) == 6 and not g.won


def test_the_text_table():
    t = TextTable(helped=True)
    assert same(t.where())
    m = t.put(1, "C5")
    assert (m.arm, m.start, m.cube, m.end) == (3, "1-5", "blue10", "C5")
    assert t.put(1, "C1").arm == 2 and t.put(2, "A1").arm == 2
    with pytest.raises(ValueError):
        t.put(3, "C5")
    for c in ("B1", "B2", "B3", "B4"):
        t.put(2, c)
    assert t.put(2, "D1").start[0] in "43" and same(t.where())        # its row is empty: one of the fullest
    t.move("blue10", "E5")
    assert t.where()["blue10"] == "E5"
    t.clear()
    assert t.where() == B.HOME
