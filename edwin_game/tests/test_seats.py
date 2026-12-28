"""An arm's own words (``seats.py``): every place to words and back, the half turn between facing arms, no shared name."""

from __future__ import annotations

import random

import pytest

from edwin_game import seats as S
from edwin_game.board import ARMS, BOARD_SCENES, Board

TEAMS = {"A": [1, 3], "B": [2, 4]}
CONFIGS = {"shape": {"cubes_per_arm": 6}, "tictactoe": {"teams": TEAMS, "pieces_per_arm": 5},
           "tictactoe4": {"teams": TEAMS, "pieces_per_arm": 4}, "connect4": {"teams": TEAMS, "discs_per_arm": 6}}
TURNED = {1: 3, 3: 1, 2: 4, 4: 2}


def random_board(scene: str, seed: int, config=None) -> Board:
    """Some of every arm's pieces put anywhere they fit (reach doesn't matter here)."""
    rng = random.Random(f"{scene}:{seed}")
    b = Board(scene, config or CONFIGS[scene])
    pieces = [p for p in b.pieces if b.pieces[p].movable]
    rng.shuffle(pieces)
    for pid in pieces[: rng.randrange(len(pieces))]:
        free = [p for p, pl in b.places.items() if not pl.blocked and
                (pl.kind in S.GRID_KINDS and b.at.get(p) is None or pl.kind == "column" and len(b.cols[p]) < 6)]
        if not free:
            break
        b.apply(pid, rng.choice(free))
    return b


def half_turn(scene: str, b: Board) -> Board:
    """The same board turned by half a turn: every piece to the place across, and to the arm across."""
    at = {tuple(round(float(x), 6) + 0.0 for x in pl.xy): p for p, pl in b.places.items()}
    across = {p: at[tuple(round(-float(x), 6) + 0.0 for x in pl.xy)] for p, pl in b.places.items()
              if pl.kind != "slot"}
    mine = {a: [p for p in b.pieces if b.pieces[p].owner == a and b.pieces[p].movable] for a in ARMS}
    out = Board(scene, b.scene_config)
    played = [pid for c in b.cols.values() for pid in c] + [p for p in b.on if b.places[b.on[p]].kind in S.GRID_KINDS]
    for pid in played:
        o = b.pieces[pid].owner
        out.apply(mine[TURNED[o]][mine[o].index(pid)], across[b.on[pid]])
    return out


# ---------------------------------------------------------------------- where things are
def test_where_the_arms_sit():
    assert [S.who(1, a) for a in ARMS] == ["you", "the arm on your left", "the arm across from you",
                                           "the arm on your right"]
    for a in ARMS:                             # from the positions, not the numbers
        f, left = S._axes(a)
        by = {S._side(a, b): S.np.array(S.SEATS[b]) for b in ARMS}
        assert by["left"] @ left == 1 and by["right"] @ left == -1 and by["across"] @ f == 1 and by["you"] @ f == -1


def test_grids_by_hand():
    c = CONFIGS["shape"]
    assert [S.own_name("shape", a, "A1", c) for a in ARMS] == [
        "row 1, column 1", "row 1, column 5", "row 5, column 5", "row 5, column 1"]
    assert [S.own_name("shape", a, "B4", c) for a in ARMS] == [
        "row 2, column 4", "row 4, column 4", "row 4, column 2", "row 2, column 2"]
    assert {S.own_name("shape", a, "C3", c) for a in ARMS} == {"row 3, column 3"}        # the middle: the same for all


def test_connect4_by_hand():
    c = CONFIGS["connect4"]
    assert [S.own_name("connect4", a, "c1", c) for a in ARMS] == ["column 1", "column 7", "column 7", "column 1"]
    assert {S.own_name("connect4", a, "c4", c) for a in ARMS} == {"column 4"}
    near = {a: S.book("connect4", a, c).left_end_near for a in ARMS}
    assert near == {1: True, 3: True, 2: False, 4: False}                                # 1 and 2: mirror images


# ---------------------------------------------------------------------- check 2: words and back
@pytest.mark.parametrize("scene", BOARD_SCENES)
def test_every_place_and_piece_to_words_and_back(scene):
    c = CONFIGS[scene]
    b = Board(scene, c)
    for arm in ARMS:
        names = {p: S.own_name(scene, arm, p, c) for p in b.places}
        assert len(set(names.values())) == len(b.places)
        for p, words in names.items():
            assert S.real_place(scene, arm, words, c) == p
            assert S.real_place(scene, arm, " " + words.upper().replace(",", " ") + ".", c) == p
            assert not S.shared_names(words)
        for pid in (p for p in b.pieces if b.pieces[p].movable):
            words = S.own_piece(scene, arm, pid, c)
            assert S.real_piece(scene, arm, words, c) == pid and not S.shared_names(words)


def test_words_that_fit_no_place():
    c = CONFIGS["shape"]
    assert S.real_place("shape", 3, "Column 2, row 4", c) == S.real_place("shape", 3, "(row 4, col 2)", c) == "B4"
    for bad in ("B2", "row 6, column 1", "row 2", "", "the middle", "row 2, column 3, column 4", None):
        with pytest.raises(S.NoSuchPlace):
            S.real_place("shape", 1, bad, c)
    with pytest.raises(ValueError):
        S.own_name("jenga", 1, "out", {})


def test_the_words_are_settings():
    c = CONFIGS["shape"]
    w = {"cell": "{row} away, {col} from the left", "across": "your partner"}
    assert S.own_name("shape", 1, "B4", c, w) == "2 away, 4 from the left"
    assert S.real_place("shape", 1, "2 away, 4 from the left", c, w) == "B4"
    assert "your partner" in S.describe("shape", 1, {"green1": "B4"}, c, words=w)
    with pytest.raises(ValueError):
        S.own_name("shape", 1, "B4", c, {"cel": "x"})
    with pytest.raises(ValueError):
        S.own_name("shape", 1, "B4", c, {"cell": "row {row}"})          # two places with the same words


# ---------------------------------------------------------------------- check 4: the half turn
@pytest.mark.parametrize("scene", BOARD_SCENES)
def test_facing_arms_read_the_same_board_turned(scene):
    c = CONFIGS[scene]
    for seed in range(50):
        b = random_board(scene, seed)
        turned = half_turn(scene, b)
        for arm in ARMS:
            assert (S.describe(scene, TURNED[arm], b, c, supply=False)
                    == S.describe(scene, arm, turned, c, supply=False))
            assert S.own_json(scene, TURNED[arm], b, c) == S.own_json(scene, arm, turned, c)


def test_the_drawing():
    text = S.describe("shape", 1, {"red1": "A2", "green1": "D3", "blue1": "s2_1"}, {"blocked": ["B5"]}, supply=False)
    assert text.splitlines() == [
        "    1 2 3 4 5", "  5 . . . . .   far side", "  4 . . A . .", "  3 . . . . .", "  2 . . . . #",
        "  1 . Y . . .   your side",
        "(rows are counted from the nearest to you, columns from your left; . empty, # blocked, Y your cube, "
        "A a cube of the arm across from you)"]
    c4 = S.describe("connect4", 3, {"X4": "c7", "O1": "c7", "X1": "c1"}, CONFIGS["connect4"], supply=False)
    assert c4.splitlines()[5:7] == ["  2   O   .   .   .   .   .   .", "  1   X   .   .   .   .   .   X"]


# ---------------------------------------------------------------------- only what is in view
def test_visible_only():
    c = CONFIGS["shape"]
    on = {"red1": "A2", "green1": "D3", "green2": "s3_1"}
    grid = [p for p, pl in Board("shape", c).places.items() if pl.kind == "spot"]
    full = S.describe("shape", 1, on, c)
    assert full == S.describe("shape", 1, on, c, visible=list(Board("shape", c).places) + list(on))
    part = S.describe("shape", 1, on, c, visible=[p for p in grid if p != "E5"] + ["red1"])
    lines = part.splitlines()
    assert lines[1] == "  5 . . . . ?   far side" and lines[2] == "  4 . . . . ."        # green1 isn't in view
    assert "Y your cube" in part and "across" not in part and "? not in view" in part and "supply" not in part
    rack = S.describe("connect4", 1, {"X1": "c2", "O1": "c2"}, CONFIGS["connect4"], visible=["c1", "c2", "O1"],
                      supply=False).splitlines()
    assert rack[5][:11] == "  2   .   O" and rack[6][:14] == "  1   .   ?   " and rack[6][14] == "?"


def test_from_the_sims_own_state():
    c = CONFIGS["connect4"]
    b = random_board("connect4", 3)
    pieces = [{"id": p, "on": pl, "movable": True, "pos": [0, 0, b.cols[pl].index(p) if pl in b.cols else 0]}
              for p, pl in b.on.items()]
    random.Random(0).shuffle(pieces)
    for arm in ARMS:
        assert S.describe("connect4", arm, {"pieces": pieces, "places": []}, dict(c, c4={"offs": object()})) \
            == S.describe("connect4", arm, b, c)


@pytest.mark.parametrize("scene", BOARD_SCENES)
def test_no_shared_name_in_a_description(scene):
    import json

    for seed in range(50):
        b = random_board(scene, seed)
        for arm in ARMS:
            assert not S.shared_names(S.describe(scene, arm, b, CONFIGS[scene]))
            assert not S.shared_names(json.dumps(S.own_json(scene, arm, b, CONFIGS[scene])))


def test_shared_names_are_found():
    for bad in ("put it on B3", "c4 is full", "slot s1_2", "arm 3 passed", "Arms 1 and 3", "red2 -> x", "X10", "tile_C3",
                "row A nearest", "team B", '{"arm": 1}'):
        assert S.shared_names(bad), bad
    assert not S.shared_names("row 2, column 4 of 5; cube 1; the arm across from you; Turn 3; X your team")
