"""Three arms, four players (``arms: 3``): who plays with which arm, whose piece is whose, and the four-arm table as it was.
No physics: the paper table of ``edwin_game.board``. The moves planned on paper need MuJoCo and are skipped without it."""

import json

import numpy as np
import pytest

from edwin_game.board import StandInTable, _Anything
from edwin_sim import layout_gen3_lite as LG
from edwin_sim import scenes, three_arms as T

CUBE_BOARDS = ("tictactoe", "tictactoe4", "shape")
BOARDS = CUBE_BOARDS + ("connect4",)


def table(scene, **config):
    config = {"robot": "gen3_lite", **config}
    t = StandInTable(scene, config)
    getattr(scenes, "build_" + scenes.BUILDERS[scene])(t, _Anything(), _Anything(), **config)
    t._load_reach()
    return t


def board_place(t):
    return next(k for k, p in t.places.items() if p.kind in ("spot", "cell", "column") and not p.blocked)


def pieces_of(t, player):
    return [k for k, p in t.pieces.items() if p.owner == player and p.movable]


def moved_by(t, monkeypatch):
    """The moves that get past the refusals: [(arm, piece, target, who asked)], nothing really moved."""
    from edwin_sim import moves_gen3

    out = []

    def run(t, arm, pid, target, who=None):
        out.append((arm, pid, target, who))
        return {"ok": True, "reason": "done", "moved": True, "error_m": 0.0}

    monkeypatch.setattr(moves_gen3, "run_move", run)

    class World:
        t, dt = 0, 0.01

    class Arm:
        path, qd_seen, reach_deg, lag = [], np.zeros(6), np.zeros(6), 0.0
        home, n = np.zeros(6), 6

        def start_path(self):
            pass

        def q(self):
            return np.zeros(6)

    t.world, t.arms = World(), {a: Arm() for a in t.L.ARM_DIRS}
    return out


def test_who_plays_with_which_arm():
    assert [T.arm_of(p) for p in (1, 2, 3, 4)] == [1, 2, 3, 2]
    assert [T.look_of(p) for p in (1, 2, 3, 4)] == [None, "right", None, "left"]
    assert [T.sees_as(p) for p in (1, 2, 3, 4)] == [1, 1, 3, 3]
    with pytest.raises(ValueError):
        T.arm_of(5)


def test_the_broken_arm_looks_for_player_4_and_never_moves(monkeypatch):
    """``square_eye`` is the square table but for who looks: the same places, the same arms moving, player 4's picture from the arm that stands there."""
    monkeypatch.delenv("EDWIN_EYE_FINGERS", raising=False)
    assert T.table_of({"arms": 3, "table": "square_eye"}) == T.EYE
    assert [T.eye_of(p, T.EYE) for p in (1, 2, 3, 4)] == [None, None, None, next(iter(T.still(T.EYE)))]
    assert [T.eye_of(p, t) for t in (None, "square") for p in (1, 2, 3, 4)] == [None] * 8
    assert [T.look_of(p, T.EYE) for p in (1, 2, 3, 4)] == [None] * 4 and [T.look_of(p, "square") for p in (2, 4)] == ["right", "left"]
    assert [T.real_number(a, T.EYE) for a in (1, 2, 3, T.eye_of(4, T.EYE))] == [2, 4, 3, 1]
    for board in ("tictactoe", "tictactoe4"):
        assert T.waiting(board, T.EYE) == T.waiting(board, "square")
        assert all(T.leans(T.EYE, a) == T.leans("square", a) for a in (1, 2, 3))
    (base, yaw, q, keep), (base0, yaw0, q0, keep0) = (next(iter(T.still(t).values())) for t in (T.EYE, "square"))
    assert np.allclose(base, base0) and yaw == yaw0 and keep == keep0 == 0.1 and not np.allclose(q, q0)     # the same corner; standing, not folded
    name = T.eye_of(4, T.EYE)
    assert T.fingers(name, T.EYE) == 1.0
    monkeypatch.setenv("EDWIN_EYE_FINGERS", "open")
    assert T.fingers(name, T.EYE) == 0.0
    monkeypatch.setenv("EDWIN_EYE_FINGERS", "half")
    with pytest.raises(ValueError):
        T.fingers(name, T.EYE)


@pytest.mark.parametrize("scene", BOARDS)
def test_three_arms_four_players(scene):
    t = table(scene, arms=3)
    assert list(t.L.ARM_DIRS) == [1, 2, 3] and t.players == [1, 2, 3, 4]
    given = T.waiting(scene)
    for p in t.players:
        spots = [tuple(pl.xy) for pl in t.places.values() if pl.kind == "slot" and pl.owner == p]
        assert spots and len(pieces_of(t, p)) >= 3
        if p in given:
            assert spots == given[p]
    slots = [pl.xy for pl in t.places.values() if pl.kind == "slot"]
    apart = min(np.linalg.norm(a - b) for i, a in enumerate(slots) for b in slots[:i])
    assert apart > LG.PITCH - 1e-6                          # room for the fingers between any two


@pytest.mark.parametrize("scene", BOARDS)
def test_four_arms_as_they_were(scene):
    """No ``arms``, or 4: the layout module itself, untouched."""
    for extra in ({}, {"arms": 4}):
        t = table(scene, **extra)
        assert t.L is LG and not t.three and t.players == [1, 2, 3, 4]
        assert all(t.arm_of(a) == a and t.who(a) == f"arm {a}" for a in t.players)
        slots = LG.corner_slots()
        assert all(tuple(p.xy) == slots[p.owner][int(k.split("_")[1]) - 1]
                   for k, p in t.places.items() if p.kind == "slot")
        assert "players" not in state(t)


def state(t):
    class World:
        t, dt = 0, 0.01

    t.world = World()
    return t.get_state()


def test_only_the_gen3_lite_and_the_boards():
    with pytest.raises(ValueError):
        table("tictactoe", robot="so_101", arms=3)
    with pytest.raises(ValueError):
        StandInTable("jenga", {"robot": "gen3_lite", "arms": 3})
    with pytest.raises(ValueError):
        table("tictactoe", arms=2)


@pytest.mark.parametrize("scene", BOARDS)
def test_a_piece_moves_with_its_players_arm(scene, monkeypatch):
    t = table(scene, arms=3)
    done = moved_by(t, monkeypatch)
    to = board_place(t)
    for p in t.players:
        pid = pieces_of(t, p)[0]
        r = t.do_move(p, pid, to)
        assert r["ok"] and (r["player"], r["arm"]) == (p, T.arm_of(p))
        assert done[-1] == (T.arm_of(p), pid, to, f"player {p}")
        assert (t.log[-1]["player"], t.log[-1]["arm"]) == (p, T.arm_of(p))


@pytest.mark.parametrize("scene", BOARDS)
def test_nobody_moves_someone_elses_piece(scene, monkeypatch):
    t = table(scene, arms=3)
    done = moved_by(t, monkeypatch)
    to = board_place(t)
    for p in t.players:
        for q in t.players:
            if p != q:
                pid = pieces_of(t, q)[0]
                r = t.do_move(p, pid, to)
                assert not r["ok"] and r["moved"] is False and r["reason"] == f"{pid} is not player {p}'s piece"
    assert done == []
    assert t.do_move(5, pieces_of(t, 1)[0], to)["reason"] == "no player 5: players are 1 to 4"


def test_a_teammates_piece_only_where_the_game_says_so():
    t = table("tictactoe", arms=3, pieces="team")
    assert scenes.not_yours(t, 1, pieces_of(t, 3)[0]) == ""
    assert scenes.not_yours(t, 1, pieces_of(t, 2)[0]) != ""


def test_a_player_without_a_team_gets_no_pieces():
    t = table("shape", arms=3, teams={"A": [1, 3]})
    assert pieces_of(t, 1) and pieces_of(t, 3) and not pieces_of(t, 2) and not pieces_of(t, 4)


@pytest.mark.parametrize("scene", BOARDS)
def test_reach_is_the_spots_own(scene):
    """The reach measured on the four-arm table follows the spot on the table, not its name there."""
    four, three = table(scene), table(scene, arms=3)
    at = {k: p.xy for k, p in four.places.items()}
    known = 0
    for k, p in three.places.items():
        was = T.same_place(p.xy, at)
        for player in three.players:
            arm = T.arm_of(player)
            if was is not None:
                assert three.can_reach(player, k) == four.can_reach(arm, was)
                assert three.can_take(player, k) == four.can_take(arm, was)
                known += 1
    assert known
    for p in three.players:                                  # each player's own places and the whole board
        assert all(three.can_reach(p, k) for k, pl in three.places.items() if pl.kind != "slot" or pl.owner == p)


def test_what_an_llm_reads_does_not_say_who_shares():
    from edwin_sim.armview import Views

    t = table("tictactoe", arms=3)
    s = state(t)
    assert [p["arm"] for p in s["players"]] == [1, 2, 3, 2]
    v = Views()
    v.t = t
    text = v.get_view(4, "world_text")["text"]
    assert "arm" not in text and [p["id"] for p in json.loads(text)["players"]] == [1, 2, 3, 4]


@pytest.mark.parametrize("scene", CUBE_BOARDS)
def test_the_two_looks(scene):
    right, left = T.look_q(scene, "right"), T.look_q(scene, "left")
    assert right.shape == left.shape == (6,) and right[0] < 0 < left[0]       # the base turns each way


@pytest.mark.parametrize("scene", ("tictactoe",))
def test_moves_on_paper(scene):
    pytest.importorskip("mujoco")
    from edwin_sim.moves_gen3 import paper
    from edwin_sim.plancheck_gen3 import PaperTable

    t = PaperTable(scene, arms=3)
    assert t.planner(4).id == 2
    for p in (2, 4):
        s, why = paper(t, p, f"s{p}_1", "B2", t.planner(p), crowded=True)
        assert s, why
