"""``arms: 3``: four players on three arms, players 2 and 4 share arm 2 (``players.py``). No simulator, no paid call."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from edwin_game import players, readcheck, seats
from edwin_game import run as R
from edwin_game.agents.claude import do_move_tool, system_prompt
from edwin_game.board import Board, stand_in
from edwin_game.dryrun import make_client
from edwin_game.games import make_game
from edwin_game.spend import Spender
from edwin_game.views import build_view, real_move, refusal_for, render_text
from edwin_sim import three_arms

THREE = {"robot": "gen3_lite", "arms": 3}
FOUR = {"robot": "gen3_lite"}
SQUARE, EYE = {**THREE, "table": "square"}, {**THREE, "table": "square_eye"}           # as it was built; the same, arm 1 looking for player 4
BOARDS = {"tictactoe": ("tictactoe", {}), "tictactoe4": ("tictactoe", {"n": 4}), "shape": ("team_build", {}),
          "connect4": ("connect4", {})}
CUBES = ("tictactoe", "tictactoe4")
# what a prompt may say of an arm: the one that makes the reader's own move
FINE = re.compile(r"with a robot arm\.|[Tt]he arm (?:then )?runs the whole motion itself")
SHARING = re.compile(r"\bshar|\bsame arm|\bthree\b|\bturned\b|\barms?\b", re.I)


def game(board, table=THREE, seed=0, **more):
    name, settings = BOARDS[board]
    return make_game(name, {**table, **settings, **more}, seed)


def prompt(g, p, view=None, picture=None):
    v = build_view(g, p, view or {}, picture=picture)
    tool = do_move_tool(p, v["tool_text"], True, not str(v["kind"]).startswith("own"), v.get("calls_them", "arm"))
    return "\n".join([system_prompt(v, p), render_text(v), json.dumps(tool)])


# ---------------------------------------------------------------------- the table
def test_without_the_switch_nothing_is_new():
    for t in ({}, FOUR, {**FOUR, "arms": 4}, {**FOUR, "arms": None}):
        g = make_game("tictactoe", t, 0)
        assert "arms" not in g.scene_config() and "robot_arms" not in g.setup_record()
        assert "calls_them" not in build_view(g, 1) and [g.arm_of(p) for p in seats.ARMS] == [1, 2, 3, 4]
    with pytest.raises(ValueError):
        make_game("tictactoe", {"arms": 3}, 0)                  # the SO-101's table has no such places
    with pytest.raises(ValueError):
        make_game("tictactoe", {**FOUR, "arms": 2}, 0)


@pytest.mark.parametrize("board", BOARDS)
def test_two_players_play_through_arm_2_with_their_own_pieces(board):
    g = game(board)
    assert g.scene_config()["arms"] == 3 and [g.arm_of(p) for p in seats.ARMS] == [1, 2, 3, 2]
    b, four = g.board0, game(board, FOUR).board0
    where = three_arms.waiting(g.scene)
    for p in (2, 4):
        mine = [i for i, pc in b.pieces.items() if pc.owner == p]
        assert mine and [tuple(b.places[b.on[i]].xy) for i in mine] == where[p][:len(mine)]
        assert all(b.can_reach(p, b.on[i]) for i in mine)
        assert all(b.can_reach(p, c) == four.can_reach(2, c) for c in g.targets(b))      # what arm 2 reaches, both
    for p in (1, 3):                    # where the three-arm table has places of their own for them; else the four-arm table's
        have = [tuple(pl.xy) for pl in b.places.values() if pl.owner == p]
        assert have == (where[p] if p in where else [tuple(pl.xy) for pl in four.places.values() if pl.owner == p])
    xy = [pl.xy for pl in b.places.values() if pl.kind == "slot"]
    assert min(np.linalg.norm(np.subtract(a, c)) for k, a in enumerate(xy) for c in xy[:k]) > 0.04       # a cube's width
    assert all(b.on[i] is not None for i, pc in b.pieces.items() if pc.movable)
    ids = [i for i in b.pieces if re.fullmatch(r"O\d+", i)]
    assert ids == [f"O{k + 1}" for k in range(len(ids))]


def test_a_player_never_moves_the_pieces_of_the_other_one_on_its_arm():
    g = game("tictactoe", turn_order=[2, 4, 1, 3])
    theirs = g.supply(4)[0]
    assert g.check(2, theirs, "B2") == f"{theirs} is not one of arm 2's pieces"
    assert not g.check(2, g.supply(2)[0], "B2")
    assert g.board.refuse(2, theirs, "B2") == f"{theirs} is not player 2's piece"           # the sim's own words
    assert not game("tictactoe", turn_order=[2, 4, 1, 3], pieces="team").check(2, theirs, "B2")


@pytest.mark.parametrize("board", BOARDS)
def test_text_and_sim_agree_on_every_move(board):
    from edwin_game.simcheck import check_game

    key = {"shape": "team_build"}.get(board, board)
    r = check_game(key, {**THREE, **BOARDS[board][1]}, 6, 0)
    assert not r["n_mismatches"] and not r["n_legal_list_mismatches"] and r["sim_says_legal"]


# ---------------------------------------------------------------------- the words
@pytest.mark.parametrize("kind", ("world_text", "own_text", "world_picture", "own_picture"))
@pytest.mark.parametrize("board", BOARDS)
@pytest.mark.parametrize("table", (THREE, FOUR, SQUARE, EYE), ids=("three", "four", "square", "eye"))
def test_no_prompt_says_who_shares_or_speaks_of_an_arm(board, kind, table):
    if "table" in table and board not in CUBES:
        pytest.skip("the square table has the two boards of cubes")
    for more in ({}, {"board": "blind"}, {"legal": "all"}, {"history": "all"}):
        if more.get("board") and kind.endswith("picture"):
            continue
        g = readcheck.position(BOARDS[board][0], {**table, **BOARDS[board][1]}, 1)
        for p in g.active_arms:
            said = FINE.sub("", prompt(g, p, {"kind": kind, "calls_them": "player", **more}, "x.png"))
            assert not SHARING.findall(said), said
            if kind.startswith("own"):
                assert not seats.shared_names(said)


@pytest.mark.parametrize("kind", ("own_picture", "own_text"))
@pytest.mark.parametrize("board", CUBES)
def test_nobody_is_told_that_an_arm_only_looks(board, kind):
    """The four players' words, the tool's included, are to the letter those of the table where arm 4 turns to look for player 4. A cell's row and
    column alone may differ: players 2 and 4 look from their own sides here."""
    a, b = (game(board, t, 5) for t in (SQUARE, EYE))
    for _ in range(5):
        for p in seats.ARMS:
            x, y = (prompt(g, p, {"kind": kind}, "x.png") for g in (a, b))
            assert not re.search(r"camera of|only look|broken|arm [1-4]", x + y, re.I)
            assert (x == y) or p in (2, 4)
            if kind == "own_picture":                          # in words, the board itself is drawn from that side too
                assert re.sub(r"row \d, column \d", "a cell", x) == re.sub(r"row \d, column \d", "a cell", y)
        m = a.legal_moves(a.to_move())[0]
        a.play(m), b.play(m)


@pytest.mark.parametrize("board", CUBES)
def test_the_four_players_words_differ_by_turn_colours_and_list_alone(board):
    """Without its order of turns, with its list put in order and its team's colour blanked, a player's text is the same for the four."""
    said = set()
    for p in seats.ARMS:
        lines = prompt(game(board, EYE), p, {"kind": "own_picture"}, "x.png").splitlines()
        moves = sorted(x for x in lines if x.startswith("- "))
        text = "\n".join([x for x in lines if not x.startswith(("Turns go", "- "))] + moves)
        said.add(re.sub(r"pieces are \w+, the other team's \w+\.", "pieces are COLOUR, the other team's COLOUR.", text))
    assert len(moves) >= 9 and len(said) == 1, said


def test_people_are_told_who_looks_and_who_moves():
    say = "player 4 decides from arm 1's camera, arm 4 moves its cube"
    assert [players.who_does_what(p, EYE) for p in seats.ARMS] == ["", "", "", say]
    assert not players.all_who([THREE, FOUR, SQUARE, {}]) and players.all_who([EYE, EYE, SQUARE]) == [say]
    assert players.who_does_what(4, {**EYE, "seats": {1: 2, 2: 4, 3: 3}}) == say


@pytest.mark.parametrize("board", BOARDS)
def test_both_tables_get_the_same_words(board):
    """Players 1 and 3 see the same side on both tables: with ``calls_them: player`` not a letter differs."""
    a, b = ((BOARDS[board][0], {**t, **BOARDS[board][1], **({"discs_per_arm": 4} if board == "connect4" else {})}) for t in (THREE, FOUR))
    for kind in ("own_text", "world_text"):
        x, y = make_game(*a, 3), make_game(*b, 3)
        for p in (q for q in (1, 3) if q in x.active_arms):
            assert prompt(x, p, {"kind": kind}) == prompt(y, p, {"kind": kind, "calls_them": "player"})


def test_the_four_players_get_the_same_rules_but_for_the_turns():
    g = game("tictactoe")
    said = {p: build_view(g, p, {"kind": "own_text"})["rules"].splitlines() for p in seats.ARMS}
    assert len({"\n".join(x for x in v if not x.startswith("Turns go")) for v in said.values()}) == 1
    assert len({"\n".join(v) for v in said.values()}) == 4


def test_the_words_must_be_true():
    with pytest.raises(ValueError):
        build_view(game("tictactoe"), 1, {"calls_them": "arm"})
    with pytest.raises(ValueError):
        build_view(game("tictactoe"), 1, {"calls_them": "robot"})
    with pytest.raises(ValueError):
        build_view(game("tictactoe"), 1, {"tool_text": "sim"})
    v = build_view(game("tictactoe"), 2, {"kind": "own_text", "arm_numbers": True})
    assert "You are player 2, one of four players" in system_prompt(v, 2) and "player 4 (your teammate)" in v["rules"]
    v = build_view(game("tictactoe"), 2, {"kind": "own_text", "own_words": {"across": "your partner"}})
    assert "you and your partner" in v["rules"]


def test_refusals_speak_of_players():
    g = game("tictactoe")
    g.play(g.legal_moves(1)[0])
    to = g.history[0]["to"]
    for kind in ("world_text", "own_text"):
        v = build_view(g, 2, {"kind": kind})
        assert "arm" not in refusal_for(g, v, g.check(2, g.supply(2)[0], to), g.supply(2)[0], to)
        assert "arm" not in refusal_for(g, v, g.check(2, "X1", "B2"), "X1", "B2")
        assert "reach" in refusal_for(g, v, "player 2 can't reach B2", "O1", "B2")


# ---------------------------------------------------------------------- each player's own side
@pytest.mark.parametrize("board", BOARDS)
def test_every_cell_goes_to_words_and_back_and_the_shared_arm_has_two_sides(board):
    g = game(board)
    cfg, four = g.scene_config(), game(board, FOUR).scene_config()
    for p in seats.ARMS:
        view = build_view(g, p, {"kind": "own_text"}) if p in g.active_arms else None
        for c in g.targets(g.board):
            said = seats.own_name(g.scene, p, c, cfg)
            assert seats.real_place(g.scene, p, said, cfg) == c
            assert said == seats.own_name(g.scene, {1: 1, 2: 1, 3: 3, 4: 3}[p], c, four)
            if view:
                assert real_move(g, view, g.supply(p) and view["my_pieces"][0], said)[1:] == (c, "")


@pytest.mark.parametrize("board,table", [(b, THREE) for b in ("tictactoe", "tictactoe4", "shape")] + [(b, t) for b in CUBES for t in (SQUARE, EYE)])
def test_the_words_fit_the_picture(board, table):
    """Where the shared arm's camera stands, a player's row 1 is lowest in its picture and its column 1 leftmost."""
    pytest.importorskip("mujoco")
    from edwin_game.picread import camera
    from edwin_sim.armview import to_pixels

    g = game(board, table)
    t = g.board0.t
    for p in seats.ARMS:
        bk = seats.book(g.scene, p, g.scene_config())
        T, fov = camera(t, g.scene, p, "own_picture")
        n = bk.shape[0]
        uv = {rc: to_pixels(T, np.array([[*t.places[c].xy, 0.0]]), fov_v=fov)[0][0] for rc, c in bk.at.items()}
        for k in range(1, n + 1):
            assert all(uv[r, k][1] > uv[r + 1, k][1] for r in range(1, n)), (p, "rows")
            assert all(uv[k, c][0] < uv[k, c + 1][0] for c in range(1, n)), (p, "columns")


# ---------------------------------------------------------------------- whole games
CFG = {"view": {}, "conditions": {"c": {}}, "retries": 1}


def played(tmp_path, board, seed, table=THREE, view=None, kind="random", ctx=None):
    name, settings = BOARDS[board]
    who = (1, 3) if board == "shape" else (1, 2, 3, 4)
    cfg = {**CFG, "game": name, "settings": {**table, **settings}, "view": view or {}, "agents": {a: {"kind": kind} for a in who}}
    path = str(tmp_path / f"{board}{seed}.jsonl")
    out = R.play_game(cfg, R.condition(cfg, "c"), seed, ctx or R.Ctx("t"), path)
    return out, [json.loads(x) for x in open(path)]


@pytest.mark.parametrize("kind", ("random", "planner", "follower"))
@pytest.mark.parametrize("board", BOARDS)
def test_a_whole_game_logs_the_player_and_the_arm(board, kind, tmp_path):
    for view in ({}, {"kind": "own_text"}):
        s, log = played(tmp_path, board, 1, view=view, kind=kind)
        assert s["status"] == "done" and not s["illegal"]
        turns = [r for r in log if r["type"] == "turn"]
        assert [r["arm"] for r in turns] == [log[0]["turn_order"][k % len(log[0]["turn_order"])] for k in range(len(turns))]
        assert all((r["robot_arm"], r["look"]) == {1: (1, None), 2: (2, "right"), 3: (3, None), 4: (2, "left")}[r["arm"]] for r in turns)
    assert all("robot_arm" not in r for r in played(tmp_path, board, 1, FOUR, kind=kind)[1])


@pytest.mark.parametrize("board", CUBES)
def test_the_log_says_who_looks_and_who_moves(board, tmp_path):
    s, log = played(tmp_path, board, 1, EYE, view={"kind": "own_text"})
    assert s["status"] == "done" and not s["illegal"]
    for r in (r for r in log if r["type"] == "turn"):
        assert (r["robot_arm"], r["look"]) == ({1: 1, 2: 2, 3: 3, 4: 2}[r["arm"]], None)
        assert ("who" in r) == (r["arm"] == 4) and r.get("who", "player 4 decides from arm 1's camera").startswith("player 4 decides from arm 1's camera")
    assert not any("who" in r for r in played(tmp_path, board, 1, SQUARE)[1])


@pytest.mark.parametrize("view", ({"kind": "own_text"}, {"kind": "world_text"}, {"kind": "own_text", "arm_numbers": True}))
def test_a_dry_game_of_four_llms_goes_through(view, tmp_path):
    pytest.importorskip("anthropic")
    asked = []
    ctx = R.Ctx("dry", Spender("dry", 1e6, 1e6, str(tmp_path / "l.jsonl")), make_client(seen=asked.append))
    s, _ = played(tmp_path, "tictactoe", 0, view=view, kind="claude", ctx=ctx)
    assert s["status"] == "done" and not s["failures"] and s["llm_calls"] == len(asked) and not s["illegal"]
    assert len({q["system"] for q in asked[:4]}) == 4                   # four players, each its own message


@pytest.mark.parametrize("board,table", [(b, THREE) for b in BOARDS] + [(b, EYE) for b in CUBES])
def test_whole_dry_games_never_name_an_arm_or_a_shared_place(board, table, tmp_path):
    """Every request of a game, refusals and second tries included."""
    pytest.importorskip("anthropic")
    from edwin_game.picturecheck import texts

    asked = []
    odd = ["ok"] * (2 if board == "shape" else 4) + ["taken", "ok", "garbled", "ok", "silent", "ok", "cut", "ok"]
    ctx = R.Ctx("dry", Spender("dry", 1e6, 1e6, str(tmp_path / "l.jsonl")), make_client(seen=asked.append, answers=odd))
    s, _ = played(tmp_path, board, 2, table, view={"kind": "own_text", "legal": "all"}, kind="claude", ctx=ctx)
    assert s["status"] == "done" and s["illegal"]
    for q in asked:
        said = FINE.sub("", "\n".join(texts(q, None)))
        assert not SHARING.findall(said) and not seats.shared_names(said), said


def test_the_reading_check_speaks_of_players():
    g = readcheck.position("team_build", {**THREE}, 1)
    for kind in ("world_text", "own_text"):
        q = readcheck.question(g, build_view(g, 3, {"kind": kind}))
        assert "arm" not in FINE.sub("", q["system"] + q["text"] + json.dumps(q["tool"]))
        whose = q["tool"]["input_schema"]["properties"]["pieces"]["items"]["properties"]["whose"]["enum"]
        assert q["truth"] and all(w in whose for _, w in q["truth"])
