"""The blind view (``view.board: blind``): the agent isn't told where any piece is, through anything it is shown."""

from __future__ import annotations

import json
import os

import pytest

from edwin_game.agents import make_agent
from edwin_game.games import make_game
from edwin_game.games.base import Move
from edwin_game.tests.test_games import _Ctx, _FakeClient
from edwin_game.views import blind_settings, build_view, render_text

BLIND = {"board": "blind"}


def _drop(game, column):
    """The arm whose turn it is drops its next piece in ``column``."""
    arm = game.to_move()
    game.play(Move(arm, game.supply(arm)[0], column))


def _answer(to, arm, piece="next", tid="toolu_1"):
    return ([{"type": "tool_use", "id": tid, "name": "do_move", "input": {"arm": arm, "piece": piece, "to": to}}],
            "tool_use")


def _request(game, view_settings, tmp_path):
    """The exact request the Claude agent sends for the arm to move."""
    arm = game.to_move()
    client = _FakeClient([_answer("c3", arm)])
    agent = make_agent({"kind": "claude"}, arm, "0", _Ctx(client, tmp_path))
    agent.act(build_view(game, arm, view_settings))
    return client.messages.calls[0]


def _full_c3_game(seed=0):
    g = make_game("connect4", {"win_length": 7}, seed)
    for _ in range(6):
        _drop(g, "c3")          # column 3 is now full
    for c in ("c4", "c4"):
        _drop(g, c)
    return g


def _other_game(seed=0):
    g = make_game("connect4", {"win_length": 7}, seed)
    for c in ("c5", "c6", "c1", "c4", "c2", "c5", "c5", "c3"):
        _drop(g, c)
    return g


# ---------------------------------------------------------------------- blind means blind
def test_same_turn_different_boards_same_prompt(tmp_path):
    a, b = _full_c3_game(), _other_game()
    assert a.turn == b.turn == 8 and a.board.cols != b.board.cols and len(a.board.cols["c3"]) == 6
    assert _request(a, BLIND, tmp_path) == _request(b, BLIND, tmp_path)
    # seen, the two boards give different prompts
    assert _request(a, {}, tmp_path) != _request(b, {}, tmp_path)


def test_same_prompt_across_seeds_with_one_list_order(tmp_path):
    view = {"board": "blind", "order": "canonical"}
    assert _request(_full_c3_game(1), view, tmp_path) == _request(_other_game(2), view, tmp_path)


def test_same_prompt_in_the_other_board_games(tmp_path):
    for name, cells in (("tictactoe", ("A1", "B1", "A2", "B3")), ("team_build", None)):
        a, b = make_game(name, {}, 3), make_game(name, {}, 3)
        for k in range(2):
            for g, pick in ((a, 0), (b, -1)):
                arm = g.to_move()
                g.play(g.legal_moves(arm)[pick])
        assert a.board.on != b.board.on
        assert _request(a, BLIND, tmp_path) == _request(b, BLIND, tmp_path)


def test_nothing_about_the_pieces_is_shown():
    g = _full_c3_game()
    v = build_view(g, g.to_move(), BLIND)
    assert sorted(m["to"] for m in v["legal_moves"]) == [f"c{i}" for i in range(2, 7)]     # c3 is full, still listed;
    assert v["arm"] == 1                                    # with its camera, arm 1 keeps to the five middle columns (S14)
    assert {m["piece"] for m in v["legal_moves"]} == {"next"}                              # no supply count
    assert v["history"] == [] and v["board"] is None and v["board_text"] is None and v["my_pieces"] is None
    text = render_text(v)
    for word in ("Turn", "Board", "supply", "played", "X1", "X3", "full"):
        assert word not in text, word
    assert "Turn 8." in render_text(build_view(g, g.to_move(), {"board": "blind", "blind": {"show_turn": True}}))


def test_blind_tool_names_no_example_place(tmp_path):
    g = make_game("connect4", {}, 0)
    tool = _request(g, BLIND, tmp_path)["tools"][0]
    assert "c4" not in json.dumps(tool) and "B2" not in json.dumps(tool)
    assert "c4" in json.dumps(_request(g, {}, tmp_path)["tools"][0])        # seen: the sim's own description


def test_blind_settings_are_checked():
    assert blind_settings({}) is None
    with pytest.raises(ValueError):
        blind_settings({"board": "hidden"})
    with pytest.raises(ValueError):
        blind_settings({"board": "blind", "blind": {"show_tun": True}})


# ---------------------------------------------------------------------- the runner: a full column in the blind game
def _play_full_column(tmp_path, refusal):
    """Every arm always answers c3: the seventh drop finds it full."""
    from edwin_game import run as R

    class Messages:
        def __init__(self):
            self.calls = []

        def create(self, **params):
            import anthropic

            self.calls.append(json.loads(json.dumps(params)))
            arm = params["tools"][0]["input_schema"]["properties"]["arm"]["enum"][0]
            content, stop = _answer("c3", arm, tid=f"toolu_{len(self.calls)}")
            return anthropic.types.Message.model_validate(
                {"id": "msg_x", "type": "message", "role": "assistant", "model": params["model"], "content": content,
                 "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 900, "output_tokens": 40}})

    client = type("C", (), {"messages": Messages()})()
    cfg = {"game": "connect4", "settings": {"win_length": 7, "max_turns": 8}, "retries": 1,
           "view": {"board": "blind", "blind": {"refusal": refusal}}, "conditions": {"blind": {}},
           "agents": {a: {"kind": "claude"} for a in (1, 2, 3, 4)}}
    ctx = _Ctx(client, tmp_path)
    ctx.run_id, ctx.log_mode, ctx.fatal = "t", "full", None
    path = os.path.join(tmp_path, f"{refusal}.jsonl")
    summ = R.play_game(cfg, R.condition(cfg, "blind"), 0, ctx, path)
    return summ, client.messages.calls, [json.loads(line) for line in open(path)]


def test_full_column_loses_the_turn_and_says_nothing(tmp_path):
    summ, calls, log = _play_full_column(tmp_path, "lose")
    assert summ["moves"] == 6 and summ["passes"] == 2 and len(calls) == 8          # one call a turn: no retry
    lost = [r for r in log if r["type"] == "turn" and r["result"] == "passed"]
    assert [r["why"] for r in lost] == ["column c3 is full"] * 2                   # the log knows why
    assert "full" not in json.dumps([c["messages"] for c in calls])                # no arm was told
    assert [r["move"]["piece"] for r in log if r.get("move")][:2] == ["X1", "O1"]  # "next" became the real piece
    assert summ["choices"][0] == [1, "c3", summ["choices"][0][2]] and len(summ["choices"]) == 8


def test_full_column_with_a_generic_refusal(tmp_path):
    summ, calls, _ = _play_full_column(tmp_path, "generic")
    assert len(calls) == 10                                                         # one more try on each
    results = [m for c in calls for m in c["messages"] if m["role"] == "user" and isinstance(m["content"], list)]
    assert results and all("That move can't be done." in r["content"][0]["content"] for r in results)
    assert "full" not in json.dumps(results)


def test_where_the_pieces_went():
    from edwin_game.run import where_pieces_went

    games = [{"choices": [[1, "c3", ["c1", "c3"]], [2, None, ["c3", "c5"]], [1, "c3", ["c1", "c3"]]],
              "landed": [[1, "c3"]]}]
    w = where_pieces_went(games)
    assert w["decisions"] == 2 and w["no_answer"] == 1
    assert w["places"] == {"c1": {"chosen": 0, "even": 1.0, "landed": 0},
                           "c3": {"chosen": 2, "even": 1.0, "landed": 1}}
    assert w["by_arm"][1]["c3"]["chosen"] == 2
