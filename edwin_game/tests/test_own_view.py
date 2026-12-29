"""The setting ``view.kind``: today's prompts unchanged, and the own view told without a single shared name."""

from __future__ import annotations

import json
import os
import random
import re

import pytest

from edwin_game import own_text, replay, seats
from edwin_game import run as R
from edwin_game.agents.claude import do_move_tool, system_prompt
from edwin_game.games import make_game
from edwin_game.games.base import Move
from edwin_game.measure import game_measure, read_log
from edwin_game.spend import Spender
from edwin_game.tests import golden_prompts
from edwin_game.views import build_view, real_move, refusal_for, render_text

OWN = {"kind": "own_text"}
FULL = bool(os.environ.get("EDWIN_FULL_CHECKS"))      # every game of checks 1 and 3 (4 minutes); else a sample
BOARDS = {
    "team_build": ("team_build", {"random_blocked": 1}, (1, 3)),
    "tictactoe": ("tictactoe", {"blocked": ["A2"]}, (1, 2, 3, 4)),
    "tictactoe4": ("tictactoe", {"n": 4, "start": {"B2": "A", "C3": "B"}}, (1, 2, 3, 4)),
    "connect4": ("connect4", {}, (1, 2, 3, 4)),
}
SAY = {"team_build": "row 6, column 1", "tictactoe": "B2", "tictactoe4": "the middle", "connect4": "c4"}


class OwnWords:
    """A fake client that answers in the words of the prompt: a listed move, or now and then something wrong."""

    def __init__(self, seed, wrong="row 9, column 9", listed_only=False):
        self.rng, self.calls, self.wrong, self.listed_only = random.Random(seed), [], wrong, listed_only
        self.messages = self

    def create(self, **params):
        import anthropic

        self.calls.append(json.loads(json.dumps(params)))
        content = params["messages"][0]["content"]
        text = content if isinstance(content, str) else content[-1]["text"]
        moves = re.findall(r"^- (.+) -> (.+)$", text, re.M)
        piece, to = self.rng.choice(moves)
        x = 1.0 if self.listed_only else self.rng.random()
        n = len(self.calls)
        if x < 0.06:
            to = self.wrong
        elif x < 0.20:                         # a place that exists, taken or out of reach or not
            to = f"row {self.rng.randint(1, 3)}, column {self.rng.randint(1, 3)}" if "row " in to \
                else f"column {self.rng.randint(1, 7)}"
        elif x < 0.24:
            to = "your supply slot 2"
        elif x < 0.30:
            piece = self.rng.choice(["red1", re.sub(r"\d+", "1", piece), "cube 1 of the arm across from you"])
        block = {"type": "tool_use", "id": f"t{n}", "name": "do_move", "input": {"piece": piece, "to": to}}
        if 0.30 <= x < 0.33:
            block = {"type": "text", "text": "Hmm."}
        return anthropic.types.Message.model_validate(
            {"id": "m", "type": "message", "role": "assistant", "model": params["model"], "content": [block],
             "stop_reason": "tool_use", "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}})


def play(tmp, game, settings, arms, view, seed, client=None, spec=None, retries=1, conditions=None):
    ctx = R.Ctx("t", Spender("t", 100.0, 1000.0, os.path.join(tmp, "ledger.jsonl")), client)
    cfg = {"game": game, "settings": settings, "view": view, "conditions": {"c": {}}, "retries": retries,
           "agents": {a: (spec or {}).get(a, {"kind": "claude", "say_why": True}) for a in arms}}
    path = os.path.join(tmp, f"{game}_{seed}.jsonl")
    return R.play_game(cfg, R.condition(cfg, "c"), seed, ctx, path), read_log(path)


# ---------------------------------------------------------------------- check 1: the shared view, byte for byte
def test_todays_prompts_are_unchanged():
    """Against fingerprints made with the code before ``view.kind`` (golden_prompts.py)."""
    want = json.load(open(os.path.join(os.path.dirname(__file__), "golden_prompts.json")))
    got = golden_prompts.fingerprints(golden_prompts.SEEDS if FULL else (1,))
    want = {k: v for k, v in want.items() if FULL or k.endswith("/1")}
    reach = make_game("connect4", {"arm_camera": False}, 0).legal_moves(1)
    if len(reach) != 5:            # the reach tables changed since (S1d: all 7 columns), so did Connect Four's prompts
        want, got = ({k: v for k, v in d.items() if not k.startswith("connect4/")} for d in (want, got))
    assert len(got) >= (120 if FULL else 40) and got == want


# ---------------------------------------------------------------------- check 3: nothing shared leaks
@pytest.mark.parametrize("board", BOARDS)
def test_no_shared_name_in_any_prompt(board, tmp_path):
    """200 games a board (24 without EDWIN_FULL_CHECKS), every request whole: system prompt, tool, messages, refusals."""
    game, settings, arms = BOARDS[board]
    views = [{}, {"order": "canonical"}, {"hide": "teammate_first"}, {"plan_order": "game", "history": "none"},
             {"board": "blind"}, {"board": "blind", "blind": {"refusal": "generic", "show_turn": True}}]
    refused, asked = set(), 0
    for seed in range(200 if FULL else 24):
        client = OwnWords(seed, wrong=SAY[board])
        play(str(tmp_path), game, settings, arms, {**OWN, **views[seed % len(views)]}, seed, client)
        for c in client.calls:
            asked += 1
            said = [m for m in c["messages"] if m["role"] == "user"]          # the model's own answers aren't ours
            text = json.dumps([c["system"], c["tools"], said], ensure_ascii=False)
            assert not seats.shared_names(text), (seats.shared_names(text), text)
            assert "arm" not in c["tools"][0]["input_schema"]["properties"]
            refused |= {re.sub(r"\d+", "N", b["content"]) for m in said if isinstance(m["content"], list)
                        for b in m["content"]}
    assert asked > (800 if FULL else 90) and len(refused) >= (5 if FULL else 3), refused


# ---------------------------------------------------------------------- the same information, other words
@pytest.mark.parametrize("board", BOARDS)
def test_the_own_view_says_what_the_shared_view_says(board):
    game, settings, _ = BOARDS[board]
    for seed in range(20):
        g = make_game(game, settings, seed)
        rng = random.Random(seed)
        while not g.over():
            arm = g.to_move()
            for extra in ({}, {"hide": "teammate_first"}, {"order": "canonical"}, {"board": "blind"}):
                w, o = build_view(g, arm, extra), build_view(g, arm, {**OWN, **extra})
                back = lambda pl: seats.real_place(g.scene, arm, pl, g.scene_config())               # noqa: E731
                assert sorted(m["to"] for m in w["legal_moves"]) == sorted(back(m["to"]) for m in o["legal_moves"])
                assert [back(m["to"]) for m in o["legal_moves"]] == o["_meta"]["legal"]
                assert [h.get("to") for h in w["history"]] == [h.get("to") and back(h["to"]) for h in o["history"]]
                assert (w["turn"], w["moves_left"]) == (o["turn"], o["moves_left"])
                if w.get("plans"):
                    plan = {p["label"]: sorted(p["cells"]) for p in w["plans"]}
                    mine = {p["label"]: sorted(map(back, p["cells"])) for p in o["plans"]}
                    assert sorted(plan.values()) == sorted(mine.values())
                    assert plan.get(w["secret_plan"]) == mine.get(o["secret_plan"])
                if w["board"] and "cells" in w["board"]:
                    a = {c: (v["blocked"], v["piece"] is None) for c, v in w["board"]["cells"].items()}
                    assert a == {back(c): (v["blocked"], v["piece"] is None) for c, v in o["board"]["cells"].items()}
                elif w["board"]:
                    assert {c: len(v) for c, v in w["board"]["columns"].items()} \
                        == {back(c): len(v) for c, v in o["board"]["columns"].items()}
            moves = g.legal_moves(arm)
            g.play(rng.choice(moves)) if moves else g.pass_turn(arm, "no legal move")


@pytest.mark.parametrize("board", BOARDS)
def test_the_rules_stay_in_step(board):
    """A rule without a name in it is the same sentence in both views; a change to one must reach the other."""
    game, settings, _ = BOARDS[board]
    g = make_game(game, settings, 1)
    names = re.compile(r"arm \d|arms \d|Arms \d|[Rr]ows A|c1|Team A")
    own = build_view(g, 1, OWN)["rules"].replace("\n", " ")
    same = [ln for ln in g.rules_text(1).split("\n") if not names.search(ln)]
    assert same
    for line in same:
        assert line in own


def test_canonical_order_is_the_arms_own_reading_order():
    g = make_game("team_build", {}, 11)
    view = {**OWN, "order": "canonical"}
    for arm in (1, 3):
        v = build_view(g, arm, view)
        rc = [tuple(map(int, re.findall(r"\d+", m["to"]))) for m in v["legal_moves"]]
        assert rc == sorted(rc)
        cells = [[tuple(map(int, re.findall(r"\d+", c))) for c in p["cells"]] for p in v["plans"]]
        assert cells == sorted(sorted(p) for p in cells)
    first = {arm: [sorted(seats.real_place("shape", arm, c, {}) for c in build_view(g, arm, {**view, "plan_order": k})
                          ["plans"][0]["cells"]) for k in ("canonical", "game")] for arm in (1, 3)}
    assert first[1][1] == first[3][1] == sorted(g._plans[0])               # game: one shape first for everyone
    assert any(build_view(make_game("team_build", {}, s), 1, view)["_meta"]["plan_label_to_index"]
               != build_view(make_game("team_build", {}, s), 3, view)["_meta"]["plan_label_to_index"] for s in range(10))


# ---------------------------------------------------------------------- the answer comes back to the real place
def test_refusals_in_own_words():
    g = make_game("team_build", {"plans": [["B2", "B3", "C2", "D2"], ["D4", "C4", "B4", "D3"]], "blocked": ["E5"]}, 0)
    g.play(Move(1, "red1", "B2"))
    v = build_view(g, 3, OWN)

    def told(piece, to):
        p, t, unknown = real_move(g, v, piece, to)
        why = unknown or g.check(3, p, t)
        return why and (unknown or refusal_for(g, v, why, p, t))

    assert told("cube 1", "row 4, column 3") == ""                                             # B3
    assert told("cube 1", "row 4, column 4") == "row 4, column 4 is occupied by a cube of the arm across from you"
    assert told("cube 1", "row 5, column 5") == "row 5, column 5 is not on any candidate shape"
    assert told("cube 1", "B3").startswith("that is not a place on this table")
    assert told("green1", "row 4, column 3").startswith("that is not one of your pieces")
    assert told("cube 1 of the arm across from you", "row 4, column 3").startswith("that is not one of your pieces")
    assert told("cube 1", "your supply slot 1") == "your supply slot 1 is not a place to play on in this game"
    g.play(Move(3, "green1", "B3"))
    g.pass_turn(1, "x")
    v = build_view(g, 3, OWN)
    assert told("cube 1", "row 3, column 4") == "cube 1 has already been played"
    c = make_game("connect4", {}, 0)
    v = build_view(c, 3, OWN)
    assert refusal_for(c, v, "arm 3 can't reach c1", "X7", "c1") == "you can't reach column 7"
    assert refusal_for(c, v, "column c4 is full", "X7", "c4") == "column 4 is full"
    assert refusal_for(c, v, "something new about c4", "X7", "c4") == "that move can't be done"


def test_a_game_in_own_words_is_logged_and_replayed_in_real_names(tmp_path):
    for board, (game, settings, arms) in BOARDS.items():
        summ, log = play(str(tmp_path), game, settings, arms, OWN, 5, OwnWords(5, wrong=SAY[board]))
        places = set(make_game(game, settings, 5).board.places)
        turns = [r for r in log if r["type"] == "turn"]
        assert summ["status"] == "done" and all(set(t["legal"]) <= places for t in turns)
        assert all(t["move"]["to"] in places for t in turns if t["result"] == "moved")
        assert all(t["decision"]["to"] in places | {None} for t in turns if t["decision"])
        said = [a["action"]["to"] for t in turns for a in t["attempts"] if a["action"]["to"]]
        assert any("column" in s for s in said) and all("real" in a for t in turns for a in t["attempts"]
                                                        if a["action"]["piece"])
        r = replay.replay_text(log)
        assert r["final_board_same"] and not r["illegal_on_replay"]


def test_scripted_agents_in_own_words(tmp_path):
    spec = {1: {"kind": "planner"}, 3: {"kind": "follower"}}
    for seed in range(20):
        _, log = play(str(tmp_path), "team_build", {}, (1, 3), OWN, seed, spec=spec)
        m = game_measure(log)["teams"]["A"]
        assert m["continues"] and m["finished"] and m["chance"] == pytest.approx(3 / 7)


# ---------------------------------------------------------------------- the settings
def test_settings_are_checked():
    g = make_game("connect4", {}, 0)
    for bad in ({"kind": "own"}, {"own_words": {"you": "me"}}, {"arm_numbers": True}, {**OWN, "tool_text": "sim"},
                {"kind": "own_picture"}, {"kind": "world_picture", "picture": "x.png", "hide": "teammates"},
                {"kind": "own_picture", "picture": "x.png", "board": "blind"}, {**OWN, "own_words": {"nope": "x"}},
                {"plan_order": "first"}, {"order": "game"}):
        with pytest.raises(ValueError):
            build_view(g, 1, bad)
    with pytest.raises(ValueError):
        system_prompt(build_view(g, 1, {**OWN, "system": "Arm {arm}. {rules}"}), 1)


def test_every_wording_can_be_replaced():
    g = make_game("team_build", {}, 0)
    v = build_view(g, 3, {**OWN, "own_words": {"across": "your partner", "each_side": "", "cell": "{row} up, {col} along"}})
    text = system_prompt(v, 3) + render_text(v)
    assert "your partner" in text and "across from you" not in text and "told it from its own side" not in text
    assert re.fullmatch(r"\d up, \d along", v["legal_moves"][0]["to"])
    assert real_move(g, v, "cube 1", v["legal_moves"][0]["to"])[1] == v["_meta"]["legal"][0]
    n = build_view(g, 3, {**OWN, "arm_numbers": True})
    text = system_prompt(n, 3) + render_text(n)
    assert "You control arm 3, one of four" in text and "You (arm 3) and arm 1 (across from you) are one team." in text
    assert not [x for x in seats.shared_names(text) if not re.match("[Aa]rm ", x)]
    assert do_move_tool(3, "neutral", number=True)["input_schema"]["properties"]["arm"]["enum"] == [3]


def test_the_robot_setting_reaches_the_words():
    for view in ({}, OWN, {"board": "blind"}, {**OWN, "board": "blind"}):
        a, b = (build_view(make_game("team_build", s, 0), 1, view) for s in ({}, {"robot": "gen3_lite"}))
        assert "one of four SO-101 robot arms" in system_prompt(a, 1)
        assert "one of four Kinova Gen3 lite robot arms" in system_prompt(b, 1) and "SO-101" not in system_prompt(b, 1)


def test_text_keys_are_apart():
    assert not set(own_text.TEXT) & set(seats.WORDS)
