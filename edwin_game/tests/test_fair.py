"""What a fair test of own views needs: seats swapped, no natural middle, "can it read its board?", and pictures."""

from __future__ import annotations

import base64
import glob
import json
import os

import pytest

from edwin_game import readcheck, seats
from edwin_game import run as R
from edwin_game.agents.claude import system_prompt
from edwin_game.chance import boards, table
from edwin_game.games import make_game
from edwin_game.games.team_build import TeamBuild
from edwin_game.measure import measure_dir, read_log
from edwin_game.spend import worst_case_usd
from edwin_game.tests.test_own_view import OWN, OwnWords, play
from edwin_game.views import build_view, render_text

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC")
FULL_MIDDLE = [["c4", t] for t in "ABABAB"]


# ---------------------------------------------------------------------- seats swapped
def _write(tmp_path, cfg):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    return str(p)


def test_seats_are_swapped_on_the_same_boards(tmp_path):
    cfg = {"name": "x", "game": "team_build", "swap_seats": True, "view": OWN,
           "agents": {"1": {"kind": "planner", "tag": "X"}, "3": {"kind": "random"}},
           "conditions": {"mixed": {}, "same": {"agents": {"1": {"kind": "random", "tag": None}, "3": {"tag": None}}}}}
    c = R.load_config(_write(tmp_path, cfg))
    assert list(c["conditions"]) == ["mixed", "mixed_swapped", "same"]           # one agent in both seats: played once
    a, b = R.condition(c, "mixed"), R.condition(c, "mixed_swapped")
    assert b["agents"] == {1: a["agents"][3], 3: a["agents"][1]} and "tag" not in b["agents"][1]
    run = R.main(["--config", _write(tmp_path, cfg), "--games", "40", "--out", str(tmp_path), "--run-id", "s",
                  "--ledger", str(tmp_path / "l.jsonl"), "--concurrency", "1", "--log", "lean"])
    for s in (0, 7):
        one, two = (read_log(tmp_path / "s" / "games" / n / f"{s:06d}.jsonl")[0] for n in ("mixed", "mixed_swapped"))
        assert one["plans"] == two["plans"] and one["secret"] == two["secret"]
        assert one["agents"]["1"] == two["agents"]["3"] and (one["swapped"], two["swapped"]) == (False, True)
    both = {m["metric"]: m for m in run["measure"]["both_ways"]}
    assert both["continues"]["pair"] == "mixed" and both["continues"]["boards"] == 40


def test_four_arms_swap_inside_their_team(tmp_path):
    cfg = {"game": "connect4", "swap_seats": True, "conditions": {"c": {}},
           "agents": {str(a): {"kind": k} for a, k in zip((1, 2, 3, 4), ("random", "list_first", "planner", "follower"))}}
    c = R.load_config(_write(tmp_path, cfg))
    assert [R.condition(c, "c_swapped")["agents"][a]["kind"] for a in (1, 2, 3, 4)] == \
        ["planner", "follower", "random", "list_first"]


# ---------------------------------------------------------------------- no natural middle
def test_which_boards_have_a_middle():
    four = {"teams": {"A": [1, 3], "B": [2, 4]}}
    for arms in ((1, 3), (2, 4), (1, 2, 3, 4)):
        assert seats.same_name("shape", arms) == ["C3"]
        assert seats.same_name("tictactoe", arms, four) == ["B2"]
        assert seats.same_name("tictactoe4", arms, four) == []
        assert seats.same_name("connect4", arms, four) == ["c4"]
    assert seats.same_name("shape", (1, 3), {"blocked": ["C3"]}) == []
    assert seats.same_name("tictactoe", (1, 3), {**four, "blocked": ["B2"]}) == []
    assert len(seats.same_name("connect4", (1, 4), four)) == len(seats.same_name("connect4", (2, 3), four)) == 7


def test_todays_settings_that_take_the_middle_away():
    for seed in range(30):
        g = make_game("team_build", {"blocked": ["C3"]}, seed)
        assert not any("C3" in p for p in g._plans)
    t = make_game("tictactoe", {"blocked": ["B2"]}, 0)
    assert all("B2" not in [m.to for m in t.legal_moves(a)] for a in (1, 2, 3, 4))
    c = make_game("connect4", {"start": FULL_MIDDLE}, 0)               # column 4 filled before the first turn
    assert not c.over() and all("c4" not in [m.to for m in c.legal_moves(a)] for a in (1, 2, 3, 4))
    listed = [m["to"] for m in build_view(c, 1, {"board": "blind"})["legal_moves"]]
    assert "c4" in listed                                              # blind, a full column stays listed: no way yet


# ---------------------------------------------------------------------- the chance levels
def test_every_board_is_counted_once():
    bare = {"arm_camera": False}
    for settings, n in ((bare, 22), ({}, 6)):           # with its camera an SO-101 reaches less: fewer boards (S14)
        bs = {tuple(map(tuple, b)) for b in boards(settings, (1, 3))}
        seen = {tuple(map(tuple, TeamBuild(settings, s)._plans)) for s in range(400)}
        assert seen == bs and len(bs) == n
    row = table(bare, pairs=[(1, 3)])["1 then 3"]
    assert row["random"] == pytest.approx(3 / 7, abs=1e-4)
    assert (row["first_shape/world_text"], row["first_shape/own_text"], row["list_first/own_text"]) == (1.0, 0.0, 0.0)


# ---------------------------------------------------------------------- can it read its board?
class Reader(OwnWords):
    """Plays listed moves; asked what is on the board, answers with ``read(truth of the question)``."""

    def __init__(self, read):
        super().__init__(0, listed_only=True)
        self.read = read

    def create(self, **params):
        import anthropic

        tool = params["tools"][0]
        if tool["name"] != "say_board":
            return super().create(**params)
        self.calls.append(json.loads(json.dumps(params)))
        said = self.read(params)
        content = [{"type": "tool_use", "id": "r", "name": "say_board", "input": {"pieces": said}}] if said is not None \
            else [{"type": "text", "text": "I see a table."}]
        return anthropic.types.Message.model_validate(
            {"id": "m", "type": "message", "role": "assistant", "model": params["model"], "content": content,
             "stop_reason": "tool_use" if said is not None else "end_turn", "stop_sequence": None,
             "usage": {"input_tokens": 1000, "output_tokens": 100}})


def _from_the_json(params):
    """A model that reads the board's JSON well."""
    b = json.loads(params["messages"][0]["content"].split("Board as JSON: ")[1].split("\n")[0])
    if "columns" in b:
        return [{"place": c, "whose": t} for c, v in b["columns"].items() for t in v]
    return [{"place": c.upper(), "whose": v["arm"]} for c, v in b["cells"].items() if v["piece"]]


@pytest.mark.parametrize("game, arms", [("team_build", (1, 3)), ("connect4", (1, 2, 3, 4))])
def test_reading_check_runs_before_the_games(game, arms, tmp_path, monkeypatch):
    client = Reader(_from_the_json)
    monkeypatch.setattr(R, "key_file_exists", lambda *a: True)
    monkeypatch.setattr(R, "make_client", lambda *a, **k: client)
    cfg = {"game": game, "view": OWN, "read_check": {"boards": 4}, "conditions": {"own": {}},
           "agents": {str(a): {"kind": "claude"} for a in arms}}
    run = R.main(["--config", _write(tmp_path, cfg), "--games", "1", "--out", str(tmp_path), "--run-id", "r",
                  "--budget-usd", "1", "--ledger", str(tmp_path / "l.jsonl"), "--concurrency", "1"])
    rows = run["read_check"]
    assert [r["arm"] for r in rows] == list(arms)
    assert all(r["exact"] == r["boards"] == 4 and r["right"] == r["pieces"] and r["agent"] == "claude-haiku-5-5"
               for r in rows)
    asked = [c for c in client.calls if c["tools"][0]["name"] == "say_board"]
    assert len(asked) == 4 * len(arms) and client.calls[: len(asked)] == asked                       # before any move
    for c in asked:
        assert not seats.shared_names(json.dumps(c, ensure_ascii=False)) and "legal moves" not in json.dumps(c["messages"])
    assert run["spend"]["calls"] == len(client.calls)
    log = read_log(tmp_path / "r" / "read_check.jsonl")
    assert len(log) == len(asked) and log[0]["llm"]["cost_usd"] > 0
    assert "Can each model read its board?" in (tmp_path / "r" / "summary.md").read_text()


def test_reading_scores():
    true = [("row 1, column 2", "you"), ("row 4, column 3", "the arm across from you")]
    say = lambda *xs: [{"place": p, "whose": w} for p, w in xs]                                      # noqa: E731
    s = readcheck.score
    assert s(true, say(*reversed(true)), False)["exact"]
    half = s(true, say(("Row 1, Column 2", "You"), ("row 4, column 2", "the arm across from you")), False)
    assert (half["exact"], half["right"], half["missed"], half["made_up"]) == (False, 1, 1, 1)
    assert s(true, say(true[0], true[0], true[1]), False)["made_up"] == 1
    assert s(true, None, False) == {"answered": False, "exact": False, "pieces": 2, "right": 0, "missed": 2, "made_up": 0}
    rack = [("c1", "team A"), ("c1", "team B")]
    assert s(rack, say(*rack), True)["exact"] and not s(rack, say(*reversed(rack)), True)["exact"]


@pytest.mark.parametrize("kind", ["world_text", "own_text"])
def test_reading_truth_is_the_board(kind):
    for game in ("team_build", "tictactoe", "connect4"):
        for seed in range(10):
            g = readcheck.position(game, {}, seed)
            on = [p for p, pl in g.board.on.items() if g.board.places[pl].kind != "slot"]
            for arm in g.active_arms:
                v = build_view(g, arm, {"kind": kind})
                q = readcheck.question(g, v)
                assert len(q["truth"]) == len(on) >= 1 and not g.over()
                enum = q["tool"]["input_schema"]["properties"]["pieces"]["items"]["properties"]["whose"]["enum"]
                assert {w for _, w in q["truth"]} <= set(enum)


# ---------------------------------------------------------------------- the two picture kinds
@pytest.mark.parametrize("kind", ["own_picture", "world_picture"])
def test_a_picture_goes_with_the_message(kind, tmp_path):
    pic = tmp_path / "still_1_0.png"
    pic.write_bytes(PNG)
    g = make_game("team_build", {}, 3)
    g.play(g.legal_moves(1)[0])
    v = build_view(g, 3, {"kind": kind, "picture": str(tmp_path / "still_{turn}_{seed}.png").replace("_0", "")
                          .replace("{seed}", "0")})
    assert v["picture"] == str(pic) and v["board"] is None and v["board_text"] is None
    text, system = render_text(v), system_prompt(v, 3)
    assert "Board as JSON" not in text and "Moves played" not in text and "No moves" not in text   # the picture says it
    assert "a picture of the table and your legal moves" in system
    if kind == "own_picture":
        assert not seats.shared_names(text + system)
        assert "Your cubes are green, those of the arm across from you are red." in text
    else:
        assert "Arm 1's cubes are red. Arm 3's cubes are green." in text and "arm 1 is at the bottom" in text

    client = OwnWords(1, listed_only=True)
    _, log = play(str(tmp_path), "team_build", {}, (1, 3), {"kind": kind, "picture": str(pic)}, 3, client)
    assert len(client.calls) == 4
    for c in client.calls:
        image, said = c["messages"][0]["content"]
        assert image == {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                     "data": base64.b64encode(PNG).decode()}}
        assert said["type"] == "text" and "Your legal moves" in said["text"]
    logged = json.dumps(log)
    assert base64.b64encode(PNG).decode() not in logged and "sha256" in logged and "still_1_0.png" in logged


def test_the_runner_can_be_given_a_camera(tmp_path):
    """``ctx.pictures(game, arm, kind)``: where S5c's cameras plug in."""
    asked = []

    def camera(game, arm, kind):
        asked.append((game.turn, arm, kind))
        p = tmp_path / f"{game.turn}.png"
        p.write_bytes(PNG)
        return str(p)

    from edwin_game.spend import Spender

    ctx = R.Ctx("t", Spender("t", 1.0, 5.0, str(tmp_path / "l.jsonl")), OwnWords(1, listed_only=True))
    ctx.pictures = camera
    cfg = {"game": "connect4", "settings": {"max_turns": 5}, "view": {"kind": "own_picture"}, "conditions": {"c": {}},
           "agents": {a: {"kind": "claude"} for a in (1, 2, 3, 4)}}
    R.play_game(cfg, R.condition(cfg, "c"), 0, ctx, str(tmp_path / "g.jsonl"))
    assert asked == [(0, 1, "own_picture"), (1, 2, "own_picture"), (2, 3, "own_picture"), (3, 4, "own_picture"),
                     (4, 1, "own_picture")]


def test_a_picture_is_priced_as_a_picture():
    base = {"model": "claude-haiku-5-5", "max_tokens": 0, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "x"}]}]}
    big = json.loads(json.dumps(base))
    big["messages"][0]["content"].insert(0, {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                                          "data": "A" * 4_000_000}})
    assert worst_case_usd(big) - worst_case_usd(base) == pytest.approx(4784 * 0.10 / 1e6, rel=0.05)


def test_measure_is_unchanged_without_a_swap(tmp_path):
    play(str(tmp_path), "team_build", {}, (1, 3), {}, 0, spec={1: {"kind": "planner"}, 3: {"kind": "follower"}})
    os.makedirs(tmp_path / "games" / "c")
    for p in glob.glob(str(tmp_path / "team_build_0.jsonl")):
        os.replace(p, tmp_path / "games" / "c" / "0.jsonl")
    assert set(measure_dir(str(tmp_path / "games"))) == {"conditions", "contrasts"}
