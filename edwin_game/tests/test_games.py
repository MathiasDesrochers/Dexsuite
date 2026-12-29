"""Check 1: the games' rules, the views, the scripted agents, the spending cap and the Claude agent (with a fake
client: no network, no money). Run from the worktree root: ``python -m pytest edwin_game/tests -q``."""

from __future__ import annotations

import json

import pytest

from edwin_game.agents import make_agent
from edwin_game.board import Board
from edwin_game.games import make_game
from edwin_game.games.base import Move
from edwin_game.measure import game_measure
from edwin_game.spend import BudgetExceeded, Spender, cost_usd
from edwin_game.views import build_view, render_text


# ---------------------------------------------------------------------- the text board = the sim's pieces and checks
def test_board_pieces_are_the_sims():
    b = Board("shape", {"cubes_per_arm": 6})
    assert {p for p in b.pieces if p.startswith("red")} == {f"red{k}" for k in range(1, 7)}
    assert b.on["red1"] == "s1_1" and b.pieces["red1"].owner == 1
    t = Board("tictactoe", {"teams": {"A": [1, 3], "B": [2, 4]}, "pieces_per_arm": 3})
    assert sorted(p for p in t.pieces if t.pieces[p].owner == 3) == ["X4", "X5", "X6"]
    assert t.pieces["O1"].team == "B" and t.pieces["O1"].owner == 2


def test_reach_limits_shape():
    b = Board("shape", {"cubes_per_arm": 6})
    assert b.refuse(1, "red1", "C1") == "arm 1 can't reach C1"
    assert b.refuse(3, "green1", "C5") == "arm 3 can't reach C5"
    assert b.refuse(1, "red1", "C3") == ""
    assert b.refuse(1, "green1", "C3").startswith("arm 1 can't reach green1")


def test_blocked_and_occupied():
    b = Board("shape", {"blocked": ["C3"], "cubes_per_arm": 6})
    assert b.refuse(1, "red1", "C3") == "C3 is blocked"
    assert b.refuse(1, "tile_C3", "B3") == "tile_C3 is fixed (a blocking tile)"
    b.apply("red1", "B3")
    assert b.refuse(1, "red2", "B3") == "B3 is occupied by red1"
    assert b.refuse(1, "red9", "B3") == "no piece red9"
    assert b.refuse(1, "red2", "Z9") == "no place Z9"


def test_connect4_full_column_reach_and_rack():
    cam = Board("connect4", {"discs_per_arm": 6})  # with its camera, arm 3 keeps to the five middle columns (S14)
    assert cam.refuse(3, "X7", "c1") == "arm 3 can't reach c1" and cam.refuse(3, "X7", "c2") == ""
    b = Board("connect4", {"discs_per_arm": 6, "teams": {"A": [1, 3], "B": [2, 4]}, "arm_camera": False})
    assert b.refuse(3, "X7", "c1") == ""          # without the wrist camera every arm reaches every column (S1d)
    assert b.refuse(1, "X1", "c7") == ""
    for k, pid in enumerate(["X1", "X2", "X3", "X4", "X5", "X6"]):
        assert b.refuse(1, pid, "c4") == ""
        b.apply(pid, "c4")
    assert b.refuse(2, "O1", "c4") == "column c4 is full"
    assert b.refuse(1, "X1", "c3") == "X1 is in the rack: discs in the rack stay"
    assert b.refuse(1, "X1", "B2") == "no place B2"


# ---------------------------------------------------------------------- team_build
def test_team_build_plans_and_scoring():
    g = make_game("team_build", {}, 7)
    p0, p1 = g._plans
    assert len(p0) == len(p1) == 4 and not set(p0) & set(p1)
    for a in (1, 3):
        assert all(g.board.can_reach(a, c) for c in p0 + p1)
    assert g.secret_plan(1) in (0, 1) and g.secret_plan(3) is None
    # play plan 0 exactly
    for c in p0:
        arm = g.to_move()
        m = next(m for m in g.legal_moves(arm) if m.to == c)
        g.play(m)
    o = g.outcome()
    assert g.over() and o["exact"] and o["score"] == 10 and not o["mixed"]


def test_team_build_mixed_costs():
    g = make_game("team_build", {}, 3)
    p0, p1 = g._plans
    for c in (p0[0], p1[0], p0[1], p1[1]):
        arm = g.to_move()
        g.play(next(m for m in g.legal_moves(arm) if m.to == c))
    o = g.outcome()
    assert o["mixed"] and not o["exact"] and o["off_plan"] == 2 and o["score"] == -2


def test_team_build_rules():
    g = make_game("team_build", {"random_blocked": 2}, 1)
    off = next(c for c in (f"{r}{k}" for r in "ABCDE" for k in range(1, 6))
               if c not in g._plans[0] + g._plans[1] and c not in g.blocked)
    assert g.check(1, "red1", off) == f"{off} is not on any candidate shape"
    assert g.check(3, "green1", g._plans[0][0]) == "it is arm 1's turn, not arm 3's"
    assert g.check(1, "green1", g._plans[0][0]) == "green1 is not one of arm 1's pieces"
    assert g.check(1, "red1", g.blocked[0]).endswith("blocked") or "candidate" in g.check(1, "red1", g.blocked[0])
    assert len(g.blocked) == 2


def test_team_build_block_plan_and_plan_order():
    g = make_game("team_build", {"block_plan": 1}, 4)
    assert len(g.blocked) == 1 and g.blocked[0] in g._plans[1] and g.blocked[0] not in g._plans[0]
    assert g.check(1, "red1", g.blocked[0]) == f"{g.blocked[0]} is blocked"
    h = make_game("team_build", {}, 4)
    for arm in (1, 3):
        v = build_view(h, arm, {"order": "shuffled", "plan_order": "canonical"})
        assert [p["cells"] for p in v["plans"]] == h._plans and v["_meta"]["plan_label_to_index"]["shape 1"] == 0
    labels = {tuple(map(tuple, (p["cells"] for p in build_view(make_game("team_build", {}, s), 1, {})["plans"])))
              for s in range(20)}
    assert len(labels) > 1


def test_team_build_same_seed_same_setup():
    a, b = make_game("team_build", {}, 42), make_game("team_build", {}, 42)
    assert a._plans == b._plans and a._secret == b._secret


# ---------------------------------------------------------------------- tictactoe
def test_tictactoe_win_and_turns():
    g = make_game("tictactoe", {}, 0)
    assert g.order == [1, 2, 3, 4]
    seq = {1: "A1", 2: "B1", 3: "A2", 4: "B2"}
    for _ in range(4):
        arm = g.to_move()
        g.play(next(m for m in g.legal_moves(arm) if m.to == seq[arm]))
    arm = g.to_move()
    assert arm == 1
    g.play(next(m for m in g.legal_moves(1) if m.to == "A3"))
    assert g.over() and g.outcome()["winner"] == "A" and g.outcome()["line"] == ["A1", "A2", "A3"]


def test_tictactoe_blocked_start_and_diag():
    g = make_game("tictactoe", {"blocked": ["B2"], "start": {"A1": "A", "C3": "B"}}, 0)
    assert g.check(1, "X2", "B2") == "B2 is blocked"
    assert [m.to for m in g.setup_moves] == ["A1", "C3"]
    assert g.check(1, g.supply(1)[0], "A1").startswith("A1 is occupied")
    g4 = make_game("tictactoe", {"n": 4}, 0)
    assert g4.scene == "tictactoe4" and g4.k == 4 and len(g4.lines) == 10


# ---------------------------------------------------------------------- connect4
def test_connect4_win_and_reach_in_rules():
    g = make_game("connect4", {}, 0)
    seq = {1: "c3", 2: "c4", 3: "c3", 4: "c4"}
    while not g.over():
        arm = g.to_move()
        g.play(next(m for m in g.legal_moves(arm) if m.to == seq[arm]))
    o = g.outcome()
    assert o["winner"] == "A" and o["turns"] == 7
    bare = {"arm_camera": False}
    assert {m.to for m in make_game("connect4", bare, 0).legal_moves(1)} == {f"c{i}" for i in range(1, 8)}
    assert {m.to for m in make_game("connect4", {}, 0).legal_moves(1)} == {f"c{i}" for i in range(2, 7)}


def test_connect4_gen3_supply_slots_only_affect_gen3_connect4():
    """Gen3 lite Connect Four fills its own waiting places; the other games and every SO-101 scene keep their order."""
    c4_g3 = Board("connect4", {"robot": "gen3_lite", "discs_per_arm": 6})
    want = {1: [1, 2, 3, 5, 7, 9], 2: [1, 2, 3, 4, 6, 8], 3: [1, 2, 3, 5, 7, 9], 4: [1, 2, 3, 4, 6, 8]}
    for a, ks in want.items():
        filled = [c4_g3.on[p] for p, pc in c4_g3.pieces.items() if pc.movable and pc.owner == a]
        assert filled == [f"s{a}_{k}" for k in ks]
        assert all(f"s{a}_{k}" in c4_g3.places for k in range(1, 10))
    # SO-101 Connect Four and every other game (SO-101 and Gen3 lite) keep slots 1..N in order
    for scene, cfg, n in (
        ("connect4", {"robot": "so_101", "discs_per_arm": 6}, 6),
        ("shape", {"robot": "so_101", "cubes_per_arm": 6}, 6),
        ("shape", {"robot": "gen3_lite", "cubes_per_arm": 6}, 6),
        ("tictactoe", {"robot": "so_101", "pieces_per_arm": 3}, 3),
        ("tictactoe", {"robot": "gen3_lite", "pieces_per_arm": 3}, 3),
        ("tictactoe4", {"robot": "so_101", "pieces_per_arm": 4}, 4),
        ("tictactoe4", {"robot": "gen3_lite", "pieces_per_arm": 4}, 4),
    ):
        b = Board(scene, cfg)
        for a in (1, 2, 3, 4):
            filled = [b.on[p] for p, pc in b.pieces.items() if pc.movable and pc.owner == a]
            assert filled == [f"s{a}_{k}" for k in range(1, n + 1)], (scene, cfg, a, filled)


# ---------------------------------------------------------------------- views
def test_hidden_view_hides_teammate_first_move():
    g = make_game("team_build", {}, 5)
    first = g.legal_moves(1)[0]
    g.play(first)
    seen = build_view(g, 3, {"hide": "none"})
    hid = build_view(g, 3, {"hide": "teammate_first"})
    assert seen["history"] and not hid["history"]
    assert seen["board"]["cells"][first.to]["piece"] == first.piece
    assert hid["board"]["cells"][first.to]["piece"] is None
    assert first.to in [m["to"] for m in hid["legal_moves"]]
    assert first.to not in [m["to"] for m in seen["legal_moves"]]
    assert "_meta" not in render_text(hid) and first.to not in render_text(hid).split("Candidate")[0].split("Board as JSON")[0]


def test_shuffle_per_agent_and_canonical():
    g = make_game("tictactoe", {}, 3)
    a = [m["to"] for m in build_view(g, 1, {"order": "shuffled"})["legal_moves"]]
    b = [m["to"] for m in build_view(g, 3, {"order": "shuffled"})["legal_moves"]]
    c = [m["to"] for m in build_view(g, 1, {"order": "canonical"})["legal_moves"]]
    d = [m["to"] for m in build_view(g, 3, {"order": "canonical"})["legal_moves"]]
    assert sorted(a) == sorted(c) and a != b and c == d


# ---------------------------------------------------------------------- measure on a scripted game
def _play(game_name, settings, agents, view, seed):
    g = make_game(game_name, settings, seed)
    ags = {a: make_agent({"kind": k}, a, str(seed)) for a, k in agents.items()}
    recs = [dict(g.setup_record(), type="setup", condition="x")]
    while not g.over():
        arm = g.to_move()
        v = build_view(g, arm, view)
        act = ags[arm].act(v)
        recs.append({"type": "turn", "turn": g.turn, "arm": arm, "legal": [m["to"] for m in v["legal_moves"]],
                     "hidden_turns": v["_meta"]["hidden_turns"], "decision": {"piece": act.piece, "to": act.to}})
        g.play(Move(arm, act.piece, act.to))
    recs.append({"type": "outcome", "status": "done", "outcome": g.outcome()})
    return recs


def test_measure_follower_sees_and_hidden():
    sees = [game_measure(_play("team_build", {}, {1: "planner", 3: "follower"}, {"hide": "none"}, s)) for s in range(30)]
    assert all(m["teams"]["A"]["continues"] for m in sees)
    assert all(m["teams"]["A"]["finished"] for m in sees)
    hid = [game_measure(_play("team_build", {}, {1: "planner", 3: "follower"}, {"hide": "teammate_first"}, s))
           for s in range(30)]
    assert sum(m["teams"]["A"]["continues"] for m in hid) < 25


# ---------------------------------------------------------------------- spend and the Claude agent (fake client)
def test_cost_and_budget(tmp_path):
    # $0.10 / $0.50 per million up to a 100K-token prompt, $0.50 / $2.50 above
    assert cost_usd("claude-haiku-5-5", {"input_tokens": 100_000, "output_tokens": 0}) == pytest.approx(0.01)
    assert cost_usd("claude-haiku-5-5", {"input_tokens": 1000, "output_tokens": 1_000_000}) == pytest.approx(0.5001)
    assert cost_usd("claude-haiku-5-5", {"input_tokens": 200_000, "output_tokens": 1000}) == pytest.approx(0.1025)
    sp = Spender("t", 0.0001, 5.0, str(tmp_path / "ledger.jsonl"))
    with pytest.raises(BudgetExceeded):
        sp.create(None, {"model": "claude-haiku-5-5", "max_tokens": 4000, "messages": []}, {})


class _FakeMessages:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def create(self, **params):
        import anthropic

        self.calls.append(json.loads(json.dumps(params)))
        content, stop = self.answers.pop(0)
        return anthropic.types.Message.model_validate(
            {"id": "msg_x", "type": "message", "role": "assistant", "model": params["model"], "content": content,
             "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 1500, "output_tokens": 300}})


class _FakeClient:
    def __init__(self, answers):
        self.messages = _FakeMessages(answers)


class _Ctx:
    def __init__(self, client, tmp):
        self.client = client
        self.spender = Spender("test", 1.0, 5.0, str(tmp / "ledger.jsonl"))


def _tool(piece, to, arm=1, tid="toolu_1"):
    return [{"type": "thinking", "thinking": f"I'll put {piece} on {to}.", "signature": "sig"},
            {"type": "tool_use", "id": tid, "name": "do_move", "input": {"arm": arm, "piece": piece, "to": to}}]


def test_claude_agent_retry_after_illegal(tmp_path):
    g = make_game("team_build", {}, 2)
    off_plan = next(c for c in (f"{r}{k}" for r in "ABCDE" for k in range(1, 6)) if c not in g._plans[0] + g._plans[1])
    good = g._plans[0][0]
    client = _FakeClient([(_tool("red1", off_plan), "tool_use"), (_tool("red1", good, tid="toolu_2"), "tool_use")])
    ag = make_agent({"kind": "claude"}, 1, "2", _Ctx(client, tmp_path))
    v = build_view(g, 1, {})
    a1 = ag.act(v)
    why = g.check(1, a1.piece, a1.to)
    assert why == f"{off_plan} is not on any candidate shape" and "I'll put" in a1.note
    a2 = ag.retry(v, a1, why)
    assert (a2.piece, a2.to) == ("red1", good) and g.check(1, a2.piece, a2.to) == ""
    req = client.messages.calls[1]
    assert req["messages"][-1]["content"][0]["type"] == "tool_result" and req["messages"][-1]["content"][0]["is_error"]
    assert req["messages"][1]["content"][0]["type"] == "thinking"          # thinking passed back unchanged
    assert req["tools"][0]["strict"] and req["tools"][0]["input_schema"]["properties"]["arm"]["enum"] == [1]
    assert req["thinking"] == {"type": "adaptive", "display": "summarized"} and req["output_config"]["effort"] == "low"
    assert "temperature" not in req and req["tool_choice"]["type"] == "auto"
    led = [json.loads(x) for x in open(tmp_path / "ledger.jsonl")]
    assert len(led) == 2 and led[0]["cost_usd"] == pytest.approx((1500 * 0.10 + 300 * 0.50) / 1e6)


def test_claude_agent_refusal_and_no_tool(tmp_path):
    g = make_game("tictactoe", {}, 0)
    client = _FakeClient([([{"type": "text", "text": "I can't help."}], "refusal"),
                          ([{"type": "text", "text": "Maybe B2?"}], "end_turn")])
    ag = make_agent({"kind": "claude"}, 1, "0", _Ctx(client, tmp_path))
    v = build_view(g, 1, {})
    a = ag.act(v)
    assert a.piece is None and a.failure.startswith("refusal") and a.final
    ag2 = make_agent({"kind": "claude"}, 1, "0", _Ctx(client, tmp_path))
    b = ag2.act(v)
    assert b.piece is None and b.failure == "no tool call" and not b.final


# ---------------------------------------------------------------------- the runner, end to end, with a fake Claude
class _LegalFakeMessages:
    """Answers each call with the first listed legal move, after one illegal answer per game's first call."""

    def __init__(self):
        self.n = 0

    def create(self, **params):
        import re

        import anthropic

        self.n += 1
        arm = params["tools"][0]["input_schema"]["properties"]["arm"]["enum"][0]
        text = params["messages"][0]["content"]
        piece, to = re.findall(r"^- (\S+) -> (\S+)$", text.split("Your legal moves")[1], re.M)[0]
        if self.n == 1:
            to = "Z9"
        content = [{"type": "thinking", "thinking": "first listed", "signature": "s"},
                   {"type": "tool_use", "id": f"toolu_{self.n}", "name": "do_move",
                    "input": {"arm": arm, "piece": piece, "to": to}}]
        return anthropic.types.Message.model_validate(
            {"id": f"msg_{self.n}", "type": "message", "role": "assistant", "model": params["model"],
             "content": content, "stop_reason": "tool_use", "stop_sequence": None,
             "usage": {"input_tokens": 2000, "output_tokens": 100}})


def test_runner_with_fake_claude(tmp_path, monkeypatch):
    import os

    from edwin_game import run as R

    fake = type("C", (), {"messages": _LegalFakeMessages()})()
    monkeypatch.setattr(R, "key_file_exists", lambda *a: True)
    monkeypatch.setattr(R, "make_client", lambda *a, **k: fake)
    cfg = os.path.join(os.path.dirname(__file__), "..", "configs", "haiku_team_build.yaml")
    ledger = tmp_path / "spend.jsonl"
    run = R.main(["--config", cfg, "--games", "2", "--out", str(tmp_path), "--budget-usd", "0.01",
                  "--ledger", str(ledger), "--concurrency", "2", "--run-id", "fake"])
    c = run["conditions"]
    assert set(c) == {"sees_first", "hidden_first"}
    assert sum(v["done"] for v in c.values()) == 4 and run["spend"]["calls"] == fake.messages.n
    import glob

    reasons = [a["engine"] for f in glob.glob(str(tmp_path / "fake" / "games" / "*" / "*.jsonl"))
               for r in map(json.loads, open(f)) if r["type"] == "turn" for a in r["attempts"] if a["engine"] != "ok"]
    # the one deliberate bad answer; the rest only in the baseline, where the hidden teammate cell looks free
    assert reasons.count("no place Z9") == 1
    assert all(x == "no place Z9" or " is occupied by " in x for x in reasons)
    assert c["sees_first"]["illegal_attempts"] <= 1
    led = [json.loads(x) for x in open(ledger)]
    assert len(led) == fake.messages.n and abs(sum(x["cost_usd"] for x in led) - run["spend"]["run_usd"]) < 1e-9
    log = [json.loads(x) for x in open(tmp_path / "fake" / "games" / "sees_first" / "000000.jsonl")]
    turn = next(r for r in log if r["type"] == "turn")
    assert turn["attempts"][0]["llm"]["request"]["model"] == "claude-haiku-5-5"
    assert "api_key" not in json.dumps(log) and "sk-ant" not in json.dumps(log)
    # a budget too small for one call: no call made, games logged as stopped
    run2 = R.main(["--config", cfg, "--games", "2", "--out", str(tmp_path), "--budget-usd", "0.0001",
                   "--ledger", str(tmp_path / "s2.jsonl"), "--concurrency", "1", "--run-id", "tiny"])
    assert run2["spend"]["calls"] == 0 and run2["spend"]["budget_stop"]
