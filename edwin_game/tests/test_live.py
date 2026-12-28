"""Live play on a stand-in table (no Genesis): the table and the game never drift apart, a failed move stops the game
cleanly, the clip gets its captions, and an agent's ``why`` stays private."""

from __future__ import annotations

import json
import os
import types

import numpy as np
import pytest

from edwin_game import run as R
from edwin_game.board import Board
from edwin_game.tests.test_games import _Ctx, _FakeClient

imageio = pytest.importorskip("imageio")


class FakeSim:
    """Stands in for ``edwin_sim.api``: pieces are where the calls put them. ``knock``: the call (from 0) that also
    pushes another piece off its place; ``crash``: the call that raises half way."""

    def __init__(self, monkeypatch, knock=None, crash=None):
        from edwin_sim import api, scenes

        self.n, self.knock, self.crash, self.sent_home, self.board = 0, knock, crash, [], None
        self.out = set()
        self.tab = types.SimpleNamespace(
            world=types.SimpleNamespace(recorders=[], dt=0.01, step=self._step), log=[], k=0,
            arms={a: types.SimpleNamespace(go_home=lambda a=a: (self.sent_home.append(a), self.out.discard(a)))
                  for a in (1, 2, 3, 4)},
            render=lambda cam: np.full((736, 1280, 3), 90, np.uint8)[:720])
        monkeypatch.setattr(scenes, "grasp_ok", lambda *a: (True, ""))
        monkeypatch.setattr(api, "load", self.load)
        monkeypatch.setattr(api, "do_move", self.do_move)
        monkeypatch.setattr(api, "get_state", self.get_state)

    def load(self, scene, seed=0, cameras=True, scene_res=None, **config):
        self.board = Board(scene, config)
        return self.tab

    def _step(self, n=1):
        for _ in range(n):
            self.tab.k += 1
            for f in self.tab.world.recorders:
                f(self.tab.k)

    def do_move(self, arm, piece, to):
        from edwin_sim import scenes

        n, self.n = self.n, self.n + 1
        self.out.add(arm)
        self._step(120)
        if n == self.crash:
            raise RuntimeError("the arm broke")
        ok, why = scenes.grasp_ok(self.tab, None, None)
        self.out.discard(arm)
        if ok:
            self.board.apply(piece, to)
        if n == self.knock:                                   # another piece slides off its slot
            other = next(p for p in self.board.on if p != piece and self.board.places[self.board.on[p]].kind == "slot")
            self.board.on[other] = None
        self.tab.log.append({"error_m": 0.001 if ok else None, "sim_s": 1.2})
        return {"ok": ok, "reason": "done" if ok else why, "state_after": {}}

    def get_state(self):
        b = self.board
        places = [{"id": i, "kind": p.kind, "pos": [float(p.xy[0]), float(p.xy[1]), float(p.z)],
                   "occupied_by": {"count": len(b.cols[i])} if p.kind == "column" else b.at.get(i)}
                  for i, p in b.places.items()]
        pieces = []
        for pid, p in b.pieces.items():
            on = b.on.get(pid)
            if on in b.cols:                                   # as the sim: a disc in the rack rests on no place
                pl, on = b.places[on], None
                pos = [float(pl.xy[0]), float(pl.xy[1]), 0.05]
            elif on is not None:
                pos = [float(b.places[on].xy[0]), float(b.places[on].xy[1]), 0.01]
            else:
                pos = [0.5, 0.5, 0.01]
            pieces.append({"id": pid, "on": on, "pos": pos, "movable": p.movable})
        return {"arms": [{"id": a, "at_home": a not in self.out} for a in (1, 2, 3, 4)], "pieces": pieces,
                "places": places}


def _run(tmp_path, live=None, agents="random", game="connect4", turns=6, **sim_kw):
    cfg = {"game": game, "settings": {"max_turns": turns} if game != "team_build" else {}, "retries": 1,
           "view": {}, "live": live or {}, "conditions": {"live": {}},
           "agents": {a: {"kind": agents} for a in ((1, 3) if game == "team_build" else (1, 2, 3, 4))}}
    ctx = R.Ctx("t")
    path, raw = os.path.join(tmp_path, "g.jsonl"), os.path.join(tmp_path, "g_raw.mp4")
    summ = R.play_game(cfg, R.condition(cfg, "live"), 0, ctx, path, "sim", raw)
    recs = [json.loads(x) for x in open(path)]
    return summ, recs


def _turns(recs):
    return [r for r in recs if r["type"] == "turn"]


def test_live_game_table_agrees_and_clip_is_captioned(monkeypatch, tmp_path):
    FakeSim(monkeypatch)
    summ, recs = _run(tmp_path)
    assert summ["status"] == "done" and summ["moves"] == 6 and summ["sim_fail"] == 0
    for r in _turns(recs):
        assert r["sim"]["agrees"] and r["sim"]["ended"] == r["move"]["to"]
        assert r["sim"]["asked"] == r["move"] and r["sim"]["arms_home"]
    out = recs[-1]
    assert out["table"] == {"agrees": True, "differences": {}, "arms_home": True}
    meta = json.load(open(tmp_path / "g_raw.mp4.marks.json"))
    assert [m["key"] for m in meta["marks"]] == [f"turn:{k}" for k in range(6)] and meta["speed"] == 3.0
    n = sum(1 for _ in imageio.get_reader(str(tmp_path / "g.mp4")))       # captioned: intro + moves + end card
    assert n > meta["frames"] + 100
    assert imageio.get_reader(str(tmp_path / "g.mp4")).get_data(0).shape == (936, 1280, 3)


def test_move_made_to_fail_stops_the_game_cleanly(monkeypatch, tmp_path):
    FakeSim(monkeypatch)
    summ, recs = _run(tmp_path, live={"fail_move": {"at": 2, "tries": 2}, "arm_retries": 1})
    assert summ["status"] == "stopped: arm" and summ["moves"] == 2 and summ["sim_fail"] == 1
    bad = _turns(recs)[-1]
    assert bad["result"] == "arm_failed" and len(bad["sim"]["tries"]) == 2 and not bad["sim"]["agrees"]
    piece, to = bad["move"]["piece"], bad["move"]["to"]
    assert bad["sim"]["ended"].startswith("s") and bad["sim"]["differences"] == {piece: [to, bad["sim"]["ended"]]}
    stopped = next(r for r in recs if r["type"] == "stopped")
    assert stopped["asked"] == bad["move"] and stopped["ended"] == bad["sim"]["ended"]
    out = recs[-1]
    assert out["status"] == "stopped: arm" and "outcome" not in out
    assert out["table"]["agrees"] and out["final_on"][piece] == bad["sim"]["ended"]      # the log and the table agree
    assert os.path.getsize(tmp_path / "g.mp4") > 0


def test_one_missed_grasp_is_tried_again(monkeypatch, tmp_path):
    FakeSim(monkeypatch)
    summ, recs = _run(tmp_path, live={"fail_move": {"at": 2, "tries": 1}})
    assert summ["status"] == "done" and summ["moves"] == 6
    tries = _turns(recs)[2]["sim"]["tries"]
    assert [t["ok"] for t in tries] == [False, True] and "on purpose" in tries[0]["reason"]
    from edwin_sim import scenes

    assert scenes.grasp_ok(None, None, None) == (True, "")                              # the real check is back


def test_a_knocked_piece_is_not_tried_again(monkeypatch, tmp_path):
    FakeSim(monkeypatch, knock=1)
    summ, recs = _run(tmp_path)
    assert summ["status"] == "stopped: arm"
    bad = _turns(recs)[-1]
    assert len(bad["sim"]["tries"]) == 1 and len(bad["sim"]["differences"]) == 1


def test_a_crash_in_a_move_sends_the_arm_home(monkeypatch, tmp_path):
    sim = FakeSim(monkeypatch, crash=1)
    summ, recs = _run(tmp_path)
    assert summ["status"] == "stopped: arm" and sim.sent_home == [2]
    bad = _turns(recs)[-1]
    assert "the arm broke" in bad["sim"]["reason"] and bad["sim"]["arms_home"]
    assert recs[-1]["table"]["arms_home"]


def test_live_settings_are_checked(monkeypatch, tmp_path):
    FakeSim(monkeypatch)
    with pytest.raises(ValueError):
        _run(tmp_path, live={"arm_retrys": 2})


# ---------------------------------------------------------------------- the agent's why, and cut-off answers
def _answer(to, arm, why, tid, stop="tool_use", piece="next"):
    return ([{"type": "tool_use", "id": tid, "name": "do_move",
              "input": {"arm": arm, "piece": piece, "to": to, "why": why}}], stop)


def test_why_is_asked_and_never_shown_to_another_arm(tmp_path):
    from edwin_game.agents import make_agent
    from edwin_game.games import make_game
    from edwin_game.games.base import Move
    from edwin_game.views import build_view

    g = make_game("connect4", {}, 0)
    client = _FakeClient([_answer("c3", 1, "SECRETREASON", "t1", piece="X1"), _answer("c3", 2, "x", "t2", piece="O1")])
    a1 = make_agent({"kind": "claude", "say_why": True}, 1, "0", _Ctx(client, tmp_path))
    act = a1.act(build_view(g, 1, {}))
    assert act.record()["why"] == "SECRETREASON"
    g.play(Move(1, "X1", "c3"))
    make_agent({"kind": "claude", "say_why": True}, 2, "0", _Ctx(client, tmp_path)).act(build_view(g, 2, {}))
    first, second = client.messages.calls
    assert "why" in first["tools"][0]["input_schema"]["required"]
    assert "SECRETREASON" not in json.dumps(second)
    plain = make_agent({"kind": "claude"}, 1, "0", _Ctx(client, tmp_path))
    assert "why" not in plain.tool["input_schema"]["properties"]


def test_cut_off_answer_is_not_played_and_is_asked_again(tmp_path):
    from edwin_game.agents import make_agent
    from edwin_game.games import make_game
    from edwin_game.views import build_view

    g = make_game("connect4", {}, 0)
    client = _FakeClient([_answer("c3", 1, "a", "t1", stop="max_tokens", piece="X1"),
                          _answer("c4", 1, "b", "t2", piece="X1")])
    agent = make_agent({"kind": "claude"}, 1, "0", _Ctx(client, tmp_path))
    v = build_view(g, 1, {})
    a = agent.act(v)
    assert a.piece is None and a.failure == "max_tokens" and not a.final
    b = agent.retry(v, a, a.failure)
    assert b.to == "c4" and client.messages.calls[1]["messages"] == client.messages.calls[0]["messages"]


def test_reason_line_is_one_short_sentence():
    from edwin_game.clip import one_line

    text = "Let me look at the board. I could use c2. So c4 blocks their line.\nAnswering now with the call."
    assert one_line(text, "c4") == "So c4 blocks their line."
    assert one_line(text) == "Answering now with the call."
    assert len(one_line("word " * 100)) <= 170 and one_line("") == ""


def test_every_config_loads_and_makes_its_game():
    import glob

    from edwin_game.games import make_game

    paths = glob.glob(os.path.join(os.path.dirname(__file__), "..", "configs", "*.yaml"))
    assert len(paths) >= 12
    for path in paths:
        cfg = R.load_config(path)
        for name in cfg["conditions"]:
            cond = R.condition(cfg, name)
            game = make_game(cfg["game"], cond["settings"], 0)
            assert set(game.active_arms) <= set(cond["agents"]), path


def test_clip_has_no_dead_time_after_the_last_move():
    from edwin_game import clip
    moved = {"type": "turn", "turn": 0, "arm": 1, "result": "moved", "move": {"arm": 1, "piece": "X1", "to": "c4"},
             "attempts": [{"action": {"to": "c4", "why": "The middle."}}]}
    idle = [{"type": "turn", "turn": t, "arm": 2 + t - 1, "result": "passed", "why": "no legal move", "attempts": []}
            for t in (1, 2)]
    setup = {"type": "setup", "game": "connect4", "teams": {"A": [1, 3], "B": [2, 4]}, "agents": dict.fromkeys("1234"), "settings": {},
             "setup_moves": []}
    segs = clip.segments([setup, moved, *idle], [{"key": "turn:0", "from": 0, "to": 10}])
    assert [s["head"] for s in segs if s["arm"]] == ["Arm 1 · red · column 4"]
