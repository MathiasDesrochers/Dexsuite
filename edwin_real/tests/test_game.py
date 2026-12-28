"""A whole scripted game of tic-tac-toe on four pretend arms, through ``do_move``: one arm at a time, the others home."""

import json
import os

import numpy as np
import pytest

from edwin_real import game as G
from edwin_real import model as M
from edwin_real import move

run = pytest.importorskip("edwin_game.run")
HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "..", "..", "edwin_game", "configs", "gen3_tictactoe_scripted.yaml")
ASK = ["--config", CONFIG, "--games", "1", "--backend", "real", "--run-id", "t"]


def records(path):
    return [json.loads(x) for x in open(path)]


def test_a_whole_game(tmp_path):
    out = run.main(ASK + ["--out", str(tmp_path)])
    assert out["games_played"] == 1
    r = records(tmp_path / "t" / "games" / "random" / "000000.jsonl")
    turns, end = [x for x in r if x["type"] == "turn" and x["result"] == "moved"], r[-1]
    assert end["status"] == "done" and end["table"] == {"agrees": True, "differences": {}, "arms_home": True}
    assert len(turns) >= 5 and all(x["sim"]["ok"] and len(x["sim"]["tries"]) == 1 for x in turns)
    # one arm at a time: no two arms' moves share a moment
    spans = []
    for a in G.ARMS:
        log = records(tmp_path / "t" / "arms" / f"arm{a}.jsonl")
        t = None
        for x in log:
            if x["what"] == "plan":
                t = x["t"]
            elif x["what"] == "done":
                spans.append((t, x["t"], a))
    spans.sort()
    assert len(spans) == 3 * len(turns)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "two arms moved at once"
    assert [a for _, _, a in spans[::3]] == [x["arm"] for x in turns]


def test_real_arms_need_a_go(tmp_path):
    with pytest.raises(SystemExit, match="not without --go"):
        run.main(ASK + ["--out", str(tmp_path), "--real-arms"])


@pytest.fixture
def mirror(tmp_path):
    from edwin_game.games import make_game

    g = make_game("tictactoe", {"robot": "gen3_lite", "n": 3, "teams": {"A": [1, 3], "B": [2, 4]}, "turn_order": [1, 2, 3, 4]}, 0)
    m = G.RealMirror(g, False, str(tmp_path))
    m.game = g
    yield m
    m.close()


def first(m, arm=1):
    mv = next(x for x in m.game.legal_moves(arm))
    after = m.game.board0.copy()
    after.apply(mv.piece, mv.to)
    return mv, after.on


@pytest.mark.parametrize("wrong, says", [("elbow", "arm 3 isn't home"), ("fault", "arm 3 is in fault"), ("open", "fingers open"),
                                         ("gone", "")])
def test_nobody_moves_unless_the_others_are_right(mirror, wrong, says):
    s = mirror.pretend[3]
    if wrong == "elbow":
        s.q = s.q + np.array([0, 3.0, 0, 0, 0, 0])
    elif wrong == "fault":
        s.fault()
    elif wrong == "open":
        s.grip = s._grip_to = 0.2
    else:
        s.mute()
    mv, want = first(mirror)
    r = mirror.play(1, mv.piece, mv.to, want)
    assert not r["ok"] and says in r["reason"] and not r["agrees"]
    assert not {"ExecuteWaypointTrajectory", "SendGripperCommand"} & set(mirror.pretend[1].calls)


def test_a_missed_cube_is_tried_again(mirror):
    mv, want = first(mirror)
    r = mirror.play(1, mv.piece, mv.to, want, retries=1, fail_tries=1)
    assert r["ok"] and r["agrees"] and [x["ok"] for x in r["tries"]] == [False, True] and "nothing" in r["tries"][0]["reason"]


def test_a_fault_on_the_way_stops_the_game(mirror):
    import threading
    import time

    s = mirror.pretend[1]

    def jam():
        while s.block is None or abs(s.grip - M.grip_for(s.block)) > 0.01 or s.path is None:
            time.sleep(0.002)
        s.fault()

    threading.Thread(target=jam, daemon=True).start()
    mv, want = first(mirror)
    r = mirror.play(1, mv.piece, mv.to, want)
    assert not r["ok"] and r["tries"][-1]["crashed"] and len(r["tries"]) == 1
    assert r["ended"] is None and mv.piece in r["differences"] and not r["arms_home"]


def test_where_they_wait_is_inside_the_limits():
    assert (np.abs(move.table_home()) < M.LIMIT - 3 * M.DEG).all()
