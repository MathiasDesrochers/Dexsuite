"""The first camera day, whole, on pretend arms (``lab.py``): every command as somebody types it for the real ones, in its order, from
three folded arms to a game each player plays from its own camera. Arm 1, broken, stands at its corner; then it's gone."""

import json
import os
import sys

import numpy as np
import pytest

from edwin_real import look, move, others, seats
from edwin_real import model as M
from edwin_real import place as P

run = pytest.importorskip("edwin_game.run")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import TOP, Lab  # noqa: E402

DEG = M.DEG
THREE = (4, 2, 3)
CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "edwin_game", "configs")


def records(path):
    return [json.loads(x) for x in open(path)]


def cells(n, pitch=None):
    from edwin_sim import layout_gen3_lite as L

    p = pitch or L.SIZES["ttt_pitch"][n]
    return {f"{'ABCD'[r]}{c + 1}": ((c - (n - 1) / 2) * p, (r - (n - 1) / 2) * p) for r in range(n) for c in range(n)}


def nearest(folder, corner: bool) -> dict:
    """{arm: (mm to another arm of the game, mm to arm 1)}: the safety check's own measure on what each arm said on its way."""
    pair, wait, out = others.Pair(True), move.table_home(), {}
    at = {n: P.kept(n) for n in THREE}
    for n in THREE:
        log, = folder.glob(f"*-game-arm{n}.jsonl")
        o = others.Others({k: others.Seen(wait, 1.0, [("", at[k].pos, at[k].yaw)]) for k in THREE if k != n}, (at[n].pos, at[n].yaw), pair)
        if corner:
            last = others.last_seen()["N1"]
            o.arms[1] = others.Seen(np.array(last["q_deg"]) * DEG, last["grip"], [("", *P.told(1))])
        said = [x for x in records(log) if x["what"] == "at"]
        assert len(said) > 50
        gaps = [o.nearest(x["q"], x["grip"]) for x in said]
        out[n] = (round(1000 * min(g[k][0] for g in gaps for k in THREE if k != n)), round(1000 * min(g[1][0] for g in gaps)) if corner else None)
    return out


def a_whole_game(lab, line, n, corner, who=None, pitch=None, cube=None):
    """Played, ended by its rules, nobody refused, every cube on its cell, 25 mm kept."""
    lab.let_go.clear()
    r = lab.play(line)
    folder = lab.home / "runs" / r["run_id"] if "run_id" in r else max((lab.home / "runs").iterdir(), key=os.path.getmtime)
    x = records(next((folder / "games").rglob("000000.jsonl")))
    turns, end = [t for t in x if t["type"] == "turn" and t["result"] == "moved"], x[-1]
    assert r["games_played"] == 1 and end["status"] == "done" and (end["outcome"]["winner"] or end["outcome"]["draw"])
    assert end["table"] == {"agrees": True, "differences": {}, "arms_home": True}
    assert [t["reason"] for u in turns for t in u["sim"]["tries"]] == ["done"] * len(turns), "a move was refused"
    assert not [u for u in x if u["type"] == "turn" and u["result"] != "moved"]
    who = who or {1: 4, 2: 2, 3: 3, 4: 2}
    assert [u["sim"]["real_arm"] for u in turns] == [who[u["arm"]] for u in turns] == [a for a, _ in lab.let_go]
    off = [1000 * np.linalg.norm((cube or lab.tip)(a, q)[:2] - cells(n, pitch)[u["move"]["to"]]) for u, (a, q) in zip(turns, lab.let_go)]
    near = nearest(folder / "arms", corner)
    print(f"{n}x{n}: {len(turns)} moves; cubes let go {max(off):.1f} mm off their cell at most; mm to another arm, to the broken one: {near}")
    assert max(off) < 4.0 and min(a for a, _ in near.values()) >= 1000 * others.KEEP_MARKS
    assert not corner or min(b for _, b in near.values()) >= 1000 * others.KEEP_OFF
    return turns, folder


def marked(lab, wide=True):
    """Every arm's marks done, at the waiting pose, its camera's cable watched: where the afternoon is after its first half."""
    for n in THREE:
        p = lab.true[n]
        p.marks, p.check, p.lean, p.when = {1: np.zeros(3)}, 0.0, 0.0, "pretend"
        p.save(str(lab.home / f"place_{n}.json"))
        s = lab.arms[n]
        s.q, s.grip, s._grip_to = move.table_home() / DEG, 1.0, 1.0
        for b in ("tictactoe", "tictactoe4"):
            for side in ("right", "left") if n == 2 else (None,):
                look.note_cable(f"N{n}", look.board(b, side), "free")
    for c, n in (("CAM-X", 4), ("CAM-Y", 2), ("CAM-Z", 3), *([("CAM-W", "table")] if wide else [])):
        seats.give("camera", c, n)


def test_the_afternoon_as_typed(tmp_path, monkeypatch, capsys):
    with Lab(tmp_path, monkeypatch, TOP) as lab:
        # every arm to where it waits: folded, it hangs over the sheet
        for n in THREE:
            assert lab.edwin(f"--seat {n} --go grip close") == 0
            assert lab.edwin(f"--seat {n} --go home --table") == 0
        # where each one stands, nothing on the hands yet
        for n in THREE:
            assert lab.edwin(f"--seat {n} --go touch") == 0
            p, true = P.kept(n), lab.true[n]
            off, turn = 1000 * np.linalg.norm(p.pos - true.pos), abs(p.yaw - true.yaw) / DEG
            print(f"arm {n}: its place is {off:.2f} mm and {turn:.2f} deg off")
            assert off < 1.5 and turn < 0.4
        assert lab.edwin("--seat 4 --go hover 3") == 0
        assert np.linalg.norm(lab.tip(4)[:2] - P.on_table(3)[:2]) < 0.003
        # the holders go on: the hand level, its camera's side up
        assert lab.edwin("look all") == 0
        for n in THREE:
            assert lab.edwin(f"--seat {n} --go holder") == 0
        assert lab.edwin("look all") == 0
        assert lab.edwin("--go match") == 0
        assert {n: seats.serial_at("camera", n) for n in (1, *THREE)} == {1: None, 4: "CAM-X", 2: "CAM-Y", 3: "CAM-Z"}
        assert lab.edwin("seat table --camera --which CAM-W") == 0
        for n in THREE:
            assert lab.edwin(f"--seat {n} --camera --go home --table") == 0
        # the looks, somebody watching the cable
        for n, turned in ((4, ""), (3, ""), (2, " --turned right"), (2, " --turned left")):
            assert lab.edwin(f"--seat {n} --camera --go pose tictactoe{turned}") == 0
            assert lab.edwin(f"--seat {n} --camera pose tictactoe{turned} --cable-ok") == 0
        # the first block: high and empty, low and empty, then the block; then the two others
        for more in (" --height 150 --empty", " --empty", ""):
            assert lab.edwin(f"--seat 4 --camera --go move red1 C4 --from C2{more}") == 0
        for n in (2, 3):
            assert lab.edwin(f"--seat {n} --camera --go move red1 C4 --from C2") == 0
        assert [a for a, _ in lab.let_go] == [4, 2, 3]
        for a, q in lab.let_go:
            assert np.linalg.norm(lab.tip(a, q)[:2] - move.places()["C4"]) < 0.004
        # a game starts from closed hands
        for n in THREE:
            assert lab.edwin(f"--seat {n} --camera --go grip close") == 0
        # the games
        said = capsys.readouterr().out
        a_whole_game(lab, "--config edwin_game/configs/three_tictactoe_scripted.yaml --conditions shared --games 1 --real-arms --go", 3, True)
        a_whole_game(lab, "--config edwin_game/configs/three_tictactoe_seer.yaml --games 1 --real-arms --go", 3, True)
        for n in THREE:
            assert lab.edwin(f"--seat {n} --camera --go retract") == 0
        print(said + capsys.readouterr().out)
        assert (2, 3, 4, "table") in lab.opened


@pytest.mark.parametrize("n, corner", [(3, False), (4, True)])          # the 3x3 with arm 1 at its corner: the test above
def test_a_whole_game_from_the_pictures(tmp_path, monkeypatch, capsys, n, corner):
    with Lab(tmp_path, monkeypatch, TOP if corner else {k: v for k, v in TOP.items() if k != "1"}) as lab:
        marked(lab, wide=corner)                              # the one without arm 1 has no wide camera either
        name = "tictactoe" if n == 3 else "tictactoe4"
        turns, folder = a_whole_game(lab, f"--config edwin_game/configs/three_{name}_seer.yaml --games 1 --real-arms --go", n, corner)
        assert all(a["engine"] == "ok" for u in turns for a in u["attempts"]), "a player read another board"
        assert {u["picture"]["camera"] for u in turns} == set(THREE) and lab.opened == [(2, 3, 4, "table") if corner else (2, 3, 4)]
        said = capsys.readouterr()
        print(said.out)
        if not corner:
            assert "arm 1" not in said.out + said.err and "N1" not in said.out + said.err
            for f in (folder / "arms").glob("*.jsonl"):
                assert "arm 1" not in f.read_text()
