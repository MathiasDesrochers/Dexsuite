"""One turn on the real arms' own code (``turn.py``), on the pretend lab: the photo, the LLM's step, the move, the reset after it; with one arm or with all
of them. What takes minutes is behind EDWIN_LONG=1."""

import json
import os
import random
import re
import select
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import OFF, Lab, can_draw  # noqa: E402
from there import FELT, Person, Typist, colours, gone, sent, waits  # noqa: E402

from edwin_real import model as M  # noqa: E402
from edwin_real import pretend, turn  # noqa: E402
from edwin_real.table import RealTable, Setup, colour_of  # noqa: E402
from edwin_real.webcam import CameraError  # noqa: E402
from fourarms import board as B  # noqa: E402
from fourarms import play, screen  # noqa: E402
from fourarms.log import read  # noqa: E402
from fourarms.standin import Standin  # noqa: E402

long = pytest.mark.skipif(not os.environ.get("EDWIN_LONG"), reason="minutes long: EDWIN_LONG=1")
draws = pytest.mark.skipif(not can_draw(), reason="this PC can't draw")


def models(tmp_path, address: str) -> str:
    """A models file with every sort of answer of the stand-in server."""
    path = tmp_path / "models.ini"
    path.write_text("\n".join(f"[{n.replace(' ', '-')}]\nserver = openai\naddress = {address}\nname = {n}\nprice = free\n" for n in ("good", "wrong", "cut", "empty", "chatty", "slow", "down"))
                    + "\n[dead]\nserver = openai\naddress = http://127.0.0.1:9/v1\nname = nobody\nprice = free\n"
                    + "\n[paid]\nserver = anthropic\nname = some-model\nkey = A_KEY_NOBODY_HAS\nprice = 1 5\nlimit = 1000\n", encoding="utf-8")
    return path.as_posix()


def rows(out, kind: str) -> list:
    return [x for x in read(str(out / "games" / "0000.jsonl")) if x["kind"] == kind]


def scattered(n: int, seed: int, lids=()) -> dict:
    rng = random.Random(seed)
    return dict(zip(rng.sample(list(B.CUBES), n), rng.sample([p for p in B.POCKETS if p not in lids], n)))


# ---- without a table
@pytest.mark.skipif(sys.platform == "win32", reason="a Linux terminal")
def test_an_enter_too_many_moves_nothing():
    """Two Enters while the arm moves or the LLM thinks wait in the terminal: the next question took the first for its yes. And an "n" typed early still is
    a no once Enter comes."""
    import pty

    me, tty = pty.openpty()
    words = ("import time; from edwin_real.turn import typed; print('BUSY', flush=True); time.sleep(1.5); print('GOT', repr(typed('FIRST? ')), flush=True); "
             "print('BUSY AGAIN', flush=True); time.sleep(1.5); print('THEN', repr(typed('SECOND? ')), flush=True)")
    p = subprocess.Popen([sys.executable, "-c", words], stdin=tty, stdout=tty, stderr=tty, start_new_session=True)
    os.close(tty)
    screen = ""

    def until(what, wait=60.0):
        nonlocal screen
        end = time.time() + wait
        while what not in screen and time.time() < end:
            if select.select([me], [], [], 0.05)[0]:
                screen += os.read(me, 4096).decode(errors="ignore")
        return what in screen

    try:
        assert until("BUSY"), screen
        os.write(me, b"\n\n")
        assert until("FIRST? ") and "doesn't count" in screen and not until("GOT", 1.0), screen
        os.write(me, b"\n")
        assert until("GOT ''") and until("BUSY AGAIN"), screen
        os.write(me, b"n")
        assert until("SECOND? ") and not until("THEN", 1.0), screen
        os.write(me, b"\n")
        assert until("THEN 'n'") and p.wait(20) == 0, screen
    finally:
        p.kill()
        p.wait()
        os.close(me)


def test_what_is_typed():
    assert turn.wanted(["photo", "4"], None) == ("photo", [4]) and turn.wanted(["ask", "4,2"], None) == ("ask", [4, 2])
    assert turn.wanted([], None) == ("move", None) == turn.wanted(["all"], None) and turn.wanted([], 3) == ("move", [3])
    with pytest.raises(SystemExit, match="foto"):
        turn.wanted(["foto", "4"], None)


def test_the_arms_number_may_come_after_an_option(monkeypatch):
    import edwin_real.__main__ as main

    got = []
    monkeypatch.setattr(turn, "run", lambda a: got.append(a) or 0)
    for line in ("turn ask 4 --model good", "turn ask --model good 4", "turn --model good ask 4"):
        assert main.main(line.split()) == 0 and turn.wanted(got[-1].words, None) == ("ask", [4]) and got[-1].team == "good" and got[-1].speed == 3.0
    with pytest.raises(SystemExit):
        main.main("turn ask 4 --nonsense".split())


def test_the_map_has_every_pocket_in_its_place():
    seen = {p: "" for p in B.POCKETS} | {"4-1": "blue", "3-1": "orange", "2-5": "orange", "1-1": "blue", "C3": None}
    lines = turn.table_map(seen).splitlines()
    assert lines[1].split() == ["3-5", "3-4", "3-3", "3-2", "3-1"] and lines[2].split() == [".", ".", ".", ".", "O"]
    assert lines[4].split() == ["4-1", "B", ".", ".", ".", ".", ".", ".", "1-5", "5"] and lines[6].split()[4] == "?" and lines[8].split()[-3:] == ["B", "1-1", "1"]
    assert lines[-4].split()[-1] == "O" and "? nobody can tell" in lines[-1]
    assert turn.cubes_in(seen) == "2 orange (2-5, 3-1); 2 blue (1-1, 4-1); nobody can tell what's in C3"
    assert "#" in turn.table_map(seen, B.LIDS)


def test_pretend_cubes():
    assert turn.pretend_cubes("") is None and turn.pretend_cubes("4-2, C3=blue 2-5") == {"blue2": "4-2", "blue10": "C3", "orange5": "2-5"}
    with pytest.raises(SystemExit):
        turn.pretend_cubes("C3")


def test_a_wrong_name_or_a_price_is_said_before_any_arm(tmp_path, monkeypatch):
    with Lab(tmp_path, monkeypatch, drawn=False) as lab:
        f = models(tmp_path, "http://127.0.0.1:9/v1")
        for line, says in ((f"turn ask 4 --model nobody --models {f}", "no free player has this name"), (f"turn ask 4 --model paid --models {f}", "A_KEY_NOBODY_HAS is empty")):
            with pytest.raises(SystemExit, match=says):
                lab.edwin(line)
        monkeypatch.setenv("A_KEY_NOBODY_HAS", "x")
        with pytest.raises(SystemExit, match="--budget"):
            lab.edwin(f"turn ask 4 --model paid --models {f}")
        assert not any(s.calls for s in lab.arms.values())


# ---- T1: the photo
@draws
def test_the_photo_of_one_and_of_all(tmp_path, monkeypatch, capsys):
    """Cubes anywhere, all four cameras: what's in the pockets is right, the pictures are kept, and nothing is sent that moves."""
    at = scattered(14, 1)
    with Lab(tmp_path, monkeypatch, at=at) as lab:
        lab.marked()
        lab.stand_up()
        assert lab.edwin("arm1 --once --port 0") == 0
        before = sent(lab)
        for line, seats in (("turn photo 4", (4,)), ("turn photo all", B.SEATS)):
            out = tmp_path / line.replace(" ", "_")
            assert lab.edwin(f"{line} --out {out.as_posix()} --no-page") == 0
            seen = rows(out, "table")
            assert len(seen) == len(seats) and all(colours(x["at"]) == colours(at) and x["unsure"] == [] for x in seen)
            kept = {p.name for p in (out / "pictures" / "0000").iterdir()}
            assert kept >= {f"01-seat{k}-camera.png" for k in seats} | {f"01-seat{k}.png" for k in seats}
            assert not rows(out, "turn") and rows(out, "outcome")[0]["status"] == "stopped"
        said = capsys.readouterr().out
        assert sent(lab) == before and f"{sum(c.startswith('blue') for c in at)} blue" in said and "Nothing moves." in said
        assert lab.cubes.where() == at


@draws
def test_the_photo_with_one_arm_there(tmp_path, monkeypatch, capsys):
    """The other two folded and off, arm 1's camera not placed: each is said in one line, and nobody is needed who isn't there."""
    with Lab(tmp_path, monkeypatch, at={"blue1": "4-1"}) as lab:
        lab.marked()
        gone(lab, monkeypatch, 2, 3)
        out = tmp_path / "out"
        assert lab.edwin(f"turn photo all --out {out.as_posix()} --no-page") == 0
        said = capsys.readouterr().out
        assert "There: arm 4\n" in said and "arm 2 doesn't answer: taken where it was last seen, 2026-12-31 17:46" in said and "arm 1's camera isn't placed: ./edwin arm1" in said
        assert said.count("is left out") == 3 and colours(rows(out, "table")[0]["at"]) == {"4-1": "blue"} and not any(sent(lab).values())
        with pytest.raises(SystemExit, match="arm 2 can't have its turn now. arm 2 doesn't answer"):
            lab.edwin("turn photo 2")


@pytest.mark.parametrize("sockets, one", [(("2-1.1", "2-1.2", "2-3"), True), (("2-1.1", "2-2", "2-3"), False)])
def test_two_cameras_on_one_slow_link_take_turns(tmp_path, monkeypatch, capsys, sockets, one):
    """Together they freeze each other: one at a time then, and it's said. Each on its own socket of the PC: all on, as always."""
    from edwin_real import camfind, table
    from edwin_real import cameras as C

    with Lab(tmp_path, monkeypatch, drawn=False) as lab:
        lab.marked()
        opened = []

        class Cams:
            def __init__(self, seats, one=False, modes=None):
                opened.append((tuple(seats), one, modes))

            def start(self):
                return self

            def close(self):
                pass

            def state(self):                                     # arm 1's camera has a seat and isn't plugged in
                return {str(k): {"state": ("off" if one else "on") if k != 1 or one else "not plugged in"} for k in (1, 2, 3, 4)}

        monkeypatch.setattr(C, "Cameras", Cams)
        monkeypatch.setattr(camfind, "find", lambda: [camfind.Found("/dev/video0", "a RealSense", at, f"CAM{k}", 480, True) for k, at in zip((2, 4, 3), sockets)])
        t = table.RealTable("connect5", setup=table.Setup(True, 3.0, True, True, str(tmp_path / "arms"), some=True))
        try:
            assert opened[0][:2] == ((1, 2, 3, 4), one) and t.dark == {1: "camera 1: not plugged in"}
            assert ("Cameras 2 and 4: together on one slow USB link" in capsys.readouterr().out) == one
        finally:
            t.close()


@draws
def test_an_arm_without_its_marks_still_looks(tmp_path, monkeypatch):
    """And doesn't move: what to type is said."""
    with Lab(tmp_path, monkeypatch, at={"blue1": "4-1", "orange9": "D2"}) as lab:
        lab.marked()
        os.remove(tmp_path / "place_4.json")
        out = tmp_path / "out"
        assert lab.edwin(f"turn photo 4 --out {out.as_posix()} --no-page") == 0
        assert colours(rows(out, "table")[0]["at"]) == {"4-1": "blue", "D2": "orange"}
        with pytest.raises(SystemExit, match="hasn't touched its marks: ./edwin --seat 4 --camera --go touch"):
            lab.edwin("turn 4 --go --no-page")
        assert not any(sent(lab).values())


# ---- T2: the LLM's step
@draws
def test_what_an_llm_can_do_to_it(tmp_path, monkeypatch, capsys):
    """A good answer, a taken cell, no JSON, one cut off, an empty one, a slow one, a busy server, a dead one: nothing moves, and it says in plain words
    what happened."""
    at = scattered(19, 3)
    row = lambda seed: (lambda r: B.cell(4, r.randint(1, 5), r.randint(1, 5)))(random.Random(seed))                    # noqa: E731 what the stand-in will say
    full = set(at.values())
    monkeypatch.setattr("fourarms.llm.PAUSE", 0.01)
    with Lab(tmp_path, monkeypatch, at=at) as lab:
        lab.marked()
        before, got = sent(lab), {}
        for name, seed, options, code in (("good", next(k for k in range(99) if row(k) not in full), "", 0), ("good", next(k for k in range(99) if row(k) in full), "", 0),
                                          ("chatty", 0, "", 0), ("cut", 0, "", 0), ("empty", 0, "", 0), ("slow", 0, "--wait 1 --patience 1", 1), ("down", 0, "", 1), ("dead", 0, "", 1)):
            with Standin(slow=3.0, seed=seed) as server:
                out = tmp_path / f"{name}{seed}{len(got)}"
                capsys.readouterr()
                assert lab.edwin(f"turn ask 4 --model {name} --models {models(tmp_path, server.address)} {options} --out {out.as_posix()} --no-page") == code
                got[len(got)] = capsys.readouterr().out, rows(out, "turn")
        good, taken, chatty, cut, empty, slow, down, dead = (got[k] for k in range(8))
        assert "It means " in good[0] and "Arm 4 takes the " in good[0] and " s. The whole way is checked" in good[0] and "Nothing has moved." in good[0]
        assert good[1][0]["outcome"] == "placed" and good[1][0]["moved"] == "nothing moved: it was only asked"
        assert "is taken, by a" in taken[0] and "In a game that costs the turn" in taken[0] and taken[1][0]["outcome"] == "taken"
        for (said, log), why in ((chatty, "there is no line of JSON"), (cut, "it stopped before the end, it was too long"), (empty, "it was empty")):
            assert said.count(f"That can't be used: {why}") == 2 and "Asked again" in said and "No valid answer: nothing moves" in said and log[0]["outcome"] == "no valid answer"
        for (said, log), why in ((slow, "no answer in 1 seconds"), (down, "the server said 429"), (dead, "no server at http://127.0.0.1:9/v1")):
            assert "The LLM gave no answer: " in said and why in said and "Nothing was moving." in said and not log
        assert sent(lab) == before and lab.cubes.where() == at


@draws
def test_what_it_costs_without_asking(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("A_KEY_NOBODY_HAS", raising=False)
    with Lab(tmp_path, monkeypatch, at={"blue1": "4-1"}) as lab:
        lab.marked()
        assert lab.edwin(f"turn ask 4 --model paid --models {models(tmp_path, 'http://127.0.0.1:9/v1')} --dry-run --out {(tmp_path / 'out').as_posix()} --no-page") == 0
        said = capsys.readouterr().out
        assert "One turn of paid: about $0.00" in said and "with --budget 0." in said and "Nothing was sent" in said and not any(sent(lab).values())


@draws
def test_the_llm_is_not_asked_about_a_table_nobody_can_read(tmp_path, monkeypatch, capsys):
    """A cube that lies between two pockets: nobody could say if its cell is free."""
    with Lab(tmp_path, monkeypatch, at={"blue1": "4-1"}) as lab:
        lab.marked()
        real = turn.RealTable.see

        def see(self, seats, keep=False):
            return real(self, seats, keep) | {"C3": None}

        monkeypatch.setattr(turn.RealTable, "see", see)
        monkeypatch.setattr(turn, "put_together", lambda views: {p: (None if p == "C3" else "blue" if p == "4-1" else "") for p in B.POCKETS})
        assert lab.edwin(f"turn ask 4 --out {(tmp_path / 'out').as_posix()} --no-page") == 1
        assert "nobody can tell what's in C3" in capsys.readouterr().out


# ---- T3: one whole turn, with one arm and one cube
def whole_turn(tmp_path, monkeypatch, capsys, arm: int, others_are: str, seed: int = 5):
    start = f"{arm}-{1 + seed % 5}"
    cube = next(c for c, p in B.HOME.items() if p == start)
    with Lab(tmp_path, monkeypatch, at={cube: start}) as lab:
        lab.marked()
        if others_are == "folded":
            gone(lab, monkeypatch, *(n for n in lab.arms if n != arm))
        typist, out = Typist(), tmp_path / "out"
        monkeypatch.setattr(turn, "typed", typist)
        before = {n: s.q.copy() for n, s in lab.arms.items()}
        with Standin(seed=seed) as server:
            assert lab.edwin(f"turn {arm} --model good --models {models(tmp_path, server.address)} --go --reset --out {out.as_posix()} --no-page") == 0
            said, one = capsys.readouterr().out, rows(out, "turn")[0]
        place = B.cell(arm, **json.loads(one["calls"][0]["text"]))
        assert one["choice"] == place == one["moved"]["end"] and one["moved"]["arm"] == arm and one["outcome"] == "placed"
        assert one["after"]["agrees"] is True and "It agrees: " in said and f"is in {place}" in said                    # what the photo after shows
        by, what, end = re.search(r"reset: arm (\d) put (\w+) from " + place + r" to (\S+)", "\n".join(x["why"] for x in rows(out, "table"))).groups()
        assert what == cube and (int(by) == arm or others_are == "waiting")                                       # one that waits may have the shorter way
        assert lab.cubes.where()[cube] == end and end in B.WAITING and B.COLOUR[int(end[0])] == colour_of(cube) and "ALL HOME: 1 cube" in said
        assert len(typist.asked) == 2 and f"arm {arm} MOVES" in typist.asked[0] and "the arms MOVE" in typist.asked[1]                  # once for the turn, once for the reset
        assert waits(lab, arm) and all(np.allclose(before[n], s.q, atol=0.3) for n, s in lab.arms.items() if n != arm)
        assert (tmp_path / "out" / "show-0000.html").exists() and not (tmp_path / "moving.json").exists()
        return out


@draws
def test_a_whole_turn_with_one_arm_and_one_cube(tmp_path, monkeypatch, capsys):
    whole_turn(tmp_path, monkeypatch, capsys, 4, "folded")


@long
@draws
@pytest.mark.parametrize("arm, others_are, seed", [(2, "folded", 2), (3, "folded", 8), (4, "waiting", 9), (2, "waiting", 7), (3, "waiting", 3)])
def test_a_whole_turn_of_each(tmp_path, monkeypatch, capsys, arm, others_are, seed):
    whole_turn(tmp_path, monkeypatch, capsys, arm, others_are, seed)


def test_it_says_before_the_enter_what_no_arm_can_take_back(tmp_path, monkeypatch):
    """Arm 3 stands 3 cm too far from the grid, as on 1 Jan 2027, and is the only one with its marks: it can put a cube in D1, and not take it from there."""
    with Lab(tmp_path, monkeypatch, at={"orange1": "3-1"}, drawn=False, off=OFF | {3: ([-0.022, 0.030, -0.005], -2.0)}) as lab:
        lab.marked()
        for n in (2, 4):
            (lab.home / f"place_{n}.json").unlink()
        t = RealTable("connect5", setup=Setup(True, 3.0, False, say=lambda *_: None, some=True))
        try:
            t.at = {"orange1": "3-1"}
            who = SimpleNamespace(table=t, s=SimpleNamespace(game="connect5"))
            who.comes_back = lambda p: turn.Turns.comes_back(who, p)
            near, far = (turn.Turns.plan(who, 3, c) for c in ("B4", "D1"))
            assert near[1].end == "B4" and "take it back" not in near[2] and far[1].end == "D1" and "no arm that's there can take it back from D1" in far[2]
            assert t.at == {"orange1": "3-1"} and not t.broken and not any(sent(lab).values())
        finally:
            t.close()


# ---- did the cube come along? The real fingers can't say
@pytest.mark.parametrize("was, now, ok, at", [("", "blue", True, None), (None, "blue", True, None), ("", None, True, None), (None, None, True, None), ("blue", "", False, "4-2"),
                                              ("blue", None, False, "4-2"), ("", "", False, None), (None, "", False, None), ("blue", "blue", False, None), ("", "orange", False, None)])
def test_what_a_photo_after_a_move_can_say(was, now, ok, at):
    """``was``, ``now``: what it shows in the pocket the cube came from, and in the one it went to. None: it can't be told."""
    sees, said = lambda a, b: (None, None, {p: "" for p in B.POCKETS} | {"4-2": a, "C3": b}), []                     # noqa: E731
    t = SimpleNamespace(eyes=lambda: (2, 4), cant_look=lambda k: "", s=SimpleNamespace(pictures=True), at={"blue1": "4-2"}, lids=(), unsure=set(), say=said.append)
    t._look = lambda k: sees(was, now)
    got = RealTable._came_along(t, 4, "blue1", "4-2", "C3")
    assert got["ok"] == ok and got.get("at") == at and (ok or "the photo after it shows" in got["reason"])
    assert list(t._after) == ([4] if None not in (was, now) else [4, 2])                                          # the arm's own camera first, another one only if it can't tell
    assert (t.unsure == {"4-2"} and "look at it yourself" in said[0]) if was is now is None else (not t.unsure and not said)
    t._look = lambda k: sees(None, None) if k == 4 else sees("", "blue")
    assert RealTable._came_along(t, 4, "blue1", "4-2", "C3") == {"ok": True}


@draws
@pytest.mark.parametrize("what", ["it came along", "beside it once", "lost on the way", "its camera dies",
                                  pytest.param("beside it twice", marks=long), pytest.param("it falls back", marks=long)])
def test_fingers_that_feel_nothing(tmp_path, monkeypatch, capsys, what):
    """As the real ones on 1 Jan 2027: around a cube they read what they read around nothing. The photo after the move counts: the cube still there is taken
    once more, one that's gone stops it, and the reset puts things right. No second photo of the same thing."""
    monkeypatch.setattr(pretend, "WIDE", FELT)
    with Lab(tmp_path, monkeypatch, at={"blue1": "4-2"}) as lab:
        lab.marked()
        beside, take, photo, out = [None] * {"beside it once": 1, "beside it twice": 2}.get(what, 0), lab.cubes.take, lab.eyes.take, tmp_path / "out"
        down = lambda arm: lab.true[arm].to_table(M.hand_point(np.radians(lab.arms[arm].q)))[2] < 0.05                # noqa: E731

        def closes(arm, q):
            return beside.pop() if beside and down(arm) else take(arm, q)

        def looks(seat, wait=0.0):
            if what == "its camera dies" and seat == 4 and lab.pictures.count(4):
                raise CameraError("camera 4 gives no picture")
            return photo(seat, wait)

        monkeypatch.setattr(lab.cubes, "take", closes)
        monkeypatch.setattr(lab.eyes, "take", looks)
        lab.cubes.slips, before = {"lost on the way": [4.0], "it falls back": [0.4]}.get(what, []), len(lab.pictures)
        capsys.readouterr()
        code, said = lab.edwin(f"turn 4 --go --yes --no-page --out {out.as_posix()}"), capsys.readouterr().out
        one, at, by = rows(out, "turn")[0], lab.cubes.where()["blue1"], lab.pictures[before:]
        assert all(waits(lab, n) for n in lab.arms) and not (tmp_path / "moving.json").exists() and "it holds something" not in said, said
        if what in ("lost on the way", "beside it twice"):
            assert code == 1 and "stopped" in one["moved"] and "./edwin reset --go" in said, said
            words = "isn't in a pocket for sure: it's near 4-2, " if what == "lost on the way" else "twice: the photo after it shows blue1 still in 4-2"
            assert words in said and (at == "4-2") == (what == "beside it twice"), said
            monkeypatch.setattr(turn, "typed", Person(lab))
            assert lab.edwin(f"reset --go --out {(tmp_path / 'b').as_posix()}") == 0 and "ALL HOME: 1 cube" in capsys.readouterr().out
            return
        assert code == 0 and one["moved"]["end"] == one["choice"] == at and one["after"]["agrees"] is True, said
        assert said.count("Once more") == (what in ("beside it once", "it falls back")) and one["after"]["by"] == (2 if what == "its camera dies" else 4), said
        assert by == {"it came along": [4, 4], "its camera dies": [4, 2]}.get(what, [4, 4, 4]), by


@draws
def test_a_folded_arm_in_the_way_is_named(tmp_path, monkeypatch, capsys):
    """Folded and off, arm 4 hangs over the board's left side: arm 3 reaches 15 cells past it, arm 2 18. For the others it's said who has to go up."""
    with Lab(tmp_path, monkeypatch, at={"orange9": "3-4"}) as lab:
        lab.marked()
        gone(lab, monkeypatch, 2, 4)
        with Standin(seed=3) as server:
            assert lab.edwin(f"turn 3 --model good --models {models(tmp_path, server.address)} --go --out {(tmp_path / 'out').as_posix()} --no-page") == 1
        said = capsys.readouterr().out
        assert "no way for a cube to A4" in said and "Arm 4 is in the way, where it was last seen: switch it on, then ./edwin --seat 4 --camera --go home" in said
        assert not any(sent(lab).values())


@draws
def test_a_no_is_a_no(tmp_path, monkeypatch, capsys):
    """Anything typed but Enter, and nobody at the keyboard: nothing moves."""
    with Lab(tmp_path, monkeypatch, at={"blue1": "4-1"}) as lab:
        lab.marked()
        before = sent(lab)
        monkeypatch.setattr(turn, "typed", Typist("n"))
        assert lab.edwin(f"turn 4 --go --out {(tmp_path / 'a').as_posix()} --no-page") == 1 and "It doesn't move." in capsys.readouterr().out
        monkeypatch.undo()
    with Lab(tmp_path, monkeypatch, at={"blue1": "4-1"}) as lab:
        lab.marked()
        monkeypatch.setattr("builtins.input", lambda *_: (_ for _ in ()).throw(EOFError()))
        assert lab.edwin(f"turn 4 --go --out {(tmp_path / 'b').as_posix()} --no-page") == 1 and "nobody at the keyboard" in capsys.readouterr().out
        assert sent(lab) == before == {2: 0, 3: 0, 4: 0} and lab.cubes.where() == {"blue1": "4-1"}


@draws
def test_a_cube_put_there_while_it_waits(tmp_path, monkeypatch, capsys):
    """The photo is a minute old when he presses Enter, and somebody has filled the cell: it looks once more, and doesn't move."""
    with Lab(tmp_path, monkeypatch, at={"blue1": "4-1"}) as lab:
        lab.marked()
        monkeypatch.setattr(turn, "AGAIN", -1.0)

        def hand():
            lab.cubes.at["orange3"] = np.array([*B.POCKETS[lab.goes_to], B.CUBE / 2])

        monkeypatch.setattr(turn, "typed", Typist(hand))
        plan = turn.Turns.plan

        def planned(self, seat, choice):
            out = plan(self, seat, choice)
            lab.goes_to = out[1].end
            return out

        monkeypatch.setattr(turn.Turns, "plan", planned)
        before = sent(lab)
        assert lab.edwin(f"turn 4 --go --out {(tmp_path / 'a').as_posix()} --no-page") == 1
        said = capsys.readouterr().out
        assert f"since the photo, {lab.goes_to} should have nothing and has an orange cube" in said and sent(lab) == before


# ---- T4: the four in their order
@long
@draws
@pytest.mark.parametrize("game", ["connect5", "meeting"])
def test_the_four_in_their_order_twice_then_the_reset(tmp_path, monkeypatch, capsys, game):
    """Arm 1 decides too, and arm 2 or 3 brings its cube."""
    with Lab(tmp_path, monkeypatch, game) as lab:
        lab.marked()
        lab.stand_up()
        assert lab.edwin("arm1 --once --port 0") == 0
        typist, out = Typist(), tmp_path / "out"
        monkeypatch.setattr(turn, "typed", typist)
        assert lab.edwin(f"turn all --turns 8 --game {game} --team follower --go --reset --out {out.as_posix()} --no-page") == 0
        said, log = capsys.readouterr().out, rows(out, "turn")
        assert [x["seat"] for x in log] == [2, 4, 3, 1] * 2
        for x in log:
            if isinstance(x["moved"], dict):
                assert x["after"]["agrees"] is True and x["moved"]["arm"] in ((2, 3) if x["seat"] == 1 else (x["seat"],))
            else:
                assert game == "meeting" and "Nothing has to move" in said                                       # the same plate again
        assert sum(isinstance(x["moved"], dict) for x in log) >= (8 if game == "connect5" else 4)
        assert "ALL HOME: 20 cubes" in said and "NOT" not in said.replace("NOT sent", "") and lab.cubes.where().keys() == B.HOME.keys()
        assert all(B.COLOUR[int(p[0])] == colour_of(c) for c, p in lab.cubes.where().items()) and all(waits(lab, n) for n in lab.arms)


# ---- the screen
@draws
def test_the_screen_and_the_page_open_a_turn(tmp_path, monkeypatch):
    """One cube in its row at the start, not twenty; after the turn it's where the arm put it."""
    with Lab(tmp_path, monkeypatch, at={"blue1": "4-1"}) as lab:
        lab.marked()
        monkeypatch.setattr(turn, "typed", Typist())
        out = tmp_path / "runs" / "20270101-turn"
        assert lab.edwin(f"turn 4 --go --out {out.as_posix()} --no-page") == 0
        end = rows(out, "turn")[0]["moved"]["end"]
        x = turn.state(str(out))
        assert x["cubes"] == {"blue1": {"at": end, "colour": "blue"}} and x["on_board"] == 1 and x["end"] is None and x["seats"][4]["said"]["cell"] == end
        assert turn.state(str(out), "0000", 0)["cubes"] == {"blue1": {"at": "4-1", "colour": "blue"}}
        assert screen.state(str(out))["seats"][4]["picture"].endswith(".png") and turn.newest_run(str(tmp_path / "runs")) == str(out)
        page = open(screen.show(str(out)), encoding="utf-8").read()
        assert "row" in page and "01-seat4.png" in page


def test_a_game_looks_the_same_on_it(tmp_path):
    """A game's log has no ``table`` line: nothing changes."""
    from fourarms.settings import Settings

    play.run(Settings(table="text", team="follower"), str(tmp_path), say=lambda *_: None)
    assert turn.state(str(tmp_path)) == screen.state(str(tmp_path)) and turn.state(str(tmp_path), "0000", 3) == screen.state(str(tmp_path), "0000", 3)
