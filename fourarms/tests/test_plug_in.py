"""The file that a player copies, ``plug_in.py``: alone on its computer, with a line that's cut, with a program that stumbles."""

import ast
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time

import pytest

from fourarms import receiver as way_in
from fourarms.board import HERE
from fourarms.log import games, read
from fourarms.receiver import Receiver
from fourarms.settings import Settings
from fourarms.standin import Standin
from fourarms.tests.flat import Flat
from fourarms.tests.test_receiver import ended, go, turns

FILE = os.path.join(os.path.dirname(HERE), "plug_in.py")
pytestmark = pytest.mark.skipif(not os.path.exists(FILE), reason="plug_in.py is in the repo, not in the installed package")


@pytest.fixture
def r(monkeypatch):
    monkeypatch.setattr(way_in, "WRONG", 0.01)
    monkeypatch.setattr(way_in, "GOODBYE", 2.0)
    with Receiver() as it:
        yield it


@pytest.fixture
def mine(monkeypatch):
    """The file as a module, its waits short."""
    spec = importlib.util.spec_from_file_location("plug_in", FILE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.said = []
    m.say = m.said.append
    wait = time.sleep
    monkeypatch.setattr(m, "time", type("Time", (), {"sleep": staticmethod(lambda s: wait(min(s, 0.1))), "time": time.time}))
    return m


class Line:
    """What a tunnel does: an address that leads to the table. It can be cut, and mended."""

    def __init__(self, port: int):
        self.to, self.open, self.ends = port, True, []
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            try:
                a, _ = self.server.accept()
            except OSError:
                return
            if not self.open:
                a.close()
                continue
            b = socket.create_connection(("127.0.0.1", self.to))
            self.ends += [a, b]
            for x, y in ((a, b), (b, a)):
                threading.Thread(target=self.carry, args=(x, y), daemon=True).start()

    def carry(self, x, y):
        try:
            while data := x.recv(65536):
                y.sendall(data)
        except OSError:
            pass
        for s in (x, y):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def cut(self):
        self.open = False
        for s in self.ends:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.ends = []


def starts(m, r, *args, port=None):
    """``python plug_in.py ...`` in a thread of this process: (its thread, what it returned)."""
    m.TICKET, back = r.invite().ticket, []
    m.my_ticket = lambda ask: m.TICKET

    def run():
        was, sys.argv = sys.argv, ["plug_in.py", "--table", f"http://127.0.0.1:{port or r.port}", *args]
        try:
            back.append(m.main())
        except SystemExit as e:
            back.append(e.code)
        finally:
            sys.argv = was
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, back


def alone(tmp_path, r, *args, ticket=None):
    """The file alone in a folder of its own, by a Python that sees nothing of what's installed."""
    here = tmp_path / "theirs"
    here.mkdir(exist_ok=True)
    shutil.copy(FILE, here)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON") and k != "FOURARMS_TICKET"}
    if ticket != "":
        env["FOURARMS_TICKET"] = ticket or r.invite().ticket
    return subprocess.Popen([sys.executable, "-I", "-S", "-u", "plug_in.py", "--table", f"http://127.0.0.1:{r.port}", *args], cwd=here, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")


def test_it_reads_as_python_3_8_and_needs_nothing():
    tree = ast.parse(open(FILE, encoding="utf-8").read(), feature_version=(3, 8))
    used = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert used <= set(sys.stdlib_module_names), used


def test_as_it_is_it_plays_both_games(tmp_path, monkeypatch):
    for game in ("connect5", "meeting"):
        with Receiver() as r:
            p = alone(tmp_path, r, "--name", f"at random, {game}")
            t, got, _ = go(r, tmp_path / game, Flat(), game=game, tries=6, rounds=2, games=2)
            done = ended(t, got)
        said, _ = p.communicate(timeout=20)
        assert p.returncode == 0 and len(done) == 2, said
        assert "At the table, in seat 2, 4, 3, 1" in said and said.count("The team") == 2 and "Traceback" not in said, said
        seats = [x for x in read(games(str(tmp_path / game))[0]) if x["kind"] == "seat"]
        assert {x["model"] for x in seats} == {f"at random, {game}"} and all(x["calls"][0]["says"]["seconds"] >= 0 and "picture" in x for x in turns(tmp_path / game))


def test_check(tmp_path, r):
    for ticket, code, words in ((None, 0, "your ticket: good"), ("no-such", 1, "not known there"), ("", 1, "your ticket: none")):
        p = alone(tmp_path, r, "--check", ticket=ticket)
        said, _ = p.communicate(timeout=20)
        assert p.returncode == code and words in said and "it's there" in said and "that's an answer" in said, said
    assert not r.chairs, "a check takes no seat"


def test_check_says_when_think_isnt_ready(mine, r):
    for bad, words in ((lambda t: "I like row 3", "no answer in it"), (lambda t: '{"row": 9, "column": 1}', "no answer in it"), (lambda t: None, "think() failed"), (lambda t: 1 / 0, "think() failed")):
        mine.think, mine.said[:] = bad, []
        t, back = starts(mine, r, "--check")
        t.join(10)
        assert back == [1] and words in "\n".join(mine.said), mine.said
    mine.think = lambda t: ('<think>{"row": 9}</think> So {"row": 2, "column": 2}, or rather\n{"row": 3, "column": 4} {x}', {"model": "m"})
    t, back = starts(mine, r, "--check")
    t.join(10)
    assert back == [0] and "{'row': 3, 'column': 4}" in mine.said[-1]


@pytest.mark.parametrize("see", ["picture", "words"])
def test_its_way_to_a_server_sends_what_ours_sends(tmp_path, mine, r, see):
    """The two ways in are one: the same LLM behind the same server gets the same messages, to the last byte, also when it's asked again."""
    from fourarms import llm

    asked = {}
    for name in ("wrong", "good"):
        with Standin() as server, Standin() as other:
            path = tmp_path / "models.ini"
            path.write_text(f"[it]\nserver = openai\naddress = {server.address}\nname = {name}\nprice = free\nsee = {see}\n")
            from fourarms.play import run

            run(Settings(team="it", models=str(path), table="pictures", tries=5, rotate="no"), str(tmp_path / f"in-{name}"), Flat(), lambda *_: None)
            mine.SERVER, mine.MODEL, mine.think = other.address, name, mine.ask_a_server
            t, got, _ = go(r, tmp_path / f"out-{name}", Flat(), tries=5)
            starts(mine, r, "--see", see)
            ended(t, got)
            asked[name] = [b for _, _, b in server.asked], [b for _, _, b in other.asked]
            r.dismiss(r.made)
    for ours, theirs in asked.values():
        assert len(ours) == len(theirs) >= 5
        for a, b in zip(ours, theirs):
            assert a == b
    x = turns(tmp_path / "out-good")[0]["calls"][0]
    assert x["says"]["model"] == "good" and x["says"]["tokens_in"] > 0 and x["says"]["cut"] is False and llm


def test_a_name_for_each_seat(tmp_path, mine, r):
    mine.NAME = {2: "small", 4: "big", 3: "small", 1: "big"}
    t, got, _ = go(r, tmp_path, tries=4)
    starts(mine, r)
    ended(t, got)
    assert {x["seat"]: x["model"] for x in read(games(str(tmp_path))[0]) if x["kind"] == "seat"} == mine.NAME


def test_think_that_stumbles_costs_no_turn(tmp_path, mine, r, capsys):
    n = []

    def think(turn):
        n.append(turn["turn"])
        if len(n) == 1:
            raise RuntimeError("no memory left")
        return None if len(n) == 2 else mine.at_random(turn)
    mine.think = think
    t, got, _ = go(r, tmp_path, tries=3)
    starts(mine, r)
    (o,) = ended(t, got)
    assert n[:3] == ["1-2-1"] * 3 and o["invalid"] == 0 and o["tries"] == 3 and sum("think() failed" in x for x in mine.said) == 2 and "no memory left" in capsys.readouterr().err


def test_the_line_is_cut_and_comes_back(tmp_path, mine, r):
    line = Line(r.port)
    seen = []

    def think(turn):
        seen.append(turn["turn"])
        if len(seen) == 2:
            line.cut()                                        # in the middle of a turn: its answer can't leave
            threading.Timer(1.0, lambda: setattr(line, "open", True)).start()
        return mine.at_random(turn)
    mine.think = think
    t, got, _ = go(r, tmp_path, tries=6)
    starts(mine, r, port=line.port)
    (o,) = ended(t, got)
    assert o["status"] == "finished" and o["tries"] == 6 and o["invalid"] == 0 and len(seen) == len(set(seen)) == 6
    assert any("doesn't answer" in x for x in mine.said) and "The table answers again" in mine.said
    line.server.close()


def test_killed_in_the_middle_of_a_turn_and_started_again(tmp_path, r):
    ticket = r.invite().ticket
    slow = tmp_path / "theirs" / "slow.py"
    p = alone(tmp_path, r, ticket=ticket)
    p.kill()
    p.communicate()
    slow.write_text(open(FILE, encoding="utf-8").read().replace("    return at_random(turn)\n", "    time.sleep(60) if turn['number'] == 2 else None\n    return at_random(turn)\n", 1), encoding="utf-8")
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}, "FOURARMS_TICKET": ticket}
    t, got, _ = go(r, tmp_path / "out", tries=7)
    first = subprocess.Popen([sys.executable, "-I", "-S", str(slow), "--table", f"http://127.0.0.1:{r.port}"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    while not any(q.given and q.turn.number == 2 for q in list(r.open.values())):
        time.sleep(0.05)
    first.kill()
    first.communicate()
    time.sleep(0.5)
    assert t.is_alive() and len(turns(tmp_path / "out")) == 4, "the game waits"
    again = alone(tmp_path, r, ticket=ticket)
    (o,) = ended(t, got)
    again.kill()
    again.communicate()
    assert o["status"] == "finished" and o["tries"] == 7 and o["invalid"] == 0 and len(turns(tmp_path / "out")) == 7


def test_a_table_that_knows_it_no_more(tmp_path, mine, r):
    t, back = starts(mine, r)
    while len(r.chairs) < 4:
        time.sleep(0.01)
    r.dismiss(r.made)
    t.join(10)
    assert not t.is_alive() and any("says no" in x for x in mine.said)
    me = json.dumps(mine.said)
    assert mine.TICKET not in me
