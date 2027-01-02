"""The control panel without a browser: what each of its buttons does in each state, who may press them, and the door at the arms."""

import http.client
import json
import os
import socket
import threading
import time
import weakref

import pytest

from fourarms import receiver as way_in
from fourarms.door import Door, Held
from fourarms.log import games, read
from fourarms.panel import Panel, serve
from fourarms.screen import state as on_screen
from fourarms.tables import TableStopped, TextTable
from fourarms.tests.test_receiver import Caller, first


class Page:
    """What the page does: its key, its buttons."""

    def __init__(self, p: Panel):
        self.p, self.server = p, serve(p, 0)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def __call__(self, path: str, body=None, key: str | None = None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), {"X-Key": self.p.key if key is None else key})
        a = c.getresponse()
        data = a.read()
        c.close()
        return a.status, json.loads(data) if a.headers["Content-Type"] == "application/json" else data

    def do(self, what: str, **body) -> dict:
        return self("/do/" + what, body)[1]

    def until(self, what, wait=10.0) -> dict:
        end = time.monotonic() + wait
        while not what(s := self("/state")[1]):
            assert time.monotonic() < end, {k: s[k] for k in ("phase", "why", "door", "lines")}
            time.sleep(0.02)
        return s

    def start(self, **s) -> dict:
        return self.do("start", **{"table": "text", "game": "connect5", "team": "follower", "games": "1", "view": "whole", "see": "words", **s})


@pytest.fixture
def page(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(way_in, "GOODBYE", 0.3)
    with Panel(str(tmp_path / "runs"), str(tmp_path / "models.ini"), 0) as p:
        it = Page(p)
        yield it
        it.server.shutdown()
        it.server.server_close()


def test_the_models_of_the_arms_commands_are_known_too(tmp_path, monkeypatch):
    import edwin_real
    from fourarms import panel

    def write(path, name):
        path.write_text(f"[{name}]\nserver = openai\nname = {name}\naddress = http://127.0.0.1:1/v1\nprice = free\n", encoding="utf-8")

    home, here = tmp_path / "home", tmp_path / "here"
    home.mkdir(), here.mkdir()
    monkeypatch.chdir(here)
    monkeypatch.setattr(edwin_real, "home_folder", lambda: str(home))
    monkeypatch.setattr(panel, "real_table", lambda: "")
    with Panel(str(tmp_path / "runs"), players=0) as p:
        known = lambda: list(p.choices()["models"])
        assert known() == []
        write(home / "models.ini", "theirs")                     # while the page is open
        assert known() == ["theirs"]
        write(here / "models.ini", "mine")                       # this folder's comes first
        assert known() == ["mine"]
        p.named = str(here / "other.ini")                        # and a file that's named, always
        assert known() == []
        p.named = "models.ini"
        (here / "models.ini").unlink()
        monkeypatch.setattr(panel, "real_table", lambda: "not on this computer")
        assert known() == []


def log(s: dict) -> list[dict]:
    return read(games(s["run"]["folder"])[-1])


def test_a_game_from_start_to_end(page):
    assert page.until(lambda s: True)["phase"] == "idle" and page("/")[1].startswith(b"<!doctype html>")
    assert page.start(games=2, seed=3) == {} and page.start() == {"no": "a game is on"}
    s = page.until(lambda s: s["phase"] == "idle" and s["run"])
    assert s["game"]["end"]["status"] == "finished" and [read(p)[-1]["status"] for p in games(s["run"]["folder"])] == ["finished"] * 2
    assert all(k["who"] == "follower" and k["system"] and k["text"] and k["calls"][0]["text"] for k in s["game"]["seats"].values())
    assert page.start(game="meeting", team="random,follower,stubborn,random") == {}
    s = page.until(lambda s: s["phase"] == "idle" and s["game"].get("end"))
    assert s["game"]["game"] == "meeting" and s["run"]["team"] == {"2": "random", "4": "follower", "3": "stubborn", "1": "random"}


def test_one_move_at_a_time(page):
    assert page.do("one", on=True) == {} and page.start(tries=3) == {}
    for n in range(3):
        s = page.until(lambda s: s["door"]["wants"] and s["door"]["wants"]["id"] == n + 1)
        w = s["door"]["wants"]
        time.sleep(0.2)
        assert sum(x["at"] in "A1 A2 A3 A4 A5 B1 B2 B3 B4 B5 C1 C2 C3 C4 C5 D1 D2 D3 D4 D5 E1 E2 E3 E4 E5".split() for x in s["game"]["cubes"].values()) == n, "it moved before the yes"
        assert w["seat"] == w["arm"] == (2, 4, 3)[n] and w["start"] == f"{w['seat']}-1" and w["cube"] and s["game"]["now"]["doing"] == "waits"
        k = s["game"]["seats"][str(w["seat"])]
        assert json.loads(k["calls"][0]["text"]) and k["text"].startswith("This is your first turn"), "what it got and said, before the move"
        assert page.do("yes", id=w["id"] + 1)["no"] and page.do("yes")["no"] and page.p.door.wants
        assert page.do("yes", id=w["id"]) == {}
    s = page.until(lambda s: s["phase"] == "idle")
    assert [x["choice"] for x in log(s) if x["kind"] == "turn"] and s["game"]["end"]["cubes"] == 3 and page.do("yes", id=3)["no"]
    assert page.start(tries=2) == {}                              # it's still on for the next game
    page.until(lambda s: s["door"]["wants"])
    page.do("one", on=False)                                     # the move that waits goes too
    page.until(lambda s: s["phase"] == "idle")


def test_the_page_beside_the_table_goes_by_where_the_log_has_the_cubes(tmp_path):
    """A turn by itself begins with whatever lies there, and its log says so: {"kind": "table", "at": {cube: pocket}}."""
    from fourarms.board import HOME
    from fourarms.play import run
    from fourarms.settings import Settings

    run(Settings(table="text", team="follower", tries=3), str(tmp_path), say=lambda *_: None)
    path = games(str(tmp_path))[-1]
    at = lambda upto=None: {c: x["at"] for c, x in on_screen(str(tmp_path), None if upto is None else "0000", upto)["cubes"].items()}
    rows = read(path)
    first, second, third = (r["moved"] for r in rows if r["kind"] == "turn")
    assert at(0) == HOME and at() == {**HOME, **{m["cube"]: m["end"] for m in (first, second, third)}}
    lies = {**HOME, "orange10": "B2"}
    i = [r["kind"] for r in rows].index("turn")
    for where, before in ((i + 2, {}), (i, lies)):               # the last one goes in first, so that the places hold
        rows.insert(where, {"kind": "table", "at": before or {**lies, "blue10": "D4"}})
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    assert at(0) == lies and at(1) == {**lies, first["cube"]: first["end"]}
    assert at(2) == {**lies, "blue10": "D4"} and at() == {**lies, "blue10": "D4", third["cube"]: third["end"]}


def test_two_runs_in_one_second_have_a_folder_each(page, monkeypatch):
    monkeypatch.setattr(time, "strftime", lambda *_: "20270101-120000-")
    kept = []
    for tries in (1, 2, 2):                                      # other settings, then the same ones
        assert page.start(tries=tries) == {}
        s = page.until(lambda s: s["phase"] == "idle")
        assert not s["why"] and s["game"]["end"]["tries"] == tries
        kept.append(s["run"]["folder"])
    assert len(set(kept)) == 3, kept


def test_nothing_of_a_closed_table_stays_in_memory(page):
    """An evening of games on one panel: a table with arms that move is some 180 MB, and every game opens one."""
    import mujoco

    from fourarms import drawn, scene

    scene.gl()
    on, model = drawn.Painter.thread().submit, mujoco.MjModel.from_xml_string("<mujoco/>")
    still_used, closed = (on(drawn.renderer, model, 8, 8).result() for _ in range(2))
    on(closed.close).result()
    page.do("one", on=True)
    assert page.start(tries=1) == {}
    w = page.until(lambda s: s["door"]["wants"])["door"]["wants"]
    table = weakref.ref(page.p.table)
    assert table() is not None and page.do("yes", id=w["id"]) == {}
    page.until(lambda s: s["phase"] == "idle")
    left = [f.__self__ for f in drawn._ends]
    assert table() is None and still_used in left and closed not in left
    on(still_used.close).result()


def test_the_same_with_arm_1_that_stands_still(page):
    page.do("one", on=True)
    page.start(arm1="helped", team="fourarms")
    assert page.start(arm1="helped", tries=4) == {}
    for n in range(4):
        w = page.until(lambda s: s["door"]["wants"] and s["door"]["wants"]["id"] == n + 1)["door"]["wants"]
        page.do("yes", id=w["id"])
    s = page.until(lambda s: s["phase"] == "idle")
    last = [x for x in log(s) if x["kind"] == "turn"][-1]
    assert w["seat"] == 1 and w["arm"] in (2, 3) and {k: last["moved"][k] for k in ("arm", "cube", "start", "end")} == {k: w[k] for k in ("arm", "cube", "start", "end")}


def test_pause_stop_and_reset(page):
    me = Caller(page.p.receiver, page.do("invite")["ticket"])
    assert page.start(team="outside") == {}
    s = page.until(lambda s: s["phase"] == "playing" and s["run"]["waits"] == [2, 4, 3, 1])
    me("/join", {"seats": [2, 4, 3, 1], "name": "theirs"})
    x = me.turn(2)
    s = page.until(lambda s: s["players"][0]["thinks"] == {"2": 0})
    assert s["players"][0]["seats"] == [2, 4, 3, 1] and s["run"]["waits"] == [] and s["game"]["seats"]["2"]["text"] and s["game"]["seats"]["2"]["calls"] is None
    assert page.do("pause", on=True) == {}
    me("/answer", {"turn": x["turn"], "text": first(x)})         # what has begun ends: this move was asked for before, and waits too
    s = page.until(lambda s: s["door"]["wants"])
    assert s["door"]["paused"] and not [x for x in log(s) if x["kind"] == "turn"]
    page.do("pause", on=False)
    page.until(lambda s: len([x for x in log(s) if x["kind"] == "turn"]) == 1)
    x = me.turn(4)
    page.do("pause", on=True)
    assert page.do("reset")["no"] and page.start()["no"] == "a game is on"
    assert page.do("stop") == {"said": []}                       # paused, and a player thinks: it stops all the same
    s = page.until(lambda s: s["phase"] == "stopped")
    assert s["why"] == "stopped on the panel" and s["game"]["end"]["status"] == "stopped" and s["game"]["on_board"] == 1
    assert me("/answer", {"turn": x["turn"], "text": first(x)})[0] == 409 and all(me("/next", {"seat": k})[1]["over"] == [{"status": "stopped"}] for k in (2, 4, 3, 1))
    assert page.start() == {"no": "reset the table first"} and page.p.table.where() != TextTable().where()
    assert page.do("reset") == {}
    s = page.until(lambda s: s["phase"] == "idle")
    assert s["game"] == {"waiting": ""} and not s["door"]["paused"]
    page.do("one", on=True)
    page.start(team="outside", tries=2)                          # the same player is still there, and plays again
    x = me.turn(2)
    me("/answer", {"turn": x["turn"], "text": first(x)})
    page.until(lambda s: s["door"]["wants"])
    page.do("stop")                                              # stopped while a move waits for its yes: it isn't made, and what was said is kept
    s = page.until(lambda s: s["phase"] == "stopped")
    (t,) = [x for x in log(s) if x["kind"] == "turn"]
    assert t["moved"] == {"stopped": "stopped on the panel"} and t["calls"][0]["text"] and s["game"]["on_board"] == 0
    page.do("reset"), page.until(lambda s: s["phase"] == "idle")


def test_stop_before_anything_and_while_nobody_has_come(page):
    assert page.do("stop") == {"said": []} and page.until(lambda s: True)["phase"] == "idle"
    page.start(team="outside,follower,follower,follower")
    page.until(lambda s: s["phase"] == "playing" and s["run"]["waits"] == [2])
    page.do("stop")
    s = page.until(lambda s: s["phase"] == "stopped")
    assert games(s["run"]["folder"]) == [] and "stopped on the panel" in s["why"]
    page.do("reset"), page.until(lambda s: s["phase"] == "idle")
    assert page.start() == {} and page.until(lambda s: s["phase"] == "idle" and s["game"].get("end"))["game"]["end"]["status"] == "finished"


def test_after_a_stop_in_the_middle_of_a_move_it_says_what_somebody_does(page, monkeypatch):
    from fourarms import panel

    class Broken(TextTable):
        broken, closed = "", []

        def put(self, seat, pocket):
            self.broken = f"arm 2 stopped with orange1, between 2-1 and {pocket}"
            raise TableStopped(self.broken)

        def close(self):
            time.sleep(0.2)
            self.closed.append(page.p.phase)

    with monkeypatch.context() as m:
        m.setattr(panel, "open_table", lambda *_, **__: Broken())
        m.setattr(panel, "find_spec", lambda name: name == "edwin_real.reset")
        for page.p.go, says in ((False, "Put the table right by hand, then start"), (True, "In a terminal: ./edwin reset --go. Then start")):
            assert page.start() == {}
            s = page.until(lambda s: s["phase"] == "stopped")
            assert "between 2-1" in s["why"] and not s["by_hand"] and page.start()["no"] == "reset the table first"
            assert page.do("reset") == {}
            s = page.until(lambda s: s["phase"] == "idle")
            assert s["by_hand"] == says and "between 2-1" in s["why"] and s["game"]["end"]["status"] == "stopped"
            assert Broken.closed[-1] == "resetting", "another game could start before this table was closed"
    assert page.start(tries=2) == {}
    s = page.until(lambda s: s["phase"] == "idle")
    assert not s["by_hand"] and not s["why"] and s["game"]["end"]["status"] == "finished"


def test_what_it_says_no_to(page, tmp_path):
    for bad, why in (({"team": "os:system"}, "nobody here"), ({"team": "nobody"}, "nobody here"), ({"team": "follower,follower"}, "one name, or four"), ({"table": "os:system"}, "no such table"),
                     ({"game": "chess"}, "game is one of"), ({"tries": "0"}, "tries"), ({"games": "x"}, "invalid literal"), ({"view": "nearest", "game": "meeting"}, "two views")):
        assert why in page.start(**bad)["no"], bad
    if page.p.no_real:
        assert page.start(table="real")["no"] == page.p.no_real
    (tmp_path / "models.ini").write_text("[dear]\nserver = openai\naddress = http://127.0.0.1:9/v1\nname = x\nprice = 1 2\n")
    assert "--budget" in page.start(team="dear")["no"] and page("/choices")[1]["models"] == {"dear": {"called": "x", "see": "picture", "free": False}}
    for what, body in (("pause", {}), ("one", {"on": 1}), ("open", {"on": True}), ("fly", {}), ("ticket", {"number": 9}), ("dismiss", {})):
        assert page.do(what, **body)["no"]
    assert page.until(lambda s: True)["phase"] == "idle"


def test_how_fast_the_real_table_may_go(page, tmp_path):
    for speed in (0, 4.5, float("nan")):
        with pytest.raises(SystemExit, match="from 1, slow, to 4"):
            Panel(str(tmp_path / "other"), str(tmp_path / "models.ini"), 0, speed=speed)
    assert page("/choices")[1]["real"] | {"no": ""} == {"no": "", "go": False, "speed": 3.0}


def test_nobody_gets_in_without_the_key(page):
    me = Caller(page.p.receiver, page.do("invite")["ticket"])
    for path in ("/state", "/choices", "/map", "/pictures/0000/01-seat2.png"):
        assert page(path, key="")[0] == page(path, key=me.ticket)[0] == 403
    for what in ("start", "stop", "yes", "invite", "open"):
        assert page("/do/" + what, {}, key="nope")[0] == 403
    for path in ("/state", "/choices", "/map", "/do/stop", "/do/open"):            # and the players' port knows nothing of all this
        assert me(path)[0] == 404 and me(path, {})[0] == 404
    for bad in ("/pictures/../../run.json", "/pictures/0000/..%2f..%2frun.json", "/run.json", "/panel.py"):
        assert page(bad)[0] == 404


def test_what_has_no_key_is_read_before_it_hears_the_no(page):
    """Else the line may be cut before the answer is there."""
    with socket.create_connection(("127.0.0.1", page.port), 5) as c:
        c.sendall(b"POST /do/start HTTP/1.1\r\nHost: here\r\nContent-Length: 50000\r\n\r\n")
        c.settimeout(0.3)
        with pytest.raises(TimeoutError):
            c.recv(1)
        c.settimeout(5)
        c.sendall(b" " * 50000)
        assert c.recv(100).split()[1] == b"403"


def test_tickets_are_shown_only_when_asked_for(page, capsys, tmp_path):
    a, b = page.do("invite"), page.do("invite")
    assert a["number"] == 1 and b["number"] == 2 and page.do("ticket", number=1) == a
    page.start(team="outside", tries=2)
    Caller(page.p.receiver, b["ticket"]).plays(first)
    s = page.until(lambda s: s["phase"] == "idle" and s["game"].get("end"))
    everything = json.dumps(s) + json.dumps(page("/choices")[1]) + capsys.readouterr().out
    for at, _, files in os.walk(tmp_path):
        everything += "".join(open(os.path.join(at, f), encoding="utf-8").read() for f in files if f.endswith((".json", ".jsonl")))
    assert a["ticket"] not in everything and b["ticket"] not in everything and page.p.key not in everything
    assert page.do("dismiss", number=2) == {} and page.do("ticket", number=2)["no"] and Caller(page.p.receiver, b["ticket"])("/next", {"seat": 2})[0] == 401


def test_the_screen_for_people_says_nothing_more(page):
    """S26's page beside the table reads the same files: while a move waits, it has words for it, and never what an LLM said."""
    page.do("one", on=True)
    page.start(tries=2)
    s = page.until(lambda s: s["door"]["wants"])
    seen = on_screen(s["run"]["folder"])
    assert seen["now"]["doing"] == "waits" and "calls" not in json.dumps(seen) and "follower" not in json.dumps(seen)
    page.do("stop"), page.until(lambda s: s["phase"] == "stopped")


# ---------------------------------------------------------------------- the door, with arms that are only a list
class ArmError(RuntimeError):
    pass


class Arms(TextTable):
    """A table whose moves go through an arm's own functions, as the real one's do."""

    class Arm:
        speed = 1

        def __init__(self, k, did):
            self.k, self.did, self.base = k, did, None

        def read(self):
            return f"arm {self.k} is there"

        def follow(self, way):
            self.did.append((self.k, way))

        gripper = home = something_new = follow

    def __init__(self):
        super().__init__(helped=True)
        self.did = []
        self.links = {k: self.Arm(k, self.did) for k in (2, 3, 4)}
        self.other = {}                                          # {the arm that was named: the one that goes}

    def _go(self, cube, arm, pocket):
        arm = self.other.get(arm, arm)
        for k in range(3):
            self.links[arm].follow(f"{cube} {k}")
        return super()._go(cube, arm, pocket)


@pytest.fixture
def door(monkeypatch):
    """A door at such a table, its ways to stop left out: those need the real driver (``test_real_door.py``)."""
    import sys
    import types

    driver = types.ModuleType("edwin_real.driver")
    driver.ArmError, driver.LinkLost = ArmError, type("LinkLost", (ArmError,), {})
    monkeypatch.setitem(sys.modules, "edwin_real", types.ModuleType("edwin_real"))
    monkeypatch.setitem(sys.modules, "edwin_real.driver", driver)
    there = types.SimpleNamespace(q=[0.0] * 6, grip=0.0, still=True)
    monkeypatch.setattr(Door, "_way_to_stop", lambda self, x: types.SimpleNamespace(stop=lambda: {"s": 0.1, "how": "stop"}, read=lambda: there, close=lambda: None))
    d, t = Door(say=lambda *_: None), Arms()
    t.mover = types.SimpleNamespace(choices=lambda seat, to, where: [(next(c for c, p in where.items() if p.startswith(f"{seat}-")), 3 if seat == 1 else seat)], hands=lambda seat: (seat,))
    d.at(t)
    return d


def in_thread(f):
    got = []

    def run():
        try:
            got.append(f())
        except Exception as e:
            got.append(e)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, got


def put(d, seat, to):
    def f():
        with d("move", seat=seat, calls=[{"text": "x"}], do=d.table.put, args=(seat, to)):
            return d.table.put(seat, to)
    return in_thread(f)


def test_nothing_moves_while_the_door_is_closed_nor_before_the_yes(door):
    t = door.table
    assert not door.open and door.one and isinstance(t.links[2], Held)
    for what in ("follow", "gripper", "home", "something_new"):      # no way around it, whatever the table's code calls
        with pytest.raises(ArmError, match="the door is closed"):
            getattr(t.links[2], what)("x")
    assert t.links[2].read() == "arm 2 is there" and t.links[2].speed == 1 and t.did == []
    th, got = put(door, 2, "A1")
    time.sleep(0.4)
    assert door.wants == {"kind": "move", "seat": 2, "arm": 2, "cube": "orange1", "start": "2-1", "end": "A1", "id": 1} and t.did == []
    door.let(yes=1)                                              # a yes alone doesn't open the door
    time.sleep(0.4)
    assert t.did == [] and th.is_alive()
    door.let(open=True)
    th.join(5)
    assert got[0].end == "A1" and len(t.did) == 3
    th, got = put(door, 4, "A2")
    time.sleep(0.4)
    assert len(t.did) == 3 and door.wants["id"] == 2, "the next one waits for its own yes"
    door.let(one=False)
    th.join(5)
    assert len(t.did) == 6
    with pytest.raises(ArmError):                                # between two moves, nothing
        t.links[4].follow("x")
    door.let(open=False)
    th, got = put(door, 3, "A3")
    time.sleep(0.4)
    assert len(t.did) == 6 and door.stop("enough") and th.join(5) is None and isinstance(got[0], TableStopped) and len(t.did) == 6
    door.leave()
    t.links[2].follow("x")                                       # the table's own again
    assert len(t.did) == 7


def test_another_arm_than_the_one_that_was_named_asks_again(door):
    t = door.table
    door.let(open=True)
    t.other = {2: 3}
    th, got = put(door, 2, "A1")
    time.sleep(0.1)
    door.let(yes=1)
    time.sleep(0.4)
    assert t.did == [] and door.wants["id"] == 2 and door.wants["arm"] == 3 and door.wants["instead"] == 2
    door.let(yes=2)
    th.join(5)
    assert [k for k, _ in t.did] == [3] * 3 and got[0].arm == 3


def test_stop_in_the_middle_of_a_move_and_nobody_watching(door):
    t, go_on = door.table, threading.Event()
    follow = Arms.Arm.follow

    class Slow(Arms.Arm):
        def follow(self, way):
            follow(self, way)
            go_on.wait(5)
    door.arms[2].__class__ = Slow
    door.let(open=True, one=False, watched=lambda: False)
    th, got = put(door, 2, "A1")
    time.sleep(0.5)
    assert t.did == [], "nobody has the page open: no move begins"
    door.let(watched=lambda: True)
    while not t.did:
        time.sleep(0.01)
    assert sorted(door.stop("enough")) == ["arm 2 stands still", "arm 3 stands still", "arm 4 stands still"]
    go_on.set()
    th.join(5)
    assert isinstance(got[0], ArmError) and len(t.did) == 1, "the next leg isn't begun"


def test_an_arm_that_does_not_take_the_stop_is_an_alarm(door, page):
    page.p.door = door
    door.stops[3].stop = lambda: 1 / 0
    door._way_to_stop = lambda x: door.stops[3]
    assert page.do("stop")["said"] == page.p.state()["told"]
    s = page.p.state()
    assert s["alarm"] and len(s["told"]) == 3 and sum("ARM 3 DIDN'T TAKE THE STOP (division by zero). Now: RB on the Xbox pad" in x for x in s["told"]) == 1, s["told"]
    page.do("one", on=False)
    page.start(tries=2)
    assert page.p.state()["told"] == [] and not page.p.state()["alarm"]
    page.until(lambda s: s["phase"] == "idle")


@pytest.mark.parametrize("go", (False, True))
def test_stop_while_no_game_is_on_is_for_whatever_moves_an_arm(page, monkeypatch, go):
    """The page may have sent somebody to a terminal, to put the cubes back: that moves arms too."""
    import sys
    import types

    did, halt, main = [], types.ModuleType("edwin_real.halt"), types.ModuleType("edwin_real.__main__")
    halt.say, halt.every, main.kept_login = lambda: did.append("told"), lambda login, say: (did.append(login), say("arm 2 stands still"), say("arm 3 STILL MOVES")), lambda: ("a", "b")
    package = types.ModuleType("edwin_real")
    package.halt = halt
    for name, m in {"edwin_real": package, "edwin_real.halt": halt, "edwin_real.__main__": main}.items():
        monkeypatch.setitem(sys.modules, name, m)
    page.p.go, page.p.no_real = go, ""
    assert page.do("stop") == {"said": ["arm 2 stands still", "arm 3 STILL MOVES"] if go else []} and did == (["told", ("a", "b")] if go else [])
    s = page.p.state()
    assert s["alarm"] is go and s["phase"] == "idle" and ("arm 3 STILL MOVES" in "".join(s["lines"])) is go
    assert page.p.stop("the panel was closed", here=True) == {"said": []} and did.count("told") == go, "closing the page is no emergency: a terminal goes on"
    main.kept_login = lambda: None
    assert len(page.do("stop")["said"]) == go and page.p.state()["alarm"] is go and did.count("told") == 2 * go, "nobody is asked for it: a stop waits for nobody"
    page.start(tries=2)                                          # and the next game isn't concerned
    page.until(lambda s: s["phase"] == "idle" and s["game"].get("end"))
    assert page.p.state()["game"]["end"]["status"] == "finished"


def test_putting_the_cubes_back_is_one_yes(door):
    t = door.table
    door.let(open=True, one=False)
    put(door, 2, "A1")[0].join(5), put(door, 4, "A2")[0].join(5)
    door.let(one=True)

    def back():
        with door("back"):
            for k in (4, 2):
                t.links[k].follow("back")
            t.clear()
    th, _ = in_thread(back)
    time.sleep(0.3)
    assert door.wants == {"kind": "back", "seat": None, "arm": None, "cubes": 2, "id": 3} and len(t.did) == 6
    door.let(yes=3)
    th.join(5)
    assert len(t.did) == 8
    with door("back"):                                           # nothing to put back, nothing to ask
        pass
