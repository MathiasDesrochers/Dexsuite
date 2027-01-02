"""Players from outside: what reaches them, what they may answer, and all that can go wrong on the way."""

import base64
import hashlib
import http.client
import json
import os
import re
import threading
import time
from collections import Counter
from dataclasses import replace

import pytest

from fourarms import receiver as way_in
from fourarms import tell
from fourarms.__main__ import main
from fourarms.llm import png
from fourarms.log import games, read
from fourarms.play import Stop, run
from fourarms.players import Player
from fourarms.receiver import Receiver, ticket_file
from fourarms.replay import check
from fourarms.results import row
from fourarms.rules import INVALID, PLACED, TAKEN
from fourarms.settings import Settings
from fourarms.tables import TableStopped, TextTable
from fourarms.tests.flat import Flat


class Caller:
    """A player's side, as bare as it can be: one message, what comes back."""

    def __init__(self, r: Receiver, ticket: str | None = None):
        self.port, self.ticket = r.port, r.invite().ticket if ticket is None else ticket

    def __call__(self, path: str, body=None, raw: bytes | None = None, ticket: str | None = None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=40)
        data = raw if raw is not None else None if body is None else json.dumps(body).encode()
        c.request("GET" if data is None else "POST", path, data, {"Authorization": f"Bearer {self.ticket if ticket is None else ticket}"})
        a = c.getresponse()
        got = a.status, json.loads(a.read())
        c.close()
        return got

    def turn(self, seat: int) -> dict:
        """This seat's next turn."""
        while not (got := self("/next", {"seat": seat})[1]).get("turn"):
            assert got.get("why") == "nothing yet", got
        return got

    def plays(self, think, seats="any", name="a player", see="picture") -> list:
        """Plays until it's over, each seat on its own. Returns what it heard, in the end."""
        code, got = self("/join", {"name": name, "seats": seats, "see": see})
        assert code == 200, got
        ends = []

        def one(seat):
            while True:
                code, got = self("/next", {"seat": seat})
                if got.get("over"):
                    return ends.append(got["over"])
                if got.get("turn"):
                    self("/answer", {"turn": got["turn"], "text": think(got)})

        self.threads = [threading.Thread(target=one, args=(k,), daemon=True) for k in got["seats"]]
        for t in self.threads:
            t.start()
        return ends

    def done(self):
        for t in self.threads:
            t.join(10)
            assert not t.is_alive()


def first(turn: dict) -> str:
    """Always the first thing it may say."""
    return json.dumps({k: v[0] for k, v in turn["answer"].items()})


def pick(system: str, text: str, picture: bytes | None, answer: dict) -> str:
    """A choice that hangs on every byte it got."""
    h = hashlib.sha256(system.encode() + text.encode() + (picture or b"")).digest()
    return json.dumps({k: sorted(v)[h[i] % len(v)] for i, (k, v) in enumerate(answer.items())})


class Inside(Player):
    """The same one, as a class of this package."""

    called = "the same one"

    def choose(self, turn):
        answer = {"plate": turn.options} if turn.game == "meeting" else {"cell": sorted(tell.CELLS)} if turn.naming == "shared" else {k: [1, 2, 3, 4, 5] for k in ("row", "column")}
        return pick(turn.system, turn.text, None if turn.image is None else png(turn.image), answer)


def outside_pick(turn: dict) -> str:
    return pick(turn["system"], turn["text"], turn["picture"] and base64.b64decode(turn["picture"]), turn["answer"])


@pytest.fixture
def r(monkeypatch):
    monkeypatch.setattr(way_in, "HOLD", 1.0)
    monkeypatch.setattr(way_in, "WRONG", 0.01)
    monkeypatch.setattr(way_in, "GOODBYE", 0.5)
    with Receiver() as it:
        yield it


@pytest.fixture
def left(monkeypatch):
    """Everything that leaves: [(the code, what)]."""
    kept, out = [], way_in._Handler.out
    monkeypatch.setattr(way_in._Handler, "out", lambda self, code, what: (kept.append((code, json.loads(json.dumps(what)))), out(self, code, what))[1])
    return kept


def go(r, out, table=None, **s):
    """A run in the background: (its thread, what it returned or raised, what it said)."""
    got, said = [], []
    s = Settings(**{"game": "connect5", "table": "text", "team": "outside", **s})
    if table is not None:
        s.see = "picture"

    def play():
        try:
            got.append(run(s, str(out), table, said.append, receiver=r))
        except BaseException as e:
            got.append(e)
    t = threading.Thread(target=play, daemon=True)
    t.start()
    return t, got, said


def ended(t, got):
    t.join(30)
    assert not t.is_alive() and got and isinstance(got[0], list), got
    return got[0]


def turns(out):
    return [x for p in games(str(out)) for x in read(p) if x["kind"] == "turn"]


# ---------------------------------------------------------------------- a game
@pytest.mark.parametrize("game,view,see", [("connect5", "nearest", "picture"), ("connect5", "random", "words"), ("connect5", "blind", "words"), ("meeting", "whole", "picture"), ("meeting", "whole", "words")])
@pytest.mark.parametrize("cells", ["own", "shared"])
def test_the_same_player_inside_and_outside_plays_the_same_games(tmp_path, r, game, view, see, cells):
    """Same words, same picture, to the last byte: a choice that hangs on each of them comes out the same."""
    table = lambda: Flat() if see == "picture" else None
    n = 1 if see == "picture" else 3
    s = {"game": game, "view": view, "cells": cells, "games": n, "tries": 8, "rounds": 3}
    here = Settings(table="text", team="fourarms.tests.test_receiver:Inside", rotate="no", **s)
    here.see = see
    run(here, str(tmp_path / "in"), table(), lambda *_: None)
    t, got, _ = go(r, tmp_path / "out", table(), **s)
    me = Caller(r)
    ends = me.plays(outside_pick, name="the same one")
    ended(t, got)
    me.done()
    a, b = turns(tmp_path / "in"), turns(tmp_path / "out")
    same = lambda x: {k: x.get(k) for k in ("n", "seat", "own_turn", "text", "options", "visible", "choice", "answer", "outcome")} | {
        "said": [c["text"] for c in x["calls"]], "picture": (x.get("picture") or {}).get("sha"), "moved": {**x["moved"], "seconds": 0} if isinstance(x.get("moved"), dict) else x.get("moved")}
    assert len(a) == len(b) > 6 and [same(x) for x in a] == [same(x) for x in b]
    systems = [[(x["seat"], x["system"]) for p in games(str(tmp_path / d)) for x in read(p) if x["kind"] == "seat"] for d in ("in", "out")]
    assert systems[0] == systems[1]
    assert all(check(p) == [] for p in games(str(tmp_path / "out")))
    assert len(ends) == 4 and all(e == ends[0] for e in ends) and [e["status"] for e in ends[0]] == ["finished"] * n
    assert [e["won"] for e in ends[0]] == [o["success"] for o in got[0]] and set(ends[0][0]) == {"status", "won", "tries" if game == "connect5" else "rounds"}


@pytest.mark.parametrize("game", ["connect5", "meeting"])
@pytest.mark.parametrize("arm1", ["plays", "helped"])
def test_nothing_leaves_but_what_tell_wrote(tmp_path, r, left, game, arm1):
    """All that left, against what the log says ``tell.py`` wrote: no cube, no arm, no other seat's turn, no count of what's left."""
    t, got, _ = go(r, tmp_path, Flat(helped=arm1 == "helped"), game=game, view="nearest" if game == "connect5" else "whole", arm1=arm1, rounds=3, tries=9)
    me = Caller(r)
    me("/")
    me.plays(lambda x: '{"row": 9, "column": 1}' if not x["before"] and x["number"] == 2 else '{"plate": "moon"}' if not x["before"] and x["number"] == 3 else outside_pick(x))
    (o,) = ended(t, got)
    me.done()
    log = read(games(str(tmp_path))[0])
    system = {x["seat"]: x["system"] for x in log if x["kind"] == "seat"}
    want = Counter()
    for x in log:
        if x["kind"] != "turn":
            continue
        picture = open(os.path.join(str(tmp_path), x["picture"]["file"]), "rb").read()
        before = []
        for c in x["calls"]:
            answer = {"plate": x["options"]} if game == "meeting" else {k: [1, 2, 3, 4, 5] for k in ("row", "column")}
            want[json.dumps({"turn": c["turn"], "game": game, "seat": x["seat"], "number": x["own_turn"], "system": system[x["seat"]], "text": x["text"], "answer": answer, "before": before,
                             "picture": base64.b64encode(picture).decode()}, sort_keys=True)] += 1
            if c.get("refused"):
                before = before + [[c["text"], tell.again(Settings(game=game), c["refused"])]]
    given = Counter(json.dumps(w, sort_keys=True) for _, w in left if w.get("turn"))
    assert given == want and sum(len(x["calls"]) for x in log if x["kind"] == "turn") == sum(given.values()) > 8
    answers = [w for _, w in left if "taken" in w]
    assert all(w == {"taken": True} or w == {"taken": False, "why": w["why"], "again": True} and ("from 1 to 5" in w["why"] or "no plate" in w["why"] or "no line of JSON" in w["why"]) for w in answers)
    rest = [w for _, w in left if "turn" not in w and "taken" not in w] + [w for _, w in left if "turn" in w and not w["turn"]]
    for w in rest:
        assert set(w) in ({"fourarms", "messages", "game", "answer", "ticket"}, {"seats", "see"}, {"turn", "why"}, {"turn", "over", "closed"}), w
        assert w.get("why") in (None, "nothing yet")
    everything = json.dumps(left)
    for secret in ("orange1", "blue1", "helped", '"2-1"', " 2-1", "masks", me.ticket, str(tmp_path).replace("\\", "\\\\")):
        assert secret not in everything, secret


def test_two_players_two_seats_each_one_sees_one_reads(tmp_path, r):
    for game in ("connect5", "meeting"):
        t, got, said = go(r, tmp_path / game, Flat(), game=game, tries=8, rounds=3, names="told")
        a, b = Caller(r), Caller(r)
        ea = a.plays(outside_pick, [2, 3], "with eyes")
        assert b("/join", {"seats": [4, 3]})[0] == 409 and b("/join", {"seats": [3]})[1]["why"] == "seat 3: another player sits there"
        eb = b.plays(outside_pick, "any", "only words", "words")
        ended(t, got)
        a.done(), b.done()
        log = read(games(str(tmp_path / game))[0])
        assert {x["seat"]: (x["model"], x["see"]) for x in log if x["kind"] == "seat"} == {2: ("with eyes", "picture"), 3: ("with eyes", "picture"), 4: ("only words", "words"), 1: ("only words", "words")}
        assert all(("picture" in x) == (x["seat"] in (2, 3)) for x in log if x["kind"] == "turn") and len(ea) == len(eb) == 2
        assert "only words" in next(x for x in log if x["kind"] == "seat")["system"]
        for c in (1, 2):
            r.dismiss(c + (0 if game == "connect5" else 2))
        assert a("/next", {"seat": 2})[0] == 401 and not r.chairs


def test_seats_can_be_mixed_and_keep_their_player(tmp_path, r):
    t, got, _ = go(r, tmp_path, team="outside,follower,stubborn,outside", games=3)
    me = Caller(r)
    me.plays(outside_pick, [2, 1])
    done = ended(t, got)
    assert len(done) == 3 and all({x["seat"]: x["model"] for x in read(p) if x["kind"] == "seat"} == {2: "a player", 4: "follower", 3: "stubborn", 1: "a player"} for p in games(str(tmp_path)))
    assert row(games(str(tmp_path))[0])["team"] == "2 a player + 1 follower + 1 stubborn"


def test_the_demos_question_reaches_it_too(tmp_path, r):
    t, got, _ = go(r, tmp_path, ask_line="yes", tries=4)
    me = Caller(r)
    me.plays(first)
    ended(t, got)
    log = turns(tmp_path)
    assert all(x["line"]["text"] == '{"line": "row 1"}' and len(x["line"]["cells"]) == 5 for x in log) and all("asked apart" not in x["text"] for x in log)


# ---------------------------------------------------------------------- all that can go wrong
def test_the_game_waits_through_everything_that_isnt_an_answer(tmp_path, r):
    t, got, _ = go(r, tmp_path, tries=2, ask_again=1)
    me, other = Caller(r), Caller(r)
    assert me("/next", {"seat": 2}) == (403, {"why": "this seat isn't yours. Join first"})
    me("/join", {"seats": [2, 4]})
    other("/join", {"seats": [3, 1]})
    turn = me.turn(2)
    good = {"turn": turn["turn"], "text": '{"row": 1, "column": 1}'}
    wrong = [
        (me("/answer", good, ticket="no-such-ticket"), 401), (me("/next", {"seat": 2}, ticket=""), 401), (me("/join", {}, ticket="é\u0000".encode().decode("latin-1")), 401),
        (me("/answer", raw=b""), 400), (me("/answer", raw=b"{not json"), 400), (me("/answer", raw=b"[1, 2]"), 400), (me("/answer", raw=b"\xff\xfe\x00"), 400), (me("/answer", raw=b"[" * 200_000), 400),
        (me("/answer", {"turn": turn["turn"]}), 400), (me("/answer", {"text": good["text"]}), 400), (me("/answer", {**good, "text": 5}), 400), (me("/answer", {**good, "turn": [1]}), 400),
        (me("/answer", raw=b'{"turn": "x", "text": "y", "pad": "' + b"z" * 5_000_000 + b'"}'), 413),
        (other("/answer", good), 403), (me("/answer", {**good, "turn": "1-3-1"}), 403), (me("/answer", {**good, "turn": "1-2-7"}), 409), (me("/answer", {**good, "turn": "7-2-1"}), 409), (me("/answer", {**good, "turn": "x" * 9999}), 409),
        (me("/next", {"seat": 3}), 403), (me("/next", {"seat": "2"}), 403), (me("/next", {"seat": [2]}), 403), (me("/next", {}), 403), (me("/join", {"seats": [5]}), 400), (me("/join", {"seats": "all"}), 400),
        (me("/join", {"see": "x"}), 400), (me("/moves", {}), 404), (me("/state"), 404), (me("/games/0000.jsonl"), 404)]
    assert [a[0] for a, _ in wrong] == [code for _, code in wrong]
    assert all(set(w) <= {"why", "taken", "again"} and not w.get("taken") for (_, w), _ in wrong)
    log = read(games(str(tmp_path))[0])
    assert [x["kind"] for x in log] == ["scenario"] + ["seat"] * 4, "nothing of all that counted for anything"
    assert me.turn(2) == turn                                                     # still there, the same
    assert me("/answer", good) == (200, {"taken": True})
    code, again = me("/answer", good)
    assert code == 409 and again == {"taken": False, "why": "this turn has its answer already", "again": False}
    me("/answer", {"turn": me.turn(4)["turn"], "text": good["text"]})             # row 1, column 1 for arm 4 is another cell
    (o,) = ended(t, got)
    assert o["status"] == "finished" and o["tries"] == 2 and o["cubes"] == 2
    assert me("/answer", {"turn": turn["turn"], "text": good["text"]})[1]["why"] == "this turn has its answer already"


@pytest.mark.parametrize("text,why", [("", "empty"), ("I won't", "no line of JSON"), ('{"row": 9, "column": 1}', "from 1 to 5"), ('{"row": NaN, "column": 1}', "nobody can read"), ('{"row": 1e999, "column": 1}', "nobody can read"),
                                      ('{"row": "' + "9" * 5000 + '", "column": 1}', "nobody can read"), ('{"row": ' + "[" * 90_000 + "]" * 90_000 + ', "column": 1}', "nobody can read"),
                                      ("so long " * 40_000 + '{"row": 1, "column": 1}', "too long")])
def test_an_answer_that_cant_be_used_costs_what_it_costs_an_llm(tmp_path, r, text, why):
    t, got, _ = go(r, tmp_path, tries=1)
    me = Caller(r)
    me("/join", {})
    turn = me.turn(2)
    code, a = me("/answer", {"turn": turn["turn"], "text": text})
    assert code == 200 and not a["taken"] and a["again"] and why in a["why"]
    again = me.turn(2)
    assert again["turn"] == turn["turn"] + "-again1" and again["text"] == turn["text"] and len(again["before"]) == 1 and "That can't be used" in again["before"][0][1] and again["before"][0][0] == text[:200_000]
    code, a = me("/answer", {"turn": again["turn"], "text": text})
    assert code == 200 and not a["taken"] and not a["again"]
    (o,) = ended(t, got)
    (x,) = turns(tmp_path)
    assert o["status"] == "finished" and o["invalid"] == 1 and x["choice"] is None and x["outcome"] == INVALID and len(x["calls"]) == 2


def test_an_llms_answer_that_nobody_can_read_ends_no_run_either(tmp_path):
    class Odd(Player):
        def choose(self, turn):
            return '{"row": NaN, "column": 1}'
    from fourarms import players

    players.FREE["odd"] = Odd
    try:
        (o,) = run(Settings(team="odd", tries=3), str(tmp_path), say=lambda *_: None)
    finally:
        del players.FREE["odd"]
    assert o["status"] == "finished" and o["invalid"] == 3


def test_what_it_sends_for_the_log_is_kept_and_hurts_nothing(tmp_path, r):
    t, got, _ = go(r, tmp_path, tries=5)
    me = Caller(r)
    me("/join", {"name": "<b>mine</b>\n\n\ud800 " + "x" * 90})
    me("/answer", {"turn": me.turn(2)["turn"], "text": '\ud800\u0000 {"row": 1, "column": 1}', "log": {"model": "m-7", "tokens_in": 812, "tokens_out": 40, "note": "\udfff [[", "f": json.loads("[" * 19 + "]" * 19)}})
    me("/answer", raw=json.dumps({"turn": me.turn(4)["turn"], "text": '{"row": 2, "column": 2}', "log": {"tokens_in": -5, "tokens_out": True}}).replace("-5", "1e999").encode())
    for seat, log in ((3, [1]), (1, {"x": "y" * 30_000}), (2, {"x": json.loads("[" * 900 + "]" * 900)})):        # the answer counts all the same, and the game goes on
        code, back = me("/answer", {"turn": me.turn(seat)["turn"], "text": '{"row": 3, "column": 4}', "log": log})
        assert code == 200 and back["taken"] and "log" in back
    (o,) = ended(t, got)
    a, b, *more = turns(tmp_path)
    assert all(set(x["calls"][0]["says"]) == {"dropped"} for x in more) and len(more) == 3 and more[0]["choice"] == "B3"
    assert a["calls"][0]["says"] == {"model": "m-7", "tokens_in": 812, "tokens_out": 40, "note": "? [[", "f": json.loads("[" * 19 + "]" * 19)} and a["calls"][0]["from"] == "outside" and a["choice"] == "A1"
    assert b["calls"][0]["says"] == {"tokens_in": None, "tokens_out": True} and (o["tokens_in"], o["tokens_out"], o["calls"]) == (812, 40, 5)
    for line in open(games(str(tmp_path))[0], encoding="utf-8"):
        json.loads(line, parse_constant=lambda x: pytest.fail(f"{x} in the log"))
    seat = next(x for x in read(games(str(tmp_path))[0]) if x["kind"] == "seat")
    assert seat["model"] == ("bmine/b " + "x" * 90)[:40] and seat["revision"] == "not known" and "isn't known" in seat["runtime"]


def test_a_line_cut_in_the_middle_of_a_turn(tmp_path, r):
    """The program dies while its LLM thinks. Started again, it gets the same turn, and nothing of the game is lost."""
    t, got, _ = go(r, tmp_path, tries=3)
    me = Caller(r)
    me("/join", {"seats": "any", "name": "one"})
    turn = me.turn(2)
    hung_up = http.client.HTTPConnection("127.0.0.1", r.port)                     # waits for a turn of seat 4, and dies waiting
    hung_up.request("POST", "/next", json.dumps({"seat": 4}), {"Authorization": f"Bearer {me.ticket}"})
    time.sleep(0.3)
    assert r.chairs[4].asking == 1 and r.players()[0]["silent"] == 0 and r.players()[0]["thinks"] == {2: 0}
    hung_up.close()
    time.sleep(1.3)
    assert r.chairs[4].asking == 0
    same = Caller(r, me.ticket)
    assert same("/join", {"seats": "any", "name": "one"}) == (200, {"seats": [2, 4, 3, 1], "see": "picture"})
    assert same.turn(2) == turn
    same("/answer", {"turn": turn["turn"], "text": first(turn)})
    for seat in (4, 3):
        x = same.turn(seat)
        same("/answer", {"turn": x["turn"], "text": first(x)})
    (o,) = ended(t, got)
    assert o["status"] == "finished" and o["tries"] == 3 and len(turns(tmp_path)) == 3


def test_a_player_that_never_comes_back_stops_the_game_and_loses_nothing(tmp_path, r):
    t, got, said = go(r, tmp_path, wait=0.2, patience=3, games=5)
    me = Caller(r)
    me("/join", {})
    x = me.turn(2)
    me("/answer", {"turn": x["turn"], "text": first(x)})
    late = me.turn(4)
    assert ended(t, got) == [] and "seat 4's player got its turn and didn't answer in 0.6 seconds" in said[-1]
    log = read(games(str(tmp_path))[0])
    assert len(games(str(tmp_path))) == 1 and log[-1]["status"] == "stopped" and log[-1]["error"] == "timeout" and row(games(str(tmp_path))[0])["status"] == "stopped"
    assert me("/answer", {"turn": late["turn"], "text": first(late)}) == (409, {"taken": False, "why": "too late, this turn is over", "again": False})
    assert me("/next", {"seat": 4})[1] == {"turn": None, "over": [{"status": "stopped"}], "closed": False}           # not why: it isn't told what goes on at the table


def test_stopped_from_here_while_it_thinks(tmp_path, r):
    for game in ("connect5", "meeting"):
        t, got, said = go(r, tmp_path / game, game=game)
        me = Caller(r)
        me("/join", {})
        x = me.turn(2)
        r.stop("somebody pressed stop")
        assert ended(t, got) == [] and "somebody pressed stop" in said[-1]
        assert me("/answer", {"turn": x["turn"], "text": first(x)})[0] == 409
        assert read(games(str(tmp_path / game))[0])[-1]["reason"] == "somebody pressed stop"
        r.go_on()
        r.dismiss(r.made)


def test_an_answer_never_counts_for_another_game(tmp_path, r):
    t, got, _ = go(r, tmp_path / "a")
    me = Caller(r)
    me("/join", {})
    old = me.turn(2)
    r.stop("stop"), ended(t, got), r.go_on()
    t, got, _ = go(r, tmp_path / "b", tries=1)
    while not r.open:
        time.sleep(0.01)
    assert me("/answer", {"turn": old["turn"], "text": '{"row": 5, "column": 5}'})[1]["why"] == "too late, this turn is over"
    new = me.turn(2) if not (x := me("/next", {"seat": 2})[1]).get("turn") else x
    assert new["turn"] != old["turn"] and new["text"] == old["text"]
    me("/answer", {"turn": new["turn"], "text": '{"row": 1, "column": 1}'})
    ended(t, got)
    assert turns(tmp_path / "b")[0]["choice"] == "A1"


def test_it_waits_for_the_players_before_the_game(tmp_path, r):
    t, got, said = go(r, tmp_path, tries=1)
    time.sleep(0.3)
    assert said == [f"Waiting for a player for seats 2, 4, 3, 1, at {r.address}"] and games(str(tmp_path)) == []
    me = Caller(r)
    assert me("/")[1] == {"fourarms": way_in.__version__, "messages": 1, "game": "connect5", "answer": {"row": [1, 2, 3, 4, 5], "column": [1, 2, 3, 4, 5]}, "ticket": True}
    assert me("/", ticket="x")[1]["ticket"] is False and "ticket" not in me("/", ticket="")[1]
    me.plays(first)
    ended(t, got)
    assert me("/")[1]["game"] is None


def test_a_dry_run_asks_nobody(tmp_path):
    run(Settings(team="outside", games=2), str(tmp_path), say=lambda *_: None, dry=True)
    assert all(read(p)[0]["dry"] for p in games(str(tmp_path)))


def test_where_it_listens():
    for bad in ("0.0.0.0", "8.8.8.8", "::", "my-computer"):
        with pytest.raises(SystemExit):
            Receiver(listen=bad)
    with Receiver() as r:
        assert r.listen == "127.0.0.1"
        with pytest.raises(SystemExit, match="--port"):
            Receiver(r.port)


def test_it_knocks_in_vain_when_too_many_do(r, monkeypatch):
    import socket

    many = [socket.create_connection(("127.0.0.1", r.port)) for _ in range(way_in.AT_ONCE)]
    time.sleep(0.3)
    with pytest.raises(OSError):
        Caller(r)("/")
    for c in many:
        c.close()
    time.sleep(0.3)
    assert Caller(r)("/")[0] == 200


# ---------------------------------------------------------------------- the command, and the ticket
def test_the_command_opens_the_way_in_and_keeps_its_ticket_out_of_everything(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setattr("signal.signal", lambda *_: None)                         # the command runs in a thread here
    with Receiver() as free:
        port = free.port
    done = []
    t = threading.Thread(target=lambda: done.append(main(["play", "connect5", "--team", "outside", "--port", str(port), "--tries", "3", "--out", str(tmp_path / "out")])), daemon=True)
    t.start()
    while not os.path.exists(ticket_file(port)):
        time.sleep(0.02)
    time.sleep(0.1)
    ticket = open(ticket_file(port)).read().strip()
    assert len(ticket) == 23 and (os.name == "nt" or os.stat(ticket_file(port)).st_mode & 0o77 == 0)
    me = Caller(type("There", (), {"port": port}), ticket)
    me.plays(first)
    t.join(20)
    assert done == [0] and not os.path.exists(ticket_file(port))
    assert ticket not in capsys.readouterr().out
    for at, _, files in os.walk(tmp_path):
        for f in files:
            assert ticket.encode() not in open(os.path.join(at, f), "rb").read()


def test_tickets_are_each_ones_own(r):
    a, b = r.invite(), r.invite()
    assert a.ticket != b.ticket and a.ticket not in repr(a) and r.who(a.ticket.upper()) is a and r.who(f" {b.ticket} ") is b and r.who(a.ticket[:-1]) is None and r.who("") is None


# ---------------------------------------------------------------------- the one hook in the runner
@pytest.mark.parametrize("game", ["connect5", "meeting"])
def test_the_door_is_asked_before_every_move_and_changes_nothing(tmp_path, game):
    class Counting(TextTable):
        moves = 0

        def _go(self, *a):
            assert open_[-1:] in (["move"], ["back"]), "a move that nobody asked the door for"
            Counting.moves += 1
            return super()._go(*a)

        def clear(self):
            assert open_[-1:] == ["back"]
            super().clear()
    import contextlib

    open_, asked = [], []

    @contextlib.contextmanager
    def door(what, **about):
        asked.append((what, about))
        open_.append(what)
        yield
        open_.pop()
    s = Settings(game=game, team="follower", games=2, arm1="helped")
    run(s, str(tmp_path / "with"), Counting(helped=True), lambda *_: None, door=door)
    run(s, str(tmp_path / "without"), TextTable(helped=True), lambda *_: None)
    moves = [a for w, a in asked if w == "move"]
    assert len(moves) == Counting.moves == sum(isinstance(x.get("moved"), dict) for x in turns(tmp_path / "with")) > 8 and [w for w, _ in asked].count("back") == 2
    assert all(json.loads(a["calls"][-1]["text"]) and a["args"][-1] in tell.CELLS and a["do"].__name__ in ("put", "move") for a in moves)
    strip = lambda d: [{k: v for k, v in x.items() if k != "calls"} for x in turns(d)]
    assert strip(tmp_path / "with") == strip(tmp_path / "without")


@pytest.mark.parametrize("game", ["connect5", "meeting"])
def test_the_door_says_no(tmp_path, game):
    """The game is stopped, its last turn is in the log with what was said, and no cube has moved."""
    import contextlib

    table, n = TextTable(), []

    @contextlib.contextmanager
    def door(what, **about):
        if what == "move" and len(n) == 2:
            raise TableStopped("somebody pressed stop")
        n.append(1) if what == "move" else None
        yield
    said = []
    assert run(Settings(game=game), str(tmp_path), table, said.append, door=door) == [] and "somebody pressed stop" in said[-1]
    log = read(games(str(tmp_path))[0])
    assert log[-1]["status"] == "stopped" and sum(p in tell.CELLS for p in table.where().values()) == 2
    last = [x for x in log if x["kind"] == "turn" and x.get("moved") == {"stopped": "somebody pressed stop"}]
    assert len(last) == 1 and last[0]["calls"][0]["text"] and last[0]["outcome"] == PLACED


def test_arms_like_the_real_ones_need_the_panel(tmp_path, r):
    class Arms(TextTable):
        links = {}
    with pytest.raises(SystemExit, match="only through the panel"):
        run(Settings(team="outside"), str(tmp_path), Arms(), lambda *_: None, receiver=r)
    from fourarms.play import makers

    with pytest.raises(SystemExit, match="only the panel"):                       # what ./edwin play does first
        makers(Settings(team="outside"))
    assert Stop


# ---------------------------------------------------------------------- the page for the player
README = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "README.md")
page_here = pytest.mark.skipif(not os.path.exists(README), reason="the package alone, without its page")


@page_here
def test_the_two_turns_on_the_page_are_what_is_sent():
    page, table = open(README, encoding="utf-8").read(), Flat()
    s, at = Settings(game="connect5", table="pictures", view="nearest"), lambda row, column: tell.cell(3, row, column)
    for seat, where in ((3, at(2, 2)), (2, at(2, 5)), (4, at(1, 3)), (1, at(4, 4))):
        table.put(seat, where)
    past = [(at(4, 4), TAKEN), (at(2, 2), PLACED)]
    t = tell.turn(s, 3, 0, past, table.where(), {}, table.picture(3))
    assert t.system in page and t.text in page
    words = tell.turn(replace(s, see="words"), 3, 0, past, table.where(), {}).text
    assert re.search(r"The board now.*?(?=\n\n)", words, re.S)[0] in page
    s = Settings(game="meeting", table="pictures", seed=7)
    heart = next(p for p in tell.PLATES if tell.plate_name(s, 2, p) == "heart")
    t = tell.turn(s, 2, 0, [(heart, PLACED)], table.where(), {}, table.picture(2))
    assert t.system in page and t.text in page


@page_here
def test_the_messages_on_the_page_are_the_real_ones(tmp_path, r):
    page, shown, n = open(README, encoding="utf-8").read(), [], 0
    page = page[page.index("The four messages"):]
    page = page[:page.index("</details>")]
    while (n := page.find("{", n)) >= 0:
        x, length = json.JSONDecoder().raw_decode(page[n:])
        shown.append(x)
        n += length
    hello, join, joined, ask, turn, nothing, over, answer, taken, refused = shown
    me, kinds = Caller(r), lambda x: {k: type(v) for k, v in x.items()}
    t, got, _ = go(r, tmp_path / "run", Flat(), view="nearest", tries=2)
    while (real := me("/")[1])["game"] is None:
        time.sleep(0.02)
    assert kinds(real) == kinds(hello) and (real["game"], real["answer"], real["ticket"]) == (hello["game"], hello["answer"], True)
    assert me("/join", join) == (200, joined)
    x = me.turn(2)
    assert kinds(x) == kinds(turn) and x["answer"] == turn["answer"] and x["before"] == turn["before"] and re.fullmatch(r"\d+-2-1", x["turn"])
    assert me("/next", ask) == (200, nothing)
    assert me("/answer", dict(answer, turn=x["turn"])) == (200, refused)
    assert me("/answer", dict(answer, turn=me.turn(2)["turn"], text=first(x))) == (200, taken)
    assert me("/answer", dict(answer, turn=me.turn(4)["turn"], text=first(x))) == (200, taken)
    ended(t, got)
    real = me("/next", {"seat": 2})[1]
    assert kinds(real) == kinds(over) and [kinds(g) for g in real["over"]] == [kinds(g) for g in over["over"]]
