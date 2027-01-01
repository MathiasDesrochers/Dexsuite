"""The calls to LLMs, on a stand-in server on this computer that behaves badly on purpose. Nothing here goes out, nothing costs anything."""

import base64
import json
import os
import time
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from fourarms import llm, views
from fourarms.log import games, read
from fourarms.play import Stop, run
from fourarms.rules import INVALID
from fourarms.settings import Settings
from fourarms.standin import Standin
from fourarms.tests.flat import Flat

SECRET = "sk-stand-in-0123456789abcdef-never-write-me"


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(llm, "PAUSE", 0.01)
    monkeypatch.setenv("STANDIN_KEY", SECRET)


@pytest.fixture
def server():
    with Standin(slow=0.4) as s:
        yield s


def ini(tmp_path, server, kind="openai", price="free", see="picture", more="") -> str:
    names = ("good", "wrong", "cut", "empty", "chatty", "refuses", "slow", "busy", "broken", "html", "hangs up", "down", "no key", "mixed")
    path = tmp_path / "models.ini"
    path.write_text("\n".join(f"[{n}]\nserver = {kind}\naddress = {server.address}\nname = {n}\nkey = STANDIN_KEY\nprice = {price}\nsee = {see}\n{more}\n" for n in names))
    return str(path)


def play(tmp_path, server, team, kind="openai", table=None, price="free", see="picture", more="", **set_):
    said = []
    out = str(tmp_path / "out")
    s = Settings(**{"game": "connect5", "table": "text", "team": team, "models": ini(tmp_path, server, kind, price, see, more), **set_})
    if table is not None:
        s.see = set_.get("see", "picture")
    done = run(s, out, table=table, say=said.append)
    logs = [read(p) for p in games(out)]
    for at, _, files in os.walk(out):                         # after every run here: the key is in no file and in nothing said
        for f in files:
            assert SECRET.encode() not in open(os.path.join(at, f), "rb").read()
    assert SECRET not in "\n".join(said)
    return done, logs, said


def sent(kind, body):
    """(the system words, the turn's words, its picture as bytes or None) of a request, in either server's shape."""
    system = body["system"] if kind == "anthropic" else body["messages"][0]["content"]
    turn = body["messages"][0 if kind == "anthropic" else 1]["content"]
    if isinstance(turn, str):
        return system, turn, None
    assert [p["type"] for p in turn] == ["image" if kind == "anthropic" else "image_url", "text"]
    data = turn[0]["source"]["data"] if kind == "anthropic" else turn[0]["image_url"]["url"].split(",", 1)[1]
    return system, turn[1]["text"], base64.b64decode(data)


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
@pytest.mark.parametrize("game,view,see", [("connect5", "whole", "picture"), ("connect5", "nearest", "picture"), ("connect5", "random", "words"), ("connect5", "blind", "picture"),
                                           ("meeting", "whole", "picture"), ("meeting", "whole", "words"), ("meeting", "blind", "picture")])
def test_what_is_sent_is_what_the_view_shows(tmp_path, server, kind, game, view, see):
    table = Flat()
    _, (log,), _ = play(tmp_path, server, "good", kind, table, game=game, view=view, see=see)
    system = {x["seat"]: x["system"] for x in log if x["kind"] == "seat"}
    turns = [x for x in log if x["kind"] == "turn"]
    assert len(server.asked) == len(turns)
    asked = [(sent(kind, body), head, path, body) for path, head, body in server.asked]
    for t in turns:                                           # Meeting point's four come in any order
        shown = None
        if "picture" in t:
            shown = open(os.path.join(str(tmp_path), "out", t["picture"]["file"]), "rb").read()
        assert (shown is not None) == (see == "picture" and view != "blind")
        i = next(i for i, a in enumerate(asked) if a[0] == (system[t["seat"]], t["text"], shown))
        _, head, path, body = asked.pop(i)
        head = {k.lower(): v for k, v in head.items()}
        assert body["max_tokens"] == 4000 and body["model"] == "good"
        if kind == "anthropic":
            assert path == "/v1/messages" and head["x-api-key"] == SECRET and head["anthropic-version"] and "authorization" not in head
        else:
            assert path == "/v1/chat/completions" and head["authorization"] == f"Bearer {SECRET}"
        assert t["calls"][0]["model"] == "good" and t["calls"][0]["tokens_in"] > 0
    assert not asked


def test_the_picture_sent_is_the_covered_one(tmp_path, server):
    """Drawn again from the log's own list of cubes: the same picture to the last pixel, never the camera's own."""
    table = Flat()
    _, (log,), _ = play(tmp_path, server, "good", table=table, view="nearest", keep="all")
    again = Flat()
    got = [sent("openai", b)[2] for _, _, b in server.asked]
    for x, bytes_ in zip([x for x in log if x["kind"] == "turn"], got):
        seat = x["seat"]
        image = np.asarray(Image.open(BytesIO(bytes_)))
        p = again.picture(seat)
        assert (image == views.dress(p, seat, views.shown(seat, "nearest", 0, 0), "connect5", "own", True)).all()
        assert (image != p.image).any()
        if isinstance(x.get("moved"), dict):
            again.put(seat, x["choice"])


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
@pytest.mark.parametrize("bad,why", [("cut", "too long"), ("empty", "empty"), ("chatty", "no line of JSON"), ("refuses", None)])
def test_a_bad_answer_costs_the_turn(tmp_path, server, kind, bad, why):
    (o,), (log,), _ = play(tmp_path, server, bad, kind, tries=6)
    turns = [x for x in log if x["kind"] == "turn"]
    assert o["status"] == "finished" and not o["success"] and o["tries"] == 6 and o["invalid"] == 6 and o["cubes"] == 0
    assert all(len(t["calls"]) == 2 and t["choice"] is None and t["outcome"] == INVALID for t in turns)            # asked once again, then the turn is lost
    if why:
        assert why in turns[0]["calls"][0]["refused"]
    if bad == "refuses":
        assert turns[0]["calls"][0]["end"] == "refusal"
    for _, _, b in server.asked:                              # no empty message: some servers turn those down
        assert all(m["content"] for m in b["messages"])


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
def test_asked_again_it_sees_what_it_said(tmp_path, server, kind):
    (o,), (log,), _ = play(tmp_path, server, "wrong", kind, tries=4)
    t = next(x for x in log if x["kind"] == "turn")
    assert o["invalid"] == 0 and len(t["calls"]) == 2 and "from 1 to 5" in t["calls"][0]["refused"]
    second = server.asked[1][2]["messages"][-2:]
    assert second[0]["role"] == "assistant" and json.loads(second[0]["content"])["row"] == 6 and "That can't be used" in second[1]["content"]


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
@pytest.mark.parametrize("bad", ["busy", "broken", "html", "hangs up"])
def test_a_server_that_stumbles_is_asked_again(tmp_path, server, kind, bad):
    (o,), (log,), _ = play(tmp_path, server, bad, kind, tries=5)
    turns = [x for x in log if x["kind"] == "turn"]
    assert o["status"] == "finished" and o["invalid"] == 0
    assert all(len(t["calls"][0]["tries"]) == 2 for t in turns), turns[0]["calls"]


def test_a_server_that_stays_down_stops_the_game_not_the_team(tmp_path, server):
    done, logs, said = play(tmp_path, server, "down", games=9, patience=3)
    assert [o["status"] for o in done] == ["stopped"] * 3 and "three games in a row" in said[-2]                       # not nine
    assert done[0]["error"] == "busy" and "tried 3 times" in done[0]["reason"] and server.count["down"] == 9
    assert logs[0][-1]["kind"] == "outcome" and logs[0][-1]["status"] == "stopped"


def test_too_slow_and_nobody_there(tmp_path, server):
    (o,), _, _ = play(tmp_path, server, "slow", patience=2, wait=0.1)
    assert o["status"] == "stopped" and o["error"] == "timeout" and "0.1 seconds" in o["reason"]
    server.shutdown()
    server.server_close()
    (o,), _, _ = play(tmp_path, server, "good", patience=2)
    assert o["status"] == "stopped" and "no server at" in o["reason"]


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
def test_a_wrong_key_stops_the_run_at_once_and_isnt_repeated(tmp_path, server, kind):
    done, logs, said = play(tmp_path, server, "no key", kind, games=5)                  # the stand-in says the key back: play() looks for it
    assert done == [] and len(logs) == 1 and server.count["no key"] == 1 and "401" in said[0] and "[key]" in said[0]


def test_the_money_limit_stops_the_run_before_the_call(tmp_path, server):
    """$1000 a million in, $1000 out, at most 100 tokens out: a call here is about 45 cents, never above 90."""
    done, logs, said = play(tmp_path, server, "good", price="1000 1000", more="limit = 100", budget=5.0, games=50)
    spent = sum(c["usd"] for log in logs for t in log if t["kind"] == "turn" for c in t["calls"])
    assert 3.5 < spent <= 5.0 and "the limit is $5" in said[-2] and f"${spent:.4f} spent of $5" in said[-1]
    assert len(done) < 50 and logs[-1][-1]["error"] == "budget"


def test_money_is_counted_when_a_paid_call_gives_nothing(tmp_path, server):
    done, _, said = play(tmp_path, server, "html", price="1000 1000", more="limit = 100", budget=2.0, games=5)
    assert "the limit is $2" in said[-2] and server.count["html"] <= 4


def test_a_price_needs_a_budget_and_a_key_that_is_there(tmp_path, server, monkeypatch):
    with pytest.raises(SystemExit, match="--budget"):
        play(tmp_path, server, "good", price="1 2")
    monkeypatch.delenv("STANDIN_KEY")
    with pytest.raises(SystemExit, match="STANDIN_KEY is empty"):
        play(tmp_path, server, "good")


def test_a_key_in_the_file_is_turned_down_and_not_shown(tmp_path):
    path = tmp_path / "m.ini"
    for line in (f"key = {SECRET}", "address = http://me:hunter2@localhost/v1"):
        path.write_text("[x]\nserver = openai\naddress = http://localhost:1/v1\nname = x\nprice = free\n".replace("address = http://localhost:1/v1\n", "" if "address" in line else "address = http://localhost:1/v1\n") + line)
        with pytest.raises(SystemExit) as e:
            llm.models(str(path))
        assert SECRET not in str(e.value) and "hunter2" not in str(e.value)


def test_meeting_point_asks_the_four_at_once(tmp_path, server):
    start = time.time()
    (o,), (log,), _ = play(tmp_path, server, "slow", game="meeting", rounds=2)
    assert time.time() - start < 2.4 and server.count["slow"] in (4, 8)                 # one after another: 0.4 s each, 1.6 a round
    first = [x for x in log if x["kind"] == "turn"][:4]
    assert {t["own_turn"] for t in first} == {1}


def test_a_model_without_eyes_gets_words_beside_one_that_sees(tmp_path, server):
    path = ini(tmp_path, server)
    text = open(path).read().replace("name = busy\nkey = STANDIN_KEY\nprice = free\nsee = picture", "name = good\nkey = STANDIN_KEY\nprice = free\nsee = words")
    open(path, "w").write(text)
    s = Settings(team="good,busy,good,busy", models=path, table="pictures", tries=4)
    run(s, str(tmp_path / "out"), table=Flat(), say=lambda *_: None)
    pics = [sent("openai", b)[2] is not None for _, _, b in server.asked]
    assert pics == [True, False, True, False]
    log = read(games(str(tmp_path / "out"))[0])
    assert [x["see"] for x in log if x["kind"] == "seat"] == ["picture", "words", "picture", "words"]
    assert "You see the whole board." in log[2]["system"] and "camera" not in log[2]["system"]


def test_the_demo_question_is_apart(tmp_path, server):
    (o,), (log,), _ = play(tmp_path, server, "good", ask_line="yes", tries=8)
    turns = [x for x in log if x["kind"] == "turn"]
    assert all(t["line"]["cells"] and len(t["line"]["cells"]) == 5 for t in turns)
    asked = [b for _, _, b in server.asked if "Which line of five cells" not in b["messages"][-1]["content"]]
    assert len(asked) == len(turns) and len(server.asked) == 2 * len(turns)
    assert not any("asked apart" in json.dumps(b) or '"line"' in json.dumps(b["messages"]).replace('\\', '') for b in asked)


def test_dry_run_sends_nothing(tmp_path, server, capsys, monkeypatch):
    monkeypatch.delenv("STANDIN_KEY")                         # a dry run needs no key
    s = Settings(team="good", models=ini(tmp_path, server, price="4 20"), table="pictures", games=2, budget=1)
    run(s, str(tmp_path / "out"), table=Flat(), dry=True, say=lambda *_: None)
    said = []
    llm.dry_report(s, str(tmp_path / "out"), said.append)
    assert not server.asked and "Nothing was sent. In 2 games" in said[0] and "10 calls" in said[1] and "10 pictures" in said[1] and "$" in said[2], said


def test_extra_lines_go_into_the_request(tmp_path, server):
    play(tmp_path, server, "good", tries=1, more='temperature = 0\nreasoning_effort = low\nchat_template_kwargs = {"enable_thinking": false}\nlimit_as = max_completion_tokens\nlimit = 77')
    b = server.asked[0][2]
    assert b["temperature"] == 0 and b["reasoning_effort"] == "low" and b["chat_template_kwargs"] == {"enable_thinking": False}
    assert b["max_completion_tokens"] == 77 and "max_tokens" not in b


def test_the_example_file_reads():
    found = llm.models(llm.EXAMPLES)
    assert {"local", "ollama", "haiku", "opus", "openai", "standin"} == set(found)
    assert found["haiku"].extra == {"output_config": {"effort": "low"}} and found["openai"].limit_as == "max_completion_tokens" and found["local"].is_free
    assert Stop
