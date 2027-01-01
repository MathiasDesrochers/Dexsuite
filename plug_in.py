#!/usr/bin/env python3
"""Your LLMs at the table of four arms. This one file, on your computer: Python 3.8 or newer, nothing to install.

    1. Fill in think(), just below: it gets the words and the picture of one turn, and gives back your LLM's text.
       As it is, it answers at random, so you can try everything else first.
    2. python plug_in.py --check     Is the table there? Is your ticket good? Can think()'s answer be used?
    3. python plug_in.py             It plays, game after game, until the table closes or you press Ctrl+C.

Your ticket comes from whoever runs the table. Put it in the environment variable FOURARMS_TICKET, or type it when
you're asked. Don't write it in this file.
"""

import argparse
import base64
import getpass
import http.client
import json
import os
import random
import re
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request

TABLE = "http://127.0.0.1:8070"      # where the table is, seen from this computer
SEATS = "any"                        # every free seat. Or some, like [2, 3]: another copy of this file plays the others
NAME = "my LLM"                      # what the numbers call it. Or one a seat: {2: "small", 4: "big", 3: "small", 1: "big"}
SEE = "picture"                      # or "words": the same view, written, for an LLM without eyes
AT_ONCE = True                       # Meeting point asks for four answers at the same time. False: think() gets one by one

SERVER = "http://127.0.0.1:8000/v1"  # only for ask_a_server(): vLLM, llama.cpp, Ollama, LM Studio, OpenAI...
MODEL = "my-model"
KEY = ""                             # the NAME of the environment variable that holds its key, if it needs one


def think(turn):
    """YOURS. One turn in, your LLM's whole text out. The last {...} in it is the answer.

    turn["system"]    the rules of the game, the same at every turn
    turn["text"]      this turn: what it did before, what it sees now
    turn["picture"]   what it sees: a PNG, as bytes. None if it gets words, or sees nothing
    turn["answer"]    what it may say: {"row": [1, 2, 3, 4, 5], "column": [1, 2, 3, 4, 5]}, or {"plate": ["star", ...]}
    turn["before"]    [], or if its answer couldn't be used: [[what it said, what it's told now]]
    turn["seat"]      2, 4, 3 or 1. For your program: no words say it
    turn["number"]    1 is this seat's first turn of a new game

    To keep something in the log: return text, {"model": "...", "tokens_in": 812, "tokens_out": 40, "more": "..."}
    """
    return at_random(turn)
    # return ask_a_server(turn)


def at_random(turn):
    return json.dumps({k: random.choice(v) for k, v in turn["answer"].items()})


def ask_a_server(turn):
    """A server that speaks like OpenAI's."""
    words = turn["text"]
    if turn["picture"]:
        url = "data:image/png;base64," + base64.b64encode(turn["picture"]).decode()
        words = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": words}]
    messages = [{"role": "system", "content": turn["system"]}, {"role": "user", "content": words}]
    for said, told in turn["before"]:
        messages.append({"role": "assistant", "content": said.strip() or "(no answer)"})
        messages.append({"role": "user", "content": told})
    head = {"Authorization": "Bearer " + os.environ[KEY]} if KEY else {}
    body = {"model": MODEL, "messages": messages, "max_tokens": 4000}
    code, got = web(SERVER + "/chat/completions", body, head, 600)
    if code != 200:
        raise RuntimeError("your LLM's server said %s: %s" % (code, json.dumps(got)[:300]))
    one, use = got["choices"][0], got.get("usage") or {}
    return one["message"].get("content") or "", {
        "model": got.get("model"), "tokens_in": use.get("prompt_tokens"), "tokens_out": use.get("completion_tokens"),
        "cut": one.get("finish_reason") == "length"}         # True: max_tokens stopped it, so it's no answer


# ---------------------------------------------------------------- nothing to change from here on
TICKET = ""
one_by_one = threading.Lock()


class No(Exception):
    """The table says no, and asking again won't help."""


def web(url, body=None, head=(), wait=60):
    """One request: (its code, the JSON that came back). No proxy for the table, nor for this computer."""
    ask = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), dict(head))
    ask.add_header("Content-Type", "application/json")
    near = url.startswith((TABLE, "http://127.0.0.1", "http://localhost"))
    way = urllib.request.build_opener(urllib.request.ProxyHandler({})) if near else urllib.request.build_opener()
    try:
        with way.open(ask, timeout=wait) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


def table(path, body):
    """One message to the table. If it can't be reached: again every 2 seconds, as long as it takes. The game waits."""
    cut = False
    while True:
        try:
            code, got = web(TABLE + path, body, {"Authorization": "Bearer " + TICKET})
        except (OSError, http.client.HTTPException, ValueError) as e:
            if not cut:
                say("The table doesn't answer: %s. Trying again until it does" % (getattr(e, "reason", "") or e))
            cut = True
            time.sleep(2)
            continue
        if cut:
            say("The table answers again")
        if code in (401, 403) or (path == "/join" and code != 200):
            raise No(got.get("why"))
        return got


def answer(turn):
    """think()'s text for this turn, and what goes in the log."""
    turn = dict(turn, picture=base64.b64decode(turn["picture"]) if turn["picture"] else None)
    start = time.time()
    if AT_ONCE:
        got = think(turn)
    else:
        with one_by_one:
            got = think(turn)
    text, log = got if isinstance(got, tuple) else (got, {})
    if not isinstance(text, str):
        raise TypeError("think() gave back %r. It must be a text, or (a text, {...})" % (text,))
    return text[:300000], dict(log, seconds=round(time.time() - start, 2))


def sit(seat, tells):
    try:
        play(seat, tells)
    except No as e:
        say("Seat %s: the table says no: %s" % (seat, e))


def play(seat, tells):
    """One seat, turn after turn."""
    while True:
        got = table("/next", {"seat": seat})                 # it stays open until there's a turn, half a minute at most
        if got.get("turn"):
            try:
                text, log = answer(got)
            except Exception:
                traceback.print_exc()
                say("think() failed. The table waits, and the same turn comes again in 5 seconds")
                time.sleep(5)
                continue
            back = table("/answer", {"turn": got["turn"], "text": text, "log": log})
            short = (re.findall(r"\{[^{}]*\}", text) or [text.strip()[-80:] or "nothing"])[-1]
            no = "" if back.get("taken") else ". Not taken: %s" % back.get("why")
            say("Seat %s, turn %s: %s in %s s%s" % (seat, got["number"], short, log["seconds"], no))
        for g in got.get("over") or [] if tells else []:
            if g["status"] != "finished":
                say("A game was stopped. It counts for nothing")
            else:
                how = "%s tries" % g["tries"] if "tries" in g else "%s rounds" % g["rounds"]
                say("The team %s, in %s" % ("WON" if g["won"] else "didn't win", how))
        if got.get("closed"):
            return


def usable(turn, text):
    """The answer in a text, or None. The table reads it in the same way."""
    for m in reversed(re.findall(r"\{[^{}]*\}", text.rsplit("</think>", 1)[-1])):
        try:
            got = json.loads(m)
        except ValueError:
            continue
        if all(got.get(k) in may for k, may in turn["answer"].items()):
            return got
    return None


PRETEND = {
    "turn": "0-2-1", "game": "connect5", "seat": 2, "number": 1, "before": [],
    "system": "This is a test, not a game. There is a board of 5 rows and 5 columns.",
    "text": 'Choose one cell. End with one line of JSON: {"row": a number from 1 to 5, "column": a number from 1 to 5}',
    "answer": {"row": [1, 2, 3, 4, 5], "column": [1, 2, 3, 4, 5]},
    "picture": "iVBORw0KGgoAAAANSUhEUgAAAEAAAABAAQMAAACQp+OdAAAABlBMVEXQ1Njocw8bkFuzAAAAFUlEQVR42mNgGHTgPxCMMnAzBhUAAHqh"
               "f4GokM9QAAAAAElFTkSuQmCC"}                       # an orange square


def check():
    """Is the table there, and is think() good? 0 if both are."""
    good = False
    say("The table, at %s:" % TABLE)
    try:
        code, got = web(TABLE + "/", None, {"Authorization": "Bearer " + TICKET} if TICKET else {}, 10)
        good = bool(got.get("ticket"))
        say("   it's there, version %s. Now open: %s" % (got["fourarms"], got["game"] or "no game"))
        say("   your ticket: %s" % ("good" if good else "not known there" if TICKET else "none. Set FOURARMS_TICKET"))
    except Exception as e:
        say("   it can't be reached: %s" % (getattr(e, "reason", "") or e))
    say("A pretend turn, without the table:")
    try:
        text, log = answer(PRETEND if SEE == "picture" else dict(PRETEND, picture=None))
    except Exception:
        traceback.print_exc()
        say("   think() failed")
        return 1
    found = usable(PRETEND, text)
    say("   think() said, in %s s: %s" % (log["seconds"], text[-600:]))
    say("   that's an answer: %s" % found if found else '   no answer in it. Its last {...} must be like {"row": 2, "column": 4}')
    return 0 if good and found else 1


def my_ticket(ask):
    """From FOURARMS_TICKET, or from the file that a table on this same computer leaves for its player, or from you."""
    kept = os.path.join(os.path.expanduser("~"), ".fourarms", "ticket-" + TABLE.rsplit(":", 1)[-1])
    if os.environ.get("FOURARMS_TICKET"):
        return os.environ["FOURARMS_TICKET"].strip()
    if os.path.exists(kept):
        with open(kept) as f:
            return f.read().strip()
    return getpass.getpass("Your ticket (you won't see it): ").strip() if ask else ""


def say(text):
    print(text + "\n", end="", flush=True)                # in one piece: four seats may talk at the same time


def main():
    global TABLE, SEATS, NAME, SEE, TICKET
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="try the line and think(), and play nothing")
    p.add_argument("--table", default=TABLE, help="where the table is (default: %(default)s)")
    p.add_argument("--seats", help="any, or some with commas, like 2,3")
    p.add_argument("--name", default=NAME)
    p.add_argument("--see", default=SEE, choices=("picture", "words"))
    a = p.parse_args()
    TABLE, NAME, SEE = a.table.rstrip("/"), a.name, a.see
    if a.seats:
        SEATS = "any" if a.seats == "any" else [int(k) for k in a.seats.split(",")]
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")             # whatever letters an LLM writes, they can be shown
    TICKET = my_ticket(ask=not a.check)
    if a.check:
        return check()
    try:
        if isinstance(NAME, dict):
            seats = [k for k in NAME if SEATS == "any" or k in SEATS]
            for k in seats:
                table("/join", {"name": NAME[k], "seats": [k], "see": SEE})
        else:
            seats = table("/join", {"name": NAME, "seats": SEATS, "see": SEE})["seats"]
    except No as e:
        say("The table says no: %s" % e)
        return 1
    say("At the table, in seat %s. Waiting for a turn" % ", ".join(map(str, seats)))
    threads = [threading.Thread(target=sit, args=(k, k == seats[0]), daemon=True) for k in seats]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(0.2)
    except KeyboardInterrupt:
        say("Stopped. The table waits a while: start this again, and the game goes on where it was")
    return 0


if __name__ == "__main__":
    sys.exit(main())
