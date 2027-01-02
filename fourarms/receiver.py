"""Players from outside: a program on any computer that can reach this one asks for its turns, and sends back what its LLM said.

Four messages, JSON over plain HTTP. The player's side always starts them, so nothing has to be opened there. The README has one of each:

    GET  /         who's there?                                 the version, the game that's open, how an answer must look
    POST /join     a name, its seats, pictures or words         the seats it has
    POST /next     a seat                                       its turn: a number, the words, the picture. Or nothing yet, or it's over
    POST /answer   the turn's number, the LLM's whole text      taken, or why not and whether it may try once more

What leaves is what ``tell.py`` wrote for that seat, and nothing else of the table. What comes in is a text: the runner reads it as it reads any LLM's,
and finds a place on the board in it, or no valid answer. A game waits for its player, through a line that's cut and a program that's started again. One
that never comes back stops the game, which is then no loss.

All but the first need a ticket. It's made here, at random, one for each player, and whoever runs the table hands it over. Asking isn't enough to get one:
through a tunnel, everybody who uses the players' computer can knock here.
"""

from __future__ import annotations

import base64
import contextlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import socketserver
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fourarms import __version__, tell
from fourarms.board import CELLS, COLUMNS, PLATES, SEATS, N
from fourarms.llm import png
from fourarms.log import NOT_KNOWN
from fourarms.players import FREE, Player, Reply
from fourarms.settings import Settings

MESSAGES = 1                            # the version of the four messages: it changes with any of them
PORT = 8070
HOLD = 25.0                             # s: how long "my next turn?" stays open before the answer is "nothing yet"
LONGEST = 200_000                       # letters of one LLM's text. A longer one counts as cut off by its limit, as for any LLM
BIGGEST = 4_000_000                     # bytes of one message. A bigger one isn't read
ABOUT = 20_000                          # letters of what a player wants in the log beside its text
DEEP = 20                               # and its brackets in brackets: with hundreds, Python can't write it, nor read the log later
AT_ONCE = 64                            # connections at the same time
SLOW = 15.0                             # s that a message may take to come in
WRONG = 0.5                             # s before somebody with a wrong ticket hears so
GOODBYE = 4.0                           # s: how long a table that closes waits for its players to hear it
LETTERS = "23456789abcdefghjkmnpqrstuvwxyz"        # nothing that looks like something else


def stop(reason: str, why: str):
    from fourarms.play import Stop

    return Stop(reason, why, True)


# ---------------------------------------------------------------------- who and what
@dataclass
class Guest:
    """A player, and the ticket that was made for it. It may be one program or several, here or there: nobody on this side knows."""

    number: int
    ticket: str = field(repr=False)


@dataclass
class Chair:
    """A seat that a player has taken."""

    guest: Guest
    name: str
    see: str
    told: int                           # the last run whose end it heard
    heard: float = field(default_factory=time.monotonic)
    asking: int = 0                     # its messages that wait here for a turn, now


@dataclass
class Question:
    """One turn, put to one player. ``again``: after this one it may try once more."""

    id: str
    seat: int
    s: Settings
    turn: tell.Turn
    message: dict                       # what the player gets
    again: bool
    checked: bool = True                # False: whatever it answers is taken (the demo's question, which changes nothing)
    given: float | None = None          # when the player got it
    reply: Reply | None = None


def form(s: Settings, turn: tell.Turn | None = None) -> dict:
    """How an answer must look: {a name in its JSON: what it may be}."""
    if s.game == "meeting":
        return {"plate": list(turn.options) if turn else sorted(tell.plate_name(s, SEATS[0], p) for p in PLATES)}
    return {"cell": sorted(CELLS)} if s.cells == "shared" else {k: list(range(1, N + 1)) for k in ("row", "column")}


def line_form(s: Settings) -> dict:
    """The same for the demo's question, which line a player is going for."""
    k = [str(i) for i in range(1, N + 1)]
    if s.cells == "shared":
        return {"line": [f"line {x}" for x in (*COLUMNS, *k)] + ["diagonal from A1", "diagonal from E1"]}
    return {"line": [f"{w} {x}" for w in ("row", "column") for x in k] + ["diagonal from near left", "diagonal from near right"]}


def clean(text: str) -> str:
    """Letters that can be written in a file."""
    return text.encode("utf-8", "replace").decode("utf-8")


def a_name(v) -> str:
    """A player's name as the logs get it and, with names=told, the other LLMs: a name, not a message."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w .,:+/()-]", "", clean(v) if isinstance(v, str) else "")).strip()[:40] or "a player from outside"


def levels(text: str) -> int:
    """How many brackets are open at the same time, at most, in a JSON text."""
    now = most = 0
    for c in re.sub(r'"(?:[^"\\]|\\.)*"', "", text):
        now += (c in "[{") - (c in "]}")
        most = max(most, now)
    return most


def said_about(v) -> dict:
    """What a player sends for the log, as something that any program can read later. An answer never fails for it."""
    with contextlib.suppress(ValueError, RecursionError):
        flat = clean(json.dumps(v or {}, ensure_ascii=False))
        if isinstance(v or {}, dict) and len(flat) <= ABOUT and levels(flat) <= DEEP:
            return json.loads(flat, parse_constant=lambda _: None)
    return {"dropped": f"it sent something for the log that isn't an object of at most {ABOUT:,} letters and {DEEP} brackets deep"}


# ---------------------------------------------------------------------- the receiver
class Receiver:
    """``with Receiver() as r``: it listens, on this computer only unless ``listen`` is another address of it. ``port`` 0: any free one."""

    def __init__(self, port: int = 0, listen: str = "127.0.0.1"):
        self.cond = threading.Condition()
        self.guests: list[Guest] = []
        self.chairs: dict[int, Chair] = {}
        self.open: dict[str, Question] = {}
        self.past: OrderedDict[str, str] = OrderedDict()               # {a turn's number: what became of it}
        self.now: dict | None = None                                   # the game that's open, as anybody may know it
        self.ends: list[list[dict]] = []                               # how the games of each run ended
        self.games = self.made = 0
        self.stopped, self.closing = "", False
        try:
            at = ipaddress.ip_address(listen)
        except ValueError:
            raise SystemExit(f"--listen is an address of this computer, like 127.0.0.1, not {listen}") from None
        if at.is_global or at.is_unspecified or at.is_multicast:
            raise SystemExit(f"Players don't come in at {listen}: the whole internet could knock there. Use a tunnel, the README says how")
        try:
            self.server = _Server((listen, port), _Handler)
        except OSError as e:
            raise SystemExit(f"Players can't come in at {listen}:{port} ({e.strerror or e}). Is another table open there? --port takes another one") from None
        self.server.receiver = self
        self.listen, self.port = self.server.server_address[:2]

    def __enter__(self) -> "Receiver":
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True, name="receiver").start()
        return self

    def __exit__(self, *_):
        """Those who are there hear how it ended, and that the table closes. Then nobody can come in any more."""
        with self.cond:
            self.closing = True
            self.cond.notify_all()
            self.cond.wait_for(lambda: all(c.told == len(self.ends) and not c.asking for c in self.chairs.values()), GOODBYE)
        time.sleep(0.3)                                                # their last word is on its way
        self.server.shutdown()
        self.server.server_close()

    @property
    def address(self) -> str:
        return f"http://{self.listen}:{self.port}"

    # -------------------------------------------------------------- who may come in
    def invite(self) -> Guest:
        """A new player's ticket."""
        with self.cond:
            self.made += 1
            g = Guest(self.made, "-".join("".join(secrets.choice(LETTERS) for _ in range(5)) for _ in range(4)))
            self.guests.append(g)
            return g

    def dismiss(self, number: int) -> None:
        """Its ticket is worth nothing any more, and its seats are free."""
        with self.cond:
            self.guests = [g for g in self.guests if g.number != number]
            self.chairs = {k: c for k, c in self.chairs.items() if c.guest.number != number}
            self.cond.notify_all()

    def who(self, ticket: str) -> Guest | None:
        found = None
        for g in list(self.guests):                                    # all of them, always: how long it takes says nothing
            if hmac.compare_digest(g.ticket.encode(), ticket.strip().lower().encode("utf-8", "replace")):
                found = g
        return found

    def players(self) -> list[dict]:
        """Who has a ticket, what each does and since when it's silent. For people on this side."""
        with self.cond:
            now, out = time.monotonic(), []
            for g in self.guests:
                mine = {k: self.chairs[k] for k in SEATS if k in self.chairs and self.chairs[k].guest is g}
                heard = max((now if c.asking else c.heard for c in mine.values()), default=None)
                out.append({"number": g.number, "seats": list(mine), "names": {k: c.name for k, c in mine.items()}, "see": {k: c.see for k, c in mine.items()},
                            "thinks": {q.seat: round(now - q.given) for q in self.open.values() if q.given and q.seat in mine},
                            "silent": None if heard is None else round(now - heard)})
            return out

    # -------------------------------------------------------------- what the runner says
    def opens(self, s: Settings, seats: list[int], say=print) -> None:
        """A game is about to begin: it waits until each of these seats has a player. Nothing is at stake yet, so it waits as long as it takes."""
        with self.cond:
            self.now, said = {"game": s.game, "answer": form(s)}, False
            while left := [k for k in seats if k not in self.chairs]:
                if not said:
                    say(f"Waiting for a player for {'seat' if len(left) == 1 else 'seats'} {', '.join(map(str, left))}, at {self.address}")
                    said = True
                if self.stopped:
                    raise stop(self.stopped, "stopped")
                self.cond.wait(0.5)
            self.games += 1                                            # in every turn's number, so that an answer never counts for another game

    def over(self, ends: list[dict]) -> None:
        """The run has ended, its games like this."""
        with self.cond:
            self.now = None
            self.ends.append([{"status": e["status"]} if e["status"] != "finished" else {"status": "finished", "won": e["success"], **{k: e[k] for k in ("tries", "rounds") if k in e}}
                              for e in ends])
            self.cond.notify_all()

    def stop(self, reason: str) -> None:
        """Whoever is asked isn't any more, and the game is stopped. ``go_on`` before the next one."""
        with self.cond:
            self.stopped = reason
            self.cond.notify_all()

    def go_on(self) -> None:
        with self.cond:
            self.stopped = ""

    def ask(self, q: Question, patience: float) -> Reply:
        """Puts a turn to its player and waits for the answer. None in ``patience`` seconds: the game is stopped, not lost."""
        end = time.monotonic() + patience
        with self.cond:
            self.open[q.id] = q
            self.cond.notify_all()
            try:
                while q.reply is None:
                    if self.stopped:
                        raise stop(self.stopped, "stopped")
                    if time.monotonic() > end:
                        raise stop(f"seat {q.seat}'s player {'got its turn and' if q.given else 'never came for its turn and'} didn't answer in {patience:g} seconds", "timeout")
                    self.cond.wait(0.5)
                return q.reply
            finally:
                self.open.pop(q.id, None)
                self.past[q.id] = "this turn has its answer already" if q.reply else "too late, this turn is over"
                while len(self.past) > 2000:
                    self.past.popitem(last=False)

    # -------------------------------------------------------------- the four messages: (the HTTP code, what goes back)
    def hello(self, ticket: str) -> tuple[int, dict]:
        out = {"fourarms": __version__, "messages": MESSAGES, **(self.now or {"game": None, "answer": None})}
        return 200, out | ({"ticket": self.who(ticket) is not None} if ticket else {})

    def join(self, guest: Guest, body: dict) -> tuple[int, dict]:
        want, see = body.get("seats", "any"), body.get("see", "picture")
        if see not in ("picture", "words"):
            return 400, {"why": "see is picture or words"}
        if want != "any" and not (isinstance(want, list) and want and all(isinstance(k, int) and k in SEATS for k in want)):
            return 400, {"why": f'seats is "any", or some of {list(SEATS)}'}
        with self.cond:
            others = [k for k, c in self.chairs.items() if c.guest is not guest]
            want = [k for k in SEATS if (k not in others if want == "any" else k in want)]
            if gone := [k for k in want if k in others]:
                return 409, {"why": f"{'seat' if len(gone) == 1 else 'seats'} {', '.join(map(str, gone))}: another player sits there"}
            if not want:
                return 409, {"why": "no seat is free"}
            for k in want:
                was = self.chairs.get(k)
                self.chairs[k] = Chair(guest, a_name(body.get("name")), see, was.told if was else len(self.ends), asking=was.asking if was else 0)
            self.cond.notify_all()
        return 200, {"seats": want, "see": see}

    def next(self, guest: Guest, body: dict, gone=lambda: False) -> tuple[int, dict] | None:
        """``gone``: has the one who asks hung up? Then nobody is there to answer."""
        seat, end = body.get("seat"), time.monotonic() + HOLD
        mine = lambda: c if isinstance(seat, int) and (c := self.chairs.get(seat)) and c.guest is guest else None
        with self.cond:
            if not mine():
                return 403, {"why": "this seat isn't yours. Join first"}
            mine().asking += 1
            try:
                while True:
                    if not (c := mine()):
                        return 403, {"why": "this seat isn't yours any more"}
                    if gone():
                        return None
                    c.heard = time.monotonic()
                    if q := next((q for q in self.open.values() if q.seat == seat and q.reply is None), None):
                        q.given = q.given or time.monotonic()
                        return 200, q.message
                    if c.told < len(self.ends) or self.closing:
                        ended = self.ends[-1] if c.told < len(self.ends) else None
                        c.told = len(self.ends)
                        return 200, {"turn": None, "over": ended, "closed": self.closing}
                    if c.heard > end:
                        return 200, {"turn": None, "why": "nothing yet"}
                    self.cond.wait(max(0.01, min(1.0, end - c.heard)))
            finally:
                if c := mine():
                    c.asking -= 1
                self.cond.notify_all()

    def answer(self, guest: Guest, body: dict) -> tuple[int, dict]:
        from fourarms.play import understood

        no = lambda code, why, again: (code, {"taken": False, "why": why, "again": again})
        number, text, about = body.get("turn"), body.get("text"), said_about(body.get("log"))
        if not isinstance(number, str) or not isinstance(text, str):
            return no(400, 'an answer has "turn", the turn\'s number as it came, and "text", all that the LLM said', True)
        with self.cond:
            seat = int(m[1]) if (m := re.fullmatch(r"\d{1,8}-([1-4])-[a-z\d-]{1,20}", number)) else None
            c = self.chairs.get(seat)
            if seat and (c is None or c.guest is not guest):
                return no(403, f"seat {seat} isn't yours", False)
            if c:
                c.heard = time.monotonic()
            q = self.open.get(number)
            if q is None or q.reply is not None:
                return no(409, "this turn has its answer already" if q else self.past.get(number, "nobody asked for this"), False)
            reply = Reply(clean(text[:LONGEST]), len(text) > LONGEST or about.get("cut") is True,
                          {"turn": number, "seconds": round(time.monotonic() - (q.given or time.monotonic()), 2), "from": "outside", "says": about})
            why = understood(q.s, q.turn, reply.text, reply.cut)[1] if q.checked else None                 # the runner is about to read it in the same way
            q.reply = reply
            self.cond.notify_all()
        return (200, {"taken": True} | ({"log": about["dropped"]} if "dropped" in about else {})) if why is None else no(200, why, q.again)


# ---------------------------------------------------------------------- HTTP
class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"                              # on Windows that would let two programs listen at the same place
    request_queue_size = 32
    receiver: Receiver

    def __init__(self, *a):
        self.room = threading.BoundedSemaphore(AT_ONCE)
        super().__init__(*a)

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)                       # HTTPServer's own asks the network what this computer is called: it can take seconds
        self.server_name, self.server_port = self.server_address[:2]

    def process_request(self, request, client_address):
        if not self.room.acquire(blocking=False):
            return self.shutdown_request(request)
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.room.release()

    def handle_error(self, *_):
        """Somebody hung up in the middle. Nothing of it is written anywhere."""


class _Handler(BaseHTTPRequestHandler):
    protocol_version, server_version, sys_version, timeout = "HTTP/1.1", "fourarms", "", SLOW

    def log_message(self, *_):
        pass

    def out(self, code: int, what: dict) -> None:
        data = json.dumps(what).encode()
        self.close_connection = True
        self.connection.settimeout(60)                                 # a picture on a slow line
        self.send_response(code)
        for k, v in (("Content-Type", "application/json"), ("Content-Length", str(len(data))), ("Cache-Control", "no-store"), ("Connection", "close")):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def send_error(self, code, *_, **__):                              # what isn't HTTP as it should be
        self.out(code, {"why": "this isn't one of the four messages"})

    def body(self) -> bytes | None:
        """The message, or None if it's too big: then it's read to nowhere, so that whoever sent it hears why."""
        n = int(v) if (v := self.headers.get("Content-Length", "")).isascii() and v.isdigit() and len(v) < 12 else 0
        got, left, end = [], n, time.monotonic() + SLOW
        while left and time.monotonic() < end and (part := self.rfile.read1(min(left, 65536))):
            left -= len(part)
            if n <= BIGGEST:
                got.append(part)
        return b"".join(got) if n <= BIGGEST else None

    def gone(self) -> bool:
        self.connection.settimeout(0)
        try:
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except BlockingIOError:
            return False
        except OSError:
            return True
        finally:
            self.connection.settimeout(SLOW)

    @property
    def ticket(self) -> str:
        return (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()[:200]

    def do_GET(self):
        self.out(*self.server.receiver.hello(self.ticket)) if self.path == "/" else self.out(404, {"why": "nothing here"})

    def do_POST(self):
        r, raw = self.server.receiver, self.body()
        if self.path not in ("/join", "/next", "/answer"):
            return self.out(404, {"why": "nothing here"})
        if (guest := r.who(self.ticket)) is None:
            time.sleep(WRONG)
            return self.out(401, {"why": "this ticket isn't known here"})
        if raw is None:
            return self.out(413, {"why": f"a message has at most {BIGGEST:,} bytes", "taken": False, "again": True})
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError
        except (ValueError, RecursionError):
            return self.out(400, {"why": "this isn't a JSON object", "taken": False, "again": True})
        got = r.join(guest, body) if self.path == "/join" else r.answer(guest, body) if self.path == "/answer" else r.next(guest, body, self.gone)
        if got:
            self.out(*got)


# ---------------------------------------------------------------------- the player that the runner knows
class Outside(Player):
    """A seat whose player is a program somewhere else. To the runner it's one more LLM."""

    free = False

    def __init__(self, seat: int, rng, receiver: Receiver, s: Settings):
        super().__init__(seat, rng)
        c = receiver.chairs.get(seat)
        self.receiver, self.s = receiver, s
        self.called, self.sees = (c.name, c.see) if c else (a_name(None), "picture")
        self.sum = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "usd": 0.0}

    @property
    def patience(self) -> float:
        return self.s.wait * max(1, self.s.patience)

    def about(self) -> dict:
        return {"name": self.called, "revision": NOT_KNOWN, "runtime": "a program outside, through the receiver. What happens in it isn't known; what it says about itself is with each answer",
                "limits": {"seconds": self.patience, "letters": LONGEST, "asked_again": self.s.ask_again}, "price": NOT_KNOWN, "sees": self.sees}

    def spent(self) -> dict:
        return dict(self.sum)

    def put(self, turn: tell.Turn, before, mark: str, how: dict, again: bool, checked: bool = True) -> Reply:
        if turn.image is not None:
            turn.png = turn.png or png(turn.image)
        number = f"{self.receiver.games}-{self.seat}-{turn.number}{mark}"
        message = {"turn": number, "game": self.s.game, "seat": self.seat, "number": turn.number, "system": turn.system, "text": turn.text,
                   "picture": base64.b64encode(turn.png).decode() if turn.png else None, "answer": how, "before": [list(x) for x in before]}
        r = self.receiver.ask(Question(number, self.seat, self.s, turn, message, again, checked), self.patience)
        self.sum["calls"] += 1
        for k in ("tokens_in", "tokens_out"):
            v = r.info["says"].get(k)
            self.sum[k] += v if isinstance(v, int) and not isinstance(v, bool) and 0 < v < 10 ** 9 else 0
        return r

    def say(self, turn: tell.Turn, before=()) -> Reply:
        return self.put(turn, before, f"-again{len(before)}" if before else "", form(self.s, turn), len(before) < self.s.ask_again)

    def which_line(self, turn: tell.Turn, calls, question: str) -> tuple[str, dict]:
        r = self.put(turn, [(calls[-1]["text"], question)], "-line", line_form(self.s), False, checked=False)
        return r.text, r.info


class NotAsked(FREE["follower"]):
    """A dry run asks nobody: a follower answers in the player's place."""

    called, dry = "a player from outside", True

    def __init__(self, seat: int, rng, *_):
        super().__init__(seat, rng)


# ---------------------------------------------------------------------- the ticket, for a player on this same computer
def ticket_file(port: int) -> str:
    """Where a player on this computer finds its ticket by itself. In nobody's repo, in no run's folder, and only its owner can read it."""
    return os.path.join(os.path.expanduser("~"), ".fourarms", f"ticket-{port}")


@contextlib.contextmanager
def kept_ticket(r: Receiver):
    """A new player's ticket, in that file for as long as the table is open."""
    path, g = ticket_file(r.port), r.invite()
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    with contextlib.suppress(OSError):
        os.remove(path)
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        f.write(g.ticket + "\n")
    try:
        yield path
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


__all__ = ["Outside", "Receiver", "kept_ticket", "ticket_file"]
