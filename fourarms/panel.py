"""The control panel: a page for whoever runs the table. Which table, which game, who decides each seat; then start, pause, one move at a time, stop,
reset; who has come in from outside; and all that each LLM got and said.

It's on this computer alone, at a port of its own that no player ever gets, and it takes a key that only its terminal says. The players come in at the
receiver's port, which knows nothing of this one.

One thread does all that touches a table, one thing after the other. The page only asks for things, and "stop" waits for nobody (``door.stop``).
"""

from __future__ import annotations

import contextlib
import gc
import hmac
import json
import os
import queue
import re
import secrets
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from itertools import chain, count

from fourarms import play, screen
from fourarms.door import Door
from fourarms.llm import models
from fourarms.players import FREE
from fourarms.receiver import PORT, Receiver, _Server
from fourarms.settings import CHOICES, HELP, OUTSIDE, Settings
from fourarms.tables import TableStopped, open_table

REAL = "edwin_real.table:RealTable"
NOT_HERE = ("first", "rotate", "jobs", "keep", "models", "prompts", "table")            # settings that the page doesn't ask for
AWAY = 3.0                                                       # s without a sign of the page: nobody watches
ALARM = re.compile(r"\b(ARM|NO|NOT|STILL)\b")                     # what's said of an arm that didn't stop has one of these: the page shows it in red


def real_table() -> str:
    """"" if the code of the real arms can run on this computer, else why not."""
    try:
        import edwin_real.table                                  # noqa: F401
        import kortex_api                                        # noqa: F401
    except ImportError as e:
        return f"not on this computer ({e.name or e} is missing)"
    return ""


def find_models(name: str) -> str:
    """The file with the models: the one that was named, else ``models.ini`` of this folder, else the one beside the real arms' places, where their commands
    have theirs."""
    if name == "models.ini" and not os.path.exists(name) and not real_table():
        from edwin_real import home_folder

        if os.path.exists(there := os.path.join(home_folder(), name)):
            return there
    return name


def every_arm(others: bool) -> list[str]:
    """``./edwin stop``: a program in a terminal may move an arm while no game here has it, as the reset there does. It hears it at once. Then, unless
    ``others`` is all that's wanted, each arm that answers is stopped, whoever moves it. What came of it."""
    from edwin_real import halt
    from edwin_real.__main__ import kept_login

    halt.say()
    said: list[str] = []
    if not others:
        try:
            if (login := kept_login()) is None:
                return ["No arm was asked itself, its login isn't kept here: NOT stopped, if it isn't a program of this computer that moves it"]
            halt.every(login, said.append)
        except (Exception, SystemExit) as e:
            said.append(f"NOT every arm was asked: {e}")
    return said


class Panel:
    def __init__(self, out: str = "runs/panel", models_file: str = "models.ini", players: int = PORT, listen: str = "127.0.0.1", go: bool = False, speed: float = 3.0):
        if not 0.05 <= speed <= 4:
            raise SystemExit(f"--speed is from 1, slow, to 4, not {speed:g}")
        self.out, self.named, self.go, self.speed = os.path.normpath(out), models_file, go, speed              # go, speed: for the real table
        self.key = secrets.token_urlsafe(18)
        self.receiver = Receiver(players, listen)
        self.lock = threading.Lock()                             # for what the page asks, one thing at a time. Stop doesn't take it
        self.phase, self.why = "idle", ""                        # idle, opening, playing, stopped (the table waits for a reset), resetting
        self.by_hand = ""                                        # the arms couldn't put the cubes back: what somebody does, before the next game
        self.told: list[str] = []                                # what the last stop did, arm by arm, until the next game
        self.lines: deque[str] = deque(maxlen=200)
        self.jobs: queue.Queue = queue.Queue()
        self.table, self.door, self.folder, self.s = None, Door(), "", None
        self.seen = 0.0
        self.no_real = real_table()
        self.worker = threading.Thread(target=self._work, daemon=True, name="table")

    def __enter__(self) -> "Panel":
        self.receiver.__enter__()
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop("the panel was closed", here=True)
        self.jobs.put(None)
        self.worker.join(20)
        self.receiver.__exit__()

    @property
    def models(self) -> str:
        return find_models(self.named)                           # looked for each time: it may be written while the page is open

    def say(self, text: str) -> None:
        self.lines.append(time.strftime("%H:%M:%S  ") + str(text))
        print(text, flush=True)

    def watched(self) -> bool:
        return time.monotonic() - self.seen < AWAY

    # -------------------------------------------------------------- the thread of the table
    def _work(self) -> None:
        while (job := self.jobs.get()) is not None:
            try:
                job()
            except BaseException as e:                           # nothing that goes wrong with one run ends the panel
                self.why = str(e) or type(e).__name__
                if not isinstance(e, (SystemExit, TableStopped)):
                    traceback.print_exc()
                    self.why = f"{type(e).__name__}: {e}"
                self.say(self.why)
                self._close()
                self.phase = "idle"
        self._close()

    def _close(self) -> None:
        with contextlib.suppress(Exception):
            self.door.leave()
        table, self.table = self.table, None
        if table is not None:
            try:
                table.close()
            except Exception as e:
                self.say(f"the table didn't close well: {e}")
            if drawn := sys.modules.get("fourarms.drawn"):       # it keeps every renderer until the program ends, closed ones too: 180 MB a game with arms that move
                drawn._ends[:] = [f for f in drawn._ends if getattr(getattr(f, "__self__", None), "_gl_context", f) is not None]
            del table
            gc.collect()

    def _open(self, s: Settings):
        if s.table != REAL:
            return open_table(s.table, game=s.game, plates=s.plates, helped=s.arm1 == "helped")
        from edwin_real import home_folder
        from edwin_real.table import RealTable, Setup

        self.say(f"The real arms, at speed {self.speed:g} of 4. Their places and their login are in {home_folder()}" if self.go else
                 "Pretend arms and cameras, the real table's own code: nothing real")
        return RealTable(s.game, s.plates, True, Setup(go=self.go, speed=self.speed, logs=os.path.join(self.folder, "arms"), say=self.say))

    def _play(self, s: Settings) -> None:
        self.table = self._open(s)
        self.door.at(self.table)
        self.phase = "playing"
        cut = None
        try:
            done = play.run(s, self.folder, self.table, self.say, receiver=self.receiver, door=self.door)
        except TableStopped as e:                                # while the cubes were put back: that game counts
            cut, done = e, []
            self.say(f"Stopped while the cubes were put back: {e.reason}")
        self.door.shut()
        if len(done) == s.games and cut is None:
            self._close()
            self.phase, self.why = "idle", ""
        else:
            said = [x.split("The run stopped: ", 1)[1] for x in self.lines if "The run stopped: " in x]
            self.phase, self.why = "stopped", cut.reason if cut else said[-1] if said else self.door.stopped

    def _reset(self) -> None:
        """Every cube back in its pocket: the arms do it, or it's done at once where there are none. A table that broke says what a person has to do."""
        why, by_hand, folder = "", "", ""
        try:
            if broken := getattr(self.table, "broken", ""):      # an arm was stopped in the middle of a move: only a person knows what's where
                raise TableStopped(broken)
            with self.door("back"):
                self.table.clear()
            self.say("Every cube is back in its pocket")
            self.told = []
        except TableStopped as e:
            by_hand = "In a terminal: ./edwin reset --go. Then start" if self.go and find_spec("edwin_real.reset") else "Put the table right by hand, then start"
            self.say(f"The arms can't put the cubes back from here: {e.reason}. {by_hand}: it's looked at first")
            why, folder = e.reason, self.folder
        self._close()
        self.why, self.by_hand, self.folder, self.phase = why, by_hand, folder, "idle"           # last: from now on another game can start

    # -------------------------------------------------------------- what the page asks for. What comes back: {} or {"no": why}
    def start(self, want: dict) -> dict:
        with self.lock:
            if self.phase != "idle":
                return {"no": "reset the table first" if self.phase == "stopped" else "a game is on"}
            try:
                s = self.settings(want)
                play.makers(s, receiver=self.receiver)           # a wrong name, a missing key or price is said now
            except (ValueError, TypeError, SystemExit, KeyError) as e:
                return {"no": str(e)}
            if s.table == REAL and self.no_real:
                return {"no": self.no_real}
            name = os.path.join(self.out, time.strftime("%Y%m%d-%H%M%S-") + s.game)
            self.folder = next(f for f in chain([name], (f"{name}-{n}" for n in count(2))) if not os.path.exists(f))             # two in one second
            self.s, self.phase, self.why, self.by_hand, self.told = s, "opening", "", "", []
            self.door = Door(one=self.door.one, watched=self.watched, say=self.say)
            self.receiver.go_on()
            self.say(f"{'Connect 5' if s.game == 'connect5' else 'Meeting point'}, {s.games} game{'s' * (s.games > 1)}. Everything is kept in {self.folder}")
            self.jobs.put(lambda: self._play(s))
            return {}

    def settings(self, want: dict) -> Settings:
        kinds = {f.name: {"int": int, "float": float}.get(f.type, str) for f in fields(Settings)}
        kw = {k: kinds[k](v) for k, v in want.items() if k in kinds and k not in NOT_HERE}
        table = REAL if want.get("table") == "real" else str(want.get("table", "pictures"))
        if table != REAL and table not in ("text", "pictures", "arms"):
            raise ValueError("no such table")
        if table == REAL:
            kw["arm1"] = "helped"
        s = Settings(**{**kw, "table": table, "models": self.models, "rotate": "no"})
        for name in s.members:                                   # module:Class would run any code: that's for the command line
            if name not in FREE and name != OUTSIDE and name not in models(self.models):
                raise ValueError(f"nobody here is called {name}")
        if not 1 <= s.games <= 1000 or not 1 <= s.tries <= 25 or not 1 <= s.rounds <= 20:
            raise ValueError("games from 1 to 1000, tries from 1 to 25, rounds from 1 to 20")
        return s

    def stop(self, reason: str = "stopped on the panel", here: bool = False) -> dict:
        """``here``: only what this panel moves. Else, with the real arms, what a terminal moves too, once this table doesn't need its arms any more."""
        waits = threading.Thread(target=self.receiver.stop, args=(reason,), daemon=True)                 # whoever waits for a player's answer: not after the arms, each is watched for a moment
        waits.start()
        said = self.door.stop(reason)
        if self.go and not here and not self.no_real and (not said or getattr(self.table, "broken", "")):
            more = every_arm(others=bool(said))
            said += more
            for text in more:
                self.say(text)
        waits.join()
        self.told = said
        return {"said": said}

    def reset(self) -> dict:
        with self.lock:
            if self.phase != "stopped":
                return {"no": "there's nothing to reset"}
            old, self.phase = self.door, "resetting"
            old.stopped, old.paused = "", False
            self.jobs.put(self._reset)
            return {}

    def do(self, what: str, body: dict) -> dict:
        d = self.door
        if what == "stop":
            return self.stop()
        if what in ("start", "reset"):
            return self.start(body) if what == "start" else self.reset()
        if what in ("pause", "one", "open"):
            if not isinstance(on := body.get("on"), bool):
                return {"no": "on is true or false"}
            if what == "open" and not d.arms:
                return {"no": "this table has no door"}
            d.let(**{{"pause": "paused"}.get(what, what): on})
            self.say({"pause": ("Paused: what has begun ends, nothing new begins", "It goes on"), "one": ("One move at a time: each one waits for a yes", "The moves go by themselves"),
                      "open": ("The door is open: the arms may move", "The door is closed: no new move begins")}[what][not on])
            return {}
        if what == "yes":
            w = d.wants
            if not w or body.get("id") != w["id"]:
                return {"no": "that move isn't waiting any more"}
            if not d.open or d.paused:                           # a yes is for now: it isn't kept for when the door opens
                return {"no": "the door is closed" if not d.open else "it's paused"}
            d.let(yes=w["id"])
            return {}
        if what == "invite":
            g = self.receiver.invite()
            return {"number": g.number, "ticket": g.ticket}
        if what in ("ticket", "dismiss"):
            g = next((g for g in self.receiver.guests if g.number == body.get("number")), None)
            if g is None:
                return {"no": "no such player"}
            if what == "dismiss":
                self.receiver.dismiss(g.number)
                return {}
            return {"number": g.number, "ticket": g.ticket}
        return {"no": "no such thing"}

    # -------------------------------------------------------------- what the page shows
    def choices(self) -> dict:
        """What can be chosen, for the form. The models' names and not where they are."""
        try:
            found = {m.id: {"called": m.called, "see": m.see, "free": m.is_free} for m in models(self.models).values()}
        except SystemExit as e:
            found = {}
            self.say(str(e))
        show = [f for f in fields(Settings) if f.name not in NOT_HERE and f.name not in ("game", "team")]
        return {"free": list(FREE), "models": found, "real": {"no": self.no_real, "go": self.go, "speed": self.speed}, "address": self.receiver.address,
                "settings": {f.name: {"default": f.default, "help": HELP[f.name], "may": CHOICES.get(f.name)} for f in show}}

    def state(self) -> dict:
        self.seen = time.monotonic()
        phase, why, d, r = self.phase, self.why, self.door.state(), self.receiver               # first: then the game's files are never older than the phase
        game = screen.state(self.folder) if self.folder else {"waiting": ""}
        if "seats" in game:
            self._words(game, d["turns"])
        s, gone = self.s, []
        if s is not None and phase == "playing":                 # seats of players from outside that nobody has, where it matters now
            gone = [k for k, v in s.seats(0).items() if v == OUTSIDE and k not in r.chairs]
            asked = {q.seat for q in list(r.open.values())}
            gone = gone if not asked or asked & set(gone) else []
        return {"phase": phase, "why": why, "by_hand": self.by_hand, "told": self.told, "alarm": any(map(ALARM.search, self.told)), "door": {k: v for k, v in d.items() if k != "turns"}, "players": r.players(), "lines": list(self.lines)[-40:], "game": game,
                "run": None if s is None else {"table": "real" if s.table == REAL else s.table, "game": s.game, "team": {k: v for k, v in s.seats(0).items()}, "games": s.games, "folder": self.folder, "waits": gone}}

    def _words(self, game: dict, now: dict) -> None:
        """Adds to each seat who decides there, what it got and what it said: of its turn now if it has one, else of its last one in the log."""
        rows = screen.read(os.path.join(self.folder, "games", f"{game['id']}.jsonl"))
        for x in rows:
            if x["kind"] == "seat":
                game["seats"][x["seat"]] |= {"who": x["model"], "system": x["system"]}
            elif x["kind"] == "turn":
                game["seats"][x["seat"]] |= {"number": x["own_turn"], "text": x["text"], "calls": x["calls"]}
        if not game["end"]:
            for k, t in now.items():
                if t.get("text") and t["number"] > game["seats"][k].get("number", 0):
                    game["seats"][k] |= {"number": t["number"], "text": t["text"], "calls": t["calls"], "picture": t["picture"], "asked": t["since"]}


# ---------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    panel: Panel
    timeout = 30

    def log_message(self, *_):
        pass

    def out(self, data, kind="application/json", code=200):
        data = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(data))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                     ("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; frame-ancestors 'none'"), ("Referrer-Policy", "no-referrer")):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def known(self) -> bool:
        """The key is in a header that only the page itself sends: no other page, no other user of this computer has it."""
        return hmac.compare_digest((self.headers.get("X-Key") or "").encode("utf-8", "replace"), self.panel.key.encode())

    def do_GET(self):
        if self.path == "/":
            with open(os.path.join(screen.WEB, "panel.html"), "rb") as f:
                return self.out(f.read(), "text/html; charset=utf-8")
        if not self.known():
            return self.out({"no": "the key is missing: open the address that the panel's terminal says"}, code=403)
        if self.path in ("/state", "/choices", "/map"):
            return self.out({"/state": self.panel.state, "/choices": self.panel.choices, "/map": screen.table_map}[self.path]())
        if (m := re.fullmatch(r"/(pictures/\d+/[\w-]+\.png)", self.path)) and self.panel.folder:
            with contextlib.suppress(OSError), open(os.path.join(self.panel.folder, *m[1].split("/")), "rb") as f:
                return self.out(f.read(), "image/png")
        self.out({"no": "not here"}, code=404)

    def do_POST(self):
        n = self.headers.get("Content-Length") or "0"
        data = self.rfile.read(min(100_000, int(n))) if n.isascii() and n.isdigit() else b""             # first, always: else the line may be cut before the answer is heard
        if not self.known():
            return self.out({"no": "the key is missing"}, code=403)
        try:
            body = json.loads(data or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self.out({"no": "that isn't JSON"}, code=400)
        self.out(self.panel.do(self.path.removeprefix("/do/"), body))


class Here(_Server):
    def handle_error(self, *who):
        if not isinstance(sys.exc_info()[1], OSError):           # somebody who closes the page in the middle of an answer is no error
            ThreadingHTTPServer.handle_error(self, *who)


def serve(panel: Panel, port: int = 8061) -> ThreadingHTTPServer:
    """The page's server: on this computer only, whatever the receiver listens to."""
    try:
        return Here(("127.0.0.1", port), type("Mine", (Handler,), {"panel": panel}))
    except OSError as e:
        raise SystemExit(f"The panel can't open at port {port} ({e.strerror or e}): is another one open? --port takes another one") from None


__all__ = ["Panel", "serve"]
