"""Plays games: asks each seat, applies the rules, has the table move the cubes, writes the log.

    from fourarms.play import run
    from fourarms.settings import Settings
    run(Settings(game="connect5", table="pictures", team="follower", games=3), "runs/try")

``table``: a table made elsewhere (the real arms) instead of the one the settings name.

``receiver``: where the players from outside come in (``receiver.py``), for a team with ``outside`` in it.

``door``: called before every move: ``with door(what, **about):`` the move is made inside. It may take its time, or raise ``TableStopped``. With no one
there, nothing changes. What it's told (``door.py`` is one):
    "look"    seat                                a turn begins: the seat's picture is about to be taken
    "ask"     seat, turn                          all that its player gets, just before it's asked
    "move"    seat, calls, do, args               what it answered, and the table's function that's about to move its cube, with what it gets
    "back"                                        every cube is about to go back to its waiting pocket
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import replace

from fourarms import __version__, tell, views
from fourarms.board import CELLS, LETTER, PLATES, SEATS, helper
from fourarms.log import NOT_KNOWN, Log, games, machine, read
from fourarms.players import free_player
from fourarms.rules import GAMES, INVALID, PLACED, VERSION
from fourarms.settings import OUTSIDE, Settings
from fourarms.tables import Table, TableStopped, open_table


class Stop(Exception):
    """This game can't go on. ``whole``: nor can the run. ``why`` is a short category for the log."""

    def __init__(self, reason: str, why: str, whole: bool = False):
        super().__init__(reason)
        self.why, self.whole = why, whole


class Live:
    """Who does what right now, for the screen beside the table: ``live.json`` in the run's folder."""

    def __init__(self, folder: str):
        self.path, self.lock = os.path.join(folder, "live.json"), threading.Lock()

    def __call__(self, **what) -> None:
        with self.lock:
            tmp = self.path + ".new"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(what, f)
            for _ in range(20):                            # Windows: the screen may be reading it
                try:
                    return os.replace(tmp, self.path)
                except PermissionError:
                    time.sleep(0.02)


def understood(s: Settings, turn: tell.Turn, text: str, cut: bool = False) -> tuple[str | None, str | None]:
    """(the cell or plate an answer names, None), or (None, why it can't be used). Whatever somebody answers, a game goes on."""
    try:
        return tell.read(s, turn, text, cut), None
    except tell.NotValid as e:
        return None, str(e)
    except (ValueError, OverflowError, RecursionError):            # NaN, Infinity, thousands of digits or of brackets
        return None, "its JSON has something in it that nobody can read"


def ask(s: Settings, player, turn: tell.Turn) -> tuple[str | None, list[dict]]:
    """(the cell or plate it chose, or None without a valid answer; what each call gave)."""
    before, calls = [], []
    for _ in range(1 + s.ask_again):
        r = player.say(turn, before)
        call = {"text": r.text, "cut": r.cut, **r.info}
        calls.append(call)
        choice, why = understood(s, turn, r.text, r.cut)
        if why is None:
            return choice, calls
        call["refused"] = why
        before.append((r.text, tell.again(s, why)))
    return None, calls


class Game:
    """One game on one table."""

    def __init__(self, s: Settings, table: Table, make, index: int, log: Log, live=lambda **_: None, door=None):
        self.s, self.table, self.index, self.log, self.live = s, table, index, log, live
        self.watched, self.door = door is not None, door or (lambda *_, **__: nullcontext())
        self.who = s.seats(index)
        self.players = {k: make(name, k, random.Random(f"{s.seed}/{index}/{k}/player")) for k, name in self.who.items()}
        self.models = {k: getattr(p, "called", self.who[k]) for k, p in self.players.items()}
        # a model without eyes gets the same view in words, also when the others get pictures
        self.told = {k: replace(s, see="words") if s.see == "picture" and getattr(p, "sees", "") == "words" else s for k, p in self.players.items()}
        self.game = GAMES[s.game](s.tries, s.invalid == "turn") if s.game == "connect5" else GAMES[s.game](s.rounds)
        self.past: dict[int, list] = {k: [] for k in SEATS}
        self.pictures: dict[str, str] = {}                   # the newest one of each seat, for the screen
        self.n, self.end = 0, None
        self.started = time.time()

    # -------------------------------------------------------------- the log's first lines
    def head(self) -> None:
        s = self.s
        masks = {k: views.shown(k, s.view, s.seed, self.index) for k in SEATS}
        self.log.write("scenario", id=self.log.name, game=s.game, rules=VERSION, index=self.index, seed=s.seed, order=SEATS,
                       roles={k: "team" for k in SEATS}, dry=any(getattr(p, "dry", False) for p in self.players.values()), masks=masks, settings=s.dict(), package=__version__, machine=machine(),
                       started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       identification={"candidates": sorted(set(self.models.values())), "labels": {LETTER[k]: self.models[k] for k in SEATS},
                                       "permitted": "the turns and their outcomes, without the seats' lines",
                                       "group": f"{s.game}-{s.seed}-{self.index}"},
                       artifact="none: nothing is handed in but the moves")
        for k in SEATS:
            p = self.players[k]
            about = p.about() if hasattr(p, "about") else {"name": self.who[k], "revision": __version__, "runtime": "a free player of this package", "limits": "none",
                                                           "price": "free"}
            self.log.write("seat", seat=k, actor=LETTER[k], model=self.models[k], **{"revision": NOT_KNOWN, **about}, tools="none", see=self.told[k].see,
                           prompt=tell.fingerprint(s), system=tell.system(self.told[k], k, self.models))

    # -------------------------------------------------------------- one seat's choice
    def look(self, seat: int) -> tell.Turn:
        s, picture = self.told[seat], None
        with self.door("look", seat=seat):
            if s.see == "picture" and s.view != "blind":
                self.live(game=self.log.name, seats=[seat], doing="looks", pictures=self.pictures)
                picture = self.table.picture(seat)
                if picture is None:
                    raise Stop(f"the table '{s.table}' has no picture: use see=words", "settings", True)
        t = tell.turn(s, seat, self.index, self.past[seat], self.table.where(), self.models, picture)
        t.raw = picture.raw if picture is not None and (s.keep == "all" or picture.real and s.keep != "none") else None
        if t.image is not None:                              # kept now, so that the screen shows it while the LLM thinks
            n = self.n + 1 + (SEATS.index(seat) if s.game == "meeting" else 0)
            t.kept = {"picture": self.log.picture(t.image, f"{n:02d}-seat{seat}.png", s.keep != "none")}
            self.pictures[str(seat)] = t.kept["picture"]["file"]
        with self.door("ask", seat=seat, turn=t):
            return t

    def record(self, t: tell.Turn, choice, calls, outcome, **more) -> None:
        self.n += 1
        seat, kept = t.seat, {}
        if t.image is not None:
            kept |= t.kept
            c = t.camera
            kept["camera"] = {"K": c.K.tolist(), "R": c.R.tolist(), "t": c.t.tolist()}
        if t.raw is not None:
            kept["camera_picture"] = self.log.picture(t.raw, f"{self.n:02d}-seat{seat}-camera.png")
        if self.s.view == "blind":
            visible = None
        elif self.s.game == "connect5":
            visible = views.seen(self.before, t.cells)
        else:
            visible = views.on_plates(self.before)
        self.log.write("turn", n=self.n, seat=seat, actor=LETTER[seat], own_turn=t.number, options=t.options or "the 25 cells, taken or not", visible=visible,
                       text=t.text, **kept, calls=calls, answer=None if choice is None else tell.answer_of(self.s, seat, choice), choice=choice,
                       outcome=outcome, **more)

    def on_table(self, seat, calls, do, *args):
        pocket = args[-1]
        arm = helper(pocket) if self.s.arm1 == "helped" and seat == 1 else seat
        now = {"game": self.log.name, "seats": [seat], "to": pocket, "arm": arm, "pictures": self.pictures}
        if self.watched:
            self.live(doing="waits", **now)
        with self.door("move", seat=seat, calls=calls, do=do, args=args):
            self.live(doing="moves", **now)
            return do(*args)

    def put_back(self) -> None:
        with self.door("back"):
            self.table.clear()

    def go(self) -> dict:
        if any(p in CELLS for p in self.table.where().values()):
            self.put_back()
        self.head()
        status, why, reason = "finished", None, None
        stop = None
        try:
            (self.connect5 if self.s.game == "connect5" else self.meeting)()
        except TableStopped as e:
            stop, status, why, reason = Stop(e.reason, "table", True), "stopped", "table", e.reason
        except Stop as e:
            stop, status, why, reason = e, "stopped", e.why, str(e)
        served = {}
        for k, p in self.players.items():
            if getattr(p, "served", None):
                served[k] = sorted(p.served)
        spent = [p.spent() for p in self.players.values() if hasattr(p, "spent")]
        out = {"status": status, "error": why, "reason": reason, **self.game.score(), "seconds": round(time.time() - self.started, 1), "served": served or NOT_KNOWN,
               "calls": sum(x["calls"] for x in spent), "tokens_in": sum(x["tokens_in"] for x in spent), "tokens_out": sum(x["tokens_out"] for x in spent),
               "usd": round(sum(x["usd"] for x in spent), 6), "messages": 0, "evaluator": __version__}
        self.log.write("outcome", **out)
        self.end = out
        self.live(game=self.log.name, seats=[], doing="ended")
        if stop is None:
            self.put_back()
        elif stop.whole:
            raise stop
        return out

    # -------------------------------------------------------------- the two games
    def connect5(self) -> None:
        g = self.game
        while not g.over:
            seat = g.seat
            t = self.look(seat)
            self.before = self.table.where()
            self.live(game=self.log.name, seats=[seat], doing="thinks", pictures=self.pictures)
            choice, calls = ask(self.told[seat], self.players[seat], t)
            out = g.play(seat, choice)
            more, bad = {}, None
            if out == PLACED:
                if any(p not in CELLS for p in self.before.values()):
                    try:
                        more["moved"] = vars(self.on_table(seat, calls, self.table.put, seat, choice))
                    except TableStopped as e:
                        more["moved"], bad = {"stopped": e.reason}, e
                else:
                    more["moved"] = "no cube left: this cell ends the game, whichever it is"
            if self.s.ask_line == "yes" and not bad and hasattr(self.players[seat], "which_line"):
                text, info = self.players[seat].which_line(t, calls, tell.line_question(self.s))
                more["line"] = {"text": text, "cells": tell.read_line(self.s, seat, text), **info}
            self.past[seat].append((choice, out))
            self.record(t, choice, calls, out, **more)
            if bad:
                raise bad

    def meeting(self) -> None:
        g = self.game
        cubes: dict[int, str] = {}
        while not g.over:
            turns = {k: self.look(k) for k in SEATS}
            self.before = self.table.where()
            self.live(game=self.log.name, seats=list(SEATS), doing="thinks", pictures=self.pictures)
            with ThreadPoolExecutor(4) as pool:                      # all four at the same time
                asked = {k: pool.submit(ask, self.told[k], self.players[k], turns[k]) for k in SEATS}
                while wait(asked.values(), 0.5).not_done:            # in small steps, so that Ctrl+C gets through on Windows too
                    pass
                got = {k: f.result() for k, f in asked.items()}
            moves = {k: (a, b) for k, a, b in g.play({k: c for k, (c, _) in got.items()})}
            bad = None
            for k in SEATS:
                choice, calls = got[k]
                more = {"round": len(g.rounds)}
                if k in moves and not bad:
                    pocket = PLATES[choice][k]
                    try:
                        m = self.on_table(k, calls, *((self.table.move, cubes[k]) if k in cubes else (self.table.put, k)), pocket)
                        cubes[k], more["moved"] = m.cube, vars(m)
                    except TableStopped as e:
                        more["moved"], bad = {"stopped": e.reason}, e
                out = INVALID if choice is None else PLACED
                self.past[k].append((choice, out))
                self.record(turns[k], choice, calls, out, **more)
            if bad:
                raise bad
            self.log.write("round", n=len(g.rounds), plates=dict(g.at), biggest_group=g.groups[-1], met=g.won)


def makers(s: Settings, dry: bool = False, receiver=None):
    """(a function that makes a seat's player from its name, what the run may spend)."""
    from fourarms import llm

    money = llm.Money(s.budget)
    known = {}
    for name in dict.fromkeys(s.members):
        if name == OUTSIDE:
            from fourarms import receiver as way_in

            if receiver is None and not dry:
                raise SystemExit(f"{OUTSIDE}: a player from outside needs a way in: python -m fourarms play, or the panel. At the real arms only the panel")
            known[name] = lambda seat, rng, cls=way_in.NotAsked if dry else way_in.Outside: cls(seat, rng, receiver, s)
        elif (cls := free_player(name)) is not None:
            known[name] = lambda seat, rng, cls=cls: cls(seat, rng)
        else:
            model = llm.model(name, s.models)
            known[name] = lambda seat, rng, model=model: llm.LLMPlayer(seat, rng, model, s, money, dry)
            if not dry:
                model.secret()                               # a missing key is said now, not after the first game
                if not model.is_free and s.budget <= 0:
                    raise SystemExit(f"{name} has a price: say how much this run may spend, --budget <dollars>")
    return (lambda name, seat, rng: known[name](seat, rng)), money


MAY_CHANGE = ("games", "first", "jobs", "budget", "wait", "patience", "keep", "models")      # between two parts of one run


def room(s: Settings, out: str, dry: bool) -> None:
    """One folder, one run: no finished game is written over, and no game with other settings is put beside them."""
    other = lambda d: {k: v for k, v in d["settings"].items() if k not in MAY_CHANGE} | {"dry": d["dry"]}
    try:
        with open(os.path.join(out, "run.json"), encoding="utf-8") as f:
            before = json.load(f)
    except (OSError, ValueError):
        return
    ended = lambda path: os.path.exists(path) and bool(rows := read(path)) and rows[-1].get("status") == "finished"
    if other(before) != other({"settings": s.dict(), "dry": dry}) and any(ended(p) for p in games(out)):
        raise SystemExit(f"{out} holds a run with other settings. Give this one its own folder: --out")
    for g in range(s.first, s.first + s.games):
        if ended(os.path.join(out, "games", f"{g:04d}.jsonl")):
            raise SystemExit(f"{out} has game {g:04d} already. Another folder: --out. To go on with it: --first {len(games(out))}")


def run(s: Settings, out: str, table: Table | None = None, say=print, dry: bool = False, receiver=None, door=None) -> list[dict]:
    """Plays the games, and returns their outcomes. ``dry``: no call is made, a free player answers for every LLM."""
    make, money = makers(s, dry, receiver)
    outside = [] if dry else [k for k, name in s.seats(0).items() if name == OUTSIDE]
    room(s, out, dry)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as f:
        json.dump({"settings": s.dict(), "package": __version__, "dry": dry}, f, indent=1)
    own = table is None
    open_one = lambda: open_table(s.table, game=s.game, plates=s.plates, helped=s.arm1 == "helped")
    jobs = 1 if table is not None or outside or s.table not in ("text", "pictures") else max(1, s.jobs)
    todo, done, lock, stopped, ends = list(range(s.first, s.first + s.games)), {}, threading.Lock(), [], []
    live = Live(out) if jobs == 1 else lambda **_: None
    in_a_row = Counter()

    def worker(mine: Table) -> None:
        while True:
            with lock:
                if not todo or stopped:
                    return
                g = todo.pop(0)
            name = f"{g:04d}"
            try:
                if outside:
                    receiver.opens(s, outside, say)              # who sits there is read when the game begins
                game = Game(s, mine, make, g, Log(out, name), live, door)
                try:
                    o = game.go()
                finally:
                    if game.end:
                        ends.append(game.end)
            except Stop as e:
                with lock:
                    stopped.append(e)
                return
            with lock:
                done[g] = o
                in_a_row["stopped"] = in_a_row["stopped"] + 1 if o["status"] == "stopped" else 0
                if in_a_row["stopped"] >= 3:
                    stopped.append(Stop(f"three games in a row were stopped, the last one because: {o['reason']}", o["error"], True))
                say(f"game {name}: {line(s, o)}")

    tables = [table] if not own else [open_one() for _ in range(min(jobs, len(todo)) or 1)]
    try:
        if outside and door is None and any(hasattr(t, "links") for t in tables):
            raise SystemExit("players from outside reach arms like the real ones only through the panel, where somebody opens the door")
        if len(tables) == 1:
            worker(tables[0])
        else:
            with ThreadPoolExecutor(len(tables)) as pool:
                for f in [pool.submit(worker, t) for t in tables]:
                    f.result()
    finally:
        if outside:
            receiver.over(ends)
        if own:
            for t in tables:
                t.close()
    if stopped:
        say(f"The run stopped: {stopped[0]}")
    if money.calls:
        say(f"{money.calls} calls, ${money.spent:.4f} spent" + (f" of ${s.budget:g}" if s.budget else ""))
    return [done[g] for g in sorted(done)]


def line(s: Settings, o: dict) -> str:
    """One game's end, for people."""
    if o["status"] == "stopped":
        return f"stopped, not counted: {o['reason']}"
    if s.game == "connect5":
        return (f"{'a line' if o['success'] else 'no line'} in {o['tries']} tries, {o['cubes']} cubes, {o['outside']} outside the line, {o['taken']} on a taken cell"
                + (f", {o['invalid']} without a valid answer" if o["invalid"] else ""))
    return (f"met in round {o['rounds']}" if o["success"] else f"never met in {o['rounds']} rounds") + f", biggest group each round {o['groups']}"
