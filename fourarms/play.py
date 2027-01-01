"""Plays games: asks each seat, applies the rules, has the table move the cubes, writes the log.

    from fourarms.play import run
    from fourarms.settings import Settings
    run(Settings(game="connect5", table="pictures", team="follower", games=3), "runs/try")

``table``: a table made elsewhere (the real arms) instead of the one the settings name.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from fourarms import __version__, tell, views
from fourarms.board import CELLS, LETTER, PLATES, SEATS, helper
from fourarms.log import NOT_KNOWN, Log, games, machine, read
from fourarms.players import free_player
from fourarms.rules import GAMES, INVALID, PLACED, VERSION
from fourarms.settings import Settings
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


def ask(s: Settings, player, turn: tell.Turn) -> tuple[str | None, list[dict]]:
    """(the cell or plate it chose, or None without a valid answer; what each call gave)."""
    before, calls = [], []
    for _ in range(1 + s.ask_again):
        r = player.say(turn, before)
        call = {"text": r.text, "cut": r.cut, **r.info}
        calls.append(call)
        try:
            return tell.read(s, turn, r.text, r.cut), calls
        except tell.NotValid as e:
            call["refused"] = str(e)
            before.append((r.text, tell.again(s, str(e))))
    return None, calls


class Game:
    """One game on one table."""

    def __init__(self, s: Settings, table: Table, make, index: int, log: Log, live=lambda **_: None):
        self.s, self.table, self.index, self.log, self.live = s, table, index, log, live
        self.who = s.seats(index)
        self.players = {k: make(name, k, random.Random(f"{s.seed}/{index}/{k}/player")) for k, name in self.who.items()}
        self.models = {k: getattr(p, "called", self.who[k]) for k, p in self.players.items()}
        # a model without eyes gets the same view in words, also when the others get pictures
        self.told = {k: replace(s, see="words") if s.see == "picture" and getattr(p, "sees", "") == "words" else s for k, p in self.players.items()}
        self.game = GAMES[s.game](s.tries, s.invalid == "turn") if s.game == "connect5" else GAMES[s.game](s.rounds)
        self.past: dict[int, list] = {k: [] for k in SEATS}
        self.pictures: dict[str, str] = {}                   # the newest one of each seat, for the screen
        self.n = 0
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

    def on_table(self, seat, do, *args):
        pocket = args[-1]
        arm = helper(pocket) if self.s.arm1 == "helped" and seat == 1 else seat
        self.live(game=self.log.name, seats=[seat], doing="moves", to=pocket, arm=arm, pictures=self.pictures)
        return do(*args)

    def go(self) -> dict:
        if any(p in CELLS for p in self.table.where().values()):
            self.table.clear()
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
        self.live(game=self.log.name, seats=[], doing="ended")
        if stop is None:
            self.table.clear()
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
                        more["moved"] = vars(self.on_table(seat, self.table.put, seat, choice))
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
                got = {k: f.result() for k, f in asked.items()}
            moves = {k: (a, b) for k, a, b in g.play({k: c for k, (c, _) in got.items()})}
            bad = None
            for k in SEATS:
                choice, calls = got[k]
                more = {"round": len(g.rounds)}
                if k in moves and not bad:
                    pocket = PLATES[choice][k]
                    try:
                        m = self.on_table(k, *((self.table.move, cubes[k]) if k in cubes else (self.table.put, k)), pocket)
                        cubes[k], more["moved"] = m.cube, vars(m)
                    except TableStopped as e:
                        more["moved"], bad = {"stopped": e.reason}, e
                out = INVALID if choice is None else PLACED
                self.past[k].append((choice, out))
                self.record(turns[k], choice, calls, out, **more)
            if bad:
                raise bad
            self.log.write("round", n=len(g.rounds), plates=dict(g.at), biggest_group=g.groups[-1], met=g.won)


def makers(s: Settings, dry: bool = False):
    """(a function that makes a seat's player from its name, what the run may spend)."""
    from fourarms import llm

    money = llm.Money(s.budget)
    known = {}
    for name in dict.fromkeys(s.members):
        if (cls := free_player(name)) is not None:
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


def run(s: Settings, out: str, table: Table | None = None, say=print, dry: bool = False) -> list[dict]:
    """Plays the games, and returns their outcomes. ``dry``: no call is made, a free player answers for every LLM."""
    make, money = makers(s, dry)
    room(s, out, dry)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as f:
        json.dump({"settings": s.dict(), "package": __version__, "dry": dry}, f, indent=1)
    own = table is None
    open_one = lambda: open_table(s.table, game=s.game, plates=s.plates, helped=s.arm1 == "helped")
    jobs = 1 if table is not None or s.table not in ("text", "pictures") else max(1, s.jobs)
    todo, done, lock, stopped = list(range(s.first, s.first + s.games)), {}, threading.Lock(), []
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
                o = Game(s, mine, make, g, Log(out, name), live).go()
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
        if len(tables) == 1:
            worker(tables[0])
        else:
            with ThreadPoolExecutor(len(tables)) as pool:
                for f in [pool.submit(worker, t) for t in tables]:
                    f.result()
    finally:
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
