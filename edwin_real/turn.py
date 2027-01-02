"""One turn on the real table, each step of it to be tried alone: an arm's photo, what an LLM makes of it, the move, a photo after.

    ./edwin turn photo 4                            # arm 4's photo, kept, and what's in each pocket. Nothing moves
    ./edwin turn ask 4 --model qwen                 # + the LLM: what it gets, all it answers, the place it means, what the arm would do. Nothing moves
    ./edwin turn 4 --model qwen --go                # + the move: it waits for Enter, moves, and looks again
    ./edwin turn all --model qwen --go --reset      # the four in their order, then every cube back in its own pocket

``--pretend`` does all of it on pretend arms and cameras. Without ``--go`` nothing ever moves, whatever the step.

It works with what's there (``table.py``): one arm with its marks and its camera, and one cube in its row, are enough. A turn is no game: nothing is
counted, the cubes may lie anywhere, and where they are is read from each photo anew. Its files are a game's (``games/0000.jsonl``, ``pictures/``), so
``show`` and ``screen`` open them; one more kind of line, ``table``, says where the cubes are from there on.

**The LLM names a place, never a cube, an arm or a joint.** What it says is what's played: a taken cell or no valid answer moves nothing.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import select
import sys
import threading
import time
from dataclasses import fields

from edwin_real import free_llm, home_folder, mend
from edwin_real.guards import Refused
from edwin_real.table import HANDS, RealTable, Setup, colour_of, differences, in_words, put_together
from fourarms import board as B
from fourarms import play as games
from fourarms import screen, tell
from fourarms.log import Log, read
from fourarms.play import Game, Live, Stop
from fourarms.rules import INVALID, PLACED, TAKEN
from fourarms.settings import Settings
from fourarms.tables import TableStopped

STEPS = ("photo", "ask", "move")
AGAIN = 20.0            # s: a photo older than that when somebody presses Enter: the arm looks once more before it moves
NO_GAME = "turns, not a game: nothing is counted"
LETTERS = {"orange": "O", "blue": "B", "": ".", None: "?"}


# ---- words -------------------------------------------------------------------------------------------------------------
def a_cube(colour: str) -> str:
    return f"{'an' if colour == 'orange' else 'a'} {colour} cube"


def table_map(seen: dict, lids=()) -> str:
    """What's in each pocket, as seen from above with arm 2 at the bottom."""
    mark = lambda p: "#" if p in lids else LETTERS[seen.get(p)]                                                 # noqa: E731
    at = {B.POCKETS[p]: p for p in B.POCKETS}
    xs, r = [(i - 2) * B.PITCH for i in range(B.N)], B.WAITING_ROW
    row = lambda y: [at[(x, y)] for x in xs]                                                                 # noqa: E731
    wide = lambda ps: " " * 9 + "".join(f"{p:^5}" for p in ps)                                                # noqa: E731
    marks = lambda ps: " " * 9 + "".join(f"{mark(p):^5}" for p in ps)                                         # noqa: E731
    out = [" " * 9 + f"{'arm 3':^25}", wide(row(r)), marks(row(r)), ""]
    for y in reversed(xs):
        left, right, mine = at[(-r, y)], at[(r, y)], row(y)
        out.append(f" {left} {mark(left)}   " + "".join(f"{mark(p):^5}" for p in mine) + f"  {mark(right)} {right}    {mine[0][1]}")
    out += ["", wide("ABCDE"), marks(row(-r)), wide(row(-r)), " " * 9 + f"{'arm 2':^25}"]
    here = {mark(p) for p in B.POCKETS}
    return "\n".join(x.rstrip() for x in out) + "\n" + "O orange, B blue, . empty" + (", # a lid" if "#" in here else "") + (", ? nobody can tell" if "?" in here else "") \
        + ". Arm 4 is on the left, arm 1 on the right"


def cubes_in(seen: dict) -> str:
    """The same in words, the pockets that hold something only."""
    out = []
    for colour in ("orange", "blue"):
        where = sorted(p for p, v in seen.items() if v == colour)
        out.append(f"{len(where)} {colour}" + (f" ({', '.join(where)})" if where else ""))
    blind = sorted(p for p, v in seen.items() if v is None)
    return "; ".join(out) + ("; the rest is empty" if not blind else f"; nobody can tell what's in {', '.join(blind)}")


def who_is_there(t: RealTable) -> str:
    """Two lines at most for what's there, one for each that isn't, with what to type."""
    look, hands = {k: t.cant_look(k) for k in B.SEATS}, {a: t.cant_move(a) for a in HANDS}
    out = ["There: " + (", ".join([f"arm {a}" + ("" if not look[a] else " without its camera") for a in HANDS if not hands[a]]
                                  + [f"arm {a}'s camera" for a in HANDS if hands[a] and not look[a]] + ([] if look[1] else ["arm 1's camera"])) or "nobody")]
    left = list(dict.fromkeys(w for a in (*HANDS, 1) for w in ((hands.get(a), look[a]) if hands.get(a) != look[a] else (look[a],)) if w))
    return "\n".join(out + [f"Not there: {w}" for w in left])


def block(text: str) -> str:
    return "\n".join("   | " + x for x in text.splitlines()) or "   | (nothing)"


# ---- the page beside the table ------------------------------------------------------------------------------------------
def state(folder: str, game: str | None = None, upto: int | None = None) -> dict:
    """``screen.state``, with the cubes where the log's ``table`` lines have them: a turn begins with whatever lies there, a game with every cube home."""
    x = screen.state(folder, game, upto)
    if "cubes" not in x:
        return x
    at, n = None, 0
    for row in read(os.path.join(folder, "games", f"{x['id']}.jsonl")):
        if row["kind"] == "table":
            at = dict(row["at"])
        elif row["kind"] == "turn":
            n += 1
            if upto is not None and n > upto:
                break
            if at is not None and isinstance(row.get("moved"), dict) and "cube" in row["moved"]:
                at[row["moved"]["cube"]] = row["moved"]["end"]
    if at is not None:
        x |= {"cubes": {c: {"at": p, "colour": colour_of(c)} for c, p in at.items()}, "on_board": sum(p in B.CELLS for p in at.values()), "end": None}
    return x


def newest_run(root: str) -> str:
    """The run that was written last."""
    made = lambda d: max((e.stat().st_mtime for x in (d, os.path.join(d, "games")) if os.path.isdir(x) for e in os.scandir(x)), default=0.0)        # noqa: E731
    runs = [e.path for e in os.scandir(root) if e.is_dir() and os.path.isdir(os.path.join(e.path, "games"))] if os.path.isdir(root) else []
    return max(runs, key=made, default=root)


class Page(screen.Page):
    """The screen of one run, or of the newest one below ``root``."""

    root = ""

    def do_GET(self):
        if self.root:
            self.folder = newest_run(self.root)
        path, _, query = self.path.partition("?")
        if path != "/state":
            return super().do_GET()
        ask = dict(x.split("=", 1) for x in query.split("&") if "=" in x)
        game = ask.get("game") if re.fullmatch(r"\d{1,8}", ask.get("game", "")) else None
        try:
            self.out(state(self.folder, game, int(ask["upto"]) if ask.get("upto", "").isdigit() else None))
        except (OSError, KeyError, ValueError):
            self.out({"error": "not here"}, code=404)


def page(port: int, folder: str = "", root: str = ""):
    """The page's server, on this computer only, or None: another one is on already."""
    from http.server import ThreadingHTTPServer

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), type("Here", (Page,), {"folder": folder, "root": root}))
    except OSError:
        return None
    server.daemon_threads = True
    return server


def watch(port: int, folder: str = "") -> int:
    """``./edwin screen``: the page follows the newest run, also the next ones, until Ctrl+C."""
    server = page(port, folder, "" if folder else os.path.join(home_folder(), "runs"))
    if server is None:
        print(f"NO: something answers at http://127.0.0.1:{port}/ already: the screen may be on in another terminal")
        return 1
    print(f"The screen: http://127.0.0.1:{server.server_address[1]}/ . It follows the newest turn or game. Ctrl+C ends it.", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


# ---- the turns -----------------------------------------------------------------------------------------------------------
class Turns(Game):
    """Any seat's turn, any number of them, from whatever lies on the table."""

    def __init__(self, s: Settings, table: RealTable, make, log: Log, live, say=print, ask=None, moves: bool = False, yes: bool = False):
        super().__init__(s, table, make, 0, log, live)
        self.say, self.type, self.moves, self.yes, self.told_rules, self.done = say, ask, moves, yes, set(), []
        self.start: dict = {}                                    # {cube: where the first photo had it}

    def path(self, kept: dict) -> str:
        return os.path.abspath(os.path.join(self.log.folder, *kept["file"].split("/")))

    def says_where(self, why: str):
        self.log.write("table", at=self.table.where(), unsure=self.table.unsure, why=why)

    # ---- the photo
    def photo(self, seat: int) -> tell.Turn:
        """This seat's photo, what it shows, and the turn its player gets."""
        t, can = self.table, self.table.cant_look(seat)
        self.say(f"\nTHE PHOTO, by arm {seat}'s camera")
        seen = t.see((seat,) if not can else t.eyes(), keep=True)
        if seat in t.failed or not t.photos:
            raise TableStopped(t.failed.get(seat) or can or "nobody gives a picture")
        cells = [p for p in B.CELLS if p not in t.lids]
        if any(seen[p] is None for p in cells):                  # another camera may see it
            first, fresh = dict(t.photos), dict(t._fresh)
            t.see([k for k in t.eyes() if k not in first])
            t.photos, t._fresh = first | t.photos, fresh
            seen = {p: v for p, v in put_together([x.seen for x in t.photos.values()]).items() if p not in t.lids}
        was = t.where()
        try:
            t.take(seen)
        except Refused as e:
            raise TableStopped(str(e)) from None
        self.taken = time.time()
        now = t.where()
        self.start = self.start or dict(now)
        if self.done and sorted((p, colour_of(c)) for c, p in was.items()) != sorted((p, colour_of(c)) for c, p in now.items()):
            self.say("Since the last turn something has changed on the table: from here on it's as in this photo.")
        self.says_where(f"arm {seat}'s photo")
        n = self.n + 1
        for k, ph in t.photos.items():
            kept = self.log.picture(ph.rgb, f"{n:02d}-seat{k}-camera.png")
            self.say(f"   kept: {self.path(kept)}" + ("" if k == seat else f" (arm {k}'s, it sees what arm {seat}'s can't)"))
        self.say("\n" + "\n".join(("   " + x).rstrip() for x in table_map(seen, t.lids).splitlines()) + f"\n   {cubes_in(seen)}")
        return self.look(seat)

    # ---- the question
    def question(self, turn: tell.Turn) -> tuple:
        """(the cell or plate it means, or None; what each call gave)."""
        seat, t = turn.seat, self.table
        blind = sorted(p for p in t.unsure if p in B.CELLS)
        if blind:
            raise TableStopped(f"nobody can tell what's in {', '.join(blind)}, so nobody could say if it's free: the LLM isn't asked. Look at the photo: what lies there?")
        p = self.players[seat]
        about = p.about() if hasattr(p, "about") else None
        self.say(f"\nTHE LLM, for arm {seat}: {self.models[seat]}" + (f", {about['runtime']}, {about['price'] if about['price'] == 'free' else 'dollars a million tokens: %g in, %g out' % tuple(about['price'])}"
                                                                     if about else ": a free player of this package, no LLM"))
        if turn.image is not None:
            self.say(f"   It gets this picture: {self.path(turn.kept['picture'])}\n   and these words:")
        else:
            self.say("   It gets these words, and no picture:")
        if seat not in self.told_rules:                          # the rules are the same at every turn
            self.told_rules.add(seat)
            self.say(block(turn.system))
            self.say("   |")
        self.say(block(turn.text))
        self.live(game=self.log.name, seats=[seat], doing="thinks", pictures=self.pictures)
        asked = time.time()
        if about and not getattr(p, "dry", False):
            self.say(f"   Asked. It has {self.s.wait:g} s to answer.")
        choice, calls = games.ask(self.told[seat], p, turn)
        for k, c in enumerate(calls):
            took = f", after {c['seconds']:.0f} s" if "seconds" in c else ""
            self.say(f"   {'It answered' if not k else 'Asked again, it answered'}{took}" + (" (a dry run: nothing was sent, a free player stands in)" if c.get("dry") else "") + ":")
            if c.get("thought"):
                self.say(block("(thinking) " + c["thought"]))
            self.say(block(c["text"]))
            if c.get("refused"):
                self.say(f"   That can't be used: {c['refused']}.")
        self.seconds_asked = time.time() - asked
        return choice, calls

    def means(self, seat: int, choice: str) -> str:
        s = self.told[seat]
        if s.game == "meeting":
            return f"the plate {tell.plate_name(s, seat, choice)}, {B.PLATES[choice][seat]} for this arm's cube"
        return f"{choice}" + ("" if s.cells == "shared" else f", its own {tell.say_cell(s, seat, choice)}")

    # ---- the move
    def plan(self, seat: int, choice: str):
        """(what comes of the choice by the rules, the planned move or None, in words)."""
        t = self.table
        if choice is None:
            return INVALID, None, "No valid answer: nothing moves. In a game that costs the turn."
        pocket, at = choice, {p: c for c, p in t.at.items()}
        if self.s.game == "meeting":
            pocket = B.PLATES[choice][seat]
            mine = [at[spots[seat]] for spots in B.PLATES.values() if spots[seat] in at]
            if pocket in at:
                return PLACED, None, f"A cube stands there already: {a_cube(colour_of(at[pocket]))} in {pocket}. Nothing has to move."
            choices = t.carriers(mine[0], pocket) if mine else t.mover.choices(seat, pocket, t.at)
        elif pocket in at:
            return TAKEN, None, f"{pocket} is taken, by {a_cube(colour_of(at[pocket]))}: nothing moves. In a game that costs the turn."
        else:
            choices = t.mover.choices(seat, pocket, t.at)
        if not choices:
            raise TableStopped("no cube is waiting in a row: put one in and start again" if not any(p in B.WAITING for p in at) else
                               f"no arm takes a waiting cube to {pocket}")
        p = t.think(choices, pocket, check=True)
        whose = "" if p.arm == seat else f" (arm {seat} only decides)" if seat == 1 else f" (arm {seat} can't bring it there)"
        more = " Its camera goes round on the way: there's no other." if p.way.spins else ""
        if not self.comes_back(p):
            more += f" But no arm that's there can take it back from {p.end}: the reset will leave that to you."
        return PLACED, p, (f"Arm {p.arm}{whose} takes the {colour_of(p.cube)} cube from {p.start} and puts it in {p.end}: about {p.seconds:.0f} s. The whole way is checked: "
                           f"it keeps clear of the other cubes, the table and the other arms.{more}")

    def comes_back(self, p) -> bool:
        """Once it's there, can an arm that's here take it home again? At the end of its reach a hand puts down what it can't take back: it may lean farther."""
        t, at = self.table, self.table.at
        t.at = {**at, p.cube: p.end}
        try:
            t.think(t.carriers(p.cube, p.start), p.start)
            return True
        except TableStopped:
            return False
        finally:
            t.at = at

    def enter(self, arm: int) -> bool:
        """May this arm move now?"""
        if self.yes:
            return True
        return not self.type(f"   Nobody within reach? Enter: arm {arm} MOVES. Anything else, then Enter: it doesn't. ").strip()

    def still_so(self, seat: int) -> str:
        """After a wait: what has changed since the photo, or ''."""
        if time.time() - self.taken < AGAIN:
            return ""
        t = self.table
        eye = seat if not t.cant_look(seat) else next(iter(t.eyes()), None)
        if eye is None:
            return "no camera looks any more"
        seen = t.see((eye,))
        if eye in t.failed:
            return t.failed[eye]
        self.taken = time.time()
        return in_words(differences(seen, t.at, t.lids))

    def after(self, seat: int, p) -> dict:
        """The photo after a move: is the cube there, and everything else as it was?"""
        t = self.table
        eye = next((k for k in (seat, p.arm, *t.eyes()) if not t.cant_look(k)), None)
        if eye is None:
            self.say("   No photo after it: no camera looks any more.")
            return {"agrees": None}
        seen = t.see((eye, *(k for k in t._after if k != eye)), after=True)
        if not t.photos:
            self.say(f"   No photo after it: {t.failed[eye]}")
            return {"agrees": None, "why": t.failed[eye]}
        eye = eye if eye in t.photos else next(iter(t.photos))
        kept = self.log.picture(t.photos[eye].rgb, f"{self.n + 1:02d}-seat{eye}-after.png")
        wrong, unread = differences(seen, t.at, t.lids), [k for k in (p.start, p.end) if seen.get(k) is None]
        self.say(f"\nTHE PHOTO AFTER, by arm {eye}'s camera\n   kept: {self.path(kept)}")
        if wrong or unread:
            self.say(f"   It does NOT agree: {in_words(wrong, unread)}.")
        else:
            self.say(f"   It agrees: {a_cube(colour_of(p.cube))} is in {p.end}, {p.start} is empty, and nothing else has changed.")
        return {"agrees": not wrong and not unread, "picture": kept, "wrong": wrong, "unread": unread, "by": eye}

    def play(self, turn: tell.Turn, choice, calls, rounds: dict) -> bool:
        """From an answer to the cube in its place. False: stop here."""
        seat, more, go_on = turn.seat, dict(rounds), True
        if choice is not None:
            self.say(f"   It means {self.means(seat, choice)}.")
        self.say(f"\nTHE MOVE, for arm {seat}")
        try:
            out, p, words = self.plan(seat, choice)
        except TableStopped as e:
            self.say(f"   {e.reason}")
            self.record(turn, choice, calls, PLACED, moved={"stopped": e.reason}, **more)
            return False
        self.say(f"   {words}")
        if p is None:
            more["moved"] = None
            if self.moves:
                self.past[seat].append((choice, out))
        elif not self.moves:
            more["moved"] = "nothing moved: it was only asked"
            self.say("   Nothing has moved." + ("" if self.step == "ask" else " To move it: the same line with --go."))
        else:
            self.live(game=self.log.name, seats=[seat], doing="moves", to=p.end, arm=p.arm, pictures=self.pictures)
            changed = "" if self.enter(p.arm) else None
            if changed is None:
                more["moved"], go_on = "nothing moved: somebody said no", False
                self.say("   It doesn't move.")
            elif changed := self.still_so(seat):
                more["moved"], go_on = f"nothing moved: {changed}", False
                self.say(f"   It doesn't move: since the photo, {changed}. Start the turn again.")
            else:
                try:
                    more["moved"] = vars(self.table.play_out(p))
                except TableStopped as e:
                    self.record(turn, choice, calls, out, moved={"stopped": e.reason}, **more)
                    raise
                self.say(f"   Done, in {more['moved']['seconds']:.0f} s.")
                self.past[seat].append((choice, out))
                self.done.append(p)
                more["after"] = self.after(seat, p)
                go_on = more["after"]["agrees"] is True
        self.record(turn, choice, calls, out, **more)
        return go_on

    def one(self, seats: list, step: str, rounds: int) -> bool:
        """One seat's turn, or the four seats' round of Meeting point: they look and answer before a cube moves. False: stop here."""
        self.step = step
        turns = [self.photo(k) for k in seats]
        if step == "photo":
            return True
        self.before = self.table.where()
        got = [(t, *self.question(t)) for t in turns]
        return all(self.play(t, choice, calls, {"round": rounds} if self.s.game == "meeting" else {}) for t, choice, calls in got)


# ---- the command ----------------------------------------------------------------------------------------------------------
def typed(question: str) -> str:
    """What somebody at the keyboard types, once the question is there. Nobody there: that's a no."""
    if too_early():
        print("(what was typed before this question doesn't count)", flush=True)
    try:
        return input(question)
    except EOFError:
        print("(nobody at the keyboard: that's a no)", flush=True)
        return "no"


def too_early() -> bool:
    """Takes away the lines that wait in the terminal: an Enter pressed twice, or while the LLM was thinking, would be a yes to something nobody has
    read yet, and the arm would move. Something typed without its Enter stays: an early "n" must not become a yes."""
    some = False
    with contextlib.suppress(OSError, ValueError, AttributeError):           # no terminal, or not one that can say what waits in it
        while sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0] and os.read(sys.stdin.fileno(), 4096):
            some = True
    return some


def wanted(words: list, seat: int | None) -> tuple:
    """(the step, the seats or None for all that can) from what's typed after ``turn``."""
    step, seats = None, [seat] if seat else []
    for w in [x for word in words for x in word.replace(",", " ").split()]:
        if w in STEPS and step is None:
            step = w
        elif w in ("1", "2", "3", "4"):
            seats.append(int(w))
        elif w != "all":
            raise SystemExit(f"turn: {w}? First photo, ask or move (or nothing: all of it), then an arm's number, or all")
    return step or "move", list(dict.fromkeys(seats)) or None


def settings(a, step: str) -> Settings:
    kw = {f.name: getattr(a, f.name) for f in fields(Settings) if hasattr(a, f.name)}
    kw |= {"table": "edwin_real.table:RealTable", "arm1": "helped", "jobs": 1, "games": 1, "first": 0, "rotate": "no"}
    if step == "photo":                                          # nobody is asked: no model is needed
        kw["team"] = "follower"
    kw["models"] = free_llm.models_file(kw.get("models", "models.ini"))
    return Settings(**kw)


def prices(s: Settings, log: str, say=print):
    """After a dry run: what one turn of each model costs."""
    from fourarms import llm

    rows = read(log)
    ids, seen = {x["seat"]: x.get("id") for x in rows if x["kind"] == "seat"}, {}
    for x in rows:
        for c in x.get("calls", ()) if x["kind"] == "turn" else ():
            if c.get("dry"):
                seen.setdefault(ids[x["seat"]], []).append(c)
    if not seen:
        return say("\nNobody would be called: this team has no LLM.")
    say("\nWHAT IT COSTS. Nothing was sent.")
    for name, calls in seen.items():
        m = llm.model(name, s.models)
        t_in = max(c["letters"] / 4 + c["pictures"] * (m.picture_tokens or 1300) for c in calls)
        if m.is_free:
            say(f"   {name} is free: about {t_in:,.0f} tokens in for one turn.")
            continue
        most = max(c["most_usd"] for c in calls)
        say(f"   One turn of {name}: about ${m.cost(t_in, 300):.4f} ({t_in:,.0f} tokens in, 300 out), never more than ${most * (1 + s.ask_again):.4f}: its longest answer, asked twice. "
            f"{m.price[0]:g} and {m.price[1]:g} dollars a million tokens, as {os.path.basename(s.models)} has it: check that.\n"
            f"   To ask it for real, the same line with --budget {max(0.01, round(most * (1 + s.ask_again) * 1.5 + 0.005, 2)):g} instead of --dry-run.")


def who_plays(t: RealTable, seats: list | None, step: str, s: Settings) -> list:
    """The seats that can have their turn now, in the order of play. Raises ``SystemExit``: one that was asked for can't."""
    out = []
    for k in B.SEATS if seats is None else seats:
        why = t.cant_look(k) if s.see == "picture" or step == "photo" else "" if t.eyes() else "no camera looks"
        if not why and step != "photo":
            hands = {a: t.cant_move(a) for a in t.mover.hands(k)}
            if all(hands.values()) and (step == "move" or k not in t.links):
                why = "; ".join(hands.values())
        if why and seats is not None:
            raise SystemExit(f"NO: arm {k} can't have its turn now. {why}")
        if why:
            t.say(f"Arm {k}'s turn is left out: {why}")
        else:
            out.append(k)
    if not out:
        raise SystemExit("NO: nobody can have a turn now. What's missing is above")
    return [k for k in B.SEATS if k in out] if seats is None else out


def run(a) -> int:
    """``./edwin turn``."""
    step, seats = wanted(a.words, a.seat)
    say = lambda x: print(x, flush=True)                                                                     # noqa: E731
    try:
        s = settings(a, step)
    except ValueError as e:
        raise SystemExit(f"turn: {e}") from None
    moves = bool(a.go and step == "move" and not a.dry_run)
    make, money = games.makers(s, a.dry_run)                     # a wrong name, a missing key or price: said before any arm is connected
    if not a.dry_run:
        free_llm.must_be_on(s)
    out = a.out or os.path.join(home_folder(), "runs", time.strftime("%Y%m%d-%H%M%S-turn"))
    if os.path.exists(os.path.join(out, "games")):
        raise SystemExit(f"{out} has a run already. Another folder: --out")
    say(("Pretend arms and cameras: nothing real. " if a.pretend else "The real arms and cameras. ")
        + ("An arm moves only after your Enter." if moves and not a.yes else "ARMS MOVE WITHOUT ASKING (--yes)." if moves else "Nothing moves."))
    t = RealTable(s.game, s.plates, True, Setup(not a.pretend, a.speed, True, True, os.path.join(out, "arms"), say, a.pretend_seed, some=True, moves=moves,
                                                at=pretend_cubes(a.pretend_cubes), ask=typed))
    server, code, log = None, 1, None
    try:
        say(who_is_there(t))
        for arm in mend.stopped(t):
            if moves:
                mend.bring_back(t, arm, typed, a.yes)
            else:
                say(f"Arm {arm} was stopped in the middle of something" + (f": {mend.in_words(n)}" if (n := mend.noted()) and n["arm"] == arm else "")
                    + ". It stays there: nothing moves here. ./edwin reset --go brings it back")
        seats = who_plays(t, seats, step, s)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as f:
            json.dump({"settings": s.dict(), "package": games.__version__, "dry": a.dry_run, "turns": True}, f, indent=1)
        log = Log(out, "0000")
        g = Turns(s, t, make, log, Live(out), say, typed, moves, a.yes)
        g.head()
        if a.page and (server := page(a.port, out)):
            threading.Thread(target=server.serve_forever, daemon=True).start()
            say(f"To watch it: http://127.0.0.1:{server.server_address[1]}/")
        groups = [seats] if s.game == "meeting" else [[k] for k in seats]
        many = len(groups) if a.turns is None else -(-a.turns // (len(seats) if s.game == "meeting" else 1))
        code = 0
        for k in range(many):
            group = groups[k % len(groups)]
            say(f"\n{'=' * 20} " + (f"turn {k + 1} of {many}: arm {group[0]}" if len(group) == 1 else f"round {k + 1} of {many}: arms {', '.join(map(str, group))}") + f" {'=' * 20}")
            if not g.one(group, step, k + 1):
                code = 1 if g.moves else 0
                break
        if a.reset and code == 0:
            from edwin_real import reset

            code = reset.at_the_end(t, g, a.yes, say, a.any_row)
    except (TableStopped, Refused) as e:
        say(f"\nIt stopped here: {e}")
        say("Next: ./edwin reset --go finds out how things are, and puts them right." if t.broken else "Nothing was moving.")
        code = 1
    except Stop as e:
        say(f"\nThe LLM gave no answer: {e}\nNothing was moving.")
        code = 1
    except KeyboardInterrupt:
        say("\n" + stopped_by_hand(t))
        code = 130
    finally:
        if log is not None:
            log.write("outcome", status="stopped", error="turn", reason=NO_GAME, success=False)
        if server:
            server.shutdown()
            server.server_close()
        t.close()
    if log is not None and any(x["kind"] == "turn" for x in read(log.path)):
        if a.dry_run:
            prices(s, log.path, say)
        say(f"\nAll of it, word for word and picture by picture: {os.path.abspath(screen.show(out))}")
    if money.calls and not a.dry_run:
        say(f"{money.calls} call{'s' * (money.calls != 1)}, ${money.spent:.4f} spent" + (f" of ${s.budget:g}" if s.budget else ""))
    return code


def stopped_by_hand(t: RealTable) -> str:
    """After Ctrl+C: does an arm hold somewhere on its way?"""
    with contextlib.suppress(Exception):
        if held := mend.stopped(t):
            return (f"Stopped by Ctrl+C. Arm {held[0]} holds where it was, and stays there. Next: ./edwin reset --go finds out how things are, brings it back, "
                    "and puts the cubes right.")
        return "Stopped by Ctrl+C. Every arm stands where it was."
    return "Stopped by Ctrl+C. An arm doesn't answer. Next: ./edwin doctor, then ./edwin reset --go"


def pretend_cubes(text: str) -> dict | None:
    """{cube: pocket} from ``4-1 2-3 C3=blue``: a cube in a row has that row's colour. Empty: all 20 home."""
    if not text:
        return None
    out = {}
    for w in text.replace(",", " ").split():
        p, _, colour = w.partition("=")
        colour = colour or (B.COLOUR[int(p[0])] if p in B.WAITING else "")
        if p not in B.POCKETS or colour not in ("orange", "blue"):
            raise SystemExit(f"--pretend-cubes: {w}? A pocket of a row (4-1), or any pocket and its colour (C3=blue)")
        free = [c for c in B.CUBES if colour_of(c) == colour and c not in out]
        out[next((c for c in free if B.HOME[c] == p), free[-1])] = p
    return out


def arguments(c, settings_parser):
    """The options of ``./edwin turn``."""
    import argparse

    c.add_argument("words", nargs="*", metavar="photo|ask|move, arm", help="how far it goes: photo, ask (+ the LLM), move (+ the move, the default). Then an arm's number, several, "
                   "or all (the default): each that can, in the order 2, 4, 3, 1")
    c.add_argument("--go", action="store_true", default=argparse.SUPPRESS, help="an arm may move, after Enter. Without it nothing does")
    c.add_argument("--speed", type=float, default=argparse.SUPPRESS, help="1, slow, to 4 (default here: 3)")
    c.add_argument("--pretend", action="store_true", help="on pretend arms and cameras")
    c.add_argument("--game", choices=("connect5", "meeting"), default="connect5", help="whose rules the LLM gets, and whose grid lies there (default: connect5)")
    c.add_argument("--turns", type=int, help="so many turns in a row, arm after arm (default: one each)")
    c.add_argument("--reset", action="store_true", help="after the turns: every cube back in its own pocket, as ./edwin reset")
    c.add_argument("--any-row", action="store_true", help="with --reset: each cube back in the pocket it was taken from, whatever its colour. For a table with one colour, or an arm that's alone")
    c.add_argument("--yes", action="store_true", help="an arm moves without waiting for Enter")
    c.add_argument("--dry-run", action="store_true", help="the LLM isn't called: what one turn of it would cost")
    c.add_argument("--out", default="", help="the folder for its files (default: runs/ in the home folder)")
    c.add_argument("--port", type=int, default=8060, help="of the page to watch it on")
    c.add_argument("--no-page", dest="page", action="store_false", help="no page")
    c.add_argument("--model", dest="team", default=argparse.SUPPRESS, help="the same as --team: a model of models.ini, or a free player")
    c.add_argument("--pretend-seed", type=int, default=0, help="with --pretend: where the pretend arms truly stand")
    c.add_argument("--pretend-cubes", default="", metavar="'4-1 C3=blue'", help="with --pretend: where its cubes lie (default: all 20 home)")
    settings_parser(c, without=("game", "table", "arm1", "jobs", "games", "first", "rotate"))
    c.set_defaults(patience=2, wait=120.0)
