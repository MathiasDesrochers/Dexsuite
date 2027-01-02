"""For a video: the cubes that are there go onto the board one by one, then home again, filmed by the table's own camera. No LLM, no game.

    ./edwin show                                   # on pretend arms: nothing real
    ./edwin show --missing D                       # the piece of the grid that isn't there: its cells stay empty
    ./edwin show --white 3-3 --go --yes            # the real arms. --white: where the white cube waits, the cameras can't tell it from the grid
    ./edwin show --back --go --yes                 # only bring home what an earlier one left on the board

Each arm starts with the cubes on the left of its row, ``--each`` of them. Arm 1 doesn't move: arms 2 and 3 take its cubes. Every move, there and back,
is worked out before the first one. Then one arm moves at a time, and after each move one of the cameras looks if the cube went where it should; if not, it stops.

The film is the table camera's, in the folder that's said at the end: ``film.mp4`` as it was, ``fast.mp4`` without the waits and ``--faster`` times as fast.
Where every cube is is kept (``show.json`` in the home folder): after a stop, ``--back`` goes on from there.
"""

from __future__ import annotations

import contextlib
import glob
import json
import math
import os
import time

from edwin_real import home_folder, mend, partgrid
from edwin_real.driver import ArmError
from edwin_real.guards import Refused
from edwin_real.table import HANDS, RealTable, Setup
from edwin_real.webcam import CameraError
from fourarms import board as B
from fourarms import plan
from fourarms.tables import TableStopped

ORDER = (2, 4, 3, 1)             # whose cube is next
TAKES = {"1-1": 2, "1-2": 2, "1-3": 3, "1-4": 3, "1-5": 3}       # arm 1's cubes: which arm
LED = 0.6                        # s of film kept before and after each move
WARM = 2.0                       # s of film before the first move


def _file(go: bool) -> str:
    """Where every cube is. A pretend show has its own: it never writes over what a real one left."""
    return os.path.join(home_folder(), "show.json" if go else "show_pretend.json")


def starts(each: int) -> dict:
    """{cube: its pocket}: the first ``each`` of every row, from its arm's left."""
    return {c: p for c, p in B.HOME.items() if int(p[-1]) <= each}


def hand(pocket: str) -> int:
    """The arm that moves the cube of this waiting pocket."""
    return TAKES.get(pocket, int(pocket[0]))


def cells(at: dict, pieces: str, white: str = "") -> dict:
    """{cube: cell}: every cube to a cell of the pieces that are there, as near as can be to its arm and its pocket. The white one to the middle."""
    free = [c for c in B.CELLS if partgrid.piece_of(c) in pieces]
    if len(free) < len(at):
        raise SystemExit(f"{len(at)} cubes and {len(free)} cells on the pieces that are there: fewer cubes (--each)")
    out = {}
    for c, p in at.items():
        if p == white and "C3" in free:
            out[c] = "C3"
            free.remove("C3")
    cost = {(c, f): math.dist(B.BASES[hand(at[c])][:2], B.POCKETS[f]) + math.dist(B.POCKETS[at[c]], B.POCKETS[f]) for c in at for f in free}
    for c in (c for c in at if c not in out):
        out[c] = min(free, key=lambda f: cost[c, f])
        free.remove(out[c])
    for _ in range(50):                                          # two cubes change cells, or one takes a free one, as long as that's shorter
        better = False
        mine = [c for c in out if at[c] != white or out[c] != "C3"]
        for i, a in enumerate(mine):
            for b in mine[i + 1:]:
                if cost[a, out[b]] + cost[b, out[a]] < cost[a, out[a]] + cost[b, out[b]] - 1e-6:
                    out[a], out[b], better = out[b], out[a], True
            for f in list(free):
                if cost[a, f] < cost[a, out[a]] - 1e-6:
                    free[free.index(f)], out[a], better = out[a], f, True
        if not better:
            break
    return out


def turns(at: dict) -> list:
    """The cubes, one of each row after the other."""
    rows = {s: [c for c, p in at.items() if p.startswith(f"{s}-")] for s in ORDER}
    return [rows[s][k] for k in range(B.N) for s in ORDER if k < len(rows[s])]


def steps(t: RealTable, at: dict, to: dict, back: dict, say) -> list:
    """[(cube, arm, pocket)], the whole show, each one's way found once, in the order they'll come. A cell with no way to it is changed for a free one."""
    there, now, out = [c for c in turns({**back, **at}) if c in to], dict(at), []
    free = [c for c in B.CELLS if partgrid.piece_of(c) in t.show_pieces and c not in to.values()]

    def way(c, pocket):
        w = t.mover.planner(hand(back[c])).way(c, pocket, now, touch=t.s.touch)
        if w.spins:
            say(f"  {c}, {now[c]} to {pocket}: the camera goes round, there's no other way")
        return w

    for c in there:
        for pocket in (to[c], *sorted(free, key=lambda f: math.dist(B.POCKETS[f], B.POCKETS[to[c]]))):
            try:
                way(c, pocket)
                was, now[c] = now[c], pocket
                try:
                    way(c, back[c])                              # and home again from there
                except plan.NoWay:
                    now[c] = was
                    raise
            except plan.NoWay as e:
                why = str(e)
                continue
            if pocket != to[c]:
                free.remove(pocket)
                free.append(to[c])
            out.append((c, hand(back[c]), pocket))
            break
        else:
            raise SystemExit(f"no way for {c} from {now[c]}: {why}")
    for c in reversed(there or [c for c in turns(back) if at.get(c) != back[c]]):
        if now[c] == back[c]:
            continue
        try:
            way(c, back[c])
        except plan.NoWay as e:
            raise SystemExit(f"no way home for {c} from {now[c]}: {e}") from None
        now[c] = back[c]
        out.append((c, hand(back[c]), back[c]))
    return out


def held(t: RealTable) -> str:
    """After Ctrl+C: what's next."""
    with contextlib.suppress(Exception):
        if x := mend.stopped(t):
            return (f"Arm {x[0]} holds where it was. Next: ./edwin --seat {x[0]} --camera --go home, its cube back by hand to where it took it, then ./edwin show --back --go")
    return "Next, once every arm waits: ./edwin show --back --go"


class Look:
    """One of the arms' cameras, after every move: is the cube where it should be? One that shares a slow cable with the table's camera would freeze the film."""

    def __init__(self, t: RealTable, white: str, say):
        self.t, self.white, self.say, self.seat = t, white, say, None
        if not t.s.pictures:
            return
        shared = set()
        if t.s.go:
            from edwin_real import camfind

            found = {f.seat: f for f in camfind.find()}
            if (w := found.get("table")) is not None:
                shared = {k for k, f in found.items() if k != "table" and f.slow and f.hub == w.hub}
        self.seat = next((k for k in (4, 2, 3) if k not in shared and not t.cant_look(k)), None)
        say(f"arm {self.seat}'s camera looks after each move" if self.seat else "no arm's camera can look: nobody checks the moves but you")

    def wrong(self, full, empty) -> list:
        """What's surely not so: a pocket that should have a cube and is empty, or the other way round."""
        if self.seat is None:
            return []
        seen = self.t.see((self.seat,))
        if self.failed():
            return []
        return [f"{p} is empty" for p in full if p not in self.white and seen.get(p) == ""] + [f"there's a cube in {p}" for p in empty if seen.get(p)]

    def failed(self) -> bool:
        if why := self.t.failed.get(self.seat):
            self.say(f"(the photo says nothing: {why})")
        return bool(why)


class Filming:
    """The table's camera, filming. Nothing on a pretend table, or without it: the show goes on."""

    def __init__(self, folder: str, go: bool, say):
        self.folder, self.say, self.moves, self.cams = folder, say, [], None
        if not go:
            return
        from edwin_real.cameras import Cameras

        try:
            self.cams = Cameras(("table",), say=say).start()
            if self.cams.state()["table"]["state"] != "on":
                raise CameraError("it gives no picture")
            self.cams.film(folder, ("table",))
            time.sleep(WARM)
            say("the table's camera films")
        except (CameraError, KeyError) as e:
            say(f"NO FILM: the table's camera: {e}")
            self.close()

    @contextlib.contextmanager
    def move(self):
        t0 = time.time()
        try:
            yield
        finally:
            self.moves.append((t0 - LED, time.time() + LED))

    def close(self):
        if self.cams is not None:
            time.sleep(1.0)
            self.cams.film(None)
            time.sleep(1.0)
            self.cams.close()
            self.cams = None


def faster(folder: str, moves: list, times: float, fps: int = 30, out: str = "fast.mp4") -> str:
    """The films of ``folder`` as one, only while an arm moves, ``times`` as fast."""
    import av

    made, last, shown = None, None, -1
    path = os.path.join(folder, out)
    parts = sorted(glob.glob(os.path.join(folder, "camera_table_*.mp4")), key=os.path.getmtime)
    done = 0.0                                                   # s of moves before the one that's read
    k = 0
    for part in parts:
        with open(part[:-4] + ".times") as f:
            walls = [float(x) for x in f]
        with av.open(part) as film:
            for wall, frame in zip(walls, film.decode(video=0)):
                while k < len(moves) and wall > moves[k][1]:
                    done += moves[k][1] - moves[k][0]
                    k += 1
                if k == len(moves):
                    break
                if wall < moves[k][0]:
                    continue
                at = int((done + wall - moves[k][0]) / times * fps)
                if at <= shown:
                    continue
                if made is None:
                    made = av.open(path, "w", options={"movflags": "faststart"})
                    s = made.add_stream("libx264", rate=fps, options={"preset": "slow", "crf": "20"})
                    s.width, s.height, s.pix_fmt = frame.width, frame.height, "yuv420p"
                img = frame.reformat(format="yuv420p")
                while shown < at:                                # a hole in the film: the picture stays
                    shown += 1
                    img.pts, img.time_base = shown, s.codec_context.time_base
                    for p in s.encode(img):
                        made.mux(p)
                last = img
    if made is None:
        return ""
    for p in s.encode():
        made.mux(p)
    made.close()
    return path if last is not None else ""


def run(a) -> int:
    say = lambda x: print(x, flush=True)                                                                     # noqa: E731
    back, white = starts(a.each), a.white
    if white and white not in back.values():
        raise SystemExit(f"--white {white}: the cubes wait in {', '.join(back.values())}")
    at = dict(back)
    if a.back:
        try:
            with open(_file(a.go)) as f:
                kept = json.load(f)
        except (OSError, ValueError):
            raise SystemExit("nothing to bring back: no show was stopped here") from None
        at, back, white = kept["at"], kept["home"], kept["white"]
    folder = a.out or os.path.join(home_folder(), "shows", time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(folder, exist_ok=True)
    say("the real arms" if a.go else "(pretend arms: nothing real. --go for the real ones)")
    t = RealTable("connect5", setup=Setup(a.go, a.speed, a.look, False, os.path.join(folder, "arms"), say, a.pretend_seed, some=True, at=at, feel=a.feel))
    film, n, code, t0 = None, 0, 1, time.time()
    try:
        t.at = dict(at)
        whites = {white} - {""}
        if no := [x for x in (t.cant_move(h) for h in HANDS) if x]:
            raise SystemExit("not started: " + "; ".join(no))
        look = Look(t, whites, say)
        if w := look.wrong([p for c, p in at.items()], [p for p in B.POCKETS if p not in at.values()]):
            raise SystemExit(f"not started: {'; '.join(w)}")
        t.show_pieces = "".join(x for x in (t._pieces or partgrid.WHOLE) if x not in a.missing)
        for h in HANDS:
            t._planner(h)
        say(f"{partgrid.in_words(t.show_pieces)}. Working out every move")
        todo = steps(t, at, {} if a.back else cells(at, t.show_pieces, white), back, say)
        for i, (c, h, p) in enumerate(todo, 1):
            say(f"  {i:2d}. arm {h}: {'the white cube' if back[c] == white else 'a cube'} to {p}")
        say(f"{len(todo)} moves, about {math.ceil(len(todo) / 2)} minutes. {time.time() - t0:.0f} s to work them out")
        if a.go and not a.yes:
            try:
                input("Hands off the table. Enter: it starts. Ctrl+C stops the arm that moves, and holds it ")
            except EOFError:
                raise SystemExit("nobody typed Enter: nothing moved (--yes starts without it)") from None
        film = Filming(folder, a.go, say)
        for c, h, p in todo:
            was = t.at[c]
            with film.move():
                t.play_out(t.think([(c, h)], p))
            whites |= {p} if was in whites else set()
            n += 1
            with open(_file(a.go) + ".new", "w") as f:
                json.dump({"at": t.at, "home": back, "white": next((t.at[x] for x in back if back[x] == white), "") if white else ""}, f)
            os.replace(_file(a.go) + ".new", _file(a.go))
            if w := look.wrong([p], [] if was in whites else [was]):
                raise TableStopped(f"after {c} to {p}, in arm {look.seat}'s photo: {'; '.join(w)}. Put the cube in {p}, or what's left back by hand, then ./edwin show --back")
            whites -= {was} - set(t.at.values())
            say(f"{n} of {len(todo)}: {was} to {p}")
        code = 0
    except (TableStopped, Refused, ArmError, CameraError) as e:
        say(f"stopped after {n} moves: {e}")
    except KeyboardInterrupt:
        code = 130
        say(f"Ctrl+C after {n} moves. {held(t)}")
    finally:
        if film is not None:
            film.close()
        t.close()
    say(f"{n} moves in {(time.time() - t0) / 60:.1f} minutes")
    if film is not None and a.go:
        with open(os.path.join(folder, "moves.json"), "w") as f:
            json.dump(film.moves, f)
        say(f"the film: {faster(folder, film.moves, a.faster) or 'none'}, and as it was, in {folder}")
    return code


def arguments(c):
    import argparse

    c.add_argument("--go", action="store_true", default=argparse.SUPPRESS, help="the real arms 2, 3 and 4")
    c.add_argument("--speed", type=float, default=argparse.SUPPRESS, help="1, slow, to 4 (default here: 3)")
    c.add_argument("--each", type=int, default=3, choices=range(1, 6), help="how many cubes each row has, from its arm's left (default 3)")
    c.add_argument("--missing", default="", help="the pieces of the grid that aren't there: " + ", ".join(f"{k} between {v}" for k, v in partgrid.PIECES.items())
                   + ", M the middle pocket. With photos they're found")
    c.add_argument("--white", default="", help="the pocket of the white cube, which goes to the middle")
    c.add_argument("--back", action="store_true", help="only bring home what a stopped one left")
    c.add_argument("--no-look", dest="look", action="store_false", help="no photo after each move")
    c.add_argument("--no-feel", dest="feel", action="store_false", help="don't ask the fingers if they hold the cube")
    c.add_argument("--faster", type=float, default=12.0, help="how many times as fast the film for showing is (default 12)")
    c.add_argument("--yes", action="store_true", help="it starts without an Enter")
    c.add_argument("--out", default="", help="the folder for the film (default: shows/ in the home folder)")
    c.add_argument("--pretend-seed", type=int, default=0, help="without --go: where the pretend arms truly stand")
