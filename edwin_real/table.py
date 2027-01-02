"""The printed grid with the real arms: one more table for the games of ``fourarms``, behind the same four calls as its text and its drawn ones.

    ./edwin play connect5 --team colours --games 2                 # pretend arms and cameras: nothing real
    ./edwin play connect5 --team colours --games 2 --go            # the real ones

Arms 2, 3 and 4 move, one at a time; arm 1 stands still with its power off, arms 2 and 3 move its cubes, and its camera (``eye.py``) watches the board.

The arms wait over the board, where their own cameras see it: a move starts and ends there, and a picture needs none.

**Before a game** arms 2, 3 and 4 each look at the board and at their own row, and arm 1's camera does too: the 20 cubes have to be in their own pockets
and the cells empty, or the game doesn't start and says which pocket is wrong. After it every cube is put back, and they look again.

**A move**: the board has to be where it was in arm 1's picture; the way is worked out whole, then checked by the guards, then played
(``move.play``). Whether the cube came along is told by a photo after it, since the real fingers can't tell (``mend.TELL``); pretend ones say it
themselves. If it's still in its pocket, it's tried once more; anything else stops the game and says which cube is where (``TableStopped``).
**A picture** for a player is checked too: a cube that isn't where the game has it stops the game.

**With what's there** (``Setup.some``, for ``turn`` and ``reset``): any of the arms, cameras and cubes, the cubes anywhere. Nothing is taken from memory:
``see`` looks, and ``take`` goes by what it saw. A pocket nobody can read counts as full. An arm that isn't there is where it was last seen, and the
guards keep away from it. ``cant_look`` and ``cant_move`` say in words what's missing, and what to type.
"""

from __future__ import annotations

import contextlib
import os
import re
import time
from dataclasses import dataclass

import numpy as np

from edwin_real import boardfind, eye, fingers, guards, home_folder, look, mend, move, partgrid
from edwin_real.driver import Arm, ArmError
from edwin_real.guards import Refused
from edwin_real.paths import Caps
from edwin_real.place import Place, kept, nominal, printed, told
from edwin_real.webcam import CameraError
from fourarms import board as B
from fourarms import plan
from fourarms.tables import Camera, Moved, Picture, Table, TableStopped

HANDS = (2, 3, 4)
NEAR_MARKS = 0.030, 3.0 * move.DEG          # m, rad: a hand's camera farther than that from where its marks have it: something is wrong with one of them
OFF_SHEET = 2.0                                # mm: a cube has 2.9 to each side in a pocket's mouth, and the arm needs some of it
GRID_MOVED = 4.0                            # mm: the grid has gone that far since an arm first looked at it: its pockets aren't where the arm goes
RATE = float(os.environ.get("EDWIN_PRETEND_RATE", 10))       # how much faster than real time the pretend arms live
BESIDES = 2.0                               # s: what a part of a move takes besides its motion: the fingers, and coming to rest


@dataclass
class Setup:
    """What ``./edwin play`` asks for."""

    go: bool = False             # the real arms. Without it: pretend arms and cameras, the same code
    speed: float = 3.0           # 1, slow, to 4
    pictures: bool = True        # False: nobody looks, arm 1's camera doesn't have to be placed, a person vouches for the 20 cubes
    strict: bool = True          # False: a cube that a picture shows elsewhere is said, and the game goes on
    logs: str = ""               # the folder of the arms' own logs
    say: object = print
    seed: int = 0                # pretend: where things truly are
    some: bool = False           # True: with the arms, the cameras and the cubes that are there, wherever they are. False: a game's table, all of it
    moves: bool = True           # False: no arm can move, its link lets nothing through that moves it
    at: dict | None = None       # pretend: {cube: pocket, or where its middle is (mm)}, where the cubes truly lie. None: all home
    touch: bool = False          # True: after the drop the closed fingers tap the cube, in case it stands crooked (1 Jan: nobody wants the poke)
    feel: bool = True            # False: the fingers aren't asked if they hold the cube, and no photo is taken instead: who wants it so looks himself
    ask: object = None           # f(question) -> what somebody at the arms typed. None: nobody is there to ask


@dataclass
class Photo:
    """One look at the table: ``seen``: {pocket: what's in it, None: can't be told from there}."""

    seat: int
    rgb: np.ndarray
    found: boardfind.Found
    seen: dict
    odd: str = ""              # the grid's pieces whose plastic has a cube's colour, once somebody looked for that (``reset.loose``)


@dataclass
class Planned:
    """A move worked out and checked whole by the guards, not played yet."""

    cube: str
    arm: int
    start: str
    end: str
    way: object
    seconds: float = 0.0         # about how long it takes, the fingers included
    lowest_mm: float = 0.0


def colour_of(cube: str) -> str:
    return B.colour(cube)


def _lens(glass) -> str:
    """Another reason for a grid that seems a few cm off: with the book's lens three real cameras came out up to 4 cm too high, with one 1 deg wider they didn't (2 Jan 2027)."""
    return "" if glass is not boardfind.BOOK else ". Or it's the lens: this camera hasn't said its own, and with the book's the grid can seem 4 cm off. rs-enumerate-devices -c has to list it"


def put_together(views: list) -> dict:
    """{pocket: "orange", "blue", "" or None} from several pictures: what any of them says, None if none says or two disagree."""
    out = {}
    for p in B.POCKETS:
        said = {v[p] for v in views if v.get(p) is not None}
        out[p] = said.pop() if len(said) == 1 else None
    return out


def differences(seen: dict, at: dict, lids=()) -> list:
    """[(pocket, what should be in it, what's seen)] where a picture surely shows something else. ``at``: {cube: pocket}."""
    should = {p: "" for p in B.POCKETS if p not in lids} | {p: colour_of(c) for c, p in at.items()}
    return [(p, should[p], seen[p]) for p in should if seen.get(p) is not None and seen[p] != should[p]]


def in_words(wrong: list, unseen=()) -> str:
    w = {"orange": "an orange cube", "blue": "a blue cube", "": "nothing"}
    out = [f"{p} should have {w[a]} and has {w[b]}" for p, a, b in wrong]
    if unseen:
        out.append(f"nobody can tell what's in {', '.join(unseen)}")
    return "; ".join(out)


def name_cubes(seen: dict, was: dict | None = None) -> dict:
    """{cube: pocket} from the colours seen, however many there are: who's who of one colour doesn't matter. One where ``was`` has it keeps its name, and
    so does one that's home. Raises ``Refused``: more of a colour than there are cubes."""
    at = {}
    for colour in ("orange", "blue"):
        where, mine = {p for p, v in seen.items() if v == colour}, [c for c in B.CUBES if colour_of(c) == colour]
        if len(where) > len(mine):
            raise Refused(f"the pictures show {len(where)} {colour} cubes, in {', '.join(sorted(where))}, and there are {len(mine)}: something else on the table has that colour")
        for known in (was or {}, B.HOME):
            for c in mine:
                if c not in at and known.get(c) in where:
                    at[c] = known[c]
                    where.discard(at[c])
        at |= dict(zip([c for c in mine if c not in at], sorted(where)))
    return at


def sort_cubes(seen: dict) -> dict | None:
    """The same for a full table. None: they aren't ten and ten, each in a pocket."""
    if any(v is None for v in seen.values()) or any(sum(v == c for v in seen.values()) != 10 for c in ("orange", "blue")):
        return None
    return name_cubes(seen)


class RealTable(Table):
    def __init__(self, game: str = "connect5", plates: str = "signs", helped: bool = True, setup: Setup | None = None, **_):
        self.s = s = setup or Setup()
        Caps.slow(s.speed)                                       # refuses a speed out of its range
        if not helped:
            raise SystemExit("the real arm 1 never moves: --arm1 helped")
        self.either = game == "either"                           # which game's grid lies there, with the lids or without, is found in the first picture
        self.game = "connect5" if self.either else game
        self.paper = printed()                                   # how large the sheet came out: on a smaller one the grey squares lie nearer to the middle
        self.grid, self.lids = partgrid.whole(self.game), B.LIDS if self.game == "meeting" else ()
        self._games = ("connect5", "meeting") if self.paper != 1.0 and game != "connect5" else ("connect5",)        # whose grid is looked for piece by piece
        self.at, self.broken, self.seconds, self._ways = {} if s.some else dict(B.HOME), "", {}, {}
        self.unsure, self.photos, self.failed = set(), {}, {}
        self.off, self.dark, self._cable = {}, {}, {}            # with what's there: {arm: why it doesn't answer}, {seat: why its camera is dark}, {arm: its cable}
        self.say, self._st, self.rows = s.say, contextlib.ExitStack(), []
        self.watch, self.first, self.hand_glass, self._built, self._fresh, self._after = None, {}, {}, {}, {}, {}
        self._pieces = None                                      # which of the grid's pieces lie there (``partgrid``). None: not known yet
        self._arm1_own = False                                   # on a smaller sheet: arm 1's own picture has said how it lies under the grid
        if s.logs:
            os.makedirs(s.logs, exist_ok=True)
        try:
            (self._real if s.go else self._pretend)()
            away = [] if s.some else [w for w in (move.away(a, self.links[a]) for a in HANDS) if w]
            if away:
                raise SystemExit("not started: " + "; ".join(away) + ". Each arm first: ./edwin --seat N --camera --go home")
            self.mover = plan.Mover(helped=True, bases={a: (p.pos, p.yaw) for a, p in self.places.items()} | {1: told(1)}, still=self._arm1())
            if s.some:                                           # a planner is made when its arm is asked for, around the others as they are then
                if s.pictures:
                    self._watch()
                return
            for a in HANDS:
                self._planner(a)
            if s.pictures:
                self._watch()
                self.check_home("before the first game")
            else:
                self.say("nobody looks: that the 20 cubes are in their own pockets, and the cells empty, is somebody's word")
        except BaseException as e:
            self.close()
            if isinstance(e, (Refused, ArmError, CameraError, TableStopped)):
                raise SystemExit(f"not started: {e}") from None
            raise

    # ---- who is there ------------------------------------------------------------------------------------------------
    def _real(self):
        from edwin_real import doctor, others, seats
        from edwin_real.__main__ import login

        word, self.places, serials = login(), {}, {}
        plug = doctor.gen3_serials(word)
        if self.s.some:
            return self._some(word, plug)
        for a in HANDS:                                          # all of it known before the first one is connected
            serials[a], self.places[a] = seats.serial_at("gen3_lite", a), kept(a)
            if serials[a] not in plug:
                raise SystemExit(f"not started: arm {a} doesn't answer. Run ./edwin doctor")
            if self.places[a] is None:
                raise SystemExit(f"not started: where arm {a} stands isn't known. Touch its marks first: ./edwin --seat {a} --go touch")
            if self.s.pictures and look.cable_seen(serials[a]) != "free":
                raise SystemExit(f"not started: nobody has seen what arm {a}'s camera cable does where it looks from. First: ./edwin --seat {a} --camera --go pose")
            self._cable[a] = "free"
        self.links = {a: x for a, x in self._st.enter_context(others.together(word, go=True, logs=self.s.logs or None, name="game", plug=plug, say=lambda *_: None)).items()
                      if a in HANDS}
        if self.s.pictures:
            if off := self._open_cameras((1, *HANDS)):
                raise SystemExit(f"not started: {'; '.join(off.values())}. Run ./edwin doctor")
            from edwin_real import camfind

            self.hand_glass = {a: camfind.glass(seats.serial_at("camera", a), self.cams.size(a) if hasattr(self.cams, "size") else (1280, 720))[0] for a in HANDS}

    def _some(self, word, plug):
        """The real arms and cameras that are there. Who isn't is asked for later (``cant_look``, ``cant_move``): one that isn't needed stops nothing."""
        from edwin_real import camfind, others, seats

        serial = {a: seats.serial_at("gen3_lite", a) for a in HANDS}
        self.places = {a: p for a in HANDS if (p := kept(a)) is not None}
        mend.still_lost(serial, plug)                            # one that was on its way when it was last heard, and doesn't answer: nobody knows where it is
        links = self._st.enter_context(others.together(word, go=self.s.moves, logs=self.s.logs or None, name="turn", plug=plug, say=lambda *_: None))
        self.links, self._cable = {a: x for a, x in links.items() if a in HANDS}, {a: look.cable_seen(serial[a] or "") for a in HANDS}
        for a in HANDS:
            if a not in self.links:
                last = others.last_seen().get(serial[a] or "", {})
                self.off[a] = f"arm {a} has no seat here: ./edwin seat {a}" if serial[a] is None else \
                    f"arm {a} doesn't answer: taken where it was last seen, {last.get('when', 'never')}. ./edwin doctor says why"
        if self.s.pictures:
            self.dark = self._open_cameras(tuple(k for k in (1, *HANDS) if seats.serial_at("camera", k)))
            size = lambda a: self.cams.size(a) if hasattr(self.cams, "size") else (1280, 720)                # noqa: E731
            self.hand_glass = {a: camfind.glass(seats.serial_at("camera", a), size(a))[0] for a in HANDS if a not in self.dark}

    def _open_cameras(self, mine: tuple) -> dict:
        """The cameras of these seats: their own program if it's on (``./edwin cameras``), else opened here. Two on one slow USB link freeze each other: then
        only one is on at a time. Returns {seat: why it gives nothing}, for the four."""
        from edwin_real import camfind
        from edwin_real import cameras as C

        there, one, out = C.Remote(), False, {}
        if on := bool(there.alive()):
            self.cams = there.start()
        else:
            found = {f.seat: f for f in camfind.find() if f.seat in mine}
            slow = {h: sorted(k for k, f in found.items() if f.slow and f.hub == h) for h in {f.hub for f in found.values()}}
            if one := any(len(x) > 1 for x in slow.values()):
                self.say(f"{'; '.join('Cameras ' + ' and '.join(map(str, x)) for x in slow.values() if len(x) > 1)}: together on one slow USB link, where they freeze each other. So only "
                         "one is on at a time, about 2 s a picture. ./edwin doctor says which cable")
                out = {k: f"camera {k}: not plugged in" for k in mine if k not in found}
            self.cams = C.Cameras(mine, one=one, modes=eye.modes((1,) if 1 in mine else ())).start()
        self._st.callback(self.cams.close)
        now = self.cams.state()
        state = {k: now.get(str(k), {"state": "not there"})["state"] for k in (1, *HANDS)}
        return {k: f"camera {k}: {x}" for k, x in state.items() if x != "on" and not (x == "off" and (on or one))} | out        # one at a time: off but for its picture

    def _pretend(self):
        from edwin_real import others, pretend
        from edwin_real.standin import StandIn

        rng = np.random.default_rng(self.s.seed)
        true, self.places = {}, {}
        for a in HANDS:                                          # an arm truly stands a little off where the board has it, and its marks say where to a millimetre
            n = nominal(a)
            true[a] = Place(a, n.pos + rng.uniform(-.006, .006, 3), n.yaw + rng.uniform(-.015, .015))
            self.places[a] = Place(a, true[a].pos + rng.uniform(-.0006, .0006, 3), true[a].yaw + rng.uniform(-.001, .001), 0.0, 0.0, "pretend", {1: [0.0, 0.0, 0.0]})
        self.cubes = pretend.Cubes(dict(B.HOME if self.s.at is None else self.s.at), true)
        body, pair = guards.make(camera=True).body, others.Pair(True)
        self.standins = {a: self._st.enter_context(StandIn(q=move.table_home(a), rate=RATE, serial=f"PRETEND-{a}")) for a in HANDS}
        for a, x in self.standins.items():
            x.grip = x._grip_to = 0.0
            self.cubes.join(a, x)
        self.arm1_q = eye.plan() + rng.uniform(-1, 1, 6) * move.DEG
        self.links, self._cable = {}, {a: "free" for a in HANDS}
        for a, x in self.standins.items():
            self.links[a] = self._st.enter_context(Arm(x.ip, ("a", "b"), guards.Guards(camera=True, body=body), go=self.s.moves, port=x.port, say=lambda *_: None,
                                                       log=os.path.join(self.s.logs, f"arm{a}.jsonl") if self.s.logs else None))
        for a, x in self.links.items():
            rest = {k: others.Seen(move.table_home(k), 0.0, ("marks", self.places[k].pos, self.places[k].yaw), others.KEEP_MARKS) for k in HANDS if k != a}
            rest[1] = others.Seen(self.arm1_q, 1.0, ("told", *told(1)), others.KEEP_TOLD, True, "pretend", plan.A.STRAIGHT)
            x.guards.others = others.Others(rest, (self.places[a].pos, self.places[a].yaw), pair, {k: y for k, y in self.links.items() if k != a})
        if self.s.pictures:
            from edwin_real.pretendcam import Eyes

            self.cams = Eyes(self.game, self.standins, true, self.cubes, self.arm1_q, self.s.seed)
            self.dark = {}

    def _arm1(self) -> np.ndarray:
        """How arm 1 stands, as the guards have it."""
        seen = [x.guards.others.arms.get(1) for x in self.links.values() if x.guards.others is not None]
        return next((s.q for s in seen if s is not None), plan.pose("left", 1))

    def _watch(self):
        """Arm 1's camera, from where somebody placed it. A pretend one is placed here, from its first picture."""
        take = lambda: self.cams.take(eye.SEAT)                                                             # noqa: E731
        if self.s.go:
            k = eye.kept()
            if self.s.some and (k is None or 1 in self.dark):
                return
            if k is None:
                raise SystemExit("not started: arm 1's camera isn't placed yet, and it takes a player's picture. Its power stays off, somebody stands it up: "
                                 "./edwin arm1. Or the same camera on a stand: ./edwin arm1 place --stand")
        else:
            p = eye.Placing()
            p.grids = partgrid.whole(), partgrid.whole("meeting")
            p.grid = self.grid
            for _ in range(5):
                says = p.see(take().rgb)
                if says.fits:
                    break
            else:
                raise SystemExit(f"not started: the pretend camera of arm 1 isn't placed: {'; '.join(says.words)}")
            k = p.keep(says, write=False)
        self.watch = eye.Watch(k, take, self.grid)
        if not self.s.some:
            self.watch.look()

    # ---- looking -----------------------------------------------------------------------------------------------------
    def _look(self, arm: int) -> tuple:
        """(the picture, ``Found``: where its camera was, what's in each pocket) by this arm's own camera, or by arm 1's."""
        if arm in self._fresh:                                   # taken and read a moment ago (``see``)
            return self._fresh.pop(arm)
        if arm == eye.SEAT:
            shot = self._arm1_looks()
            return shot.rgb, self.watch.kept.found, partgrid.inside(shot.rgb, self.watch.grid, self.watch.kept.found, self.watch.hidden)
        place = self.places.get(arm) or nominal(arm)
        shot, info = look.look(self.links[arm], place, lambda: self.cams.take(arm))
        if shot.began < info["stopped"]:
            raise Refused(f"arm {arm}'s picture began before the arm stood still")
        T, hide, glass = np.array(info["camera_at"]), fingers.hidden(look.OPEN), self.hand_glass.get(arm, boardfind.BOOK)
        try:
            f = self._find(shot.rgb, T, (2.0 * move.DEG, 0.015) if place.measured else (7.0 * move.DEG, 0.06), hide, glass)
        except boardfind.NotFound as e:
            raise Refused(f"arm {arm}'s camera doesn't see the grid where it should be: {e}{_lens(glass)}") from None
        away = eye._apart(T, f.T)
        if place.measured and (np.linalg.norm(away[:3]) > NEAR_MARKS[0] or np.linalg.norm(away[3:]) > NEAR_MARKS[1]):
            raise Refused(f"in arm {arm}'s picture the grid is {1000 * np.linalg.norm(away[:3]):.0f} mm and {np.linalg.norm(away[3:]) / move.DEG:.1f} degrees from where its "
                          f"marks have it: was the sheet, the grid or the arm moved? Touch its marks again{_lens(glass)}")
        self._grid_moved(arm, T, f.T)
        one = 1080 / f.size[1]
        self.hand_glass[arm] = boardfind.Glass(f.fov, (one * f.lens[0], one * f.lens[1]), 0.0005, 0.5)          # its zoom doesn't change
        return shot.rgb, f, partgrid.inside(shot.rgb, self.grid, f, hide)

    def _find(self, rgb, T, spread, hide, glass) -> boardfind.Found:
        """The grid in an arm's picture. As long as it isn't known if the lids are in, without them is tried first: nine pockets less show at once.
        With what's there (``some``), a part of the grid is enough: where a piece is missing, the sheet's own grey squares are the board."""
        why = got = None
        small = self.paper != 1.0 and self._pieces is None                       # how a smaller sheet lies under the grid isn't known yet: without that the camera is 2 cm off
        for grid in () if small else (self.grid, *([partgrid.whole("meeting")] if self.either else [])):
            try:
                got = grid, boardfind.find(rgb, grid, T, spread, hidden=hide, glass=glass, most=boardfind.LOOSE)
                break
            except boardfind.NotFound as e:
                why = why or e
        if got is not None and self.either and got[0].game == "meeting" and not partgrid.lidded(rgb, *got, hide):
            got = partgrid.unlidded(got[0]), got[1]
        if small or self.s.some and (got is None or self._pieces is None and got[1].met < partgrid.SURE):       # on half a grid the whole one, or the one with its lids, can seem to fit
            part = self._by_pieces(rgb, T, spread, hide, glass)
            if part is not None and (got is None or part[1].met > got[1].met):
                got = part
        if got is None:
            dark = self.s.go and not os.path.exists(os.path.join(home_folder(), "light.json"))
            raise boardfind.NotFound(f"{why or f'no grid on a sheet of {100 * self.paper:.1f} % of its size. Is it still that one (./edwin paper)'}. Is the sheet under it, with its "
                                     "grey squares?" + ("" if self.paper != 1.0 else " If its printed ruler isn't 100 mm long: ./edwin paper.") + (" And the cameras still have the light they started with, where white can "
                                     "look red: ./edwin light, once the sheet and the grid lie there" if dark else "")) from None
        pieces = getattr(got[0], "parts", partgrid.WHOLE)
        if pieces != (self._pieces or partgrid.WHOLE):
            self.say(f"In the photo, {partgrid.in_words(pieces)}." + ("" if self.paper != 1.0 or pieces == partgrid.WHOLE else
                     " If more of it lies there, the sheet came out smaller: measure its printed ruler (./edwin paper)"))
        self._pieces = pieces
        self._lies_there(got[0])
        if small:                                                                # the marks the arms touched are on the sheet, and the pockets are the grid's
            far = [(partgrid.apart(got[0].lies, partgrid.lying() if len(p.marks) == 2 else (0.0, 0.0, 0.0)), a) for a, p in self.places.items() if len(p.marks) > 1]
            if far and max(far)[0] > OFF_SHEET:
                self.say(f"The grid doesn't lie on the sheet as it did for the marks of arm{'s' * (len(far) > 1)} {' and '.join(str(a) for d, a in sorted(far, key=lambda x: x[1]) if d > OFF_SHEET)}: "
                         f"pockets are up to {max(far)[0]:.0f} mm from where they look for them. Straighten the grid, or touch the corner marks as the cameras see them now (touch --corners)")
        return got[1]

    def _by_pieces(self, rgb, T, spread, hide, glass):
        """(grid, ``Found``): the pieces that fit this picture best, or None. On a smaller sheet with how it lies under them, for the whole grid too."""
        best = None
        for game in self._games:                                 # without the lids first
            with contextlib.suppress(boardfind.NotFound):
                grid, f = partgrid.find(rgb, T, spread, hide, glass=glass, game=game, paper=self.paper)
                if self.s.some or grid.parts == partgrid.WHOLE:
                    lids = partgrid.lidded(rgb, grid, f, hide)
                    best = grid if lids or game != "meeting" else partgrid.unlidded(grid), f
                    if lids == (game == "meeting"):
                        break
        return best

    def _arm1_looks(self):
        """Arm 1's picture, if it stands where it was placed."""
        shot = self._arm1_there()
        if self.paper != 1.0 and not self._arm1_own:             # it was placed without knowing how the smaller sheet lies under the grid
            k, f = self.watch.kept, self.watch.kept.found
            one = 1080 / f.size[1]
            got = self._by_pieces(shot.rgb, f.T, (2.0 * move.DEG, 0.03), self.watch.hidden, boardfind.Glass(f.fov, (one * f.lens[0], one * f.lens[1]), 0.0005, 0.5))
            if got is None:
                raise Refused("arm 1's camera sees the grid, but not how the sheet lies under it: no pocket of its picture can be told for sure")
            self.watch, self._arm1_own = eye.Watch(eye.Kept(got[1], k.q, k.wrong, k.when), self.watch.take, got[0]), True
            if self._pieces is None:
                self._lies_there(got[0])
        return shot

    def _arm1_there(self):
        if not self.either:
            return self.watch.look()
        try:
            shot = self.watch.look()
        except Refused as e:
            self.watch.grid = partgrid.whole("meeting")
            try:
                shot = self.watch.look()
            except Refused:
                self.watch.grid = self.grid
                raise e from None
        self._lies_there(self.watch.grid)
        return shot

    def _lies_there(self, grid):
        """This game's grid lies on the table."""
        self.either, self.grid, self.game, self.lids = False, grid, grid.game, B.LIDS if grid.game == "meeting" else ()
        if self.watch is not None:
            self.watch.grid = grid if self.paper == 1.0 or self._arm1_own else partgrid.whole(grid.game)         # as it was placed

    def _grid_moved(self, arm, T, seen):
        """An arm's camera sits in its holder a little off, always the same: what changes from one look to the next is the grid."""
        off = np.linalg.inv(T) @ seen
        if arm not in self.first:
            self.first[arm] = off
            return
        pts = np.c_[self.grid.corners, np.ones(8)]
        was = (T @ self.first[arm]) @ np.linalg.inv(seen)                                                   # the board's axes now -> as they were
        far = 1000 * float(np.linalg.norm(((pts @ was.T) - pts)[:, :2], axis=1).max())
        self.rows.append({"grid_mm": round(far, 1), "arm": arm})
        if far > GRID_MOVED:
            raise Refused(f"the grid has moved since arm {arm} first looked at it, by about {far:.0f} mm. Put it back on its outline, and start again")

    def _stop(self, why, for_good: bool = True) -> TableStopped:
        if for_good:
            self.broken = str(why)
        return TableStopped(str(why))

    def _alive(self):
        if self.broken:
            raise TableStopped(f"the table is stopped: {self.broken}")

    # ---- with what's there: who can, and what they see
    def cant_look(self, seat: int) -> str:
        """Why this seat's camera can't take its picture now, and what to type; or ''."""
        if not self.s.pictures:
            return "nobody looks"
        if seat == eye.SEAT:
            return self.dark.get(1) or ("" if self.watch is not None else "arm 1's camera isn't placed: ./edwin arm1")
        return self.off.get(seat) or self.dark.get(seat) or self._not_waiting(seat)

    def cant_move(self, arm: int) -> str:
        """Why this arm can't move a cube now, and what to type; or ''."""
        if arm in self.off:
            return self.off[arm]
        if arm not in self.places or not self.places[arm].measured:
            return f"arm {arm} hasn't touched its marks: ./edwin --seat {arm} --camera --go touch"
        if self._cable.get(arm) != "free":
            return f"nobody has seen what arm {arm}'s camera cable does where it waits: ./edwin --seat {arm} --camera --go pose, then ./edwin --seat {arm} pose --cable-ok"
        return self._not_waiting(arm)

    def _not_waiting(self, arm: int) -> str:
        why = move.away(arm, self.links[arm])
        return why and f"{why}: ./edwin --seat {arm} --camera --go " + ("clear, once you know why" if "fault" in why else "home")

    def eyes(self) -> tuple:
        """The seats whose camera can look now."""
        return tuple(k for k in B.SEATS if not self.cant_look(k))

    def see(self, seats, keep: bool = False, after: bool = False) -> dict:
        """{pocket: "orange", "blue", "" or None} by these seats' cameras, now. ``photos``: what each one saw; ``failed``: {seat: why it has none}.
        ``keep``: the next ``picture`` of each is this one. ``after``: one taken since the last move, to see if its cube came along, is used again."""
        self._alive()
        self.photos, self.failed, self._fresh = {}, {}, {k: self._after[k] for k in seats if k in self._after} if after else {}
        for k in seats:
            try:
                got = self._look(k)
            except (Refused, ArmError, CameraError) as e:
                self.failed[k] = str(e)
                continue
            self.photos[k] = Photo(k, *got)
            if keep:
                self._fresh[k] = got
        return {p: v for p, v in put_together([x.seen for x in self.photos.values()]).items() if p not in self.lids}

    def take(self, seen: dict):
        """From now on the cubes are where these pictures have them. Raises ``Refused``: that can't be."""
        self.at = name_cubes(seen, self.at)
        self.seen, self.unsure = dict(seen), {p for p, v in seen.items() if v is None}

    def _stands(self) -> dict:
        """What a way must keep clear of: every cube, and one in each pocket nobody can read."""
        return {**self.at, **{f"what's in {p}": p for p in sorted(self.unsure)}}

    def look_around(self) -> dict:
        """What's in each pocket, by arm 1's camera and the three arms' own."""
        return put_together([self._look(a)[2] for a in (eye.SEAT, *HANDS)])

    def check_home(self, when: str):
        """The 20 cubes in their own pockets, and every cell empty: else it stops, and says what isn't."""
        t0 = time.time()
        try:
            seen = self.look_around()
        except (Refused, ArmError, CameraError) as e:
            raise self._stop(f"{when}, the look at the table: {e}") from None
        self.seen = {p: v for p, v in seen.items() if p not in self.lids}
        wrong = differences(self.seen, B.HOME, self.lids)
        unseen = [p for p, v in self.seen.items() if v is None]
        if wrong or unseen:
            raise self._stop(f"{when} the cubes aren't all home: {in_words(wrong, unseen)}. Put each cube in its pocket, orange in arms 2 and 3's rows, blue in arms 4 and "
                             "1's, or let the arms do it, ./edwin reset --go, and start again")
        self.at = dict(B.HOME)
        self.say(f"{when}: the 20 cubes are home and the cells are empty ({time.time() - t0:.0f} s to look)")

    # ---- what the games ask ------------------------------------------------------------------------------------------
    def where(self):
        return dict(self.at)

    def put(self, seat, pocket):
        self._free(pocket)
        return self._move(self.mover.choices(seat, pocket, self.at), pocket)

    def move(self, cube, pocket):
        self._free(pocket)
        return self._move(self.carriers(cube, pocket), pocket)

    def carriers(self, cube: str, pocket: str) -> list:
        """[(cube, arm)]: who takes this cube there, its own seat's arm first."""
        mine = self.mover.hands(int(B.HOME[cube][0]))
        arms = [a for a in (*sorted(mine, key=lambda a: plan.far(a, self.at[cube]) + plan.far(a, pocket)), *(a for a in HANDS if a not in mine))
                if plan.known(a, self.at[cube], pocket)]
        return [(cube, a) for a in arms]

    def _free(self, pocket):
        self._alive()
        if pocket not in B.POCKETS or pocket in self.lids:
            raise ValueError(f"no such pocket: {pocket}")
        if pocket in self.at.values():
            raise ValueError(f"{pocket} is taken")
        if pocket in self.unsure:
            raise ValueError(f"nobody can tell what's in {pocket}")

    def _move(self, choices: list, pocket: str) -> Moved:
        t0 = time.time()
        done = self.play_out(self.think(choices, pocket))
        done.seconds = round(time.time() - t0, 1)
        return done

    def think(self, choices: list, pocket: str, check: bool = False) -> Planned:
        """Which cube, by which arm, and its whole way; nothing moves. ``choices``: [(cube, arm)], the first that has a way. ``check``: the guards go
        over it now already, and how long it takes is known. They do again right before it's played."""
        why, able = "no arm reaches it", choices
        if self.s.some:
            no = {a: self.cant_move(a) for _, a in choices}
            able = [(c, a) for c, a in choices if not no[a]]
            why = "; ".join(w for w in no.values() if w) or "none of the arms that reach it has a cube to bring"
        for cube, arm in able:
            start, link = self.at[cube], self.links[arm]
            try:
                self._quiet(arm)
                out = Planned(cube, arm, start, pocket, self._planner(arm).way(cube, pocket, self._stands(), link.read().q, self.s.touch))
            except plan.NoWay as e:                              # another cube, or another arm
                why = str(e)
                continue
            except (Refused, ArmError) as e:
                raise self._stop(f"{cube} is still in {start}: {e}", not self.s.some) from None
            if check:
                try:
                    with move.near_the_table(link, self.places[arm], 0.0):
                        todo, low = move.prepare(link, out.way, self.s.speed, link.read().q)
                except Refused as e:                             # the planner and the guards don't agree: another one, and it's kept
                    why = str(e)
                    self.rows.append({"refused": why, "cube": cube, "arm": arm, "start": start, "end": pocket})
                    continue
                out.seconds, out.lowest_mm = round(sum(f.seconds for _, f, _ in todo) + BESIDES * len(todo), 1), round(1000 * low, 1)
            return out
        raise self._stop(f"no way for a cube to {pocket}: {why}{self._in_the_way(why) if self.s.some else ''}", not self.s.some)

    def _in_the_way(self, why: str) -> str:
        """An arm named there that isn't where it waits: folded, it hangs over the table, and it only has to go up."""
        for a in HANDS:
            if re.search(rf"\barm {a}\b", why.rsplit(" - ", 1)[-1]):
                if a in self.off:
                    return f". Arm {a} is in the way, where it was last seen: switch it on, then ./edwin --seat {a} --camera --go home"
                if no := self._not_waiting(a):
                    return f". Arm {a} is in the way: {no}"
        return ""

    def play_out(self, p: Planned) -> Moved:
        """A planned move, for real."""
        self._alive()
        if not self.s.moves:
            raise TableStopped("nothing moves without --go")
        cube, arm, start, pocket, way, t0 = p.cube, p.arm, p.start, p.end, p.way, time.time()
        link, pl, r, self._fresh, self._after = self.links[arm], self._planner(arm), None, {}, {}
        rest, feel = {c: k for c, k in self._stands().items() if c != cube}, self.s.feel and (mend.TELL or not self.s.go)
        for again in (False, True):
            try:
                if again:
                    self.say(f"{r['reason']}. Once more")
                    self._quiet(arm)
                    way = pl.way(cube, pocket, self._stands(), link.read().q, self.s.touch)
                with mend.under_way(link, arm, cube, start, pocket) if self.s.go else contextlib.nullcontext():
                    r = move.play(link, way, self.places[arm], self.s.speed, True, pl, rest, self.say, feel)
                if r["ok"] and self.s.feel and not feel:
                    r |= self._came_along(arm, cube, start, pocket)
            except plan.NoWay as e:
                raise self._stop(f"{cube} is back in {start}, and there's no way now: {e}") from None
            except Refused as e:                             # before anything moved, or on the way home
                raise self._stop(f"{cube} didn't get to {pocket}: {e}. Nobody knows where it is: look for it near {start} and {pocket}") from None
            except ArmError as e:
                raise self._stop(f"arm {arm} stopped with {cube}, between {start} and {pocket}: {e}") from None
            self.rows.append({k: r.get(k) for k in ("cube", "ok", "reason", "at", "near", "planned_s", "s", "lowest_mm")} | {"arm": arm, "start": start, "end": pocket})
            if r["ok"]:
                self.at[cube] = pocket
                return Moved(cube, arm, start, pocket, round(time.time() - t0, 1))
            if r["at"] != start:
                then = "Then: ./edwin reset --go" if self.s.some else f"Put it back in {B.HOME[cube]}, the others too, and start again"
                raise self._stop(f"{r['reason']}. {cube} isn't in a pocket for sure: it's near {r.get('near') or start}. {then}")
        raise self._stop(f"twice: {r['reason']}. {cube} is in {start}, where it was. Look at the cube and at arm {arm}'s fingers"
                         + ("" if self.s.some else ", put the cubes back and start again"))

    def _came_along(self, arm: int, cube: str, start: str, pocket: str) -> dict:
        """After a move, by a photo of the arm that made it, and by the others' where that one can't tell: is the cube there? In ``move.play``'s words.
        What no photo can tell isn't a reason to stop here: whoever looks next says so, and its old pocket counts as full till then."""
        why, colour, self._after, was, now = "", colour_of(cube), {}, None, None
        for k in (arm, *(e for e in self.eyes() if e != arm)):
            try:
                if no := self.cant_look(k):
                    raise Refused(no)
                self._after[k] = self._look(k)
            except (Refused, ArmError, CameraError) as e:
                why = why or f" ({e})"
                continue
            seen = put_together([x[2] for x in self._after.values()])
            was, now = seen[start], seen[pocket]
            if was is not None and now is not None:
                break
        if was is None and now is None:
            self.say(f"   No photo says if {cube} is in {pocket}{why}: look at it yourself")
            if self.s.pictures:
                self.unsure.add(start)
            return {"ok": True}
        if was == colour and now != colour:
            return {"ok": False, "at": start, "reason": f"the photo after it shows {cube} still in {start}: arm {arm}'s fingers didn't take it along"}
        if differences({start: was, pocket: now}, {cube: pocket}):
            return {"ok": False, "at": None, "near": f"{start}, {pocket} or the way between them", "reason": "the photo after it shows something else than it should: "
                    + in_words(differences(seen, {**self.at, cube: pocket}, self.lids))}
        return {"ok": True}

    def _planner(self, arm: int) -> plan.Planner:
        """This arm's planner, around the others where they are now: made again once one of them stands somewhere else."""
        o = self.links[arm].guards.others
        if o is not None:
            o.refresh(o.links)
        now = {} if o is None else {k: np.r_[s.q, s.grip] for k, s in o.arms.items()}
        was = self._built.get(arm)
        if was is None or set(was) != set(now) or any(np.abs(now[k][:6] - was[k][:6]).max() > move.AT_HOME or abs(now[k][6] - was[k][6]) > move.OPEN for k in now):
            self.mover.planners[arm], self._built[arm] = move.planner(self.links[arm], self.places[arm]), now
        return self.mover.planners[arm]

    def _quiet(self, arm: int):
        """This arm waits, and in a game every other one too; the board hasn't moved. With what's there the others stay where they are: the guards
        want them to stand still."""
        away = [w for w in (move.away(a, self.links[a]) for a in ((arm,) if self.s.some else HANDS)) if w]
        if away:
            raise Refused("; ".join(away))
        if self.watch is not None:
            self.watch.look()

    def picture(self, seat):
        from fourarms import camera
        from fourarms.drawn import seen_from

        if not self.s.pictures:
            return None
        self._alive()
        try:
            rgb, f, seen = self._look(seat)
        except (Refused, ArmError, CameraError) as e:
            raise self._stop(f"arm {seat}'s picture: {e}") from None
        wrong = differences(seen, self.at, self.lids)
        if wrong:
            said = f"arm {seat}'s picture shows something else than the game has: {in_words(wrong)}"
            if self.s.strict:
                raise self._stop(said + ". Put the cubes back and start again")
            self.say(said)
        if seat == eye.SEAT:
            f = self.watch.now(rgb)
        k = boardfind.focal(f.fov, rgb.shape[0])
        K = np.array([[k, 0, rgb.shape[1] / 2 + f.lens[0] - 0.5], [0, k, rgb.shape[0] / 2 + f.lens[1] - 0.5], [0, 0, 1.0]])
        if seat != eye.SEAT:
            hand = fingers.area(look.OPEN)
        else:                                                    # its camera may be on a stand, with no hand in front of it
            hand = None if self.watch.kept.q is None else fingers.area(eye.CLOSED, tilt=plan.A.STRAIGHT)
        photo, hand = (None if x is None else seen_from(seat, x, K, f.T[:3, 3], f.T[:3, :3]) for x in (rgb, hand))
        try:
            p = camera.same(photo, seat, None if hand is None else hand.image)
        except camera.NotWhole as e:
            raise self._stop(f"arm {seat}'s picture: {e}") from None
        p.real = True
        return p

    def clear(self):
        """Every cube back in its own pocket, from what the cameras see (``reset.py``). Without cameras: from memory, the farthest from arm 1 first."""
        self._alive()
        if self.s.pictures:
            from edwin_real import reset

            return reset.clear(self)
        n = 0
        for cube in sorted((c for c, p in self.at.items() if p != B.HOME[c]), key=lambda c: (B.POCKETS[self.at[c]], c)):
            self.move(cube, B.HOME[cube])
            n += 1
        if n:
            self.say(f"{n} cubes put back")

    def close(self):
        self._st.close()
        if not self.s.go and getattr(self, "cams", None) is not None:
            self.cams.close()


def play(a) -> int:
    """``./edwin play``: the games of ``fourarms``, on this table."""
    from dataclasses import fields

    from edwin_real import free_llm
    from fourarms import play as games
    from fourarms.settings import Settings

    kw = {f.name: getattr(a, f.name) for f in fields(Settings)} | {"models": free_llm.models_file(a.models)}
    if not a.pictures:
        kw["see"] = "words"
    s = Settings(**{**kw, "table": "edwin_real.table:RealTable", "arm1": "helped", "jobs": 1})
    out = a.out or os.path.join(home_folder(), "runs", time.strftime("%Y%m%d-%H%M%S-") + s.game)
    games.makers(s)                                              # a wrong name, a missing key or price, a folder that's taken: said before any arm is connected
    games.room(s, out, False)
    free_llm.must_be_on(s)
    print("(pretend arms and cameras: nothing real. --go for the real ones)" if not a.go else "the real arms", flush=True)
    t = RealTable(s.game, s.plates, True, Setup(a.go, a.speed, a.pictures, not a.trust, os.path.join(out, "arms"), lambda x: print(x, flush=True), a.pretend_seed))
    try:
        done = games.run(s, out, t, say=lambda x: print(x, flush=True))
    except TableStopped as e:                                    # while the cubes were put back: the game before it ended by its rules, and is kept
        print(f"The run stopped while the cubes were put back: {e.reason}\nThe games before that count. They are in {out}", flush=True)
        return 1
    finally:
        t.close()
    print(f"{len(done)} of {s.games} games. They are in {out}")
    return 0 if len(done) == s.games else 1


__all__ = ["Camera", "RealTable", "Setup", "play"]
