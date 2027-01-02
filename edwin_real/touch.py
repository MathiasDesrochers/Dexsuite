"""An arm's four points of the sheet from the keyboard: no Xbox pad.

    ./edwin --seat 4 --go touch                                       # at franka2's own keyboard
    ssh -t franka2 'cd edwin-coord && ./edwin --seat 4 --go touch'    # from another PC

The printed grid isn't there yet: only its paper, taped to the table. The arm goes over each of its points by itself, its fingers closed. The arrow keys bring its fingertips over
the mark's box, T lets them down onto the paper, Enter says they're on it. The first mark tells how high the table is, the
second how the arm is turned: from then on it comes down close to the next one by itself. The fourth checks the others.

What feels the paper: in the air the fingertips hang 0.1 to 1.4 mm under where they were asked to be, 0.7 mm mostly (96 moves of
three real arms, 30 Dec 2026), never over it. Asked to go lower and ending over it, or no lower than before, they are on
something: the arm then stops pushing.
"""

from __future__ import annotations

import contextlib
import itertools
import os
import re
import sys

import numpy as np

from edwin_real import model, sheet
from edwin_real.guards import Floor, Refused
from edwin_real.paths import Path
from edwin_real.place import BadMarks, Place, corners, fit, on_table, points, printed, solve, touch

DEG = model.DEG
FIRST, NEXT = 0.060, 0.015     # m over the paper when it comes to a mark: the first one, and once the table's height is known
LIFT = 0.050                   # m: how high it goes after a mark
STEPS = (5.0, 1.0)             # mm: what one press of a key does; the space bar changes from one to the other
MOST = {"down": 2, "on": 4}    # presses taken together at most: down, and any other way
CLOSE = 0.005                  # m: nearer to the paper than this, T goes 1 mm at a time, else 2
DEEPEST = 0.12                 # m: how far down T goes before it gives up
FELT = 0.0003                  # m: the fingertips end that much higher than they were asked to: they're on something
STUCK = (0.002, 0.0014)        # m: or, asked to go down by the first, they end higher than before by the second, against what's asked
UNDER = 0.085                  # m: how far under the arm's base the table may be, as long as no mark has said it: its plate is that high
SOFT = 0.3                     # how fast those small steps are (``--speed``)
NOTHING = 0.005 * DEG          # a step that small lasts less than the arm takes for a point: it's there
HELD = 1.5 * DEG               # a small step may end this far from where it was asked to: the paper can hold all of its 2 mm back
TURN, UP = 12.0 * DEG, 30.0 * DEG     # a small step that turns a joint more than this isn't one; the same for lifting the hand
ROOM = 0.030                   # m over what the guards keep from another arm: the steps around a mark need some
TIP = np.array([0.0, 0.0, model.TIP_CLOSED])


def hand_over(arm, p: Place, xy, height: float, speed: float, what: str, lean: tuple = (0.0,), grid: bool = False, cubes: dict | None = None) -> np.ndarray:
    """The closed fingertips ``height`` m over a point of the table, the hand straight down, its long side along x: turned the way that
    leaves ``ROOM`` to the other arms, else the way that leaves the most. Returns the joint pose it was asked for. ``lean``: how far
    the hand may lean outward (rad) if it can't get there straight, the first that goes. ``grid``, ``cubes``: what lies on the table."""
    from edwin_real import move
    from fourarms import plan

    s = arm.read()
    if s.grip < 0.95:
        raise Refused("close the gripper first (grip close)")
    o, tip, pl, qs = arm.guards.others, np.array([xy[0], xy[1], height]), move.planner(arm, p, grid), []
    pl.hold(None)
    pl.look_at(cubes or {})
    for v in lean:
        for yaw in (pl.out, pl.out + np.pi) if v else (0.0, np.pi):
            R = plan.hand(yaw, v, pl.out)
            qs += pl.solutions(tip - R @ TIP, R)
        if qs:
            break

    def order(q):
        short = max(0.0, ROOM - o.spare(q, 1.0)) if o else 0.0
        return round(short, 3), np.abs(q - s.q).max()

    why, near = "no way there found from where the arm is; bring it to where it waits first (home)", []
    with move.near_the_table(arm, p, height):
        for q in sorted(qs, key=order):
            if no := pl.hits(q, plan.A.GRIP_CLOSED):                   # not even standing there: then what's too near is said, not the way
                near.append(no)
                continue
            way, no = pl.connect(s.q, q, plan.A.GRIP_CLOSED)
            if way is None:
                why = no
                continue
            path = Path(np.arange(len(way)) * 1e-3, np.array(way), what, {"no_times": True})
            try:
                arm.prepare(path, speed, s.q, 1.0)
            except Refused as e:
                why = str(e)
                continue
            arm.follow(path, speed, what)
            return np.asarray(path.q[-1], float)
    if near and len(near) == len(qs):
        no = min(near, key=len)
        arms = sorted({x.split(" - ")[1] for x in no if x.split(" - ")[-1].startswith("arm ")})
        why = f"too near there: {'; '.join(no)}" + "".join(f". {make_room(o, int(x[4:]))}" for x in arms)
    raise Refused(why if why.startswith(what) else f"{what}: {why}")


def make_room(o, arm: int) -> str:
    """What to do about that arm, which is in the way: folded it hangs over the sheet, where it waits it's far enough from the others' marks."""
    from edwin_real import move

    if o.arms[arm].off:
        return f"Arm {arm} doesn't answer: if it isn't there, say so in table.json"
    waits = np.abs(o.arms[arm].q - move.table_home(arm)).max() < 2.0 * DEG
    return f"Bring arm {arm} " + ("behind its base first (aside)" if waits else "to where it waits first (home)")


class Touch:
    """One arm's way through the marks. ``first``: where it stands, to a few cm (``place.nominal``). ``cubes``: the grid lies there with these cubes,
    {cube: pocket}: only the two marks beside it then, and the hand comes to them over the cubes."""

    def __init__(self, arm, first: Place, say=print, speed: float = 1.0, cubes: dict | None = None):
        from fourarms.plan import IK

        self.arm, self.first, self.say, self.speed = arm, first, say, speed
        self.ik = IK()
        self.cubes = cubes
        self.points = points(first.arm) if cubes is None else corners(first.arm)         # the four it touches, the check last
        self.tips: dict = {}                    # {mark: where the fingertips touched it, in the base's frame (m)}
        self.mark = None                        # the one it's at
        self.q = self.at = self.R = None        # what the arm was last asked for: joints, fingertips, the hand's turn
        self.on = False                         # they are on something
        self.air: list = []                     # [(how high they were asked to be, how much higher they are)] (m), going down

    def place(self) -> Place:
        """Where the arm stands, as far as the marks touched so far say."""
        ks = list(self.tips)
        if not ks:
            return self.first
        b, m = np.array([self.tips[k] for k in ks]), np.array([on_table(k) for k in ks])
        pos, yaw = fit(b, m) if len(ks) > 1 else (m[0] - model.rz(self.first.yaw) @ b[0], self.first.yaw)
        return Place(self.first.arm, pos, float(yaw), marks=dict(self.tips))

    def over(self, mark: int):
        """Over that mark: 6 cm up for the first one, then closer."""
        if mark not in self.points:
            raise Refused(f"this arm doesn't touch {sheet.called(mark)}: its points are {', '.join(map(str, self.points))}")
        self.lift()
        p = self.place()
        self.q = hand_over(self.arm, p, on_table(mark)[:2], NEXT if self.tips and self.cubes is None else FIRST, self.speed,
                           f"over {sheet.called(mark)}", grid=self.cubes is not None, cubes=self.cubes)
        R, pos = model.frames(self.q)
        self.R, self.at, self.mark = R[5], pos[5] + R[5] @ TIP, mark
        self.air, self.on = [(self.at[2], self._higher())], False

    def by(self, right: float = 0.0, away: float = 0.0, up: float = 0.0) -> bool:
        """The fingertips that many mm along the sheet, as its writing reads, and up. True: they are on something now, and only
        rest on it."""
        if self.at is None:
            raise Refused("go over a mark first")
        if self.on and not up:
            up = 2.0                                                  # not dragged over the paper
        self._go(self.at + self.place().R.T @ np.array([right, away, up]) / 1000)
        z, higher = self.at[2], self._higher()
        self.arm.log("near the paper", mark=self.mark, asked_mm=1000 * z, higher_mm=1000 * higher, up=up)
        before = [h for was, h in self.air if was >= z + STUCK[0] - 1e-6]
        self.on = up < 0 and (higher > FELT or bool(before) and higher - before[-1] > STUCK[1])
        if self.on:
            free = np.median(before or [h for _, h in self.air])
            self._go(self.at + [0.0, 0.0, higher - free])              # as high as the paper holds them: it doesn't push
        else:
            self.air = [*(self.air if up < 0 else []), (z, higher)]
        return self.on

    def down(self) -> bool:
        """Down until the fingertips meet the paper. False: they didn't."""
        end = None if self.at is None else self.at[2] - DEEPEST
        if self.on:                                                   # somebody saw that they aren't
            self.air = [(self.at[2], self._higher())]
        while end is None or self.at[2] > end:
            if self.by(up=-1.0 if (self.over_paper() or 1.0) < CLOSE else -2.0):
                return True
        return False

    def here(self) -> list[int]:
        """The fingertips are on this mark's box. Then the hand goes up. Returns the marks that are left."""
        if self.mark is None or self.at is None:
            raise Refused("go over a mark first")
        self.tips[self.mark] = touch(self.arm)
        self.arm.log("mark", mark=self.mark, tip=self.tips[self.mark])
        self.lift()
        return [k for k in self.points if k not in self.tips]

    def lift(self):
        """Up, away from the paper. After it, ``over`` is what comes next."""
        if self.at is not None:
            self._go(self.at + [0.0, 0.0, LIFT], self.speed, UP)
        self.q = self.at = self.R = None
        self.on = False

    def done(self, keep: str) -> Place:
        """All four touched: the arm's place, kept in that file. Raises ``BadMarks`` if they don't fit together."""
        p = solve(self.first.arm, self.tips)
        p.save(keep)
        return p

    def over_paper(self) -> float | None:
        """How high the fingertips are over the paper (m), once a mark has said where that is."""
        if self.at is None or not self.tips:
            return None
        return float(self.at[2] - np.mean([t[2] for t in self.tips.values()]))

    # ---- one small step ------------------------------------------------------------------------------------------------
    def _go(self, to, speed: float = SOFT, turn: float = TURN):
        q, off, askew = self.ik.solve(to - self.R @ TIP, self.R, self.q)
        if off > 2e-4 or askew > 2e-3 or np.abs(q - self.q).max() > turn:
            raise Refused("the arm can't bring its hand there from where it is")
        if np.abs(q - self.arm.read().q).max() > NOTHING:
            with self._low(), _quiet(self.arm):
                self.arm.go_to(q, speed, "a small step")
        self.q, self.at = q, np.asarray(to, float)

    @contextlib.contextmanager
    def _low(self):
        """The guards for a step near the paper: they stop the fingertips 8 mm under the marks touched so far: the table may slope a
        little. What keeps them from pushing hard is that each step is small, and feels the paper."""
        g = self.arm.guards
        old = g.floor, g.margin, self.arm.at_goal
        z = -UNDER
        if self.tips:
            wide = model.hand_point(self.q, TIP)[2] - (g.lowest(self.q)[0][0] + g.floor.point[2])         # the guards take the fingers
            z = min(t[2] for t in self.tips.values()) - 0.010 - max(0.0, wide)                            # half open: they reach lower
        g.floor, g.margin, self.arm.at_goal = Floor(np.array([0.0, 0.0, z])), g.min_margin, HELD
        try:
            yield
        finally:
            g.floor, g.margin, self.arm.at_goal = old

    def _higher(self) -> float:
        z = [model.hand_point(self.arm.read().q, TIP)[2] for _ in range(5)]
        return float(np.median(z) - self.at[2])


@contextlib.contextmanager
def _quiet(arm):
    said, arm.say = arm.say, lambda *_: None
    try:
        yield
    finally:
        arm.say = said


# ---- the keyboard ------------------------------------------------------------------------------------------------------
KEYS = {"\x1b[A": "away", "\x1b[B": "near", "\x1b[C": "right", "\x1b[D": "left", "\x1bOA": "away", "\x1bOB": "near", "\x1bOC": "right",
        "\x1bOD": "left", "\x1b[5~": "up", "\x1b[6~": "down", "+": "up", "=": "up", "-": "down", "_": "down", " ": "step", "t": "touch",
        "\r": "here", "\n": "here", "q": "quit", **{k: k for k in "12345678"}}
WAYS = {"right": (1, 0, 0), "left": (-1, 0, 0), "away": (0, 1, 0), "near": (0, -1, 0), "up": (0, 0, 1), "down": (0, 0, -1)}
HELP = """The arrows move the fingertips along the sheet, the way its writing reads.
  arrows  %g mm a press        space   steps of %g or %g mm        + -     up, down
  T       down until they meet the paper      Enter   they're on the box: next mark
  %-8sgo to that mark                     Q       stop here (the hand goes up)      Ctrl+C  stop the arm at once"""


def words(raw: str):
    """What the keys pressed mean: [(word, how many times in a row)]. Unknown keys are left out."""
    keys = [KEYS.get(k.lower() if len(k) == 1 else k) for k in re.findall(r"\x1b\[[0-9;]*[A-Za-z~]|\x1bO.|.|\n", raw)]
    return [(w, len(list(n))) for w, n in itertools.groupby(k for k in keys if k)]


class Keyboard:
    """The terminal's keys, without Enter. Those pressed while the arm moved are taken together."""

    def __enter__(self):
        try:
            import termios
            import tty
        except ImportError:
            raise Refused("this needs a Linux terminal: ssh -t franka2 ...") from None
        if not sys.stdin.isatty():
            raise Refused("this needs a terminal: with ssh, add -t")
        self.fd, self.back = sys.stdin.fileno(), termios.tcgetattr(sys.stdin.fileno())
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *_):
        import termios

        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.back)

    def __iter__(self):
        while True:
            yield from words(os.read(self.fd, 256).decode(errors="ignore"))


def drive(t: Touch, keys, keep: str, say=print) -> Place | None:
    """The marks one after the other, by the keys. ``keys``: (word, times) pairs. None: somebody stopped before the end."""
    say(HELP % (STEPS[0], *STEPS, ",".join(map(str, t.points))))
    if (paper := printed()) != 1.0:
        say(f"The sheet is {100 * paper:.1f} % of its size (./edwin paper): its marks are looked for there.")
    say(f"This arm touches {', then '.join(sheet.called(k) for k in t.points)}" + (": the last one is the check" if t.cubes is None else ". The grid and the cubes stay"))
    size = STEPS[0]
    t.over(t.points[0])

    def where():
        h = t.over_paper()
        say(f"{sheet.called(t.mark)}: " + ("on the paper. Enter if it's on the box" if t.on else "steps of %g mm" % size
            + (f", {1000 * h:.0f} mm over the paper" if h is not None else "")))

    where()
    for word, n in keys:
        try:
            if word in WAYS:
                n = min(n, MOST["down" if word == "down" else "on"])
                t.by(*(size * n * np.array(WAYS[word], float)))
            elif word == "step":
                size = STEPS[1] if size == STEPS[0] else STEPS[0]
            elif word == "touch":
                if not t.down():
                    say(f"{1000 * DEEPEST:.0f} mm lower and no paper yet")
            elif word == "quit":
                t.lift()
                return None
            elif word == "here":
                left = t.here()
                if not left:
                    try:
                        p = t.done(keep)
                    except BadMarks as e:
                        say(f"NO: {e}\nType the number of a mark to touch it again, or Q")
                        continue
                    say(f"{p}\n" + (f"{sheet.called(t.points[-1])} was {1000 * p.check:.1f} mm off (4 allowed), the base leans {p.lean / DEG:.1f} deg" if t.cubes is None else
                                     f"the two marks were {1000 * p.check:.1f} mm off from how far apart the cameras see them (3 allowed)") + f". Kept in {keep}")
                    return p
                t.over(left[0])
            else:
                t.over(int(word))
        except (Refused, BadMarks) as e:
            say(f"NO: {e}")
            if t.at is None:
                say("the hand is up: type the number of a mark to go there, or Q")
                continue
        where()
    return None
