"""For the tests of ``turn`` and ``reset``: a lab (``lab.py``) where not everything is there, a person who types, cubes that lie crooked, a judge."""

from __future__ import annotations

import _thread
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from edwin_real import doctor, eye, move, others  # noqa: E402
from edwin_real import model as M  # noqa: E402
from edwin_real import place as P  # noqa: E402
from edwin_real.pretendcam import Drawn  # noqa: E402
from edwin_real.standin import StandIn  # noqa: E402
from edwin_real.table import colour_of  # noqa: E402
from fourarms import arm as A  # noqa: E402
from fourarms import board as B  # noqa: E402
from fourarms import plan  # noqa: E402

FELT = 0.024        # m: for ``pretend.WIDE``: as the real fingers on 1 Jan 2027: closed on a cube they get to the 25 mm they're asked for, as around nothing
MOVING = ("ExecuteWaypointTrajectory", "PlayPreComputedJointTrajectory", "SendGripperCommand", "ExecuteAction")


class Tilted(Drawn):
    """Also cubes that don't stand flat. ``turns``: {cube: (w, x, y, z)}."""

    def __init__(self, game: str = "connect5"):
        super().__init__(game)
        self.turns: dict = {}

    def _photo(self, *a, **kw):
        if self.m is None:
            self._make(self.game)
        for c, k in self.cube.items():
            self.d.mocap_quat[k] = self.turns.get(c, (1, 0, 0, 0))
        return super()._photo(*a, **kw)


def quat(turn: float = 0.0, tilt: float = 0.0, toward: float = 0.0) -> tuple:
    """A cube turned by ``turn`` about its upright, then tilted by ``tilt`` toward the direction ``toward`` (deg, seen from above)."""
    a, b, c = (math.radians(v) for v in (turn, tilt, toward))
    return times((math.cos(b / 2), -math.sin(b / 2) * math.sin(c), math.sin(b / 2) * math.cos(c), 0.0), (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)))


def crooked(pocket: str, what: str, side: float = 0.0) -> tuple:
    """(its middle (mm), its turn) for a cube near this pocket that an arm can't take, moved toward ``side`` (deg, from arm 1 on): 'edge': one side up
    on the grid; 'on top': turned, on the pocket's rim; 'across': flat on the grid, between two pockets; 'leans': half out of it, steeply."""
    x, y = B.POCKETS[pocket]
    h, up = B.CUBE / 2, B.GRID_HIGH
    if what == "edge":                                           # pushed 6 mm: that side's lower edge lies on the rim, the other one on the table
        t = math.asin(up / B.CUBE)
        by, high, turn = (6.0, 0.0), h * (math.cos(t) + math.sin(t)), quat(0, -math.degrees(t), 0)
    elif what == "on top":
        by, high, turn = (0.0, 0.0), up + h, quat(45)
    elif what == "across":
        by, high, turn = (B.PITCH / 2, 0.0), up + h, quat(0)
    elif what == "leans":
        by, high, turn = (12.0, -4.0), h * 1.35, quat(20, -30, 0)
    else:
        raise ValueError(what)
    c, s = math.cos(math.radians(side)), math.sin(math.radians(side))
    return (x + by[0] * c - by[1] * s, y + by[0] * s + by[1] * c, high), times(quat(side), turn)


def times(a, b) -> tuple:
    """The turn ``b``, then the turn ``a``."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (float(a[0] * b[0] - a[1:] @ b[1:]), *(a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])))


def lies(eyes, cubes, cube: str, middle, turn=(1, 0, 0, 0)):
    """That cube lies there from now on, for the pretend cameras and the pretend arms."""
    cubes.at[cube] = np.asarray(middle, float)
    eyes.drawn.turns[cube] = turn


def gone(lab, monkeypatch, *arms, folded: bool = True):
    """These arms don't answer: off, folded, where they were last seen."""
    there = [n for n in lab.arms if n not in arms]
    for n in arms:
        if folded:
            lab.arms[n].q = M.RETRACT / M.DEG
            lab.arms[n].grip = lab.arms[n]._grip_to = 1.0
        others.saw(f"N{n}", SimpleNamespace(q=np.radians(lab.arms[n].q), grip=lab.arms[n].grip), "2026-12-31 17:46")
    monkeypatch.setattr(doctor, "gen3_serials", lambda login: {f"N{n}": f"N{n}" for n in there})
    read = others._read
    monkeypatch.setattr(others, "_read", lambda login, serial: None if serial in {f"N{n}" for n in arms} else read(login, serial))


def sent(lab) -> dict:
    """{arm: how many commands that move something it has got}."""
    return {n: sum(c in MOVING for c in s.calls) for n, s in lab.arms.items()}


def waits(lab, n: int) -> bool:
    return bool(np.allclose(lab.arms[n].q * M.DEG, move.table_home(n), atol=1 * M.DEG))


def colours(at: dict) -> dict:
    """{pocket: colour} of cubes that stand in pockets."""
    return {p: colour_of(c) for c, p in at.items()}


class Typist:
    """Types these answers one after the other; when there are no more, Enter. ``asked``: what was asked. An answer that's a function is called first:
    what somebody does with his hands before he types."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, question: str = "") -> str:
        print(question)
        self.asked.append(question)
        a = self.answers.pop(0) if self.answers else ""
        if callable(a):
            a = a() or ""
        if isinstance(a, BaseException):
            raise a
        return a


class Person(Typist):
    """Somebody at the arms who does what the question asks, then presses Enter: a cube that lies wrong goes into a free pocket of its rows, flat."""

    def __init__(self, lab, *answers):
        super().__init__(*answers)
        self.lab, self.put = lab, []

    def __call__(self, question: str = "") -> str:
        if "by hand" in question or "Take the cube away" in question:
            self.tidy()
        return super().__call__(question)

    def tidy(self):
        cubes, turns = self.lab.cubes, getattr(self.lab.eyes.drawn, "turns", {})
        for c, p in cubes.where().items():
            if p is None or c in turns:
                full, colour = cubes.where().values(), colour_of(c)
                home = next(h for h in B.WAITING if B.COLOUR[int(h[0])] == colour and h not in full)
                cubes.at[c] = np.array([*B.POCKETS[home], B.CUBE / 2])
                turns.pop(c, None)
                self.put.append((c, home))


# ---- what breaks it ------------------------------------------------------------------------------------------------------
def ctrl_c(*_):
    """As typed: to the program's main thread."""
    if hasattr(signal, "pthread_kill"):
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
    else:
        _thread.interrupt_main()


def moved(s) -> int:
    """How many commands that move something this stand-in has got."""
    return sum(c in MOVING for c in s.calls)


class Breaks:
    """While that arm is at its ``k``-th command that moves something, ``part`` of the way through it: ``what(standin)``, once."""

    def __init__(self, lab, monkeypatch, arm: int, k: int, part: float, what):
        self.done, real, start = False, StandIn.answer, moved(lab.arms[arm])

        def answer(s, conn, name, req, ans):
            real(s, conn, name, req, ans)
            if name in MOVING and s is lab.arms[arm] and not self.done and moved(s) - start == k:
                self.done = True
                threading.Timer(part * (s.path[0][-1] if s.path else 0.4) / s.rate, what, (s,)).start()

        monkeypatch.setattr(StandIn, "answer", answer)


def killed(lab, line: str, arm: int, k: int, part: float) -> str:
    """``./edwin <line>`` in a program of its own on this lab's pretend arms, killed while that arm is at its ``k``-th command: no goodbye to anybody.
    Gives back what it had said."""
    s, start, said = lab.arms[arm], moved(lab.arms[arm]), {n: {"port": x.port, "q": x.q.tolist(), "grip": x.grip} for n, x in lab.arms.items()}
    note = lab.home / "for the one that's killed.json"
    note.write_text(json.dumps({"arms": said, "at": {c: p.tolist() for c, p in lab.cubes.at.items()}, "rate": lab.rate}))
    out = open(lab.home / "killed.txt", "w+", encoding="utf-8", errors="replace")
    child = subprocess.Popen([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "killed.py"), str(note), line],
                             stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
    try:
        until = time.time() + 240
        while moved(s) - start < k:
            if child.poll() is not None or time.time() > until:
                break
            time.sleep(0.002)
        time.sleep(part * (s.path[0][-1] if s.path else 0.4) / s.rate)
    finally:
        over = child.poll()
        child.kill()
        child.wait()
        out.seek(0)
        text = out.read()
        out.close()
    assert over is None, text
    return text


# ---- the judge ---------------------------------------------------------------------------------------------------------------
class Judge:
    """Every way the pretend arms went, gone through once more in MuJoCo with the arms and the cubes where they truly were, not where the code believes
    them: how near it came to the cubes that stood there, and to the other arms. Nothing of the guards is asked."""

    def __init__(self, lab, monkeypatch):
        self.lab, self.went, self.turn = lab, [], {}
        for name in ("PlayPreComputedJointTrajectory", "ExecuteWaypointTrajectory", "ExecuteAction"):
            monkeypatch.setattr(StandIn, f"_do_{name}", self._and_note(getattr(StandIn, f"_do_{name}")))

    def _and_note(self, real):
        def do(s, conn, req, ans):
            real(s, conn, req, ans)
            if s.path is not None:
                self.note(s)

        return do

    def note(self, s):
        cubes = self.lab.cubes
        with cubes._lock:
            held = cubes.held.get(s.arm)
            if held is None:
                self.turn.pop(s.arm, None)
            elif self.turn.get(s.arm, ("",))[0] != held[0]:       # taken just now, upright, square to the grid: that's how it lies in the hand from here on
                self.turn[s.arm] = held[0], (self.lab.true[s.arm].R @ M.frames(s.q * M.DEG)[0][5]).T
            self.went.append(SimpleNamespace(arm=s.arm, q=np.vstack([s.q, s.path[1]]) * M.DEG, grip=float(s.grip), hold=(held[1].copy(), self.turn[s.arm][1]) if held else None,
                                             cubes={c: p / 1000 for c, p in cubes.at.items() if not held or c != held[0]}, holds=held[0] if held else "",
                                             others={n: (x.q * M.DEG, float(x.grip)) for n, x in self.lab.arms.items() if n != s.arm},
                                             arm1=np.array(getattr(self.lab, "eyes", SimpleNamespace(arm1_q=eye.left())).arm1_q)))

    def nearest(self, since: int = 0) -> dict:
        """{"a cube" | "its own cube" | "an arm" | "arm 1": (mm, what it was)}: the nearest it ever came. Its own: the one it takes or has just put
        down. Its closed fingertips come down onto that one, to feel that it sits. ``since``: from that way on (``len(went)``)."""
        lab, out, pair, planners = self.lab, {}, others.Pair(True), {}
        where = lambda n: (lab.true[n].pos, lab.true[n].yaw) if n in lab.true else (P.nominal(n).pos, P.nominal(n).yaw)                          # noqa: E731

        def near(what, mm, words):
            if mm < out.get(what, (1e9,))[0]:
                out[what] = round(float(mm), 2), words

        for k, w in enumerate(self.went[since:], since):
            own = {next((x.holds for x in way if x.arm == w.arm and x.holds), "") for way in (self.went[k:], self.went[k::-1])}
            go = np.abs(np.diff(w.q, axis=0)) @ others.LEVER
            far = np.r_[0.0, np.cumsum(go)]
            at = lambda step: np.array([[np.interp(x, far, w.q[:, j]) for j in range(6)] for x in np.r_[np.arange(0, far[-1], step), far[-1]]])      # noqa: E731
            arms = {n: others.Seen(q, g, ("marks", *where(n)), others.KEEP_MARKS, False, "") for n, (q, g) in w.others.items()}
            arms[1] = others.Seen(w.arm1, 1.0, ("as placed", *where(1)), others.KEEP_OFF, True, "")
            o = others.Others(arms, where(w.arm), pair)
            for q in at(0.012):
                for n, m in o.nearest(q, w.grip).items():
                    near("arm 1" if n == 1 else "an arm", 1000 * m, f"arm {w.arm} to arm {n}")
            if w.arm not in planners:
                planners[w.arm] = plan.Planner(w.arm, {a: where(a) for a in B.SEATS}, {})
            p = planners[w.arm]
            p.look_at({c: (x, None) for c, x in w.cubes.items()})
            p.hold(w.hold)
            for q in at(0.004):
                p._pose(q, A.GRIP_OPEN + w.grip * (A.GRIP_CLOSED - A.GRIP_OPEN))
                c = p.d.contact
                for (i, j), d in zip(c.geom, c.dist):
                    if {p.kind[i], p.kind[j]} in ({"me", "cube"}, {"held", "cube"}):
                        words = p._say(i, j)
                        near("its own cube" if words.split(" - ")[1] in own else "a cube", 1000 * d, f"{w.holds and w.holds + ' in '}arm {w.arm}: {words}")
        return out
