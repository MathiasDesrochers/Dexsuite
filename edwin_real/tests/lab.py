"""The lab on pretend arms: three Gen3 lite with the real ones' seats around the printed grid, a fourth that is broken and switched off, a camera on
each hand. Every command typed as for the real ones is run by the real code; only the cables end in pretend arms (``standin.py``), pretend cubes
(``pretend.py``) and drawn pictures (``pretendcam.py``).

Each arm stands a little off where the board has it, over a table that holds its fingertips up, and comes to rest a little low, as the real ones do.
A person's part is played too: the keys of ``touch``, and arm 1 stood up by hand.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import itertools
import os
import shlex
import threading
from types import SimpleNamespace

import numpy as np

from edwin_real import camfind, camlook, doctor, driver, eye, move, others, pretend, seats, touch, usb
from edwin_real import cameras as C
from edwin_real import model as M
from edwin_real import place as P
from edwin_real.standin import StandIn
from fourarms import board as B

DEG = M.DEG
HANDS = (2, 3, 4)
OFF = {2: ([0.009, -0.006, 0.006], 1.2), 3: ([-0.007, 0.010, -0.005], -1.5), 4: ([0.006, 0.008, 0.002], 1.0)}      # m, deg, from where the board has them
RATE = float(os.environ.get("EDWIN_LAB_RATE", 20))      # how much faster than real the pretend arms live: less on a slow PC


class Somebody:
    """Looks at the fingertips and presses what brings them onto the mark, to half a mm. ``off``: {mark: mm beside it, once}."""

    def __init__(self, t, s, true, off=()):
        self.t, self.s, self.true, self.off, self.pressed, self.again = t, s, true, dict(off), [], []
        self.first: dict = {}                                                     # {mark: how far off it (mm) the arm came by itself}

    def __iter__(self):
        size = 5.0
        while True:
            t = self.t
            if t.at is None:                                            # after a "no": that mark again
                yield str(next(iter(self.again))), 1
                continue
            tip = self.true.to_table(M.hand_point(np.radians(self.s.q), touch.TIP))
            off = 1000 * (P.on_table(t.mark) - tip)[:2] + self.off.get(t.mark, 0.0)
            self.first.setdefault(t.mark, float(np.linalg.norm(off)))
            i = int(np.abs(off).argmax())
            want = 1.0 if abs(off[i]) <= 3.5 else 5.0
            if size != want:
                size = touch.STEPS[(touch.STEPS.index(size) + 1) % len(touch.STEPS)]
                key = "step", 1
            elif abs(off[i]) > size / 2 + 0.05:
                key = (("right", "left"), ("away", "near"))[i][int(off[i] < 0)], max(1, round(abs(off[i]) / size))
            elif not t.on:
                key = "touch", 1
            else:
                self.again = [t.mark]
                self.off.pop(t.mark, None)
                key = "here", 1
            self.pressed.append(key)
            yield key


def weight(s, seed=0):
    """As the real arms on 30 Dec: they come to rest with the fingertips 0.7 mm under where they were asked to be, give or take 0.3."""
    rng = np.random.default_rng(seed)

    def f():
        q = np.radians(s.q)
        lower = (M.hand_point(q + [0, 1e-4, 0, 0, 0, 0], touch.TIP)[2] - M.hand_point(q, touch.TIP)[2]) / 1e-4         # m a rad of joint 2
        return np.degrees([0, -0.001 * np.clip(rng.normal(0.7, 0.3), 0.1, 1.4) / lower, 0, 0, 0, 0])

    return f


def true_place(arm: int, off: dict = OFF) -> P.Place:
    """Where that pretend arm truly stands."""
    d, turn = off[arm]
    n = P.nominal(arm)
    return P.Place(arm, n.pos + d, n.yaw + turn * DEG)


class Lab:
    def __init__(self, home, monkeypatch, game: str = "connect5", at: dict | None = None, rate: float = RATE, drawn: bool = True, off: dict = OFF):
        """``at``: {cube: pocket}, where the cubes lie (default: home). ``drawn`` False: no pictures, for a PC that can't draw. ``off``: how far each arm
        stands from where the board has it."""
        import edwin_real.__main__ as main

        self.home, self.main, self.st, self.rate = home, main, contextlib.ExitStack(), rate
        monkeypatch.setenv("EDWIN_REAL_HOME", str(home))
        monkeypatch.setenv("EDWIN_ARM_LOGIN", "a:b")
        self.true = {n: true_place(n, off) for n in HANDS}
        for n in B.SEATS:
            seats.give("gen3_lite", f"N{n}", n)
            seats.give("camera", f"CAM{n}", n)
        others.saw("N1", SimpleNamespace(q=eye.left(), grip=1.0), "2026-12-31 15:00")                # arm 1, as he left it
        self.cubes = pretend.Cubes(dict(B.HOME if at is None else at), self.true)
        self.arms = {n: self.st.enter_context(StandIn(rate=rate, serial=f"N{n}")) for n in HANDS}
        for n, s in self.arms.items():
            s.table = -self.true[n].pos[2]
            s.sag = lambda low=weight(s, n): np.clip(low(), -0.23, 0.23)         # deg: the most the real ones were off at an end
            self.cubes.join(n, s)
        self.pictures: list = []                                                  # whose camera, each time
        if drawn:
            from edwin_real.pretendcam import Eyes

            self.eyes = Eyes(game, self.arms, self.true, self.cubes, eye.left())
            take = self.eyes.take

            def one(seat, wait=0.0):
                self.pictures.append(seat)
                return take(seat, wait)

            self.eyes.take = one
            self.eyes.find_light = C.load_light                                    # drawn pictures have one light: how it's found is test_cameras.py's

        real, on = driver.Arm, {s.serial: s for s in self.arms.values()}
        plugs = {f"arm{20 + n}": s.serial for n, s in self.arms.items()}          # as Linux names them: the number says nothing

        def arm(ip, login, g, plug=None, expect=None, port=None, **kw):
            expect = expect or plugs.get(plug)
            assert expect in on, "that would be a real arm"
            return real("127.0.0.1", login, g, port=on[expect].port, expect=expect, **kw)

        def read(login, serial):
            from edwin_real import guards

            if serial in on:
                with arm(None, login, guards.Guards(), expect=serial, say=lambda *_: None) as a:
                    return a.read()

        monkeypatch.setattr(driver, "Arm", arm)
        monkeypatch.setattr(main, "Arm", arm)
        monkeypatch.setattr(doctor, "gen3_serials", lambda login: {s: s for s in on})
        monkeypatch.setattr(doctor, "gen3_plug", lambda login, s: s if s in on else None)
        monkeypatch.setattr(others, "_read", read)
        monkeypatch.setattr(usb, "plugs", lambda: [usb.Plug(p) for p in plugs])

        drive = touch.drive                                                        # the person at the arms
        monkeypatch.setattr(touch, "Keyboard", contextlib.nullcontext)
        monkeypatch.setattr(touch, "drive", lambda t, keys, keep, say=print: drive(
            t, itertools.islice(Somebody(t, self.arms[t.first.arm], self.true[t.first.arm]), 200), keep, say))

        lab = self

        class Program:
            """In the place of ``cameras.Cameras``: no camera is opened."""

            def __init__(self, seats_=C.SEATS, **_):
                self.seats = tuple(seats_)

            def start(self, *_):
                return lab.eyes

            def __enter__(self):
                return lab.eyes

            def __exit__(self, *_):
                pass

        monkeypatch.setattr(C, "Cameras", Program)
        monkeypatch.setattr(camlook, "Cameras", Program)
        monkeypatch.setattr(C.Remote, "alive", lambda self: None)
        monkeypatch.setattr(camfind, "glass", lambda serial, size: (eye.boardfind.BOOK, "the book's"))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.st.close()
        if hasattr(self, "eyes"):
            self.eyes.close()

    def stand_up(self, off=(1.0, -0.8, 0.9, -1.0, 0.7, 1.2)):
        """Somebody stands arm 1 up by hand, a little off its plan."""
        self.eyes.arm1_q = eye.plan() + np.array(off) * DEG

    def marked(self):
        """As after everybody's marks: the places kept, to a millimetre, and the arms where they wait, their fingers open, their cables seen."""
        from edwin_real import look

        rng = np.random.default_rng(1)
        for n, t in self.true.items():
            P.Place(n, t.pos + rng.uniform(-.0006, .0006, 3), t.yaw + rng.uniform(-.001, .001), 0.0, 0.0, "pretend", {1: np.zeros(3)}).save(
                str(self.home / f"place_{n}.json"))
            s = self.arms[n]
            s.q = move.table_home(n) / DEG
            s.grip = s._grip_to = 0.0
            look.note_cable(s.serial, "free")

    def edwin(self, line: str) -> int:
        """``./edwin <line>``, as typed."""
        print(f"\n$ ./edwin {line}")
        try:
            return self.main.main(shlex.split(line))
        finally:
            gc.collect()                                                          # typed, each line is a program of its own, and its memory goes with it


def in_a_thread(f):
    t = threading.Thread(target=f, daemon=True)
    t.start()
    return t


@functools.lru_cache(maxsize=1)
def can_draw() -> bool:
    """A PC without a screen or a card may not draw: then the tests that need pictures are left out."""
    try:
        from edwin_real.pretendcam import Drawn, standing

        d = Drawn()
        seen = d.photo(4, standing(), {}, (64, 36)).std() > 5
        d.close()
        return seen
    except (Exception, SystemExit):
        return False
