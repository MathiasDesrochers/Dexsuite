"""The lab on pretend arms: three Gen3 lite with the real ones' numbers and seats around one table, a fourth that is broken and
switched off, a camera on each hand and a wide one. Every command typed as for the real ones is run by the real code; only the
cables end in pretend arms (``standin.py``) and pretend cameras (``pretendcam.py``).

Each arm stands a little off where somebody said, over a table that holds its fingertips up, and comes to rest a little low, as the
real ones do. A person's part is played too: the keys of ``touch``, and the cube that is where it should be.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import os
import shlex
import threading
from types import SimpleNamespace

import numpy as np

from edwin_real import camfind, camlook, doctor, driver, move, others, seats, touch
from edwin_real import cameras as C
from edwin_real import game as G
from edwin_real import model as M
from edwin_real import place as P
from edwin_real.standin import StandIn

DEG = M.DEG
TOP = {"4": [0, -320, 90], "2": [-320, 0, 0], "3": [0, 320, -90], "1": [640, 320, -90]}      # arm 2 at the top end, arm 1 at its corner
# the table as it was built, in the sheet's axes: a square of 640 mm, the board at 45 degrees, its middle 60 mm toward arm 4
SQUARE = {"2": [60, -452.5, 45], "4": [-392.5, 0, 45], "3": [60, 452.5, -135], "1": [512.5, 0, -135]}
OFF = {4: ([0.012, -0.009, 0.031], 1.5), 2: ([-0.014, 0.010, 0.028], -2.0), 3: ([0.008, 0.015, 0.034], 2.5)}      # m, deg
RATE = float(os.environ.get("EDWIN_LAB_RATE", 20))      # how much faster than real the pretend arms live: less on a slow PC
BROKEN = np.array([-6.0, 27.0, 158.0, -77.0, -17.0, -98.0]) * DEG                             # how arm 1 was left on 29 Dec 2026
CAMERAS = {"CAM-X": 4, "CAM-Y": 2, "CAM-Z": 3}                                               # {serial: the hand it's on}


class Lab:
    def __init__(self, home, monkeypatch, said: dict, rate: float = RATE, kind: str | None = None, off: dict = OFF, eye_q=None):
        """``said``: where the arms stand (``table.json``); ``kind``: "square"; ``off``: how far each truly is from there. ``eye_q``: arm 1 stands
        like that (rad), a camera on its hand: it only looks (``eye.py``)."""
        from test_touch import Somebody, weight

        import edwin_real.__main__ as main

        self.home, self.main, self.st, self.rate = home, main, contextlib.ExitStack(), rate
        self.let_go: list = []                                # [(arm, joints (rad))]: where each cube was let go
        monkeypatch.setenv("EDWIN_REAL_HOME", str(home))
        monkeypatch.setenv("EDWIN_ARM_LOGIN", "a:b")
        self.kind, self.eye_q = kind, eye_q
        self.table(said)
        self.true = {n: P.Place(n, P.nominal(n).pos * [1, 1, 0] + d, P.nominal(n).yaw + t * DEG) for n, (d, t) in off.items()}      # d's z: from the table
        for n in (1, 2, 3, 4):
            seats.give("gen3_lite", f"N{n}", n)
        others.saw("N1", SimpleNamespace(q=BROKEN, grip=0.0), "2026-12-29 23:48")
        self.arms = {n: self.st.enter_context(StandIn(rate=rate, serial=f"N{n}")) for n in OFF}
        for n, s in self.arms.items():
            s.table, s.leaves = -self.true[n].pos[2], True
            s.sag = lambda low=weight(s, n): np.clip(low(), -0.23, 0.23)         # deg: the most the real ones were off at an end

        real, on, lab = driver.Arm, {s.serial: s for s in self.arms.values()}, self

        def arm(ip, login, g, plug=None, expect=None, port=None, **kw):
            assert expect in on, "that would be a real arm"
            return real("127.0.0.1", login, g, port=on[expect].port, expect=expect, **kw)

        def read(login, serial):
            if serial in on:
                with arm(None, login, others_guards(), expect=serial, say=lambda *_: None) as a:
                    return a.read()

        def others_guards():
            from edwin_real import guards

            return guards.Guards()

        monkeypatch.setattr(driver, "Arm", arm)
        monkeypatch.setattr(main, "Arm", arm)
        monkeypatch.setattr(doctor, "gen3_serials", lambda login: {s: s for s in on})
        monkeypatch.setattr(doctor, "gen3_plug", lambda login, s: s if s in on else None)
        monkeypatch.setattr(others, "_read", read)

        # ---- the person at the arms
        drive, do = touch.drive, move.RealTable.do_move
        monkeypatch.setattr(touch, "Keyboard", contextlib.nullcontext)
        monkeypatch.setattr(touch, "drive", lambda t, keys, keep, say=print: drive(
            t, itertools.islice(Somebody(t, self.arms[t.first.arm], self.true[t.first.arm]), 200), keep, say))

        def with_its_cube(self_, n, piece, *a, **kw):
            if kw.get("with_block", len(a) < 3 or a[2]):
                lab.arms[n].block = self_.blocks[piece].side
            try:
                return do(self_, n, piece, *a, **kw)
            finally:
                lab.arms[n].block = None

        monkeypatch.setattr(move.RealTable, "do_move", with_its_cube)
        grip = StandIn._do_SendGripperCommand

        def note(s, conn, req, ans):
            if s.block and req.gripper.finger[0].value < s.grip and abs(s.grip - M.grip_for(s.block)) < 0.01:
                lab.let_go.append((int(s.serial[1:]), np.array(s.q) * DEG))
            return grip(s, conn, req, ans)

        monkeypatch.setattr(StandIn, "_do_SendGripperCommand", note)

        # ---- the cameras
        found = [camfind.Found(f"/dev/none{i}", "RealSense D435i", f"1-{i}", s, 5000, True) for i, s in enumerate(CAMERAS)]
        found.append(camfind.Found("/dev/none9", "Wide", "1-9", "CAM-W", 480, False))
        if eye_q is not None:
            found.append(camfind.Found("/dev/none8", "RealSense D435i", "1-8", "CAM-V", 5000, True))
        monkeypatch.setattr(camfind, "find", lambda *a, **k: found)
        monkeypatch.setattr(camlook, "first", self.picture)
        everyone = camlook.everyone
        monkeypatch.setattr(camlook, "everyone", lambda: everyone(shoot=self.picture))
        monkeypatch.setattr(C.Remote, "alive", lambda self: None)
        self.opened = []

        class Pretend(C.Cameras):
            def __init__(self_, seats_=C.SEATS, pretend=False, **kw):
                missing = [s for s in seats_ if seats.serial_at("camera", s) is None]
                assert not missing, f"camera {missing} has no seat"
                lab.opened.append(tuple(seats_))
                super().__init__(seats_, pretend=True, **kw)

            def start(self_, *a):
                super().start(*a)
                if 1 in self_.keepers and lab.eye_q is not None:
                    lab.arm1_sees(self_)
                return self_

        monkeypatch.setattr(C, "Cameras", Pretend)
        monkeypatch.setattr(camlook, "Cameras", Pretend)
        start, stop = G.RealMirror.__init__, G.RealMirror.close

        def begin(m, *a, **kw):
            start(m, *a, **kw)
            if m.cams is not None and not m.pretend:
                from edwin_real.pretendcam import Eyes

                m.eyes = Eyes(SimpleNamespace(table=m.table, game=m.game, pretend=self.arms, has_wide=m.has_wide, looks_only=m.looks_only), m.cams)
                m.eyes.eye_q = self.eye_q
                m.eyes.once()
                m.eyes.start()

        monkeypatch.setattr(G.RealMirror, "__init__", begin)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.st.close()

    def table(self, said: dict):
        """Somebody writes where the arms stand."""
        (self.home / "table.json").write_text(json.dumps({"arms": said, **({"table": self.kind} if self.kind else {})}))

    def arm1_sees(self, cams, scene: str = "tictactoe"):
        """What arm 1's camera shows from where it stands now: the printed board, without cubes."""
        from edwin_real import eye
        from edwin_real.pretendcam import Paper

        cams.tell(1, eye.eye_photo(Paper(eye.stand(getattr(self, "scene", scene))), self.eye_q, cams.size(1), eye.fingers_now()))

    def picture(self, f, frames=1, wait=0):
        """What a camera sees while the hands open one by one: its own fingers large, the others' small."""
        img = np.random.default_rng(len(f.serial) + ord(f.serial[-1])).integers(40, 200, (90, 160, 3)).repeat(8, axis=0).repeat(8, axis=1).astype(np.uint8)
        for n, s in self.arms.items():
            size, x = (240, 640) if CAMERAS.get(f.serial) == n else (12, 120 + 200 * n)
            for side in (-1, 1):
                a = x + side * (20 + int((1 - s.grip) * size))
                img[720 - 2 * size:, max(0, a - size // 2):a + size // 2] = 15
        return img

    def edwin(self, line: str) -> int:
        """``./edwin <line>``, as typed."""
        print(f"\n$ ./edwin {line}")
        return self.main.main(shlex.split(line))

    def play(self, line: str) -> dict:
        """``./edwin play <line>``, as typed."""
        from edwin_game import run

        print(f"\n$ ./edwin play {line}")
        return run.main(["--backend", "real", "--out", str(self.home / "runs"), *shlex.split(line)])

    def tip(self, n: int, q=None) -> np.ndarray:
        """Where this arm's closed fingertips are over the table (m), by where it truly stands."""
        return self.true[n].to_table(M.hand_point(np.array(self.arms[n].q) * DEG if q is None else q, touch.TIP))

    def cube(self, n: int, q) -> np.ndarray:
        """Where the middle of a 40 mm cube is that this arm lets go of there (m): a hand that leans takes it a little farther out than
        its middle, as far as its lean says (``moves_gen3.cube_grasp``)."""
        from edwin_sim.moves_gen3 import cube_grasp

        down = M.frames(np.asarray(q, float)[None])[0][0, 5] @ [0.0, 0.0, 1.0]
        lean = round(math.acos(min(1.0, -down[2])) / DEG)                       # whole degrees: the arm itself is up to 0.23 off
        out = round(math.atan2(*-self.true[n].pos[1::-1]) / (math.pi / 2)) * math.pi / 2
        ahead = cube_grasp(0.04, 0.0, lean=lean * DEG).ahead if lean > 1 else 0.0
        return self.tip(n, q) - ahead * np.array([math.cos(out), math.sin(out), 0.0])
