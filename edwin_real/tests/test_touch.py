"""The four marks from the keyboard: somebody who looks at the fingertips and presses keys, on a pretend arm with a table."""

import os
import re
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from edwin_real import guards, move, sheet, touch
from edwin_real import model as M
from edwin_real import place as P
from edwin_real.driver import Arm
from edwin_real.standin import StandIn

DEG = M.DEG


def test_keys():
    assert touch.words("\x1b[C\x1b[C\x1b[C\x1b[Bt") == [("right", 3), ("near", 1), ("touch", 1)]
    assert touch.words("  -\n") == [("step", 2), ("down", 1), ("here", 1)]
    assert touch.words("T\x1b[5~\x1b[6~\x1b[3~z\x1bOA") == [("touch", 1), ("up", 1), ("down", 1), ("away", 1)]


@pytest.mark.skipif(sys.platform == "win32", reason="a Linux terminal")
def test_the_keyboard(monkeypatch):
    import pty

    a, b = pty.openpty()
    monkeypatch.setattr(sys, "stdin", os.fdopen(b, "r"))
    with touch.Keyboard() as k:
        os.write(a, b"\x1b[D\x1b[D")
        assert next(iter(k)) == ("left", 2)
    os.close(a)


class Somebody:
    """Looks at the fingertips and presses what brings them onto the mark, to half a mm. ``off``: {mark: mm beside it, once}."""

    def __init__(self, t, s, true, off=()):
        self.t, self.s, self.true, self.off, self.pressed = t, s, true, dict(off), []

    def __iter__(self):
        size = 5.0
        while True:
            t = self.t
            if t.at is None:                                            # after a "no": that mark again
                yield str(next(iter(self.again))), 1
                continue
            tip = self.true.to_table(M.hand_point(np.radians(self.s.q), touch.TIP))
            off = 1000 * (P.on_table(t.mark) - tip)[:2] + self.off.get(t.mark, 0.0)
            i = int(np.abs(off).argmax())
            if (abs(off[i]) > 3.5) != (size == 5.0):
                size = 6.0 - size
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


def tilted(s, true, slope, q):
    was, will = (true.to_table(M.hand_point(np.radians(x), touch.TIP)) for x in (s.q, q))
    return s.q if will[2] < min(was[2], -slope * (will[0] + 0.11)) else q


def session(seat, tmp_path, off=(), up=0.035, slope=0.0, sag=weight):
    n = P.nominal(seat)
    true = P.Place(seat, n.pos + [0.018, -0.012, up], n.yaw + 3 * DEG)            # its base isn't quite where somebody said
    with StandIn(q=move.table_home(), rate=10) as s:
        s.grip, s._grip_to, s.table = 1.0, 1.0, -true.pos[2]
        s.sag = sag(s)
        if slope:                                                                 # the table goes down along the sheet, mm a m
            s._held_up = lambda q, f=s._held_up: tilted(s, true, slope, q)
        with Arm(s.ip, ("a", "b"), guards.make(), go=True, port=s.port, say=lambda *_: None) as arm:
            t, said = touch.Touch(arm, n, speed=4.0), []
            who = Somebody(t, s, true, off)
            p = touch.drive(t, who, str(tmp_path / "place.json"), said.append)
            assert arm.guards.margin == 0.050 and arm.guards.others is None
    return p, true, who, said


@pytest.mark.parametrize("seat", (1, 2))
def test_four_marks(seat, tmp_path):
    p, true, who, said = session(seat, tmp_path)
    assert np.linalg.norm(p.pos - true.pos) < 0.0015 and abs(p.yaw - true.yaw) < 0.4 * DEG and p.check < 0.002
    assert P.Place.load(str(tmp_path / "place.json")).measured
    moves = [sum(k[0] in touch.WAYS for k in m) for m in split(who.pressed)]
    assert len(moves) == 4 and max(moves[2:]) <= 3, f"it doesn't get closer by itself: {moves}"


def test_a_table_that_slopes(tmp_path):
    """Its far marks 4 mm lower than its first one (about 1 degree): it still gets down to them."""
    p, true, who, said = session(1, tmp_path, slope=0.018)
    assert not any("NO" in x for x in said) and 0.6 * DEG < p.lean < 1.5 * DEG
    assert np.linalg.norm((p.pos - true.pos)[:2]) < 0.002


@pytest.mark.parametrize("seat", (1, 2))
def test_the_paper_holds_a_whole_step_back(seat, tmp_path):
    """The fingertips end a step right on the paper and don't feel it yet: the next one can't move them at all. It isn't an arm that
    doesn't start (seen once in fifteen, in the pretend lab, 30 Dec)."""
    p, true, who, said = session(seat, tmp_path, up=0.0360001, sag=lambda s: lambda: np.zeros(6))
    assert [x for x in said if x.startswith("NO")] == [] and np.linalg.norm(p.pos - true.pos) < 0.0015


def split(keys):
    out = [[]]
    for k in keys:
        out[-1].append(k)
        if k[0] == "here":
            out.append([])
    return out[:-1]


def test_a_mark_touched_beside(tmp_path):
    p, true, who, said = session(1, tmp_path, off={4: 9.0})
    assert any("mark 4 comes out" in x and "touch it again" in x for x in said)
    assert np.linalg.norm(p.pos - true.pos) < 0.0015


def test_no_paper_there(tmp_path, monkeypatch):
    monkeypatch.setattr(touch, "DEEPEST", 0.010)
    with StandIn(q=move.table_home(), rate=10) as s:
        s.grip = s._grip_to = 1.0
        with Arm(s.ip, ("a", "b"), guards.make(), go=True, port=s.port, say=lambda *_: None) as arm:
            t, said = touch.Touch(arm, P.nominal(1), speed=4.0), []
            with pytest.raises(guards.Refused, match="go over a mark first"):
                t.down()
            assert touch.drive(t, iter([("touch", 1), ("away", 9), ("quit", 1)]), str(tmp_path / "p.json"), said.append) is None
            assert any("no paper yet" in x for x in said) and not (tmp_path / "p.json").exists()
            tip = P.nominal(1).to_table(M.hand_point(arm.read().q, touch.TIP))
            assert np.allclose(tip, P.on_table(1) + [0, 0.020, 0.060 - 0.010 + touch.LIFT], atol=0.002)         # 4 presses at most


# ---- the command itself, in a terminal ---------------------------------------------------------------------------------
HERE = P.Place(1, P.nominal(1).pos + [0.021, 0.015, 0.031], P.nominal(1).yaw - 4 * DEG)          # where that arm really stands


def the_arm(folder):
    """What runs in the terminal (this file, started as a program): the real command, on a pretend arm over a table. Where the
    fingertips are, which somebody at the arm would see, goes to a file."""
    import fcntl
    import termios

    from edwin_real import standin

    fcntl.ioctl(0, termios.TIOCSCTTY, 0)                                          # Ctrl+C comes from the keys, as in any terminal

    class OverATable(StandIn):
        def __init__(self, **kw):
            super().__init__(**{**kw, "rate": 10})
            self.table, self.sag = -HERE.pos[2], weight(self)
            threading.Thread(target=self.show, daemon=True).start()

        def show(self):
            while True:
                np.save(os.path.join(folder, "q.new.npy"), self.q)
                os.replace(os.path.join(folder, "q.new.npy"), os.path.join(folder, "q.npy"))
                time.sleep(0.01)

    standin.StandIn = OverATable
    from edwin_real.__main__ import main

    sys.exit(main(["--go", "--speed", "4", "touch"]))


class Terminal:
    """A person's side of it: the keys, the screen, and the fingertips."""

    KEYS = {"away": "\x1b[A", "near": "\x1b[B", "right": "\x1b[C", "left": "\x1b[D", "step": " ", "touch": "t", "here": "\r", "quit": "q"}

    def __init__(self, folder):
        import pty

        self.folder, self.screen, self.at, self.mark, self.on = folder, "", True, None, False
        self.fd, tty = pty.openpty()
        self.p = subprocess.Popen([sys.executable, os.path.abspath(__file__), str(folder)], stdin=tty, stdout=tty, stderr=tty, start_new_session=True,
                                  env={**os.environ, "EDWIN_REAL_HOME": str(folder), "PYTHONUNBUFFERED": "1"})
        os.close(tty)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while True:
            try:
                got = os.read(self.fd, 4096)
            except OSError:                                                       # its last program is gone
                return
            self.screen += got.decode(errors="ignore").replace("\r", "")

    @property
    def q(self):
        return np.load(os.path.join(self.folder, "q.npy"))

    def asked(self):
        return re.findall(r"^mark (\d): (.*)\n", self.screen, re.M)

    def until(self, f, wait=60.0):
        end = time.time() + wait
        while not f():
            assert time.time() < end, "nothing more came:\n" + self.screen[-1500:]
            if self.p.poll() is not None:
                time.sleep(0.2)
                return
            time.sleep(0.01)

    def press(self, word, n=1):
        k = len(self.asked())
        os.write(self.fd, (self.KEYS[word] * n).encode())
        self.until(lambda: len(self.asked()) > k)
        self.look()

    def look(self):
        mark, says = self.asked()[-1]
        self.mark, self.on = int(mark), says.startswith("on the paper")

    def shows_keys(self):
        import termios

        return bool(termios.tcgetattr(self.fd)[3] & termios.ECHO)


@pytest.fixture
def terminal(tmp_path):
    t = Terminal(tmp_path)
    try:
        t.until(t.asked)
        assert t.p.poll() is None and not t.shows_keys(), t.screen
        t.look()
        yield t
    finally:
        t.p.kill()
        t.p.wait()
        os.close(t.fd)


@pytest.mark.skipif(sys.platform == "win32", reason="a Linux terminal")
def test_the_command_in_a_terminal(terminal, tmp_path):
    t = terminal
    for word, n in Somebody(t, t, HERE):
        t.press(word, n)
        if t.p.poll() is not None:
            break
    assert t.p.wait(60) == 0, t.screen
    p = P.Place.load(str(tmp_path / "place.json"))
    off, turn = 1000 * np.linalg.norm(p.pos - HERE.pos), abs(p.yaw - HERE.yaw) / DEG
    print(f"the place is {off:.2f} mm and {turn:.2f} deg off, the fourth mark was {1000 * p.check:.1f} mm off")
    assert p.measured and off < 1.5 and turn < 0.4
    assert "Kept in" in t.screen and "back to where the table's arms wait" in t.screen and t.shows_keys()
    assert np.allclose(np.load(tmp_path / "standin.npz")["q"], move.table_home(), atol=0.5 * DEG)


@pytest.mark.skipif(sys.platform == "win32", reason="a Linux terminal")
@pytest.mark.parametrize("key, code, says", [("q", 1, "back to where the table's arms wait"), ("\x1b[A\x03", 130, "stopped by Ctrl+C")])
def test_stopping_it_before_the_end(terminal, tmp_path, key, code, says):
    os.write(terminal.fd, key.encode())
    assert terminal.p.wait(60) == code
    terminal.until(lambda: says in terminal.screen)
    assert says in terminal.screen and terminal.shows_keys() and not (tmp_path / "place.json").exists()


if __name__ == "__main__":
    the_arm(sys.argv[1])
