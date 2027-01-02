"""``./edwin stop`` from another terminal (``halt.py``): a program that moves an arm hears it, in the middle of a move and between two; every arm that answers is
stopped, whoever moves it; and it never says an arm is stopped when no real one answers."""

import os
import shlex
import subprocess
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import Lab, in_a_thread  # noqa: E402

from edwin_real import driver, halt, move, usb  # noqa: E402
from edwin_real import model as M  # noqa: E402
from edwin_real.driver import Arm, ArmError, Stopped  # noqa: E402

MOVING = ("ExecuteWaypointTrajectory", "PlayPreComputedJointTrajectory", "SendGripperCommand", "ExecuteAction")
STOPS = ("Stop", "ApplyEmergencyStop")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    return tmp_path


def sent(s, what=MOVING) -> int:
    return sum(c in what for c in s.calls)


def until(f, s=20.0):
    end = time.time() + s
    while not f():
        assert time.time() < end, "it never came"
        time.sleep(0.005)


def still(*arms):
    q = [s.q.copy() for s in arms]
    time.sleep(0.4)
    return all(s.path is None and np.allclose(s.q, a, atol=0.05) for s, a in zip(arms, q))


# ---- the program that moves an arm ------------------------------------------------------------------------------------------
def test_in_the_middle_of_a_move(home, arm_on, make_guards):
    with arm_on(q=M.HOME, rate=3) as (s, arm):
        in_a_thread(lambda: (until(lambda: s.path is not None and s.q[0] > 5), halt.say()))
        with pytest.raises(Stopped, match="somebody typed 'stop'"):
            arm.joint(1, 60)
        assert 5 < s.q[0] < 50 and still(s) and "ApplyEmergencyStop" in s.calls                        # as Ctrl+C does
        n = sent(s)
        arm.clear_fault()
        for f in (lambda: arm.joint(1, -5), lambda: arm.gripper(0.5)):                                # this program moves nothing more, even once that's cleared
            with pytest.raises(Stopped):
                f()
        assert sent(s) == n
        with Arm(s.ip, ("a", "b"), make_guards(), go=True, port=s.port, say=lambda *_: None) as b:     # what's typed afterwards does
            assert b.joint(1, -5).sent


def test_between_two_moves(home, arm_on):
    with arm_on(q=M.HOME) as (s, arm):
        assert arm.joint(1, 5).sent and arm.gripper(0.5)["sent"]
        n = sent(s)
        halt.say()
        for f in (lambda: arm.joint(1, 5), lambda: arm.gripper(0.0)):
            with pytest.raises(Stopped):
                f()
        assert sent(s) == n and not s.faults and arm.read().still


# ---- the command ------------------------------------------------------------------------------------------------------------
@pytest.fixture
def lab(tmp_path, monkeypatch, request):
    with Lab(tmp_path, monkeypatch, drawn=False, rate=getattr(request, "param", 1.5)) as x:
        x.marked()
        yield x


def turns(lab, n, deg=60):
    """A program that turns arm ``n`` by its first joint, in a terminal of its own; it's well on its way."""
    s = lab.arms[n]
    was = s.q[0]
    th = in_a_thread(lambda: lab.main.main(shlex.split(f"--seat {n} --alone --go joint 1 {deg}")))
    until(lambda: abs(s.q[0] - was) > 5)
    return th


@pytest.mark.parametrize("deaf", (False, True))
def test_every_arm_is_stopped(lab, monkeypatch, capsys, deaf):
    """``deaf``: what moves them doesn't look at the note, as a program that hangs or one on another PC. Kinova's own stop does it alone."""
    if deaf:
        monkeypatch.setattr(halt, "said", lambda: 0)
    was = {n: s.q.copy() for n, s in lab.arms.items()}
    th = [turns(lab, n) for n in (2, 4)]
    capsys.readouterr()
    assert lab.edwin("stop") == 0
    assert still(*lab.arms.values())
    said = capsys.readouterr().out
    assert all(f"arm {n} stands still" in said for n in (2, 3, 4)) and "no answer from arm 1" in said
    assert all(5 < abs(lab.arms[n].q[0] - was[n][0]) < 55 for n in (2, 4)) and np.allclose(lab.arms[3].q, was[3], atol=0.3)
    assert all("Stop" in s.calls for s in lab.arms.values())
    [t.join(10) for t in th]
    assert not any(t.is_alive() for t in th) and still(*lab.arms.values())
    for n in (2, 4):                                             # and the lines that bring one back
        assert lab.edwin(f"--seat {n} --go clear") == 0 and lab.edwin(f"--seat {n} --camera --go --speed 3 home") == 0


def test_one_arm(lab, capsys):
    th = turns(lab, 4)
    assert lab.edwin("--seat 4 stop") == 0 and still(lab.arms[4])
    th.join(10)
    assert not th.is_alive() and "arm 4 stands still" in capsys.readouterr().out
    assert not any(sent(lab.arms[n], STOPS) for n in (2, 3))


def test_when_one_cannot_be_reached_it_says_so(lab, monkeypatch, capsys):
    there = usb.plugs()
    monkeypatch.setattr(usb, "plugs", lambda: [*there, usb.Plug("arm99")])
    real = driver.Arm

    def arm(ip, login, g, plug=None, **kw):
        if plug == "arm99":
            raise driver.LinkLost("no arm answers on arm99")
        return real(ip, login, g, plug=plug, **kw)

    monkeypatch.setattr(driver, "Arm", arm)
    assert lab.edwin("stop") == 1
    said = capsys.readouterr().out
    assert "on the plug arm99: NOT stopped from here" in said and all(f"arm {n} stands still" in said for n in (2, 3, 4))


def test_an_arm_that_goes_on_after_every_stop(lab, monkeypatch, capsys):
    def no(why):
        def f(self):
            raise ArmError(why)
        return f

    monkeypatch.setattr(Arm, "stop", no("the arm refused Stop"))
    monkeypatch.setattr(Arm, "quick_stop", no("it still moves after the quick stop"))
    monkeypatch.setattr(halt, "said", lambda: 0)
    turns(lab, 4)
    assert lab.edwin("stop") == 1
    said = capsys.readouterr().out
    assert "arm 4 STILL MOVES" in said and "power switch" in said and "arm 2 stands still" in said


def test_with_no_real_arm_there_it_says_no(home, monkeypatch, capsys):
    from edwin_real.__main__ import main

    monkeypatch.setenv("EDWIN_ARM_LOGIN", "a:b")
    monkeypatch.setattr(usb, "plugs", lambda: [])
    before = halt.said()
    assert main(["stop"]) == 1
    said = capsys.readouterr().out
    assert said.startswith("NO: no real arm answers") and "stand" not in said and "stopped (" not in said
    assert halt.said() != before                                # a program of this PC hears it all the same


# ---- a game -----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lab", (8,), indirect=True)
@pytest.mark.parametrize("when", ("between two moves", "during one"))
def test_a_game(lab, monkeypatch, capsys, tmp_path, when):
    real, k, then = move.play, [0], {}

    def stop():
        then["said"] = lab.edwin("stop")
        then["sent"] = {n: sent(s) for n, s in lab.arms.items()}

    def play(*a, **kw):
        k[0] += 1
        if k[0] == 3 and when == "between two moves":
            stop()
        elif k[0] == 3:
            in_a_thread(lambda: (until(lambda: any(s.path is not None for s in lab.arms.values())), stop()))
        return real(*a, **kw)

    monkeypatch.setattr(move, "play", play)
    assert lab.edwin(f"play connect5 --team follower --no-pictures --go --out {(tmp_path / 'out').as_posix()}") == 1
    until(lambda: "sent" in then)
    assert k[0] == 3 and then["said"] == 0 and still(*lab.arms.values())
    assert {n: sent(s) for n, s in lab.arms.items()} == then["sent"], "something moved after the stop"
    assert "somebody typed 'stop'" in capsys.readouterr().out
    assert any(s.faults for s in lab.arms.values()) == (when == "during one")


# ---- the short command on franka2 ---------------------------------------------------------------------------------------------
@pytest.mark.skipif(os.name != "posix", reason="a Linux shell's")
def test_edwin_stop_is_heard_before_python_has_started(tmp_path):
    e = tmp_path / "edwin-coord"
    for d in ("home", "repo/fourarms", "venv/bin", "venv-old/bin"):
        (e / d).mkdir(parents=True)
    (e / "repo/fourarms/board.py").touch()
    for v in ("venv", "venv-old"):
        (e / v / "bin/python").write_text('#!/bin/bash\n[ -f "$EDWIN_REAL_HOME/stop" ] && echo "heard: $*" || echo "nothing: $*"\n')
        (e / v / "bin/python").chmod(0o755)
    wrapper = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "franka2", "edwin")

    def edwin(line):
        r = subprocess.run(["bash", wrapper, *line.split()], env={**os.environ, "HOME": str(tmp_path)}, capture_output=True, text=True)
        (e / "home" / halt.NOTE).unlink(missing_ok=True)
        assert r.returncode == 0, r.stderr
        return r.stdout.strip()

    assert edwin("stop") == "heard: -m edwin_real stop" and edwin("--seat 4 stop") == "heard: -m edwin_real --seat 4 stop"
    assert edwin("old stop") == "heard: -m edwin_real stop"
    for line in ("doctor", "--seat 4 --camera --go home", "llm stop"):
        assert edwin(line) == f"nothing: -m edwin_real {line}"
    assert edwin("panel --go") == "nothing: -m fourarms panel --go"                                # the games' own page
