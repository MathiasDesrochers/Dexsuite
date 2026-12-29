"""Check 1, the arm: what it refuses before it moves, what stops it while it moves, and that it holds whatever happens."""

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from edwin_real.driver import ArmError, ArmFault, LinkLost, NoGo
from edwin_real.guards import Refused
from edwin_real.so101 import angles as A
from edwin_real.so101 import model
from edwin_real.so101.bus import KEPT, REG
from edwin_real.so101.driver import Arm, Pushing, ask_stop
from edwin_real.so101.standin import Clock, FastClock, StandIn

from .conftest import known

DEG = model.DEG
HOME = model.HOME
TORQUE = REG["torque_on"][0]


def on(s):
    return [s._get(k, "torque_on") for k in range(6)] == [1] * 6


def holds(s, seconds=3.0, by=0.5):
    """The motors are on and the arm stays where it is, with nobody talking to it."""
    s.step()
    a = s.q.copy()
    s.clock.sleep(seconds)
    s.step()
    return on(s) and np.abs(s.q - a).max() < by * DEG


def moving_orders(s):
    return [w for w in s.writes if w[1] >= KEPT]


# ---- reading, and nothing without --go ----------------------------------------------------------------------------------
def test_reading_writes_nothing(rig):
    with rig(go=False) as (s, arm):
        r = arm.read()
        assert np.abs(r.q[:5] - HOME).max() < 2 * DEG and r.on.all() and r.volts == 5.0 and not r.warnings
        str(r)
        assert not s.writes


def test_without_go_nothing_is_sent(rig):
    said = []
    with rig(go=False, said=said) as (s, arm):
        r = arm.joint(1, 20)
        assert not r.sent and "NOT sent" in said[-1]
        arm.gripper(30 * DEG)
        with pytest.raises(NoGo):
            arm.off(held=True)
        assert not s.writes
    with rig(go=False, on=False) as (s, arm):
        with pytest.raises(NoGo):
            arm.on()
        assert not s.writes


# ---- an arm that may not be moved ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("volts,word", ((3.9, "too weak"), (12.0, None), (8.8, "WRONG SUPPLY")))
def test_the_supply(rig, volts, word):
    with rig(volts=volts) as (s, arm):
        s._set(0, "max_voltage", 80 if volts < 9 else 140)
        if word is None:
            arm.joint(1, 5)
            return
        with pytest.raises(ArmError, match=word):
            arm.joint(1, 5)
        assert not moving_orders(s)


def test_angles_unknown_unchecked_or_of_before(rig):
    with rig(known_as=lambda s: known(s, checked=False)) as (s, arm):
        with pytest.raises(ArmError, match="haven't been checked"):
            arm.joint(1, 5)

    def before(s):
        a = known(s)
        a.motors["elbow_flex"]["offset"] += 3
        return a

    with rig(known_as=before) as (s, arm):
        with pytest.raises(ArmError, match="elbow_flex was calibrated again"):
            arm.joint(1, 5)
    with rig(known_as=lambda s: None, on=False) as (s, arm):
        with pytest.raises(ArmError):
            arm.on()
        assert not s.writes


def test_hot_moving_and_off(rig):
    with rig() as (s, arm):
        s.heat[2] = 56
        with pytest.raises(ArmError, match="56 C"):
            arm.joint(1, 5)
        s.heat[2] = 31
        arm.bus.put(4, "torque_on", 0)
        n = len(s.writes)
        with pytest.raises(ArmError, match="wrist_flex off"):
            arm.joint(1, 5)
        assert len(s.writes) == n


def test_a_motor_that_does_not_answer():
    s = StandIn(clock=FastClock())
    s.silent = {4}
    with s:
        with pytest.raises(LinkLost, match="4 .wrist_flex"):
            Arm(s.port, None, None, clock=s.clock).connect()
        s.silent = set(range(1, 7))
        with pytest.raises(LinkLost, match="power supply"):
            Arm(s.port, None, None, clock=s.clock).connect()


# ---- on and off -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("stale", (0, 2047, 4095))
def test_switching_on_never_jumps(rig, stale):
    """A motor goes to its old goal when it's switched on. Here every old goal is far away."""
    q = np.array([20, -40, 60, 30, -50.0, 10]) * DEG
    with rig(q=q, on=False) as (s, arm):
        for k in range(6):
            s._set(k, "goal", stale)
            s._set(k, "goal_speed", 3000)
        far = 0.0
        sleep = s.clock.sleep

        def watched(x):
            nonlocal far
            sleep(x)
            s.step()
            far = max(far, np.abs(s.q - q).max())

        s.clock.sleep = watched
        arm.on()
        assert on(s) and far < 1.5 * DEG
        s.held = False
        assert holds(s)


def test_the_standin_does_jump_when_switched_on_naively():
    """So that the test above means something."""
    s = StandIn(q=np.zeros(5), clock=FastClock())
    s.held = True
    s._set(0, "goal", 1000)
    s._set(0, "torque_on", 1)
    s.clock.sleep(2)
    s.step()
    assert abs(s.q[0]) > 40 * DEG


def test_off_only_folded_or_held(rig):
    with rig() as (s, arm):
        with pytest.raises(Refused, match="THE ARM FALLS"):
            arm.off()
        assert on(s)
        arm.rest()
        arm.off()
        assert not any(s._get(k, "torque_on") for k in range(6))
    with rig() as (s, arm):
        arm.off(held=True)
        s.clock.sleep(2)
        s.step()
        assert s.q[1] < HOME[1] - 5 * DEG                # the stand-in fell: that's what the warning is about


# ---- stopped in the middle of a path --------------------------------------------------------------------------------------
def test_a_stop_on_purpose_stops_and_holds(rig):
    with rig() as (s, arm):
        arm.joint(1, 60, stop_after=2.0)
        got = arm.last_stop
        assert 5 * DEG < s.q[0] < 40 * DEG and got["still"] and got["on"] and got["deg"] < 1.5
        assert holds(s)
        arm.home()                                       # and it goes on from there
        assert abs(s.q[0]) < 1 * DEG


FAULTS = {
    "hot": (lambda s, a: s.heat.__setitem__(1, 61), ArmFault, "too hot"),
    "supply": (lambda s, a: [s._set(k, "voltage", 39) for k in range(6)], ArmFault, "."),
    "one motor off": (lambda s, a: s._set(2, "torque_on", 0), ArmFault, "went off by itself"),
    "wall": (lambda s, a: s.walls.__setitem__(0, (-9, s.q[0] + 1 * DEG)), Pushing, "shoulder_pan"),
    "wall ahead of its goal": (lambda s, a: s.walls.__setitem__(0, (s.q[0] - 3 * DEG, s.q[0] + 0.2 * DEG)), Pushing, "shoulder_pan"),
    "stop file": (lambda s, a: ask_stop(), ArmError, "asked every arm to stop"),
    "a silent motor": (lambda s, a: s.silent.add(3), LinkLost, "motor 3"),
    "cable": (lambda s, a: s.cut(), LinkLost, "gone"),
}


@pytest.mark.parametrize("what", FAULTS)
def test_what_stops_it_on_its_way(rig, what):
    do, kind, words = FAULTS[what]
    said = []
    with rig(said=said) as (s, arm):
        t0 = s.clock.now()
        s.clock.at(t0 + 2.5, lambda: do(s, arm))
        with pytest.raises(kind, match=words):
            arm.joint(1, 60)
        assert s.clock.now() - t0 < 5.5, "it went on for too long"
        assert any("STOPPING" in x for x in said)
        if what == "one motor off":
            assert [s._get(k, "torque_on") for k in range(6)] == [1, 1, 0, 1, 1, 1]
            return
        assert 3 * DEG < s.q[0] < 45 * DEG               # in the middle of its path
        # a lost link: the motors still go to the last goal they heard, a moment ahead
        assert holds(s, by=2.0 if kind is LinkLost else 0.5)
        if what.startswith("wall"):                      # it lets go of its goal: it doesn't keep pushing
            assert abs(s._get(0, "load")) < 300


def test_ctrl_c_stops_it_and_it_holds(rig):
    with rig() as (s, arm):
        def press():
            raise KeyboardInterrupt

        s.clock.at(s.clock.now() + 2.0, press)
        with pytest.raises(KeyboardInterrupt):
            arm.joint(1, 60)
        assert arm.last_stop["still"] and holds(s) and 3 * DEG < s.q[0] < 40 * DEG


def test_a_crash_in_the_program_stops_it_and_it_holds(rig):
    with pytest.raises(ZeroDivisionError):
        with rig() as (s, arm):
            s.clock.at(s.clock.now() + 2.0, lambda: 1 / 0)
            try:
                arm.joint(1, 60)
            finally:
                assert holds(s)


def test_a_noisy_line_is_asked_again(rig):
    with rig(guards=None) as (s, arm):
        s.noise = 0.004
        assert arm.joint(1, 20).end_off_deg < 0.5
        assert arm.bus.missed > 0


def test_a_stutter_of_the_pc_is_no_jump(rig):
    """This PC does something else for a second in the middle: the path waits, the arm doesn't rush after it."""
    with rig() as (s, arm):
        fastest = [0.0]
        for k in range(60):
            s.clock.at(s.clock.now() + 1.5 + 0.05 * k, lambda: fastest.append(abs(s.v[0])))
        s.clock.at(s.clock.now() + 2.0, lambda: setattr(s.clock, "t", s.clock.t + 1.0))
        arm.joint(1, 40)
        assert max(fastest) < 20 * DEG and abs(s.q[0] - 40 * DEG) < 1 * DEG


def test_it_never_knows_more_than_a_moment_ahead(rig):
    with rig() as (s, arm):
        ahead = []
        for k in range(100):
            s.clock.at(s.clock.now() + 0.5 + 0.03 * k, lambda: ahead.append(abs(s._angle(0, s._get(0, "goal")) - s.q[0])))
        arm.joint(1, 50)
        assert max(ahead) < 2.0 * DEG


def test_its_strength_is_capped_under_its_own_protection(rig):
    with rig() as (s, arm):
        arm.joint(1, 5)
        assert {s._get(k, "torque_limit") for k in range(5)} == {700} and s._get(5, "torque_limit") == 350
        for k in range(6):
            s._set(k, "overload_torque", 50)
    with rig() as (s, arm):
        for i in A.model.IDS:
            arm.settings[i]["overload_torque"] = 50
        arm.joint(1, 5)
        assert {s._get(k, "torque_limit") for k in range(5)} == {450}


def test_nothing_is_kept_in_the_motors(rig):
    """A normal session writes only what a motor forgets when its power goes."""
    with rig(on=False) as (s, arm):
        arm.on()
        arm.home()
        arm.gripper(20 * DEG)
        arm.rest()
        arm.off()
        assert s.writes and not [w for w in s.writes if w[1] < KEPT]


# ---- the gripper ----------------------------------------------------------------------------------------------------------
def test_the_gripper_holds_a_cube_gently(rig):
    with rig() as (s, arm):
        arm.gripper(model.angle_for(0.034))
        s.block = 0.022
        got = arm.gripper(model.angle_for(0.010))
        assert got["holds"] and abs(got["mm"] - 22) < 1.5
        s.clock.sleep(5)
        s.step()
        assert s._get(5, "torque_limit") == 250 and s._over[5] >= 0
        s.block = None
        assert not arm.gripper(model.CLOSED)["holds"]
        with pytest.raises(Refused):
            arm.gripper(120 * DEG)


# ---- with the wall clock: two programs, a killed one -----------------------------------------------------------------------
CHILD = """
import sys
from edwin_real.so101 import guards, pretend
from edwin_real.so101.angles import Angles
from edwin_real.so101.driver import Arm
pretend()
with Arm(sys.argv[1], Angles.load(1), guards.make(), go=True) as arm:
    print("ready", flush=True)
    arm.joint(1, 60)
"""


def child(s, home):
    known(s).save()
    env = dict(os.environ, EDWIN_REAL_HOME=str(home), PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-c", CHILD, s.port], env=env, stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "ready"
    t = time.time()
    while abs(s.q[0]) < 4 * DEG and time.time() - t < 20:
        time.sleep(0.02)
    assert s.q[0] > 3 * DEG
    return p


def test_killed_in_the_middle_it_holds(home):
    """No goodbye at all: the program is gone. The motors keep the last goal they had, a fiftieth of a second ahead."""
    with StandIn(q=HOME, on=True, clock=Clock()) as s:
        p = child(s, home)
        p.kill()
        p.wait()
        q = s.q[0]
        assert holds(s, 1.5, by=1.0)
        assert abs(s.q[0] - q) < 2 * DEG and s.q[0] < 50 * DEG


@pytest.mark.skipif(os.name != "posix", reason="SIGTERM and SIGHUP are Unix things")
@pytest.mark.parametrize("sig", ("SIGTERM", "SIGINT"))
def test_asked_to_end_it_stops_and_holds(home, sig):
    with StandIn(q=HOME, on=True, clock=Clock()) as s:
        p = child(s, home)
        p.send_signal(getattr(signal, sig))
        out = p.communicate(timeout=20)[0]
        assert "it stands still and holds" in out and holds(s, 1.0)


def test_two_arms_at_once(rig, so101_guards, tmp_path):
    """The overview's ask: two arms moving in one program, sharing a body check, 25 times."""
    g = so101_guards()
    for i in range(25):
        with StandIn(q=HOME, on=True, clock=FastClock()) as s1, StandIn(q=HOME, on=True, clock=FastClock()) as s2:
            bad = []

            def go(s, d):
                try:
                    from edwin_real.so101 import guards as G

                    with Arm(s.port, known(s), G.Guards(body=g.body), go=True, clock=s.clock, say=lambda *_: None) as arm:
                        arm.joint(1, d)
                except Exception as e:                       # noqa: BLE001 (a thread's error is the test's)
                    bad.append(repr(e))

            ts = [threading.Thread(target=go, args=x) for x in ((s1, 8), (s2, -8))]
            [t.start() for t in ts]
            [t.join() for t in ts]
            assert not bad, (i, bad)
            assert abs(s1.q[0] - 8 * DEG) < 0.6 * DEG and abs(s2.q[0] + 8 * DEG) < 0.6 * DEG


# ---- a real serial line, as far as one goes without an arm --------------------------------------------------------------------
@pytest.mark.skipif(os.name != "posix", reason="needs a pseudo-terminal")
def test_on_a_serial_line(rig):
    with rig(pty=True) as (s, arm):
        assert s.port.startswith("/dev/")
        arm.joint(1, 5)
        assert abs(s.q[0] - 5 * DEG) < 0.6 * DEG
        with pytest.raises(LinkLost, match="another program has it"):
            Arm(s.port, None, None).connect()


def test_no_such_port_and_nobody_there():
    with pytest.raises(LinkLost, match="can't open"):
        Arm("/dev/nothing-here", None, None).connect()
    with socket.create_server(("127.0.0.1", 0)) as x:
        with pytest.raises(LinkLost, match="power supply"):
            Arm(f"socket://127.0.0.1:{x.getsockname()[1]}", None, None).connect()


def test_the_log(rig, tmp_path):
    with rig() as (s, arm):
        arm.joint(1, 5)
    what = [json.loads(x)["what"] for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert {"connected", "plan", "at", "done"} <= set(what)


def test_a_late_answer_is_not_taken_for_the_next_one(rig):
    """One motor answers after we stopped waiting: its answer must not pass for another register's."""
    with rig() as (s, arm):
        right, feed, n = A.read_motors(arm.bus), s._feed, [0]

        def slow(buf):
            n[0] += len(buf) >= 8
            if n[0] in (2, 5, 9):
                time.sleep(0.056)
            return feed(buf)

        s._feed = slow
        assert A.read_motors(arm.bus) == right and arm.bus.missed >= 3
