"""The driver on the stand-in arm, over Kinova's own protocol: it moves, it stops, it always closes its session."""

import json
import os
import pathlib
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from edwin_real import model as M
from edwin_real.driver import Arm, ArmError, ArmFault, LinkLost, NoGo
from edwin_real.guards import Refused
from edwin_real.paths import Caps, Path, line, pace
from edwin_real.standin import StandIn

DEG = M.DEG
MOVES = {"ExecuteWaypointTrajectory", "SendGripperCommand", "SetToolConfiguration", "CreateProtectionZone",
         "DeleteProtectionZone", "ClearFaults", "SetServoingMode"}


def on_the_way(s, f, after=0.2):
    """Call ``f`` once the stand-in has been moving for ``after`` s."""
    def wait():
        while s.path is None:
            time.sleep(0.005)
        time.sleep(after)
        f()

    threading.Thread(target=wait, daemon=True).start()


# ---- what works ------------------------------------------------------------------------------------------------------
def test_read(arm_on):
    with arm_on(go=False) as (s, arm):
        x = arm.read()
        assert np.allclose(x.q, M.RETRACT, atol=1e-6) and x.still and not x.faults and x.grip == 0
        assert np.allclose(arm.named["Home"], M.HOME) and arm.firmware == "2.3.4"
    assert s.sessions_open == s.sessions_closed == 1


def test_home_one_joint_and_the_gripper(arm_on):
    with arm_on() as (s, arm):
        r = arm.home(speed=2)
        assert r.sent and r.end_off_deg < 0.5 and np.allclose(s.q * DEG, M.HOME, atol=1e-6)
        arm.joint(6, -10)
        assert s.q[5] == pytest.approx(-10)
        assert not arm.gripper(0.5)["holds"]
        s.block = 0.035
        g = arm.gripper(1.0)
        assert g["holds"] and g["mm"] == pytest.approx(35, abs=1)


def test_a_path_keeps_its_shape_and_its_order(arm_on, tmp_path):
    """The arm goes through the path's corners, not straight to its end."""
    a, b, c = M.HOME, M.HOME + [20 * DEG, 0, 0, 0, 0, 0], M.HOME + [20 * DEG, 0, 15 * DEG, 0, 0, 0]
    q = np.vstack([line(a, b).q, line(b, c).q[1:]])
    with arm_on(q=M.HOME) as (s, arm):
        r = arm.follow(Path(np.linspace(0, 1, len(q)), q, "a corner"), speed=2)
        assert r.off_path_deg < 1.0
    seen = np.array([x["q"] for x in map(json.loads, open(tmp_path / "log.jsonl")) if x["what"] == "at"])
    corner = np.abs(seen - b).max(axis=1).min() / DEG
    assert corner < 3.0, "it cut the corner"


def test_slow_unless_asked(arm_on):
    with arm_on(go=False) as (s, arm):
        fine, _ = arm.prepare(line(M.RETRACT, M.HOME), 1.0)
        v = np.abs(np.diff(fine.q, axis=0) / np.diff(fine.t)[:, None]).max() / DEG
        assert v <= 10.01
        with pytest.raises(ValueError):
            arm.prepare(line(M.RETRACT, M.HOME), 4.5)


# ---- no go, no command ------------------------------------------------------------------------------------------------
def test_without_go_nothing_is_sent(arm_on):
    said = []
    with arm_on(go=False, said=said) as (s, arm):
        assert not arm.home().sent and not arm.joint(6, 5).sent and not arm.gripper(1.0)["sent"]
        for f in (arm.clear_fault, arm.carry_camera, arm.table_zone):
            with pytest.raises(NoGo):
                f()
        assert not MOVES & set(s.calls), s.calls
    assert np.allclose(s.q * DEG, M.RETRACT) and any("NOT sent" in x for x in said)


# ---- refused, and nothing sent -----------------------------------------------------------------------------------------
def test_refused_before_anything_is_sent(arm_on):
    with arm_on(q=M.HOME) as (s, arm):
        with pytest.raises(Refused, match="joint 2"):
            arm.joint(2, -140)
        with pytest.raises(Refused, match="table"):
            arm.go_to(M.HOME + np.array([0, -60, 0, 0, 0, 0]) * DEG)
        with pytest.raises(Refused, match="starts"):
            arm.follow(line(M.RETRACT, M.HOME))
        with pytest.raises(Refused):
            arm.joint(7, 5)
        with pytest.raises(Refused):
            arm.gripper(1.2)
        assert not MOVES & set(s.calls)


def test_the_arms_own_no_counts_too(arm_on, monkeypatch):
    with arm_on() as (s, arm):
        monkeypatch.setattr(s, "_problems", lambda w: [("the arm doesn't like it", 3, 1)])
        with pytest.raises(Refused, match="the arm itself says no: the arm doesn't like it"):
            arm.home()
        assert "ExecuteWaypointTrajectory" not in s.calls


def test_a_path_too_fast_for_the_arm_is_slowed_a_little(arm_on, monkeypatch):
    """It draws its own curve between our points, a bit sharper than ours: its own check decides how much slower."""
    b = M.HOME + np.array([30, 0, 20, 0, 0, 0]) * DEG
    with arm_on(q=M.HOME) as (s, arm):
        seconds, real = arm.prepare(line(M.HOME, b), 4.0, M.HOME)[0].seconds, s._problems

        def strict(times):
            def f(w):
                slow = sum(x.angular_waypoint.duration for x in w.waypoints[1:]) >= times * seconds - 1e-3
                return real(w) if slow else [("Invalid Acceleration - Provided Waypoints Lead to Go Over Maximum Acceleration", 3, 2)]
            monkeypatch.setattr(s, "_problems", f)

        strict(1.10)
        r = arm.go_to(b, 4.0)
        assert r.sent and r.planned_s == pytest.approx(1.12 * seconds, rel=0.01) and np.allclose(s.q * DEG, b, atol=0.1 * DEG)
        strict(1.8)
        s.calls.clear()
        with pytest.raises(Refused, match="Over Maximum"):
            arm.go_to(M.HOME, 4.0)
        assert "ExecuteWaypointTrajectory" not in s.calls


def test_another_robot_or_firmware(arm_on):
    with pytest.raises(ArmError, match="isn't a Gen3 lite"):
        with arm_on(model_id=1):
            pass
    with arm_on(firmware="2.5.1") as (s, arm):
        arm.read()                                        # reading is fine
        with pytest.raises(ArmError, match="firmware 2.5.1"):
            arm.home()
        assert not MOVES & set(s.calls)
    assert s.sessions_closed == 1


def test_no_arm_there(make_guards):
    with pytest.raises(LinkLost, match="no arm answers"):
        with Arm("127.0.0.1", ("a", "b"), make_guards(), port=1):
            pass


# ---- stopping -------------------------------------------------------------------------------------------------------------
def test_a_stop_in_the_middle_of_a_path(arm_on):
    with arm_on(q=M.HOME, rate=3) as (s, arm):
        r = arm.joint(1, 60, stop_after=0.7)
        q = s.q.copy()
        assert r.sent and 5 < q[0] < 55, q
        assert "Stop" in s.calls and not s.faults and arm.last_stop["how"] == "stop"
        time.sleep(0.3)
        assert np.allclose(s.q, q, atol=0.05), "it still moves"        # still: under 0.5 deg/s, so a hair may be left
    assert s.sessions_closed == 1


def test_too_slow_a_stop_becomes_a_quick_one(arm_on, monkeypatch):
    from edwin_real import standin

    monkeypatch.setattr(standin, "SLOW_STOP", 0.1)
    with arm_on(rate=3) as (s, arm):
        arm.go_to(M.HOME, 3)
        arm.joint(1, 100, speed=1, stop_after=0.5)
        assert arm.last_stop["how"] == "quick stop" and "ApplyEmergencyStop" in s.calls and arm.read().still
        with pytest.raises(ArmFault):
            arm.joint(1, -5)                              # in fault until somebody clears it
        arm.clear_fault()
        arm.joint(1, -5)


def test_a_crash_on_the_way_stops_and_closes(arm_on, monkeypatch):
    with pytest.raises(ZeroDivisionError):
        with arm_on() as (s, arm):
            n = [0]
            real = arm._read

            def bad():
                n[0] += 1
                if n[0] == 6:
                    1 / 0
                return real()

            monkeypatch.setattr(arm, "_read", bad)
            arm.home()
    assert "ApplyEmergencyStop" in s.calls and s.path is None and s.sessions_closed == 1
    assert s.calls[-1] == "CloseSession"


@pytest.mark.parametrize("times", (1, 3))
def test_ctrl_c(arm_on, times):
    """Once, or hammered: the arm is stopped and the session closed either way."""
    import signal

    with pytest.raises(KeyboardInterrupt):
        with arm_on(rate=3) as (s, arm):
            on_the_way(s, lambda: [(signal.raise_signal(signal.SIGINT), time.sleep(0.02)) for _ in range(times)])
            arm.home(speed=0.5)
    assert "ApplyEmergencyStop" in s.calls and s.path is None and s.sessions_closed == 1
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_a_fault_on_the_way(arm_on):
    with arm_on(rate=3) as (s, arm):
        on_the_way(s, s.fault)
        with pytest.raises(ArmFault, match="joint fault"):
            arm.home()
        assert s.path is None
        with pytest.raises(ArmFault, match="clear"):
            arm.home()
        assert "ClearFaults" not in s.calls, "it cleared a fault by itself"
    assert s.sessions_closed == 1


def test_off_its_path(arm_on):
    with arm_on(rate=3, drift=8.0) as (s, arm):
        with pytest.raises(ArmError, match="off its path"):
            arm.home()
        assert s.path is None and s.faults


def test_somebody_else_is_driving(arm_on):
    with arm_on() as (s, arm):
        s.dq[:] = 5.0
        with pytest.raises(ArmError, match="already moving"):
            arm.home()


def test_the_stop_test_with_the_emergency_stop(arm_on):
    with arm_on(q=M.HOME, rate=3) as (s, arm):
        arm.joint(1, 60, stop_after=0.5, quick=True)
        assert arm.last_stop["how"] == "quick stop" and "Stop" not in s.calls and s.path is None and arm.read().faults


def test_stop_from_another_terminal(arm_on, make_guards):
    """A second program can stop what the first one started; the first one says it was stopped."""
    with arm_on(q=M.HOME, rate=2) as (s, arm):
        def other():
            with Arm(s.ip, ("a", "b"), make_guards(), port=s.port, say=lambda *_: None) as b:
                b.stop()

        on_the_way(s, other)
        with pytest.raises(ArmError, match="gave up|before the end"):
            arm.joint(1, 60)
        assert s.path is None and not s.slowing


def test_the_zone_can_stay_for_the_pad(arm_on, make_guards):
    with arm_on() as (s, arm):
        arm.table_zone(keep=True)
        arm.table_zone(0.015, keep=True)                  # again: the old one goes
        assert len(s.zones) == 1 and len(arm.zone_left()) == 1
        assert next(iter(s.zones.values())).shape.origin.z == pytest.approx(0.015)
        arm.close()
        assert len(s.zones) == 1
        with Arm(s.ip, ("a", "b"), make_guards(), go=True, port=s.port, say=lambda *_: None) as b:
            assert b.drop_zones() == 1 and not s.zones


# ---- the link breaks ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("how", ("mute", "cut"))
def test_the_cable_comes_out(make_guards, how, capfd):
    """The driver says so and comes back; the arm stops by itself (as the stand-in reads Kinova's setting)."""
    said = []
    with StandIn(rate=1) as s:                                    # it outlives the driver, as a real arm does
        t0 = time.time()
        with pytest.raises(LinkLost):
            with Arm(s.ip, ("a", "b"), make_guards(), go=True, port=s.port, say=said.append) as arm:
                on_the_way(s, getattr(s, how))
                arm.home(speed=0.5)
        assert time.time() - t0 < 15
        t0 = time.time()
        while s.path is not None and time.time() - t0 < 3:
            time.sleep(0.02)
        assert s.path is None and s.stopped_alone == 1 and time.time() - t0 < 1.5
    assert any("can't stop the arm" in x for x in said), said
    assert capfd.readouterr() == ("", ""), "Kinova's library wrote over our warning"


def test_the_program_is_killed(tmp_path):
    """No goodbye at all: the arm hears nothing more and stops by itself."""
    code = ("import sys\nfrom edwin_real import guards\nfrom edwin_real.driver import Arm\n"
            "with Arm('127.0.0.1', ('a','b'), guards.make(), go=True, port=int(sys.argv[1])) as a:\n"
            "    print('moving', flush=True)\n    a.home(speed=0.2)\n")
    with StandIn(rate=1) as s:
        p = subprocess.Popen([sys.executable, "-c", code, str(s.port)], stdout=subprocess.PIPE, text=True,
                             env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)))
        p.stdout.readline()
        t0 = time.time()
        while s.path is None and time.time() - t0 < 10:
            time.sleep(0.02)
        time.sleep(0.5)
        p.kill()
        p.wait()
        t0 = time.time()
        while s.path is not None and time.time() - t0 < 5:
            time.sleep(0.02)
        assert s.path is None and s.stopped_alone == 1 and time.time() - t0 < 1.5


def _camera_kg():
    """What the camera and its collar weigh, added up from the camera file itself: the number changes with the collar."""
    def masses(v):
        return sum(x if k == "mass_g" else masses(x) for k, x in v.items()) if isinstance(v, dict) else 0
    f = pathlib.Path(__file__).resolve().parents[2] / "edwin_sim" / "gen3lite_camera.json"
    return masses(json.loads(f.read_text(encoding="utf-8"))) / 1000


CAMERA_KG = _camera_kg()


# ---- settings are put back -------------------------------------------------------------------------------------------------------
def test_settings_put_back(arm_on):
    with arm_on() as (s, arm):
        s.tool.tool_mass = 0.02
        arm.carry_camera()
        arm.table_zone()
        assert s.tool.tool_mass == pytest.approx(0.02 + CAMERA_KG, abs=1e-3) and len(s.zones) == 1
    assert s.tool.tool_mass == pytest.approx(0.02) and not s.zones and s.sessions_closed == 1


def test_settings_after_a_crashed_run(arm_on, tmp_path, make_guards):
    """A run died with the camera's weight and the zone still set: the next one starts from the arm's own values."""
    with StandIn(rate=10) as s:
        s.tool.tool_mass = 0.02
        for dies in (True, False):
            a = Arm(s.ip, ("a", "b"), make_guards(), go=True, port=s.port, say=lambda *_: None, undo_dir=str(tmp_path))
            a.connect()
            a.carry_camera()
            a.table_zone()
            assert s.tool.tool_mass == pytest.approx(0.02 + CAMERA_KG, abs=1e-3) and len(s.zones) == 1
            a._undo = [] if dies else a._undo
            a.close()
        assert s.tool.tool_mass == pytest.approx(0.02) and not s.zones and not os.listdir(tmp_path)


def test_the_password_is_never_written(arm_on, tmp_path):
    with arm_on() as (s, arm):
        arm.joint(6, 5)
    assert "a word" not in open(tmp_path / "log.jsonl").read()


# ---- several arms, one program -------------------------------------------------------------------------------------------------
def test_the_fault_is_named_when_the_news_comes_first(make_guards):
    """"The path is given up" can come before the fault shows in what's read."""
    from concurrent.futures import ThreadPoolExecutor

    with StandIn(q=M.HOME, rate=3) as s, Arm(s.ip, ("a", "b"), make_guards(), port=s.port, go=True, say=lambda *_: None) as a, \
            ThreadPoolExecutor(1) as ex:
        read, late = a.read, []

        def behind():
            x = read()
            if x.faults and not late:
                while not any(e[0] == "ABORT" for e in a._events):
                    time.sleep(0.002)
                late.append(x.faults)
                x.faults = []
            return x

        a.read = behind
        f = ex.submit(a.joint, 1, 40)
        while s.path is None:
            time.sleep(0.005)
        time.sleep(0.3)
        s.fault()
        with pytest.raises(ArmFault):
            f.result(20)
        assert late


def test_two_arms_at_once_keep_their_own_news(make_guards):
    """Kinova's library keeps its list of listeners on the class, shared by all arms: one stopped must not stop the other."""
    from concurrent.futures import ThreadPoolExecutor

    quiet = dict(go=True, say=lambda *_: None)
    with StandIn(q=M.HOME, rate=3) as s1, StandIn(q=M.HOME, rate=3) as s2:
        with Arm(s1.ip, ("a", "b"), make_guards(), port=s1.port, **quiet) as a1, \
                Arm(s2.ip, ("a", "b"), make_guards(), port=s2.port, **quiet) as a2, ThreadPoolExecutor(2) as ex:
            f1, f2 = ex.submit(a1.joint, 1, 40), ex.submit(a2.joint, 1, 40)
            while s1.path is None or s2.path is None:
                time.sleep(0.005)
            time.sleep(0.3)
            s1.fault()
            with pytest.raises(ArmFault):
                f1.result(20)
            assert f2.result(20).end_off_deg < 0.5 and s2.q[0] == pytest.approx(40, abs=0.5) and s1.q[0] < 35
            assert not any(e[0] == "ABORT" for e in a2._events)


# ---- older firmware: the lab's first arm, 29 Dec 2026 -------------------------------------------------------------------
FOLDED = np.array([4.7, 21.7, 162.2, -90.2, -22.8, -89.3]) * DEG         # how it was found: switched off, folded on itself
OLD = dict(firmware="2.1.1")


def test_older_firmware_is_known_and_moves(arm_on):
    with arm_on(q=M.HOME, **OLD) as (s, arm):
        assert (arm.firmware, arm.older, arm.known_firmware, arm.serial) == ("2.1.1", True, True, "STAND-IN")
        r = arm.joint(6, 12)
        assert r.sent and r.end_off_deg < 0.5 and s.q[5] == pytest.approx(12, abs=0.05) and r.points > 1000
        assert "PlayPreComputedJointTrajectory" in s.calls and not {"ValidateWaypointList", "ExecuteWaypointTrajectory"} & set(s.calls)
        q = np.vstack([line(M.HOME + [0, 0, 0, 0, 0, 12 * DEG], M.HOME + [20 * DEG, 0, 0, 0, 0, 0]).q,
                       line(M.HOME + [20 * DEG, 0, 0, 0, 0, 0], M.HOME + [20 * DEG, 0, 15 * DEG, 0, 0, 0]).q[1:]])
        r = arm.follow(Path(np.arange(len(q)) * 1e-3, q, "two corners", {"no_times": True}))
        assert r.off_path_deg < 1 and r.end_off_deg < 0.5


def test_the_smoothed_path_is_the_checked_one():
    from edwin_real.paths import every_ms, speeds

    a, b, c = M.HOME, M.HOME + [20 * DEG, 0, 0, 0, 0, 0], M.HOME + [20 * DEG, 0, 15 * DEG, 0, 0, 0]
    q = np.vstack([line(a, b).q, line(b, c).q[1:]])
    p = pace(Path(np.arange(len(q)) * 1e-3, q, "corner", {"no_times": True}), Caps.slow())
    t, x, v, acc = every_ms(p)
    assert np.allclose(np.diff(t), 1e-3) and np.allclose(x[[0, -1]], q[[0, -1]], atol=1e-6) and np.abs(v[[0, -1]]).max() < 1e-6
    assert np.abs(x - p.at(t)).max() < 0.3 * DEG
    assert np.abs(v).max() < 13 * DEG and np.abs(acc).max() < 25 * DEG
    assert np.allclose(np.gradient(x[:, 0], t), v[:, 0], atol=0.1 * DEG)


def test_the_arms_no_moves_nothing_on_older_firmware(arm_on, monkeypatch):
    with arm_on(q=M.HOME, **OLD) as (s, arm):
        whole = arm._whole

        def bad(fine, state):
            m, thin = whole(fine, state)
            m.trajectory_elements[3].time_from_start = 0.5
            return m, thin

        monkeypatch.setattr(arm, "_whole", bad)
        with pytest.raises(Refused, match="says no: the rows aren't a millisecond apart"):
            arm.joint(6, 5)
        assert not {"Stop", "ApplyEmergencyStop"} & set(s.calls) and np.allclose(s.q * DEG, M.HOME) and not arm.read().faults


def test_a_stop_on_older_firmware(arm_on):
    with arm_on(q=M.HOME, rate=3, **OLD) as (s, arm):
        r = arm.joint(1, 60, stop_after=0.7)
        assert r.sent and "Stop" in s.calls and 5 < s.q[0] < 55 and arm.read().still


@pytest.mark.parametrize("firmware", ["2.1.1", "2.3.4"])
def test_an_arm_folded_by_its_own_weight_only_unfolds(arm_on, firmware):
    with arm_on(q=FOLDED, rate=1, firmware=firmware) as (s, arm):          # at its real speed: the 5 s are checked
        for j, d in ((6, 5), (3, 3), (4, 10)):               # it would stay on itself, fold more, or press harder
            with pytest.raises(Refused):
                arm.joint(j, d)
        both = FOLDED + np.array([5, 0, -22, 0, 0, 0]) * DEG
        with pytest.raises(Refused, match="joint 3 past its limit: first bring that joint out alone"):
            arm.follow(line(FOLDED, both))
        assert not (MOVES | {"PlayPreComputedJointTrajectory", "ExecuteAction"}) & set(s.calls)
        r = arm.joint(3, -22)
        assert r.sent and s.q[2] == pytest.approx(140.2, abs=0.1) and s.calls.count("ExecuteAction") == 1
        assert np.allclose(np.delete(s.q * DEG, 2), np.delete(FOLDED, 2), atol=0.1 * DEG) and 4 < r.took_s < 8
        arm.joint(6, 5)
        with pytest.raises(Refused):
            arm.joint(3, 22)                                 # and not back


def test_out_of_the_fold_too_fast_is_stopped(arm_on):
    """There the arm makes the way itself: if it doesn't keep to the time asked, it's stopped."""
    with arm_on(q=FOLDED, rate=1, **OLD) as (s, arm):
        s.hurry = 4
        with pytest.raises(ArmError, match="deg/s, over"):
            arm.joint(3, -22)
        assert {"Stop", "ApplyEmergencyStop"} & set(s.calls) and s.q[2] > 141 and arm.read().still


def test_out_of_the_fold_with_a_jumpy_speed_reading(arm_on):
    """The first real arm turned at an even 5 deg/s and read up to 13: no reason to stop it halfway."""
    with arm_on(q=FOLDED, rate=1, **OLD) as (s, arm):
        s.jumpy = 2.5
        r = arm.joint(3, -22)
        assert r.sent and s.q[2] == pytest.approx(140.2, abs=0.1) and not {"Stop", "ApplyEmergencyStop"} & set(s.calls)


@pytest.mark.parametrize("firmware", ["2.1.1", "2.3.4"])
def test_a_retract_right_at_the_limit_stops_short_of_it(arm_on, firmware):
    """The first real arm's own Retract has its elbow at 150 deg, its limit; the guards stay 3 deg off."""
    said, own = [], np.array([-3, 21, 150, -88, -40, -87]) * DEG
    with arm_on(q=M.HOME, said=said, firmware=firmware, retract=own) as (s, arm):
        r = arm.retract()
        assert r.sent and s.q[2] == pytest.approx(146.9, abs=0.2) and np.allclose(np.delete(s.q * DEG, 2), np.delete(own, 2), atol=0.2 * DEG)
        assert any("joint 3 is at 150 deg there, its limit; stopping 3 short" in x for x in said)
        arm.home()
        assert np.allclose(s.q * DEG, M.HOME, atol=0.2 * DEG)


def test_right_after_another_program_it_waits(arm_on):
    """Firmware 2.3.4 says "manually controlled" for some seconds after a program leaves: not a reason to refuse."""
    with arm_on(q=M.HOME) as (s, arm):
        s._do_CloseSession(None, None, None)
        assert arm.read().mode == "SERVOING_MANUALLY_CONTROLLED"
        t = time.time()
        assert arm.joint(6, 5).sent and s.q[5] == pytest.approx(5, abs=0.1) and time.time() - t > 0.5


def test_an_arm_driven_by_hand_isnt_moved(arm_on, monkeypatch):
    monkeypatch.setattr("edwin_real.driver.JUST_LEFT", 0.5)
    with arm_on(q=M.HOME) as (s, arm):
        s.driven = True
        for f in (lambda: arm.joint(6, 5), lambda: arm.gripper(0.5)):
            with pytest.raises(ArmError, match="driven by hand"):
                f()
        assert not (MOVES | {"PlayPreComputedJointTrajectory", "ExecuteAction"}) & set(s.calls) and np.allclose(s.q * DEG, M.HOME)


def test_its_own_move_isnt_somebody_driving(arm_on, monkeypatch):
    """Firmware 2.3.4 says "manually controlled" for 2.4 s after each path and 6.5 s after the gripper: no waiting for that,
    unless the arm isn't where its own move left it."""
    with arm_on(q=M.HOME) as (s, arm):
        arm.joint(6, 5)
        s.driven = True
        for f in (lambda: arm.joint(6, 5), lambda: arm.gripper(0.5), lambda: arm.joint(6, -10)):
            t = time.time()
            f()
            assert time.time() - t < 4
        monkeypatch.setattr("edwin_real.driver.JUST_LEFT", 2.0)
        s.q[0] += 1.0
        with pytest.raises(ArmError, match="driven by hand"):
            arm.joint(6, 5)


def test_the_serial_number_is_the_bases(arm_on):
    """The first real arm calls itself L31-...-P000000: four arms would have had one name."""
    with arm_on(serial="WO1-0") as (s, arm):
        assert arm.serial == "WO1-0" and arm.kin.startswith("L31-")


def test_a_very_small_move_is_waited_for(arm_on):
    """A third of a degree: the arm is "there" before it starts, and still."""
    with arm_on(q=M.HOME, rate=1) as (s, arm):
        r = arm.joint(6, 0.33)
        assert abs(np.radians(s.q)[5] - M.HOME[5]) == pytest.approx(0.33 * DEG, abs=0.02 * DEG) and r.took_s >= r.planned_s
