"""One Kinova Gen3 lite over Kinova's API (kortex_api 2.9.1, or 2.3.0): connect, read, follow a path, grip, stop, close.

    with Arm("192.168.1.10", login=(user, password), guards=guards.make(), go=True) as arm:
        print(arm.read())
        arm.home()

What it holds to, whoever calls it:
- **No ``go``, no command.** Without ``go=True`` it reads, checks and says what it would do; it sends nothing that moves
  the arm, its gripper or its settings.
- High-level control only: one command per leg, Kinova's own limits on top of ``guards.py``.
- Every path is slowed down (``paths.pace``), checked (``guards.Guards``), then checked again by the arm itself.
- While the arm moves it is read 20 times a second; off its path, too low, or a fault: it is stopped.
- It never clears a fault by itself.
- ``./edwin stop`` in another terminal: the same as Ctrl+C here, also between two moves (``halt.py``).
- Ctrl+C, an error or a crash: the arm is told to stop and the session is closed. If this program dies or the cable
  comes out, the arm stops by itself after ``LINK_TIMEOUT`` seconds without news (Kinova's
  ``connection_inactivity_timeout``; NOT YET TRIED on a real arm).

A normal stop is slow: Kinova's release notes say the arm "decelerates very slowly, often ending up significantly far".
``stop`` therefore falls back on ``quick_stop``, Kinova's emergency stop: the arm holds where it is, in fault, until
``clear_fault``. Cutting the power is another thing: there are no brakes, the arm comes down.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field

import numpy as np

from edwin_real import halt, model, usb
from edwin_real.guards import Floor, Guards, Refused
from edwin_real.paths import Caps, Path, every_ms, line, pace, waypoints

DEG = model.DEG
PORT = 10000
LINK_TIMEOUT = 1.0           # s without news from this program before the arm stops what it started
SESSION_TIMEOUT = 10.0       # s before the arm closes the session
POLL = 0.05                  # s between two reads while the arm moves
OFF_PATH = 3.0 * DEG         # farther than this from its path: stopped
TOO_LOW = 0.010              # m under the lowest point the path asked for: stopped
STILL = 0.5 * DEG            # rad/s: slower than this is standing still
AT_GOAL = 0.5 * DEG
STOP_PATIENCE = 1.5          # s a normal stop may take before the quick one
FIRST = (0.3, 0.5)           # s for a path's first point, where the arm is already: it may hang 0.2 deg under where it holds itself,
                             # and takes that up here. The second when the first is too short for it
JUST_LEFT = 10.0             # s: firmware 2.3.4 says "manually controlled" for about 6.5 s after a program leaves (measured, 29 Dec 2026)
FIRMWARE = ("2.3.",)         # the Gen3 lite's (Kinova's table for kortex_api 2.3.0; 2.9.1 is newer than that table)
OLDER = ("2.1.",)            # the lab's first arm has 2.1.1: no waypoint lists. It takes a path whole, a row per millisecond, as
#                              Kinova's own ROS driver of that time sent them to the Gen3 lite (ros_kortex 2.2.2)
NEAR_PATH = 0.3 * DEG        # that smoothed path may leave the checked one by this much
ZONE_NAME = "edwin_real table"


class ArmError(RuntimeError):
    """The arm or the link to it said no."""


class LinkLost(ArmError):
    """No answer from the arm any more."""


class ArmFault(ArmError):
    """The arm is in fault."""


class Stopped(ArmError):
    """Somebody typed ``stop`` in another terminal since this program is there."""


class NoGo(ArmError):
    """Asked to change something on the arm without ``go``."""


@dataclass
class State:
    q: np.ndarray                    # rad, -180 to 180
    dq: np.ndarray                   # rad/s
    torque: np.ndarray
    hand: np.ndarray                 # m, the gripper's centre by the arm's own account
    grip: float                      # 0 open, 1 closed
    mode: str                        # Kinova's arm state, e.g. SERVOING_READY
    faults: list[str]
    warnings: list[str]
    volts: float
    hottest: float                   # deg C, the hottest motor
    t: float = field(default_factory=time.time)

    @property
    def still(self) -> bool:
        return bool(np.abs(self.dq).max() < STILL)

    def __str__(self):
        out = [f"joints (deg)   {'  '.join(f'{x / DEG:7.1f}' for x in self.q)}",
               f"hand (mm)      x {1000 * self.hand[0]:.0f}  y {1000 * self.hand[1]:.0f}  z {1000 * self.hand[2]:.0f}"
               "  from the middle of the base's underside",
               f"gripper        {100 * self.grip:.0f}% closed, about {1000 * model.width_for(self.grip):.0f} mm between "
               "the fingertips",
               f"state          {self.mode}, {'still' if self.still else 'MOVING'}, {self.volts:.1f} V, hottest motor "
               f"{self.hottest:.0f} C",
               f"faults         {', '.join(self.faults) or 'none'}"]
        if self.warnings:
            out.append(f"warnings       {', '.join(self.warnings)}")
        return "\n".join(out)


@dataclass
class Report:
    """What a motion did."""

    what: str
    sent: bool
    planned_s: float
    took_s: float = 0.0
    off_path_deg: float = 0.0        # the farthest a joint was from the path
    end_off_deg: float = 0.0         # the farthest a joint is from where it should have ended
    lowest_mm: float = 0.0           # planned: the lowest point of the arm above the table
    points: int = 0

    def __str__(self):
        if not self.sent:
            return (f"{self.what}: checked, NOT sent (no --go). {self.planned_s:.1f} s, never closer than "
                    f"{self.lowest_mm:.0f} mm to the table.")
        return (f"{self.what}: done in {self.took_s:.1f} s (planned {self.planned_s:.1f}), at most "
                f"{self.off_path_deg:.1f} deg off its path, ended {self.end_off_deg:.2f} deg off.")


def wrap(q) -> np.ndarray:
    """Any angles (rad) to -180 .. 180 deg."""
    return (np.asarray(q, float) + np.pi) % (2 * np.pi) - np.pi


def _flags(value: int, enum) -> list[str]:
    out = [v.name.lower().replace("_", " ") for v in enum.values if v.number and value & v.number]
    rest = value & ~sum({v.number for v in enum.values})
    return out + ([f"unknown fault {rest:#x}"] if rest else [])


class Arm:
    def __init__(self, ip: str, login: tuple[str, str], guards: Guards, go: bool = False, port: int = PORT,
                 log: str | None = None, say=print, undo_dir: str | None = None, plug: str | None = None,
                 expect: str = ""):
        """``plug``: the network plug of this arm's USB cable (``usb.py``): four arms have the same address. ``expect``:
        its serial number; another arm is refused."""
        self.ip, self.port, self._login = ip, port, login
        self.plug, self.expect = plug, expect
        self.guards, self.go, self.say = guards, bool(go), say
        self.link = False
        self.serial, self.kin, self.firmware = "", "", ""
        self.older = self.known_firmware = False
        self.named: dict[str, np.ndarray] = {}
        self._log = open(log, "a", buffering=1) if log else None
        self._undo_dir = undo_dir
        self._undo: list = []                    # (what, function) to run before closing
        self.at_goal = AT_GOAL                   # rad: that near its end a path is done
        self._moving = False
        self._left = None                        # (when, joints) at the end of our last move
        self._told = 0                           # when 'stop' was last typed, before we came
        self._events: list = []
        self._transport = self._router = self._session = self.base = self.cyclic = self.config = None
        self._topic = None
        self._old_term = None

    # ---- the link ----------------------------------------------------------------------------------------------------
    def __enter__(self) -> "Arm":
        try:
            self.connect()
        except BaseException:
            self._shut()
            self._term_back()
            raise
        return self

    def __exit__(self, kind, err, tb):
        self.close()
        return False

    def connect(self):
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
        from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
        from kortex_api.autogen.client_stubs.DeviceConfigClientRpc import DeviceConfigClient
        from kortex_api.autogen.messages import Session_pb2
        from kortex_api.RouterClient import RouterClient
        from kortex_api.SessionManager import SessionManager
        from kortex_api.TCPTransport import TCPTransport

        self._told = halt.said()
        _quiet_kortex(self)
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(3.0)
                usb.bind(s, self.plug)
                s.connect((self.ip, self.port))
        except OSError as e:
            raise LinkLost(f"no arm answers at {self.ip}{f' on {self.plug}' if self.plug else ''}: {e}. Is it on (green "
                           "light), and is the USB cable in?") from e
        self._transport = TCPTransport()
        self._router = RouterClient(self._transport, lambda e: self.log("api", error=str(e)))
        # Kinova keeps this table on the class, shared by every arm of a process: the last one made would get the
        # news of all of them. Give this arm its own.
        self._router.notificationService = {}
        usb.bind(self._transport.sock, self.plug)
        self._transport.sock.settimeout(3.0)
        self._transport.connect(self.ip, self.port)
        self._transport.sock.settimeout(None)
        self.link = True
        info = Session_pb2.CreateSessionInfo()
        info.username, info.password = self._login
        info.session_inactivity_timeout = int(1000 * SESSION_TIMEOUT)
        info.connection_inactivity_timeout = int(1000 * LINK_TIMEOUT)
        self._session = SessionManager(self._router, lambda: self.log("link", lost=True))
        self._ask(self._session.CreateSession, info, wait=5.0)
        self.base, self.cyclic = BaseClient(self._router), BaseCyclicClient(self._router)
        self.config, self.device = ControlConfigClient(self._router), DeviceConfigClient(self._router)
        self._old_term = _term_as_ctrl_c()
        self._who()
        self.log("connected", ip=self.ip, serial=self.serial, firmware=self.firmware, go=self.go)

    def _who(self):
        """Is this a Gen3 lite with a firmware we know how to move? If not, nothing here may move it. Its serial number is its
        base's: what Kinova calls the arm's own number can be a factory code with no number in it ("...P000000")."""
        from kortex_api.autogen.messages import ProductConfiguration_pb2 as P

        c = self._ask(self.base.GetProductConfiguration)
        self.kin = c.kin
        self.serial = self._ask(self.device.GetSerialNumber, 0).serial_number or c.kin
        if self.expect and self.serial != self.expect:
            raise ArmError(f"this is another arm: {self.serial}, not {self.expect}")
        if c.model != P.MODEL_ID_L31 or (c.degree_of_freedom and c.degree_of_freedom != 6):
            name = P.ModelId.Name(c.model) if c.model in P.ModelId.values() else c.model
            raise ArmError(f"this isn't a Gen3 lite: it says {name}, {c.degree_of_freedom} joints")
        try:
            self.firmware = self._ask(self.base.GetFirmwareBundleVersions).main_bundle_version
        except ArmError as e:
            if "UNSUPPORTED_METHOD" not in str(e):
                raise
            v = self._ask(self.device.GetFirmwareVersion, 0).firmware_version          # 0x82020101: build 0x82 of 2.1.1
            self.firmware = f"{v >> 16 & 0xff}.{v >> 8 & 0xff}.{v & 0xff}"
        self.older = self.firmware.startswith(OLDER)
        self.known_firmware = self.older or self.firmware.startswith(FIRMWARE)
        self.named = self._named_poses()

    def close(self):
        """Stop if it moves, put the settings back, end the session. Never hangs, even with the cable out."""
        with _deaf():
            try:
                if self.link and self._moving:
                    self._halt("closing while it moves")
                while self._undo and self.link:
                    what, f = self._undo.pop()
                    try:
                        f()
                        self.log("put back", what=what)
                    except ArmError as e:
                        self.say(f"could NOT put back {what}: {e}")
            finally:
                self._shut()
        self._term_back()

    def _term_back(self):
        if self._old_term is not None:
            signal.signal(signal.SIGTERM, self._old_term)
            self._old_term = None

    def _shut(self):
        """Kinova's own ``disconnect`` waits for ever if the link broke in the middle of a message: do it with a limit."""
        link, self.link = self.link, False
        if self._session is not None:
            s, self._session = self._session, None

            def end():
                s.event.set()
                if link:
                    s.CloseSession(_options(1.0))

            th = threading.Thread(target=end, daemon=True)
            th.start()
            th.join(2.0)
            self.log("session", closed=not th.is_alive() and link)
        if self._transport is not None:
            t, self._transport = self._transport, None
            t.event.set()
            if t.tcp_transport_thread.is_alive():
                t.tcp_transport_thread.join(1.0)
            for f in (lambda: t.sock.shutdown(socket.SHUT_RDWR), t.sock.close):
                try:
                    f()
                except OSError:
                    pass
        if self._log:
            self._log.close()
            self._log = None

    def _ask(self, f, *args, wait: float = 1.0):
        """One call to the arm, its errors in our words."""
        from kortex_api.Exceptions.KClientException import KClientException
        from kortex_api.Exceptions.KServerException import KServerException

        if not self.link:
            raise LinkLost("the link to the arm is down")
        try:
            return f(*args, options=_options(wait))
        except FutureTimeout as e:
            raise LinkLost(f"no answer from the arm in {wait:.1f} s ({f.__name__})") from e
        except KServerException as e:
            raise ArmError(f"the arm refused {f.__name__}: {e}".strip()) from e
        except (OSError, KClientException) as e:
            if isinstance(e, OSError):               # broken for good: Kinova's receiving thread would spin on it
                self.link = False
                self._transport.event.set()
            raise LinkLost(f"the link to the arm broke ({f.__name__}: {e})") from e

    def log(self, kind: str, **kw):
        if self._log and not self._log.closed:
            self._log.write(json.dumps({"t": round(time.time(), 3), "what": kind, **kw}, default=_plain) + "\n")

    def _need_go(self, what: str):
        if not self.go:
            raise NoGo(f"{what}: not without --go")

    def _unless_told(self):
        if halt.said() != self._told:
            raise Stopped("somebody typed 'stop' in another terminal. This program moves nothing more")

    # ---- reading -----------------------------------------------------------------------------------------------------
    def read(self, tries: int = 3) -> State:
        """Where the arm is and how it feels. A missed answer is asked again (Kinova's release notes say to)."""
        for k in range(tries):
            try:
                return self._read()
            except LinkLost:
                if k == tries - 1 or not self.link:
                    raise
        raise AssertionError

    def _read(self) -> State:
        from kortex_api.autogen.messages import ActuatorConfig_pb2 as A
        from kortex_api.autogen.messages import Base_pb2 as B
        from kortex_api.autogen.messages import Common_pb2 as C

        f = self._ask(self.cyclic.RefreshFeedback, wait=0.4)
        b, acts = f.base, f.actuators
        if len(acts) != 6:
            raise ArmError(f"the arm reports {len(acts)} joints")
        faults = _flags(b.fault_bank_a, B.SafetyIdentifier.DESCRIPTOR)
        warns = _flags(b.warning_bank_a, B.SafetyIdentifier.DESCRIPTOR)
        bank = A.SafetyIdentifierBankA.DESCRIPTOR
        for i, a in enumerate(acts):
            faults += [f"joint {i + 1} {x}" for x in _flags(a.fault_bank_a, bank)]
            warns += [f"joint {i + 1} {x}" for x in _flags(a.warning_bank_a, bank)]
        mode = C.ArmState.Name(b.active_state).replace("ARMSTATE_", "") if b.active_state in C.ArmState.values() \
            else str(b.active_state)
        if mode == "IN_FAULT" and not faults:
            faults = ["in fault, no reason given"]
        motor = f.interconnect.gripper_feedback.motor
        return State(q=wrap(np.array([a.position for a in acts]) * DEG), dq=np.array([a.velocity for a in acts]) * DEG,
                     torque=np.array([a.torque for a in acts]),
                     hand=np.array([b.tool_pose_x, b.tool_pose_y, b.tool_pose_z]),
                     grip=float(motor[0].position) / 100.0 if len(motor) else float("nan"), mode=mode, faults=faults,
                     warnings=warns, volts=b.arm_voltage, hottest=max(a.temperature_motor for a in acts))

    def _named_poses(self) -> dict[str, np.ndarray]:
        """The arm's own Home and Retract (rad)."""
        from kortex_api.autogen.messages import Base_pb2 as B

        r = B.RequestedActionType()
        r.action_type = B.REACH_JOINT_ANGLES
        out = {}
        for a in self._ask(self.base.ReadAllActions, r).action_list:
            v = {j.joint_identifier: j.value for j in a.reach_joint_angles.joint_angles.joint_angles}
            if a.name in ("Home", "Retract") and len(v) == 6:
                out[a.name] = wrap(np.array([v[k] for k in sorted(v)]) * DEG)
        return out

    def _ready(self, s: State) -> State:
        """The arm's state once it's ready to move. Refused if it isn't."""
        t0 = still = time.time()
        if (self._left and s.mode == "SERVOING_MANUALLY_CONTROLLED" and s.still and not s.faults and t0 - self._left[0] < JUST_LEFT
                and np.abs(s.q - self._left[1]).max() < 0.3 * DEG):
            return s                                   # it says that for 2.4 s after each of our own moves, and for 6.5 s after
                                                       # a gripper command (30 Dec 2026); it hasn't moved since: nobody drives it
        while (s.mode in ("SERVOING_MANUALLY_CONTROLLED", "SERVOING_PLAYING_SEQUENCE") and not s.faults
               and time.time() - t0 < JUST_LEFT and time.time() - still < 1.0):
            time.sleep(2 * POLL)                       # another program has just left it (see JUST_LEFT), or it's there, still
            s = self.read()                            # trembling a little, and hasn't closed its last path yet
            still = time.time() if s.still else still
        if s.faults:
            raise ArmFault(f"the arm is in fault: {', '.join(s.faults)}. Look at why, then: clear")
        if s.mode == "SERVOING_MANUALLY_CONTROLLED":
            raise ArmError("the arm is being driven by hand, from an Xbox pad or from its own web page: let go of it first")
        if s.mode != "SERVOING_READY":
            raise ArmError(f"the arm isn't ready to move: {s.mode}")
        if not s.still:
            raise ArmError("the arm is already moving: is somebody driving it?")
        if not self.known_firmware:
            raise ArmError(f"firmware {self.firmware}: this code knows {OLDER[0]}x and {FIRMWARE[0]}x, so nothing is sent to it")
        return s

    # ---- moving ------------------------------------------------------------------------------------------------------
    def prepare(self, p: Path, speed: float = 1.0, now: np.ndarray | None = None, grip: float = 0.0) -> tuple[Path, Path]:
        """(the path with real times, the points to send). Refused if a guard says no to either."""
        q = p.q
        if now is not None:
            off = float(np.abs(q[0] - now).max())
            if off > self.guards.start:
                self.guards.require(Path(p.t, q, p.name, p.info), now, grip)          # says how far, and raises
            if off > 1e-4 and p.info.get("straight") and p.info.get("no_times"):     # it settled a little since: from there
                p = line(now, q[-1], p.name)
            elif off > 1e-4:                     # the last fraction of a degree to the path's start, slowly
                p = Path(np.r_[0.0, p.t - p.t[0] + max(0.2, off / (5 * DEG))], np.vstack([now, q]), p.name, p.info)
        fine = pace(p, Caps.slow(speed), self.guards.camera)
        self.guards.require(fine, now, grip)
        dt = 0.2
        while True:
            send = waypoints(fine, dt)
            t = np.linspace(0, fine.seconds, max(2, 4 * len(send.t)))
            gap = np.linalg.norm(model.hand_point(send.at(t)) - model.hand_point(fine.at(t)), axis=-1).max()
            if gap < 0.001 or dt < 0.03:
                break
            dt /= 2
        if fine.seconds > 0:
            self.guards.require(Path(t, send.at(t), p.name), now, grip, send)
        return fine, send

    def follow(self, p: Path, speed: float = 1.0, what: str = "", stop_after: float | None = None,
               quick: bool = False, holds: float | None = None) -> Report:
        """Follow a joint path, slowly, watched all the way. ``stop_after``: stop on purpose after that many seconds
        (``quick``: with the emergency stop). ``holds``: something between the fingers, at least that wide (m): ``Slipped`` once they close further."""
        what = what or p.name or "path"
        s = self.read()
        s = self._ready(s)
        fine, send = self.prepare(p, speed, s.q, s.grip if np.isfinite(s.grip) else 0.0)
        low = float(self.guards.lowest(fine.q)[0].min())
        rep = Report(what, False, fine.seconds, lowest_mm=1000 * low, points=len(send.t))
        if len(send.t) < 2:
            self.say(f"{what}: already there")
            return rep
        folded, top = bool((np.abs(s.q) > model.LIMIT).any()), None
        if folded:                                                   # it takes no path with a point past its limits
            msg, top = self._out_of_the_fold(fine, s)
        elif self.older:                                             # it has no check of its own to ask before it moves
            msg, send = self._whole(fine, s)
            rep.points = len(msg.trajectory_elements)
        else:
            msg, fine, send = self._as_fast_as_it_takes(fine, send, what)
            rep.planned_s = fine.seconds
        self.log("plan", name=what, seconds=fine.seconds, points=len(send.t), lowest_mm=1000 * low, q=send.q, times=send.t)
        if not self.go:
            self.say(str(rep))
            return rep
        self._unless_told()
        self._servoing()
        self._listen()
        self._events.clear()
        self._moving = True
        try:
            if folded:
                self._ask(self.base.ExecuteAction, msg, wait=3.0)
                self._starts(what)
            elif self.older:
                self._ask(self.base.PlayPreComputedJointTrajectory, msg, wait=15.0)
                self._starts(what)
            else:
                self._ask(self.base.ExecuteWaypointTrajectory, msg, wait=3.0)
            self._watch(fine, rep, low, stop_after, top, holds)
        except _SaidNo:                                               # it looked at the path and didn't start it
            self.log("refused by the arm", name=what)
            raise
        except BaseException as e:
            self.log("trouble", error=repr(e))
            self._halt(str(e) or type(e).__name__, quick=quick or not isinstance(e, (_OnPurpose, Slipped)))         # a cube that slipped is no danger
            if isinstance(e, _OnPurpose):
                rep.sent = True
                return rep
            raise
        finally:
            self._moving = False
        rep.sent = True
        self._left = time.time(), self.read().q
        self.log("done", motion=rep.what, **{k: v for k, v in rep.__dict__.items() if k != "what"})
        self.say(str(rep))
        return rep

    def _whole(self, fine: Path, s: State):
        """The path as older firmware wants it, and as a ``Path`` for the log. The smoothed path is checked again whole."""
        from kortex_api.autogen.messages import Base_pb2 as B

        t, q, v, a = every_ms(fine)
        off = float(np.abs(q - fine.at(np.minimum(t, fine.seconds) + fine.t[0])).max())
        if off > NEAR_PATH:
            raise Refused(f"the smoothed path leaves the checked one by {off / DEG:.1f} deg")
        thin = np.unique(np.r_[np.arange(0, len(t), 20), len(t) - 1])
        self.guards.require(Path(t[thin], q[thin], fine.name), s.q, s.grip if np.isfinite(s.grip) else 0.0)
        m = B.PreComputedJointTrajectory()
        m.mode = B.TRAJECTORY_CONTINUITY_MODE_POSITION
        for ti, qi, vi, ai in zip(t.tolist(), (q / DEG).tolist(), (v / DEG).tolist(), (a / DEG).tolist()):
            e = m.trajectory_elements.add()
            e.joint_angles.extend(qi)
            e.joint_speeds.extend(vi)
            e.joint_accelerations.extend(ai)
            e.time_from_start = ti
        return m, Path(t[thin], q[thin], fine.name)

    def _out_of_the_fold(self, fine: Path, s: State):
        """An arm resting past a limit, as when it was switched off, refuses every path that starts there (the first real
        one, 29 Dec 2026). It does take a pose to go to, like its own Home, and makes the way itself. With one joint turning
        there's only one way, the one that was checked; how fast it goes is watched. Returns the call and that top speed."""
        from kortex_api.autogen.messages import Base_pb2 as B

        turns = np.flatnonzero(np.ptp(fine.q, axis=0) > 0.1 * DEG)
        if len(turns) != 1:
            past = int(np.argmax(np.abs(s.q) - model.LIMIT))
            raise Refused(f"it rests folded, joint {past + 1} past its limit: first bring that joint out alone")
        a = B.Action()
        a.name = "out of the fold"
        for j, x in enumerate((fine.q[-1] / DEG).tolist()):
            k = a.reach_joint_angles.joint_angles.joint_angles.add()
            k.joint_identifier, k.value = j, x % 360.0               # 0 to 360, as its own Home is written
        a.reach_joint_angles.constraint.type = B.JOINT_CONSTRAINT_DURATION
        a.reach_joint_angles.constraint.value = fine.seconds
        return a, max(10 * DEG, 3 * float(np.ptp(fine.q, axis=0).max()) / fine.seconds)

    def _starts(self, what: str, wait: float = 20.0):
        """Older firmware works through the whole path first, then says it starts, or why not."""
        end = time.time() + wait
        while time.time() < end:
            said = [e[0] for e in self._events]
            if "START" in said:
                return
            if "PREPROCESS_ABORT" in said or "ABORT" in said:
                why = [f"{e.message or e.error_type} (joint {e.index + 1}: {e.error_value:.3g}, allowed {e.min_value:.3g} to {e.max_value:.3g})"
                       for e in self._ask(self.base.GetTrajectoryErrorReport, wait=3.0).trajectory_error_elements[:4]]
                raise _SaidNo(f"{what}: the arm itself says no: {'; '.join(why) or [e[1] for e in self._events if 'ABORT' in e[0]]}")
            if s := self.read().faults:
                raise ArmFault(", ".join(s))
            time.sleep(0.01)
        raise ArmError(f"{what}: it never said that it starts")

    def _watch(self, fine: Path, rep: Report, low: float, stop_after: float | None, top: float | None = None, holds: float | None = None):
        goal, t0, slipped = fine.q[-1], time.time(), None
        moved, still_since, at = False, None, 0
        seen: list = []                                      # (when, angles), the last fifth of a second
        limit = fine.seconds + 10.0
        while True:
            s = self.read()
            el = time.time() - t0
            self.log("at", q=s.q, dq=s.dq, grip=s.grip, mode=s.mode)
            self._unless_told()                              # before the fault: that one is often what the stop did
            if s.faults:
                raise ArmFault(", ".join(s.faults))
            if holds is not None and np.isfinite(s.grip) and model.width_for(s.grip) < holds:
                if slipped is not None:                      # said twice in a row
                    raise Slipped(slipped)
                slipped = s.q
            else:
                slipped = None
            d, at = _from_path(fine.q, s.q, at)
            rep.off_path_deg = max(rep.off_path_deg, d / DEG)
            if d > OFF_PATH:
                raise ArmError(f"it's {d / DEG:.1f} deg off its path")
            if top is not None:                              # by its angles: its own speed reading jumps, on the first real
                seen.append((el, s.q))                       # arm to 2.5 times the truth. That one only stops a runaway
                while len(seen) > 2 and el - seen[1][0] >= 0.2:
                    seen.pop(0)
                dt = el - seen[0][0]
                fast = float(np.abs(s.q - seen[0][1]).max()) / dt if dt >= 0.2 else 0.0
                if fast > top or np.abs(s.dq).max() > 3 * top:
                    raise ArmError(f"it goes {max(fast, np.abs(s.dq).max() / 3) / DEG:.0f} deg/s, over {top / DEG:.0f}")
            h = float(self.guards.lowest(s.q)[0][0])
            if h < low - TOO_LOW or h < min(low - 0.002, 0.003):
                raise ArmError(f"it's too low: {1000 * h:.0f} mm above the table")
            ended = [e for e in self._events if e[0] in ("END", "ABORT")]
            if ended and ended[-1][0] == "ABORT":
                for wait in (0.0, POLL):                    # the news can come before the fault shows: the fault says more
                    time.sleep(wait)
                    if f := self.read().faults:
                        raise ArmFault(", ".join(f))
                raise ArmError(f"the arm gave up on the path: {ended[-1][1]}")
            moved = moved or not s.still
            if stop_after is not None and moved and el > stop_after:
                raise _OnPurpose("stopped on purpose")
            off = float(np.abs(s.q - goal).max())
            still_since = (still_since or time.time()) if s.still else None
            rest = time.time() - still_since if still_since else 0.0
            if off < self.at_goal and still_since and (ended or (rest > 0.5 and el > fine.seconds + FIRST[1])):      # (a move of a
                #                                      fraction of a degree is "there" before it starts)
                rep.took_s, rep.end_off_deg = el, off / DEG
                return
            if moved and rest > 2.0:
                raise ArmError(f"it stopped {off / DEG:.1f} deg before the end")
            if not moved and el > 5.0:
                raise ArmError("it doesn't start")
            if el > limit:
                raise ArmError(f"it should have been there {el - fine.seconds:.0f} s ago")
            time.sleep(POLL)

    def _halt(self, why: str, quick: bool = False):
        """Stop it and wait until it stands still. Tries everything; says plainly if it could not. A second Ctrl+C
        doesn't cut this short."""
        with _deaf():
            self.say(f"STOPPING: {why}")
            try:
                if quick:
                    self.quick_stop()
                else:
                    self.stop()
            except ArmError as e:
                self.log("stop failed", error=str(e))
                self.say(f"!! This PC can't stop the arm ({e}). It should stop by itself within {LINK_TIMEOUT:.0f} s. If "
                         "it doesn't: RB on the Xbox pad, or the power switch (then it comes down slowly).")
            finally:
                self._moving = False

    def stop(self) -> dict:
        """Kinova's normal stop, then its quick one if the arm still moves after ``STOP_PATIENCE`` s. Always allowed,
        ``go`` or not. Returns how long it took and how far it went on."""
        return self._stop(self.base.Stop, "stop", patience=STOP_PATIENCE)

    def quick_stop(self) -> dict:
        """Kinova's emergency stop, by software: the arm holds, in fault, until ``clear_fault``. Always allowed."""
        return self._stop(self.base.ApplyEmergencyStop, "quick stop", patience=3.0)

    def _stop(self, f, name, patience) -> dict:
        t0 = time.time()
        try:
            before = self._read()
        except ArmError:
            before = None
        for k in range(3):                       # the one call that must get through
            try:
                self._ask(f, wait=0.5)
                break
            except LinkLost:
                if k == 2 or not self.link:
                    raise
        while True:
            s = self.read()
            if s.still:
                break
            if time.time() - t0 > patience:
                if name == "stop":
                    self.say("the normal stop is too slow: quick stop")
                    return self._stop(self.base.ApplyEmergencyStop, "quick stop", 3.0)
                raise ArmError("it still moves after the quick stop")
            time.sleep(POLL)
        out = {"how": name, "s": round(time.time() - t0, 2)}
        if before is not None:
            out["deg"] = round(float(np.abs(s.q - before.q).max()) / DEG, 2)
            out["hand_mm"] = round(1000 * float(np.linalg.norm(model.hand_point(s.q) - model.hand_point(before.q))), 1)
            self.say(f"stopped ({name}) in {out['s']:.1f} s; it went on for {out['deg']:.1f} deg, {out['hand_mm']:.0f} mm "
                     "at the hand")
        self.log("stopped", **out)
        self.last_stop = out
        return out

    def clear_fault(self) -> State:
        """Only on somebody's word, after looking at why."""
        self._need_go("clearing the fault")
        self._ask(self.base.ClearFaults, wait=3.0)
        t0 = time.time()
        while True:
            s = self.read()
            if not s.faults and s.mode in ("SERVOING_READY", "SERVOING_MANUALLY_CONTROLLED"):
                self.log("cleared")
                return s
            if time.time() - t0 > 5.0:
                raise ArmFault(f"the fault stays: {', '.join(s.faults) or s.mode}")
            time.sleep(0.1)

    # ---- named moves -------------------------------------------------------------------------------------------------
    def go_to(self, q, speed: float = 1.0, what: str = "") -> Report:
        """Straight in joint angles to a pose."""
        return self.follow(line(self.read().q, q, what), speed, what)

    def home(self, speed: float = 1.0) -> Report:
        return self.go_to(self.named_pose("Home"), speed, "to Home")

    def retract(self, speed: float = 1.0) -> Report:
        return self.go_to(self.named_pose("Retract"), speed, "to Retract")

    def named_pose(self, name: str) -> np.ndarray:
        """The arm's own Home or Retract (rad), kept off the joints' limits."""
        q, ours = self.named.get(name), {"Home": model.HOME, "Retract": model.RETRACT}[name]
        if q is None:
            raise ArmError(f"this arm has no pose called {name}")
        off = float(np.abs(wrap(q - ours)).max())
        if off > 2 * DEG:
            self.say(f"note: this arm's {name} is {off / DEG:.0f} deg from Kinova's usual one; going to the arm's own")
        top = model.LIMIT - self.guards.joint_margin
        if (np.abs(q) > top).any():                          # the first real arm's Retract has its elbow right at its limit
            j = int(np.argmax(np.abs(q) - top))
            self.say(f"note: its joint {j + 1} is at {q[j] / DEG:.0f} deg there, its limit; stopping {self.guards.joint_margin / DEG:.0f} short of that")
            q = np.clip(q, 0.2 * DEG - top, top - 0.2 * DEG)
        return q

    def joint(self, number: int, degrees: float, speed: float = 1.0, stop_after: float | None = None,
              quick: bool = False) -> Report:
        """Turn one joint by a few degrees from where it is."""
        if number not in range(1, 7):
            raise Refused(f"joints go from 1 to 6, not {number}")
        q = self.read().q
        to = q.copy()
        to[number - 1] += degrees * DEG
        what = f"joint {number} by {degrees:+.0f} deg"
        return self.follow(line(q, to, what), speed, what, stop_after, quick)

    def gripper(self, ratio: float, wait: float = 6.0) -> dict:
        """Open (0) to closed (1). Returns where it stopped, and if it holds something: it stopped before it was asked to."""
        from kortex_api.autogen.messages import Base_pb2 as B

        if not 0.0 <= ratio <= 1.0:
            raise Refused(f"the gripper goes from 0 (open) to 1 (closed), not {ratio}")
        s = self.read()
        s = self._ready(s)
        what = f"gripper to {100 * ratio:.0f}% closed (about {1000 * model.width_for(ratio):.0f} mm)"
        if self.guards.others is not None:
            no = self.guards.others.gripper(s.q, s.grip if np.isfinite(s.grip) else 0.0, ratio)
            if no:
                raise Refused(f"{what}: " + "; ".join(no))
        if not self.go:
            self.say(f"{what}: NOT sent (no --go)")
            return {"sent": False}
        self._unless_told()
        self._servoing()
        c = B.GripperCommand()
        c.mode = B.GRIPPER_POSITION
        f = c.gripper.finger.add()
        f.finger_identifier, f.value = 1, float(ratio)
        self._ask(self.base.SendGripperCommand, c, wait=2.0)
        t0, last, since = time.time(), s.grip, time.time()
        while time.time() - t0 < wait:
            time.sleep(POLL)
            s = self.read()
            if s.faults:
                raise ArmFault(", ".join(s.faults))
            if abs(s.grip - last) > 0.003:
                last, since = s.grip, time.time()
            if abs(s.grip - ratio) < 0.01 or time.time() - since > 0.7:
                break
        self._left = time.time(), s.q
        holds = s.grip < ratio - 0.03
        out = {"sent": True, "asked": ratio, "at": round(s.grip, 3), "mm": round(1000 * model.width_for(s.grip), 1),
               "holds": holds, "s": round(time.time() - t0, 1)}
        self.log("gripper", **out)
        self.say(f"{what}: stopped at {100 * s.grip:.0f}%, about {out['mm']:.0f} mm"
                 + (": it holds something" if holds else ""))
        return out

    # ---- settings (each put back when the session ends) ----------------------------------------------------------------
    def carry_camera(self):
        """Tell the arm the weight of the camera and its collar, so it carries its own load right. Put back on closing."""
        self._need_go("declaring the camera's weight")
        kg, at = model.camera_weight()
        old = self._ask(self.config.GetToolConfiguration)
        kept = self._undo_file("tool", {"mass": old.tool_mass, "at": [old.tool_mass_center.x, old.tool_mass_center.y,
                                                                    old.tool_mass_center.z]})
        m0, c0 = kept["mass"], np.array(kept["at"])
        new = type(old)()
        new.CopyFrom(old)
        new.tool_mass = m0 + kg
        # the arm wants the centre of mass from the last joint's frame, which is the hand's frame here
        c = (m0 * c0 + kg * at) / (m0 + kg)
        new.tool_mass_center.x, new.tool_mass_center.y, new.tool_mass_center.z = (float(x) for x in c)
        self._ask(self.config.SetToolConfiguration, new, wait=3.0)

        def back():
            o = type(old)()
            o.CopyFrom(old)
            o.tool_mass = m0
            o.tool_mass_center.x, o.tool_mass_center.y, o.tool_mass_center.z = (float(x) for x in c0)
            self._ask(self.config.SetToolConfiguration, o, wait=3.0)
            self._undo_done("tool")

        self._undo.append(("the tool's weight", back))
        self.log("tool", kg=new.tool_mass, at=c)
        self.say(f"the arm now counts {1000 * new.tool_mass:.0f} g on its hand (it had {1000 * m0:.0f})")

    def table_zone(self, height: float = 0.025, radius: float = 0.9, keep: bool = False):
        """A zone in the arm itself that its hand can't enter: a disc ``height`` m over the table. Taken away on closing,
        unless ``keep``: then it stays, for somebody who drives the arm with the pad, until ``drop_zones``.

        It only works when the arm is driven in straight lines (the Xbox pad, Kinova's web page), not in the joint
        moves above: those have ``guards.py``. The arm watches the gripper's centre, 28 mm above the closed fingertips:
        at 25 mm these can touch the table and press on it by about 3 mm, no more."""
        from kortex_api.autogen.messages import Base_pb2 as B

        self._need_go("setting the table's zone")
        if not self.read().still:
            raise ArmError("the zones can't be changed while the arm moves")
        self.drop_zones()
        fl: Floor = self.guards.floor
        z = B.ProtectionZone()
        z.name, z.is_enabled = ZONE_NAME, True
        z.shape.shape_type = B.CYLINDER              # a disc: the one shape whose origin can't be read two ways
        z.shape.origin.x, z.shape.origin.y = 0.0, 0.0
        z.shape.origin.z = float(fl.point @ fl.up / fl.up[2]) + height
        z.shape.dimensions.extend([radius, 0.0])
        z.shape.orientation.row1.column1 = z.shape.orientation.row2.column2 = z.shape.orientation.row3.column3 = 1.0
        h = self._ask(self.base.CreateProtectionZone, z, wait=3.0)
        if not keep:
            self._undo.append(("the table's zone", lambda: self._ask(self.base.DeleteProtectionZone, h, wait=3.0)))
        self.log("zone", z=z.shape.origin.z, radius=radius)
        self.say(f"the arm's own table zone is on: driven with the pad, the gripper's centre stays over "
                 f"{1000 * z.shape.origin.z:.0f} mm from the base's underside" + (", until 'zone off'" if keep else ""))

    def zone_left(self) -> list:
        """Our own table zones in the arm. Anybody else's are never looked at nor touched."""
        return [z for z in self._ask(self.base.ReadAllProtectionZones).protection_zones if z.name == ZONE_NAME]

    def drop_zones(self) -> int:
        """Take away our table zone, also one a crashed run left behind. Returns how many."""
        ours = self.zone_left()
        for z in ours:
            self._need_go("removing our old table zone")
            self._ask(self.base.DeleteProtectionZone, z.handle, wait=3.0)
        return len(ours)

    def _undo_file(self, name: str, value: dict) -> dict:
        """The setting as it was before we ever touched it: kept in a file, so a crash can't make us lose it."""
        if not self._undo_dir:
            return value
        os.makedirs(self._undo_dir, exist_ok=True)
        path = os.path.join(self._undo_dir, f"{self.serial or 'arm'}_{name}.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        with open(path, "w") as f:
            json.dump(value, f)
        return value

    def _undo_done(self, name: str):
        if self._undo_dir:
            path = os.path.join(self._undo_dir, f"{self.serial or 'arm'}_{name}.json")
            if os.path.exists(path):
                os.remove(path)

    # ---- small parts -------------------------------------------------------------------------------------------------
    def _message(self, p: Path, first: float = FIRST[1]):
        """The path as Kinova's waypoint list: where the arm is first (as Kinova's ROS driver does), then each point."""
        from kortex_api.autogen.messages import Base_pb2 as B

        w = B.WaypointList()
        w.duration, w.use_optimal_blending = 0.0, False
        for i, q in enumerate(p.q):
            x = w.waypoints.add()
            x.name = f"p{i}"
            x.angular_waypoint.angles.extend([float(v) for v in q / DEG])
            x.angular_waypoint.duration = first if i == 0 else float(p.t[i] - p.t[i - 1])
        return w

    def _as_fast_as_it_takes(self, fine: Path, send: Path, what: str):
        """(the message, the path, its points), slowed down a little if the arm's own check finds it too fast: between our
        points it draws its own curve, a bit sharper than ours."""
        for slower, first in ((1.0, FIRST[0]), (1.0, FIRST[1]), (1.06, FIRST[1]), (1.12, FIRST[1]), (1.25, FIRST[1]), (1.5, FIRST[1])):
            f, p = (Path(x.t * slower, x.q, x.name, x.info) for x in (fine, send))
            msg = self._message(p, first)
            try:
                self._arm_agrees(msg, what)
            except Refused as e:
                if slower == 1.5 or "over maximum" not in str(e).lower():
                    raise
                self.log("too fast for the arm", name=what, slower=slower, why=str(e))
                continue
            return msg, f, p

    def _arm_agrees(self, msg, what):
        """The arm's own check of the path, before anything moves."""
        r = self._ask(self.base.ValidateWaypointList, msg, wait=5.0).trajectory_error_report.trajectory_error_elements
        if len(r):
            why = "; ".join(f"{e.message or e.error_type} (point {e.waypoint_index}, joint {e.index + 1})" for e in r[:4])
            raise Refused(f"{what}: the arm itself says no: {why}")

    def _servoing(self):
        from kortex_api.autogen.messages import Base_pb2 as B

        m = B.ServoingModeInformation()
        m.servoing_mode = B.SINGLE_LEVEL_SERVOING
        self._ask(self.base.SetServoingMode, m)

    def _listen(self):
        """Hear when the arm ends or gives up a path."""
        if self._topic is not None:
            return
        from kortex_api.autogen.messages import Base_pb2 as B
        from kortex_api.autogen.messages import Common_pb2 as C
        from kortex_api.autogen.messages import Errors_pb2 as E

        def heard(n):
            k = B.ActionEvent.Name(n.action_event).replace("ACTION_", "")
            why = E.SubErrorCodes.Name(n.abort_details) if n.abort_details in E.SubErrorCodes.values() else ""
            self._events.append((k, why))
            self.log("news", event=k, why=why)

        self._topic = self._ask(self.base.OnNotificationActionTopic, heard, C.NotificationOptions())


class Slipped(ArmError):
    """What the fingers held isn't between them any more. ``q``: where the arm was when they said so."""

    def __init__(self, q):
        super().__init__("the fingers closed further: what they held is gone")
        self.q = np.array(q, float)


class _SaidNo(Refused):
    """The arm looked at a path and refused it: nothing moved."""


class _OnPurpose(Exception):
    """The stop test."""


class _deaf:
    """Ctrl+C and a polite kill wait outside: what's in here stops the arm or closes the session, and must finish."""

    def __enter__(self):
        self.old = {}
        if threading.current_thread() is threading.main_thread():
            for k in (signal.SIGINT, signal.SIGTERM):
                self.old[k] = signal.signal(k, lambda *_: None)

    def __exit__(self, *_):
        for k, f in self.old.items():
            if signal.getsignal(k) is not None:
                signal.signal(k, f)


def _from_path(path, q, at) -> tuple[float, int]:
    """(how far ``q`` is from the path (largest joint, rad), the row it's nearest to), looking from row ``at`` on."""
    lo, hi = max(0, at - 5), min(len(path), at + 80)
    d = np.abs(path[lo:hi] - q).max(axis=1)
    k = int(d.argmin())
    return float(d[k]), lo + k


def _options(seconds: float):
    from kortex_api.RouterClient import RouterClientSendOptions

    o = RouterClientSendOptions()
    o.timeout_ms = 1000.0 * seconds
    return o


def _plain(x):
    if isinstance(x, np.ndarray):
        return np.round(x, 5).tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return str(x)


def _term_as_ctrl_c():
    """A polite kill ends like Ctrl+C: the arm is stopped and the session closed."""
    if threading.current_thread() is not threading.main_thread():
        return None

    def term(*_):
        raise KeyboardInterrupt("told to end")

    return signal.signal(signal.SIGTERM, term)


def _quiet_kortex(arm: "Arm"):
    """When the link breaks, Kinova's library prints without end and its two helper threads finish with a long trace,
    over our own warning. All of it goes in the log instead, each thing once."""
    from kortex_api import RouterClient, SessionManager, TCPTransport

    last = [None]

    def tell(*a, **_):
        text = " ".join(str(x) for x in a)
        if text != last[0]:
            last[0] = text
            arm.log("kortex", text=text)

    for m in (RouterClient, SessionManager, TCPTransport):
        m.print = tell
    if getattr(threading.excepthook, "_edwin", False):
        return
    old = threading.excepthook

    def hook(a):
        if a.thread is not None and type(a.thread).__module__.startswith("kortex_api"):
            arm.log("api thread ended", error=repr(a.exc_value))
            return
        old(a)

    hook._edwin = True
    threading.excepthook = hook
