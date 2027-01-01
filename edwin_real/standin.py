"""A stand-in Gen3 lite: a local server that speaks Kinova's own protocol, so ``driver.py`` runs on it unchanged.

    with StandIn() as s:
        with Arm(s.ip, login=("a", "b"), guards=guards.make(), go=True, port=s.port) as arm:
            arm.home()

It holds joint angles, follows waypoint lists on time, slows down slowly on a normal stop (as Kinova's release notes say
the real one does), holds in fault on an emergency stop, stops by itself when the PC goes silent, closes its gripper on
a block, and refuses what the real arm's own checks refuse. It has no weight, no contact and no table: it says nothing
about how well the real arm follows. For tests it can also break: ``fault``, ``mute`` (the cable is out), ``cut``
(the link breaks in the middle of a message), ``drift``.

``rate``: how many times faster than real time it lives (tests use 10 or so).
"""

from __future__ import annotations

import socket
import struct
import threading
import time

import numpy as np

from edwin_real import model

DEG = model.DEG
MAGIC = b"\x07xEtRoK\x07"
SLOW_STOP = 8.0          # deg/s2, a normal stop. A guess: Kinova only says "very slowly"
GRIP_SPEED = 0.6         # of the whole stroke per second. A guess


def _api():
    """uid -> (name, request class, answer class) of the calls this stand-in knows."""
    from kortex_api.autogen.client_stubs.BaseClientRpc import BaseFunctionUid as BF
    from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicFunctionUid as CF
    from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigFunctionUid as GF
    from kortex_api.autogen.client_stubs.DeviceConfigClientRpc import DeviceConfigFunctionUid as DF
    from kortex_api.autogen.client_stubs.SessionClientRpc import SessionFunctionUid as SF
    from kortex_api.autogen.messages import Base_pb2 as B
    from kortex_api.autogen.messages import BaseCyclic_pb2 as BC
    from kortex_api.autogen.messages import Common_pb2 as C
    from kortex_api.autogen.messages import ControlConfig_pb2 as G
    from kortex_api.autogen.messages import DeviceConfig_pb2 as D
    from kortex_api.autogen.messages import ProductConfiguration_pb2 as P
    from kortex_api.autogen.messages import Session_pb2 as S

    E = C.Empty
    return {f.value: (f.name[3:], a, b) for f, a, b in (
        (SF.uidCreateSession, S.CreateSessionInfo, E), (SF.uidCloseSession, E, E), (SF.uidKeepAlive, E, E),
        (BF.uidGetProductConfiguration, E, P.CompleteProductConfiguration),
        (BF.uidGetFirmwareBundleVersions, E, B.FirmwareBundleVersions),
        (BF.uidReadAllActions, B.RequestedActionType, B.ActionList),
        (BF.uidSetServoingMode, B.ServoingModeInformation, E),
        (BF.uidValidateWaypointList, B.WaypointList, B.WaypointValidationReport),
        (BF.uidExecuteWaypointTrajectory, B.WaypointList, E),
        (BF.uidPlayPreComputedJointTrajectory, B.PreComputedJointTrajectory, E), (BF.uidExecuteAction, B.Action, E),
        (BF.uidGetTrajectoryErrorReport, E, B.TrajectoryErrorReport),
        (DF.uidGetSerialNumber, E, D.SerialNumber), (DF.uidGetFirmwareVersion, E, D.FirmwareVersion),
        (BF.uidStop, E, E), (BF.uidApplyEmergencyStop, E, E), (BF.uidClearFaults, E, E),
        (BF.uidSendGripperCommand, B.GripperCommand, E),
        (BF.uidOnNotificationActionTopic, C.NotificationOptions, C.NotificationHandle),
        (BF.uidReadAllProtectionZones, E, B.ProtectionZoneList),
        (BF.uidCreateProtectionZone, B.ProtectionZone, B.ProtectionZoneHandle),
        (BF.uidDeleteProtectionZone, B.ProtectionZoneHandle, E),
        (CF.uidRefreshFeedback, E, BC.Feedback),
        (GF.uidGetToolConfiguration, E, G.ToolConfiguration), (GF.uidSetToolConfiguration, G.ToolConfiguration, E))}


# What the lab's first arm (firmware 2.1.1) answered UNSUPPORTED_METHOD to, 29 Dec 2026
NOT_IN_2_1 = {"GetFirmwareBundleVersions", "ValidateWaypointList", "ExecuteWaypointTrajectory"}


_OVER = "Invalid {} - Provided Waypoints Lead to Go Over Maximum {} on Segment ({})."       # the real arm's words


class _No(Exception):
    """The stand-in refuses a call, as the arm would."""


class StandIn:
    def __init__(self, q=None, rate: float = 1.0, block: float | None = None, firmware: str = "2.3.4",
                 model_id: int = 2, drift: float = 0.0, serial: str = "STAND-IN", ip: str = "127.0.0.1", port: int = 0,
                 retract=None):
        from kortex_api.autogen.messages import ControlConfig_pb2 as G

        self.q = np.array(model.RETRACT if q is None else q, float) / DEG           # deg
        self.dq = np.zeros(6)
        self.grip = 0.0
        self._grip_to = 0.0
        self.block = block                       # m: a block between the fingers, this wide
        self.leaves = False                      # True: once let go, the block stays where it was put
        self.cubes, self.arm = None, None        # a pretend.Cubes, and which arm this is on it: the block is then what really is between the fingers
        self._slips = None                       # s of motion after which what it holds slips out
        self.rate, self.firmware, self.model_id = float(rate), firmware, model_id
        self.serial, self.ip, self.port = serial, ip, port
        self.drift = drift                       # deg/s: joint 2 leaves its path (a slipping gearbox, a bump)
        self.faults = 0
        self.path = None                         # (times, angles, elapsed)
        self.slowing = False
        self.zones: dict[int, object] = {}
        self.tool = G.ToolConfiguration()
        self.tool.tool_transform.z = model.TOOL_Z
        self.calls: list[str] = []               # every call but the reads and the keep-alives, in order
        self.sessions_open = 0
        self.sessions_closed = 0
        self.stopped_alone = 0                   # times it stopped by itself: the PC went silent
        self.slowest_z = np.inf
        self.retract = np.array(model.RETRACT if retract is None else retract, float)     # rad: its own Retract
        self.muted = False
        self.hurry = 1.0                         # a pose to go to is reached this many times faster than asked
        self.driven = False                      # somebody drives it by hand: an Xbox pad, its web page
        self.left = -np.inf                      # when the last program left it
        self.jumpy = 1.0                         # every third speed reading is this many times the truth
        self.table = None                        # m: a table this high in its base's frame holds its closed fingertips up
        self.sag = None                          # f() -> deg a joint: how far from the end of a path it comes to rest
        self._reads = 0
        self._cut = False
        self._owner = None
        self._lock = threading.RLock()
        self._end = threading.Event()
        self._srv = None
        self._conns: list = []
        self._api = _api()
        self._next = 1

    # ---- running it --------------------------------------------------------------------------------------------------
    def __enter__(self):
        self._srv = socket.create_server((self.ip, self.port))
        self.port = self._srv.getsockname()[1]
        self._srv.settimeout(0.1)
        for f in (self._accept, self._live):
            threading.Thread(target=f, daemon=True).start()
        return self

    def __exit__(self, *_):
        self._end.set()
        for c in list(self._conns):
            c.shut()
        self._srv.close()
        return False

    def _accept(self):
        while not self._end.is_set():
            try:
                s, _ = self._srv.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            c = _Conn(self, s)
            self._conns.append(c)
            threading.Thread(target=c.run, daemon=True).start()

    # ---- breaking it -------------------------------------------------------------------------------------------------
    def fault(self, bit: int = 16):
        """A fault, as a jammed joint gives (default: Kinova's JOINT_FAULT)."""
        with self._lock:
            self.faults |= bit
            self._halt(now=True)
            self._tell("ABORT")

    def mute(self):
        """The USB cable is out: nothing comes in, nothing goes out, nobody is told."""
        self.muted = True

    def cut(self):
        """The link breaks in the middle of the next answer."""
        self._cut = True

    # ---- living ------------------------------------------------------------------------------------------------------
    def _live(self):
        last = time.time()
        while not self._end.is_set():
            time.sleep(0.002)
            now = time.time()
            dt, last = (now - last) * self.rate, now
            with self._lock:
                self._tick(dt, now)

    def _tick(self, dt, now):
        o = self._owner
        if o is not None and (self.path or self.slowing) and o.quiet_s and now - o.heard > o.quiet_s:
            if self.path:
                self.stopped_alone += 1
                self._halt(now=True)
                self._tell("ABORT")
            self._owner = None
        if self.path is not None:
            if self._slips is not None:
                self._slips -= dt
                if self._slips <= 0:
                    self._slips, self.block = None, None
                    self.cubes.leave(self.arm, self.q * DEG)
            t, a, el = self.path
            el += dt
            new = np.array([np.interp(el, t, a[:, j]) for j in range(6)])
            if self.drift:
                new[1] += self.drift * el
            new = self._held_up(new)
            self.dq = (new - self.q) / max(dt, 1e-6)
            self.q = new
            self.path = (t, a, el)
            if el >= t[-1]:
                self.path, self.dq = None, np.zeros(6)
                if self.sag is not None:
                    self.q = self._held_up(self.q + self.sag())
                self._tell("END")
        elif self.slowing:
            v = float(np.abs(self.dq).max())
            k = max(0.0, 1.0 - SLOW_STOP * dt / max(v, 1e-9))
            self.q = self.q + self.dq * dt * (1 + k) / 2
            self.dq = self.dq * k
            if k == 0.0:
                self.slowing = False
        d = self._grip_to - self.grip
        if abs(d) > 1e-6 and not self.faults:
            step = np.clip(d, -GRIP_SPEED * dt, GRIP_SPEED * dt)
            stop = model.grip_for(self.block) if self.block else 1.0
            self.grip = float(min(self.grip + step, stop) if step > 0 else self.grip + step)

    def _held_up(self, q):
        """``q``, or as far on the way there as the fingertips stay out of the table: they come down onto it and rest."""
        if self.table is None:
            return q
        low = lambda x: model.hand_point(x * DEG, (0.0, 0.0, model.TIP_CLOSED))[2]                             # noqa: E731
        if low(q) >= min(low(self.q), self.table):
            return q
        free, held = 0.0, 1.0
        for _ in range(12):
            half = (free + held) / 2
            free, held = (half, held) if low(self.q + half * (q - self.q)) >= self.table else (free, half)
        return self.q + free * (q - self.q)

    def _halt(self, now: bool):
        moving = self.path is not None
        self.path = None
        if now:
            self.dq, self.slowing = np.zeros(6), False
        elif moving:
            self.slowing = True

    def _tell(self, event: str):
        from kortex_api.autogen.messages import Base_pb2 as B
        from kortex_api.autogen.messages import Errors_pb2 as E

        n = B.ActionNotification()
        n.action_event = B.ActionEvent.Value("ACTION_" + event)
        if event == "ABORT":
            n.abort_details = E.CONTROL_MANUAL_STOP
        for c in self._conns:
            c.notify(n)

    # ---- the calls ---------------------------------------------------------------------------------------------------
    def answer(self, conn, name, req, ans):
        if name not in ("KeepAlive", "RefreshFeedback"):
            self.calls.append(name)
        with self._lock:
            f = getattr(self, "_do_" + name, None)
            if f is not None:
                f(conn, req, ans)

    def _do_CreateSession(self, conn, req, ans):
        if not req.username:
            raise _No("who are you?")
        conn.quiet_s = req.connection_inactivity_timeout / 1000.0
        self.sessions_open += 1

    def _do_CloseSession(self, conn, req, ans):
        self.sessions_closed += 1
        self.left = time.time()

    def _do_GetProductConfiguration(self, conn, req, ans):
        ans.kin, ans.model, ans.degree_of_freedom = "L31-PRETEND-P000000", self.model_id, 6

    def _do_GetSerialNumber(self, conn, req, ans):
        ans.serial_number = self.serial

    def _do_GetFirmwareVersion(self, conn, req, ans):
        a, b, c = (int(x) for x in self.firmware.split(".")[:3])
        ans.firmware_version = 0x82000000 | a << 16 | b << 8 | c

    def _do_PlayPreComputedJointTrajectory(self, conn, req, ans):
        """As Kinova's driver of that time describes it: a row per millisecond from where the arm is; it says when it has
        worked through it, then that it starts, or it says no and keeps why."""
        if self.faults:
            raise _No("in fault")
        t = np.array([e.time_from_start for e in req.trajectory_elements])
        a = np.array([list(e.joint_angles) for e in req.trajectory_elements], float)
        v = np.array([list(e.joint_speeds) for e in req.trajectory_elements], float)
        self._tell("PREPROCESS_START")
        self.why = ""
        if len(t) < 2 or np.abs(np.diff(t) - 1e-3).max() > 1e-5 or t[0] != 0:
            self.why = "the rows aren't a millisecond apart"
        elif np.abs((a[0] - self.q + 180) % 360 - 180).max() > 1.0:
            self.why = "the first point isn't where the arm is"
        elif np.abs(v).max() > model.SPEED.max() / DEG or np.abs(np.diff(a, axis=0)).max() > 0.1:
            self.why = "joint speed over its limit"
        elif (np.abs((a + 180) % 360 - 180) > model.LIMIT / DEG).any():         # the first real arm: not even where it rests
            self.why = "joint position over its limit"
        if self.why:
            self._tell("PREPROCESS_ABORT")
            return
        self._tell("PREPROCESS_END")
        self.path, self.slowing, self._owner = (t, a, 0.0), False, conn
        self._tell("START")

    def _do_ExecuteAction(self, conn, req, ans):
        """Only a pose to go to: straight there, in the time asked."""
        if self.faults:
            raise _No("in fault")
        goal = np.array([x.value for x in req.reach_joint_angles.joint_angles.joint_angles])
        goal = (goal + 180) % 360 - 180
        self._tell("PREPROCESS_START")
        self.why = "joint position over its limit" if len(goal) != 6 or (np.abs(goal) > model.LIMIT / DEG).any() else ""
        if self.why:
            self._tell("PREPROCESS_ABORT")
            return
        self._tell("PREPROCESS_END")
        u = np.linspace(0, 1, 101)
        self.path = (u * req.reach_joint_angles.constraint.value / self.hurry,
                     self.q + (goal - self.q) * ((1 - np.cos(np.pi * u)) / 2)[:, None], 0.0)
        self.slowing, self._owner = False, conn
        self._tell("START")

    def _do_GetTrajectoryErrorReport(self, conn, req, ans):
        if getattr(self, "why", ""):
            ans.trajectory_error_elements.add().message = self.why

    def _do_GetFirmwareBundleVersions(self, conn, req, ans):
        ans.main_bundle_version = self.firmware

    def _do_ReadAllActions(self, conn, req, ans):
        from kortex_api.autogen.messages import Base_pb2 as B

        for i, (n, q) in enumerate((("Home", model.HOME), ("Retract", self.retract))):
            a = ans.action_list.add()
            a.name, a.handle.identifier, a.handle.action_type = n, i + 1, B.REACH_JOINT_ANGLES
            for j in range(6):
                x = a.reach_joint_angles.joint_angles.joint_angles.add()
                x.joint_identifier, x.value = j, float(q[j] / DEG) % 360.0

    def _do_RefreshFeedback(self, conn, req, ans):
        from kortex_api.autogen.messages import Common_pb2 as C

        b = ans.base
        # the first real arm, once on 2.3.4 (not on 2.1.1), says "manually controlled" for 6.5 s after a program leaves
        by_hand = self.driven or (not self.firmware.startswith("2.1.") and time.time() - self.left < 6.5 / self.rate)
        b.active_state = C.ARMSTATE_IN_FAULT if self.faults else (
            C.ARMSTATE_SERVOING_PLAYING_SEQUENCE if self.path is not None else
            C.ARMSTATE_SERVOING_MANUALLY_CONTROLLED if by_hand else C.ARMSTATE_SERVOING_READY)
        b.fault_bank_a = self.faults
        b.arm_voltage = 24.0
        self._reads += 1
        jump = self.jumpy if self._reads % 3 == 0 else 1.0
        p = model.hand_point(self.q * DEG)
        b.tool_pose_x, b.tool_pose_y, b.tool_pose_z = (float(v) for v in p)
        for j in range(6):
            a = ans.actuators.add()
            a.position, a.velocity, a.temperature_motor = float(self.q[j]) % 360.0, float(self.dq[j]) * jump, 30.0
        m = ans.interconnect.gripper_feedback.motor.add()
        m.position = 100.0 * self.grip

    def _problems(self, w) -> list[tuple[str, int, int]]:
        """What the real arm's own check looks at: the first point, the limits, the times and speeds."""
        a = np.array([list(x.angular_waypoint.angles) for x in w.waypoints], float)
        if a.ndim != 2 or a.shape[1] != 6:
            return [("wrong number of joints", 0, 0)]
        out = []
        off = (a[0] - self.q + 180) % 360 - 180
        if np.abs(off).max() > 1.0:
            out.append(("the first point isn't where the arm is", 0, int(np.abs(off).argmax())))
        a = (a + 180) % 360 - 180
        for i, j in np.argwhere(np.abs(a) > model.LIMIT / DEG)[:3]:        # not even where it rests: seen on firmware 2.1.1
            out.append(("joint position over its limit", int(i), int(j)))
        for i in range(1, len(a)):
            d = w.waypoints[i].angular_waypoint.duration
            if d < 0.01:
                out.append(("duration too short", i, 0))
                continue
            v = np.abs(a[i] - a[i - 1]) / d
            if (v > 1.001 * model.PATH_SPEED / DEG).any():
                out.append((_OVER.format(*["Speed"] * 2, i), i, int((v / model.PATH_SPEED).argmax())))
        d = np.array([x.angular_waypoint.duration for x in w.waypoints])
        if len(a) > 1 and d.min() >= 0.01:                    # from one point to the next, at rest before the first and after the last
            v = np.vstack([np.zeros(6), np.diff(a, axis=0) / d[1:, None], np.zeros(6)])
            for i, g in enumerate(np.diff(v, axis=0) / (0.5 * (d + np.r_[d[1:], d[-1]]))[:, None]):
                if (np.abs(g) > 1.001 * model.PATH_ACCEL / DEG).any():
                    out.append((_OVER.format(*["Acceleration"] * 2, i), i, int((np.abs(g) / model.PATH_ACCEL).argmax())))
        return out

    def _do_ValidateWaypointList(self, conn, req, ans):
        for why, i, j in self._problems(req)[:5]:
            e = ans.trajectory_error_report.trajectory_error_elements.add()
            e.message, e.waypoint_index, e.index = why, i, j

    def _do_ExecuteWaypointTrajectory(self, conn, req, ans):
        if self.faults:
            raise _No("in fault")
        if self._problems(req):
            self._tell("ABORT")
            return
        a = (np.array([list(x.angular_waypoint.angles) for x in req.waypoints], float) + 180) % 360 - 180
        t = np.cumsum([x.angular_waypoint.duration for x in req.waypoints])
        self.path = (np.r_[0.0, t], np.vstack([self.q, a]), 0.0)
        self.slowing, self._owner = False, conn
        self._tell("START")

    def _do_Stop(self, conn, req, ans):
        if self.path is not None:
            self._halt(now=False)
            self._tell("ABORT")

    def _do_ApplyEmergencyStop(self, conn, req, ans):
        was = self.path is not None
        self.faults |= 8388608
        self._halt(now=True)
        if was:
            self._tell("ABORT")

    def _do_ClearFaults(self, conn, req, ans):
        self.faults = 0

    def _do_SendGripperCommand(self, conn, req, ans):
        if self.faults:
            raise _No("in fault")
        to = float(np.clip(req.gripper.finger[0].value, 0, 1))
        if self.leaves and self.block and to < self.grip and abs(self.grip - model.grip_for(self.block)) < 0.01:
            self.block = None
        if self.cubes is not None:
            if to < self.grip and self.block:
                self.cubes.leave(self.arm, self.q * DEG)
                self.block = self._slips = None
            elif to > self.grip and not self.block and (got := self.cubes.take(self.arm, self.q * DEG)):
                self.block, self._slips = got
        self._grip_to = to

    def _do_OnNotificationActionTopic(self, conn, req, ans):
        conn.topic = self._new_id()
        ans.identifier = conn.topic

    def _do_ReadAllProtectionZones(self, conn, req, ans):
        for z in self.zones.values():
            ans.protection_zones.add().CopyFrom(z)

    def _do_CreateProtectionZone(self, conn, req, ans):
        i = self._new_id()
        z = type(req)()
        z.CopyFrom(req)
        z.handle.identifier = i
        self.zones[i] = z
        ans.identifier = i

    def _do_DeleteProtectionZone(self, conn, req, ans):
        if self.zones.pop(req.identifier, None) is None:
            raise _No("no such zone")

    def _do_GetToolConfiguration(self, conn, req, ans):
        ans.CopyFrom(self.tool)

    def _do_SetToolConfiguration(self, conn, req, ans):
        self.tool.CopyFrom(req)

    def _new_id(self):
        self._next += 1
        return self._next


class _Conn:
    """One client: Kinova's frames, in and out."""

    def __init__(self, arm: StandIn, sock):
        self.arm, self.sock = arm, sock
        self.heard, self.quiet_s, self.topic = time.time(), 0.0, None
        self._out = threading.Lock()

    def shut(self):
        try:
            self.sock.close()
        except OSError:
            pass

    def _take(self, n):
        out = b""
        while len(out) < n:
            b = self.sock.recv(n - len(out))
            if not b:
                raise OSError("closed")
            out += b
        return out

    def run(self):
        from kortex_api import BitMaskTools as T
        from kortex_api.autogen.messages import Errors_pb2 as E
        from kortex_api.autogen.messages import Frame_pb2 as F

        try:
            while True:
                head = self._take(len(MAGIC) + 4)
                f = F.Frame()
                f.ParseFromString(self._take(struct.unpack(">I", head[-4:])[0]))
                if self.arm.muted:
                    continue
                self.heard = time.time()
                uid = T.extractFunctionUniqueId(f.header.service_info)
                a = F.Frame()
                a.header.message_info = f.header.message_info
                a.header.service_info = f.header.service_info
                info = T.changeFrameType(F.MSG_FRAME_RESPONSE, T.changeHeaderVersion(1))
                if uid not in self.arm._api or (self.arm.firmware.startswith("2.1.") and self.arm._api[uid][0] in NOT_IN_2_1):
                    a.header.frame_info = T.changeErrorCode(E.ERROR_PROTOCOL_SERVER, info)
                    err = F.Error()
                    err.error_code, err.error_sub_code = E.ERROR_PROTOCOL_SERVER, E.UNSUPPORTED_METHOD
                    err.error_sub_string = f"the stand-in doesn't know call {uid:#x}"
                    a.payload = err.SerializeToString()
                    self._send(a)
                    continue
                name, Q, R = self.arm._api[uid]
                req, ans = Q(), R()
                req.ParseFromString(f.payload)
                try:
                    self.arm.answer(self, name, req, ans)
                    a.header.frame_info = info
                    a.payload = ans.SerializeToString()
                except _No as e:
                    a.header.frame_info = T.changeErrorCode(E.ERROR_DEVICE, info)
                    err = F.Error()
                    err.error_code, err.error_sub_string = E.ERROR_DEVICE, str(e)
                    a.payload = err.SerializeToString()
                self._send(a)
                if name == "CloseSession":
                    self.quiet_s, self.topic = 0.0, None
        except OSError:
            self.quiet_s = self.quiet_s or 0.001         # a broken link is silence too
        finally:
            self.shut()

    def _send(self, frame):
        b = frame.SerializeToString()
        b = MAGIC + struct.pack(">I", len(b)) + b
        with self._out:
            if self.arm.muted:
                return
            if self.arm._cut:
                self.arm._cut = False
                self.arm.muted = True
                self.sock.sendall(b[:len(MAGIC) + 4 + 3])
                self.sock.close()
                raise OSError("cut")
            self.sock.sendall(b)

    def notify(self, n):
        from kortex_api import BitMaskTools as T
        from kortex_api.autogen.messages import Frame_pb2 as F

        if self.topic is None:
            return
        f = F.Frame()
        f.header.frame_info = T.changeFrameType(F.MSG_FRAME_NOTIFICATION, T.changeHeaderVersion(1))
        f.header.service_info = T.changeServiceId(2)
        f.header.message_info = self.topic
        f.payload = n.SerializeToString()
        try:
            self._send(f)
        except OSError:
            pass
