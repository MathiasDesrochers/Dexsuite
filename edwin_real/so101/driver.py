"""One SO-101 on its serial line: connect, read, switch its motors on, follow a path, grip, stop, switch them off.

    with Arm("/dev/ttyACM0", Angles.load(1), guards.make(), go=True) as arm:
        print(arm.read())
        arm.on()                     # somebody holds it
        arm.home()

What it holds to, whoever calls it:
- **No ``go``, no command.** Without ``go=True`` it reads, checks and says what it would do.
- **It never lets the arm fall.** A stop, an error, a crash, Ctrl+C, a pulled cable, this program killed: the motors keep
  holding the last pose they were given. Only ``off`` lets them go. (No power, no motors: the arm falls. Nothing here can
  change that.)
- **Switching on never jumps.** A motor goes to its old goal when it's switched on: it gets its present place as its goal
  first, then little strength, then more.
- The path is given to the motors a fiftieth of a second at a time, so they never know more than that of what comes next.
  Each time the arm is read: it lags, it pushes, it's too low, too hot, the supply drops: it's stopped.
- The motors' strength is capped under the point where they protect themselves: past it they'd go weak and drop the arm.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

from edwin_real.driver import ArmError, ArmFault, LinkLost, NoGo, _deaf, _OnPurpose, _plain, _term_as_ctrl_c
from edwin_real.guards import Refused
from edwin_real.so101 import folder, model
from edwin_real.so101.angles import NAMES, Angles, BadAngles, read_motors
from edwin_real.so101.bus import MODEL, Bus, Clock, warnings
from edwin_real.so101.guards import Guards
from edwin_real.so101.paths import Caps, Path, line, pace, through

DEG = model.DEG
IDS = model.IDS
PERIOD = 0.02                # s between two orders
CAP, GRIP_CAP, GRIP_HOLD = 0.70, 0.35, 0.25      # part of a motor's strength it may use
UNDER = 0.05                 # the cap stays this much under where the motor starts protecting itself
OFF_PATH = 5.0 * DEG         # this far behind its path for BEHIND s: something's in the way
BEHIND = 0.12
PUSHING = 0.30               # s at its strength's cap: it pushes on something
TOO_LOW = 0.006              # m under the lowest point the path asked for
STILL = 1.5 * DEG            # rad/s
AT_GOAL, MISSED = 0.30 * DEG, 2.0 * DEG
LIFT = 4.0 * DEG             # the most a goal may be moved past where the arm should be, against its own weight
HOT, TOO_HOT = 55.0, 60.0    # deg C, to start and to go on. At 70 the motors let go by themselves
SUPPLY = {"7.4 V": (4.5, 8.6), "12 V": (9.5, 13.0)}       # V. The 7.4 V kit comes with a 5 V supply
SAG = 0.4                    # V a supply may drop under that while the arm moves

# On the way between any low pose and Home, as the sim does it: gripper down over the board's edge, close to the base.
READY = np.array([0.0, -61.3, 61.0, 90.3, 92.6]) * DEG
UNFOLD = np.r_[model.HOME[:3], READY[3:]]


class Pushing(ArmError):
    """Something is in the way: the arm has let go of its goal, and holds where it is."""


@dataclass
class State:
    q: np.ndarray                    # (6,) rad, the sim's angles
    dq: np.ndarray                   # rad/s
    load: np.ndarray                 # -1 to 1, part of each motor's strength
    on: np.ndarray                   # which motors hold
    volts: float
    heat: np.ndarray                 # deg C
    warnings: list[str]
    steps: np.ndarray                # the motors' own numbers
    known: bool = True               # False: no angles known for this arm, ``q`` means nothing
    t: float = field(default_factory=time.time)

    @property
    def still(self) -> bool:
        return bool(np.abs(self.dq[:5]).max() < STILL)

    @property
    def hottest(self) -> float:
        return float(self.heat.max())

    @property
    def motors(self) -> str:
        return "on, holding" if self.on.all() else "off: the arm is limp" if not self.on.any() else \
            "SOME ON, SOME OFF: " + ", ".join(n for n, x in zip(NAMES, self.on) if not x) + " off"

    def __str__(self):
        def row(name, v, f="7.1f"):
            return f"{name:15s}" + "  ".join(f"{x:{f}}" for x in v)

        out = [row("", ("pan", "lift", "elbow", "wrist", "roll", "gripper"), ">9s"), row("steps", self.steps, "9d")]
        if self.known:
            out += [row("angle (deg)", self.q / DEG, "9.1f")]
        out += [row("load (%)", 100 * self.load, "9.0f"), row("heat (C)", self.heat, "9.0f"),
                f"motors         {self.motors}", f"supply         {self.volts:.1f} V",
                f"warnings       {', '.join(self.warnings) or 'none'}"]
        if self.known:
            out.append(f"looks like     {model.words(self.q)}")
        return "\n".join(out)


@dataclass
class Report:
    """What a motion did."""

    what: str
    sent: bool
    planned_s: float
    took_s: float = 0.0
    behind_deg: float = 0.0          # the farthest a joint was from where it should have been
    end_off_deg: float = 0.0
    tip_off_mm: float = 0.0          # by the motors' own account: play and bending aren't in it
    lowest_mm: float = 0.0
    load: float = 0.0                # the most of its strength a motor used

    def __str__(self):
        if not self.sent:
            return (f"{self.what}: checked, NOT sent (no --go). {self.planned_s:.1f} s, never closer than "
                    f"{self.lowest_mm:.0f} mm to the table.")
        return (f"{self.what}: done in {self.took_s:.1f} s, at most {self.behind_deg:.1f} deg behind, ended "
                f"{self.end_off_deg:.2f} deg off ({self.tip_off_mm:.1f} mm at the fingertips), used {100 * self.load:.0f} % "
                "of a motor's strength.")


def stop_file() -> str:
    return os.path.join(folder(), "stop")


def ask_stop():
    """Stop every SO-101 this PC is moving, from any other program: each one looks at this file 50 times a second."""
    with open(stop_file(), "w") as f:
        f.write(repr(time.time()))


def _stop_mark():
    try:
        with open(stop_file()) as f:
            return f.read()
    except OSError:
        return ""


class Arm:
    def __init__(self, port: str, angles: Angles | None, guards: Guards, go: bool = False, log: str | None = None, say=print,
                 clock=None, board: str = ""):
        self.port, self.angles, self.guards, self.go, self.say = port, angles, guards, bool(go), say
        self.board, self.clock = board, clock or Clock()
        self.bus = Bus(port)
        self.link = False
        self.kind, self.settings = "7.4 V", {}
        self.trouble: list[str] = []             # why this arm may be read but not moved
        self._log = open(log, "a", buffering=1) if log else None
        self._moving = False
        self._sent: np.ndarray | None = None     # the goals the motors hold (rad, 6)
        self._old_term = None
        self._stop0 = _stop_mark()

    # ---- the link ----------------------------------------------------------------------------------------------------
    def __enter__(self) -> "Arm":
        try:
            self.connect()
        except BaseException:
            self._shut()
            raise
        return self

    def __exit__(self, *_):
        self.close()
        return False

    def connect(self):
        self.bus.open()
        self.link = True
        self._old_term = _term_as_ctrl_c()
        models = {i: self.bus.ping(i) for i in IDS}
        gone = [f"{i} ({NAMES[i - 1]})" for i, m in models.items() if m is None]
        if len(gone) == 6:
            raise LinkLost("the board answers but none of the motors does: is the arm's power supply plugged in?")
        if gone:
            raise LinkLost(f"no answer from motor {', '.join(gone)}: look at its cable, and the one before it")
        odd = [f"{i} says {m}" for i, m in models.items() if m != MODEL]
        if odd:
            raise ArmError(f"these aren't STS3215 motors: {', '.join(odd)}")
        self.settings = {i: {k: self.bus.get(i, k) for k in ("max_voltage", "mode", "p", "overload_torque",
                                                            "protection_time", "max_torque")} for i in IDS}
        self.kind = "7.4 V" if self.settings[1]["max_voltage"] < 100 else "12 V"
        self.motors = read_motors(self.bus)
        s = self.read()
        nm, v = model.STALL[self.kind]
        self.guards.stall = nm * s.volts / v
        lo, hi = SUPPLY[self.kind]
        if s.volts > hi:
            self.trouble.append(f"{s.volts:.1f} V on {self.kind} motors: WRONG SUPPLY, unplug it now")
        elif s.volts < lo:
            self.trouble.append(f"only {s.volts:.1f} V on {self.kind} motors: the supply is too weak or the wrong one")
        if any(x["mode"] for x in self.settings.values()):
            self.trouble.append("a motor isn't in position mode")
        if self.angles is None:
            self.trouble.append("this PC doesn't know this arm's angles yet: 'angles' first")
        else:
            no = self.angles.same_arm(self.motors, self.board)
            if no:
                self.trouble += [*no, "so its angles here are wrong: 'angles' again, then the poses and the marks"]
            elif not self.angles.checked:
                self.trouble.append("its angles haven't been checked: 'pose 1', 'pose 2', 'pose 3'")
            a, b = self.angles.limits()
            self.guards.lo, self.guards.hi = np.maximum(model.LO, a), np.minimum(model.HI, b)
        self.log("connected", port=self.port, board=self.board, volts=self.kind, go=self.go, trouble=self.trouble,
                 settings=self.settings, motors=self.motors)

    def close(self):
        """Stop it if it moves, then leave. Motors that were on stay on: the arm keeps holding."""
        with _deaf():
            try:
                if self.link and self._moving:
                    self._halt("closing while it moves")
            finally:
                self._shut()

    def _shut(self):
        self.link = False
        self.bus.close()
        if self._old_term is not None:
            import signal

            signal.signal(signal.SIGTERM, self._old_term)
            self._old_term = None
        if self._log:
            self._log.close()
            self._log = None

    def log(self, kind: str, **kw):
        if self._log and not self._log.closed:
            self._log.write(json.dumps({"t": round(time.time(), 3), "what": kind, **kw}, default=_plain) + "\n")

    def _need_go(self, what: str):
        if not self.go:
            raise NoGo(f"{what}: not without --go")

    # ---- reading -----------------------------------------------------------------------------------------------------
    def read(self) -> State:
        """Where it is and how it feels. Never moves anything."""
        r = self.bus.get_all(IDS, "torque_on", "current")
        v = {k: np.array([r[i][0][k] for i in IDS]) for k in r[1][0]}
        warn = [f"{NAMES[i - 1]}: {w}" for i in IDS for w in warnings(r[i][1])]
        known = self.angles is not None
        q = self.angles.to_q(v["position"]) if known else np.zeros(6)
        way = self.angles.way if known else np.ones(6)
        self._goals = v["goal"]
        return State(q, way * v["speed"] * 2 * np.pi / 4096, v["load"] / 1000, v["torque_on"] == 1,
                     float(v["voltage"].min()) / 10, v["temperature"].astype(float), warn, v["position"], known)

    def _fit(self, s: State):
        """Is this arm in a state to be switched on or moved?"""
        if self.trouble:
            raise ArmError("; ".join(self.trouble))
        if s.warnings:
            raise ArmFault("the motors complain: " + ", ".join(s.warnings))
        if s.hottest >= HOT:
            raise ArmError(f"a motor is at {s.hottest:.0f} C: let it cool under {HOT:.0f}. Go to 'rest' and switch it off; "
                           "at 70 it lets go by itself")
        if _stop_mark() != self._stop0:
            raise ArmError("somebody asked every arm to stop")

    def _ready(self, s: State):
        self._fit(s)
        if not s.on.all():
            raise ArmError(f"its motors are {s.motors}: 'on' first, with somebody holding it")
        if not s.still:
            raise ArmError("the arm is already moving")

    # ---- the motors on and off -----------------------------------------------------------------------------------------
    def on(self) -> State:
        """Make the arm hold where it is now. It doesn't move: see the top of this file. Somebody holds it."""
        s = self.read()
        if s.on.all():
            self.say("its motors are on already")
            return s
        self._fit(s)
        a = self.angles
        for k, n in enumerate(NAMES):
            m = a.motors[n]
            if not m["min_limit"] - 6 <= s.steps[k] <= m["max_limit"] + 6:
                raise Refused(f"{n} is at {s.q[k] / DEG:.0f} deg, past what its motor allows: switched on, it would move by "
                              "itself. Bring it back a little by hand")
        self._need_go("switching the motors on")
        if not s.still:
            raise ArmError("hold it still first")
        q0 = s.q.copy()
        self._moving = True
        try:
            self._order(q0, 20 * DEG, 0.10)
            for i in IDS:
                self.bus.put(i, "torque_on", 1)
            for cap in (0.10, 0.20, 0.35, 0.50, CAP):
                self._order(q0, 20 * DEG, cap)
                self.clock.sleep(0.2)
                s = self.read()
                off = np.abs(s.q - q0)
                if off.max() > 5 * DEG:
                    k = int(off.argmax())
                    raise Pushing(f"{NAMES[k]} moved {off[k] / DEG:.0f} deg while it was switched on")
        except BaseException as e:
            self._halt(str(e) or type(e).__name__, push=isinstance(e, Pushing))
            raise
        finally:
            self._moving = False
        self.log("on", q=s.q)
        self.say("its motors hold it now: let go slowly. If it sinks more than a finger's width, hold it and say so")
        return s

    def off(self, held: bool = False) -> State:
        """Let the motors go. THE ARM FALLS unless it's folded or somebody holds it."""
        s = self.read()
        if not s.on.any():
            self.say("its motors are off already")
            return s
        folded = s.known and np.abs(s.q[1:3] - model.REST[1:3]).max() < 8 * DEG
        if not folded and not held:
            raise Refused("switched off here, THE ARM FALLS. Go to 'rest' first, or hold it and say so with --held")
        self._need_go("switching the motors off")
        for i in IDS:
            self.bus.put(i, "torque_on", 0)
        self.log("off", folded=folded, held=held)
        self.say("its motors are off: the arm is limp")
        return self.read()

    # ---- orders to the motors -------------------------------------------------------------------------------------------
    def _order(self, q, speed: float, cap: float = CAP, grip_cap: float = GRIP_CAP):
        """Goals for all six (rad), how fast they may go there and with what strength, in one message."""
        a = self.angles
        steps = a.to_steps(q)
        rows = {}
        for k, i in enumerate(IDS):
            m = a.motors[NAMES[k]]
            g = int(np.clip(steps[k], m["min_limit"], m["max_limit"]))
            c = self._cap(i, min(cap, grip_cap) if i == 6 else cap)
            rows[i] = bytes([254]) + b"".join(int(x).to_bytes(2, "little") for x in
                                              (g, 0, max(20, speed / (2 * np.pi) * 4096), 1000 * c))
        self.bus.put_all("acceleration", rows)
        self._sent = np.asarray(q, float).copy()

    def _cap(self, i: int, cap: float) -> float:
        """Under where this motor starts protecting itself, if it does."""
        o = self.settings[i]["overload_torque"] / 100
        return min(cap, o - UNDER) if self.settings[i]["protection_time"] and 0.15 < o <= 1.0 else cap

    # ---- following a path ------------------------------------------------------------------------------------------------
    def prepare(self, p: Path, speed: float = 1.0, now=None, grip: float = 0.0) -> Path:
        """The path with its real times, checked. Refused if a guard says no."""
        if now is not None:
            now = np.asarray(now, float)[:5]
            if np.abs(p.q[0] - now).max() <= self.guards.start:      # the last bit to its start is part of it
                p = Path(np.r_[0.0, p.t - p.t[0] + 1e-3], np.vstack([now, p.q]), p.name)
        f = pace(p, Caps.slow(speed))
        self.guards.require(f, now, grip)
        return f

    def follow(self, p: Path, speed: float = 1.0, what: str = "", stop_after: float | None = None) -> Report:
        """Follow a joint path, slowly, watched all the way. ``stop_after``: stop on purpose after that many seconds."""
        what = what or p.name or "path"
        s = self.read()
        if self.go or self.trouble:
            self._ready(s)
        fine = self.prepare(p, speed, s.q, float(s.q[5]))
        low = float(self.guards.lowest(fine.q, float(s.q[5]))[0].min())
        rep = Report(what, False, fine.seconds, lowest_mm=1000 * low)
        self.log("plan", name=what, seconds=fine.seconds, lowest_mm=1000 * low, start=fine.q[0], end=fine.q[-1])
        if len(fine.t) < 2:
            self.say(f"{what}: already there")
            return rep
        if not self.go:
            self.say(str(rep))
            return rep
        # what the motors hold and where the arm is differ by its own weight: keep that, so it doesn't dip at the start
        goal = self.angles.to_q(self._goals)
        lift = goal[:5] - s.q[:5]
        if np.abs(lift).max() > 2 * LIFT:
            raise ArmError("the arm isn't where its motors want it: is it leaning on something, or held?")
        lift = np.clip(lift, -LIFT, LIFT)
        self._grip = float(goal[5])
        self._moving, t0 = True, self.clock.now()
        try:
            lift = self._stream(fine, lift, Caps.slow(speed), rep, low, stop_after)
            self._settle(fine.q[-1], lift, Caps.slow(speed), rep, low)
        except BaseException as e:
            self.log("trouble", error=repr(e))
            self._halt(str(e) or type(e).__name__, push=isinstance(e, Pushing))
            rep.sent, rep.took_s = True, self.clock.now() - t0
            if isinstance(e, _OnPurpose):
                return rep
            raise
        finally:
            self._moving = False
        rep.sent, rep.took_s = True, self.clock.now() - t0
        self.log("done", motion=rep.what, **{k: v for k, v in rep.__dict__.items() if k != "what"})
        self.say(str(rep))
        return rep

    def _stream(self, fine: Path, lift, caps: Caps, rep: Report, low: float, stop_after):
        at, last, n = 0.0, self.clock.now(), 0
        self._behind, self._push = 0.0, 0.0
        while True:
            now = self.clock.now()
            at = min(at + min(now - last, 2 * PERIOD), fine.seconds)     # this PC stuttered: the path waits for it
            dt, last = now - last, now
            want = fine.at(at)
            self._order(np.r_[want + lift, self._grip], 1.6 * caps.joint)
            s = self.read()
            self._watch(s, want, min(dt, 0.1), rep, low)
            if n % 5 == 0:
                self.log("at", at=round(at, 2), want=want, q=s.q, load=s.load, volts=s.volts)
            n += 1
            if stop_after is not None and at >= stop_after:
                raise _OnPurpose("stopped on purpose")
            if at >= fine.seconds:
                return lift
            self.clock.sleep(max(0.0, PERIOD - (self.clock.now() - now)))

    def _watch(self, s: State, want, dt: float, rep: Report, low: float):
        """One look at the arm while it moves. Raises if it must stop."""
        if _stop_mark() != self._stop0:
            raise ArmError("somebody asked every arm to stop")
        if s.warnings:
            raise ArmFault(", ".join(s.warnings))
        if not s.on.all():
            raise ArmFault("a motor went off by itself: " + ", ".join(n for n, x in zip(NAMES, s.on) if not x))
        if s.hottest >= TOO_HOT:
            raise ArmFault(f"{NAMES[int(s.heat.argmax())]} is at {s.hottest:.0f} C, too hot; at 70 it lets go by itself")
        if s.volts < SUPPLY[self.kind][0] - SAG:
            raise ArmFault(f"the supply dropped to {s.volts:.1f} V")
        off = np.abs(s.q[:5] - want)
        k = int(off.argmax())
        rep.behind_deg = max(rep.behind_deg, off[k] / DEG)
        rep.load = max(rep.load, float(np.abs(s.load[:5]).max()))
        self._behind = self._behind + dt if off[k] > OFF_PATH else 0.0
        if self._behind > BEHIND:
            raise Pushing(f"{NAMES[k]} is {off[k] / DEG:.0f} deg behind: something is in the way, or somebody holds it")
        caps = np.array([self._cap(i, CAP) for i in IDS[:5]])
        over = np.abs(s.load[:5]) > 0.93 * caps
        self._push = self._push + dt if over.any() else 0.0
        if self._push > PUSHING:
            raise Pushing(f"{NAMES[int(over.argmax())]} pushes with all it may use: something is in the way")
        h = float(self.guards.lowest(s.q[:5], float(s.q[5]))[0][0])
        if h < low - TOO_LOW:
            raise ArmError(f"it's too low: {1000 * h:.0f} mm above the table")

    def _settle(self, goal, lift, caps: Caps, rep: Report, low: float):
        """At the end, bring each joint onto its goal: the motors alone stop a little short, under the arm's weight."""
        t0, since = self.clock.now(), None
        self._behind = self._push = 0.0
        while True:
            self._order(np.r_[goal + lift, self._grip], 1.6 * caps.joint)
            self.clock.sleep(PERIOD)
            s = self.read()
            self._watch(s, goal, PERIOD, rep, low)
            off = goal - s.q[:5]
            el = self.clock.now() - t0
            if s.still:
                since = since if since is not None else self.clock.now()
                if self.clock.now() - since > 0.12:
                    if np.abs(off).max() < AT_GOAL or el > 2.0:
                        break
                    lift = np.clip(lift + 0.7 * off, -LIFT, LIFT)
                    since = None
            else:
                since = None
            if el > 4.0:
                break
        rep.end_off_deg = float(np.abs(off).max()) / DEG
        rep.tip_off_mm = 1000 * float(np.linalg.norm(model.point(s.q[:5]) - model.point(goal)))
        if np.abs(off).max() > MISSED:
            raise ArmError(f"it stopped {np.abs(off).max() / DEG:.1f} deg before the end")

    def _halt(self, why: str, push: bool = False):
        """Stop, and hold. ``push``: it leans on something, so the motors take the place they're at as their goal and stop
        pushing. A second Ctrl+C doesn't cut this short."""
        with _deaf():
            self.say(f"STOPPING: {why}")
            try:
                self.hold(push)
            except ArmError as e:
                self.log("stop failed", error=str(e))
                self.say(f"!! This PC can't reach the arm any more ({e}). Its motors hold the last pose they were given, at most "
                         "a fraction of a second ahead. To let it go: hold it, then pull its power plug")
            finally:
                self._moving = False

    def hold(self, relax: bool = False) -> dict:
        """Stop where it is, now, and hold. Always allowed, ``go`` or not. Returns how far it still went."""
        s = self.read()
        if not s.on.any():
            return {"deg": 0.0, "s": 0.0}
        t0, before = self.clock.now(), s
        goal = self.angles.to_q(self._goals) if self._sent is None else self._sent.copy()
        self._order(np.r_[s.q[:5] if relax else goal[:5], goal[5]], 20 * DEG)
        since = None
        while self.clock.now() - t0 < 2.0:
            self.clock.sleep(PERIOD)
            s = self.read()
            since = (since if since is not None else self.clock.now()) if s.still else None
            if since is not None and self.clock.now() - since > 0.1:
                break
        out = {"s": round(self.clock.now() - t0, 2), "deg": round(float(np.abs(s.q - before.q)[:5].max()) / DEG, 2),
               "tip_mm": round(1000 * float(np.linalg.norm(model.point(s.q[:5]) - model.point(before.q[:5]))), 1),
               "still": s.still, "on": bool(s.on.all())}
        self.log("held", **out)
        self.last_stop = out
        self.say(f"it stands still and holds; it went on for {out['deg']:.1f} deg, {out['tip_mm']:.0f} mm at the fingertips"
                 if s.still else "!! it still moves: hold it and pull its power plug")
        return out

    stop = hold

    # ---- named moves -------------------------------------------------------------------------------------------------
    def go_to(self, q, speed: float = 1.0, what: str = "") -> Report:
        """Straight in joint angles to a pose."""
        return self.follow(line(self.read().q[:5], np.asarray(q, float)[:5], what), speed, what)

    def _by_steps(self, ways, speed, what) -> Report:
        s = self.read()
        why = None
        for w in ways:
            p = through([s.q[:5], *w], what)
            try:
                self.prepare(p, speed, s.q, float(s.q[5]))
            except Refused as e:
                why = why or e
                continue
            return self.follow(p, speed, what)
        raise Refused(f"no safe way {what} from here ({why}). Hold it, 'off --held', fold it by hand, 'on', then again")

    def home(self, speed: float = 1.0) -> Report:
        """The sim's Home: upright over its base. Straight there, or up through 'ready' first."""
        turned = np.r_[self.read().q[0], READY[1:]]
        return self._by_steps([[model.HOME], [turned, READY, UNFOLD, model.HOME]], speed, "to Home")

    def rest(self, speed: float = 1.0) -> Report:
        """Folded on itself: from there the motors can go off."""
        turned = np.r_[self.read().q[0], READY[1:]]
        return self._by_steps([[model.HOME, model.REST], [model.REST], [turned, READY, UNFOLD, model.HOME, model.REST]], speed,
                              "to rest")

    def joint(self, which, degrees: float, speed: float = 1.0, stop_after: float | None = None) -> Report:
        """Turn one joint, 1 to 5 or by name, by a few degrees from where it is."""
        n = NAMES[int(which) - 1] if str(which) in "12345" else str(which)
        if n not in NAMES[:5]:
            raise Refused(f"no joint called {which}: 1 to 5, or {', '.join(NAMES[:5])}")
        q = self.read().q[:5]
        to = q.copy()
        to[NAMES.index(n)] += degrees * DEG
        what = f"{n} by {degrees:+.0f} deg"
        return self.follow(line(q, to, what), speed, what, stop_after)

    def gripper(self, angle: float, speed: float = 60 * DEG, wait: float = 4.0) -> dict:
        """The gripper to an angle (rad), gently. Returns where it stopped, and if it holds something."""
        lo, hi = self.guards.lo[5], self.guards.hi[5]
        if not lo - 1 * DEG <= angle <= hi:
            raise Refused(f"the gripper goes from {lo / DEG:.0f} to {hi / DEG:.0f} deg, not {angle / DEG:.0f}")
        s = self.read()
        what = f"gripper to {1000 * model.width(angle):.0f} mm"
        if not self.go:
            self.say(f"{what}: NOT sent (no --go)")
            return {"sent": False}
        self._ready(s)
        goal = self.angles.to_q(self._goals)
        closing = angle < s.q[5]
        self._moving = True
        try:
            t0, since, dt = self.clock.now(), None, PERIOD
            while True:
                self._order(np.r_[goal[:5], angle], speed)
                self.clock.sleep(dt)
                s = self.read()
                rep = Report(what, True, 0.0)
                self._behind = self._push = 0.0
                self._watch(s, s.q[:5], dt, rep, -np.inf)
                el = self.clock.now() - t0
                quiet = abs(s.dq[5]) < 3 * DEG and el > 0.25
                since = (since if since is not None else self.clock.now()) if quiet else None
                if abs(s.q[5] - angle) < 1.0 * DEG or (since is not None and self.clock.now() - since > 0.3) or el > wait:
                    break
            holds = bool(closing and s.q[5] > angle + 3 * DEG)
            if holds:                                    # keep a small squeeze, not all of it: the motor would cook
                self._order(np.r_[goal[:5], s.q[5] - 5 * DEG], speed, grip_cap=GRIP_HOLD)
        except BaseException as e:
            self._halt(str(e) or type(e).__name__)
            raise
        finally:
            self._moving = False
        out = {"sent": True, "at_deg": round(float(s.q[5]) / DEG, 1), "mm": round(1000 * model.width(s.q[5]), 1), "holds": holds,
               "s": round(el, 1)}
        self.log("gripper", asked=angle / DEG, **out)
        self.say(f"{what}: stopped at {out['mm']:.0f} mm" + (": it holds something" if holds else ""))
        return out
