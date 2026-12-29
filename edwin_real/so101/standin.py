"""A pretend SO-101: six motors that speak the real ones' protocol, over a socket (or a pseudo-terminal on Linux).

    with StandIn() as s:
        Arm(s.port, ...)

It has what can go wrong with a real one: motors that are off let the arm fall, a motor switched on jumps to its old goal,
a wall can be in the way, a block between the fingers, a cable that comes out, a motor that goes silent, noise on the line,
heat, a weak supply. What it doesn't have: real friction, play, and a printed arm that bends. ``sag`` stands for a bit of that.

Time: ``Clock`` is the wall clock; ``FastClock`` jumps ahead whenever somebody waits, so a 40 s move takes under a second.
"""

from __future__ import annotations

import os
import socket
import threading

import numpy as np

from edwin_real.so101 import model
from edwin_real.so101.bus import KEPT, MODEL, REG, STEPS, Clock, signed, unsigned

DEG = model.DEG
FALL = 80.0                  # deg/s: how fast it drops with its motors off
LIMP = np.array([np.nan, -100.0, 96.8, 95.0, np.nan, np.nan])            # deg: where it drops to, leaning back...
LIMP_AHEAD = np.array([np.nan, 100.0, 60.0, 95.0, np.nan, np.nan])       # ... or ahead


class FastClock:
    """Time that only passes when somebody waits. ``at(t, f)``: do ``f`` when it gets there."""

    def __init__(self):
        self.t, self._todo = 0.0, []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float):
        self.t += max(0.0, s)
        while self._todo and self._todo[0][0] <= self.t:
            self._todo.pop(0)[1]()

    def at(self, t: float, f):
        self._todo = sorted([*self._todo, (t, f)], key=lambda x: x[0])


class StandIn:
    def __init__(self, q=None, clock=None, way=None, zero=None, calibrated: bool = True, volts: float = 5.0,
                 sag: float = 1.0, block: float | None = None, on: bool = False, pty: bool = False, travel_extra=0.0):
        """``q``: where it stands (rad, 5 or 6). ``way``, ``zero``: how its motors are really mounted (steps at the sim's
        zero). ``travel_extra``: deg its stops are farther apart than in the drawings, on the high side. ``block``: how
        wide the thing between its fingers is (m)."""
        self.clock = clock or Clock()
        self.way = np.ones(6) if way is None else np.asarray(way, float)
        q = np.asarray(model.REST if q is None else q, float)
        self.q = np.array([*q, model.CLOSED]) if len(q) == 5 else q.copy()          # the truth, rad
        self.v = np.zeros(6)
        self.sag, self.block, self.held = sag, block, False
        self.walls: dict[int, tuple[float, float]] = {}      # {joint 0..5: (lowest, highest)} rad: something's in the way
        self.silent: set[int] = set()
        self.noise = 0.0                                     # part of the answers that arrive broken
        self.heat = np.full(6, 31.0)
        self.lo, self.hi = model.LO.copy(), model.HI + np.asarray(travel_extra) * DEG
        self._rng = np.random.default_rng(0)
        self.mem = [bytearray(90) for _ in range(6)]
        self.writes: list[tuple[int, int, bytes]] = []       # everything it was told: (motor, address, bytes)
        # the encoder's own steps at the sim's zero, before any offset
        raw = np.array([1500.0, 2300.0, 1900.0, 2600.0, 2047.0, 2200.0]) if zero is None else np.asarray(zero, float)
        self.raw = raw
        for k in range(6):
            for n, v in {"firmware_major": 3, "firmware_minor": 10, "model": MODEL, "id": k + 1, "min_limit": 0,
                         "max_limit": STEPS - 1, "max_temperature": 70, "max_voltage": 80 if volts < 9 else 140,
                         "min_voltage": 40, "max_torque": 1000, "p": 16, "offset": 0, "protective_torque": 20,
                         "protection_time": 200, "overload_torque": 80, "torque_limit": 1000, "lock": 1,
                         "voltage": round(10 * volts)}.items():
                self._set(k, n, v)
            if calibrated:
                a, b = sorted(self.raw[k] + self.way[k] * np.array([self.lo[k], self.hi[k]]) / (2 * np.pi) * STEPS)
                mid = 0.5 * (a + b)
                off = int(round(mid)) - (STEPS // 2 - 1)
                self._set(k, "offset", off)
                self._set(k, "min_limit", int(np.ceil(a - off)))
                self._set(k, "max_limit", int(np.floor(b - off)))
        model.weight_torque(self.q[:5])                      # loads the model now, not while a motor should be answering
        self._over = np.zeros(6)
        self._last = self.clock.now()
        self.lock = threading.RLock()
        self._conn = None
        self._stop = False
        self._pty = pty
        if on:
            for k in range(6):
                self._set(k, "goal", self._steps(k))
                self._set(k, "goal_speed", 400)
                self._set(k, "torque_on", 1)

    # ---- its memory --------------------------------------------------------------------------------------------------
    def _get(self, k, name) -> int:
        a, n, bit = REG[name]
        return signed(int.from_bytes(self.mem[k][a:a + n], "little"), bit)

    def _set(self, k, name, v):
        a, n, bit = REG[name]
        self.mem[k][a:a + n] = unsigned(int(v), bit).to_bytes(n, "little")

    def _steps(self, k) -> int:
        """What the motor reports: its encoder, less its offset, within a turn."""
        enc = self.raw[k] + self.way[k] * self.q[k] / (2 * np.pi) * STEPS
        return int(round(enc - self._get(k, "offset"))) % STEPS

    def _angle(self, k, steps) -> float:
        """The joint angle at which the motor reports these steps, the one nearest to where it is: a turn is a turn."""
        q = self.way[k] * (steps + self._get(k, "offset") - self.raw[k]) * 2 * np.pi / STEPS
        return q

    # ---- the world ---------------------------------------------------------------------------------------------------
    def hand(self, q):
        """Somebody puts the arm there and holds it (its motors must be off)."""
        with self.lock:
            q = np.asarray(q, float)
            self.q[:len(q)] = q
            self.v[:] = 0
            self.held = True

    def let_go(self):
        self.held = False

    def step(self):
        """Bring the motors up to now."""
        t = self.clock.now()
        while self._last < t - 1e-9:
            dt = min(0.004, t - self._last)
            self._last += dt
            self._tick(dt)
        for k in range(6):
            self._set(k, "speed", int(self.way[k] * self.v[k] / (2 * np.pi) * STEPS))
            self._set(k, "position", self._steps(k))
            self._set(k, "temperature", int(self.heat[k]))
            self._set(k, "moving", int(abs(self.v[k]) > 0.01))

    def _tick(self, dt):
        w = model.weight_torque(self.q[:5])[0]
        volts = 0.1 * self._get(0, "voltage")
        stall = 1.91 * volts / 7.4 if self._get(0, "max_voltage") < 100 else 2.94 * volts / 12
        limp = LIMP if self.q[1] < 0 else LIMP_AHEAD
        for k in range(6):
            lo, hi = self.walls.get(k, (-np.inf, np.inf))
            lo, hi = max(lo, self.lo[k]), min(hi, self.hi[k])
            if k == 5 and self.block:
                lo = max(lo, model.angle_for(self.block))
            need = abs(w[k]) / stall if k < 5 else 0.0            # part of its strength that the weight takes
            on = self._get(k, "torque_on") == 1
            cap = min(self._get(k, "torque_limit"), self._get(k, "max_torque")) / 1000
            if self._over[k] < 0:                                  # its own protection has given up
                cap = min(cap, self._get(k, "protective_torque") / 100)
            if not on or cap < need:
                load = 0.0 if not on else cap
                if self.held or np.isnan(limp[k]):
                    self.v[k] = 0
                else:
                    d = limp[k] * DEG - self.q[k]
                    self.v[k] = np.sign(d) * min(FALL * DEG, abs(d) / dt)
            else:
                g = min(max(self._get(k, "goal"), self._get(k, "min_limit")), self._get(k, "max_limit"))
                want = self._angle(k, g) + (self.sag * DEG * w[k] / 0.6 if k < 5 else 0.0)
                top = abs(self._get(k, "goal_speed")) * 2 * np.pi / STEPS or 6.0
                v = np.clip(25.0 * (want - self.q[k]), -top, top)
                dv = 60.0 * dt
                self.v[k] = np.clip(v, self.v[k] - dv, self.v[k] + dv)
                load = need
                nxt = self.q[k] + self.v[k] * dt
                if nxt < lo - 1e-9 or nxt > hi + 1e-9:
                    load = cap if abs(want - np.clip(nxt, lo, hi)) > 1.0 * DEG else need
                self._over[k] = self._over[k] + dt if 100 * load > self._get(k, "overload_torque") else 0.0
                if self._over[k] * 100 > self._get(k, "protection_time"):
                    self._over[k] = -1.0
            old = self.q[k]
            self.q[k] = np.clip(old + self.v[k] * dt, min(lo, old), max(hi, old))
            if self.q[k] == old:
                self.v[k] = 0.0 if abs(self.v[k]) < 1e-3 or old in (lo, hi) else self.v[k]
            sign = 1 << 10 if k < 5 and w[k] < 0 else 0
            a, n, _ = REG["load"]
            self.mem[k][a:a + n] = (int(round(1000 * load)) | sign).to_bytes(n, "little")

    def flags(self, k) -> int:
        f = 0
        v = self._get(k, "voltage")
        if v > self._get(k, "max_voltage") or v < self._get(k, "min_voltage"):
            f |= 1
        if self.heat[k] >= self._get(k, "max_temperature"):
            f |= 4
        if self._over[k] < 0:
            f |= 32
        return f

    # ---- the line ----------------------------------------------------------------------------------------------------
    def _reply(self, k, data=b"") -> bytes:
        if k + 1 in self.silent:
            return b""
        body = bytes([k + 1, len(data) + 2, self.flags(k)]) + data
        out = b"\xff\xff" + body + bytes([~sum(body) & 0xFF])
        if self.noise and self._rng.random() < self.noise:
            out = out[:-1] + bytes([out[-1] ^ 0x55])
        return out

    def _write(self, k, at, data):
        self.writes.append((k + 1, at, bytes(data)))
        if k + 1 in self.silent:
            return
        a = REG["torque_on"][0]
        if at < KEPT and self.mem[k][REG["lock"][0]] == 1:
            pass                                             # taken, but gone when the power goes: the same from here
        self.mem[k][at:at + len(data)] = data
        if at <= a < at + len(data) and self._get(k, "torque_on") == 0:
            self._over[k] = 0.0

    def _message(self, i, op, p) -> bytes:
        with self.lock:
            self.step()
            if op == 0x01:                                   # are you there?
                return b"".join(self._reply(k) for k in range(6) if i in (k + 1, 0xFE))
            if op == 0x02 and 1 <= i <= 6:
                return self._reply(i - 1, bytes(self.mem[i - 1][p[0]:p[0] + p[1]]))
            if op == 0x03 and 1 <= i <= 6:
                self._write(i - 1, p[0], p[1:])
                return self._reply(i - 1)
            if op == 0x82:                                   # read several
                return b"".join(self._reply(j - 1, bytes(self.mem[j - 1][p[0]:p[0] + p[1]])) for j in p[2:] if 1 <= j <= 6)
            if op == 0x83:                                   # write several: nobody answers
                n = p[1] + 1
                for o in range(2, len(p), n):
                    if 1 <= p[o] <= 6:
                        self._write(p[o] - 1, p[0], p[o + 1:o + n])
            return b""

    def _feed(self, buf: bytearray) -> bytes:
        out = b""
        while len(buf) >= 6:
            if buf[0] != 0xFF or buf[1] != 0xFF:
                del buf[0]
                continue
            n = buf[3] + 4
            if len(buf) < n:
                break
            m = bytes(buf[:n])
            del buf[:n]
            if ~sum(m[2:-1]) & 0xFF == m[-1]:
                out += self._message(m[2], m[4], m[5:-1])
        return out

    def __enter__(self):
        if self._pty:
            import tty

            self._fd, self._slave = os.openpty()
            tty.setraw(self._slave)
            self.port = os.ttyname(self._slave)
        else:
            self._srv = socket.create_server(("127.0.0.1", 0))
            self.port = f"socket://127.0.0.1:{self._srv.getsockname()[1]}"
        self._th = threading.Thread(target=self._serve, daemon=True)
        self._th.start()
        if isinstance(self.clock, Clock):                    # it lives between two questions too, or the next answer is late
            threading.Thread(target=self._live, daemon=True).start()
        return self

    def _live(self):
        while not self._stop:
            with self.lock:
                self.step()
            self.clock.sleep(0.02)

    def __exit__(self, *_):
        self._stop = True
        self.cut()
        if self._pty:
            os.close(self._slave)
        else:
            self._srv.close()

    def cut(self):
        """The USB cable comes out. The motors keep their power."""
        c, self._conn = self._conn, None
        if c is not None:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            c.close()

    def _serve(self):
        while not self._stop:
            buf = bytearray()
            try:
                if self._pty:
                    while not self._stop:
                        buf += os.read(self._fd, 512)
                        r = self._feed(buf)
                        if r:
                            os.write(self._fd, r)
                    return
                c, _ = self._srv.accept()
                c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._conn = c
                while True:
                    x = c.recv(512)
                    if not x:
                        break
                    buf += x
                    r = self._feed(buf)
                    if r:
                        c.sendall(r)
            except OSError:
                if self._pty or self._stop:
                    return
