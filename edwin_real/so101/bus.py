"""The six motors on their serial line: Feetech's own small library (``scservo_sdk``), and what it leaves out.

Why not LeRobot: it brings PyTorch and more for a protocol of five messages. Its calibration is what people know, so its
file format and its way of doing it are kept (``angles.py``). LeRobot itself talks through this same library.

What is added here: the motors' own warnings, which the library drops when it reads all six at once; a missed answer asked
again; one program at a time on a port; errors in our words; and a port that can be a socket, for the stand-in.
"""

from __future__ import annotations

import os
import socket
import time

import scservo_sdk as scs
import serial
from scservo_sdk.port_handler import PortHandler

from edwin_real.driver import ArmError, LinkLost

BAUD = 1_000_000
MODEL = 777                  # STS3215, both the 7.4 V and the 12 V kind
STEPS = 4096                 # per turn
ANSWER = 40.0                # ms a motor may take to answer, on top of the bytes' own time (LeRobot: 50)

# name: (address, bytes, sign bit or None). Under 40: kept when the power goes, and locked while LOCK is 1.
REG = {
    "firmware_major": (0, 1, None), "firmware_minor": (1, 1, None), "model": (3, 2, None), "id": (5, 1, None),
    "min_limit": (9, 2, None), "max_limit": (11, 2, None), "max_temperature": (13, 1, None),
    "max_voltage": (14, 1, None), "min_voltage": (15, 1, None), "max_torque": (16, 2, None), "p": (21, 1, None),
    "offset": (31, 2, 11), "mode": (33, 1, None), "protective_torque": (34, 1, None), "protection_time": (35, 1, None),
    "overload_torque": (36, 1, None),
    "torque_on": (40, 1, None), "acceleration": (41, 1, None), "goal": (42, 2, 15), "goal_time": (44, 2, None),
    "goal_speed": (46, 2, 15), "torque_limit": (48, 2, None), "lock": (55, 1, None),
    "position": (56, 2, 15), "speed": (58, 2, 15), "load": (60, 2, 10), "voltage": (62, 1, None),
    "temperature": (63, 1, None), "status": (65, 1, None), "moving": (66, 1, None), "current": (69, 2, 15),
}
KEPT = 40                    # addresses under this one survive the power
WARN = {1: "the voltage is wrong", 2: "its angle sensor fails", 4: "too hot", 8: "too much current", 32: "overloaded"}


def warnings(bits: int) -> list[str]:
    out = [w for b, w in WARN.items() if bits & b]
    rest = bits & ~sum(WARN)
    return out + ([f"unknown warning {rest:#x}"] if rest else [])


def signed(v: int, bit: int | None) -> int:
    """Feetech writes a negative number as its size plus a sign bit."""
    return v if bit is None or not v & (1 << bit) else -(v & ((1 << bit) - 1))


def unsigned(v: int, bit: int | None) -> int:
    if v >= 0:
        return int(v)
    if bit is None or -v >= 1 << bit:
        raise ValueError(f"{v} can't be written there")
    return int(-v) | (1 << bit)


class Clock:
    """The wall clock. The stand-in has one that jumps ahead instead of waiting."""

    now = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)


class _Port(PortHandler):
    """The library's port: also a socket (``socket://``), locked to one program, and it waits instead of spinning."""

    def setupPort(self, baud):
        if self.is_open:
            self.closePort()
        if "://" in self.port_name:
            self.ser = serial.serial_for_url(self.port_name, baudrate=baud, timeout=0.002)
            self.ser._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)      # Linux waits 40 ms without it
        else:
            kw = {"exclusive": True} if os.name == "posix" else {}
            self.ser = serial.Serial(self.port_name, baudrate=baud, timeout=0.002, write_timeout=0.5, **kw)
        self.is_open = True
        self.ser.reset_input_buffer()
        self.tx_time_per_byte = 10_000.0 / baud
        return True

    def writePort(self, packet):
        """Every question starts on an empty line: a motor's late answer to the one before must not pass for this one's."""
        self.ser.reset_input_buffer()
        return super().writePort(packet)

    def setPacketTimeout(self, n):
        self.packet_start_time = self.getCurrentTime()
        self.packet_timeout = self.tx_time_per_byte * (n + 3) + ANSWER


class Bus:
    def __init__(self, port: str, baud: int = BAUD):
        self.name = port
        self.port, self.ph = _Port(port), scs.PacketHandler(0)
        self.port.baudrate = baud
        self.link = False
        self.missed = 0                          # answers that had to be asked again

    def open(self):
        try:
            self.port.openPort()
        except (OSError, ValueError) as e:
            why = str(e)
            if "ermission" in why or "Access is denied" in why:
                why += " (another program has it, or this user may not use serial ports: the root script fixes that)"
            elif "exclusively lock" in why or "BlockingIOError" in why:
                why = "another program has it open"
            raise LinkLost(f"can't open {self.name}: {why}") from e
        self.link = True
        return self

    def close(self):
        self.link = False
        if self.port.ser is not None:
            try:
                self.port.closePort()
            except OSError:
                pass

    def _do(self, f, *a):
        """One call to the library. A cable that comes out raises there: say it in our words, and leave it for good."""
        if not self.link:
            raise LinkLost("the link to the arm is down")
        try:
            return f(self.port, *a)
        except (OSError, TypeError) as e:      # pyserial: also TypeError when the port dies while it reads
            self.close()
            raise LinkLost(f"the cable or the board of {self.name} is gone ({e})") from e
        finally:
            self.port.is_using = False

    def _fresh(self, r: int):
        """An answer came broken, or not at all: before asking again, give the rest of it, or a late one, the time to come
        (``writePort`` then drops it). Asked again at once, a late answer passes for the new one, and the new one for the next."""
        self.missed += 1
        time.sleep(ANSWER / 1000 if r == scs.COMM_RX_TIMEOUT else 0.005)

    # ---- one motor ---------------------------------------------------------------------------------------------------
    def ping(self, i: int) -> int | None:
        """The motor's model number, or None if it doesn't answer."""
        try:
            return self.get(i, "model", 2)
        except LinkLost:
            if not self.link:                    # not one motor: the cable
                raise
            return None

    def get(self, i: int, name: str, tries: int = 3) -> int:
        at, size, bit = REG[name]
        for _ in range(tries):
            data, r, _e = self._do(self.ph.readTxRx, i, at, size)
            if r == scs.COMM_SUCCESS and len(data) == size:
                return signed(int.from_bytes(bytes(data), "little"), bit)
            self._fresh(r)
        raise LinkLost(f"motor {i} doesn't answer")

    def put(self, i: int, name: str, value: int, tries: int = 3):
        """Write, then read back: a setting that didn't arrive is an error, not a surprise later."""
        at, size, bit = REG[name]
        raw = unsigned(value, bit).to_bytes(size, "little")
        for _ in range(tries):
            r, _e = self._do(self.ph.writeTxRx, i, at, size, list(raw))
            if r != scs.COMM_SUCCESS:
                self._fresh(r)
            if self.get(i, name) == value:
                return
        raise ArmError(f"motor {i} doesn't take {name} = {value} (it keeps {self.get(i, name)})")

    # ---- all of them at once -----------------------------------------------------------------------------------------
    def get_all(self, ids, first: str, last: str, tries: int = 3) -> dict[int, tuple[dict[str, int], int]]:
        """{motor: ({register: value}, its warnings' bits)} for every register from ``first`` to ``last``."""
        at = REG[first][0]
        size = REG[last][0] + REG[last][1] - at
        names = [(n, a - at, s, b) for n, (a, s, b) in REG.items() if at <= a and a + s <= at + size]
        silent = None
        for _ in range(tries):
            out, silent = {}, None
            self._do(self.ph.syncReadTx, at, size, list(ids), len(ids))
            for i in ids:
                data, r, err = self._do(self.ph.readRx, i, size)
                if r != scs.COMM_SUCCESS or len(data) != size:
                    silent = i
                    break
                b = bytes(data)
                out[i] = ({n: signed(int.from_bytes(b[o:o + s], "little"), bit) for n, o, s, bit in names}, err)
            if silent is None:
                return out
            self._fresh(r)
        raise LinkLost(f"motor {silent} doesn't answer any more")

    def put_all(self, first: str, rows: dict[int, bytes]):
        """The same registers of several motors in one message, all at the same time. Nobody answers it."""
        n = {len(v) for v in rows.values()}
        if len(n) != 1:
            raise ValueError("every motor gets as many bytes")
        flat = [x for i, v in rows.items() for x in (i, *v)]
        self._do(self.ph.syncWriteTxOnly, REG[first][0], n.pop(), flat, len(flat))
