"""What's on the SO-101s' USB boards: read only. Asks each of the six motors for its angle, voltage and temperature, in
the motors' own language (Feetech STS). It has no way to turn a motor on or to move one: that's ``so101/``.
"""

from __future__ import annotations

import glob
import os
import select
import time
from dataclasses import dataclass

CHIPS = {"1a86:55d3": "CH343", "1a86:7523": "CH340"}
MOTORS = range(1, 7)
VOLTS = ((4.5, 8.6, "7.4 V"), (9.5, 13.2, "12 V"))        # what a healthy arm of each kind reads (the 7.4 V motors are
#                                                           often fed 5 V). A guess
HOT = 60                                                  # deg C


@dataclass
class Board:
    dev: str                     # /dev/ttyACM0
    chip: str                    # 1a86:55d3
    serial: str                  # its serial number, or the USB socket it's in when it has none (CH340)
    by_socket: bool = False


@dataclass
class Motor:
    id: int
    angle: int                   # 0 to 4095, a whole turn
    volts: float
    celsius: int
    error: int = 0


def find(sys: str = "/sys/class/tty") -> list[Board]:
    out = []
    for t in sorted(glob.glob(f"{sys}/ttyACM*") + glob.glob(f"{sys}/ttyUSB*")):
        d = os.path.realpath(f"{t}/device")
        while len(d) > 5 and not os.path.exists(f"{d}/idVendor"):
            d = os.path.dirname(d)
        if len(d) <= 5:
            continue

        def read(k):
            return open(f"{d}/{k}").read().strip() if os.path.exists(f"{d}/{k}") else ""

        chip = f"{read('idVendor')}:{read('idProduct')}"
        if chip in CHIPS:
            s = read("serial")
            out.append(Board("/dev/" + os.path.basename(t), chip, s or f"socket {os.path.basename(d)}", not s))
    return out


def request(motor: int, address: int, count: int) -> bytes:
    """The one message this file can send: "read"."""
    body = bytes([motor, 4, 2, address, count])
    return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])


def answer(buf: bytes, motor: int, count: int) -> tuple[int, bytes] | None:
    """(error, data) of the motor's answer somewhere in ``buf``, or None."""
    head = bytes([0xFF, 0xFF, motor, count + 2])
    k = buf.find(head)
    while k >= 0:
        m = buf[k:k + count + 6]
        if len(m) == count + 6 and (~sum(m[2:-1]) & 0xFF) == m[-1]:
            return m[4], m[5:-1]
        k = buf.find(head, k + 1)
    return None


def look(dev: str, wait: float = 0.05, tries: int = 3) -> list[Motor]:
    """The motors that answer on this board. Raises ``OSError`` if the board can't be opened."""
    import termios

    fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        a = termios.tcgetattr(fd)
        a[0] = a[1] = a[3] = 0                                   # raw
        a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        a[4] = a[5] = termios.B1000000
        termios.tcsetattr(fd, termios.TCSANOW, a)
        out = []
        for m in MOTORS:
            for _ in range(tries):
                termios.tcflush(fd, termios.TCIOFLUSH)
                os.write(fd, request(m, 56, 8))
                buf, end, got = b"", time.time() + wait, None
                while got is None and (left := end - time.time()) > 0:
                    if select.select([fd], [], [], left)[0]:
                        buf += os.read(fd, 64)
                        got = answer(buf, m, 8)
                if got:
                    e, d = got
                    out.append(Motor(m, d[0] | d[1] << 8, d[6] / 10, d[7], e))
                    break
        return out
    finally:
        os.close(fd)


class PretendBoard:
    """A board with motors, on paper: a serial line this program answers itself. ``motors``: the ones that answer."""

    def __init__(self, serial: str, motors=tuple(MOTORS), volts: float = 7.4, celsius: int = 30):
        self.serial, self.motors, self.volts, self.celsius = serial, set(motors), volts, celsius
        self.other = 0                                           # messages that weren't "read"

    def __enter__(self) -> Board:
        import pty
        import threading
        import tty

        self.fd, self.slave = pty.openpty()
        tty.setraw(self.slave)
        self.on = True
        self.th = threading.Thread(target=self._live, daemon=True)
        self.th.start()
        return Board(os.ttyname(self.slave), "1a86:55d3", self.serial)

    def __exit__(self, *_):
        self.on = False
        self.th.join(1)
        os.close(self.fd)
        os.close(self.slave)
        return False

    def _live(self):
        buf = b""
        while self.on:
            if not select.select([self.fd], [], [], 0.05)[0]:
                continue
            buf += os.read(self.fd, 64)
            while len(buf) >= 8:
                m, buf = buf[:8], buf[8:]
                if m[4] != 2:
                    self.other += 1
                    continue
                if m[2] in self.motors:
                    pos = 2048
                    d = bytes([m[2], 10, 0, pos & 255, pos >> 8, 0, 0, 0, 0, round(10 * self.volts), self.celsius])
                    os.write(self.fd, b"\xff\xff" + d + bytes([~sum(d) & 0xFF]))
