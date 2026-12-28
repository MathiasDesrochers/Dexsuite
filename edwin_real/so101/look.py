"""What's plugged in: the SO-101 boards, and for each its six motors, their supply, their heat. Reads only, moves nothing.

``boards()`` and ``look(port)`` are for ``python -m edwin_real doctor`` too.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from edwin_real.driver import ArmError
from edwin_real.so101 import model
from edwin_real.so101.angles import NAMES, Angles, read_motors, travel_problems
from edwin_real.so101.bus import MODEL, Bus, warnings

CHIPS = {(0x1A86, 0x55D3): "CH343", (0x1A86, 0x7523): "CH340"}


@dataclass
class Board:
    port: str
    serial: str                      # empty on some CH340 boards
    chip: str


@dataclass
class Seen:
    port: str
    ok: bool = True
    arm: int | None = None           # which arm this PC knows it as
    volts: float = float("nan")
    lines: list[str] = field(default_factory=list)       # what's there and what's wrong, in plain words

    def bad(self, text: str):
        self.ok = False
        self.lines.append(text)


def boards() -> list[Board]:
    """On Linux ``edwin_real.boards`` finds them: a board without a serial number is known by its USB socket there, and the
    seats are kept by that name."""
    import os

    if os.name == "posix":
        from edwin_real import boards as b

        return [Board(x.dev, x.serial, b.CHIPS[x.chip]) for x in b.find()]
    from serial.tools import list_ports

    return [Board(p.device, p.serial_number or "", CHIPS[(p.vid, p.pid)]) for p in
            sorted(list_ports.comports(), key=lambda p: p.device) if (p.vid, p.pid) in CHIPS]


def port_of(seat: int) -> str:
    """Where the arm of this seat is plugged in, by its board's serial number (``edwin_real.seats``)."""
    from edwin_real import seats

    want = seats.serial_at("so101", seat)
    if want is None:
        raise ArmError(f"no SO-101 has seat {seat} yet: plug it in alone, then './edwin seat {seat} --so101'")
    port = next((b.port for b in boards() if b.serial == want), None)
    if port is None:
        raise ArmError(f"the SO-101 of seat {seat} isn't plugged in (board {want})")
    return port


def board_of(port: str) -> str:
    """The serial number of the board on this port, also when the port is one of udev's names."""
    import os

    real = os.path.realpath(port) if port.startswith("/dev/") else port
    return next((b.serial for b in boards() if real in (b.port, os.path.realpath(b.port))), "")


def arm_of(serial: str) -> int | None:
    from edwin_real import seats

    return seats.seat_of("so101", serial) if serial else None


def look(port: str, serial: str = "") -> Seen:
    """One arm, read without a single write. Never raises: what's wrong is in ``lines``."""
    from edwin_real.so101.driver import HOT, SUPPLY

    s = Seen(port, arm=arm_of(serial))
    bus = Bus(port)
    try:
        bus.open()
        found = {i: bus.ping(i) for i in model.IDS}
        gone = [i for i, m in found.items() if m is None]
        if len(gone) == 6:
            s.bad("the board is there but no motor answers: plug in the arm's own power supply")
            return s
        for i in gone:
            s.bad(f"motor {i} ({NAMES[i - 1]}) doesn't answer: push in its cable, and the one before it")
        for i, m in found.items():
            if m not in (None, MODEL):
                s.bad(f"motor {i} isn't an STS3215 (it says {m})")
        if gone:
            return s
        r = bus.get_all(model.IDS, "torque_on", "current")
        kind = "7.4 V" if bus.get(1, "max_voltage") < 100 else "12 V"
        lo, hi = SUPPLY[kind]
        s.volts = min(v["voltage"] for v, _ in r.values()) / 10
        s.lines.append(f"six motors answer, {kind} kind, supply {s.volts:.1f} V")
        if s.volts > hi:
            s.bad(f"{s.volts:.1f} V is too much for {kind} motors: UNPLUG THE POWER NOW, it's the wrong supply")
        elif s.volts < lo:
            s.bad(f"{s.volts:.1f} V is too little for {kind} motors: wrong or weak supply")
        hot = max(v["temperature"] for v, _ in r.values())
        if hot >= HOT:
            s.bad(f"a motor is at {hot} C: let it cool")
        for i, (_, bits) in r.items():
            for w in warnings(bits):
                s.bad(f"motor {i} ({NAMES[i - 1]}) says: {w}")
        on = [i for i, (v, _) in r.items() if v["torque_on"] == 1]
        s.lines.append("its motors are on: it holds its pose" if len(on) == 6 else "its motors are off: it's limp" if not on else
                       f"only motors {on} are on")
        motors = read_motors(bus)
        t = travel_problems(motors)
        if t:
            s.bad("; ".join(t) + ": it needs a calibration")
        else:
            s.lines.append("it holds a calibration that makes sense")
        a = Angles.load(s.arm) if s.arm else None
        if a is None:
            s.lines.append("this PC doesn't know its angles yet" if s.arm else "it has no seat yet: './edwin seat N --so101'")
        else:
            no = a.same_arm(motors, serial)
            s.lines.append(f"it's arm {s.arm}" + (", its three poses checked" if a.checked and not no else ", its poses still to check"))
            for x in no:
                s.bad(x)
    except ArmError as e:
        s.bad(str(e))
    finally:
        bus.close()
    return s
