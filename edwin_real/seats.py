"""Which robot sits where: seats 1 to 4 of the table, each robot known by its serial number, never by the order of
plugging. Kept in one file in the home folder (``seats.json``), never in the repo. The cameras too: one per arm, and
``table``, the wide one.

    {"gen3_lite": {"1": {"serial": "...", "name": "arm 1"}}, "so101": {...}, "camera": {"1": {...}, "table": {...}}}
"""

from __future__ import annotations

import json
import os

from edwin_real import home_folder

KINDS = {"gen3_lite": "Gen3 lite", "so101": "SO-101", "camera": "camera"}
SEATS = (1, 2, 3, 4)
TABLE = "table"                  # the camera that sees the whole table


def seats_for(kind: str) -> tuple:
    return (*SEATS, TABLE) if kind == "camera" else SEATS


class SeatError(RuntimeError):
    pass


def path() -> str:
    return os.path.join(home_folder(), "seats.json")


def load() -> dict:
    out = {k: {} for k in KINDS}
    if os.path.exists(path()):
        with open(path()) as f:
            out.update(json.load(f))
    return out


def _save(d: dict):
    tmp = path() + ".new"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1)
    os.replace(tmp, path())


def seat_of(kind: str, serial: str) -> int | str | None:
    return next((int(s) if s.isdigit() else s for s, x in load()[kind].items() if x["serial"] == serial), None)


def serial_at(kind: str, seat: int | str) -> str | None:
    x = load()[kind].get(str(seat))
    return x["serial"] if x else None


def taken(kind: str) -> tuple:
    return tuple(s for s in seats_for(kind) if str(s) in load()[kind])


def free(kind: str) -> list:
    return [s for s in seats_for(kind) if str(s) not in load()[kind]]


def give(kind: str, serial: str, seat: int | str, name: str = "", replace: bool = False):
    """Seat a robot. A taken seat is refused unless ``replace``; a robot that had another seat leaves it."""
    if seat not in seats_for(kind):
        raise SeatError(f"seats go from 1 to 4{', or table' if kind == 'camera' else ''}, not {seat}")
    if not serial:
        raise SeatError("this robot gives no serial number")
    d = load()
    old = d[kind].get(str(seat))
    if old and old["serial"] != serial and not replace:
        raise SeatError(f"seat {seat} already belongs to {KINDS[kind]} {old['serial']}. To give it to this one anyway, "
                        "add --replace")
    d[kind] = {s: x for s, x in d[kind].items() if x["serial"] != serial}
    d[kind][str(seat)] = {"serial": serial, "name": name or (f"arm {seat}" if seat != TABLE else seat)}
    _save(d)
