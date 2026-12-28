"""Which robot sits where: seats 1 to 4 of the table, each robot known by its serial number, never by the order of
plugging. Kept in one file in the home folder (``seats.json``), never in the repo.

    {"gen3_lite": {"1": {"serial": "...", "name": "arm 1"}}, "so101": {...}}
"""

from __future__ import annotations

import json
import os

from edwin_real import home_folder

KINDS = {"gen3_lite": "Gen3 lite", "so101": "SO-101"}
SEATS = (1, 2, 3, 4)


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


def seat_of(kind: str, serial: str) -> int | None:
    return next((int(s) for s, x in load()[kind].items() if x["serial"] == serial), None)


def serial_at(kind: str, seat: int) -> str | None:
    x = load()[kind].get(str(seat))
    return x["serial"] if x else None


def free(kind: str) -> list[int]:
    return [s for s in SEATS if str(s) not in load()[kind]]


def give(kind: str, serial: str, seat: int, name: str = "", replace: bool = False):
    """Seat a robot. A taken seat is refused unless ``replace``; a robot that had another seat leaves it."""
    if seat not in SEATS:
        raise SeatError(f"seats go from 1 to 4, not {seat}")
    if not serial:
        raise SeatError("this robot gives no serial number")
    d = load()
    old = d[kind].get(str(seat))
    if old and old["serial"] != serial and not replace:
        raise SeatError(f"seat {seat} already belongs to {KINDS[kind]} {old['serial']}. To give it to this one anyway, "
                        "add --replace")
    d[kind] = {s: x for s, x in d[kind].items() if x["serial"] != serial}
    d[kind][str(seat)] = {"serial": serial, "name": name or f"arm {seat}"}
    _save(d)
