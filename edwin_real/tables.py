"""Which real arm is which arm of a table with three arms (``arms: 3`` in a game's settings).

    seats: {1: 4, 2: 2, 3: 3}        # the table's arm 1 is real arm 4, its shared arm 2 is real arm 2, its arm 3 real arm 3

The table's arms are ``edwin_sim/three_arms.json``'s: 1 and 3 across from each other, 2 between them, **on arm 1's left**. The
real arms are known by their own number (``seats.json``: serial numbers, cameras, places, logs, and what a message calls
them). A game speaks of players; ``edwin_game.players`` says which arm of the table plays for one, and this file which real
arm that is.

A real arm's place comes from the marks of the printed sheet, so it is told in the sheet's axes. The sheet may lie turned a
quarter, a half or three quarters: ``fit`` finds which from where the arms stand, and gives the places in the game's axes.
Arms that don't stand as the seats say are refused, with the seats that do fit if some do: seats that are wrong by a mirror
image would send an arm to the other side of the board.

Without ``arms: 3``: four arms, each its own number, and nothing here is asked.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace

import numpy as np

from edwin_real import model
from edwin_real.place import Place

DEFAULT = {1: 4, 2: 2, 3: 3}         # the lab's table, 30 Dec 2026: 4 and 3 already face each other; real arm 1 is broken
SQUARE = {1: 2, 2: 4, 3: 3}          # the same arms where they were bolted in the end: the corners of a square, the board at 45 degrees
FOUR = (1, 2, 3, 4)
OFF = 0.050                          # m: a base may stand this far from its place in the sim. The marks say where it really is, and
TURNED = 8.0 * model.DEG             # the moves are planned from there; farther off, the shared arm's two looks were never checked


class BadSeats(ValueError):
    """The seats don't make sense, or the arms don't stand like that."""


def three(settings: dict | None) -> bool:
    from edwin_game import players

    return players.shared(settings)


def table_of(settings: dict | None) -> str | None:
    """"square": three arms at the corners of a square, as they were built (``edwin_sim/three_arms_square.json``). None: the others."""
    from edwin_sim import three_arms

    return three_arms.table_of(settings) if three(settings) else None


def leans(settings: dict | None) -> dict:
    """{real arm: how far its hand may lean outward for a cube (rad), the first that goes}."""
    from edwin_sim import three_arms

    table = table_of(settings)
    return {r: three_arms.leans(table, a) for a, r in seats_of(settings).items()} if table else {}


def seats_of(settings: dict | None) -> dict:
    """{arm of the table: real arm}."""
    given = (settings or {}).get("seats")
    if not three(settings):
        if given:
            raise BadSeats("seats goes with arms: 3; with four arms each one has its own number")
        return {a: a for a in FOUR}
    from edwin_sim.three_arms import ARMS

    usual = SQUARE if table_of(settings) else DEFAULT
    try:
        out = {int(k): int(v) for k, v in (given or usual).items()}
    except (AttributeError, TypeError, ValueError):
        raise BadSeats(f"seats: {given}: say which real arm is the table's arm 1, 2 and 3, like {usual}") from None
    if set(out) != set(ARMS) or len(set(out.values())) != len(ARMS) or not set(out.values()) <= set(FOUR):
        raise BadSeats(f"seats: {out}: three different real arms, 1 to 4, for the table's arms 1, 2 and 3, like {usual}")
    return dict(sorted(out.items()))


def parse(text: str) -> dict:
    """"4,2,3" -> {1: 4, 2: 2, 3: 3}: the real arms of the table's arms 1, 2 and 3, in that order."""
    try:
        real = [int(x) for x in text.split(",")]
    except ValueError:
        real = []
    return seats_of({"robot": "gen3_lite", "arms": 3, "seats": dict(enumerate(real, 1)) or {0: 0}})


def words(seats: dict) -> str:
    return ",".join(str(seats[a]) for a in sorted(seats))


# ---- where they stand ------------------------------------------------------------------------------------------------
def _sim(arm: int, table: str | None = None) -> tuple:
    from edwin_sim import layout_gen3_lite as L
    from edwin_sim import three_arms

    pos, yaw = three_arms.stands(arm, table) if table else L.arm_base_pose(arm)
    return np.asarray(pos, float), float(yaw)


def turn(p: Place, quarters: int) -> Place:
    """The same place in axes turned so that what was at the table's angle a is now at a + ``quarters`` x 90 degrees."""
    a = quarters * math.pi / 2
    return replace(p, pos=model.rz(a) @ p.pos, yaw=_wrap(p.yaw + a))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _off(p: Place, arm: int, table: str | None = None) -> tuple[float, float]:
    """(m, rad) between this place and the one of the table's arm ``arm`` in the sim."""
    pos, yaw = _sim(arm, table)
    return float(np.hypot(*(p.pos - pos)[:2])), abs(_wrap(p.yaw - yaw))


def _best(places: dict, seats: dict, table: str | None = None) -> tuple[int, dict]:
    """(quarters, {arm of the table: (m, rad) off}) of the turn that brings the arms nearest to their places."""
    got = [(k, {a: _off(turn(places[r], k), a, table) for a, r in seats.items()}) for k in range(4)]
    return min(got, key=lambda x: max(m / OFF + d / TURNED for m, d in x[1].values()))


def _stands(off: dict) -> bool:
    return all(m <= OFF and d <= TURNED for m, d in off.values())


def fit(places: dict, seats: dict, table: str | None = None) -> dict:
    """{real arm: Place}, in the game's axes. ``places``: the same in the sheet's. Raises ``BadSeats`` if they don't stand so."""
    k, off = _best(places, seats, table)
    if _stands(off):
        return {r: turn(places[r], k) for r in seats.values()}
    for other in itertools.permutations(seats.values()):
        s = dict(zip(sorted(seats), other))
        if _stands(_best(places, s, table)[1]):
            raise BadSeats(f"the arms don't stand as seats {words(seats)} say: as they stand it's --seats {words(s)} (the shared "
                           "arm is the one between the two others, and the table's arm 1 is the one that has it on its left)")
    far = [f"arm {seats[a]} is {1000 * m:.0f} mm and {d / model.DEG:.0f} degrees off its place" for a, (m, d) in off.items()
           if m > OFF or d > TURNED]
    raise BadSeats(f"the arms don't stand as a table of three: {', '.join(far)} (at most {1000 * OFF:.0f} mm and {TURNED / model.DEG:.0f} "
                   "degrees). " + ("Three corners of a square of 640 mm, the sheet's middle 60 mm from the square's, toward the shared arm"
                                 if table else "Two across from each other and the third between them, each 320 mm from the sheet's middle and "
                                 "facing it"))


def pretend(seats: dict, table: str | None = None) -> dict:
    """Pretend arms as somebody might find them, {real arm: Place}: at their own numbers' places of the table for four if these
    seats fit there with the sheet turned, else each at its seat."""
    if table:
        return {r: Place(r, *_sim(a, table)) for a, r in seats.items()}
    own = {r: Place(r, *_sim(r)) for r in seats.values()}
    return own if _stands(_best(own, seats)[1]) else {r: Place(r, *_sim(a)) for a, r in seats.items()}
