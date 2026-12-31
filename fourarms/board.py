"""The table's names and numbers: the arms, the cells, the waiting pockets, the cubes, the plates. Nothing here moves or draws.

The board's axes, seen from above: x to the right, toward arm 1; y up, toward arm 3; z up. 0 is the middle of the grid, on the
table. Millimetres and degrees. What belongs to the printed parts comes from ``grid.json``, written from their design.

A seat's name is the number painted on its arm. "Own" means as somebody sitting at that arm counts: row 1 is the nearest, column 1
is on the left.
"""

from __future__ import annotations

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "grid.json"), encoding="utf-8") as _f:
    GRID = json.load(_f)

PITCH, WAITING_ROW = GRID["pitch"], GRID["waiting_row"]
CUBE, CUBE_CUT, GRID_HIGH = GRID["cube"]["side"], GRID["cube"]["edge_cut"], GRID["height"]
POCKET_LOW, POCKET_MOUTH = GRID["pocket"]["low"], GRID["pocket"]["mouth"]

SEATS = (2, 4, 3, 1)                       # the order of play, clockwise from arm 2: the paper's A, B, C, D
LETTER = dict(zip(SEATS, "ABCD"))
FROM_MIDDLE = 452.5
BASES = {2: (0.0, -FROM_MIDDLE, 45.0), 4: (-FROM_MIDDLE, 0.0, 45.0), 3: (0.0, FROM_MIDDLE, -135.0), 1: (FROM_MIDDLE, 0.0, -135.0)}
BASE_UP, BASE_UP_RANGE = 45.0, (30.0, 60.0)        # how high the bases stand over the table: never measured
TURN = {2: 0, 4: -90, 3: 180, 1: 90}       # degrees from arm 2's view of the board to this seat's
COLOUR = {2: "orange", 3: "orange", 4: "blue", 1: "blue"}

N = 5
COLUMNS = "ABCDE"
CELLS = {f"{c}{n + 1}": ((i - 2) * PITCH, (n - 2) * PITCH) for i, c in enumerate(COLUMNS) for n in range(N)}


def turned(seat: int, x: float, y: float) -> tuple[float, float]:
    """A point said from the seat's own side (x to its right, y away from it), in the board's axes."""
    return {2: (x, y), 4: (y, -x), 3: (-x, -y), 1: (-y, x)}[seat]


def cell(seat: int, row: int, column: int) -> str:
    """The name of the seat's own row and column."""
    x, y = turned(seat, (column - 3) * PITCH, (row - 3) * PITCH)
    return f"{COLUMNS[round(x / PITCH) + 2]}{round(y / PITCH) + 3}"


def own(seat: int, name: str) -> tuple[int, int]:
    """(row, column) of a cell as the seat counts."""
    return _OWN[seat][name]


_OWN = {s: {cell(s, r, c): (r, c) for r in range(1, N + 1) for c in range(1, N + 1)} for s in SEATS}

WAITING = {f"{s}-{k}": turned(s, (k - 3) * PITCH, -WAITING_ROW) for s in SEATS for k in range(1, N + 1)}
POCKETS = {**CELLS, **WAITING}

HOME = {}                                  # {cube: the pocket it waits in}
for _s, _name, _from in ((2, "orange", 1), (4, "blue", 1), (3, "orange", 6), (1, "blue", 6)):
    HOME |= {f"{_name}{_from + k}": f"{_s}-{k + 1}" for k in range(N)}
CUBES = tuple(HOME)


def colour(cube: str) -> str:
    return cube.rstrip("0123456789")


# Connect 5
LINES = tuple([tuple(f"{c}{n}" for c in COLUMNS) for n in range(1, N + 1)] + [tuple(f"{c}{n}" for n in range(1, N + 1)) for c in COLUMNS]
              + [tuple(f"{c}{i + 1}" for i, c in enumerate(COLUMNS)), tuple(f"{c}{N - i}" for i, c in enumerate(COLUMNS))])

# Meeting point
PLATES = {"A1": {2: "B1", 4: "A1", 3: "A2", 1: "B2"}, "A5": {2: "B4", 4: "A4", 3: "A5", 1: "B5"},
          "E5": {2: "E4", 4: "D4", 3: "D5", 1: "E5"}, "E1": {2: "E1", 4: "D1", 3: "D2", 1: "E2"}}
LIDS = tuple(f"C{n}" for n in range(1, N + 1)) + tuple(f"{c}3" for c in "ABDE")
SIGNS = {"A1": "circle", "A5": "triangle", "E5": "star", "E1": "heart"}
SIGN_SIZE = 60.0
SIGN_AT = {p: tuple(math.copysign(GRID["outline"]["arm"] + 5 + SIGN_SIZE / 2, v) for v in CELLS[p]) for p in PLATES}   # in the grid's free corners


def side(seat: int, plate: str) -> str:
    """A plate's name from the seat's own side: "near left", "far right"..."""
    r, c = own(seat, plate)
    return ("near" if r == 1 else "far") + (" left" if c == 1 else " right")


def helper(pocket: str) -> int:
    """Which arm puts arm 1's cube there when arm 1 stands still: 2, on its left, or 3, on its right."""
    return 2 if POCKETS[pocket][1] <= 0 else 3
