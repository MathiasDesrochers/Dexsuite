"""The table as the games see it. The four tables (words only, drawn, with moving arms, the real one) are the same thing to them: where the
cubes are, put one there, take a seat's picture, put everything back. Whatever else a table needs stays inside it.
"""

from __future__ import annotations

import importlib
from collections import Counter
from dataclasses import dataclass

import numpy as np

from fourarms.board import CELLS, HOME, POCKETS, SEATS, helper


class TableStopped(Exception):
    """A person is needed. The game is logged as stopped, never counted as lost."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class Moved:
    cube: str
    arm: int                       # the arm that moved it. People are told, the LLMs never are
    start: str
    end: str
    seconds: float = 0.0


@dataclass
class Camera:
    """Where a picture was taken from. ``K``: its 3 x 3 matrix, in pixels. ``R``, ``t``: a point p of the board's axes (mm) is at R p + t for the
    camera (x right, y down, z forward)."""

    K: np.ndarray
    R: np.ndarray
    t: np.ndarray

    def pixels(self, points) -> np.ndarray:
        """(n, 2): where the board's points (n, 3) fall in the picture."""
        c = np.asarray(points, float).reshape(-1, 3) @ np.asarray(self.R).T + np.asarray(self.t)
        uv = c @ np.asarray(self.K).T
        return uv[:, :2] / uv[:, 2:]

    @property
    def eye(self) -> np.ndarray:
        """The lens in the board's axes."""
        return -np.asarray(self.R).T @ np.asarray(self.t)


@dataclass
class Picture:
    image: np.ndarray              # (high, wide, 3), RGB
    camera: Camera
    raw: np.ndarray | None = None  # the photo it was made from (``camera.py``), upright. None: the picture is the photo
    real: bool = False             # that photo can't be taken again: the log keeps it beside the picture

    def __post_init__(self):
        if self.raw is None:
            self.raw = self.image


class Table:
    """What a table has to do. Pockets go by the names of ``board.py``."""

    def where(self) -> dict[str, str]:
        """{cube: its pocket}, the 20 of them."""
        raise NotImplementedError

    def put(self, seat: int, pocket: str) -> Moved:
        """One of that seat's waiting cubes goes to a free pocket of the board. The table picks the cube, and the arm."""
        raise NotImplementedError

    def move(self, cube: str, pocket: str) -> Moved:
        """A cube already on the board goes to another pocket (Meeting point, from the second round on)."""
        raise NotImplementedError

    def picture(self, seat: int) -> Picture | None:
        """What that seat's own camera sees now; None if this table has no picture."""
        raise NotImplementedError

    def clear(self) -> None:
        """Every cube back in its waiting pocket."""
        raise NotImplementedError

    def close(self) -> None:
        pass


def pick(where: dict[str, str], seat: int, pocket: str, helped: bool = False) -> tuple[str, int]:
    """(the cube, the arm) for a seat's next cube: one of its own row, else one of the fullest row. ``helped``: arm 1 stands still, arm 2 or
    arm 3 moves its cubes, whichever is on the side the cube goes to."""
    arm = helper(pocket) if helped and seat == 1 else seat
    rows = {s: sorted((p, c) for c, p in where.items() if p.startswith(f"{s}-")) for s in SEATS}
    row = rows[seat] or max(rows.values(), key=len)
    if not row:
        raise ValueError("no cube is waiting any more")
    return (row[-1] if arm == 3 and seat == 1 else row[0])[1], arm


class TextTable(Table):
    """No picture, no arm: cubes that jump to their place. The other simulated tables are this one plus something to look at."""

    pictures = False

    def __init__(self, helped: bool = False, **_):
        self.helped = helped
        self.at = dict(HOME)

    def where(self):
        return dict(self.at)

    def free(self, pocket: str) -> None:
        if pocket not in CELLS:
            raise ValueError(f"no such cell: {pocket}")
        if pocket in self.at.values():
            raise ValueError(f"{pocket} is taken")

    def put(self, seat, pocket):
        self.free(pocket)
        return self._go(*pick(self.at, seat, pocket, self.helped), pocket)

    def move(self, cube, pocket):
        self.free(pocket)
        seat = int(HOME[cube][0])
        return self._go(cube, helper(pocket) if self.helped and seat == 1 else seat, pocket)

    def _go(self, cube: str, arm: int, pocket: str) -> Moved:
        done = Moved(cube, arm, self.at[cube], pocket)
        self.at[cube] = pocket
        return done

    def picture(self, seat):
        return None

    def clear(self):
        self.at = dict(HOME)


def same(where: dict[str, str]) -> bool:
    """Is every cube in a pocket of its own?"""
    return set(where) == set(HOME) and set(where.values()) <= set(POCKETS) and max(Counter(where.values()).values()) == 1


TABLES = {"text": "fourarms.tables:TextTable", "pictures": "fourarms.drawn:DrawnTable", "arms": "fourarms.moving:MovingTable"}


def open_table(name: str, **settings) -> Table:
    """``text``, ``pictures``, ``arms``, or ``package.module:Name`` for a table made elsewhere (the real arms). ``settings``: ``game``, ``plates``,
    ``helped`` and whatever else the table takes."""
    module, _, what = TABLES.get(name, name).partition(":")
    if not what:
        raise ValueError(f"no table called {name}: one of {', '.join(TABLES)}, or package.module:Name")
    return getattr(importlib.import_module(module), what)(**settings)
