"""The table with three arms and four players: players 2 and 4 share arm 2, which turns right for one and left for the other.

    Table.build("tictactoe", robot="gen3_lite", arms=3)     # the switch; without it, four arms as ever
    t.do_move(4, "O4", "B2")                                # player 4's piece, moved by arm 2
    t.arm_of(4), t.players, t.who(4)                        # 2, [1, 2, 3, 4], "player 4"

A **player** is one LLM, 1 to 4. An **arm** is the motors, 1 to 3 here. ``owner``, teams and turns are players; only what
drives a motor or takes a picture asks for the arm. The numbers are in ``three_arms.json`` (see its own notes), and
nowhere else. ``EDWIN_THREE_ARMS`` in the environment: another such file, to try places and looks out.
"""

from __future__ import annotations

import functools
import json
import os

import numpy as np

FILE = os.environ.get("EDWIN_THREE_ARMS") or os.path.join(os.path.dirname(__file__), "three_arms.json")
SAME_PLACE = 0.001     # m


@functools.lru_cache(maxsize=4)
def _read(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def data() -> dict:
    return _read(FILE)


ARMS = tuple(int(a) for a in data()["arms"])
PLAYERS = tuple(int(p) for p in data()["players"])


def is_on(config: dict | None) -> bool:
    """Does this scene's config, or this game's settings, ask for the three-arm table?"""
    n = (config or {}).get("arms")
    if n not in (None, 3, 4):
        raise ValueError(f"arms: {n}: a table has 4 arms, or 3 (two players share one)")
    return n == 3


def _player(player: int) -> dict:
    try:
        return data()["players"][str(int(player))]
    except KeyError:
        raise ValueError(f"no player {player}: players are {PLAYERS[0]} to {PLAYERS[-1]}") from None


def arm_of(player: int) -> int:
    """The arm that plays for this player."""
    return int(_player(player)["arm"])


def look_of(player: int) -> str | None:
    """Which way the shared arm turns for this player's picture, "right" or "left"; None for an arm of one's own."""
    return _player(player).get("look")


def sees_as(player: int) -> int:
    """The seat whose picture this player's looks like: its own, but for the two that share an arm."""
    return int(_player(player).get("sees_as", player))


def _board(board: str) -> dict:
    try:
        return data()["boards"][board]
    except KeyError:
        raise ValueError(f"no three-arm table for {board}: {', '.join(data()['boards'])}") from None


def waiting(board: str) -> dict:
    """{player: [(x, y), ...]}: where its pieces wait, for the players the file gives places to. The others keep their
    arm's own supply slots."""
    return {int(p): [tuple(float(v) for v in xy) for xy in ps] for p, ps in _board(board)["waiting"].items()}


def look_q(board: str, side: str) -> np.ndarray:
    """The shared arm's joints (rad) as it looks to its "right" or "left"."""
    looks = _board(board).get("looks")
    if not looks or not looks.get(side):
        raise KeyError(f"no look to the {side} for {board} yet ({FILE})")
    return np.asarray(looks[side]["q_rad"], float)


class Layout:
    """The robot's own layout with three arms standing on it and each player's waiting places; the rest is the layout's."""

    def __init__(self, base, board: str):
        self._base, self._board = base, board
        self.ARM_DIRS = {a: base.ARM_DIRS[a] for a in ARMS}
        _board(board)                                        # says at once if this board has no three-arm table

    def __getattr__(self, name):
        if name.startswith("__"):                            # copy and pickle ask before there is a base
            raise AttributeError(name)
        return getattr(self.__dict__["_base"], name)

    def corner_slots(self, *a, **k) -> dict:
        """{player: its waiting places}, in the order they are filled."""
        own = self._base.corner_slots(*a, **k)
        given = waiting(self._board)
        return {p: given.get(p) or own[arm_of(p)] for p in PLAYERS}


def same_place(xy, others: dict):
    """The id in ``others`` ({id: (x, y)}) of the place standing where ``xy`` is, or None."""
    for k, v in others.items():
        if float(np.hypot(xy[0] - v[0], xy[1] - v[1])) < SAME_PLACE:
            return k
    return None
