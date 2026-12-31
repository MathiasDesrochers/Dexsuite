"""The table with three arms and four players: players 2 and 4 share arm 2, which turns right for one and left for the other.

    Table.build("tictactoe", robot="gen3_lite", arms=3)     # the switch; without it, four arms as ever
    t.do_move(4, "O4", "B2")                                # player 4's piece, moved by arm 2
    t.arm_of(4), t.players, t.who(4)                        # 2, [1, 2, 3, 4], "player 4"

A **player** is one LLM, 1 to 4. An **arm** is the motors, 1 to 3 here. ``owner``, teams and turns are players; only what
drives a motor or takes a picture asks for the arm. The numbers are in ``three_arms.json`` (see its own notes), and
nowhere else. ``EDWIN_THREE_ARMS`` in the environment: another such file, to try places and looks out.

**The table as it was built** (``table: square``, with ``arms: 3``): four arms at the corners of a square of 64 cm, the board turned
45 degrees in its middle, so each arm stands 452 mm from the middle and looks past it. Straight down it doesn't reach the far
cells: the hand leans outward (``lean_deg``). Its numbers are ``three_arms_square.json``'s: where the arms stand (``bases``), the
broken arm at the fourth corner (``still``), a look for each player, the waiting places. ``EDWIN_THREE_ARMS_SQUARE``: another such file.

**The same table, the broken arm looking** (``table: square_eye``): it stands up with its power off and never moves; its camera is player 4's,
and arm 2 moves player 4's pieces. So who **looks** and who **moves** are said separately (``eye_of``, ``arm_of``). Each player then sees the
table from its own side, and arm 2 has one look, from its own (``"2"``). Its numbers are the file's ``eye``: what differs from ``square``.
"""

from __future__ import annotations

import functools
import json
import math
import os

import numpy as np

FILE = os.environ.get("EDWIN_THREE_ARMS") or os.path.join(os.path.dirname(__file__), "three_arms.json")
SQUARE = os.environ.get("EDWIN_THREE_ARMS_SQUARE") or os.path.join(os.path.dirname(__file__), "three_arms_square.json")
EYE = "square_eye"
TABLES = (None, "square", EYE)
SAME_PLACE = 0.001     # m


@functools.lru_cache(maxsize=4)
def _read(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


@functools.lru_cache(maxsize=4)
def _with_the_eye(path: str) -> dict:
    d = _read(path)
    e = d["eye"]
    return {**d, "players": e["players"], "still": e["still"],
            "boards": {k: {**b, "looks": {**{n: v for n, v in b["looks"].items() if n in "13"}, **e["looks"][k]}} for k, b in d["boards"].items()}}


def data(table: str | None = None) -> dict:
    """The numbers of the table: ``None``, the one around which three arms stand 320 mm from the middle; "square", or "square_eye"."""
    return _with_the_eye(SQUARE) if table == EYE else _read(SQUARE if table else FILE)


ARMS = tuple(int(a) for a in data()["arms"])
PLAYERS = tuple(int(p) for p in data()["players"])


def is_on(config: dict | None) -> bool:
    """Does this scene's config, or this game's settings, ask for the three-arm table?"""
    n = (config or {}).get("arms")
    if n not in (None, 3, 4):
        raise ValueError(f"arms: {n}: a table has 4 arms, or 3 (two players share one)")
    which = (config or {}).get("table")
    if which not in TABLES or which and n != 3:
        raise ValueError(f"table: {which}: there is 'square', the one three arms play on as it was built (arms: 3), 'square_eye', the same with "
                         "the broken arm looking for player 4, or none said")
    return n == 3


def table_of(config: dict | None) -> str | None:
    """Which three-arm table: "square" or "square_eye", the one that was built; or None for the first one."""
    return (config or {}).get("table") if is_on(config) else None


def leans(table: str | None, arm: int) -> tuple:
    """How far this arm's hand may lean outward to take a piece and to put it down (rad): a move takes the first that reaches both."""
    return tuple(math.radians(v) for v in data(table)["lean_deg"][str(arm)]) if table else (0.0,)


def _player(player: int, table: str | None = None) -> dict:
    try:
        return data(table)["players"][str(int(player))]
    except KeyError:
        raise ValueError(f"no player {player}: players are {PLAYERS[0]} to {PLAYERS[-1]}") from None


def arm_of(player: int) -> int:
    """The arm that plays for this player: the same on every table."""
    return int(_player(player)["arm"])


def look_of(player: int, table: str | None = None) -> str | None:
    """Which way the shared arm turns for this player's picture, "right" or "left"; None for an arm of one's own, and where the broken
    arm looks: nobody turns there."""
    return _player(player, table).get("look")


def eye_of(player: int, table: str | None = None) -> str | None:
    """The arm that takes this player's picture and never moves (its name in ``still``); None: the arm that moves takes it."""
    return _player(player, table).get("eye")


def sees_as(player: int, table: str | None = None) -> int:
    """The seat whose picture this player's looks like: its own, but for the two that share an arm."""
    return int(_player(player, table).get("sees_as", player))


def real_number(arm, table: str | None = None):
    """The number painted on an arm of the lab's table, for what people read. ``arm``: one that plays, or a ``still`` one's name."""
    return data(table).get("eye", {}).get("real", {}).get(str(arm), arm) if table else arm


def _board(board: str, table: str | None = None) -> dict:
    try:
        return data(table)["boards"][board]
    except KeyError:
        raise ValueError(f"no three-arm table{f' ({table})' if table else ''} for {board}: {', '.join(data(table)['boards'])}") from None


def waiting(board: str, table: str | None = None) -> dict:
    """{player: [(x, y), ...]}: where its pieces wait, for the players the file gives places to. The others keep their
    arm's own supply slots."""
    return {int(p): [tuple(float(v) for v in xy) for xy in ps] for p, ps in _board(board, table)["waiting"].items()}


def look_q(board: str, side: str, table: str | None = None) -> np.ndarray:
    """The shared arm's joints (rad) as it looks to its "right" or "left". On the square table also "1" and "3": the looks of the two
    arms that play for one player each (``look_name``)."""
    looks = _board(board, table).get("looks")
    if not looks or not looks.get(side):
        raise KeyError(f"no look to the {side} for {board} yet ({SQUARE if table else FILE})")
    return np.asarray(looks[side]["q_rad"], float)


def look_name(player: int, table: str | None = None) -> str | None:
    """What this player's look is called for ``look_q``; None: the look every arm of a table for four has. Not for a player with an ``eye_of``."""
    return look_of(player, table) or (str(arm_of(player)) if table else None)


def stands(arm: int, table: str) -> tuple:
    """((x, y, z), yaw) of an arm's base on a table whose file says where they stand."""
    x, y, deg = data(table)["bases"][str(arm)]
    return np.array([x, y, data(table)["base_up_mm"] / 1000]), math.radians(deg)


def still(table: str | None) -> dict:
    """The arms that stand there and never move: {name: ((x, y, z), yaw, joints (rad), how far to stay from it (m))}."""
    return {k: (np.array([*v["base"][:2], data(table)["base_up_mm"] / 1000]), math.radians(v["base"][2]), np.radians(v["q_deg"]), float(v["keep_m"]))
            for k, v in data(table).get("still", {}).items()} if table else {}


def fingers(name: str, table: str | None) -> float:
    """How closed the fingers of an arm of ``still`` are: 0 open, 1 closed (Kinova's ratio). ``EDWIN_EYE_FINGERS=open``: to look at the other way."""
    how = data(table)["still"][name].get("fingers", "open")
    if table == EYE:
        how = os.environ.get("EDWIN_EYE_FINGERS") or how
    if how not in ("open", "closed"):
        raise ValueError(f"the fingers of {name}: {how} (open | closed)")
    return float(how == "closed")


@functools.lru_cache(maxsize=1)
def _pair():
    from edwin_real import others

    return others.Pair(True)


class Layout:
    """The robot's own layout with three arms standing on it and each player's waiting places; the rest is the layout's."""

    def __init__(self, base, board: str, table: str | None = None):
        self._base, self._board, self._table = base, board, table
        self.ARM_DIRS = {a: base.ARM_DIRS[a] for a in ARMS}
        _board(board, table)                                 # says at once if this board has no three-arm table
        if table:
            d = data(table)
            self.D_ARM = 0.4525
            self.leans = lambda arm: leans(table, arm)
            self.TABLE_SIZE = float(d["table_mm"][1]) / 1000              # the planner's: at least the real one, whichever way it lies
            self.TABLE_BOX = (tuple(v / 1000 for v in d["table_mm"]), tuple(v / 1000 for v in d["table_middle_mm"]),      # the real one:
                              {"euler": (0.0, 0.0, float(d["table_deg"]))})                                               # size, middle, turn
            self.SIZES = {**base.SIZES, **{k: {**base.SIZES[k], **{int(n): v for n, v in s.items()}} for k, s in d.get("sizes", {}).items()}}
            self.VIEWS = {**base.VIEWS, **{k: {n: tuple(x) if isinstance(x, list) else x for n, x in v.items()} for k, v in d.get("views", {}).items()}}
            self.arm_base_pose = lambda arm: stands(arm, table)
            self.arm_pan_xy = lambda arm: stands(arm, table)[0][:2]
            self.place_reach_ok = self._in_reach

    def planner(self, arm: int, solids: dict):
        """The square table's, for the sim: the real arms' own planner, leaning, that keeps as far from the other arms as the real
        ones' safety check asks, and 100 mm from the one that is broken."""
        from edwin_real import move, others
        from edwin_real.place import Place

        at = {a: Place(a, *stands(a, self._table)) for a in ARMS}
        gone = {k: others.Seen(q, fingers(k, self._table), [("", pos, yaw)], keep, True, "then") for k, (pos, yaw, q, keep) in still(self._table).items()}
        o = others.Others(gone, (at[arm].pos, at[arm].yaw), _pair())
        boxes, keep = o.boxes(at[arm])
        pl = move.planner(at[arm], {a: p for a, p in at.items() if a != arm}, self.HOME_Q, others.KEEP_MARKS, ({**solids, **boxes}, keep),
                          self.leans(arm))
        pl.airs = (min(pl.airs),)                            # the sim plans once: with the least air the check allows
        pl.air = pl.airs[0]
        return pl

    def gaps(self) -> dict:
        """What the real arms keep between their fingers and the table, and beside a cube (``moves_gen3.cube_grasp``)."""
        from edwin_real import move

        return {"tip_gap": move.TIP_GAP, "side_gap": move.LEAN_GAP}

    def _in_reach(self, arm: int, xy) -> bool:
        """Every cell of its boards, and the arm's own players' waiting places: planned one by one (S22)."""
        mine = [p for ps in (waiting(self._board, self._table).get(k, []) for k in PLAYERS if arm_of(k) == arm) for p in ps]
        return max(abs(xy[0]), abs(xy[1])) < 0.17 or same_place(xy, dict(enumerate(mine))) is not None

    def __getattr__(self, name):
        if name.startswith("__"):                            # copy and pickle ask before there is a base
            raise AttributeError(name)
        return getattr(self.__dict__["_base"], name)

    def corner_slots(self, *a, **k) -> dict:
        """{player: its waiting places}, in the order they are filled."""
        own = self._base.corner_slots(*a, **k)
        given = waiting(self._board, self._table)
        return {p: given.get(p) or own[arm_of(p)] for p in PLAYERS}


def same_place(xy, others: dict):
    """The id in ``others`` ({id: (x, y)}) of the place standing where ``xy`` is, or None."""
    for k, v in others.items():
        if float(np.hypot(xy[0] - v[0], xy[1] - v[1])) < SAME_PLACE:
            return k
    return None
