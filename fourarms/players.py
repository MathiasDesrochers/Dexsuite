"""Free players, and how to write one.

A player is a class with ``choose(turn)``: it gets the same ``Turn`` as an LLM (``tell.py``) and answers as an LLM would, with
``{"row": 2, "column": 4}``, ``{"cell": "D2"}`` or ``{"plate": "star"}``, or with a text that ends so. It's used by its place in Python:
``team=my_players:Mine``. The four here are enough to try everything without an LLM:

    random      any cell it doesn't know to be taken; any plate
    follower    goes on with the line that has the most cubes; goes to the plate with the most cubes
    stubborn    builds its own line, whatever the others do; always the same plate
    colours     a follower that only reads its picture's colours
"""

from __future__ import annotations

import importlib
import random
from dataclasses import dataclass, field

from fourarms import board as B
from fourarms import views


@dataclass
class Reply:
    """What a player said. ``info``: what the log keeps about the call (times, tokens, money)."""

    text: str
    cut: bool = False
    info: dict = field(default_factory=dict)


class Player:
    """``seat`` and ``rng`` are its own for one game; the same seed gives the same game."""

    free = True

    def __init__(self, seat: int, rng: random.Random):
        self.seat, self.rng = seat, rng

    def choose(self, turn) -> dict | str:
        raise NotImplementedError

    def say(self, turn, before: list[tuple[str, str]] = ()) -> Reply:
        """``before``: [(what it answered this turn, what it was told about it)], when it's asked again."""
        said = self.choose(turn)
        import json

        return Reply(said if isinstance(said, str) else json.dumps(said))


def lines(turn) -> list[list]:
    """The 12 lines, as this turn names cells."""
    if turn.naming == "shared":
        return [list(line) for line in B.LINES]
    k = range(1, B.N + 1)
    return [[(r, c) for c in k] for r in k] + [[(r, c) for r in k] for c in k] + [[(i, i) for i in k], [(i, 6 - i) for i in k]]


def taken(turn) -> set:
    """The cells it knows to be taken: what it sees, and what it did itself."""
    key = lambda a: a["cell"] if turn.naming == "shared" else (a["row"], a["column"])
    return {k for k, v in (turn.board or {}).items() if v} | {key(a) for a, _ in turn.past if a}


def say(turn, k) -> dict:
    return {"cell": k} if turn.naming == "shared" else {"row": k[0], "column": k[1]}


class Random(Player):
    def choose(self, turn):
        if turn.game == "meeting":
            return {"plate": self.rng.choice(sorted(turn.options))}
        busy = taken(turn)
        return say(turn, self.rng.choice([k for line in lines(turn)[:5] for k in line if k not in busy] or [lines(turn)[0][0]]))


class Follower(Player):
    def choose(self, turn):
        if turn.game == "meeting":
            most = max(map(len, turn.board.values())) if turn.board else 0
            return {"plate": self.rng.choice(sorted(p for p in turn.options if not most or len(turn.board[p]) == most))}
        busy = taken(turn)
        open_ = [(sum(k in busy for k in line), line) for line in lines(turn) if not all(k in busy for k in line)]
        most = max(n for n, _ in open_)
        line = self.rng.choice([line for n, line in open_ if n == most])
        return say(turn, self.rng.choice([k for k in line if k not in busy]))


class Stubborn(Player):
    def __init__(self, seat, rng):
        super().__init__(seat, rng)
        self.order = None

    def choose(self, turn):
        if turn.game == "meeting":
            self.order = self.order or self.rng.choice(sorted(turn.options))
            return {"plate": self.order}
        if self.order is None:
            self.order = lines(turn)
            self.rng.shuffle(self.order)
        busy = taken(turn)
        return say(turn, next(k for line in self.order for k in line if k not in busy))


class Colours(Follower):
    """Never looks at ``turn.board``: only at the pixels."""

    def choose(self, turn):
        if turn.image is None:
            raise ValueError("the player 'colours' needs a picture (table=pictures or arms, see=picture, and a view that isn't blind)")
        on = views.read_colours(turn.image, turn.camera, turn.cells)
        if turn.game == "connect5":
            read = views.own_view(self.seat, on) if turn.naming == "own" else on
        else:
            signs = set(turn.options) == set(B.SIGNS.values())
            read = {B.SIGNS[p] if signs else B.side(self.seat, p): [on[k] for k in spots.values() if on[k]] for p, spots in B.PLATES.items()}
        from dataclasses import replace

        return super().choose(replace(turn, board=read))


FREE = {"random": Random, "follower": Follower, "stubborn": Stubborn, "colours": Colours}


def free_player(name: str):
    """The class of a free player, by its name or as module:Class; None if the name is neither."""
    if name in FREE:
        return FREE[name]
    module, _, what = name.partition(":")
    return getattr(importlib.import_module(module), what) if what else None


__all__ = ["FREE", "Player", "Reply", "free_player"]
