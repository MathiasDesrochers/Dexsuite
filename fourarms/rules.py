"""The two games' rules, and nothing else: no picture, no arm, no LLM. Cells and plates go by their shared names (``board.py``).

Connect 5, the paper's cooperative game: the four are one team, take turns in the order 2, 4, 3, 1 and name one cell each time. A free cell
gets a cube; a taken one costs the turn. Any full row, column or diagonal ends it, else the 25th try does.

Meeting point: all four name one of four plates at the same time, then their cubes go there. All four cubes on one plate ends it, else the
sixth round does.
"""

from __future__ import annotations

from collections import Counter

from fourarms.board import CELLS, LINES, PLATES, SEATS

VERSION = "1"                         # goes in every log: change it with any rule
PLACED, TAKEN, INVALID = "placed", "taken", "no valid answer"


class Connect5:
    name = "connect5"
    unit = "try"

    def __init__(self, tries: int = 25, invalid_counts: bool = True):
        self.limit, self.invalid_counts = tries, invalid_counts
        self.board: dict[str, int] = {}                    # cell -> the seat that filled it
        self.turns: list[tuple[int, str | None, str]] = []      # (seat, cell, what came of it)
        self.lines: list[tuple[str, ...]] = []

    @property
    def tries(self) -> int:
        return sum(1 for _, _, o in self.turns if self.invalid_counts or o != INVALID)

    @property
    def seat(self) -> int:
        return SEATS[len(self.turns) % 4]

    @property
    def won(self) -> bool:
        return bool(self.lines)

    @property
    def over(self) -> bool:
        return self.won or self.tries >= self.limit or len(self.turns) >= 2 * self.limit     # answers that cost nothing must end too

    def play(self, seat: int, cell: str | None) -> str:
        """The seat's turn; ``None``: no valid answer."""
        if self.over or seat != self.seat:
            raise ValueError(f"it isn't seat {seat}'s turn")
        if cell is None:
            out = INVALID
        elif cell not in CELLS:
            raise ValueError(f"no such cell: {cell}")
        elif cell in self.board:
            out = TAKEN
        else:
            self.board[cell] = seat
            self.lines = [line for line in LINES if cell in line and all(k in self.board for k in line)]
            out = PLACED
        self.turns.append((seat, cell, out))
        return out

    def score(self) -> dict:
        n = Counter(o for _, _, o in self.turns)
        used = {k for line in self.lines for k in line}
        return {"success": self.won, "tries": self.tries, "taken": n[TAKEN], "invalid": n[INVALID], "cubes": len(self.board),
                "outside": len(self.board) - len(used), "perfect": self.won and self.tries == 5, "lines": [list(line) for line in self.lines]}


class Meeting:
    name = "meeting"
    unit = "round"

    def __init__(self, rounds: int = 6):
        self.limit = rounds
        self.at: dict[int, str] = {}                       # seat -> the plate its cube is on
        self.rounds: list[dict[int, str | None]] = []
        self.groups: list[int] = []                        # the biggest group after each round

    @property
    def won(self) -> bool:
        return len(self.at) == 4 and len(set(self.at.values())) == 1

    @property
    def over(self) -> bool:
        return self.won or len(self.rounds) >= self.limit

    def play(self, choices: dict[int, str | None]) -> list[tuple[int, str | None, str]]:
        """One round, everybody's plate (``None``: no valid answer, that cube stays where it is). Returns the moves it takes, in the order of
        play: (seat, the plate its cube leaves or None, the plate it goes to)."""
        if self.over or set(choices) != set(SEATS):
            raise ValueError("a round needs the four seats, and a game that isn't over")
        if bad := [p for p in choices.values() if p is not None and p not in PLATES]:
            raise ValueError(f"no such plate: {bad[0]}")
        moves = [(s, self.at.get(s), choices[s]) for s in SEATS if choices[s] is not None and choices[s] != self.at.get(s)]
        self.at |= {s: p for s, _, p in moves}
        self.rounds.append({s: choices[s] for s in SEATS})
        self.groups.append(max(Counter(self.at.values()).values(), default=0))
        return moves

    def score(self) -> dict:
        return {"success": self.won, "rounds": len(self.rounds), "groups": list(self.groups), "first_round": self.won and len(self.rounds) == 1,
                "invalid": sum(p is None for r in self.rounds for p in r.values()), "plate": next(iter(self.at.values())) if self.won else None}


GAMES = {g.name: g for g in (Connect5, Meeting)}
