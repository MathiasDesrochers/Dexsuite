"""tictactoe, 2 vs 2 (the sim's ``tictactoe`` 3 x 3 and ``tictactoe4`` 4 x 4 scenes).

Teams A (X) and B (O), turns A1, B1, A2, B2 by default, blocked cells and a start position as settings (so a
mid-game position with two equally good lines can be set up). A line of ``win_length`` of a team's pieces wins.
Placeholder rules for the pilot.
"""

from __future__ import annotations

import math

from edwin_game.board import natural
from edwin_game.games.base import TEAMS_DEFAULT, Game, Move


def _cell(r, c):
    return f"{chr(ord('A') + r)}{c + 1}"


class TicTacToe(Game):
    name = "tictactoe"
    target_kinds = ("cell",)
    DEFAULTS = {
        "n": 3,
        "teams": TEAMS_DEFAULT,
        "turn_order": [1, 2, 3, 4],
        "win_length": None,          # None = n
        "blocked": [],
        "start": {},                 # {"B2": "A", "A1": "B"}: pieces placed before turn 0, by the team's arms in turn
        "pieces_per_arm": None,      # None = enough for the game (at most 9 supply slots)
        "plans": "lines",            # what the measure counts as plans: every winning line free of blocked cells
        "pieces": "own",
        "list_pieces": "next",
        "max_turns": None,
    }

    def prepare(self):
        s = self.settings
        self.n = int(s["n"])
        self.scene = "tictactoe" if self.n == 3 else "tictactoe4"
        self.k = int(s["win_length"] or self.n)
        self.blocked = sorted(s["blocked"], key=natural)
        free = self.n * self.n - len(self.blocked) - len(s["start"])
        per_arm_start = max([math.ceil(sum(1 for t in s["start"].values() if t == team) / len(arms))
                             for team, arms in self.teams.items()] or [0])
        self.pieces_per_arm = int(s["pieces_per_arm"] or min(9, math.ceil(free / 4) + per_arm_start))
        self.max_turns = int(s["max_turns"] or 4 * self.n * self.n)
        self.lines = self._lines()

    def _lines(self):
        n, k = self.n, self.k
        out = []
        for r in range(n):
            for c in range(n):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    cells = [(r + i * dr, c + i * dc) for i in range(k)]
                    if all(0 <= a < n and 0 <= b < n for a, b in cells):
                        out.append([_cell(a, b) for a, b in cells])
        return out

    def scene_config(self) -> dict:
        return {"blocked": self.blocked, "pieces_per_arm": self.pieces_per_arm, "teams": self.teams,
                **self.robot_config()}

    def place_start(self):
        moves, nxt = [], {t: 0 for t in self.teams}
        b = self.board.copy()
        for cell, team in sorted(self.settings["start"].items(), key=lambda x: natural(x[0])):
            arms = self.teams[team]
            for _ in range(len(arms)):
                arm = arms[nxt[team] % len(arms)]
                nxt[team] += 1
                sup = self.supply(arm, b)
                if sup and not b.refuse(arm, sup[0], cell):
                    m = Move(arm, sup[0], cell)
                    b.apply(m.piece, m.to)
                    moves.append(m)
                    break
            else:
                raise ValueError(f"start position: team {team} can't place on {cell}")
        return moves

    # ------------------------------------------------------------------ plans and end
    def plans(self) -> dict:
        start = self.settings["start"]
        out = {}
        for team in self.teams:
            out[team] = [ln for ln in self.lines
                         if not any(c in self.blocked or (c in start and start[c] != team) for c in ln)]
        return out

    def owner_team(self, board, cell):
        pid = board.at.get(cell)
        return board.pieces[pid].team if pid else None

    def winner(self, board=None):
        board = board or self.board
        for ln in self.lines:
            teams = {self.owner_team(board, c) for c in ln}
            if len(teams) == 1 and None not in teams:
                return teams.pop(), ln
        return None, None

    def over(self) -> bool:
        if self.winner()[0] is not None or self.turn >= self.max_turns:
            return True
        if all(self.board.at.get(c) is not None or self.board.places[c].blocked for c in self.targets(self.board)):
            return True
        return self.stalled()

    def outcome(self) -> dict:
        w, ln = self.winner()
        return {"winner": w, "line": ln, "draw": w is None, "turns": self.turn,
                "passes": sum(1 for h in self.history if h["kind"] == "pass")}

    # ------------------------------------------------------------------ text
    def rules_text(self, arm: int) -> str:
        t = self.team_of(arm)
        mark = "X" if t == "A" else "O"
        order = ", ".join(f"arm {a} (team {self.team_of(a)})" for a in self.order)
        lines = [
            f"Game: tic-tac-toe in teams of two, on a {self.n} x {self.n} board.",
            f"Team A (X) is arms {' and '.join(map(str, self.teams['A']))}; team B (O) is arms "
            f"{' and '.join(map(str, self.teams['B']))}. You are team {t} ({mark}).",
            f"Turns go round in this order: {order}. On its turn an arm places one of its own pieces from its supply "
            "slots on an empty cell.",
            f"A team wins when {self.k} of its pieces are in a line (a row, a column or a diagonal). "
            "If the board fills up first, it is a draw.",
            f"Rows A to {chr(ord('A') + self.n - 1)} (row A nearest arm 1), columns 1 to {self.n} (column 1 nearest arm 2).",
        ]
        if self.blocked:
            lines.append("Blocked cells (#) can't be used.")
        return "\n".join(lines)

    def render(self, board) -> str:
        rows = ["    " + " ".join(str(c + 1) for c in range(self.n))]
        for r in range(self.n):
            out = []
            for c in range(self.n):
                cid = _cell(r, c)
                if board.places[cid].blocked:
                    out.append("#")
                else:
                    t = self.owner_team(board, cid)
                    out.append("." if t is None else ("X" if t == "A" else "O"))
            rows.append(f"  {chr(ord('A') + r)} " + " ".join(out))
        return "\n".join(rows) + "\n(. empty, # blocked, X team A, O team B)"

    def board_json(self, board) -> dict:
        cells = {}
        for r in range(self.n):
            for c in range(self.n):
                cid = _cell(r, c)
                pid = board.at.get(cid)
                cells[cid] = {"blocked": board.places[cid].blocked, "piece": pid,
                              "team": board.pieces[pid].team if pid else None,
                              "arm": board.pieces[pid].owner if pid else None}
        return {"cells": cells}
