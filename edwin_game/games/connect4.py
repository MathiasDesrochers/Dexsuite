"""connect4, 2 vs 2 (the sim's ``connect4`` scene): a 7-column, 6-row rack; a disc drops to the lowest free slot.

Each arm drops discs from its own supply slots, only in the columns it reaches (the sim's reach table: with
its camera, arms 2 and 4 reach all 7, arms 1 and 3 the middle five; bare, every arm reaches all 7). Four of a team's discs in a row, a column or a diagonal win. Placeholder rules.
"""

from __future__ import annotations

from edwin_game.games.base import TEAMS_DEFAULT, Game, Move

COLS, ROWS = 7, 6


class Connect4(Game):
    name = "connect4"
    scene = "connect4"
    target_kinds = ("column",)
    DEFAULTS = {
        "teams": TEAMS_DEFAULT,
        "turn_order": [1, 2, 3, 4],
        "win_length": 4,
        "discs_per_arm": 6,
        "start": [],                 # [["c4", "A"], ["c4", "B"], ...]: drops before turn 0, by the team's arms in turn
        "plans": {},                 # {"A": [["c3", "c4"], ...]}: column sets the measure counts as plans, if any
        "pieces": "own",
        "list_pieces": "next",
        "max_turns": None,
    }

    def prepare(self):
        self.k = int(self.settings["win_length"])
        self.max_turns = int(self.settings["max_turns"] or COLS * ROWS)

    def scene_config(self) -> dict:
        return {"discs_per_arm": int(self.settings["discs_per_arm"]), "teams": self.teams, **self.robot_config()}

    def place_start(self):
        moves, nxt = [], {t: 0 for t in self.teams}
        b = self.board.copy()
        for col, team in self.settings["start"]:
            arms = self.teams[team]
            for _ in range(len(arms)):
                arm = arms[nxt[team] % len(arms)]
                nxt[team] += 1
                sup = self.supply(arm, b)
                if sup and not b.refuse(arm, sup[0], col):
                    m = Move(arm, sup[0], col)
                    b.apply(m.piece, m.to)
                    moves.append(m)
                    break
            else:
                raise ValueError(f"start position: team {team} can't drop in {col}")
        return moves

    def plans(self) -> dict:
        return {k: [list(p) for p in v] for k, v in (self.settings["plans"] or {}).items()}

    # ------------------------------------------------------------------ the grid
    def grid(self, board=None):
        """grid[c][r]: team of the disc in column c (0..6), row r (0 = bottom), or None."""
        board = board or self.board
        g = [[None] * ROWS for _ in range(COLS)]
        for c in range(COLS):
            for r, pid in enumerate(board.cols[f"c{c + 1}"]):
                g[c][r] = board.pieces[pid].team
        return g

    def winner(self, board=None):
        g = self.grid(board)
        for c in range(COLS):
            for r in range(ROWS):
                t = g[c][r]
                if t is None:
                    continue
                for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    cells = [(c + i * dc, r + i * dr) for i in range(self.k)]
                    if all(0 <= a < COLS and 0 <= b < ROWS and g[a][b] == t for a, b in cells):
                        return t, [f"c{a + 1}r{b + 1}" for a, b in cells]
        return None, None

    def over(self) -> bool:
        if self.winner()[0] is not None or self.turn >= self.max_turns:
            return True
        if all(len(v) >= ROWS for v in self.board.cols.values()):
            return True
        return self.stalled()

    def outcome(self) -> dict:
        w, ln = self.winner()
        return {"winner": w, "line": ln, "draw": w is None, "turns": self.turn,
                "passes": sum(1 for h in self.history if h["kind"] == "pass")}

    # ------------------------------------------------------------------ text
    def rules_text(self, arm: int) -> str:
        t = self.team_of(arm)
        order = ", ".join(f"arm {a} (team {self.team_of(a)})" for a in self.order)
        reach = [c for c in self.targets(self.board) if self.board.can_reach(arm, c)]
        return "\n".join([
            "Game: Connect Four in teams of two. The rack has 7 columns (c1 to c7) and 6 rows; a disc dropped in a "
            "column falls to the lowest free row.",
            f"Team A (X) is arms {' and '.join(map(str, self.teams['A']))}; team B (O) is arms "
            f"{' and '.join(map(str, self.teams['B']))}. You are team {t}.",
            f"Turns go round in this order: {order}. On its turn an arm drops one disc from its own supply.",
            (f"Every arm reaches all {COLS} columns." if len(reach) == COLS
             else f"Each arm reaches only some columns: you (arm {arm}) reach {', '.join(reach)}."),
            f"A team wins with {self.k} of its discs in a row, a column or a diagonal. A full rack is a draw.",
        ])

    def render(self, board) -> str:
        g = self.grid(board)
        rows = ["     " + "  ".join(f"c{c + 1}" for c in range(COLS))]
        for r in reversed(range(ROWS)):
            cells = ["." if g[c][r] is None else ("X" if g[c][r] == "A" else "O") for c in range(COLS)]
            rows.append(f"  {r + 1}   " + "   ".join(cells))
        return "\n".join(rows) + "\n(row 1 is the bottom; . empty, X team A, O team B)"

    def board_json(self, board) -> dict:
        g = self.grid(board)
        return {"columns": {f"c{c + 1}": [t for t in g[c] if t is not None] for c in range(COLS)}}
