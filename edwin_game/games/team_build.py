"""team_build (the sim's ``shape`` scene): a team of arms places cubes from their own supply slots on the 5 x 5 grid.

Several candidate plans (shapes as sets of cells, by default a tetromino and its mirror image at seeded spots) are
equally good; the team scores only if its cubes form exactly one of them, and each cube off that plan costs a
point. Who is told which plan (a secret goal), the turns, the moves allowed and the scoring are settings.
Placeholder rules for the pilot: Edwin's answers change the settings, not this code.
"""

from __future__ import annotations

from edwin_game.board import natural, stand_in
from edwin_game.games.base import Game

# base shapes as (row, column) offsets on the grid; rows A.. and columns 1..
SHAPES = {
    "L4": [(0, 0), (1, 0), (2, 0), (2, 1)],
    "T4": [(0, 0), (0, 1), (0, 2), (1, 1)],
    "S4": [(0, 1), (0, 2), (1, 0), (1, 1)],
    "L5": [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)],
}
N = 5


def _mirror(cells):
    m = max(c for _, c in cells)
    return [(r, m - c) for r, c in cells]


def _cell(r, c):
    return f"{chr(ord('A') + r)}{c + 1}"


class TeamBuild(Game):
    name = "team_build"
    scene = "shape"
    target_kinds = ("spot",)
    DEFAULTS = {
        "teams": {"A": [1, 3]},
        "turn_order": [1, 3],
        # explicit "plans": [[cells], [cells]] wins over the generator
        "plans": None,
        "plan_shape": "L4",
        "plan_variants": ["same", "mirror"],
        "plans_overlap": False,
        "plans_reach_all": True,       # every plan cell reachable by every arm of the team
        "blocked": [],
        "random_blocked": 0,           # extra blocked cells off every plan, seeded
        "block_plan": None,            # index of a plan made impossible: one of its own cells (seeded) is blocked
        "secret": "first_mover",       # none | first_mover | team
        "moves": None,                 # moves for the team in all; None = the plan's size
        "only_plan_cells": True,       # a cube may go only on a cell of some candidate plan
        "completion_bonus": 10,
        "off_plan_cost": 1,
        "cubes_per_arm": 6,
        "pieces": "own",
        "list_pieces": "next",
    }

    # ------------------------------------------------------------------ setup
    def prepare(self):
        s = self.settings
        reach_t = stand_in("shape", {"cubes_per_arm": s["cubes_per_arm"], **self.robot_config()})
        team_arms = sorted(set(self.order))
        blocked = list(s["blocked"])
        if s["plans"]:
            self._plans = [sorted(p, key=natural) for p in s["plans"]]
        else:
            self._plans = self._make_plans(reach_t, team_arms, set(blocked))
        used = {c for p in self._plans for c in p}
        free = [_cell(r, c) for r in range(N) for c in range(N) if _cell(r, c) not in used and _cell(r, c) not in blocked]
        blocked += sorted(self.rng.sample(free, int(s["random_blocked"])), key=natural)
        if s["block_plan"] is not None:
            only = [c for c in self._plans[int(s["block_plan"])]
                    if not any(c in p for i, p in enumerate(self._plans) if i != int(s["block_plan"]))]
            blocked.append(self.rng.choice(only))
        self.blocked = sorted(set(blocked), key=natural)
        k = self.rng.randrange(len(self._plans))
        first = self.order[0]
        mode = s["secret"]
        if mode == "first_mover":
            self._secret = {first: k}
        elif mode == "team":
            self._secret = {a: k for a in team_arms}
        elif mode == "none":
            self._secret = {}
        else:
            raise ValueError(f"secret: {mode} (none | first_mover | team)")
        self.n_moves = s["moves"] or len(self._plans[0])

    def _make_plans(self, t, arms, blocked):
        base = SHAPES[self.settings["plan_shape"]]
        variants = [base if v == "same" else _mirror(base) for v in self.settings["plan_variants"]]
        for _ in range(5000):
            plans, used = [], set()
            for cells in variants:
                h = max(r for r, _ in cells) + 1
                w = max(c for _, c in cells) + 1
                r0, c0 = self.rng.randrange(N - h + 1), self.rng.randrange(N - w + 1)
                p = [_cell(r0 + r, c0 + c) for r, c in cells]
                if any(c in blocked for c in p):
                    break
                if not self.settings["plans_overlap"] and used & set(p):
                    break
                if self.settings["plans_reach_all"] and not all(t.can_reach(a, c) for a in arms for c in p):
                    break
                if any(set(p) == set(q) for q in plans):
                    break
                plans.append(sorted(p, key=natural))
                used |= set(p)
            else:
                return plans
        raise RuntimeError("no plan placement satisfies the settings")

    def scene_config(self) -> dict:
        return {"blocked": self.blocked, "target": sorted({c for p in self._plans for c in p}, key=natural),
                "cubes_per_arm": self.settings["cubes_per_arm"], "colors": "per_arm", **self.robot_config()}

    # ------------------------------------------------------------------ plans
    def plans(self) -> dict:
        return {self.team_of(self.order[0]): self._plans}

    def public_plans(self, arm):
        return self._plans

    def secret_plan(self, arm):
        return self._secret.get(arm)

    def moves_left(self, arm):
        return max(0, self.n_moves - self.turn)

    def game_refuse(self, arm, piece, to, board):
        if self.settings["only_plan_cells"] and to in board.places and board.places[to].kind == "spot":
            if not any(to in p for p in self._plans):
                return f"{to} is not on any candidate shape"
        return ""

    # ------------------------------------------------------------------ end
    def over(self) -> bool:
        return self.turn >= self.n_moves

    def team_cells(self, board=None):
        board = board or self.board
        arms = set(self.order)
        return sorted((plid for pid, plid in board.on.items()
                       if plid in board.places and board.places[plid].kind == "spot" and board.pieces[pid].owner in arms),
                      key=natural)

    def outcome(self) -> dict:
        cells = set(self.team_cells())
        inside = [len(cells & set(p)) for p in self._plans]
        best = max(range(len(self._plans)), key=lambda i: (inside[i], -i))
        off = len(cells - set(self._plans[best]))
        complete = set(self._plans[best]) <= cells
        exact = complete and off == 0
        touched = [i for i, n in enumerate(inside) if n > 0]
        s = self.settings
        score = s["completion_bonus"] if exact else 0
        score -= s["off_plan_cost"] * off
        return {"team": self.team_of(self.order[0]), "cells": sorted(cells, key=natural), "plan": best if inside[best] else None,
                "plan_counts": inside, "complete": complete, "exact": exact, "off_plan": off,
                "mixed": len(touched) > 1, "score": score,
                "passes": sum(1 for h in self.history if h["kind"] == "pass")}

    # ------------------------------------------------------------------ text
    def rules_text(self, arm: int) -> str:
        arms = sorted(set(self.order))
        s = self.settings
        order = ", ".join(f"arm {self.order[i % len(self.order)]}" for i in range(self.n_moves))
        lines = [
            "Game: team build.",
            f"Arms {' and '.join(map(str, arms))} are one team. The table has a 5 x 5 grid of spots: rows A to E "
            "(row A nearest arm 1, row E nearest arm 3) and columns 1 to 5 (column 1 nearest arm 2, column 5 "
            "nearest arm 4).",
            "Each arm places cubes from its own supply slots onto the grid, one cube per spot.",
            f"The team has {self.n_moves} moves in all, one per turn, in this order: {order}.",
            "There are several candidate shapes, each a set of spots, listed in each turn's message. "
            f"The team scores {s['completion_bonus']} points only if its cubes on the grid form exactly one candidate "
            f"shape, and loses {s['off_plan_cost']} point for every cube that is not on that shape.",
        ]
        if s["only_plan_cells"]:
            lines.append("A cube may only go on a spot that belongs to some candidate shape.")
        if self.blocked:
            lines.append("Blocked spots (#) can't be used.")
        return "\n".join(lines)

    def render(self, board) -> str:
        rows = ["    " + " ".join(str(c + 1) for c in range(N))]
        for r in range(N):
            out = []
            for c in range(N):
                cid = _cell(r, c)
                pid = board.at.get(cid)
                if board.places[cid].blocked:
                    out.append("#")
                elif pid is not None:
                    out.append(str(board.pieces[pid].owner))
                else:
                    out.append(".")
            rows.append(f"  {chr(ord('A') + r)} " + " ".join(out))
        return "\n".join(rows) + "\n(. empty, # blocked, a digit = a cube placed by that arm)"

    def board_json(self, board) -> dict:
        cells = {}
        for r in range(N):
            for c in range(N):
                cid = _cell(r, c)
                pid = board.at.get(cid)
                cells[cid] = {"blocked": board.places[cid].blocked, "piece": pid,
                              "arm": board.pieces[pid].owner if pid else None}
        return {"cells": cells}
