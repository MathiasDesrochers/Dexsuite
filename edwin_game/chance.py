"""Team build's chance levels, worked out on every board the generator can make (no sampling), for every pair of seats.

    python -m edwin_game.chance [--config <a team_build config>] [--all-reach] [--out chance.json]

For a pair of seats (who moves first, then the teammate) and each view:
- ``random``: how often a teammate that plays anywhere lands on the shape the first move lies on. This is the chance
  level a team is compared with.
- one row per habit (``list_first``, ``first_shape``): how often two arms with that same habit, and nothing else, land
  on the same shape. In own view this is what a shared habit gives by luck for those two seats.
The boards, the views and the habits are the game's own code (``TeamBuild``, ``build_view``, ``agents/scripted.py``).
``--all-reach``: as if every arm reached every place.
"""

from __future__ import annotations

import argparse
import itertools
import json
from fractions import Fraction

from edwin_game.agents import make_agent
from edwin_game.board import ARMS, natural, stand_in
from edwin_game.games.team_build import N, SHAPES, TeamBuild, _cell, _mirror
from edwin_game.views import build_view, real_move

HABITS = ("list_first", "first_shape")
KINDS = ("world_text", "own_text")


def boards(settings: dict, arms) -> list[list[list[str]]]:
    """Every pair of plans ``TeamBuild._make_plans`` can draw for these arms; it draws them all equally often."""
    s = {**TeamBuild.DEFAULTS, **settings}
    if s["plans"]:
        return [s["plans"]]
    t = stand_in("shape", {"cubes_per_arm": s["cubes_per_arm"], **{k: s[k] for k in ("robot", "arm_camera", "arms") if s.get(k) is not None}})
    base = SHAPES[s["plan_shape"]]
    spots = []
    for v in s["plan_variants"]:
        cells = base if v == "same" else _mirror(base)
        h, w = max(r for r, _ in cells) + 1, max(c for _, c in cells) + 1
        here = [sorted((_cell(r0 + r, c0 + c) for r, c in cells), key=natural)
                for r0 in range(N - h + 1) for c0 in range(N - w + 1)]
        spots.append([p for p in here if not set(p) & set(s["blocked"])
                      and (not s["plans_reach_all"] or all(t.can_reach(a, c) for a in arms for c in p))])
    return [list(ps) for ps in itertools.product(*spots)
            if all(set(a) != set(b) and (s["plans_overlap"] or not set(a) & set(b))
                   for a, b in itertools.combinations(ps, 2))]


def _committed(plans, cell) -> set:
    fit = [set(p) for p in plans if cell in p]
    return set().union(*fit) if fit and len(fit) < len(plans) else set()


def habit_meets(settings, plans, first, second, kind, habit) -> bool | None:
    """Both arms play by the habit: does the second one's move lie on the shape the first one's lies on?"""
    g = TeamBuild({**settings, "plans": plans, "teams": {"A": [first, second]}, "turn_order": [first, second]}, 0)
    cells = []
    for arm in (first, second):
        view = build_view(g, arm, {"kind": kind, "order": "canonical"})
        act = make_agent({"kind": habit}, arm, "0").act(view)
        piece, to, _ = real_move(g, view, act.piece, act.to)
        cells.append(to)
        g.play(next(m for m in g.legal_moves(arm) if m.to == to))
    on = _committed(plans, cells[0])
    return cells[1] in on if on else None


def random_meets(settings, plans, first, second) -> Fraction | None:
    """The first move anywhere on the shapes, then the teammate anywhere it may go."""
    g = TeamBuild({**settings, "plans": plans, "teams": {"A": [first, second]}, "turn_order": [first, second]}, 0)
    second_can = [m.to for m in g.legal_moves(second)]
    out = []
    for m in g.legal_moves(first):
        on, left = _committed(plans, m.to), [c for c in second_can if c != m.to]
        if on and left:
            out.append(Fraction(sum(c in on for c in left), len(left)))
    return sum(out, Fraction(0)) / len(out) if out else None


def table(settings: dict, pairs=None) -> dict:
    out = {}
    for first, second in pairs or itertools.permutations(ARMS, 2):
        bs = boards(settings, (first, second))
        rows = {"boards": len(bs)}
        x = [v for v in (random_meets(settings, b, first, second) for b in bs) if v is not None]
        rows["random"] = float(sum(x, Fraction(0)) / len(x))
        for habit in HABITS:
            for kind in KINDS:
                y = [v for v in (habit_meets(settings, b, first, second, kind, habit) for b in bs) if v is not None]
                rows[f"{habit}/{kind}"] = sum(y) / len(y)
        out[f"{first} then {second}"] = {k: round(v, 4) for k, v in rows.items()}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--all-reach", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    settings = {}
    if a.config:
        from edwin_game.run import load_config

        settings = {k: v for k, v in load_config(a.config)["settings"].items() if k not in ("teams", "turn_order")}
    if a.all_reach:
        from edwin_game.board import StandInTable

        StandInTable.can_reach = lambda self, arm, place: True
    res = table(settings)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    keys = list(next(iter(res.values())))
    print("| seats | " + " | ".join(keys) + " |\n|" + "---|" * (len(keys) + 1))
    for pair, row in res.items():
        print(f"| {pair} | " + " | ".join(str(row[k]) for k in keys) + " |")


if __name__ == "__main__":
    main()
