"""Can the model read its board? A question before it plays: "which pieces are where, from your seat?", scored against
the truth. A model that misreads the board would look like a bad teammate, so this score goes beside its games.

In a config: ``read_check: {boards: 5}``. Before the games, each model answers for ``boards`` boards, from every seat it
plays, in every kind of view it plays with. The boards come from the config's own game, stopped after some random moves;
the board is given as in play (drawing and JSON, or the picture), without the past moves or the legal moves. Each
question is one call, under the run's budget. Answers go to ``<run>/read_check.jsonl``, the scores to the summary.

Score, per board: ``exact`` (every piece in its place, none added), and of all the pieces, how many it got right, missed
or made up. The words it answers in are the view's own: 'B3' and 'arm 1', or 'row 2, column 3' and 'you'.
"""

from __future__ import annotations

import json
import random

from edwin_game import own_text, players, seats
from edwin_game.agents import make_agent
from edwin_game.agents.claude import ROBOTS
from edwin_game.games import make_game
from edwin_game.views import board_lines, build_view, is_own

DEFAULTS = {
    "boards": 5,
    "moves": None,           # how many random moves are on the board; None: a different number each time
    "system": "You control {arm_is}one of four {robot} robot arms around a table.\n\n{rules}",
    "question": "Before you play: which pieces are on the board, and where? Call say_board once with every piece on the "
                "board: its place, and whose it is. Leave out the empty places, the blocked ones and the pieces still "
                "in supply.{columns}",
    "columns": " In a column, give the discs from the bottom up.",
    "tool": "Say which pieces are on the board and where.",
    "place": "The place, written like this: {form}.",
    "whose": "Whose piece it is.",
}


def position(name: str, settings: dict, seed: int, moves: int | None = None):
    """The game after some random legal moves (at least one, never its last)."""
    rng = random.Random(f"read:{name}:{seed}")
    line = []
    g = make_game(name, settings, seed)
    while not g.over():
        can = g.legal_moves(g.to_move())
        line.append(rng.choice(can) if can else None)
        g.play(line[-1]) if line[-1] else g.pass_turn(g.to_move(), "no legal move")
    n = min(moves or rng.randint(1, max(1, len(line) - 1)), max(1, len(line) - 1))
    g = make_game(name, settings, seed)
    for m in line[:n]:
        g.play(m) if m else g.pass_turn(g.to_move(), "no legal move")
    return g


def truth(game, view: dict) -> list[tuple]:
    """What is on the board, in the view's own words: (place, whose), a column's discs from the bottom up."""
    if is_own(view):
        names, _ = own_text.split_words(view["_meta"]["arm"], view["own_words"], view["arm_numbers"])
        b = seats.own_json(game.scene, view["_meta"]["arm"], game.board, game.scene_config(), names)
        team = arm = lambda x: x                                                                     # noqa: E731
    else:
        b = game.board_json(game.board)
        team, arm = "team {}".format, (view.get("calls_them", "arm") + " {}").format
    if "columns" in b:
        return [(c, team(t)) for c, discs in b["columns"].items() for t in discs]
    return [(c, team(v["team"]) if "team" in v else arm(v.get("arm", v.get("player")))) for c, v in b["cells"].items() if v["piece"]]


def question(game, view: dict, settings: dict | None = None, qid: str = "") -> dict:
    """What the model is asked, and the truth. ``settings``: over ``DEFAULTS``."""
    s = {**DEFAULTS, **(settings or {})}
    unknown = set(s) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"read_check: unknown {sorted(unknown)}")
    own, rack, calls = is_own(view), bool(game.board.cols), view.get("calls_them", "arm")
    if calls == "player":
        s["system"] = players.in_players(s["system"], view["players"])
    teams = any(p.team is not None for p in game.board.pieces.values())
    if own:
        names, _ = own_text.split_words(view["_meta"]["arm"], view["own_words"], view["arm_numbers"])
        w = {**seats.WORDS, **names}
        form = w["column"].format(col="<number>") if rack else w["cell"].format(row="<number>", col="<number>")
        whose = [w["your_team"], w["other_team"]] if teams else [view["arm"], *view["teammates"], *view["opponents"]]
        number = view["_meta"]["arm"] if view["arm_numbers"] else None
    else:
        form = "c<number>" if rack else "<row letter><column number>"
        whose = [f"team {t}" for t in game.teams] if teams else [f"{calls} {a}" for a in game.active_arms]
        number = view["arm"]
    item = {"type": "object", "additionalProperties": False, "required": ["place", "whose"], "properties": {
        "place": {"type": "string", "description": s["place"].format(form=form)},
        "whose": {"type": "string", "enum": whose, "description": s["whose"]}}}
    tool = {"name": "say_board", "description": s["tool"], "strict": True, "input_schema": {
        "type": "object", "additionalProperties": False, "required": ["pieces"],
        "properties": {"pieces": {"type": "array", "items": item}}}}
    robot = ROBOTS.get(view["robot"], view["robot"])
    return {"id": qid, "tool": tool, "picture": view["picture"], "truth": truth(game, view),
            "system": s["system"].format(arm_is=f"{calls} {number}, " if number else "", robot=robot, rules=view["rules"]),
            "text": "\n".join([*board_lines(view), "", s["question"].format(columns=s["columns"] if rack else "")])}


def score(true: list[tuple], said: list[dict] | None, rack: bool) -> dict:
    """``said``: the model's [{place, whose}], in any order (a column's discs from the bottom up)."""
    def key(pairs):
        seen, out = {}, set()
        for place, whose in pairs:
            p = seats._norm(place)
            seen[p] = seen.get(p, 0) + 1
            # a rack: which disc of the column; a grid: a place said twice is one piece too many
            out.add((p, seen[p] if rack or seen[p] > 1 else 1, seats._norm(whose)))
        return out

    a = key(true)
    b = key((x.get("place"), x.get("whose")) for x in said or [] if isinstance(x, dict))
    return {"answered": said is not None, "exact": said is not None and a == b, "pieces": len(a), "right": len(a & b),
            "missed": len(a - b), "made_up": len(b - a)}


def run(name: str, conds: dict, settings: dict | bool, ctx, path: str, seed: int = 0) -> list[dict]:
    """Every (agent, view, seat) of the conditions once. One row each: the agent, its seat and view, and its scores."""
    s = {**DEFAULTS, **(settings if isinstance(settings, dict) else {})}
    rows, asked = {}, set()
    from edwin_game.agents.claude import FatalAPIError
    from edwin_game.spend import BudgetExceeded

    with open(path, "w") as f:
        for cond in conds.values():
            for arm in sorted(cond["agents"]):
                spec, view_set = cond["agents"][arm], cond["view"]
                shown = {k: v for k, v in view_set.items() if k not in ("hide", "order", "plan_order", "history")}
                same = json.dumps([spec, shown, cond["settings"], arm], sort_keys=True, default=str)
                agent = make_agent(spec, arm, f"read:{seed}", ctx)
                blind = view_set.get("board", "seen") == "blind"
                if same in asked or blind or not hasattr(agent, "read"):      # a scripted agent, or no board to read
                    continue
                asked.add(same)
                row = {"condition": cond["name"], "arm": arm, "agent": getattr(agent, "model", spec["kind"]),
                       "view": view_set.get("kind", "world_text"), "boards": 0, "answered": 0, "exact": 0, "pieces": 0,
                       "right": 0, "missed": 0, "made_up": 0}
                rows[same] = row
                for k in range(seed, seed + int(s["boards"])):
                    g = position(name, cond["settings"], k, s["moves"])
                    g.tag = f"read/{cond['name']}/{k}"
                    show = getattr(ctx, "pictures", None)
                    view = build_view(g, arm, {**view_set, "hide": "none"},
                                      picture=show(g, arm, row["view"]) if show and row["view"].endswith("picture") else None)
                    q = question(g, view, s, f"read/{cond['name']}/{arm}/{k}")
                    try:
                        said, llm = agent.read(q)
                    except (BudgetExceeded, FatalAPIError) as e:
                        f.write(json.dumps({"type": "stopped", "why": str(e)}) + "\n")
                        if isinstance(e, FatalAPIError):
                            ctx.fatal = str(e)
                        return list(rows.values())
                    got = score(q["truth"], said, bool(g.board.cols))
                    f.write(json.dumps({"type": "read", "seed": k, **{x: row[x] for x in ("condition", "arm", "agent", "view")},
                                        "truth": q["truth"], "said": said, "score": got, "llm": llm,
                                        **({"picture": getattr(show, "info", {}).get(view["picture"], view["picture"])}
                                           if view["picture"] else {})}, default=str) + "\n")
                    row["boards"] += 1
                    for x in ("answered", "exact", "pieces", "right", "missed", "made_up"):
                        row[x] += int(got[x])
    return list(rows.values())


def table(rows: list[dict]) -> list[str]:
    out = ["| model | view | seat | boards read without a mistake | pieces right | missed | made up |", "|---|---|---|---|---|---|---|"]
    return out + [f"| {r['agent']} | {r['view']} | {r['arm']} | {r['exact']} of {r['boards']} | {r['right']} of {r['pieces']} "
                  f"| {r['missed']} | {r['made_up']} |" for r in rows]
