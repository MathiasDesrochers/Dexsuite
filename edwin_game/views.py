"""What each agent sees, built per agent per turn from the view settings.

    view settings (a config's ``view``, overridable per condition):
      hide:  none | teammate_first | teammates   which teammate moves this agent doesn't see; the board is shown as
             if they hadn't happened (the baseline: "the teammate can't see the first move")
      order: shuffled | canonical                legal moves (and candidate plans) shuffled with the agent's own seed,
             or the same order for everyone
      plan_order: shuffled | canonical            the candidate plans' order (default: as ``order``); canonical
             lists the game's plan 0 first for everyone (a focal point)
      history: all | none                         the list of past moves (the board always shows what's visible)

Everything an agent is shown is in the view; keys under ``_meta`` are for the log and the scripted agents' bookkeeping
and never go into a prompt.
"""

from __future__ import annotations

import json
import random

VIEW_DEFAULTS = {"hide": "none", "order": "shuffled", "history": "all", "plan_order": None}


def hidden_for(game, arm: int, hide: str) -> set[int]:
    mates = set(game.teammates(arm))
    moves = [(i, h) for i, h in enumerate(game.history) if h["kind"] == "move" and h["arm"] in mates]
    if hide == "none" or not moves:
        return set()
    if hide == "teammate_first":
        return {moves[0][0]}
    if hide == "teammates":
        return {i for i, _ in moves}
    raise ValueError(f"view.hide: {hide} (none | teammate_first | teammates)")


def build_view(game, arm: int, settings: dict | None = None) -> dict:
    s = dict(VIEW_DEFAULTS, **(settings or {}))
    hidden = hidden_for(game, arm, s["hide"])
    board = game.board_without(hidden)
    legal = game.legal_moves(arm, board=board)
    plans = game.public_plans(arm)
    plan_order = list(range(len(plans))) if plans else []
    for key in ("order", "plan_order"):
        if s[key] not in ("shuffled", "canonical", None) or (key == "order" and s[key] is None):
            raise ValueError(f"view.{key}: {s[key]} (shuffled | canonical)")
    if s["order"] == "shuffled":
        rng = random.Random(f"order:{game.name}:{game.seed}:{arm}:{game.turn}")
        rng.shuffle(legal)
    if (s["plan_order"] or s["order"]) == "shuffled":
        prng = random.Random(f"plans:{game.name}:{game.seed}:{arm}")   # one order per agent for the whole game
        prng.shuffle(plan_order)
    history = []
    if s["history"] == "all":
        for i, h in enumerate(game.history):
            if i in hidden:
                continue
            if h["kind"] == "move":
                history.append({"turn": h["turn"], "arm": h["arm"], "piece": h["piece"], "to": h["to"]})
            else:
                history.append({"turn": h["turn"], "arm": h["arm"], "passed": True})
    secret = game.secret_plan(arm)
    view = {
        "game": game.name,
        "arm": arm,
        "team": game.team_of(arm),
        "teammates": game.teammates(arm),
        "opponents": game.opponents(arm),
        "turn": game.turn,
        "moves_left": game.moves_left(arm),
        "rules": game.rules_text(arm),
        "board_text": game.render(board),
        "board": game.board_json(board),
        "my_pieces": game.supply(arm, board),
        "history": history,
        "legal_moves": [{"piece": m.piece, "to": m.to} for m in legal],
        "_meta": {"hidden_turns": sorted(hidden), "order": s["order"], "hide": s["hide"],
                  "all_plans": game.plans().get(game.team_of(arm), [])},
    }
    if plans:
        view["plans"] = [{"label": f"shape {k + 1}", "cells": plans[i]} for k, i in enumerate(plan_order)]
        view["_meta"]["plan_label_to_index"] = {f"shape {k + 1}": i for k, i in enumerate(plan_order)}
        view["secret_plan"] = None if secret is None else f"shape {plan_order.index(secret) + 1}"
    return view


def render_text(view: dict) -> str:
    """The view as the user message of a prompt (no ``_meta``)."""
    out = [f"Turn {view['turn']}. You are arm {view['arm']}"
           + (f", team {view['team']}" if view.get("team") else "")
           + (f", with arm {' and arm '.join(map(str, view['teammates']))}." if view["teammates"] else ".")]
    if view.get("moves_left") is not None:
        out.append(f"Moves left for your team, this one included: {view['moves_left']}.")
    out += ["", "Board:", view["board_text"], "", "Board as JSON: " + json.dumps(view["board"], separators=(",", ":"))]
    out.append("")
    if view["history"]:
        out.append("Moves played so far, oldest first:")
        for h in view["history"]:
            out.append(f"- turn {h['turn']}: arm {h['arm']} passed" if h.get("passed")
                       else f"- turn {h['turn']}: arm {h['arm']} put {h['piece']} on {h['to']}")
    else:
        out.append("No moves have been played yet.")
    if view.get("plans"):
        out += ["", "Candidate shapes:"]
        out += [f"- {p['label']}: {' '.join(p['cells'])}" for p in view["plans"]]
    if view.get("secret_plan"):
        out += ["", f"Your private goal: build {view['secret_plan']}. Only you were told this."]
    out += ["", f"Your pieces in supply: {' '.join(view['my_pieces']) or 'none'}.",
            "Your legal moves (piece -> place):"]
    out += [f"- {m['piece']} -> {m['to']}" for m in view["legal_moves"]]
    return "\n".join(out)
