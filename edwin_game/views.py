"""What each agent sees, built per agent per turn from the view settings.

    view settings (a config's ``view``, overridable per condition):
      hide:  none | teammate_first | teammates   which teammate moves this agent doesn't see; the board is shown as
             if they hadn't happened (the baseline: "the teammate can't see the first move")
      order: shuffled | canonical                legal moves (and candidate plans) shuffled with the agent's own seed,
             or the same order for everyone
      plan_order: shuffled | canonical            the candidate plans' order (default: as ``order``); canonical
             lists the game's plan 0 first for everyone (a focal point)
      history: all | none                         the list of past moves (the board always shows what's visible)

      board: seen | blind                        blind: the agent isn't told where any piece is (settings under
             ``blind``, below). No board, no history, no supply count; the places listed are those the arm could use on
             an empty board, so none disappears as the game goes; the piece is just called ``next`` and the runner takes
             the arm's next piece. ``hide`` has no effect then.
      blind: {show_turn: false, show_moves_left: false, piece_name: next,
              refusal: lose | generic            a chosen place that can't take the piece: the turn is lost and the
                                                 agent isn't told (lose), or it is told ``refused_text`` and tries again
                                                 (generic: that says the place is taken or full)
              refused_text, lose_rule, generic_rule}   the wording
      tool_text: sim | neutral                   the move tool's description: the sim's own (it names example places,
                                                 such as c4) or one that names none; default sim, blind: neutral
      system: <template>                         replaces the Claude agent's system prompt ({arm} {rules} {piece}
                                                 {refusal_rule})

Everything an agent is shown is in the view; keys under ``_meta`` are for the log and the scripted agents' bookkeeping
and never go into a prompt.
"""

from __future__ import annotations

import json
import random

from edwin_game.games.base import Move

VIEW_DEFAULTS = {"hide": "none", "order": "shuffled", "history": "all", "plan_order": None,
                 "board": "seen", "blind": None, "tool_text": None, "system": None}
BLIND_DEFAULTS = {
    "show_turn": False,
    "show_moves_left": False,
    "piece_name": "next",
    "refusal": "lose",
    "refused_text": "That move can't be done.",
    "lose_rule": "If the place you choose can't take your piece (it is taken, or the column is full), your turn is "
                 "lost.",
    "generic_rule": "If the place you choose can't take your piece, you are told so and choose again.",
}


def blind_settings(settings: dict | None) -> dict | None:
    """The blind view's settings for a config's ``view``; None if the board is seen."""
    s = dict(VIEW_DEFAULTS, **(settings or {}))
    if s["board"] == "seen":
        return None
    if s["board"] != "blind":
        raise ValueError(f"view.board: {s['board']} (seen | blind)")
    b = dict(BLIND_DEFAULTS, **(s["blind"] or {}))
    unknown = set(b) - set(BLIND_DEFAULTS)
    if unknown:
        raise ValueError(f"view.blind: unknown {sorted(unknown)}")
    if b["refusal"] not in ("lose", "generic"):
        raise ValueError(f"view.blind.refusal: {b['refusal']} (lose | generic)")
    return b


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
    blind = blind_settings(s)
    tool_text = s["tool_text"] or ("neutral" if blind else "sim")
    if tool_text not in ("sim", "neutral"):
        raise ValueError(f"view.tool_text: {tool_text} (sim | neutral)")
    if blind:
        # nothing of the game so far: the places the arm could ever use, from the empty board
        hidden = {i for i, h in enumerate(game.history) if h["kind"] == "move"}
        board = game.board0
        places = list(dict.fromkeys(m.to for m in game.legal_moves(arm, board=board, all_pieces=True)))
        legal = [Move(arm, blind["piece_name"], to) for to in places]
    else:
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
    if s["history"] == "all" and not blind:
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
        "moves_left": game.moves_left(arm) if not blind or blind["show_moves_left"] else None,
        "rules": game.rules_text(arm),
        "blind": blind,
        "tool_text": tool_text,
        "system": s["system"],
        "board_text": None if blind else game.render(board),
        "board": None if blind else game.board_json(board),
        "my_pieces": None if blind else game.supply(arm, board),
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
    blind = view.get("blind")
    turn = "" if blind and not blind["show_turn"] else f"Turn {view['turn']}. "
    out = [f"{turn}You are arm {view['arm']}"
           + (f", team {view['team']}" if view.get("team") else "")
           + (f", with arm {' and arm '.join(map(str, view['teammates']))}." if view["teammates"] else ".")]
    if view.get("moves_left") is not None:
        out.append(f"Moves left for your team, this one included: {view['moves_left']}.")
    if not blind:
        out += ["", "Board:", view["board_text"], "",
                "Board as JSON: " + json.dumps(view["board"], separators=(",", ":"))]
        out.append("")
    if blind:
        pass                                  # no word on what has been played
    elif view["history"]:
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
    if blind:
        out += ["", "Places you can choose (piece -> place):"]
    else:
        out += ["", f"Your pieces in supply: {' '.join(view['my_pieces']) or 'none'}.",
                "Your legal moves (piece -> place):"]
    out += [f"- {m['piece']} -> {m['to']}" for m in view["legal_moves"]]
    return "\n".join(out)
