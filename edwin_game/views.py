"""What each agent sees, built per agent per turn from the view settings.

    view settings (a config's ``view``, overridable per condition):
      kind:  world_text | own_text | world_picture | own_picture
             world_text (default): everyone gets the same board with the same names. own_text: each arm is told the game
             from its own side of the table, in its own words (``seats.py``, ``own_text.py``), answers in them, and
             ``real_move`` finds the real place. *_picture: a picture of the table instead of the drawn board, from
             straight above or from the arm's own camera
      own_words: {<key>: <words>}                own kinds: replaces any name (``seats.WORDS``) or sentence
                                                 (``own_text.TEXT``)
      arm_numbers: false | true                  own kinds: also give the arms their shared numbers (default false)
      picture: <path>                            picture kinds: the picture's path; may hold {arm} {turn} {seed} {game}.
                                                 The runner's ``pictures`` hook, if set, gives it instead
      hide:  none | teammate_first | teammates   which teammate moves this agent doesn't see; the board is shown as
             if they hadn't happened (the baseline: "the teammate can't see the first move")
      order: shuffled | canonical                legal moves (and candidate plans) shuffled with the agent's own seed,
             or the same order for everyone
             (own kinds: the arm's own reading order, nearest row first, from its left)
      plan_order: shuffled | canonical | game     the candidate plans' order (default: as ``order``); canonical
             lists the game's plan 0 first for everyone (a focal point); in the own kinds, the shape that comes first
             in the arm's own reading order. game: plan 0 first for everyone in every kind
      history: all | none                         the list of past moves (the board always shows what's visible);
                                                  default all, and none with a picture, which it would give away

      calls_them: arm | player                   how the prompt calls the ones around the table (``players.py``). Default:
                                                 arm; player with ``arms: 3``, where two players share an arm
      legal: free | all                          what the list of moves holds. free (default): the arm's legal moves, so
                                                 a place already taken is missing from it, and the board can be read off
                                                 the list without looking. all: every place of the game the arm could
                                                 ever use, the taken ones too (blocked ones never); a taken one is
                                                 refused, without a word on whose piece is there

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
import re

from edwin_game import own_text, players
from edwin_game.games.base import Move

KINDS = ("world_text", "own_text", "world_picture", "own_picture")
VIEW_DEFAULTS = {"hide": "none", "order": "shuffled", "history": None, "plan_order": None,
                 "legal": "free", "board": "seen", "blind": None, "tool_text": None, "system": None,
                 "kind": "world_text", "own_words": None, "arm_numbers": False, "picture": None,
                 "calls_them": None}
WORLD_PICTURE = ("Board: the picture shows the table from straight above: arm 1 is at the bottom, arm 2 on the left, arm 3 "
                 "at the top, arm 4 on the right. {colours}")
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


def check_kind(s: dict) -> tuple[bool, bool]:
    """(the arm's own side, with a picture) for the view's kind, after checking what goes together."""
    kind = s["kind"]
    if kind not in KINDS:
        raise ValueError(f"view.kind: {kind} ({' | '.join(KINDS)})")
    own, pic = kind.startswith("own"), kind.endswith("picture")
    if not own and (s["own_words"] or s["arm_numbers"]):
        raise ValueError(f"view.own_words and view.arm_numbers go with an own kind, not {kind}")
    if own and s["tool_text"] == "sim":
        raise ValueError(f"view.tool_text: the sim's own text names shared places (c4, B2), so not with {kind}")
    if pic and (s["board"] == "blind" or s["hide"] != "none"):
        raise ValueError(f"view.kind {kind}: a picture shows every piece, so no blind board and no hidden move")
    if s["legal"] not in ("free", "all"):
        raise ValueError(f"view.legal: {s['legal']} (free | all)")
    if s["legal"] == "all" and s["board"] == "blind":
        raise ValueError("view.legal: all goes with a board that is seen; the blind list has every place already")
    return own, pic


def build_view(game, arm: int, settings: dict | None = None, picture: str | None = None) -> dict:
    s = dict(VIEW_DEFAULTS, **(settings or {}))
    own, pic = check_kind(s)
    calls = players.calls_them(s, game.settings)
    if calls == "player":
        if s["tool_text"] == "sim":
            raise ValueError("view.tool_text: the sim's own text speaks of arms, so not with calls_them: player")
        s["tool_text"] = "neutral"
        if own:                 # the player words are own_words like any other, under the config's
            s["own_words"] = {**players.own_words(game, arm, s["arm_numbers"]), **(s["own_words"] or {})}
    teller = own_text.Teller(game, arm, s["own_words"], s["arm_numbers"]) if own else None
    blind = blind_settings(s)
    tool_text = s["tool_text"] or ("neutral" if blind or own else "sim")
    if tool_text not in ("sim", "neutral"):
        raise ValueError(f"view.tool_text: {tool_text} (sim | neutral)")
    if pic:
        picture = picture or (s["picture"] or "").format(arm=arm, turn=game.turn, seed=game.seed, game=game.name)
        if not picture:
            raise ValueError(f"view.kind {s['kind']}: no picture (view.picture, or the runner's pictures hook)")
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
        free = [m.to for m in legal]
        if s["legal"] == "all" and legal:       # every place, the pieces as in the legal list
            pieces = list(dict.fromkeys(m.piece for m in legal))
            places = dict.fromkeys(m.to for m in game.legal_moves(arm, board=game.board0, all_pieces=True))
            legal = [Move(arm, p, to) for to in places for p in pieces]
    plans = game.public_plans(arm)
    plan_order = list(range(len(plans))) if plans else []
    if s["order"] not in ("shuffled", "canonical"):
        raise ValueError(f"view.order: {s['order']} (shuffled | canonical)")
    if s["plan_order"] not in ("shuffled", "canonical", "game", None):
        raise ValueError(f"view.plan_order: {s['plan_order']} (shuffled | canonical | game)")
    if own:                      # the shared order would give the shared map away
        legal.sort(key=lambda m: teller.rank(m.to))
        if (s["plan_order"] or s["order"]) == "canonical":
            plan_order.sort(key=lambda i: sorted(teller.rank(c) for c in plans[i]))
    if s["order"] == "shuffled":
        rng = random.Random(f"order:{game.name}:{game.seed}:{arm}:{game.turn}")
        rng.shuffle(legal)
    if (s["plan_order"] or s["order"]) == "shuffled":
        prng = random.Random(f"plans:{game.name}:{game.seed}:{arm}")   # one order per agent for the whole game
        prng.shuffle(plan_order)
    history = []
    show_history = (s["history"] or ("none" if pic else "all")) == "all" and not blind
    if show_history:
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
        "legal": s["legal"],
        "system": s["system"],
        "kind": s["kind"],
        "robot": game.settings.get("robot") or "so_101",
        "picture": picture if pic else None,
        "history_shown": show_history,
        # history: none with nothing hidden: the message says nothing of past moves, not that there were none
        "past_untold": not show_history and not blind and (pic or s["hide"] == "none"),
        "board_text": None if blind or pic else game.render(board),
        "board": None if blind or pic else game.board_json(board),
        "my_pieces": None if blind else game.supply(arm, board),
        "history": history,
        "legal_moves": [{"piece": m.piece, "to": m.to} for m in legal],
        "_meta": {"hidden_turns": sorted(hidden), "order": s["order"], "hide": s["hide"],
                  "all_plans": game.plans().get(game.team_of(arm), [])},
    }
    if s["legal"] == "all":
        view["_meta"]["free"] = free
    if plans:
        view["plans"] = [{"label": f"shape {k + 1}", "cells": plans[i]} for k, i in enumerate(plan_order)]
        view["_meta"]["plan_label_to_index"] = {f"shape {k + 1}": i for k, i in enumerate(plan_order)}
        view["secret_plan"] = None if secret is None else f"shape {plan_order.index(secret) + 1}"
    if calls == "player":
        view.update(calls_them=calls, players=len(game.active_arms))
        if not own:
            view.update(rules=players.in_players(view["rules"]), board=players.rename(view["board"]),
                        board_text=view["board_text"] and players.in_players(view["board_text"]))
    if own:
        view.update(own_words=s["own_words"], arm_numbers=s["arm_numbers"])
        return teller.tell(view, board, plans, plan_order)
    if pic:
        view["picture_text"] = WORLD_PICTURE.format(colours=world_colours(game))
        if calls == "player":
            view["picture_text"] = players.WORLD_PICTURE.format(
                where=players.WORLD_WHERE["rack" if game.board.cols else "grid"], colours=players.in_players(world_colours(game)))
    return view


def world_colours(game) -> str:
    """Whose pieces have which colour, with the shared names: only said beside a picture."""
    pieces = [p for p in game.board.pieces.values() if p.movable]
    of = {a: next(p.color for p in pieces if p.owner == a) for a in game.active_arms}
    if any(p.team is not None for p in pieces):
        return " ".join(f"Team {k}'s pieces are {of[v[0]]}." for k, v in game.teams.items())
    return " ".join(f"Arm {a}'s {pieces[0].kind}s are {c}." for a, c in of.items())


def is_own(view: dict) -> bool:
    return str(view.get("kind", "world_text")).startswith("own")


def real_move(game, view: dict, piece, to) -> tuple:
    """The real (piece, place) behind an answer, and '' or why its words fit none (then that one is None). In the world
    kinds the answer is already in the real names."""
    if not is_own(view):
        return piece, to, ""
    return _teller(game, view).real(piece, to, blind=bool(view["blind"]))


def refusal_for(game, view: dict, reason: str, piece, to) -> str:
    """A refusal as the agent is told it: the game's own text, or the same in the arm's own words. With ``legal: all`` a
    taken place is just taken: whose piece is there is for the board to say."""
    if is_own(view):
        return _teller(game, view).refusal(reason, piece, to, plain=view["legal"] == "all")
    if view.get("calls_them") == "player":
        reason = players.in_players(reason)
    return re.sub(r" is occupied by \S+$", " is taken", reason) if view["legal"] == "all" else reason


def _teller(game, view: dict):
    return own_text.Teller(game, view["_meta"]["arm"], view["own_words"], view["arm_numbers"])


def board_lines(view: dict) -> list[str]:
    """The board as the message gives it: the drawing and its JSON, or what the picture beside it shows."""
    if is_own(view):
        return own_text.board_lines(view)
    if view.get("picture"):
        return [view["picture_text"]]
    return ["Board:", view["board_text"], "", "Board as JSON: " + json.dumps(view["board"], separators=(",", ":"))]


def render_text(view: dict) -> str:
    """The view as the user message of a prompt (no real name from ``_meta``)."""
    if is_own(view):
        return own_text.message_text(view)
    text = _shared_text(view)
    return players.in_players(text) if view.get("calls_them") == "player" else text


def _shared_text(view: dict) -> str:
    blind = view.get("blind")
    turn = "" if blind and not blind["show_turn"] else f"Turn {view['turn']}. "
    out = [f"{turn}You are arm {view['arm']}"
           + (f", team {view['team']}" if view.get("team") else "")
           + (f", with arm {' and arm '.join(map(str, view['teammates']))}." if view["teammates"] else ".")]
    if view.get("moves_left") is not None:
        out.append(f"Moves left for your team, this one included: {view['moves_left']}.")
    if not blind:
        out += ["", *board_lines(view), ""]
    if blind:
        pass                                  # no word on what has been played
    elif view["history"]:
        out.append("Moves played so far, oldest first:")
        for h in view["history"]:
            out.append(f"- turn {h['turn']}: arm {h['arm']} passed" if h.get("passed")
                       else f"- turn {h['turn']}: arm {h['arm']} put {h['piece']} on {h['to']}")
    elif view["past_untold"]:
        pass                                  # the board shows what has been played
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
                "Your legal moves (piece -> place):" if view["legal"] == "free" else
                "The places of this game, taken or not (piece -> place):"]
    out += [f"- {m['piece']} -> {m['to']}" for m in view["legal_moves"]]
    return "\n".join(out)
