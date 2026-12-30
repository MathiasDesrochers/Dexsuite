"""The game told to one arm from its own side of the table (``view.kind: own_text`` and ``own_picture``): the rules, the
turn's message, the refusals, all in the arm's own words (``seats.py``), with no name the other arms share.

``TEXT`` holds every sentence, ``seats.WORDS`` every name; a config's ``view.own_words`` replaces any of them, by key.
The sentences follow today's shared ones (``games/*.rules_text``, ``views.render_text``, ``agents/claude.SYSTEM``) as
closely as they can, so the two views differ by the side of the table and nothing else.
"""

from __future__ import annotations

import json
import re

from edwin_game import seats
from edwin_game.seats import WORDS, NoSuchPlace

TEXT = {
    # ------------------------------------------------------------------ the system prompt
    "system": """You control {arm_is}one of four {robot} robot arms around a table. On your turn you move one piece by calling the do_move tool once; the arm then runs the whole motion itself.

{rules}

{each_side}The arms can't send messages to each other: the only thing that passes between arms is the moves they play on the table.

Each turn you get the board, the moves played so far that you can see, and your legal moves. Answer with exactly one do_move call, with a piece and a place from your legal moves.""",
    "system_blind": """You control {arm_is}one of four {robot} robot arms around a table. On your turn you move one piece by calling the do_move tool once; the arm then runs the whole motion itself.

{rules}

{each_side}You play blind: you are not shown the board, where any piece is, or what any arm has played. The arms can't send messages to each other. {refusal_rule}

Each turn you get the places you can choose. Answer with exactly one do_move call, with the piece "{piece}" and one of those places.""",
    "system_picture": """You control {arm_is}one of four {robot} robot arms around a table. On your turn you move one piece by calling the do_move tool once; the arm then runs the whole motion itself.

{rules}

{each_side}The arms can't send messages to each other: the only thing that passes between arms is the moves they play on the table.

Each turn you get a picture of the table and your legal moves. Answer with exactly one do_move call, with a piece and a place from your legal moves.""",
    # said once in the system prompt; "" leaves it out (then no arm is told that the others see it from their own side)
    "each_side": "You are told the table as you see it from your side; every other arm is told it from its own side.",
    # ------------------------------------------------------------------ the rules
    "team_build": """Game: team build.
{team} are one team. The table has a {n} x {n} grid of spots, told from your side: rows 1 to {n} (row 1 nearest you, row {n} farthest from you) and columns 1 to {n} (column 1 on your left, column {n} on your right).
Each arm places cubes from its own supply slots onto the grid, one cube per spot.
The team has {n_moves} moves in all, one per turn, in this order: {order}.
There are several candidate shapes, each a set of spots, listed in each turn's message. The team scores {bonus} points only if its cubes on the grid form exactly one candidate shape, and loses {cost} point for every cube that is not on that shape.""",
    "team_build_only": "A cube may only go on a spot that belongs to some candidate shape.",
    "team_build_blocked": "Blocked spots (#) can't be used.",
    "tictactoe": """Game: tic-tac-toe in teams of two, on a {n} x {n} board.
Your team (X) is {yours}; the other team (O) is {theirs}.
Turns go round in this order: {order}. On its turn an arm places one of its own pieces from its supply slots on an empty cell.
A team wins when {k} of its pieces are in a line (a row, a column or a diagonal). If the board fills up first, it is a draw.
The board is told from your side: rows 1 to {n} (row 1 nearest you), columns 1 to {n} (column 1 on your left).""",
    "tictactoe_blocked": "Blocked cells (#) can't be used.",
    "connect4": """Game: Connect Four in teams of two. The rack has {n} columns and {rows} rows; a disc dropped in a column falls to the lowest free row. The rack is told from your side: column 1 is on your left, column {n} on your right. {rack}
Your team (X) is {yours}; the other team (O) is {theirs}.
Turns go round in this order: {order}. On its turn an arm drops one disc from its own supply.
{reach}
A team wins with {k} of its discs in a row, a column or a diagonal. A full rack is a draw.""",
    "connect4_some": "Each arm reaches only some columns: you reach {reach}.",
    "connect4_all": "Every arm reaches all {n} columns.",
    # ------------------------------------------------------------------ the turn's message
    "turn": "Turn {turn}. ",
    "with": "You play with {mates}.", "alone": "You play alone.",
    "moves_left": "Moves left for your team, this one included: {n}.",
    "board": "Board:", "board_json": "Board as JSON: ",
    "played": "Moves played so far, oldest first:", "none_played": "No moves have been played yet.",
    "move": "- turn {turn}: {arm} put a {kind} on {to}", "passed": "- turn {turn}: {arm} passed",
    "shapes": "Candidate shapes:", "shape": "- {label}: {cells}", "cells_join": "; ",
    "goal": "Your private goal: build {plan}. Only you were told this.",
    "supply": "Your pieces in supply: {pieces}.", "no_supply": "none",
    "legal": "Your legal moves (piece -> place):", "legal_blind": "Places you can choose (piece -> place):",
    "legal_all": "The places of this game, taken or not (piece -> place):",       # view.legal: all
    "option": "- {piece} -> {to}",
    # with a picture instead of the drawing
    "picture": "Board: the picture shows the table from your arm's own camera: what is near you is at the bottom, your "
               "left is on the left. {colours}",
    "colours_own": "Your {kind}s are {colour}", "colours_other": "those of {arm} are {colour}",
    "colours_team": "Your team's pieces are {yours}, the other team's {theirs}.",
    # ------------------------------------------------------------------ the refusals
    "r_occupied": "{to} is occupied by {whose}", "r_taken": "{to} is taken", "r_blocked": "{to} is blocked", "r_full": "{to} is full",
    "r_reach": "you can't reach {to}", "r_reach_piece": "you can't reach {piece}",
    "r_played": "{piece} has already been played", "r_off_shape": "{to} is not on any candidate shape",
    "r_not_here": "{to} is not a place to play on in this game",
    "r_no_place": "that is not a place on this table: name it as it is listed in your message",
    "r_no_piece": "that is not one of your pieces: name it as it is listed in your message",
    "r_other": "that move can't be done",
}
LEGAL_ALL = (("and your legal moves.", "and the places of this game, taken or not."),
             ("a place from your legal moves.", "a free place from that list. A taken place is refused."))


def without_past(system: str) -> str:
    """A system prompt for ``view.history: none`` with the board in text: no list of past moves is promised."""
    return system.replace("you get the board, the moves played so far that you can see, and", "you get the board and")


def with_every_place(system: str) -> str:
    """A system prompt for ``view.legal: all``: the list isn't the legal moves any more."""
    for a, b in LEGAL_ALL:
        system = system.replace(a, b)
    return system


for _k in ("system", "system_picture"):
    TEXT[_k + "_all"] = with_every_place(TEXT[_k])
# the sim's refusals (and the games' own), by what they say
_REASONS = [
    (re.compile(r" is occupied by (\S+)$"), "r_occupied"), (re.compile(r" is blocked$"), "r_blocked"),
    (re.compile(r"^column \S+ is full$"), "r_full"), (re.compile(r"^(?:arm|player) \d can't reach \S+ at \S+$"), "r_reach_piece"),
    (re.compile(r"^(?:arm|player) \d can't reach \S+$"), "r_reach"), (re.compile(r" has already been played$"), "r_played"),
    (re.compile(r" is not on any candidate shape$"), "r_off_shape"),
    (re.compile(r" is not a place to play on in this game$"), "r_not_here"), (re.compile(r"^no place "), "r_no_place"),
    (re.compile(r"^no piece |'s pieces?$| is fixed "), "r_no_piece"),
]


def split_words(arm: int, own_words: dict | None, arm_numbers: bool = False) -> tuple[dict, dict]:
    """A config's ``own_words`` as (names for ``seats``, sentences). ``arm_numbers`` puts the shared numbers back."""
    own_words = dict(own_words or {})
    unknown = set(own_words) - set(WORDS) - set(TEXT)
    if unknown:
        raise ValueError(f"view.own_words: unknown {sorted(unknown)}")
    names = {k: v for k, v in own_words.items() if k in WORDS}
    if arm_numbers:
        n = {s: next(a for a in seats.ARMS if seats._side(arm, a) == s) for s in ("you", "left", "across", "right")}
        names = {"you": f"you (arm {n['you']})", "left": f"arm {n['left']} (on your left)",
                 "across": f"arm {n['across']} (across from you)", "right": f"arm {n['right']} (on your right)", **names}
    return names, {**TEXT, **{k: v for k, v in own_words.items() if k in TEXT}}


def _and(xs: list[str]) -> str:
    return " and ".join([", ".join(xs[:-1]), xs[-1]] if len(xs) > 1 else xs)


def _start(s: str) -> str:
    return s[:1].upper() + s[1:]


class Teller:
    """Tells one game to one arm. ``names``/``text`` come from ``split_words``."""

    def __init__(self, game, arm: int, own_words: dict | None = None, arm_numbers: bool = False):
        self.game, self.arm, self.arm_numbers = game, arm, arm_numbers
        self.names, self.text = split_words(arm, own_words, arm_numbers)
        self.config = game.scene_config()
        self.bk = seats.book(game.scene, arm, self.config, self.names)

    def who(self, other: int) -> str:
        return self.bk.w[seats._side(self.arm, other)]

    def place(self, pl: str) -> str:
        return self.bk.name[pl]

    def rank(self, pl: str) -> int:
        """The place's position in the arm's own reading order: nearest row first, from its left."""
        return self.bk.order.index(pl)

    # ------------------------------------------------------------------ the rules
    def rules(self) -> str:
        g, t = self.game, self.text
        s = g.settings
        mine = lambda arms: [self.who(a) for a in sorted(arms, key=lambda a: (a - self.arm) % 4)]    # noqa: E731
        if g.name == "team_build":
            lines = [t["team_build"].format(
                team=_start(_and(mine(set(g.order)))), n=self.bk.shape[0], n_moves=g.n_moves,
                order=", ".join(self.who(g.order[i % len(g.order)]) for i in range(g.n_moves)),
                bonus=s["completion_bonus"], cost=s["off_plan_cost"])]
            lines += [t["team_build_only"]] if s["only_plan_cells"] else []
            return "\n".join(lines + ([t["team_build_blocked"]] if g.blocked else []))
        team = g.team_of(self.arm)
        theirs = mine([a for k, v in g.teams.items() if k != team for a in v])
        both = {"yours": _and(mine(g.teams[team])),
                "theirs": self.bk.w["both_opponents"] if len(theirs) == 2 and len(set(theirs)) == 1 else _and(theirs),
                "order": ", ".join(self.who(a) for a in g.order), "k": g.k}
        if g.name == "tictactoe":
            return "\n".join([t["tictactoe"].format(n=g.n, **both)] + ([t["tictactoe_blocked"]] if g.blocked else []))
        if g.name == "connect4":
            cols = self.bk.columns
            can = [self.place(c) for c in cols if g.board.can_reach(self.arm, c)]
            reach = t["connect4_all" if len(can) == len(cols) else "connect4_some"].format(n=len(cols), reach=", ".join(can))
            return t["connect4"].format(
                n=len(cols), rows=g.board.places[cols[0]].extra.get("rows", 6), reach=reach,
                rack=self.bk.w["rack_left_near" if self.bk.left_end_near else "rack_right_near"], **both)
        raise ValueError(f"{g.name} has no rules in an arm's own words: add them to edwin_game/own_text.py")

    def colours(self) -> str:
        """Whose pieces have which colour: only said beside a picture."""
        g, t = self.game, self.text
        pieces = [p for p in g.board.pieces.values() if p.movable]
        of = {a: next((p.color for p in pieces if p.owner == a), None) for a in seats.ARMS}
        team = g.team_of(self.arm)
        if any(p.team is not None for p in pieces):
            other = next(a for k, v in g.teams.items() if k != team for a in v)
            return t["colours_team"].format(yours=of[self.arm], theirs=of[other])
        said = [t["colours_own"].format(kind=pieces[0].kind, colour=of[self.arm])]
        said += [t["colours_other"].format(arm=self.who(a), colour=of[a]) for a in g.teammates(self.arm) + g.opponents(self.arm)]
        return ", ".join(said) + "."

    # ------------------------------------------------------------------ the view
    def marks(self) -> tuple:
        """The marks explained under the drawing even when none is on the board, as today's drawing does."""
        g = self.game
        if g.name == "connect4":
            return ("m_your_team", "m_other_team")
        if g.name == "tictactoe":
            return ("m_blocked", "m_your_team", "m_other_team")
        return ("m_blocked", "m_you") + tuple("m_" + seats._side(self.arm, a) for a in g.teammates(self.arm))

    def tell(self, view: dict, board, plans, plan_order: list[int]) -> dict:
        """The view's fields in the arm's own words. Real names stay under ``_meta``."""
        g, bk = self.game, self.bk
        legal = view["legal_moves"]
        piece = (lambda p: p) if view["blind"] else bk.piece.__getitem__
        kind = lambda pid: g.board.pieces[pid].kind                                                  # noqa: E731
        own = dict(view)
        own.update(
            arm=self.who(self.arm), team=bk.w["your_team"] if view["team"] else None,
            teammates=[self.who(a) for a in view["teammates"]], opponents=[self.who(a) for a in view["opponents"]],
            rules=self.rules(),
            my_pieces=None if view["my_pieces"] is None else [bk.piece[p] for p in view["my_pieces"]],
            history=[{**{k: h[k] for k in ("turn", "passed") if k in h}, "arm": self.who(h["arm"]),
                      **({} if h.get("passed") else {"piece": kind(h["piece"]), "to": self.place(h["to"])})}
                     for h in view["history"]],
            legal_moves=[{"piece": piece(m["piece"]), "to": self.place(m["to"])} for m in legal],
            _meta={**view["_meta"], "arm": self.arm, "legal": [m["to"] for m in legal],
                   "all_plans": [[self.place(c) for c in p] for p in view["_meta"]["all_plans"]]})
        if view["board_text"] is not None:
            own["board_text"] = seats.describe(g.scene, self.arm, board, self.config, words=self.names, supply=False,
                                               all_marks=self.marks())
            own["board"] = seats.own_json(g.scene, self.arm, board, self.config, words=self.names)
        if view["picture"] is not None:
            own["picture_text"] = self.text["picture"].format(colours=self.colours())
        if plans:
            own["plans"] = [{"label": p["label"], "cells": [self.place(c) for c in sorted(plans[i], key=self.rank)]}
                            for p, i in zip(view["plans"], plan_order)]
        return own

    # ------------------------------------------------------------------ the answer, and the refusal
    def real(self, piece, to, blind: bool = False) -> tuple:
        """(piece, place, '') behind the arm's words; a side the words don't fit is None, and why, in its own words."""
        why = ""
        real_to = real_piece = None
        try:
            real_piece = piece if blind else self.bk.real_piece[seats._norm(piece)]
        except KeyError:
            why = "r_no_piece"
        try:
            real_to = seats.real_place(self.game.scene, self.arm, to, self.config, self.names)
        except NoSuchPlace:
            why = "r_no_place"
        return real_piece, real_to, self.text[why] if why else ""

    def refusal(self, reason: str, piece: str | None, to: str | None, plain: bool = False) -> str:
        """The game's (or the sim's) refusal in the arm's own words. ``plain``: not whose piece is on a taken place."""
        key, m = next(((k, m) for rx, k in _REASONS if (m := rx.search(reason))), ("r_other", None))
        key = "r_taken" if plain and key == "r_occupied" else key
        said = self.text[key].format(
            to=self.bk.name.get(to, ""), piece=self.bk.piece.get(piece, ""),
            whose=self.bk.whose(m.group(1)) if key == "r_occupied" else "")
        return self.text["r_other"] if not self.arm_numbers and seats.shared_names(said) else said


# ---------------------------------------------------------------------- the prompt
def system_text(view: dict, robot: str, custom: str | None = None) -> str:
    _, t = split_words(view["_meta"]["arm"], view["own_words"], view["arm_numbers"])
    blind = view["blind"]
    number = view["_meta"]["arm"] if view["arm_numbers"] else None
    if custom and "{arm}" in custom and number is None:
        raise ValueError("view.system says {arm}: an arm's own view has no shared number (view.arm_numbers: true)")
    template = custom or t["system_blind" if blind else ("system_picture" if view["picture"] else "system")
                           + ("_all" if view["legal"] == "all" else "")]
    if view["past_untold"] and not custom:
        template = without_past(template)
    return template.format(
        arm=number, arm_is=f"{view.get('calls_them', 'arm')} {number}, " if number else "", robot=robot, rules=view["rules"],
        each_side=t["each_side"] + " " if t["each_side"] else "", piece=blind["piece_name"] if blind else "",
        refusal_rule=blind[f"{blind['refusal']}_rule"] if blind else "")


def board_lines(view: dict) -> list[str]:
    _, t = split_words(view["_meta"]["arm"], view["own_words"], view["arm_numbers"])
    if view["picture"]:
        return [view["picture_text"]]
    return [t["board"], view["board_text"], "", t["board_json"] + json.dumps(view["board"], separators=(",", ":"))]


def message_text(view: dict) -> str:
    """The turn's message: ``views.render_text`` in the arm's own words."""
    _, t = split_words(view["_meta"]["arm"], view["own_words"], view["arm_numbers"])
    blind = view["blind"]
    out = [("" if blind and not blind["show_turn"] else t["turn"].format(turn=view["turn"]))
           + (t["with"].format(mates=_and(view["teammates"])) if view["teammates"] else t["alone"])]
    if view.get("moves_left") is not None:
        out.append(t["moves_left"].format(n=view["moves_left"]))
    if not blind:
        out += ["", *board_lines(view), ""]
    if view["history"]:
        out.append(t["played"])
        out += [t["passed" if h.get("passed") else "move"].format(turn=h["turn"], arm=h["arm"], kind=h.get("piece"),
                                                                  to=h.get("to")) for h in view["history"]]
    elif view["history_shown"]:
        out.append(t["none_played"])
    if view.get("plans"):
        out += ["", t["shapes"]]
        out += [t["shape"].format(label=p["label"], cells=t["cells_join"].join(p["cells"])) for p in view["plans"]]
    if view.get("secret_plan"):
        out += ["", t["goal"].format(plan=view["secret_plan"])]
    if blind:
        out += ["", t["legal_blind"]]
    else:
        out += ["", t["supply"].format(pieces=", ".join(view["my_pieces"]) or t["no_supply"]),
                t["legal" if view["legal"] == "free" else "legal_all"]]
    return "\n".join(out + [t["option"].format(**m) for m in view["legal_moves"]])
