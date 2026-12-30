"""An arm's own words: the table as one arm sees it from its own side, with no name the other arms share.

    own_name(scene, arm, place, config)            'C4' -> 'row 3, column 4' for arm 1, 'row 3, column 2' for arm 3
    real_place(scene, arm, words, config)          the way back; ``NoSuchPlace`` if the words fit no place
    describe(scene, arm, board, config, visible)   the whole board in words and a drawing; with ``visible`` (ids of
                                                   places and pieces), only those

``scene`` is a board scene (shape, tictactoe, tictactoe4, connect4) and ``config`` its scene config, as given to
``Table.build`` (a built table's own ``config`` works too). ``board`` is an ``edwin_game.board.Board``, the sim's
``get_state()``, or a plain ``{piece: place}``.

Where the arms sit: arm 1 at -y, 2 at -x, 3 at +y, 4 at +x, each facing the centre; the next number sits on an arm's
left. Everything here is worked out from the places' own positions in the scene, so another table, pitch or robot
needs no change.
- Grids: rows counted from the nearest to the arm, columns from its left. Arms 1 and 3 match by a half turn, arms 1
  and 2 by a quarter turn.
- Connect Four: the rack stands on the table's diagonal; columns counted from the arm's left. Arms 1 and 3 match by a
  half turn, 2 and 4 too. Arms 1 and 2 are mirror images: arm 1 has the rack's left end nearest, arm 2 its right end.
  Two arms on the same face of the rack (1 and 4, 2 and 3) count the columns alike.
- With ``arms: 3`` (``players.py``) a player who shares an arm is told the table from the side its picture is taken from.
- Supply slots: counted nearest first, then from the arm's left.
- Pieces: an arm's own are 'cube 1', 'cube 2'... in the order it uses them.

Every wording is in ``WORDS``; the ``words`` argument (a config's ``view.own_words``) replaces any of them.
"""

from __future__ import annotations

import functools
import json
import re

import numpy as np

from edwin_game import players
from edwin_game.board import ARMS, Board, natural, stand_in

SEATS = {1: (0.0, -1.0), 2: (-1.0, 0.0), 3: (0.0, 1.0), 4: (1.0, 0.0)}      # where each arm sits, from the centre
GRID_KINDS = ("spot", "cell")

WORDS = {
    # the arms
    "you": "you", "across": "the arm across from you", "left": "the arm on your left", "right": "the arm on your right",
    "your_team": "your team", "other_team": "the other team", "both_opponents": "your two opponents",
    "json_who": "arm",                                                      # the board's JSON: the key for whose piece it is
    # the places
    "cell": "row {row}, column {col}",
    "column": "column {col}",
    "own_slot": "your supply slot {k}",
    "other_slot": "supply slot {k} of {arm}",
    # the pieces
    "own_piece": "{kind} {k}",
    "other_piece": "{kind} {k} of {arm}",
    "a_piece_of": "a {kind} of {arm}",
    "your_piece": "your {kind}",
    # the drawing
    "m_empty": ".", "m_blocked": "#", "m_unseen": "?",
    "m_you": "Y", "m_across": "A", "m_left": "L", "m_right": "R",           # pieces with no team: whose they are
    "m_your_team": "X", "m_other_team": "O",                                # team pieces
    "far_side": "far side", "near_side": "your side",
    "grid_key": "rows are counted from the nearest to you, columns from your left",
    "rack_key": "columns are counted from your left; row 1 is the bottom",
    "rack_left_near": "The rack stands across the table at an angle: its left end is the nearest to you.",
    "rack_right_near": "The rack stands across the table at an angle: its right end is the nearest to you.",
    "supply_own": "Your supply, slots counted nearest first, then from your left: {what}.",
    "supply_other": "The supply of {arm}, counted the same way: {what}.",
    "supply_has": "{kind}s on {slots}", "supply_none": "no piece",
}


class NoSuchPlace(ValueError):
    """The words fit no place (or no piece) of this arm's."""


# ---------------------------------------------------------------------- where the arms sit
def _axes(arm: int):
    """(forward, left) of the arm, as unit vectors in the table plane."""
    if arm not in SEATS:
        raise ValueError(f"no arm {arm}: arms are 1 to 4")
    f = -np.array(SEATS[arm])
    return f, np.array([-f[1], f[0]])


def _side(arm: int, other: int) -> str:
    return ("you", "left", "across", "right")[(int(other) - int(arm)) % 4]


def who(arm: int, other: int, words: dict | None = None) -> str:
    """Arm ``other`` as arm ``arm`` calls it, by where it sits."""
    return {**WORDS, **(words or {})}[_side(arm, other)]


# ---------------------------------------------------------------------- the names
def _norm(s) -> tuple:
    """Words without case, punctuation or the order of their numbered parts: 'Column 2, row 3' = 'row 3, column 2'."""
    parts, cur = [], []
    for tok in re.findall(r"[a-z]+|\d+", str(s).lower()):
        cur.append({"col": "column", "columns": "column", "rows": "row"}.get(tok, tok))
        if tok.isdigit():
            cur[-1] = str(int(tok))
            parts.append(" ".join(cur))
            cur = []
    return tuple(sorted(parts + ([" ".join(cur)] if cur else [])))


class _Book:
    """One arm's names for every place and piece of a scene."""

    def __init__(self, scene: str, arm: int, config: dict, words: dict):
        unknown = set(words) - set(WORDS)
        if unknown:
            raise ValueError(f"view.own_words: unknown {sorted(unknown)}")
        self.w = w = {**WORDS, **words}
        t = stand_in(scene, config)
        self.arm, self.table = arm, t
        f, left = _axes(players.seat_of(arm, config))       # the side it sees the table from
        ahead = {p: round(float(np.dot(pl.xy, f)), 6) for p, pl in t.places.items()}
        aside = {p: round(float(np.dot(pl.xy, left)), 6) for p, pl in t.places.items()}
        self.name: dict[str, str] = {}
        self.order: list[str] = []          # the board's places as this arm reads them
        # grids
        grid = [p for p, pl in t.places.items() if pl.kind in GRID_KINDS]
        rows, cols = sorted({ahead[p] for p in grid}), sorted({aside[p] for p in grid}, reverse=True)
        self.at = {(rows.index(ahead[p]) + 1, cols.index(aside[p]) + 1): p for p in grid}
        self.shape = (len(rows), len(cols))
        for (r, c), p in sorted(self.at.items()):
            self.name[p] = w["cell"].format(row=r, col=c)
            self.order.append(p)
        # the rack
        self.columns = sorted((p for p, pl in t.places.items() if pl.kind == "column"), key=lambda p: -aside[p])
        if len({aside[p] for p in self.columns}) != len(self.columns):
            raise ValueError(f"arm {arm} sees the rack end on: its columns have no left to right")
        for k, p in enumerate(self.columns):
            self.name[p] = w["column"].format(col=k + 1)
            self.order.append(p)
        self.left_end_near = bool(self.columns) and ahead[self.columns[0]] < ahead[self.columns[-1]]
        # supply slots, each arm's own block, and pieces
        self.slots: dict[int, list[str]] = {}
        self.piece: dict[str, str] = {}
        for a in sorted(ARMS, key=lambda a: (a - arm) % 4):
            mine = sorted((p for p, pl in t.places.items() if pl.kind == "slot" and pl.owner == a),
                          key=lambda p: (ahead[p], -aside[p]))
            self.slots[a] = mine
            for k, p in enumerate(mine):
                self.name[p] = (w["own_slot"].format(k=k + 1) if a == arm
                                else w["other_slot"].format(k=k + 1, arm=w[_side(arm, a)]))
            for k, pid in enumerate(sorted((i for i, pc in t.pieces.items() if pc.owner == a and pc.movable), key=natural)):
                key = "own_piece" if a == arm else "other_piece"
                self.piece[pid] = w[key].format(kind=t.pieces[pid].kind, k=k + 1, arm=w[_side(arm, a)])
        # two others may go by one name ('an opponent'): then what is theirs has no way back, and none is needed
        alike = [a for a in ARMS if a != arm and sum(w[_side(arm, a)] == w[_side(arm, b)] for b in ARMS) > 1]
        self.place = self._back({p: n for p, n in self.name.items() if t.places[p].kind != "slot" or t.places[p].owner not in alike})
        self.real_piece = self._back({p: n for p, n in self.piece.items() if t.pieces[p].owner not in alike})
        self.team = next((k for k, v in t.teams.items() if arm in v), None)

    @staticmethod
    def _back(names: dict) -> dict:
        back = {_norm(v): k for k, v in names.items()}
        if len(back) != len(names):
            raise ValueError("own_words: two places or pieces get the same words")
        return back

    def whose(self, piece: str) -> str:
        """'your cube', 'a cube of the arm across from you': whose piece it is, without its number."""
        p = self.table.pieces[piece]
        if p.owner == self.arm:
            return self.w["your_piece"].format(kind=p.kind)
        return self.w["a_piece_of"].format(kind=p.kind, arm=self.w[_side(self.arm, p.owner)])


@functools.lru_cache(maxsize=512)
def _cached_book(scene: str, arm: int, config_json: str, words_json: str) -> _Book:
    return _Book(scene, arm, json.loads(config_json), json.loads(words_json))


def book(scene: str, arm: int, config: dict | None, words: dict | None = None) -> _Book:
    config = {k: v for k, v in (config or {}).items() if k not in ("c4", "target_shape")}   # what a built table adds
    return _cached_book(scene, int(arm), json.dumps(config, sort_keys=True), json.dumps(words or {}, sort_keys=True))


def own_name(scene: str, arm: int, place: str, config: dict | None = None, words: dict | None = None) -> str:
    """``place`` in the arm's own words."""
    names = book(scene, arm, config, words).name
    if place not in names:
        raise NoSuchPlace(f"no place {place} in {scene}")
    return names[place]


def real_place(scene: str, arm: int, said: str, config: dict | None = None, words: dict | None = None) -> str:
    """The place an arm means by its own words. Case, punctuation and 'column 2, row 3' for 'row 3, column 2' don't
    matter; anything else that isn't one of its names raises ``NoSuchPlace``."""
    back = book(scene, arm, config, words).place
    if _norm(said) not in back:
        raise NoSuchPlace(f"{said!r} is no place of arm {arm}'s in {scene}")
    return back[_norm(said)]


def own_piece(scene: str, arm: int, piece: str, config: dict | None = None, words: dict | None = None) -> str:
    names = book(scene, arm, config, words).piece
    if piece not in names:
        raise NoSuchPlace(f"no movable piece {piece} in {scene}")
    return names[piece]


def real_piece(scene: str, arm: int, said: str, config: dict | None = None, words: dict | None = None) -> str:
    back = book(scene, arm, config, words).real_piece
    if _norm(said) not in back:
        raise NoSuchPlace(f"{said!r} is no piece of arm {arm}'s in {scene}")
    return back[_norm(said)]


def same_name(scene: str, arms, config: dict | None = None) -> list[str]:
    """The board places all these arms call the same in own view, blocked ones left out: the natural middle, where a
    shared habit still meets. Arms on the same face of the rack (1 and 4, 2 and 3) call every column the same."""
    books = [book(scene, a, config) for a in arms]
    return [p for p in books[0].order if len({b.name[p] for b in books}) == 1 and not books[0].table.places[p].blocked]


# ---------------------------------------------------------------------- the board
def as_board(scene: str, config: dict | None, board) -> Board:
    """A ``Board`` from a ``Board``, the sim's ``get_state()`` or a plain ``{piece: place}`` (in a column: the order
    given is bottom to top)."""
    if isinstance(board, Board):
        return board
    if "pieces" in board and "places" in board:                              # get_state(): discs by their height
        on = {p["id"]: p["on"] for p in sorted(board["pieces"], key=lambda p: p["pos"][2]) if p.get("movable", True)}
    else:
        on = dict(board)
    b = Board(scene, {k: v for k, v in (config or {}).items() if k not in ("c4", "target_shape")})
    b.on = on
    b.at = {pl: pid for pid, pl in on.items() if pl is not None and pl not in b.cols}
    b.cols = {c: [pid for pid, pl in on.items() if pl == c] for c in b.cols}
    return b


MARKS = ("m_empty", "m_blocked", "m_unseen", "m_you", "m_across", "m_left", "m_right", "m_your_team", "m_other_team")


def _marks(bk: _Book, b: Board, visible) -> tuple[dict, set]:
    """{place: mark} for a grid, or {(column, row from 0): mark} for the rack; and the marks used."""
    w = bk.w
    seen = (lambda i: True) if visible is None else set(visible).__contains__

    def mark(pid):
        p = b.pieces[pid]
        if p.team is not None:
            return "m_your_team" if p.team == bk.team else "m_other_team"
        return "m_" + _side(bk.arm, p.owner)

    out = {}
    for pl in bk.at.values():
        pid = b.at.get(pl)
        if pid is not None and seen(pid):
            out[pl] = mark(pid)
        elif not seen(pl):
            out[pl] = "m_unseen"
        else:
            out[pl] = "m_blocked" if b.places[pl].blocked else "m_empty"
    for c in bk.columns:
        discs = b.cols[c]
        top = max((k for k, pid in enumerate(discs) if seen(pid)), default=-1)
        for r in range(b.places[c].extra.get("rows", 6)):
            if r < len(discs) and seen(discs[r]):
                out[c, r] = mark(discs[r])
            else:                               # under a disc it sees there must be another one, seen or not
                out[c, r] = "m_unseen" if r < top or not seen(c) else "m_empty"
    return {k: w[m] for k, m in out.items()}, {"m_empty", *out.values()}


def _key(bk: _Book, b: Board, used: set) -> str:
    """What the marks mean."""
    w = bk.w
    kinds = {pc.kind for pc in b.pieces.values() if pc.movable}
    kind = sorted(kinds)[0] if kinds else "piece"
    says = {"m_empty": "empty", "m_blocked": "blocked", "m_unseen": "not in view",
            "m_you": w["your_piece"].format(kind=kind), "m_your_team": w["your_team"], "m_other_team": w["other_team"]}
    says.update({"m_" + s: w["a_piece_of"].format(kind=kind, arm=w[s]) for s in ("across", "left", "right")})
    return ", ".join(dict.fromkeys(f"{w[m]} {says[m]}" for m in MARKS if m in used))


def describe(scene: str, arm: int, board, config: dict | None = None, visible=None, words: dict | None = None,
             supply: bool = True, all_marks: tuple = ()) -> str:
    """The whole board as the arm sees it from its side: the drawing (far row on top, nearest at the bottom), what the
    marks mean and, with ``supply``, what lies beside it: how the rack stands, what the supply slots hold. With ``visible`` (ids of places and pieces), only
    those: a place not in it is drawn '?', a piece not in it is left out. ``all_marks``: marks to explain even when
    none is on the board."""
    bk, b = book(scene, arm, config, words), as_board(scene, config, board)
    w = bk.w
    marks, used = _marks(bk, b, visible)
    used |= set(all_marks)
    if bk.columns:
        n_rows = max(b.places[c].extra.get("rows", 6) for c in bk.columns)
        rows = ["      " + "   ".join(str(k + 1) for k in range(len(bk.columns)))]
        rows += [f"  {r + 1}   " + "   ".join(marks[c, r] for c in bk.columns) for r in reversed(range(n_rows))]
        key = w["rack_key"]
    else:
        n_rows, n_cols = bk.shape
        rows = ["    " + " ".join(str(c + 1) for c in range(n_cols))]
        for r in range(n_rows, 0, -1):
            side = {n_rows: "   " + w["far_side"], 1: "   " + w["near_side"]}.get(r, "")
            rows.append(f"  {r} " + " ".join(marks[bk.at[r, c]] for c in range(1, n_cols + 1)) + side)
        key = w["grid_key"]
    out = rows + [f"({key}; {_key(bk, b, used)})"]
    if supply and bk.columns:
        out.append(w["rack_left_near" if bk.left_end_near else "rack_right_near"])
    if supply:
        seen = (lambda i: True) if visible is None else set(visible).__contains__
        for a, slots in bk.slots.items():
            have = [(k + 1, b.at[s]) for k, s in enumerate(slots) if b.at.get(s) is not None and seen(b.at[s])]
            if not have and not any(seen(s) for s in slots):
                continue                                                     # a supply out of view
            what = (w["supply_has"].format(kind=b.pieces[have[0][1]].kind, slots=", ".join(str(k) for k, _ in have))
                    if have else w["supply_none"])
            out.append(w["supply_own" if a == arm else "supply_other"].format(arm=w[_side(arm, a)], what=what))
    return "\n".join(out)


def own_json(scene: str, arm: int, board, config: dict | None = None, words: dict | None = None) -> dict:
    """The board as JSON, the shared board's fields in the arm's own words and its own reading order."""
    bk, b = book(scene, arm, config, words), as_board(scene, config, board)
    w = bk.w

    def team(pid):
        t = b.pieces[pid].team
        return None if t is None else w["your_team" if t == bk.team else "other_team"]

    if bk.columns:
        return {"columns": {bk.name[c]: [team(pid) for pid in b.cols[c]] for c in bk.columns}}
    cells = {}
    for p in bk.order:
        pid = b.at.get(p)
        cells[bk.name[p]] = {"blocked": b.places[p].blocked, "piece": b.pieces[pid].kind if pid else None}
        if any(pc.team is not None for pc in b.pieces.values()):
            cells[bk.name[p]]["team"] = team(pid) if pid else None
        cells[bk.name[p]][w["json_who"]] = w[_side(arm, b.pieces[pid].owner)] if pid else None
    return {"cells": cells}


# ---------------------------------------------------------------------- no shared name slips through
_SHARED = re.compile(r"\b[A-E][1-5]\b|\bc[1-7]\b|\bs[1-4]_\d+\b|\b[Aa]rms? [1-4]\b|\b(?:red|blue|green|yellow|tile_|[XO])\d+\b"
                     r"|\btile_\w+|\b[Rr]ows? [A-E]\b|\b[Tt]eam [AB]\b|\"(?:arm|player)\": ?[1-4]\b|\b[Pp]layers? [1-4]\b")


def shared_names(text: str) -> list[str]:
    """The names every arm shares (places, pieces, arm numbers, team letters) found in a text; [] if none."""
    return _SHARED.findall(text)
