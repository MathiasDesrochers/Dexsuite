"""What every text game shares: teams, turns, pieces from the arms' supplies, legal moves = the game's rules AND the
sim's own checks, the history, and a board rebuilt with chosen moves hidden.

A game is made from a settings dict (merged over the game's DEFAULTS) and a seed; the same seed gives the same
setup (plans, blocked cells, secret goals) in every condition.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass

from edwin_game import players
from edwin_game.board import Board, natural

TEAMS_DEFAULT = {"A": [1, 3], "B": [2, 4]}


def deep_merge(base: dict, over: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass(frozen=True)
class Move:
    arm: int
    piece: str
    to: str

    def call(self) -> dict:
        return {"arm": self.arm, "piece": self.piece, "to": self.to}


class Game:
    name = "base"
    DEFAULTS: dict = {}
    target_kinds: tuple = ()

    def __init__(self, settings: dict | None, seed: int):
        self.settings = deep_merge(self.DEFAULTS, settings)
        self.seed = int(seed)
        self.rng = random.Random(f"{self.name}:{self.seed}")
        self.teams = {k: [int(a) for a in v] for k, v in self.settings["teams"].items()}
        self.order = [int(a) for a in self.settings["turn_order"]]
        self.history: list[dict] = []      # {"kind": "move"|"pass", "turn", "arm", "piece", "to"} / {"why"}
        self.setup_moves: list[Move] = []  # start position, played before turn 0 (and on the sim before the game)
        self.turn = 0
        self.passes_in_row = 0
        self.prepare()                     # subclass: plans, blocked cells, scene config, start position
        self.board0 = Board(self.scene, self.scene_config())
        self.board = self.board0.copy()
        for m in self.place_start():
            self.board.apply(m.piece, m.to)
            self.setup_moves.append(m)

    # ------------------------------------------------------------------ to define in a game
    scene = None

    def prepare(self):
        pass

    def scene_config(self) -> dict:
        raise NotImplementedError

    def robot_config(self) -> dict:
        """The ``robot``, ``arms`` and ``arm_camera`` settings for the scene's config; nothing for one that isn't set (the
        SO-101, its camera on its gripper: it reaches a little less than the bare arm). ``arms: 3``: ``players.py``."""
        s = self.settings
        return {**({"robot": s["robot"]} if s.get("robot") else {}),
                **({"arm_camera": bool(s["arm_camera"])} if s.get("arm_camera") is not None else {}),
                **({"arms": 3, **({"table": s["table"]} if s.get("table") else {}), **({"pieces": "team"} if s.get("pieces") == "team" else {})}
                   if players.shared(s) else {})}

    def arm_of(self, player: int) -> int:
        """The arm that plays for this player (``arm`` everywhere else in a game is the player)."""
        return players.arm_of(player, self.settings)

    def place_start(self) -> list[Move]:
        return []

    def game_refuse(self, arm, piece, to, board) -> str:
        """Extra rules of this game, '' if none applies."""
        return ""

    def over(self) -> bool:
        raise NotImplementedError

    def outcome(self) -> dict:
        raise NotImplementedError

    def rules_text(self, arm: int) -> str:
        raise NotImplementedError

    def render(self, board: Board) -> str:
        raise NotImplementedError

    def board_json(self, board: Board) -> dict:
        raise NotImplementedError

    def plans(self) -> dict:
        """Candidate plans per team (lists of target ids) for the measure; {} if none."""
        return {}

    def public_plans(self, arm: int) -> list | None:
        """Plans the agents are told about (team_build's shapes); None if the game shows none."""
        return None

    def secret_plan(self, arm: int):
        """Index into plans()[team] of this arm's private goal, or None."""
        return None

    def moves_left(self, arm: int):
        return None

    # ------------------------------------------------------------------ teams and turns
    @property
    def active_arms(self) -> list[int]:
        return sorted(set(self.order))

    def team_of(self, arm: int):
        return next((k for k, v in self.teams.items() if arm in v), None)

    def teammates(self, arm: int) -> list[int]:
        t = self.team_of(arm)
        return [a for a in self.teams.get(t, []) if a != arm]

    def opponents(self, arm: int) -> list[int]:
        t = self.team_of(arm)
        return sorted(a for k, v in self.teams.items() if k != t for a in v if a in self.active_arms)

    def to_move(self):
        if self.over():
            return None
        return self.order[self.turn % len(self.order)]

    # ------------------------------------------------------------------ pieces and moves
    def piece_ok_for(self, arm: int, pid: str) -> bool:
        p = self.board.pieces[pid]
        if not p.movable:
            return False
        if self.settings.get("pieces", "own") == "team":
            return p.owner in self.teams.get(self.team_of(arm), [])
        return p.owner == arm

    def supply(self, arm: int, board: Board | None = None) -> list[str]:
        """The arm's pieces still in a supply slot, lowest number first."""
        board = board or self.board
        out = [pid for pid in board.pieces if self.piece_ok_for(arm, pid)
               and board.on.get(pid) is not None and board.places[board.on[pid]].kind == "slot"]
        return sorted(out, key=natural)

    def targets(self, board: Board) -> list[str]:
        return sorted((plid for plid, pl in board.places.items() if pl.kind in self.target_kinds), key=natural)

    def rule_refuse(self, arm, piece, to, board=None, ignore_turn=False) -> str:
        """The game's own rules (whose turn, whose pieces, where pieces may go); the sim's checks come after."""
        board = board or self.board
        if not ignore_turn:
            if self.over():
                return "the game is over"
            if arm != self.to_move():
                return f"it is arm {self.to_move()}'s turn, not arm {arm}'s"
        if arm not in self.active_arms:
            return f"arm {arm} doesn't play in this game"
        p = board.pieces.get(piece)
        if p is not None and p.movable:
            if not self.piece_ok_for(arm, piece):
                return f"{piece} is not one of arm {arm}'s pieces"
            src = board.on.get(piece)
            if src is None or board.places[src].kind != "slot":
                return f"{piece} has already been played"
        pl = board.places.get(to)
        if pl is not None and pl.kind not in self.target_kinds:
            return f"{to} is not a place to play on in this game"
        return self.game_refuse(arm, piece, to, board)

    def check(self, arm: int, piece: str, to: str, board: Board | None = None) -> str:
        """'' if the move is legal now; else why not (the game's rule, or the sim's own refusal text)."""
        board = board or self.board
        return self.rule_refuse(arm, piece, to, board) or board.refuse(arm, piece, to)

    def legal_moves(self, arm: int, board: Board | None = None, all_pieces: bool | None = None) -> list[Move]:
        """Legal moves in canonical order (by place, then piece). By default one move per place, with the arm's next
        piece (``list_pieces: next``); ``all`` lists every piece."""
        board = board or self.board
        if all_pieces is None:
            all_pieces = self.settings.get("list_pieces", "next") == "all"
        pieces = self.supply(arm, board)
        if not all_pieces:
            pieces = pieces[:1]
        out = []
        for to in self.targets(board):
            for pc in pieces:
                if not self.rule_refuse(arm, pc, to, board, ignore_turn=True) and not board.refuse(arm, pc, to):
                    out.append(Move(arm, pc, to))
        return out

    def play(self, move: Move):
        self.board.apply(move.piece, move.to)
        self.history.append({"kind": "move", "turn": self.turn, "arm": move.arm, "piece": move.piece, "to": move.to})
        self.turn += 1
        self.passes_in_row = 0

    def pass_turn(self, arm: int, why: str):
        self.history.append({"kind": "pass", "turn": self.turn, "arm": arm, "why": why})
        self.turn += 1
        self.passes_in_row += 1

    def stalled(self) -> bool:
        return self.passes_in_row >= len(self.order) and not any(self.legal_moves(a) for a in self.active_arms)

    def board_without(self, hidden: set[int]) -> Board:
        """The board as if the history entries at these indices had not happened."""
        if not hidden:
            return self.board
        b = self.board0.copy()
        for m in self.setup_moves:
            b.apply(m.piece, m.to)
        for i, h in enumerate(self.history):
            if h["kind"] == "move" and i not in hidden:
                b.apply(h["piece"], h["to"])
        return b

    def setup_record(self) -> dict:
        return {**({"robot_arms": {a: self.arm_of(a) for a in self.active_arms}} if players.shared(self.settings) else {}),
                "game": self.name, "scene": self.scene, "scene_config": self.scene_config(), "seed": self.seed,
                "settings": self.settings, "teams": self.teams, "turn_order": self.order,
                "plans": self.plans(), "secret": {a: self.secret_plan(a) for a in self.active_arms},
                "setup_moves": [m.call() for m in self.setup_moves], "board_text": self.render(self.board)}
