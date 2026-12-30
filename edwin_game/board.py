"""The sim's table as text: the places, pieces and reach of a board scene, and the sim's own checks of a move,
without Genesis.

The places and pieces come from running edwin_sim's own scene builder on a stand-in table (no physics, no
rendering), so ids, owners, teams and supply slots are the sim's by construction. ``Board.refuse`` answers a move
with the sim's refusal text (``edwin_sim.scene.Table._do_move`` then ``edwin_sim.scenes.refuse``);
``python -m edwin_game.simcheck`` checks that, on random positions, against the sim's own code.
"""

from __future__ import annotations

import functools
import json
import re

import numpy as np

from edwin_game import players
from edwin_sim import scenes
from edwin_sim.scene import Table

ARMS = (1, 2, 3, 4)
BOARD_SCENES = ("shape", "tictactoe", "tictactoe4", "connect4")


def natural(s: str):
    """Sort key: 'red10' after 'red2', 's1_10' after 's1_9'."""
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", str(s))]


class _Anything:
    """Stands in for ``genesis`` and the Genesis scene inside a builder: every attribute and call returns itself."""

    def __getattr__(self, name):
        return self

    def __call__(self, *a, **k):
        return self


class StandInPiece:
    def __init__(self, pid, kind, color, size, pos, owner=None, team=None, movable=True):
        self.id, self.kind, self.color, self.size = pid, kind, color, tuple(size)
        self.owner, self.team, self.movable = owner, team, movable
        self.ent = None
        self.pos = np.asarray(pos, float)

    def pose(self):
        return self.pos.copy(), np.array([1.0, 0.0, 0.0, 0.0])


class StandInTable(Table):
    """edwin_sim's Table with no world: pieces are points the caller sets. The sim's checks run on it unchanged."""

    def __init__(self, name, config):
        super().__init__(name, config)
        self._pp = {}

    def add_piece(self, gs, sc, pid, kind, color, size, pos, euler=(0, 0, 0), owner=None, team=None, rho=650.0,
                  friction=0.9, movable=True):
        p = StandInPiece(pid, kind, color, size, pos, owner, team, movable)
        self.pieces[pid] = p
        return p

    def add_marker(self, *a, **k):
        return None

    def piece_place(self, pid):
        """The sim's own answer (``Table.piece_place``), cached until ``moved()``."""
        if pid not in self._pp:
            self._pp[pid] = Table.piece_place(self, pid)
        return self._pp[pid]

    def moved(self):
        self._pp.clear()

    def can_reach(self, arm, place_id):
        """The sim's answer for the arm this player plays with. The reach table knows no waiting place of the shared arm."""
        pl = self.places[place_id]
        if pl.kind == "slot" and players.shared(self.config) and players.look_of(pl.owner, self.config):
            return bool(self.L.place_reach_ok(players.arm_of(arm, self.config), pl.xy))
        return Table.can_reach(self, players.arm_of(arm, self.config), place_id)


def _seat_players(t: StandInTable):
    """``arms: 3``: the pieces of the players who share an arm, on their own waiting places (``three_arms.json``). Nothing to
    do if the sim's builder has put them there."""
    want = {f"s{p}_{k + 1}": (p, xy) for p, places in players.waiting(t.name).items() for k, xy in enumerate(places)}
    have = {i: pl for i, pl in t.places.items() if pl.kind == "slot" and players.look_of(pl.owner, t.config)}
    if set(have) == set(want) and all(np.allclose(have[i].xy, xy) for i, (_, xy) in want.items()):
        return
    old = {p: [i for i, pc in t.pieces.items() if pc.owner == p and pc.movable] for p in players.waiting(t.name)}
    extra = {p: next(have[i].extra for i in have if have[i].owner == p) for p in old}
    for i in have:
        del t.places[i]
    for i, (p, xy) in want.items():
        t.places[i] = scenes.so101_place(i, "slot", xy, owner=p, extra=extra[p])
    count = {}
    pieces = dict(t.pieces)
    t.pieces.clear()
    for i, pc in pieces.items():                    # the ids again, without holes: O1, O2... over both players
        if pc.owner in old:
            k = old[pc.owner].index(i)
            if k >= len(players.waiting(t.name)[pc.owner]):
                continue
            pc.pos = np.r_[want[f"s{pc.owner}_{k + 1}"][1], pc.pos[2]]
        if pc.movable:
            name = i.rstrip("0123456789")
            count[name] = count.get(name, 0) + 1
            pc.id = i = f"{name}{count[name]}"
        t.pieces[i] = pc


@functools.lru_cache(maxsize=256)
def _stand_in(scene: str, config_json: str) -> StandInTable:
    config = json.loads(config_json)
    if "teams" in config:
        config["teams"] = {k: [int(a) for a in v] for k, v in config["teams"].items()}
    t = StandInTable(scene, config)
    builder = getattr(scenes, "build_" + scenes.BUILDERS[scene])
    builder(t, _Anything(), _Anything(), **config)
    if players.shared(config):
        _seat_players(t)
    t._load_reach()
    t.initial_on = {pid: Table.piece_place(t, pid) for pid, p in t.pieces.items() if p.movable}
    t.initial_pos = {pid: p.pos.copy() for pid, p in t.pieces.items()}
    return t


def stand_in(scene: str, scene_config: dict) -> StandInTable:
    if scene not in BOARD_SCENES:
        raise ValueError(f"{scene}: text games exist for {BOARD_SCENES} (Jenga's outcome is physics)")
    return _stand_in(scene, json.dumps(scene_config, sort_keys=True))


def rest_pos(t: StandInTable, pid: str, place_id: str, row: int = 0) -> np.ndarray:
    """Where the sim would have the piece resting on that place (a disc in a column: in row ``row``, 0 = bottom)."""
    p, pl = t.pieces[pid], t.places[place_id]
    if pl.kind == "column":
        g = t.config["c4"]
        u, _ = scenes.c4_frame(t)
        xy = u * g["offs"][pl.extra["index"]]
        return np.r_[xy, g["base_h"] + p.size[0] / 2 + row * g["disc_d"]]
    if p.kind == "disc":
        return np.r_[pl.xy, pl.z + p.size[0] / 2 + 3e-4]
    return np.r_[pl.xy, pl.z + p.size[-1] / 2 + 2e-4]


class Board:
    """Where each piece is, in text: ``on[piece]`` is a place id (a column id for a disc dropped in the rack)."""

    def __init__(self, scene: str, scene_config: dict):
        self.scene = scene
        self.scene_config = dict(scene_config)
        self.t = stand_in(scene, self.scene_config)
        self.on = dict(self.t.initial_on)
        self.cols = {plid: [] for plid, pl in self.t.places.items() if pl.kind == "column"}
        self.at = {plid: pid for pid, plid in self.on.items() if plid is not None}

    def copy(self) -> "Board":
        b = Board.__new__(Board)
        b.scene, b.scene_config, b.t = self.scene, self.scene_config, self.t
        b.on, b.at = dict(self.on), dict(self.at)
        b.cols = {k: list(v) for k, v in self.cols.items()}
        return b

    @property
    def places(self):
        return self.t.places

    @property
    def pieces(self):
        return self.t.pieces

    def can_reach(self, arm: int, place: str) -> bool:
        return self.t.can_reach(arm, place)

    def refuse(self, arm: int, piece: str, to: str) -> str:
        """'' if the sim would try the move; else the sim's reason, word for word."""
        if arm not in ARMS:
            return f"no arm {arm}: arms are 1 to 4"
        if piece not in self.t.pieces:
            return f"no piece {piece}"
        p = self.t.pieces[piece]
        if not p.movable:
            return f"{piece} is fixed (a blocking tile)"
        if to not in self.t.places:
            return f"no place {to}"
        pl = self.t.places[to]
        if p.kind == "block":
            return "Jenga blocks have no text game"
        if pl.kind == "column" and p.kind != "disc":
            return f"only discs go in a column; {piece} is a {p.kind}"
        if p.kind == "disc" and pl.kind not in ("column", "slot"):
            return f"a disc goes in a column or a slot, not {to}"
        if pl.kind in ("top", "out"):
            return f"{to} is a Jenga place"
        if pl.blocked:
            return f"{to} is blocked"
        src = self.on.get(piece)
        if p.kind == "disc" and src in self.cols:
            return f"{piece} is in the rack: discs in the rack stay"
        if pl.kind == "column":
            if len(self.cols[to]) >= pl.extra.get("rows", 6):
                return f"column {to} is full"
        else:
            occ = self.at.get(to)
            if occ is not None:
                return f"{to} is occupied by {occ}"
        if src is None:
            return f"{piece} is not on a known place"
        if not self.t.can_take(arm, src):
            return f"arm {arm} can't reach {piece} at {src}"
        if not self.t.can_reach(arm, to):
            return f"arm {arm} can't reach {to}"
        return ""

    def apply(self, piece: str, to: str):
        src = self.on.get(piece)
        if src is not None and self.at.get(src) == piece:
            del self.at[src]
        self.on[piece] = to
        if to in self.cols:
            self.cols[to].append(piece)
        else:
            self.at[to] = piece

    def sync_stand_in(self):
        """Put the stand-in's pieces where this board says (for the check against the sim's own code)."""
        for pid, p in self.t.pieces.items():
            if not p.movable:
                p.pos = self.t.initial_pos[pid].copy()
                continue
            plid = self.on[pid]
            row = self.cols[plid].index(pid) if plid in self.cols else 0
            p.pos = rest_pos(self.t, pid, plid, row)
        self.t.moved()
