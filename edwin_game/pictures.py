"""The pictures an LLM decides from (``view.kind: own_picture | world_picture``), each taken for one game, one turn and
one arm, after the last move has ended.

The runner asks ``show(game, arm, kind) -> path`` before a turn, and so does the reading check. Two ways to answer:

- **live** (``--backend sim``): ``sim.SimMirror.picture``. The arm goes to its look pose, takes its picture and comes home.
- **fast** (``--backend text``): ``FastPictures`` below. One table is built once; the pieces are put straight where the
  game's board says and the arm is put at its look pose. No physics, so a picture takes about a second.

Every picture is a new file, never written over: ``<run>/pictures/<condition>/<seed>/turn_03.png``. Its name says no arm
and no place (an own view must not give the shared map away). ``info[path]`` says what it is, for the log: game, turn,
arm, kind, the file's fingerprint, where every played piece was at that moment, and what the camera didn't see.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import queue
import threading
import time

from edwin_game import players

HIDDEN_Z = -0.015           # m: a mark that isn't used waits inside the table's top (30 mm thick)
MARK_H = 0.0012             # m: a target's violet mark, just over the grey one it covers


class PictureError(RuntimeError):
    """The table isn't the game's board, or the picture can't be taken: nothing is shown to anybody."""


class Album:
    """The files of a run's pictures and what each one is."""

    def __init__(self, folder: str):
        self.folder, self.info = folder, {}

    def save(self, rgb, game, arm: int, kind: str, **more) -> str:
        from PIL import Image

        where = os.path.join(self.folder, *str(getattr(game, "tag", "game")).split("/"))
        os.makedirs(where, exist_ok=True)
        path, k = os.path.join(where, f"turn_{game.turn:02d}.png"), 1
        while os.path.exists(path):             # never over another picture, whatever it was for
            k += 1
            path = os.path.join(where, f"turn_{game.turn:02d}_{k}.png")
        Image.fromarray(rgb).save(path, compress_level=3)
        if "camera_at" in more:                 # a real arm's: for ``picread``, which finds the places by where the camera was
            with open(path + ".json", "w") as f:
                json.dump({k: more[k] for k in ("camera_at", "fov_deg") if k in more}, f)
        self.info[path] = {"path": os.path.abspath(path), "sha256": fingerprint(path), "game": getattr(game, "tag", None),
                           "turn": game.turn, "arm": arm, **taken_by(game, arm, kind), "kind": kind, "board": played(game.board), **more}
        return path


def taken_by(game, arm: int, kind: str) -> dict:
    """With ``arms: 3``, for the log: which arm took this player's picture, turned which way."""
    settings = getattr(game, "settings", None)
    if kind != "own_picture" or not players.shared(settings):
        return {}
    eye = players.eye_of(arm, settings)
    if eye:                                     # taken by the arm that never moves
        return {"robot_arm": None, "look": None, "looks_through": eye}
    return {"robot_arm": players.arm_of(arm, settings), "look": players.look_of(arm, settings)}


def fingerprint(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def played(board) -> dict:
    """{place: [pieces, a column's from the bottom up]} of the pieces out of the supply."""
    out = {c: list(v) for c, v in board.cols.items() if v}
    out.update({pl: [pid] for pl, pid in board.at.items() if board.places[pl].kind != "slot" and board.pieces[pid].movable})
    return dict(sorted(out.items()))


def in_order(board) -> dict:
    """{movable piece: its place} for ``viewcheck.put`` and ``armview.where``: a column's discs from the bottom up."""
    out = {pid: pl for pid, pl in board.on.items() if pl not in board.cols}
    out.update({pid: c for c, v in board.cols.items() for pid in v})
    return out


def differs(want: dict, have: dict) -> dict:
    """{piece: [where the game has it, where the table has it]}; a column's discs in another order differ too."""
    out = {p: [pl, have.get(p)] for p, pl in want.items() if have.get(p) != pl}
    if not out:
        for c in set(want.values()):
            a, b = ([p for p, pl in x.items() if pl == c] for x in (want, have))
            if len(a) > 1 and a != b:
                out.update({p: [f"{c}, number {a.index(p) + 1} from the bottom", f"{c}, number {b.index(p) + 1}"]
                            for p in a if a.index(p) != b.index(p)})
    return out


class FastPictures(Album):
    """``ctx.pictures`` for text games: a table without physics, in this process.

    The simulator belongs to the thread that made this object. Games may run in other threads (an LLM's answer takes
    seconds): their asks wait in a queue and the owner takes them one at a time in ``serve``. A table is rebuilt only when
    the scene or its settings change, never for team build's target shapes: those are marks that move."""

    def __init__(self, folder: str, say=print):
        super().__init__(folder)
        self.owner, self.asks, self.say = threading.get_ident(), queue.Queue(), say
        self.lock, self.stopped = threading.Lock(), None
        self.key = self.t = self.views = None
        self.marks: dict = {}
        self.builds, self.seconds = 0, []

    # ------------------------------------------------------------------ asked from any thread
    def __call__(self, game, arm: int, kind: str) -> str:
        if threading.get_ident() == self.owner:
            return self.take(game, arm, kind)
        done: cf.Future = cf.Future()
        with self.lock:
            if self.stopped:
                raise PictureError(self.stopped)
            self.asks.put((done, game, arm, kind))
        return done.result()

    def serve(self, wait: float = 0.05):
        """The owner's turn: take the pictures asked for, waiting at most ``wait`` seconds for the first."""
        try:
            done, *ask = self.asks.get(timeout=wait)
        except queue.Empty:
            return
        try:
            done.set_result(self.take(*ask))
        except BaseException as e:
            done.set_exception(e)
            if not isinstance(e, Exception):
                raise

    def stop(self, why: str = "the run has stopped"):
        """No more pictures: whoever waits for one is told so, or the games' threads would wait for ever."""
        with self.lock:
            self.stopped = why
        while True:
            try:
                self.asks.get_nowait()[0].set_exception(PictureError(why))
            except queue.Empty:
                return

    # ------------------------------------------------------------------ the owner's own work
    def take(self, game, arm: int, kind: str) -> str:
        from edwin_sim.armview import where
        from edwin_sim.viewcheck import put

        t0 = time.time()
        t = self.table(game)
        want = in_order(game.board)
        put(t, {p: pl for p, pl in want.items() if pl != game.board0.on[p]})
        diffs = differs(want, where(t))
        if diffs:
            raise PictureError(f"the pieces aren't where the game has them: {diffs}")
        rgb, more = shoot(self.views, arm, kind, drive=False)
        path = self.save(rgb, game, arm, kind, way="fast", **more)
        self.seconds.append(time.time() - t0)
        self.info[path]["wall_s"] = round(self.seconds[-1], 3)
        return path

    def table(self, game):
        cfg = game.scene_config()
        rest = {k: v for k, v in cfg.items() if k != "target"}
        key = json.dumps([game.scene, rest], sort_keys=True)
        if key != self.key:
            self.build(game.scene, rest, "target" in cfg)
            self.key = key
        for sid, mark in self.marks.items():
            on = sid in cfg.get("target", ())
            if mark["on"] is not on:
                xy = self.t.places[sid].xy
                mark["ent"].set_pos([float(xy[0]), float(xy[1]), MARK_H / 2 if on else HIDDEN_Z])
                mark["on"] = on
        return self.t

    def build(self, scene: str, config: dict, targets: bool):
        from edwin_sim.armview import Views
        from edwin_sim.scene import Table

        t0 = time.time()
        self.key = None
        self.views, self.marks = Views(), {}

        def before_build(t, gs, sc):
            self.views.before_build(t, gs, sc)
            m = t.L.SIZES["spot_mark"]
            for sid, pl in t.places.items() if targets else ():
                if pl.kind == "spot":
                    self.marks[sid] = {"on": False, "ent": sc.add_entity(
                        gs.morphs.Box(size=(m, m, MARK_H), pos=(float(pl.xy[0]), float(pl.xy[1]), HIDDEN_Z), fixed=True,
                                      collision=False), surface=gs.surfaces.Default(color=t.L.LOOK["target"]))}

        self.t = Table.build(scene, cameras=False, before_build=before_build, **config,
                             **({"target": []} if targets else {}))
        self.builds += 1
        self.say(f"pictures: table {self.builds} built for {scene}, {time.time() - t0:.0f} s", flush=True)


def shoot(views, arm: int, kind: str, drive: bool) -> tuple:
    """(the picture, what to log of it) with the table as it stands."""
    if kind == "world_picture":
        look = views.world_look()
    elif kind == "own_picture":
        look = views.look(arm, drive=drive)
    else:
        raise ValueError(f"no picture in view {kind}")
    unseen = sorted(k for k in {**look.pieces, **look.places} if k not in look.seen and k in on_board(views.t))
    more = {"look_s": look.seconds, "not_seen": unseen, "seen": sorted(k for k in look.seen)}
    if getattr(look, "whole", None) is not None:    # cut around the board: where the camera was and how it was zoomed, for ``picread``
        more.update(camera_at=look.T.round(6).tolist(), fov_deg=round(look.fov, 4))
    return look.rgb, more


def on_board(t) -> set:
    """The places of the board and the pieces on them."""
    from edwin_sim.armview import where

    places = {i for i, pl in t.places.items() if pl.kind in ("spot", "cell", "column")}
    return places | {p for p, pl in where(t).items() if pl in places}


def wait_for(pending, pictures: FastPictures | None):
    """``cf.wait`` for the first finished game, taking the pictures the others ask for meanwhile."""
    if pictures is None:
        return cf.wait(pending, return_when=cf.FIRST_COMPLETED)
    while True:
        done, left = cf.wait(pending, timeout=0)
        if done:
            return done, left
        pictures.serve()
