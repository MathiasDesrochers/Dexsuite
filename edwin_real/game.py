"""A game's moves on the real arms: the ``real`` backend of ``edwin_game``, beside ``text`` and ``sim``.

    python -m edwin_game.run --config edwin_game/configs/gen3_tictactoe_scripted.yaml --games 1 --backend real
    python -m edwin_game.run --config edwin_game/configs/play_tictactoe_seer.yaml --games 1 --backend real    # with pictures
    ... --backend real --real-arms --go        # the four real ones: only with somebody next to them
    python -m edwin_game.run --config edwin_game/configs/three_tictactoe_seer.yaml --games 1 --backend real   # three arms, four players

Without ``--real-arms``: four pretend arms and five pretend cameras, the same code. With it, ``--go`` too, or it refuses.
Each move goes through ``move.RealTable``: one arm at a time, the three others read first (home, still, fingers closed, no
fault).

If the agents decide from pictures (or with ``--cameras``), the table has its cameras: before its turn an arm goes to its
look pose, stops, and its own camera takes a picture whose light came after the stop; the wide camera gives the world
picture, and one of the table after each move, for people. The cameras' own program is used if it's on
(``python -m edwin_real cameras``); else they are opened here, for the whole run.

Where a piece is, is what the arm says it did: no camera checks it yet. A move that went wrong half-way leaves its piece
"somewhere": the game stops and says so.

**An arm that only looks** (``table: square_eye``, ``eye.py``): real arm 1 stands up with its power off; its camera takes player 4's picture, and before
each move of another arm it checks that the board is still where it was. It has to be placed first (``./edwin arm1 <board>``).

**Three arms, four players** (``arms: 3``): only the table's three arms and their cameras are asked for. Which real arm is which
arm of the table: ``seats`` (``tables.py``; ``--seats 4,2,3``). The game's ``arm`` is then a player; everything below that
drives, reads, films or names an arm uses the real arm's own number.
"""

from __future__ import annotations

import contextlib
import json
import os
import time

from edwin_real import eye, guards, look, move, tables
from edwin_real.driver import Arm, ArmError
from edwin_real.guards import Refused
from edwin_real.paths import Caps
from edwin_real.place import Place, kept, nominal
from edwin_real.webcam import CameraError

ARMS = (1, 2, 3, 4)
RATE = 20                       # how much faster than real time the pretend arms live


def opener(real: bool, go: bool, out_dir: str, cameras: str = "", film: bool = False, speed: float = 1.0):
    """What ``edwin_game.run`` calls for each game: f(game, album) -> the table. Refuses real arms without a go, before
    anything is connected. ``cameras``: "" (only if a game asks for pictures), "yes", or the address of the cameras'
    program. ``film``: every camera films the whole run, into ``<run>/film``. ``speed``: the arms', 1 (slow) to 4."""
    Caps.slow(speed)                                         # refuses a speed out of its range
    if real and not go:
        raise SystemExit("real arms: not without --go, and only with somebody next to them")
    kept: dict = {}

    def table(game, album=None):
        need = (*sorted(_seats(game).values()), "table") if _wide(game, real) else tuple(sorted(_seats(game).values()))
        only = looks_only(game)
        if only:                                             # its camera watches the board even in a game without pictures
            need = tuple(sorted({only, *need}, key=str)) if album or cameras or film else (only,)
        if (album or cameras or film or only) and kept.get("need") != need:
            if "cams" in kept:
                kept["cams"].close()
            kept.update(cams=open_cameras(not real, cameras, need, **({"modes": {only: eye.MODE}} if only else {})), need=need)
            if film:
                kept["cams"].film(os.path.join(out_dir, "film"))
        return RealMirror(game, real, out_dir, album, kept.get("cams"), speed, wide="table" in need)

    return table


def _wide(game, real: bool) -> bool:
    """Whether this table has a wide camera. Three real arms may play without one (no camera has the seat "table"): it films
    for people. Not if the players decide from its picture."""
    from edwin_real import seats

    return not (real and tables.three(game.settings) and seats.serial_at("camera", seats.TABLE) is None
                and getattr(game, "view_kind", "") != "world_picture")


def _seats(game) -> dict:
    try:
        return tables.seats_of(game.settings)
    except tables.BadSeats as e:
        raise SystemExit(f"not started: {e}") from None


def looks_only(game) -> int | None:
    """The real arm that never moves and whose camera takes a player's picture, if this table has one."""
    return eye.SEAT if tables.three(game.settings) and tables.table_of(game.settings) == eye.TABLE else None


def open_cameras(pretend: bool, address: str = "", need: tuple = (*ARMS, "table"), modes: dict | None = None):
    """The cameras this table needs, on: one per arm, by the arm's number, and the wide one. Raises ``SystemExit`` with what to do.
    ``modes``: other pictures than the usual ones, by camera."""
    from edwin_real import cameras as C

    try:
        if address not in ("", "yes") or (not pretend and C.Remote().alive()):
            cams = C.Remote(address if address not in ("", "yes") else f"http://127.0.0.1:{C.PORT}").start()
        else:
            cams = C.Cameras(need, pretend=pretend, **({"modes": modes} if modes else {})).start()
        state = {s: cams.state().get(str(s), {"state": "the cameras' program doesn't have it"}) for s in need}
        off = [f"camera {s}: {x['state']}" for s, x in state.items() if x["state"] != "on" and not getattr(cams, "one", False)]
    except CameraError as e:
        raise SystemExit(f"not started: {e}") from None
    if off:
        cams.close()
        raise SystemExit(f"not started: {'; '.join(off)}. Run ./edwin doctor")
    return cams


def pretend_places(seats: dict | None = None, table: str | None = None) -> dict:
    """The arms where the sim has them, as if the marks had said so. ``seats``: a table of three (``tables.pretend``)."""
    return {a: _marked(p) for a, p in (tables.pretend(seats, table) if seats else {a: nominal(a) for a in ARMS}).items()}


def _marked(p: Place) -> Place:
    p.marks, p.check, p.lean, p.when = {1: [0.0, 0.0, 0.0]}, 0.0, 0.0, "pretend"
    return p


class RealMirror:
    """The same face as ``edwin_game.sim.SimMirror``."""

    def __init__(self, game, real: bool, out_dir: str, album=None, cams=None, speed: float = 1.0, wide: bool = True):
        """``album``: ``edwin_game.pictures.Album``, if the agents decide from pictures. ``cams``: the table's cameras; then
        every arm has its camera on its hand, for the guards too. ``wide``: the wide camera is one of them."""
        t = game.board0.t
        odd = sorted({p.kind for p in t.pieces.values() if p.movable} - {"cube"})
        if odd:
            raise SystemExit(f"the real arms only take cubes so far, not a {odd[0]} ({game.scene})")
        self.game, self.album, self.cams, self.eyes, self.speed = game, album, cams, None, float(speed)
        self.has_wide = wide
        self.three, self.seats = tables.three(game.settings), _seats(game)
        self.which = tables.table_of(game.settings)          # "square": the table as it was built; "square_eye": with arm 1 looking
        self.looks_only, self.watch = looks_only(game), None
        self.arms = tuple(sorted(self.seats.values()))       # the real arms of this table, by their own numbers
        self.wide = os.path.join(out_dir, "wide", *str(getattr(game, "tag", "game")).split("/"))
        self.n_frames, self.rows, self.serials = 0, [], {}
        self._st = contextlib.ExitStack()
        logs = os.path.join(out_dir, "arms")
        os.makedirs(logs, exist_ok=True)
        try:
            links, places, self.pretend = self._real(logs) if real else self._pretend(logs)
            if self.three:                                   # from the sheet's axes to the game's
                places = tables.fit(places, self.seats, self.which)
            on = game.board0.on
            self.table = move.RealTable(links, places, {i: move.Block(on[i], p.size[0]) for i, p in t.pieces.items() if p.movable},
                                        say=lambda *_: None, spots={k: tuple(p.xy) for k, p in t.places.items()}, lean=tables.leans(game.settings))
            away = [w for w in map(self.table.away, links) if w]
            if away:
                raise SystemExit("not started: " + "; ".join(away) + ". Each arm first: ./edwin --seat N --go home --table, then "
                                 "grip close")
            if album and real and str(getattr(game, "view_kind", "own_picture")).startswith("own"):
                looks = {p: (self.hand(p), self.side(p)) for p in game.active_arms if not self.eye_of(p)}
                new = [(a, s) for a, s in looks.values() if look.cable_seen(self.serials[a], look.board(game.scene, s, self.which)) != "free"]
                if new:
                    turned = "".join(f" (arm {a} also needs --turned {s})" for a, s in new if s)
                    raise SystemExit(f"not started: nobody has watched the camera's cable at this board's look pose on arm "
                                     f"{', '.join(map(str, dict.fromkeys(a for a, _ in new)))}. Each of them first: ./edwin --seat N --camera "
                                     f"--go pose {game.scene}{turned}")
            if self.pretend and cams is not None:
                from edwin_real.pretendcam import Eyes

                self.eyes = Eyes(self, cams)
                self.eyes.once()
                self.eyes.start()
            if self.looks_only:
                self.watch = self._watch(real)
        except BaseException as e:
            self.close()
            if isinstance(e, tables.BadSeats):
                raise SystemExit(f"not started: {e}") from None
            raise

    def _watch(self, real: bool) -> eye.Watch:
        """Arm 1's camera, from where somebody placed it. A pretend one is placed here, from its first picture."""
        scene, t = self.game.scene, self.game.board0.t
        take = lambda: self.cams.take(self.looks_only)                                                      # noqa: E731
        try:
            if real:
                k = eye.kept()
                if k is None or k.scene != scene:
                    raise SystemExit(f"not started: arm {self.looks_only} " + ("isn't placed yet" if k is None else "was placed over another board") + ": its camera takes "
                                     f"a player's picture. Its power stays off, somebody stands it up: ./edwin arm1 {scene}")
            else:
                p = eye.Placing(scene)
                k = p.keep(p.see(take().rgb), write=False)
            w = eye.Watch(k, eye.What(scene, t), take)
            w.look()
        except (Refused, CameraError) as e:
            raise SystemExit(f"not started: {e}") from None
        return w

    def eye_of(self, player: int) -> bool:
        """Does the arm that only looks take this player's picture?"""
        from edwin_game import players

        return players.eye_of(player, self.game.settings) is not None

    def hand(self, player: int) -> int:
        """The real arm that plays for this player."""
        return self.seats[self.game.arm_of(player)]

    def side(self, player: int) -> str | None:
        """Which way it turns for this player's picture, if it's shared: "right" or "left"."""
        from edwin_game import players

        return players.look_of(player, self.game.settings)

    def _pretend(self, logs):
        from edwin_real.standin import StandIn

        q, camera = move.table_home(), self.cams is not None
        body = guards.make(camera=camera).body
        st = {a: self._st.enter_context(StandIn(q=q, rate=RATE, serial=f"PRETEND-{a}")) for a in self.arms}
        for s in st.values():
            s.grip = s._grip_to = 1.0
            s.leaves = True
        links = {a: self._st.enter_context(Arm(s.ip, ("a", "b"), guards.Guards(camera=camera, body=body), go=True, port=s.port, say=lambda *_: None,
                                               log=os.path.join(logs, f"arm{a}.jsonl"))) for a, s in st.items()}
        return links, pretend_places(self.seats if self.three else None, self.which), st

    def _real(self, logs):
        """The real ones, all connected: each one's guards know where the others are, their cameras counted even if this game
        doesn't use them."""
        from edwin_real import doctor, others, seats
        from edwin_real.__main__ import login

        word = login()
        plug, places = doctor.gen3_serials(word), {}
        for a in self.arms:                                  # all of it known before the first one is connected
            self.serials[a], places[a] = seats.serial_at("gen3_lite", a), kept(a)
            if self.serials[a] not in plug:
                raise SystemExit(f"not started: the arm of seat {a} doesn't answer. Run ./edwin doctor")
            if places[a] is None:
                raise SystemExit(f"not started: where arm {a} stands isn't known. Touch its marks first: ./edwin --seat {a} --go touch")
        if self.three:
            tables.fit(places, self.seats, self.which)
        try:
            got = self._st.enter_context(others.together(word, go=True, logs=logs, name="game", plug=plug))
        except (ArmError, Refused) as e:
            raise SystemExit(f"not started: {e}") from None
        links = {a: got[a] for a in self.arms}               # another one that answers is only kept away from
        return links, places, {}

    # ---- what the game asks ------------------------------------------------------------------------------------------
    def play(self, arm: int, piece: str, to: str, expect: dict, retries: int = 1, fail_tries: int = 0,
             key: str | None = None) -> dict:
        """One move. It is tried again only if nothing was moved out of its place: refused, or the fingers closed on
        nothing and the arm went back. ``arm``: the player, as in the game."""
        tries, player, arm = [], arm, self.hand(arm)
        for _ in range(int(retries) + 1):
            t0 = time.time()
            for s in self.pretend.values():
                s.block = None
            if arm in self.pretend:                          # the pretend fingers meet a cube, unless told to miss it
                self.pretend[arm].block = None if len(tries) < fail_tries else self.table.blocks[piece].side
            if self.watch:
                try:
                    self.watch.look()
                except Refused as e:                         # nothing has moved, and nothing will
                    tries.append({"ok": False, "reason": f"{type(e).__name__}: {e}", "error_m": None, "sim_s": None, "wall_s": round(time.time() - t0, 1)})
                    break
            try:
                r = self.table.do_move(arm, piece, to, speed=self.speed)
            except (ArmError, Refused) as e:                 # half-way: nobody knows where the piece is
                self.table.blocks[piece].at = None
                r = {"ok": False, "reason": f"{type(e).__name__}: {e}", "crashed": True}
            r.update(error_m=None, sim_s=r.get("planned_s"), wall_s=round(time.time() - t0, 1))
            tries.append(r)
            if r["ok"] or r.get("crashed"):
                break
        diffs = self.differences(expect)
        out = {"asked": {"arm": player, "piece": piece, "to": to}, "ok": tries[-1]["ok"], "reason": tries[-1]["reason"],
               "error_m": None, "sim_s": tries[-1]["sim_s"], "ended": self.table.blocks[piece].at, "pos": None,
               "agrees": not diffs, "differences": diffs, "arms_home": self.home(), "tries": tries,
               "seen_by": "nobody: the arm's own account", **({"real_arm": arm} if self.three else {})}
        if self.cams is not None:
            out["wide_picture"] = self.look_from_above(f"turn_{self.game.turn:02d}_after")
        self.rows.append({k: out[k] for k in ("asked", "ok", "reason", "arms_home", "real_arm") if k in out})
        print(json.dumps(self.rows[-1]), flush=True)
        return out

    def look_from_above(self, name: str) -> str:
        """The wide camera's picture, for people and the log. If it can't be taken the game goes on: it says so."""
        from PIL import Image

        if not self.has_wide:
            return "none: this table has no wide camera"
        try:
            shot = self.cams.take("table")
        except CameraError as e:
            return f"none: {e}"
        os.makedirs(self.wide, exist_ok=True)
        path, k = os.path.join(self.wide, f"{name}.jpg"), 1
        while os.path.exists(path):
            k += 1
            path = os.path.join(self.wide, f"{name}_{k}.jpg")
        Image.fromarray(shot.rgb).save(path, quality=88)
        return path

    # ---- the pictures the agents decide from -------------------------------------------------------------------------
    def picture(self, game, arm: int, kind: str) -> str:
        """The same call as ``SimMirror.picture``: the table checked against the game's board before and after. An own
        picture: the arm goes to its look pose, stops, its own camera takes a frame that began after the stop, it goes
        back. The world picture: the wide camera's, every arm at home. ``arm``: the player; a shared arm turns to that player's
        side for its picture. The player of the arm that only looks: nobody moves, that arm's camera takes it, cut around the board."""
        from edwin_game.pictures import PictureError, in_order

        t0, want = time.time(), in_order(game.board)
        player, arm = arm, self.hand(arm)

        def no(why, diffs=None):
            e = PictureError(why)
            e.differences = diffs or {}
            return e

        def check(when):
            diffs = self.differences(want)
            away = [w for w in map(self.table.away, self.table.links) if w]
            if diffs or away:
                raise no(f"{when} arm {arm}'s picture: " + ("the table isn't the game's board" if diffs else "; ".join(away)), diffs)

        for s in self.pretend.values():                      # nothing between the pretend fingers
            s.block = None
        if not self.table._one.acquire(blocking=False):      # a look moves an arm too
            raise no(f"arm {arm}'s picture: another arm is moving: one at a time")
        try:
            check("before")
            if kind == "world_picture":
                shot, info = self.cams.take("table"), {"look_s": 0.0}
                rgb = shot.rgb
            elif kind == "own_picture" and self.eye_of(player):
                shot = self.watch.look()                     # every arm is at home: ``check`` said so
                rgb, info = self.watch.picture(shot.rgb, player, self.cams_size())
                info.update(look_s=0.0, turned=False)
            elif kind == "own_picture":
                if self.watch:
                    self.watch.look()
                rest = {k: move.solid(b, spots=self.table.spots) for k, b in self.table.blocks.items()}
                shot, info = look.look(self.table.links[arm], self.table.planner(arm), self.table.places[arm],
                                       look.pose(game.scene, game.arm_of(player), self.side(player), self.which), lambda: self.cams.take(arm), rest, self.speed)
                rgb = look.upright(shot.rgb, info["turned"])
                if shot.began < info["stopped"]:
                    raise no(f"arm {arm}'s picture began {info['stopped'] - shot.began:.2f} s before the arm stood still")
            else:
                raise no(f"no picture in view {kind}")
            check("after")
        except (ArmError, Refused, CameraError) as e:
            raise no(f"arm {arm}'s picture: {type(e).__name__}: {e}", self.differences(want)) from e
        finally:
            self.table._one.release()
        if shot.seat != ("table" if kind != "own_picture" else self.looks_only if self.eye_of(player) else arm):
            raise no(f"arm {arm} got the picture of camera {shot.seat}")
        path = self.album.save(rgb, game, player, kind, way="pretend" if self.pretend else "real", **{**info, **shot.info})
        self.album.info[path]["wall_s"] = round(time.time() - t0, 1)
        return path

    def cams_size(self) -> tuple:
        """The size of the pictures the other players get."""
        from edwin_real.cameras import ARM_MODE

        return ARM_MODE[0]

    def differences(self, expect: dict) -> dict:
        at = {k: b.at for k, b in self.table.blocks.items()}
        return {p: [on, at.get(p)] for p, on in expect.items() if at.get(p) != on}

    def home(self) -> bool:
        try:
            return not any(self.table.away(a) for a in self.table.links)
        except ArmError:
            return False

    def occupancy(self) -> dict:
        return {"on": {k: b.at for k, b in self.table.blocks.items()}, "columns": {}}

    def close(self):
        if self.eyes:
            self.eyes.stop()
        self._st.close()
