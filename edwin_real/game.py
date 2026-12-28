"""A game's moves on the real arms: the ``real`` backend of ``edwin_game``, beside ``text`` and ``sim``.

    python -m edwin_game.run --config edwin_game/configs/gen3_tictactoe_scripted.yaml --games 1 --backend real
    ... --backend real --real-arms --go        # the four real ones: only with somebody next to them

Without ``--real-arms``: four pretend arms, the same code. With it, ``--go`` too, or it refuses. Each move goes through
``move.RealTable``: one arm at a time, the three others read first (home, still, fingers closed, no fault).

There is no camera on the table yet: where a piece is, is what the arm says it did. A move that went wrong half-way
leaves its piece "somewhere": the game stops and says so.
"""

from __future__ import annotations

import contextlib
import json
import os
import time

from edwin_real import guards, home_folder, move
from edwin_real.driver import Arm, ArmError
from edwin_real.guards import Refused
from edwin_real.place import Place, nominal

ARMS = (1, 2, 3, 4)
RATE = 20                       # how much faster than real time the pretend arms live


def opener(real: bool, go: bool, out_dir: str):
    """What ``edwin_game.run`` calls for each game. Refuses real arms without a go, before anything is connected."""
    if real and not go:
        raise SystemExit("real arms: not without --go, and only with somebody next to them")
    return lambda game: RealMirror(game, real, out_dir)


def pretend_places() -> dict:
    """The arms where the sim has them, as if the marks had said so."""
    return {a: _marked(nominal(a)) for a in ARMS}


def _marked(p: Place) -> Place:
    p.marks, p.check, p.lean, p.when = {1: [0.0, 0.0, 0.0]}, 0.0, 0.0, "pretend"
    return p


class RealMirror:
    """The same face as ``edwin_game.sim.SimMirror``."""

    def __init__(self, game, real: bool, out_dir: str):
        t = game.board0.t
        odd = sorted({p.kind for p in t.pieces.values() if p.movable} - {"cube"})
        if odd:
            raise SystemExit(f"the real arms only take cubes so far, not a {odd[0]} ({game.scene})")
        self.n_frames, self.rows = 0, []
        self._st = contextlib.ExitStack()
        logs = os.path.join(out_dir, "arms")
        os.makedirs(logs, exist_ok=True)
        try:
            links, places, self.pretend = self._real(logs) if real else self._pretend(logs)
            on = game.board0.on
            self.table = move.RealTable(links, places, {i: move.Block(on[i], p.size[0]) for i, p in t.pieces.items() if p.movable},
                                        say=lambda *_: None, spots={k: tuple(p.xy) for k, p in t.places.items()})
            away = [w for w in map(self.table.away, links) if w]
            if away:
                raise SystemExit("not started: " + "; ".join(away) + ". Each arm first: ./edwin --seat N --go home --table, then "
                                 "grip close")
        except BaseException:
            self.close()
            raise

    def _pretend(self, logs):
        from edwin_real.standin import StandIn

        q, body = move.table_home(), guards.make().body
        st = {a: self._st.enter_context(StandIn(q=q, rate=RATE, serial=f"PRETEND-{a}")) for a in ARMS}
        for s in st.values():
            s.grip = s._grip_to = 1.0
            s.leaves = True
        links = {a: self._st.enter_context(Arm(s.ip, ("a", "b"), guards.Guards(body=body), go=True, port=s.port, say=lambda *_: None,
                                               log=os.path.join(logs, f"arm{a}.jsonl"))) for a, s in st.items()}
        return links, pretend_places(), st

    def _real(self, logs):
        from edwin_real import doctor, seats, usb
        from edwin_real.__main__ import login

        word = login()
        plug = doctor.gen3_serials(word)
        links, places = {}, {}
        for a in ARMS:
            serial, path = seats.serial_at("gen3_lite", a), os.path.join(home_folder(), f"place_{a}.json")
            if serial not in plug:
                raise SystemExit(f"not started: the arm of seat {a} doesn't answer. Run ./edwin doctor")
            if not os.path.exists(path):
                raise SystemExit(f"not started: where arm {a} stands isn't known. Touch its marks first")
            places[a] = Place.load(path)
            links[a] = self._st.enter_context(Arm(usb.ARM_IP, word, guards.make(), go=True, plug=plug[serial], expect=serial,
                                                  log=os.path.join(logs, f"arm{a}.jsonl")))
        return links, places, {}

    # ---- what the game asks ------------------------------------------------------------------------------------------
    def play(self, arm: int, piece: str, to: str, expect: dict, retries: int = 1, fail_tries: int = 0,
             key: str | None = None) -> dict:
        """One move. It is tried again only if nothing was moved out of its place: refused, or the fingers closed on
        nothing and the arm went back."""
        tries = []
        for _ in range(int(retries) + 1):
            t0 = time.time()
            for s in self.pretend.values():
                s.block = None
            if arm in self.pretend:                          # the pretend fingers meet a cube, unless told to miss it
                self.pretend[arm].block = None if len(tries) < fail_tries else self.table.blocks[piece].side
            try:
                r = self.table.do_move(arm, piece, to)
            except (ArmError, Refused) as e:                 # half-way: nobody knows where the piece is
                self.table.blocks[piece].at = None
                r = {"ok": False, "reason": f"{type(e).__name__}: {e}", "crashed": True}
            r.update(error_m=None, sim_s=r.get("planned_s"), wall_s=round(time.time() - t0, 1))
            tries.append(r)
            if r["ok"] or r.get("crashed"):
                break
        diffs = self.differences(expect)
        out = {"asked": {"arm": arm, "piece": piece, "to": to}, "ok": tries[-1]["ok"], "reason": tries[-1]["reason"],
               "error_m": None, "sim_s": tries[-1]["sim_s"], "ended": self.table.blocks[piece].at, "pos": None,
               "agrees": not diffs, "differences": diffs, "arms_home": self.home(), "tries": tries,
               "seen_by": "nobody: the arm's own account"}
        self.rows.append({k: out[k] for k in ("asked", "ok", "reason", "arms_home")})
        print(json.dumps(self.rows[-1]), flush=True)
        return out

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
        self._st.close()
