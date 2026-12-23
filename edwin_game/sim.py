"""The sim side: play a text game's moves on the SO-101 arms through ``edwin_sim.api`` (one scene per process).

A clip is written frame by frame, never kept in memory (a move is about 1 GB of frames: that is what froze
math-desktop on 21 Dec). Call ``close()`` in a ``finally``, or use it as ``with SimMirror(...) as sim``: the clip then
plays even when a move fails. Beside the clip, ``<clip>.marks.json`` says which frames belong to which move
(``python -m edwin_game.clip`` puts the captions on).

``play`` is the move a live game uses: it compares the whole table with the text game's board after the move, tries
again if the piece didn't get there, and says where every piece really is. The table and the game never drift apart:
the caller applies the move only if ``agrees``.

Settings (a config's ``live``): ``arm_retries`` (tries after a move that left the table unlike the game, default 1),
``view`` (the camera: a name from ``edwin_sim.showcase.VIEWS``; default per scene), ``every`` (physics steps per video
frame, 12), ``fps`` (25: with 12 steps of 10 ms, three times real speed), ``res`` (1280 x 720), ``fail_move`` ({at: <turn>, tries: <n>}:
make that turn's grasp miss on its first n tries, to test the failure path).
"""

from __future__ import annotations

import json
import math
import os

LIVE_DEFAULTS = {"arm_retries": 1, "view": None, "every": 12, "fps": 25, "res": [1280, 720], "fail_move": None}
VIEW_FOR_SCENE = {"connect4": "rack"}           # the others: "show" (all four risers, the board between the arms)
COLUMN_NEAR = 0.016                             # m: a disc this close to a column's centre line, below its top, is in it


def live_settings(settings: dict | None) -> dict:
    s = dict(LIVE_DEFAULTS, **(settings or {}))
    unknown = set(s) - set(LIVE_DEFAULTS)
    if unknown:
        raise ValueError(f"live: unknown {sorted(unknown)}")
    return s


class SimMirror:
    def __init__(self, scene: str, scene_config: dict, seed: int, record: str | None = None, record_every: int = 4,
                 fps: int | None = None, view: str | None = None, res=None):
        from edwin_sim import api

        self.api, self.record = api, record
        self.tab = api.load(scene, seed=seed, cameras=True, 
                            scene_res=tuple(res or ((800, 600) if record else (1280, 960))),
                            **scene_config)
        self.every = record_every
        self.writer = None
        self.n_frames = 0
        self.marks: list[dict] = []
        self.view = view
        if record:
            import imageio

            if view:
                self.set_view(view)
            os.makedirs(os.path.dirname(os.path.abspath(record)), exist_ok=True)
            self.fps = int(fps or round(1.0 / (self.tab.world.dt * self.every)))     # default: real time
            self.speed = self.every * self.tab.world.dt * self.fps
            self.writer = imageio.get_writer(record, fps=self.fps, codec="libx264", quality=8, macro_block_size=8,
                                             ffmpeg_log_level="error")
            self.tab.world.recorders.append(self._frame)

    def set_view(self, view: str):
        cams = getattr(self.tab, "cams", None)
        if cams:
            from edwin_sim.showcase import set_view

            set_view(cams["scene"], view)

    def _frame(self, k: int):
        if self.writer is not None and k % self.every == 0:
            self.writer.append_data(self.tab.render("scene"))
            self.n_frames += 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ moves
    def do(self, arm: int, piece: str, to: str) -> dict:
        r = self.api.do_move(arm, piece, to)
        last = self.tab.log[-1] if self.tab.log else {}
        return {"ok": bool(r["ok"]), "reason": r["reason"], "error_m": last.get("error_m"), "sim_s": last.get("sim_s")}

    def _do_or_fail(self, arm: int, piece: str, to: str, fail: bool) -> dict:
        """One try. ``fail``: the grasp is reported as missed, so the arm takes the sim's own way out of a real miss."""
        if not fail:
            return self.do(arm, piece, to)
        from edwin_sim import scenes

        real = scenes.grasp_ok
        scenes.grasp_ok = lambda *a, **k: (False, "made to fail on purpose (live.fail_move)")
        try:
            return self.do(arm, piece, to)
        finally:
            scenes.grasp_ok = real

    def play(self, arm: int, piece: str, to: str, expect: dict, retries: int = 1, fail_tries: int = 0,
             key: str | None = None) -> dict:
        """Ask ``arm`` to put ``piece`` on ``to``; ``expect`` is where the text game has every movable piece after
        the move ({piece: place or column}). Returns what was asked, where the piece ended and whether the table
        agrees with the game."""
        start = self.n_frames
        tries, agrees, diffs = [], False, {}
        for k in range(int(retries) + 1):
            try:
                r = self._do_or_fail(arm, piece, to, k < fail_tries)
            except Exception as e:                       # the arm must not be left out over the table
                r = {"ok": False, "reason": f"error: {type(e).__name__}: {e}", "error_m": None, "sim_s": None,
                     "crashed": True}
            r["arms_home"] = self.home()
            diffs = self.differences(expect)
            agrees = not diffs
            tries.append(r)
            # again only if the piece just isn't there yet and nothing else moved: a knocked piece can't be undone
            if agrees or r.get("crashed") or set(diffs) != {piece}:
                break
        where, pos = self.where(piece)
        if key is not None and self.writer is not None:
            self.marks.append({"key": key, "from": start, "to": self.n_frames})
        return {"asked": {"arm": arm, "piece": piece, "to": to}, "ok": tries[-1]["ok"], "reason": tries[-1]["reason"],
                "error_m": tries[-1]["error_m"], "sim_s": tries[-1]["sim_s"], "ended": where, "pos": pos,
                "agrees": agrees, "differences": diffs, "arms_home": tries[-1]["arms_home"], "tries": tries}

    def home(self) -> bool:
        """All arms at home, sending home any that isn't. False if one still isn't."""
        out = [a["id"] for a in self.api.get_state().get("arms", []) if not a["at_home"]]
        if not out:
            return True
        try:
            from edwin_sim import scenes

            scenes.unweld(self.tab)
            for a in out:
                self.tab.arms[a].go_home()
            self.tab.world.step(30)
        except Exception as e:
            print(f"arm(s) {out} could not be sent home: {type(e).__name__}: {e}", flush=True)
        return all(a["at_home"] for a in self.api.get_state().get("arms", []))

    # ------------------------------------------------------------------ what the table says
    def _state_where(self, st: dict) -> dict:
        """{movable piece: (place or column it rests in, or None; [x, y, z])}."""
        columns = [p for p in st["places"] if p["kind"] == "column"]
        out = {}
        for p in st["pieces"]:
            if not p["movable"]:
                continue
            on, pos = p["on"], p.get("pos")
            if on is None and columns and pos is not None:
                near = min(columns, key=lambda c: math.dist(c["pos"][:2], pos[:2]))
                if math.dist(near["pos"][:2], pos[:2]) < COLUMN_NEAR and pos[2] < near["pos"][2] + 0.005:
                    on = near["id"]
            out[p["id"]] = (on, pos)
        return out

    def where(self, piece: str):
        return self._state_where(self.api.get_state()).get(piece, (None, None))

    def differences(self, expect: dict) -> dict:
        """{piece: [where the game has it, where the table has it]} for every movable piece that differs."""
        table = self._state_where(self.api.get_state())
        return {p: [on, table.get(p, (None, None))[0]] for p, on in expect.items() if table.get(p, (None, None))[0] != on}

    def occupancy(self) -> dict:
        """Where the sim says each movable piece rests ({piece: place}), and each column's disc count."""
        st = self.api.get_state()
        on = {p["id"]: p["on"] for p in st["pieces"] if p["movable"]}
        cols = {pl["id"]: pl["occupied_by"]["count"] for pl in st["places"] if pl["kind"] == "column"}
        return {"on": on, "columns": cols}

    def still(self, path: str, cam: str = "scene"):
        return self.tab.save(cam, path)

    def close(self):
        """Finish the clip's file and its marks. Safe to call twice."""
        w, self.writer = self.writer, None
        if w is not None:
            w.close()
            with open(self.record + ".marks.json", "w") as f:
                json.dump({"fps": self.fps, "speed": self.speed, "view": self.view or "high", "frames": self.n_frames,
                           "marks": self.marks}, f)
