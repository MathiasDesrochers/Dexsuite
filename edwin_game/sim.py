"""The sim side: play a text game's moves on the SO-101 arms through ``edwin_sim.api`` (one scene per process).

A clip is written frame by frame, never kept in memory (a move is about 1 GB of frames: that is what froze
math-desktop on 21 Dec). Call ``close()`` in a ``finally``, or use it as ``with SimMirror(...) as sim``: the clip then
plays even when a move fails.
"""

from __future__ import annotations

import os


class SimMirror:
    def __init__(self, scene: str, scene_config: dict, seed: int, record: str | None = None, record_every: int = 4):
        from edwin_sim import api

        self.api, self.record = api, record
        self.tab = api.load(scene, seed=seed, cameras=True, scene_res=(800, 600) if record else (1280, 960),
                            **scene_config)
        self.every = record_every
        self.writer = None
        self.n_frames = 0
        if record:
            import imageio

            os.makedirs(os.path.dirname(os.path.abspath(record)), exist_ok=True)
            fps = int(round(1.0 / (self.tab.world.dt * self.every)))
            self.writer = imageio.get_writer(record, fps=fps, codec="libx264", quality=5, macro_block_size=8,
                                             ffmpeg_log_level="error")
            self.tab.world.recorders.append(self._frame)

    def _frame(self, k: int):
        if self.writer is not None and k % self.every == 0:
            self.writer.append_data(self.tab.render("scene"))
            self.n_frames += 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def do(self, arm: int, piece: str, to: str) -> dict:
        r = self.api.do_move(arm, piece, to)
        last = self.tab.log[-1] if self.tab.log else {}
        return {"ok": bool(r["ok"]), "reason": r["reason"], "error_m": last.get("error_m"), "sim_s": last.get("sim_s")}

    def occupancy(self) -> dict:
        """Where the sim says each movable piece rests ({piece: place}), and each column's disc count."""
        st = self.api.get_state()
        on = {p["id"]: p["on"] for p in st["pieces"] if p["movable"]}
        cols = {pl["id"]: pl["occupied_by"]["count"] for pl in st["places"] if pl["kind"] == "column"}
        return {"on": on, "columns": cols}

    def still(self, path: str, cam: str = "scene"):
        return self.tab.save(cam, path)

    def close(self):
        """Finish the clip's file. Safe to call twice."""
        w, self.writer = self.writer, None
        if w is not None:
            w.close()
