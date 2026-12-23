"""Run a file of move calls on a scene, one per line, as an LLM's output would come.

    python -m edwin_sim.run --scene tictactoe --calls calls.jsonl [--record out.mp4] [--seed 0] [--out result.json]

Each line: ``{"arm": 2, "piece": "X3", "to": "B2"}`` (a ``{"tool": "get_state"}`` line is answered too).
Fixed seed and scripted motions: the same calls file gives the same result.
"""

from __future__ import annotations

import argparse
import json
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--calls", required=True)
    ap.add_argument("--record", default=None, help="mp4 of the scene camera")
    ap.add_argument("--record-every", type=int, default=4, help="one frame every N physics steps (dt 0.01 s)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="{}", help='JSON config for the scene, e.g. {"blocked": ["C3"]}')
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from edwin_sim import api

    t0 = time.time()
    tab = api.load(a.scene, seed=a.seed, cameras=True, scene_res=(800, 600) if a.record else (1280, 960),
                   **json.loads(a.config))
    writer = None
    if a.record:       # each frame goes to the file as it comes: kept in memory, a move is about 1 GB
        import imageio

        os.makedirs(os.path.dirname(os.path.abspath(a.record)), exist_ok=True)
        fps = int(round(1.0 / (tab.world.dt * a.record_every)))
        writer = imageio.get_writer(a.record, fps=fps, codec="libx264", quality=5, macro_block_size=8,
                                    ffmpeg_log_level="error")
        tab.world.recorders.append(
            lambda k: writer.append_data(tab.render("scene")) if k % a.record_every == 0 else None)
    results = []
    try:
        for line in open(a.calls):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            c = json.loads(line)
            if c.get("tool") == "get_state":
                results.append({"call": c, "state": api.get_state()})
                continue
            r = api.do_move(c["arm"], c["piece"], c["to"])
            print(json.dumps({"call": c, "ok": r["ok"], "reason": r["reason"]}), flush=True)
            results.append({"call": c, "ok": r["ok"], "reason": r["reason"]})
    finally:
        if writer is not None:
            tab.world.recorders.clear()
            writer.close()     # the clip plays even when a move fails
    out = {"scene": a.scene, "seed": a.seed, "results": results, "log": tab.log, "state_after": api.get_state(),
           "wall_s": round(time.time() - t0, 1)}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({"n": len(results), "ok": sum(1 for r in results if r.get("ok")), "wall_s": out["wall_s"]}))


if __name__ == "__main__":
    main()
