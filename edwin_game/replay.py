"""Replay a logged game: its setup moves, then every accepted move, in order.

    python -m edwin_game.replay <game log.jsonl> --backend sim [--record out.mp4] [--still out.png] [--out result.json]
    python -m edwin_game.replay <game log.jsonl> --backend text

``--backend sim`` plays the moves on the SO-101 arms through ``edwin_sim.api`` (the scene built with the logged
scene config and seed) and checks the sim's final occupancy against the text game's. ``--backend text`` replays
on the text engine and checks every move is still legal and the final board is the logged one.
"""

from __future__ import annotations

import argparse
import json
import os
import time

from edwin_game.games import make_game
from edwin_game.games.base import Move
from edwin_game.measure import read_log


def moves_of(recs):
    setup = recs[0]
    played = [r["move"] for r in recs if r["type"] == "turn" and r.get("result") == "moved"]
    return setup, setup["setup_moves"], played


def replay_text(recs) -> dict:
    setup, _, played = moves_of(recs)
    g = make_game(setup["game"], setup["settings"], setup["seed"])
    bad = []
    turns = [r for r in recs if r["type"] == "turn"]
    for r in turns:
        if r.get("result") == "moved":
            m = r["move"]
            why = g.check(m["arm"], m["piece"], m["to"])
            if why:
                bad.append({"turn": r["turn"], "move": m, "why": why})
            g.play(Move(m["arm"], m["piece"], m["to"]))
        else:
            g.pass_turn(r["arm"], r.get("why", ""))
    out = next(r for r in recs if r["type"] == "outcome")
    same = g.board.on == out["final_on"]
    return {"moves": len(played), "illegal_on_replay": bad, "final_board_same": same,
            "outcome_same": (g.outcome() == out.get("outcome")) if out.get("outcome") else None}


def rss_mb():
    """This process' memory now, in MB (Linux; None elsewhere)."""
    try:
        with open("/proc/self/statm") as f:
            return round(int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1048576)
    except OSError:
        return None


def replay_sim(recs, record=None, still=None, still_cam="top") -> dict:
    from edwin_game.sim import SimMirror

    setup, setup_moves, played = moves_of(recs)
    t0 = time.time()
    rows = []
    turns = [r["turn"] for r in recs if r["type"] == "turn" and r.get("result") == "moved"]
    with SimMirror(setup["scene"], setup["scene_config"], setup["seed"], record=record) as sim:
        build_s = round(time.time() - t0, 1)
        for kind, ms in (("setup", setup_moves), ("move", played)):
            for m in ms:
                t1 = time.time()
                start = sim.n_frames
                r = sim.do(m["arm"], m["piece"], m["to"])
                r.update(kind=kind, call=m, wall_s=round(time.time() - t1, 1), rss_mb=rss_mb())
                if record:                          # which frames are which turn, for edwin_game.clip
                    key = f"setup:{len(rows)}" if kind == "setup" else f"turn:{turns[len(rows) - len(setup_moves)]}"
                    sim.marks.append({"key": key, "from": start, "to": sim.n_frames})
                print(json.dumps(r), flush=True)
                rows.append(r)
        occ = sim.occupancy()
        if still:
            sim.still(still, still_cam)
    out = next(r for r in recs if r["type"] == "outcome")
    text_on = out["final_on"]
    text_cols = {k: len(v) for k, v in out["final_columns"].items()}
    diff = {p: (text_on.get(p), occ["on"].get(p)) for p in text_on
            if text_on.get(p) not in text_cols and text_on.get(p) != occ["on"].get(p)}
    col_diff = {c: (n, occ["columns"].get(c)) for c, n in text_cols.items() if n != occ["columns"].get(c)}
    errs = [r["error_m"] for r in rows if r.get("error_m") is not None]
    return {"scene": setup["scene"], "seed": setup["seed"], "game_id": setup.get("game_id"), "build_s": build_s,
            "moves": len(rows), "ok": sum(r["ok"] for r in rows), "rows": rows,
            "error_mm": {"mean": round(1000 * sum(errs) / len(errs), 2), "max": round(1000 * max(errs), 2)} if errs else None,
            "final_matches_text": not diff and not col_diff, "piece_diffs": diff, "column_diffs": col_diff,
            "frames": sim.n_frames, "wall_s": round(time.time() - t0, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--backend", choices=("sim", "text"), default="sim")
    ap.add_argument("--record", default=None)
    ap.add_argument("--still", default=None, help="a picture of the end position")
    ap.add_argument("--still-cam", default="top", help="top (straight down) or scene")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    recs = read_log(a.log)
    res = replay_text(recs) if a.backend == "text" else replay_sim(recs, a.record, a.still, a.still_cam)
    res["log"] = os.path.abspath(a.log)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    summary = {k: v for k, v in res.items() if k != "rows"}
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
