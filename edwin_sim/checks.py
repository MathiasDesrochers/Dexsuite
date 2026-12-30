"""Repeatability: many random moves that the reach table allows, across all 4 arms, with a fixed seed.

    python -m edwin_sim.checks --scene shape --n 200 --seed 0 --out ~/edwin-coord/runs/checks/shape

Writes ``calls.jsonl`` (the moves, replayable with ``python -m edwin_sim.run``), ``results.jsonl`` (one line per
move: ok, reason, placement error, whether the arm moved, sim time) and ``summary.json`` (success rate per arm,
how many failures were refused before the arm moved, every failure with its cause). A move is drawn as: a random arm, a random free piece on a place that arm reaches, a random free place
that arm reaches (the board, or its own empty supply slots).

After a failed move the scene goes back to as built (``Table.reset``), so one failure is counted once and never
spoils the moves after it; the reset is written in the results. When no arm has a move left (Connect Four: every
disc in the rack), the round ends and the scene is reset too.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

from edwin_sim import scenes


def candidates(t, arm, rng):
    pieces = []
    for pid, p in t.pieces.items():
        if not p.movable or scenes.piece_free(t, pid) or scenes.not_yours(t, arm, pid):
            continue
        src = t.piece_place(pid)
        if src is None or not t.can_take(arm, src):
            continue
        pieces.append((pid, src))
    if not pieces:
        return None
    pid, src = rng.choice(pieces)
    kind = t.pieces[pid].kind
    targets = []
    for plid, pl in t.places.items():
        if plid == src or pl.blocked or pl.kind in ("top", "out"):
            continue
        if pl.kind == "slot" and pl.owner != arm:
            continue
        if kind == "disc" and pl.kind not in ("column", "slot"):
            continue
        if kind != "disc" and pl.kind == "column":
            continue
        if not t.can_reach(arm, plid):
            continue
        if pl.kind == "column":
            if scenes.column_count(t, plid) >= pl.extra.get("rows", 6):
                continue
        elif t.occupant(plid) is not None:
            continue
        targets.append(plid)
    if not targets:
        return None
    return pid, rng.choice(targets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="{}")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from edwin_sim.scene import Table

    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    t = Table.build(a.scene, seed=a.seed, cameras=False, **json.loads(a.config))
    if t.reach is None:
        print("warning: no reach table for this scene; using the layout's radius filter")
    fc = open(os.path.join(a.out, "calls.jsonl"), "w")
    fr = open(os.path.join(a.out, "results.jsonl"), "w")
    stats = {}
    fails = []
    t0 = time.time()
    done = 0
    tries = 0
    idle = 0
    rounds = 1
    resets = 0
    while done < a.n and tries < a.n * 5:
        tries += 1
        arm = rng.choice(t.players)           # an arm, or a player where players share one
        c = candidates(t, arm, rng)
        if c is None:
            idle += 1
            if idle >= 12:      # no arm found a move 12 times running: the round is over
                t.reset()
                rounds += 1
                idle = 0
                fr.write(json.dumps({"reset": "end of round", "after": done}) + "\n")
            continue
        idle = 0
        pid, to = c
        call = {"arm": arm, "piece": pid, "to": to}
        fc.write(json.dumps(call) + "\n")
        fc.flush()
        src = t.piece_place(pid)
        r = t.do_move(arm, pid, to)
        done += 1
        r.setdefault("from", src)
        rec = {"i": done, **call, "ok": r["ok"], "reason": r["reason"], "error_m": r.get("error_m"),
               "moved": bool(r.get("moved", True)), "sim_s": r["sim_s"], "wall_s": round(time.time() - t0, 1)}
        rec.update({k: r[k] for k in ("from", "qd_max", "qd_seen", "reach_deg", "lag_rad") if k in r})      # Gen3 lite
        fr.write(json.dumps(rec) + "\n")
        fr.flush()
        s = stats.setdefault(arm, {"n": 0, "ok": 0, "refused": 0})
        s["n"] += 1
        s["ok"] += int(r["ok"])
        s["refused"] += int(not r["ok"] and not r.get("moved", True))
        if not r["ok"]:
            fails.append(rec)
        print(json.dumps(rec), flush=True)
        if not r["ok"] and r.get("moved", True):
            t.reset()
            resets += 1
            fr.write(json.dumps({"reset": "after a failure", "after": done}) + "\n")
    errs = [x["error_m"] for x in t.log if x.get("error_m") is not None and x["ok"]]
    summary = {"scene": a.scene, "seed": a.seed, "config": json.loads(a.config), "n": done,
               "ok": sum(s["ok"] for s in stats.values()),
               # failures refused before the arm moved (the move's plan found no way): counted in n, not in ok
               "refused_before_moving": sum(s["refused"] for s in stats.values()), "per_arm": stats,
               "placement_error_mm": {"mean": round(1000 * sum(errs) / len(errs), 2) if errs else None,
                                      "max": round(1000 * max(errs), 2) if errs else None},
               "rounds": rounds, "resets_after_failure": resets,
               "failures": fails, "wall_s": round(time.time() - t0, 1)}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}))


if __name__ == "__main__":
    main()
