"""Lane G, G4: the Genesis Play env's stepping speed under a physics setting (random actions, the training's DR on).

  python -m scripts.p2p.g.g4_speed --num-envs 1536 --steps 300 --label base --out <jsonl> [--set key=value ...]

Times env.step() alone (no policy, no learner) after a 30-step warm-up: env-steps/s, plus the falls (block under 0.10 m)
per finished episode, and the card's peak (torch's own).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=1536)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default="")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import yaml
    import genesis as gs

    gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu, logging_level="warning", performance_mode=True)
    from dexsuite.environments.p2p.play import P2PPlayEnv

    over = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)
    t0 = time.time()
    env = P2PPlayEnv(num_envs=args.num_envs, cfg=over, seed=args.seed)
    build = time.time() - t0
    env.reset()
    n, dev = env.num_envs, env.device
    for _ in range(30):
        env.step(torch.rand(n, env.num_actions, device=dev) * 2 - 1)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    ends = falls = 0
    t1 = time.time()
    for _ in range(args.steps):
        _, _, term, trunc, _ = env.step(torch.rand(n, env.num_actions, device=dev) * 2 - 1)
        done = term | trunc
        ends += int(done.sum())
        falls += int((done & env._termination_reasons["fall"]).sum())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.time() - t1
    res = {"label": args.label, "set": over, "num_envs": n, "steps": args.steps, "env_steps_per_s": round(n * args.steps / dt),
           "s_per_control_step": round(dt / args.steps, 4), "build_s": round(build, 1), "episode_ends": ends,
           "falls_per_end": round(falls / max(1, ends), 3),
           "torch_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
           "sim_error_counts": dict(getattr(env, "sim_error_counts", {}) or {}), "host": os.uname().nodename}
    print("G4_SPEED " + json.dumps(res), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as fh:
        fh.write(json.dumps(res) + "\n")
    os._exit(0)


if __name__ == "__main__":
    main()
