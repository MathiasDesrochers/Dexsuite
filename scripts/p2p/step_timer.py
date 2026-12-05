"""Lane TD: time each control step of an env (and dump the Python stack if one hangs), to find a slow or stuck step.

Usage: python -m scripts.p2p.step_timer --task bigpeg.tol10mm|play --n-envs 1536 --steps 20 [--set k=v ...]
       [--hang-dump-s 60]
"""

from __future__ import annotations

import argparse
import faulthandler
import sys
import time

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bigpeg.tol10mm")
    ap.add_argument("--n-envs", type=int, default=1536)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--hang-dump-s", type=float, default=60.0)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    import yaml

    faulthandler.dump_traceback_later(args.hang_dump_s, repeat=True, file=sys.stderr)
    over = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)
    import genesis as gs

    gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu, logging_level="warning", performance_mode=True)
    t0 = time.time()
    if args.task == "play":
        from dexsuite.environments.p2p.play import P2PPlayEnv

        env = P2PPlayEnv(num_envs=args.n_envs, cfg=over)
    else:
        from dexsuite.environments.p2p.precise_assembly import P2PPreciseAssemblyEnv

        env = P2PPreciseAssemblyEnv(num_envs=args.n_envs, cfg={"precise_assembly.problem": args.task, **over})
    print(f"STEP_TIMER build {time.time() - t0:.1f} s", flush=True)
    t1 = time.time()
    env.reset()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"STEP_TIMER reset {time.time() - t1:.1f} s", flush=True)
    for k in range(args.steps):
        t = time.time()
        a = torch.rand(env.num_envs, env.num_actions, device=env.device) * 2 - 1
        env.step(a)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print(f"STEP_TIMER step {k} {time.time() - t:.3f} s errors {getattr(env, 'sim_error_counts', None)}", flush=True)
    faulthandler.cancel_dump_traceback_later()
    print("STEP_TIMER done", flush=True)


if __name__ == "__main__":
    main()
