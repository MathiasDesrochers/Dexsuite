"""Lane TD, step 1 (TD1): how many broad-phase candidates and contacts an env needs, with the spec's self-collision.

Usage: python -m scripts.p2p.contact_budget --task play|bigpeg.tol10mm|flipblock.tol4mm --n-envs 64 --steps 900
       --out <json> [--max-pairs 32] [--multiplier 32]

Genesis 0.4.3 raises when one env has more broad-phase candidate pairs than max_collision_pairs x
multiplier_collision_broad_phase (lane D's D5: 128 at 16 x 8 overflowed at 12,288 envs), or more contacts than
max_collision_pairs x 5. This builds the port's env with room to spare, steps it with uniform random actions
(their action range), and records, per step, every env's candidate and contact counts: the max, the 99.9th and
99th percentiles over all env-steps, and the histogram, so the smallest settings that hold can be chosen.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="play")
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--max-pairs", type=int, default=32)
    ap.add_argument("--multiplier", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="extra env cfg overrides key=value (YAML values)")
    ap.add_argument("--hand-xml", default="", help="build the LEAP from this MJCF (tests only)")
    ap.add_argument("--no-merge-filter", action="store_true", help="skip apply_spec_self_collision_filter (tests only)")
    args = ap.parse_args()
    if args.hand_xml:
        from dexsuite.models.grippers.leap.leap import LeapRight

        LeapRight.model_path = args.hand_xml
    if args.no_merge_filter:
        from dexsuite.environments.p2p import _franka_leap as _fl

        _fl.apply_spec_self_collision_filter = lambda solver, f: []

    from genesis.utils.misc import qd_to_torch

    import yaml

    over = {"sim.max_collision_pairs": args.max_pairs, "sim.collision_broad_phase_multiplier": args.multiplier}
    for kv in args.set:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)
    t0 = time.time()
    if args.task == "play":
        from dexsuite.environments.p2p.play import P2PPlayEnv

        env = P2PPlayEnv(num_envs=args.n_envs, cfg=over)
    else:
        from dexsuite.environments.p2p.precise_assembly import P2PPreciseAssemblyEnv

        env = P2PPreciseAssemblyEnv(num_envs=args.n_envs, cfg={"precise_assembly.problem": args.task, **over})
    build_s = time.time() - t0
    torch.manual_seed(args.seed)
    st = env.solver.collider._collider_state
    info = env.solver.collider._collider_info
    broad, cont = [], []
    env.reset()
    t1 = time.time()
    failed = None
    for k in range(args.steps):
        a = torch.rand(env.num_envs, env.num_actions, device=env.device) * 2 - 1
        try:
            env.step(a)
        except Exception as e:  # noqa: BLE001  (Genesis raises on NaN or overflow: record where)
            bad = torch.nonzero(env.solver.get_error_envs_mask().reshape(-1)).reshape(-1).cpu().tolist()
            failed = {"step": k, "error": str(e)[:200], "genesis_envs": bad,
                      "episode_step": [int(env.episode_length_buf[env._g_inv[g]]) for g in bad] if hasattr(env, "episode_length_buf") else None}
            print("TD1_PROBE_FAIL", json.dumps(failed), flush=True)
            break
        broad.append(qd_to_torch(st.n_broad_pairs).reshape(-1).cpu().numpy().copy())
        cont.append(qd_to_torch(st.n_contacts).reshape(-1).cpu().numpy().copy())
    wall = time.time() - t1
    b = np.concatenate(broad) if broad else np.zeros(1, dtype=int)
    c = np.concatenate(cont) if cont else np.zeros(1, dtype=int)

    def stats(x):
        return {"max": int(x.max()), "p999": float(np.percentile(x, 99.9)), "p99": float(np.percentile(x, 99)),
                "median": float(np.median(x)), "hist": {int(k): int(v) for k, v in zip(*np.unique(x, return_counts=True))}}

    rep = {
        "task": args.task, "n_envs": args.n_envs, "steps": args.steps, "env_steps": int(b.size), "build_s": round(build_s, 1),
        "wall_s": round(wall, 1), "max_collision_pairs": int(info.max_collision_pairs[None]),
        "broad_capacity": int(info.max_collision_pairs_broad[None]), "contact_capacity": int(info.max_contact_pairs[None]),
        "possible_pairs": int(info.max_possible_pairs[None]),
        "self_collision_dropped": [list(p) for p in getattr(env, "self_collision_dropped", [])],
        "broad_candidates_per_env": stats(b), "contacts_per_env": stats(c), "overrides": over, "failed": failed,
        "sim_error_counts": getattr(env, "sim_error_counts", None), "object_ang_capped": int(getattr(env, "_ang_capped", 0)),
    }
    with open(args.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    print("TD1_PROBE", args.task, "broad max", rep["broad_candidates_per_env"]["max"], "p99.9", rep["broad_candidates_per_env"]["p999"],
          "contacts max", rep["contacts_per_env"]["max"], "p99.9", rep["contacts_per_env"]["p999"], "possible pairs", rep["possible_pairs"], "errors", rep["sim_error_counts"], "capped", rep["object_ang_capped"], flush=True)


if __name__ == "__main__":
    main()
