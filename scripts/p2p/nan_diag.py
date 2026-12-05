"""Lane TD: what one env is doing when Genesis raises "Invalid constraint forces causing 'nan'" (random-action Play).

Usage: python -m scripts.p2p.nan_diag --n-envs 64 --seed 0 --steps 40 [--set k=v ...]
Replays contact_budget's random rollout (same seeds) and, from --watch-from on, prints for the env that fails:
the object's pose and speed, the table's top, the arm and hand joint speeds, and its contacts by link pair.
"""

from __future__ import annotations

import argparse
import json

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="play")
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--watch-from", type=int, default=15)
    ap.add_argument("--max-pairs", type=int, default=16)
    ap.add_argument("--multiplier", type=int, default=32)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--zero-actions", action="store_true")
    args = ap.parse_args()
    import yaml

    over = {"sim.max_collision_pairs": args.max_pairs, "sim.collision_broad_phase_multiplier": args.multiplier}
    for kv in args.set:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)
    if args.task == "play":
        from dexsuite.environments.p2p.play import P2PPlayEnv

        env = P2PPlayEnv(num_envs=args.n_envs, cfg=over)
    else:
        from dexsuite.environments.p2p.precise_assembly import P2PPreciseAssemblyEnv

        env = P2PPreciseAssemblyEnv(num_envs=args.n_envs, cfg={"precise_assembly.problem": args.task, **over})
    torch.manual_seed(args.seed)
    solver = env.solver
    names = {l.idx: l.name for l in solver.links}
    env.reset()
    print("DIAG overrides", json.dumps(over), flush=True)
    for k in range(args.steps):
        a = torch.rand(env.num_envs, env.num_actions, device=env.device) * 2 - 1
        if args.zero_actions:
            a = torch.zeros_like(a)
        try:
            env.step(a)
        except Exception as e:  # noqa: BLE001
            bad = torch.nonzero(solver.get_error_envs_mask().reshape(-1)).reshape(-1).cpu().tolist()
            print("DIAG_FAIL step", k, "genesis envs", bad, str(e)[:120], flush=True)
            for g in bad:
                i = int(env._g_inv[g])
                print("  policy env", i, "block", i % max(1, env.n_variants), "size", env.pool.sizes[i % len(env.pool)].tolist(),
                      "mass_g", round(float(env.pool.masses[i % len(env.pool)]) * 1000, 1), flush=True)
            break
        if k >= args.watch_from:
            c = solver.collider.get_contacts(as_tensor=False, to_torch=True)
            for i in range(env.num_envs):
                g = int(env._g[i])
                if g != 26 and not (args.n_envs < 26):
                    continue
                pairs = {}
                for la, lb, f in zip(c["link_a"][g].tolist(), c["link_b"][g].tolist(), c["force"][g]):
                    key = f"{names.get(la)}-{names.get(lb)}"
                    pairs[key] = round(pairs.get(key, 0.0) + float(torch.linalg.norm(f)), 2)
                print("DIAG step", k, "env", i, "g", g, "obj_pos", [round(v, 3) for v in env.obj_pos[i].tolist()],
                      "obj_v", round(float(torch.linalg.norm(env.obj_linvel[i])), 3), "obj_w", round(float(torch.linalg.norm(env.obj_angvel[i])), 2),
                      "qd_max", round(float(env.joint_vel_raw[i].abs().max()), 2), "qd_arg", int(env.joint_vel_raw[i].abs().argmax()),
                      "contacts", pairs, flush=True)


if __name__ == "__main__":
    main()
