"""Lane TD, TD0c: the hand's training ranges (robot spec 3, decision 13) read back from the built Genesis scene.

Usage: python -m scripts.p2p.ranges_check --out <json> [--variant A] [--n-envs 8] [--steps 300]

Reads each hand joint's range from Genesis (by name) against the spec's table, the ranges the env scales its actions
and observations with, the reset pose, and the hand's joint positions over a random-action rollout (min, max).
"""

from __future__ import annotations

import argparse
import json

import torch

SPEC_A = {  # robot spec 3, "Training ranges", variant A (rad)
    "mcp": (-0.1745, 1.5708), "rot": (-0.2618, 0.2618), "pip": (0.0, 1.7453), "dip": (0.0, 1.3963),
    "th_cmc": (-0.1745, 2.094), "th_axl": (-0.1745, 2.443), "th_mcp": (-0.5236, 1.90), "th_ipl": (0.0, 1.88),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="A")
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()
    from dexsuite.environments.p2p import _franka_leap as fl
    from dexsuite.environments.p2p.play import P2PPlayEnv

    env = P2PPlayEnv(num_envs=args.n_envs, cfg={"robot.hand_ranges": args.variant})
    f = env.robot
    lo, hi = f.hand.get_dofs_limit(dofs_idx_local=f.hand_dofs)
    lo, hi = torch.as_tensor(lo), torch.as_tensor(hi)
    lo, hi = (lo[0], hi[0]) if lo.dim() == 2 else (lo, hi)
    rows, worst = [], 0.0
    for k, j in enumerate(fl.HAND_JOINTS):
        spec = SPEC_A[j] if j.startswith("th_") else SPEC_A[j.split("_")[1]]
        if args.variant == "B" and j.endswith("_rot"):
            spec = (-0.0349, 0.0349)
        g = (round(float(lo[k]), 4), round(float(hi[k]), 4))
        env_lo, env_hi = float(env._hand_lower[0, k]), float(env._hand_upper[0, k])
        d = max(abs(g[0] - spec[0]), abs(g[1] - spec[1]), abs(env_lo - spec[0]), abs(env_hi - spec[1]))
        worst = max(worst, d)
        rows.append({"joint": j, "spec": spec, "genesis": g, "env_scaling": (round(env_lo, 4), round(env_hi, 4))})
    env.reset()
    q0 = env.joint_pos_raw[:, 7:].clone()
    qmin, qmax = q0.min(0).values, q0.max(0).values
    torch.manual_seed(0)
    for _ in range(args.steps):
        env.step(torch.rand(env.num_envs, env.num_actions, device=env.device) * 2 - 1)
        q = env.joint_pos_raw[:, 7:]
        qmin, qmax = torch.minimum(qmin, q.min(0).values), torch.maximum(qmax, q.max(0).values)
    for k, r in enumerate(rows):
        r["reset_min_max"] = (round(float(q0[:, k].min()), 4), round(float(q0[:, k].max()), 4))
        r["rollout_min_max"] = (round(float(qmin[k]), 4), round(float(qmax[k]), 4))
        r["rollout_outside_by"] = round(max(0.0, r["genesis"][0] - float(qmin[k]), float(qmax[k]) - r["genesis"][1]), 4)
    rep = {"variant": args.variant, "max_abs_diff_vs_spec_rad": round(worst, 5), "rows": rows,
           "default_pose_inside": all(r["genesis"][0] <= 0.0 <= r["genesis"][1] for r in rows),
           "rollout_max_outside_rad": max(r["rollout_outside_by"] for r in rows),
           "rollout": {"envs": args.n_envs, "steps": args.steps, "actions": "uniform random"}}
    with open(args.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    print("TD0C", json.dumps({k: v for k, v in rep.items() if k != "rows"}), flush=True)
    for r in rows:
        print("TD0C", r["joint"], "spec", r["spec"], "genesis", r["genesis"], "env", r["env_scaling"], "reset", r["reset_min_max"],
              "rollout", r["rollout_min_max"], flush=True)


if __name__ == "__main__":
    main()
