"""Lane TD, decision 18 T2 follow-up: which arm joints' reset noise puts the hand on the table at the table base.

Usage: python -m scripts.p2p.td.reset_joints --out <json> [--n-envs 512]

Their reset (play.py _randomize_robot_dof_state): q = lerp(default, uniform(lower, upper), 0.1) per joint, so a joint whose
default sits far from its range's middle gets a large, lopsided noise. Each row: a per-joint scale on the arm's noise
(the fingers' noise as in training), the share of N resets with any robot body touching the table at the first step.
"""

from __future__ import annotations

import argparse
import json
import types

import torch

from scripts.p2p.td.long_check import LONG
from scripts.p2p.td.round_check import _contact_envs


def _randomize(self, env_ids) -> None:
    cfg = self.cfg.reset
    n = env_ids.numel()
    default_pos = self._default_joint_pos[:n]
    lower = self._joint_lower.expand(n, -1)
    upper = self._joint_upper.expand(n, -1)
    reset_scale = torch.zeros_like(default_pos)
    reset_scale[:, :7] = cfg.reset_dof_pos_random_interval_arm * torch.as_tensor(self._diag_arm_scale, device=default_pos.device)
    reset_scale[:, 7:] = cfg.reset_dof_pos_random_interval_fingers * self._diag_finger_scale
    sampled = lower + (upper - lower) * torch.rand_like(default_pos)
    joint_pos = torch.lerp(default_pos, sampled, reset_scale).clamp(lower, upper)
    joint_vel = torch.empty_like(default_pos).uniform_(-cfg.reset_dof_vel_random_interval, cfg.reset_dof_vel_random_interval)
    self._write_joint_state(env_ids, joint_pos, joint_vel)
    self._prev_targets[env_ids] = joint_pos
    self._cur_targets[env_ids] = joint_pos
    self._write_targets(env_ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-envs", type=int, default=512)
    ap.add_argument("--base", default="table")
    args = ap.parse_args()
    from dexsuite.environments.p2p.play import P2PPlayEnv

    over = dict(LONG)
    over["robot.base"] = args.base
    env = P2PPlayEnv(num_envs=args.n_envs, cfg=over, seed=0)
    env._randomize_robot_dof_state = types.MethodType(_randomize, env)
    lo, hi, d = env._joint_lower[:7].tolist(), env._joint_upper[:7].tolist(), env._default_joint_pos[0, :7].tolist()
    reach = [{"joint": k + 1, "default": round(d[k], 4), "down_max": round(0.1 * (lo[k] - d[k]), 3), "up_max": round(0.1 * (hi[k] - d[k]), 3)}
             for k in range(7)]
    z = torch.zeros(env.num_envs, env.num_actions, device=env.device)
    one = lambda k: [1.0 if i == k else 0.0 for i in range(7)]  # noqa: E731
    cases = [("all arm, fingers on", [1.0] * 7, 1.0), ("no arm noise, fingers on", [0.0] * 7, 1.0),
             ("all arm, fingers off", [1.0] * 7, 0.0), ("none", [0.0] * 7, 0.0)]
    cases += [(f"only joint {k + 1}, fingers on", one(k), 1.0) for k in range(7)]
    cases += [("all but 1, fingers on", [0.0] + [1.0] * 6, 1.0), ("all but 3 5 7, fingers on", [1, 1, 0, 1, 0, 1, 0], 1.0),
              ("all but 2 4 6, fingers on", [1, 0, 1, 0, 1, 0, 1], 1.0)]
    rows = []
    for name, arm, fingers in cases:
        env._diag_arm_scale, env._diag_finger_scale = arm, fingers
        torch.manual_seed(0)
        env.reset()
        env.step(z)
        envs, pen = _contact_envs(env)
        row = {"case": name, "arm_scale": arm, "fingers": fingers, "share_pct": round(100.0 * len(envs) / env.num_envs, 2),
               "pen_max_m": round(max(pen), 4) if pen else 0.0}
        rows.append(row)
        print("RJ", json.dumps(row), flush=True)
    with open(args.out, "w") as fh:
        json.dump({"base": args.base, "noise_reach_rad": reach, "rows": rows, "n_envs": args.n_envs}, fh, indent=1)
    print("RJ reach", json.dumps(reach), flush=True)


if __name__ == "__main__":
    main()
