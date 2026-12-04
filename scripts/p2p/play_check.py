"""Lane D, D4: the ported Play builds, steps with random actions, and scores the success test.

Usage: python -m scripts.p2p.play_check --n-envs 4096 --steps 200 [--success-test] [--out <json>]

Prints (and writes as JSON): the observation sizes (actor, critic) and each term's size, the build time,
env-steps/s over the random rollout, peak GPU memory, whether everything stayed finite, the termination
counts, and with --success-test: the object held at its goal counts as a success after success_steps, held
2 cm off it doesn't (at the eval tolerance 0.01 m), and at the curriculum's start tolerance 0.02 m.
"""

from __future__ import annotations

import argparse
import json
import time

import torch


def build(n_envs: int, overrides: dict | None = None):
    from dexsuite.environments.p2p.play import P2PPlayEnv

    t0 = time.time()
    env = P2PPlayEnv(num_envs=n_envs, cfg=overrides or {})
    return env, time.time() - t0


def n_contacts(env) -> torch.Tensor:
    """Contacts per env this step (Genesis collider state), in Genesis env order (order doesn't matter here)."""
    from genesis.utils.misc import qd_to_torch

    try:
        return qd_to_torch(env.solver.collider._collider_state.n_contacts).reshape(-1).long().to(env.device)
    except AttributeError:  # Genesis versions name it differently; the count is a readout only
        return torch.zeros(env.num_envs, dtype=torch.long, device=env.device)


def contact_capacity(env):
    info = env.solver.collider._collider_info
    for name in ("max_contact_pairs", "max_contacts"):
        if hasattr(info, name):
            return int(getattr(info, name)[None])
    return None


def random_rollout(env, steps: int) -> dict:
    obs, _ = env.reset()
    finite = bool(torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all())
    counts = {"fall": 0, "max_successes": 0, "hand_far": 0, "timeout": 0}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rew_sum = 0.0
    cmax = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    hist = torch.zeros(64, dtype=torch.long, device="cpu")
    for _ in range(steps):
        a = torch.rand(env.num_envs, env.num_actions, device=env.device) * 2 - 1
        obs, rew, term, trunc, extras = env.step(a)
        finite &= bool(torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all() and torch.isfinite(rew).all())
        rew_sum += float(rew.mean())
        for k, v in env._termination_reasons.items():
            counts[k] += int(v.sum())
        nc = n_contacts(env)
        cmax = torch.maximum(cmax, nc)
        hist += torch.bincount(nc.clamp(max=63).cpu(), minlength=64)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.time() - t0
    out = {
        "steps": steps,
        "env_steps_per_s": env.num_envs * steps / dt,
        "wall_s": dt,
        "finite": finite,
        "mean_reward_per_step": rew_sum / steps,
        "termination_counts": counts,
        "obs_shape": list(obs["policy"].shape),
        "contacts_per_env_max": int(cmax.max()),
        "contacts_per_env_p99": int(torch.quantile(cmax.float(), 0.99)),
        "contacts_per_env_step_hist": {int(i): int(c) for i, c in enumerate(hist.tolist()) if c},
        "max_contact_capacity": contact_capacity(env),
        "state_shape": list(obs["critic"].shape),
    }
    if torch.cuda.is_available():
        out["torch_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return out


def success_test(env, tol: float, offset_m: float, steps: int = 15) -> dict:
    """Hold the object at (goal + offset along x) for `steps` steps; count goal hits."""
    env.cfg.termination.eval_success_tolerance = tol
    env.cfg.domain_randomization.use_object_state_delay_noise = False
    env.reset()
    s0 = env._successes.clone()
    pos = env.goal_pos.clone()
    pos[:, 0] += offset_m
    quat = env.goal_rot.clone()
    env._hold_object_pose = (pos, quat)
    first_hit = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
    zero = torch.zeros(env.num_envs, env.num_actions, device=env.device)
    for k in range(steps):
        env._hold_object_pose = (pos, quat)
        env.step(zero)
        hit = (env._successes > s0) & (first_hit < 0)
        first_hit[hit] = k + 1
        # A hit resamples the goal; stop holding those envs at the old goal by freezing the count.
    env._hold_object_pose = None
    succeeded = (first_hit > 0)
    return {
        "tolerance_m": tol,
        "keypoint_threshold_m": tol * env.cfg.reward.keypoint_scale,
        "offset_m": offset_m,
        "envs": env.num_envs,
        "succeeded": int(succeeded.sum()),
        "first_hit_step_min": int(first_hit[succeeded].min()) if succeeded.any() else None,
        "first_hit_step_max": int(first_hit[succeeded].max()) if succeeded.any() else None,
        "success_steps": env.cfg.termination.success_steps,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--success-test", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-collision-pairs", type=int, default=0)
    args = ap.parse_args()

    from dexsuite.environments.p2p.play import obs_field_sizes

    over = {"sim.max_collision_pairs": args.max_collision_pairs} if args.max_collision_pairs else {}
    env, t_build = build(args.n_envs, over)
    res = {
        "n_envs": args.n_envs,
        "build_s": t_build,
        "device": str(env.device),
        "num_obs": env.num_obs,
        "num_states": env.num_states,
        "num_actions": env.num_actions,
        "obs_terms": {f: obs_field_sizes()[f] for f in env.cfg.obs.obs_list},
        "state_terms": {f: obs_field_sizes()[f] for f in env.cfg.obs.state_list},
        "n_variants": env.n_variants,
        "table_moves_per_env": None,
        "friction": env.friction_info,
    }
    res["rollout"] = random_rollout(env, args.steps)
    res["table_moves_per_env"] = env._table_moves
    if args.success_test:
        res["success_eval_at_goal"] = success_test(env, 0.01, 0.0)
        res["success_eval_2cm_off"] = success_test(env, 0.01, 0.02)
        res["success_start_tol_2cm_off"] = success_test(env, 0.02, 0.02)
    print("PLAY_CHECK " + json.dumps(res))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
