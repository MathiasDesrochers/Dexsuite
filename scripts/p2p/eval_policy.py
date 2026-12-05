"""Lane TD: a trained checkpoint scored in the port, by their offline rule (evaluation/eval_offline.py, worker mode).

Usage:
  python -m scripts.p2p.eval_policy --task p2p_precise_assembly --problem bigpeg.tol10mm --checkpoint <pth>
      --num-envs 640 --seed 0 --out <json> [--record-dir <dir>]
  python -m scripts.p2p.eval_policy --task p2p_play --checkpoint <pth> --num-envs 640 --seed 42 --out <json>

Their rule, kept: N parallel envs, each env's FIRST episode is one trial; the policy deterministic (rl_games
player, their agent YAML); DR and observation noise off (their EVAL_DR_OFF_OVERRIDES, the port's same keys);
episodes ending within --min-episode-steps (100) dropped as unstable starts; both counts reported.

- PreciseAssembly (tasks spec 5): success = every subgoal reached (successes >= max goals) in the first
  episode, read from the env's pre-reset copies as theirs; mean goal ratio; for task 1 the seated depth as lane
  T's T5: the deepest the peg's bottom got below the hole's rim in the first episode, counted only while the peg's
  centre is within 25 mm of the hole's axis (mm; 49 = fully seated); reported over the successes.
- Play (lane T's T4): the eval tolerance 0.01 m held 10 steps; first-goal success (>= 1 goal in the first
  episode) and goals per episode (mean, median, max).
- --record-dir: env 0's first episode recorded in their render_assembly_sequence.py format (plan.json,
  rollout_0.npz, and a URDF of the meshes Genesis draws), for their blender_render_rollout.py (lane D's D8).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

EVAL_DR_OFF = {  # theirs (evaluation/eval_isaacsim.py EVAL_DR_OFF_OVERRIDES), without the "env." prefix
    "reset.reset_dof_pos_random_interval_arm": 0.0,
    "reset.reset_dof_pos_random_interval_fingers": 0.0,
    "reset.reset_dof_vel_random_interval": 0.0,
    "reset.table_reset_z_range": 0.0,
    "domain_randomization.use_obs_delay": False,
    "domain_randomization.use_action_delay": False,
    "domain_randomization.use_object_state_delay_noise": False,
    "domain_randomization.object_state_xyz_noise_std": 0.0,
    "domain_randomization.object_state_rotation_noise_degrees": 0.0,
    "domain_randomization.object_scale_noise_multiplier_range": [1.0, 1.0],
    "domain_randomization.joint_velocity_obs_noise_std": 0.0,
    "domain_randomization.force_scale": 0.0,
    "domain_randomization.torque_scale": 0.0,
}


def quat_apply(q, v):
    """Rotate v (..., 3) by unit quaternions q (..., 4) wxyz."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("p2p_play", "p2p_precise_assembly"), required=True)
    ap.add_argument("--problem", default="bigpeg.tol10mm")
    ap.add_argument("--checkpoint", nargs="+", required=True, help="one or more .pth, scored in turn on one build")
    ap.add_argument("--num-envs", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--min-episode-steps", type=int, default=100)
    ap.add_argument("--play-tolerance", type=float, default=0.01)
    ap.add_argument("--agent", default="")
    ap.add_argument("--rl-device", default="cuda:0")
    ap.add_argument("--set", nargs="*", default=[], help="extra env cfg overrides key=value")
    ap.add_argument("--record-dir", default="", help="record the LAST checkpoint's rollout here")
    ap.add_argument("--out", required=True, help="a JSON line per checkpoint is appended")
    args = ap.parse_args()

    import yaml
    from omegaconf import OmegaConf
    from rl_games.torch_runner import Runner, _load_checkpoint_weights

    from scripts.p2p.train_sapg import P2PRlGamesVecEnv, register_rlgames_env

    here = Path(__file__).resolve().parent
    agent_path = args.agent or str(here / "cfg" / ("PlaySAPG.yaml" if args.task == "p2p_play" else "PreciseAssemblySAPG.yaml"))
    agent = OmegaConf.load(agent_path)
    agent.params.config.num_actors = args.num_envs
    agent.params.config.device = args.rl_device
    agent.params.config.device_name = args.rl_device
    agent.params.config.minibatch_size = args.num_envs
    agent.params.config.central_value_config.minibatch_size = args.num_envs
    agent.params.config.expl_coef_block_size = args.num_envs
    agent.params.seed = args.seed
    player = agent.params.config.get("player", None) or {}
    agent.params.config.player = {**player, "games_num": 10**9, "deterministic": True, "print_stats": False}
    agent_cfg = OmegaConf.to_container(agent, resolve=True)

    over = dict(EVAL_DR_OFF)
    if args.task == "p2p_play":
        over["termination.eval_success_tolerance"] = args.play_tolerance
    else:
        over["precise_assembly.problem"] = args.problem
    for kv in args.set:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)

    import genesis as gs

    gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu, logging_level="warning", performance_mode=True)
    if args.task == "p2p_play":
        from dexsuite.environments.p2p.play import P2PPlayEnv as Env
    else:
        from dexsuite.environments.p2p.precise_assembly import P2PPreciseAssemblyEnv as Env
    t0 = time.time()
    env = Env(num_envs=args.num_envs, cfg=over, seed=args.seed)
    build_s = time.time() - t0
    clip_obs = float(agent_cfg["params"]["env"].get("clip_observations", math.inf))
    clip_act = float(agent_cfg["params"]["env"].get("clip_actions", math.inf))
    wrapped = P2PRlGamesVecEnv(env, args.rl_device, clip_obs, clip_act)
    register_rlgames_env(wrapped)
    runner = Runner()
    runner.load(agent_cfg)
    runner.reset()
    player = runner.create_player()
    player.has_batch_dimension = True
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for i_ck, ck in enumerate(args.checkpoint):
        record_dir = args.record_dir if (args.record_dir and i_ck == len(args.checkpoint) - 1) else ""
        res = score(args, env, wrapped, player, ck, record_dir, build_s if i_ck == 0 else 0.0)
        print("EVAL_RESULT " + json.dumps(res), flush=True)
        with open(args.out, "a") as fh:
            fh.write(json.dumps(res) + "\n")
    sys.stdout.flush()
    os._exit(0)


def score(args, env, wrapped, player, ckpt, record_dir, build_s) -> dict:
    """One checkpoint, their rule, from the same seeded starts as every other checkpoint of this process."""
    import genesis as gs
    from rl_games.torch_runner import _load_checkpoint_weights

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    player.set_weights(_load_checkpoint_weights(player, ckpt))
    player.reset()
    obs = player.env_reset(wrapped)

    n, dev = args.num_envs, env.device
    done_once = torch.zeros(n, dtype=torch.bool, device=dev)
    first_len = torch.zeros(n, dtype=torch.long, device=dev)
    first_full = torch.zeros(n, dtype=torch.bool, device=dev)
    first_ratio = torch.zeros(n, dtype=torch.float, device=dev)
    first_succ = torch.zeros(n, dtype=torch.long, device=dev)
    depth = torch.full((n,), -1e9, device=dev)  # seated depth, m (task 1)
    is_pa = args.task == "p2p_precise_assembly"
    is_peg = is_pa and args.problem.startswith("bigpeg")
    REC_K = min(8, n) if record_dir else 0  # record the first 8 envs; keep the first valid success (else env 0)
    if REC_K:
        f = env.robot
        rec_ents = [e for e in env.solver.entities if e is f.arm or e is f.hand or (f.arm.idx < e.idx < f.hand.idx)]
        g_rec = env._g[:REC_K].cpu()
        rec = {"body_pos": [], "body_quat": [], "obj_pos": [], "obj_quat": []}
    if is_peg:
        half = torch.tensor(env.problem.object_bbox, device=dev, dtype=torch.float32) / 2
        corners = torch.tensor([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], device=dev,
                               dtype=torch.float32) * half
        rim_h = max(b.pos[2] + b.size[2] / 2 for b in env.problem.fixture_boxes)  # the walls' top above the root
    step = 0
    t1 = time.time()

    def snap():
        rec["body_pos"].append(np.concatenate([e.get_links_pos()[g_rec].cpu().numpy() for e in rec_ents], 1))
        rec["body_quat"].append(np.concatenate([e.get_links_quat()[g_rec].cpu().numpy() for e in rec_ents], 1))
        rec["obj_pos"].append(env.obj_pos[:REC_K].cpu().numpy().copy())
        rec["obj_quat"].append(env.obj_rot[:REC_K].cpu().numpy().copy())

    if REC_K:
        snap()
    rec_len = torch.zeros(REC_K, dtype=torch.long)
    while step < args.steps and not bool(done_once.all()):
        action = player.get_action(obs, is_deterministic=True)
        obs, _rew, dones, _infos = player.env_step(wrapped, action)
        dones = dones.reshape(-1).to(dev).bool()
        if is_peg:
            ok = ~done_once & ~dones  # this step's pose still belongs to the first episode
            pos2, quat2 = env.obj_pos, env.obj_rot
            fx = env.hole_pos  # the fixture's root on the table top
            bottom = (quat_apply(quat2.unsqueeze(1).expand(-1, 8, -1), corners.unsqueeze(0).expand(n, -1, -1))
                      + pos2.unsqueeze(1))[..., 2].min(1).values
            near = torch.linalg.norm(pos2[:, :2] - fx[:, :2], dim=-1) <= 0.025
            d = torch.where(ok & near, fx[:, 2] + rim_h - bottom, torch.full_like(bottom, -1e9))
            depth = torch.maximum(depth, d)
        if REC_K and not bool(done_once[:REC_K].all()):
            snap()
            live = (~done_once[:REC_K] & ~dones[:REC_K]).cpu()
            rec_len[live] = len(rec["obj_pos"])
        newly = dones & ~done_once
        ids = torch.nonzero(newly, as_tuple=False).reshape(-1)
        if ids.numel():
            succ = env._prev_episode_successes[ids]
            first_len[ids] = step + 1
            first_succ[ids] = succ
            if is_pa:
                maxg = env.prev_episode_env_max_goals[ids].clamp_min(1)
                first_full[ids] = succ >= env.prev_episode_env_max_goals[ids]
                first_ratio[ids] = (succ.float() / maxg.float()).clamp(0.0, 1.0)
            else:
                first_full[ids] = succ >= 1
            done_once[ids] = True
        step += 1
    rollout_s = time.time() - t1
    valid = done_once & (first_len >= args.min_episode_steps)
    nv, n_done = int(valid.sum()), int(done_once.sum())
    res = {
        "task": args.task, "problem": args.problem if is_pa else "blocks", "checkpoint": ckpt, "ckpt_mtime": os.path.getmtime(ckpt),
        "seed": args.seed, "num_envs": n, "n_first_episodes": nv, "n_unstable_init": n_done - nv,
        "n_unfinished": n - n_done, "steps": step, "build_s": round(build_s, 1), "rollout_s": round(rollout_s, 1),
        "sim": f"genesis {gs.__version__}", "host": os.uname().nodename,
    }
    if is_pa:
        res["success_rate"] = float(first_full[valid].float().mean()) if nv else 0.0
        res["mean_goal_ratio"] = float(first_ratio[valid].mean()) if nv else 0.0
        if is_peg:
            ds = depth[valid & first_full] * 1000
            ds = ds[ds > -1e5]
            res["seated_depth_mm_successes"] = ({"mean": round(float(ds.mean()), 1), "min": round(float(ds.min()), 1),
                                                 "max": round(float(ds.max()), 1), "n": int(ds.numel())} if ds.numel() else None)
    else:
        g = first_succ[valid].float()
        res["first_goal_success"] = float(first_full[valid].float().mean()) if nv else 0.0
        res["goals_per_episode"] = ({"mean": round(float(g.mean()), 2), "median": float(g.median()), "max": int(g.max())}
                                    if nv else None)
        res["tolerance_m"] = args.play_tolerance
    if REC_K:
        okk = (valid[:REC_K] & first_full[:REC_K]).cpu()
        k = int(torch.nonzero(okk)[0]) if bool(okk.any()) else 0
        res["record"] = write_record(env, rec, rec_ents, k, int(rec_len[k]), record_dir, is_pa)
        res["record"]["env"] = k
        res["record"]["first_episode_success"] = bool(first_full[k])
    res["sim_error_counts"] = dict(getattr(env, "sim_error_counts", {}) or {})
    return res


def write_record(env, rec, rec_ents, k, length, out_dir, is_pa) -> dict:
    """Env k's first episode in their render format (lane D's D8): plan.json, rollout_0.npz (body poses of every
    robot link, the object's pose) and a URDF of the meshes Genesis draws, for their blender_render_rollout.py."""
    from dexsuite.environments.p2p.play import TABLE_SIZE
    from scripts.p2p.replay_close_lift import export_robot_urdf

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    length = max(length, 1)
    names, urdf = export_robot_urdf(rec_ents, out / "robot")
    bp = np.stack(rec["body_pos"])[:length, k]
    bq = np.stack(rec["body_quat"])[:length, k]
    op = np.stack(rec["obj_pos"])[:length, k]
    oq = np.stack(rec["obj_quat"])[:length, k]
    np.savez_compressed(out / "rollout_0.npz", body_names=np.array(names), body_pos=bp, body_quat=bq,
                        object_pos=op, object_quat=oq)

    def tf(pos):
        m = np.eye(4)
        m[:3, 3] = pos
        return m.tolist()

    if is_pa:
        visuals = [{"box": list(b.size), "tf": tf(b.pos)} for b in env.problem.object_boxes]
        base = [{"box": list(b.size), "tf": tf(b.pos)} for b in env.problem.fixture_boxes]
        hole = env.hole_pos[k].cpu().numpy().tolist()
        name = env.problem.name
    else:
        visuals = [{"box": [float(v) for v in env.pool.sizes[k % len(env.pool)]], "tf": tf((0, 0, 0))}]
        base, name = [], "play_blocks"
        hole = [float(env.cfg.reset.table_reset_xy[0]), float(env.cfg.reset.table_reset_xy[1]),
                float(env._table_z_per_env[k] + TABLE_SIZE[2] / 2)]
    top = float(env._table_z_per_env[k] + TABLE_SIZE[2] / 2)
    plan = {
        "robot": "franka_leap (DexSuite port, Genesis)", "fps": 60, "hold_end_s": 1.0,
        "stages": [{"problem": name, "visuals": visuals}], "base_meshes": base, "hole_pos": hole,
        "table_xy": [float(v) for v in env.cfg.reset.table_reset_xy], "table_top": top,
        "table_size": [TABLE_SIZE[0], TABLE_SIZE[1]], "robot_urdf": urdf,
        "camera": {"eye": [0.55, -0.70, 0.40], "lookat": [0.0, 0.12, 0.12], "orbit_deg": 20.0}, "record_only": True,
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    return {"dir": str(out), "frames": int(length)}


if __name__ == "__main__":
    main()
