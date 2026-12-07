"""Lane G, G3: a Play checkpoint (Isaac's or Genesis') run in the Genesis port, lifting and holding counted.

  python -m scripts.p2p.g.transfer_eval --checkpoint <pth> [...] --palm-frame link7|port --num-envs 640 --seed 42
      --out <jsonl> [--tolerance 0.02] [--stochastic] [--dr-on] [--set key=value ...]

Their eval rule (eval_policy.py, theirs): each env's FIRST episode is one trial, deterministic, DR and observation noise
off; episodes under 100 steps dropped as unstable starts. Counted per first episode (Play's own trackers): lifted (the
env's lifted flag: the block 10 cm above its drop height, i.e. the lift bonus), the steps it stayed lifted, how the
episode ended (fall: block under 0.10 m; timeout; hand_far; max goals), falls after a lift, goals reached.

--palm-frame link7: the policy sees the palm as Isaac's env gives it (their palm body panda_link7, its quaternion, and
their palm_center_offset (0.02263, 0.00453, 0.162) in that frame), for Isaac checkpoints. The port's own frame (the LEAP
palm link, PALM_CENTER_OFFSET) is "port", for Genesis checkpoints. The palm centre from both is compared at every step
(it must agree for the transfer to be fair) and reported.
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

ISAAC_PALM_CENTER_IN_LINK7 = (0.02263, 0.00453, 0.16200)  # their robots.FRANKA_LEAP.palm_center_offset


def _patch_palm_frame(env_cls):
    """Make the env's palm the Isaac one: body = Genesis' arm link7, offset = theirs."""
    from dexsuite.environments.p2p._math import quat_apply, quat_mul

    orig_refresh = env_cls._refresh

    def _refresh(self):
        orig_refresh(self)
        r = self.robot
        if not hasattr(self, "_link7_local"):
            self._link7_local = [l.name for l in r.arm.links].index("link7")
            self._palm_center_isaac = torch.tensor(ISAAC_PALM_CENTER_IN_LINK7, device=self.device)
            self._palm_center_port = self._palm_center_offset.clone()
            self.palm_centre_gap_mm = 0.0
        g = self._g
        p7 = r.arm.get_links_pos(links_idx_local=[self._link7_local])[g][:, 0]
        q7 = r.arm.get_links_quat(links_idx_local=[self._link7_local])[g][:, 0]
        v7 = r.arm.get_links_vel(links_idx_local=[self._link7_local])[g][:, 0]
        a7 = r.arm.get_links_ang(links_idx_local=[self._link7_local])[g][:, 0]
        port_c = self.palm_pos_w + quat_apply(self.palm_rot_w, self._palm_center_port.expand(self.num_envs, 3))
        isaac_c = p7 + quat_apply(q7, self._palm_center_isaac.expand(self.num_envs, 3))
        gap = float(torch.linalg.norm(port_c - isaac_c, dim=-1).max()) * 1000.0
        self.palm_centre_gap_mm = max(self.palm_centre_gap_mm, gap)
        # the LEAP palm link's rotation in link7's frame (constant if rigid): q_rel = conj(q7) * q_palm
        q7c = q7 * torch.tensor([1.0, -1.0, -1.0, -1.0], device=q7.device)
        q_rel = quat_mul(q7c, self.palm_rot_w)
        q_rel = q_rel * torch.sign(q_rel[:, :1] + 1e-12)
        if not hasattr(self, "palm_in_link7_quat"):
            self.palm_in_link7_quat = q_rel[0].clone()
            self.palm_in_link7_dev = 0.0
        self.palm_in_link7_dev = max(self.palm_in_link7_dev, float((q_rel - self.palm_in_link7_quat).abs().max()))
        self.palm_pos_w, self.palm_rot_w = p7, q7
        self.palm_vel_w = torch.cat((v7, a7), dim=-1)
        self._palm_center_offset = self._palm_center_isaac

    env_cls._refresh = _refresh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", nargs="+", required=True)
    ap.add_argument("--palm-frame", choices=("link7", "port"), required=True)
    ap.add_argument("--num-envs", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--min-episode-steps", type=int, default=100)
    ap.add_argument("--tolerance", type=float, default=0.01, help="the eval's success tolerance (m)")
    ap.add_argument("--stochastic", action="store_true", help="sample actions (training-like) instead of the mean")
    ap.add_argument("--dr-on", action="store_true", help="keep the training DR and noise (training-like)")
    ap.add_argument("--rl-device", default="cuda:0")
    ap.add_argument("--set", nargs="*", default=[], help="env cfg overrides key=value (YAML values)")
    ap.add_argument("--label", default="")
    ap.add_argument("--record", type=int, default=0, help="record the first K envs' first episodes (poses, for clips)")
    ap.add_argument("--record-out", default="", help="npz path for --record")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import yaml
    from omegaconf import OmegaConf
    from rl_games.torch_runner import Runner, _load_checkpoint_weights

    from scripts.p2p.eval_policy import EVAL_DR_OFF
    from scripts.p2p.train_sapg import P2PRlGamesVecEnv, register_rlgames_env

    here = Path(__file__).resolve().parents[1]
    agent = OmegaConf.load(str(here / "cfg" / "PlaySAPG.yaml"))
    agent.params.config.num_actors = args.num_envs
    agent.params.config.device = args.rl_device
    agent.params.config.device_name = args.rl_device
    agent.params.config.minibatch_size = args.num_envs
    agent.params.config.central_value_config.minibatch_size = args.num_envs
    agent.params.config.expl_coef_block_size = args.num_envs
    agent.params.seed = args.seed
    player_cfg = agent.params.config.get("player", None) or {}
    agent.params.config.player = {**player_cfg, "games_num": 10**9, "deterministic": not args.stochastic,
                                  "print_stats": False}
    agent_cfg = OmegaConf.to_container(agent, resolve=True)

    over = {} if args.dr_on else dict(EVAL_DR_OFF)
    over["termination.eval_success_tolerance"] = args.tolerance
    for kv in args.set:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)

    import genesis as gs

    gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu, logging_level="warning", performance_mode=True)
    from dexsuite.environments.p2p.play import P2PPlayEnv as Env

    if args.palm_frame == "link7":
        _patch_palm_frame(Env)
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
    for ck in args.checkpoint:
        res = score(args, env, wrapped, player, ck, _load_checkpoint_weights)
        res.update({"build_s": round(build_s, 1), "label": args.label, "palm_frame": args.palm_frame,
                    "overrides": {k: v for k, v in over.items() if k not in EVAL_DR_OFF}, "dr_off": not args.dr_on,
                    "deterministic": not args.stochastic, "sim": f"genesis {gs.__version__}", "host": os.uname().nodename})
        if args.palm_frame == "link7":
            res["palm_centre_gap_mm_max"] = round(env.palm_centre_gap_mm, 3)
            res["palm_in_link7_quat_wxyz"] = [round(float(x), 6) for x in env.palm_in_link7_quat]
            res["palm_in_link7_quat_maxdev"] = round(env.palm_in_link7_dev, 6)
        print("G3_RESULT " + json.dumps(res), flush=True)
        with open(args.out, "a") as fh:
            fh.write(json.dumps(res) + "\n")
    sys.stdout.flush()
    os._exit(0)


def score(args, env, wrapped, player, ckpt, load_weights) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    player.set_weights(load_weights(player, ckpt))
    player.reset()
    obs = player.env_reset(wrapped)
    n, dev = args.num_envs, env.device
    done_once = torch.zeros(n, dtype=torch.bool, device=dev)
    first_len = torch.zeros(n, dtype=torch.long, device=dev)
    goals = torch.zeros(n, dtype=torch.long, device=dev)
    lifted_ever = torch.zeros(n, dtype=torch.bool, device=dev)
    lifted_steps = torch.zeros(n, dtype=torch.long, device=dev)
    first_lift_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    reason = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in ("fall", "timeout", "hand_far", "max_successes")}
    K = min(args.record, n)
    rec = [[] for _ in range(K)]

    def snap(live_mask):
        if not K:
            return
        q, op, oq = env.joint_pos_raw[:K].cpu().numpy(), env.obj_pos[:K].cpu().numpy(), env.obj_rot[:K].cpu().numpy()
        gp, gq, lf = env.goal_pos[:K].cpu().numpy(), env.goal_rot[:K].cpu().numpy(), env._lifted_object[:K].cpu().numpy()
        for k in range(K):
            if bool(live_mask[k]):
                rec[k].append(np.concatenate([q[k], op[k], oq[k], gp[k], gq[k], [float(lf[k])]]))

    snap(torch.ones(n, dtype=torch.bool))
    step = 0
    t1 = time.time()
    while step < args.steps and not bool(done_once.all()):
        action = player.get_action(obs, is_deterministic=not args.stochastic)
        obs, _rew, dones, _infos = player.env_step(wrapped, action)
        dones = dones.reshape(-1).to(dev).bool()
        live = ~done_once
        snap((live & ~dones).cpu())
        # this step's lifted flag and reasons belong to the first episode (reasons are set before the reset)
        now_lifted = live & ~dones & env._lifted_object
        newly_lifted = now_lifted & ~lifted_ever
        first_lift_step[newly_lifted] = step
        lifted_ever |= now_lifted
        lifted_steps += now_lifted.long()
        newly = dones & live
        ids = torch.nonzero(newly, as_tuple=False).reshape(-1)
        if ids.numel():
            goals[ids] = env._prev_episode_successes[ids].long()
            first_len[ids] = step + 1
            for k in reason:
                reason[k][ids] = env._termination_reasons[k][ids]
            done_once[ids] = True
        step += 1
    unfinished = ~done_once
    goals[unfinished] = env._successes[unfinished].long()
    first_len[unfinished] = step
    valid = first_len >= args.min_episode_steps
    v = valid
    nv = int(v.sum())

    def frac(m):
        return round(float(m[v].float().mean()), 4) if nv else None

    ls = lifted_steps[v & lifted_ever].float()
    res = {
        "checkpoint": ckpt, "num_envs": n, "seed": args.seed, "tolerance_m": args.tolerance, "steps": step,
        "rollout_s": round(time.time() - t1, 1), "n_valid": nv, "n_short": int((~valid).sum()),
        "n_unfinished": int(unfinished.sum()),
        "lift_rate": frac(lifted_ever),
        "fall_rate": frac(reason["fall"]),
        "fall_after_lift_rate": frac(reason["fall"] & lifted_ever),
        "fall_given_lift": round(float((reason["fall"] & lifted_ever)[v].sum() / max(1, int((lifted_ever & v).sum()))), 4),
        "timeout_rate": frac(reason["timeout"] | unfinished),
        "hand_far_rate": frac(reason["hand_far"]),
        "lifted_steps_median_when_lifted": float(ls.median()) if ls.numel() else None,
        "first_lift_step_median": float(first_lift_step[v & lifted_ever].float().median()) if bool((v & lifted_ever).any()) else None,
        "first_goal_success": frac(goals >= 1),
        "goals_mean": round(float(goals[v].float().mean()), 3) if nv else None,
        "episode_len_median": float(first_len[v].float().median()) if nv else None,
        "sim_error_counts": dict(getattr(env, "sim_error_counts", {}) or {}),
    }
    if K:
        why = np.array([("fall" if reason["fall"][k] else "hand_far" if reason["hand_far"][k] else "timeout")
                        for k in range(K)])
        np.savez(args.record_out, frames=np.array([np.array(r) for r in rec], dtype=object), reason=why,
                 lifted=lifted_ever[:K].cpu().numpy(), scale=env._object_scale_per_env[:K].cpu().numpy(),
                 size=env._object_size_per_env[:K].cpu().numpy(), sim=np.array(f"genesis"), checkpoint=np.array(str(ckpt)),
                 layout=np.array("q23 obj_pos3 obj_quat4(wxyz) goal_pos3 goal_quat4(wxyz) lifted1"))
        res["record_out"] = args.record_out
    return res


if __name__ == "__main__":
    main()
