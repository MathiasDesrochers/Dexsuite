"""Lane G, G3 (Isaac side): a Franka + LEAP Play checkpoint in their Isaac env, lifting and holding counted exactly as
scripts/p2p/g/transfer_eval.py counts them in Genesis (same first-episode rule, same counts, same overrides).

Runs against a read-only checkout of p2p/train-isaac (play2perfect fork) with lane T's Isaac helper and lane TI's
Franka + LEAP task names (ti/_fl.py; the hand's URDF from $TI_ROBOT_URDF, default the task's, variant A):

  WT=<play2perfect checkout> run_py <this file> --checkpoint <pth> --num-envs 640 --seed 42 --tolerance 0.02 --out <jsonl>

Overrides: their eval's DR off (EVAL_DR_OFF_OVERRIDES), object_set blocks, the eval tolerance; nothing else (the training's
force_consecutive_near_goal_steps False, as the Genesis side). Deterministic policy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

WT = Path(os.environ["WT"]).resolve()
for p in (WT, WT / "p2p_tools" / "tasks", WT / "ti"):
    sys.path.insert(0, str(p))
import _fl  # noqa: E402,F401  (Franka + LEAP task names; TI_ROBOT_URDF)
import _isaac  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", nargs="+", required=True)
    ap.add_argument("--palm-quat-rel", default="", help="w,x,y,z: feed the policy palm_rot = q_link7 * q_rel (the LEAP "
                    "palm link's frame, as the Genesis port gives it), for Genesis checkpoints")
    ap.add_argument("--num-envs", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--min-episode-steps", type=int, default=100)
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--label", default="")
    ap.add_argument("--record", type=int, default=0, help="record the first K envs' first episodes (poses, for clips)")
    ap.add_argument("--record-out", default="", help="npz path for --record")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    app = _isaac.boot(cameras=False)
    import torch

    torch.manual_seed(args.seed)
    overrides = {"env.assets.object_set": "blocks", "env.termination.eval_success_tolerance": args.tolerance}
    cfg = _isaac.load_cfg(_isaac.PLAY_TASK, args.num_envs, overrides, eval_dr_off=True, seed=args.seed)
    t0 = time.time()
    env = _isaac.make_env(_isaac.PLAY_TASK, cfg, render=False)
    build_s = time.time() - t0
    player, wrapped = _isaac.make_player(_isaac.PLAY_TASK, env, args.checkpoint[0], args.num_envs)
    from rl_games.torch_runner import _load_checkpoint_weights

    if args.palm_quat_rel:
        q_rel = torch.tensor([float(x) for x in args.palm_quat_rel.split(",")], device=env.device)
        sizes = {"joint_pos": 23, "joint_vel": 23, "prev_action_targets": 23, "palm_pos": 3, "palm_rot": 4, "palm_vel": 6,
                 "object_rot": 4, "object_vel": 6, "fingertip_pos_rel_palm": 12, "keypoints_rel_palm": 12,
                 "keypoints_rel_goal": 12, "object_scales": 3, "closest_keypoint_max_dist": 1, "closest_fingertip_dist": 4,
                 "lifted_object": 1, "progress": 1, "successes": 1, "reward": 1}

        def slot(fields):
            i = 0
            for f in fields:
                if f == "palm_rot":
                    return i
                i += sizes[f]
            return None

        sl = {"policy": slot(env.cfg.obs.obs_list), "critic": slot(env.cfg.obs.state_list)}
        orig_obs = env._get_observations

        def _mul(a, b):
            w1, x1, y1, z1 = a.unbind(-1)
            w2, x2, y2, z2 = b.unbind(-1)
            return torch.stack((w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2), -1)

        def _get_observations():
            out = orig_obs()
            for k, i in sl.items():
                if i is None or k not in out:
                    continue
                xyzw = out[k][:, i:i + 4]
                q = _mul(xyzw[:, [3, 0, 1, 2]], q_rel.expand(xyzw.shape[0], 4))
                out[k][:, i:i + 4] = q[:, [1, 2, 3, 0]]
            return out

        env._get_observations = _get_observations

    for ck in args.checkpoint:
        torch.manual_seed(args.seed)
        player.set_weights(_load_checkpoint_weights(player, str(ck)))
        player.reset()
        obs = player.env_reset(wrapped)
        res = score(args, env, player, wrapped, obs, ck, build_s)
        print("G3_RESULT " + json.dumps(res), flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "a") as fh:
            fh.write(json.dumps(res) + "\n")
    env.close()
    app.close()
    return 0


def score(args, env, player, wrapped, obs, ck, build_s) -> dict:
    import torch

    n, dev = env.num_envs, env.device
    done_once = torch.zeros(n, dtype=torch.bool, device=dev)
    first_len = torch.zeros(n, dtype=torch.long, device=dev)
    goals = torch.zeros(n, dtype=torch.long, device=dev)
    lifted_ever = torch.zeros(n, dtype=torch.bool, device=dev)
    lifted_steps = torch.zeros(n, dtype=torch.long, device=dev)
    first_lift_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    reason = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in ("fall", "timeout", "hand_far", "max_successes")}
    import numpy as np

    K = min(args.record, n)
    rec = [[] for _ in range(K)]
    org = env.scene.env_origins

    def snap(live_mask):
        if not K:
            return
        q = env.robot.data.joint_pos[:K][:, env._perm_lab_to_canon].cpu().numpy()
        op = (env.object.data.root_pos_w - org)[:K].cpu().numpy()
        oq = env.object.data.root_quat_w[:K].cpu().numpy()
        gp = (env.goal_viz.data.root_pos_w - org)[:K].cpu().numpy()
        gq = env.goal_viz.data.root_quat_w[:K].cpu().numpy()
        lf = env._lifted_object[:K].cpu().numpy()
        for k in range(K):
            if bool(live_mask[k]):
                rec[k].append(np.concatenate([q[k], op[k], oq[k], gp[k], gq[k], [float(lf[k])]]))

    snap(torch.ones(n, dtype=torch.bool))
    step = 0
    t1 = time.time()
    while step < args.steps and not bool(done_once.all()):
        action = player.get_action(obs, is_deterministic=True)
        obs, _r, dones, _i = player.env_step(wrapped, action)
        dones = dones.reshape(-1).to(dev).bool()
        live = ~done_once
        snap((live & ~dones).cpu())
        now_lifted = live & ~dones & env._lifted_object
        first_lift_step[now_lifted & ~lifted_ever] = step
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
    v = first_len >= args.min_episode_steps
    nv = int(v.sum())

    def frac(m):
        return round(float(m[v].float().mean()), 4) if nv else None

    ls = lifted_steps[v & lifted_ever].float()
    res = {
        "checkpoint": str(ck), "num_envs": n, "seed": args.seed, "tolerance_m": args.tolerance, "steps": step,
        "rollout_s": round(time.time() - t1, 1), "build_s": round(build_s, 1), "n_valid": nv,
        "n_short": int((~v).sum()), "n_unfinished": int(unfinished.sum()),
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
        "label": args.label, "palm_quat_rel": args.palm_quat_rel, "sim": "isaac", "robot_urdf": os.environ.get("TI_ROBOT_URDF", "(task default)"),
        "host": os.uname().nodename,
    }
    if K:
        why = np.array([("fall" if reason["fall"][k] else "hand_far" if reason["hand_far"][k] else "timeout")
                        for k in range(K)])
        np.savez(args.record_out, frames=np.array([np.array(r) for r in rec], dtype=object), reason=why,
                 lifted=lifted_ever[:K].cpu().numpy(), scale=env._object_scale_per_env[:K].cpu().numpy(),
                 sim=np.array("isaac"), checkpoint=np.array(str(ck)),
                 layout=np.array("q23 obj_pos3 obj_quat4(wxyz) goal_pos3 goal_quat4(wxyz) lifted1"))
        res["record_out"] = args.record_out
    return res


if __name__ == "__main__":
    raise SystemExit(main())
