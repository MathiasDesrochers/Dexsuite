"""Lane G, G2: the reward terms on identical states, Genesis' port against Isaac's own functions.

One episode of the Genesis Play env (variant A, the eval's DR off) with small random actions; from step 60 the block is
carried kinematically (the env's _hold_object_pose hook): up 25 cm, then to its goal, then held there, so every term
(fingertip delta, lifting, lift bonus, keypoint, both penalties, the goal bonus and goal hits) fires. At every step the
state Genesis' reward saw (object, goal, fingertip bodies, joint velocities, the trackers before the step) goes through
their isaacsimenvs/tasks/play/utils obs_utils.compute_intermediate_values + reward_utils.compute_rewards (p2p/train-isaac,
loaded without Kit: isaaclab.utils.math stubbed with Isaac Lab's quat_apply), with the goal-hit tracker reset their
compute_terminations does in between. Two passes: fingertip_distance_from_pad False (the port's setting, TD's runs) and
True (their PlayFrankaLeap.yaml). Prints the max |difference| per term.

  python -m scripts.p2p.g.g2_reward_terms --isaac-src <dir with robots.py and utils/> [--num-envs 16] [--out json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import torch

TERMS = ("fingertip_delta_rew", "lifting_rew", "lift_bonus_rew", "keypoint_rew", "kuka_actions_penalty",
         "hand_actions_penalty", "bonus_rew", "total_reward")


def _stub_isaaclab():
    def quat_apply(quat, vec):  # Isaac Lab 2.x isaaclab.utils.math.quat_apply (wxyz)
        shape = vec.shape
        quat = quat.reshape(-1, 4)
        vec = vec.reshape(-1, 3)
        xyz = quat[:, 1:]
        t = xyz.cross(vec, dim=-1) * 2
        return (vec + quat[:, 0:1] * t + xyz.cross(t, dim=-1)).view(shape)

    def _na(*a, **k):
        raise NotImplementedError("not used by the reward path")

    m = types.ModuleType("isaaclab.utils.math")
    m.quat_apply, m.convert_quat, m.quat_from_angle_axis, m.quat_mul = quat_apply, _na, _na, _na
    for name in ("isaaclab", "isaaclab.utils"):
        pkg = types.ModuleType(name)
        pkg.__path__ = []
        sys.modules[name] = pkg
    sys.modules["isaaclab.utils.math"] = m


def _load_isaac(src: Path):
    _stub_isaaclab()
    for name, path in (("isaacsimenvs", None), ("isaacsimenvs.tasks", None), ("isaacsimenvs.tasks.play", src),
                       ("isaacsimenvs.tasks.play.utils", src / "utils")):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)] if path else []
        sys.modules[name] = pkg

    def load(name, f):
        spec = importlib.util.spec_from_file_location(name, f)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    robots = load("isaacsimenvs.tasks.play.robots", src / "robots.py")
    obs = load("isaacsimenvs.tasks.play.utils.obs_utils", src / "utils" / "obs_utils.py")
    rew = load("isaacsimenvs.tasks.play.utils.reward_utils", src / "utils" / "reward_utils.py")
    return obs, rew, robots


def _ns(**k):
    return types.SimpleNamespace(**k)


def run(args, pad: bool, obs_u, rew_u, robots):
    from dexsuite.environments.p2p.play import P2PPlayEnv
    from scripts.p2p.eval_policy import EVAL_DR_OFF

    over = dict(EVAL_DR_OFF)
    over["reward.fingertip_distance_from_pad"] = pad
    torch.manual_seed(0)
    env = P2PPlayEnv(num_envs=args.num_envs, cfg=over, seed=0)
    dev, n = env.device, env.num_envs
    env.reset()
    isaac_offsets = torch.tensor(robots.FRANKA_LEAP.fingertip_offsets, device=dev, dtype=torch.float32)
    offsets = isaac_offsets if args.isaac_offsets else env._pad_offsets.clone()
    maxdiff = {t: 0.0 for t in TERMS}
    maxabs = {t: 0.0 for t in TERMS}
    fired = {t: 0 for t in TERMS}
    goal_hits = resets = 0
    first = None
    lift = torch.tensor([0.0, 0.0, 0.25], device=dev)
    for t in range(args.steps):
        pre = {k: getattr(env, k).clone() for k in ("_closest_keypoint_max_dist", "_closest_fingertip_dist",
                                                    "_near_goal_steps", "_lifted_object", "_object_init_z")}
        if t == 60:
            first = (env.obj_pos.clone(), env.obj_rot.clone())
        if t >= 60:
            p0, q0 = first
            s = t - 60
            if s <= 40:
                pos, quat = p0 + lift * (s / 40.0), q0
            else:
                a = min(1.0, (s - 40) / 60.0)
                pos = (1 - a) * (p0 + lift) + a * env.goal_pos
                quat = env.goal_rot.clone() if a >= 1.0 else q0
            env._hold_object_pose = (pos, quat)
            env._write_object_pose(torch.arange(n, device=dev), pos, quat)
        env.step((torch.rand(n, env.num_actions, device=dev) * 2 - 1) * 0.3)
        g_terms = {k: v.clone() for k, v in env._reward_terms.items()}
        st = env._last_inputs
        resets += int(st["reset"].sum())
        stub = _ns(
            cfg=env.cfg, num_envs=n, device=dev,
            scene=_ns(env_origins=torch.zeros(n, 3, device=dev)),
            object=_ns(data=_ns(root_pos_w=st["obj_pos"], root_quat_w=st["obj_rot"])),
            goal_viz=_ns(data=_ns(root_pos_w=st["goal_pos"], root_quat_w=st["goal_rot"])),
            robot=_ns(data=_ns(body_state_w=torch.cat((st["ft_pos"], st["ft_rot"]), -1), joint_vel=st["joint_vel"])),
            _fingertip_body_ids=list(range(4)), _fingertip_offsets=offsets,
            _keypoint_offsets_fixed=env._keypoint_offsets_fixed, _keypoint_offsets=env._keypoint_offsets,
            _closest_keypoint_max_dist=pre["_closest_keypoint_max_dist"], _closest_fingertip_dist=pre["_closest_fingertip_dist"],
            _near_goal_steps=pre["_near_goal_steps"], _lifted_object=pre["_lifted_object"], _object_init_z=pre["_object_init_z"],
            _current_success_tolerance=st["tol"], _arm_joint_ids=list(range(7)), _hand_joint_ids=list(range(7, 23)),
        )
        obs_u.compute_intermediate_values(stub)
        succ = stub._is_success
        if bool(succ.any()):  # their compute_terminations -> reset_goal_trackers -> _clear_goal_trackers
            ids = succ.nonzero().squeeze(-1)
            stub._closest_keypoint_max_dist[ids] = -1.0
            stub._closest_fingertip_dist[ids] = -1.0
            stub._near_goal_steps[ids] = 0
            goal_hits += int(succ.sum())
        rew_u.compute_rewards(stub)
        for k in TERMS:
            a, b = g_terms[k], stub._reward_terms[k]
            maxdiff[k] = max(maxdiff[k], float((a - b).abs().max()))
            maxabs[k] = max(maxabs[k], float(a.abs().max()))
            fired[k] += int((a.abs() > 1e-9).sum())
    env.close()
    return {"fingertip_distance_from_pad": pad, "isaac_pad_offsets": bool(args.isaac_offsets), "steps": args.steps,
            "num_envs": n, "goal_hits": goal_hits, "env_resets": resets, "max_abs_diff": maxdiff,
            "max_abs_value": maxabs, "env_steps_nonzero": fired}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isaac-src", required=True)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--isaac-offsets", action="store_true", help="their pad offsets (else the port's) in the Isaac path")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    obs_u, rew_u, robots = _load_isaac(Path(args.isaac_src))

    from dexsuite.environments.p2p import play as play_mod

    orig, orig_reset = play_mod.P2PPlayEnv._compute_intermediate_values, play_mod.P2PPlayEnv._reset_idx

    def wrapped(self):  # the exact inputs Genesis' intermediate values (and so its reward) used this step
        self._last_inputs = {
            "obj_pos": self.obj_pos.clone(), "obj_rot": self.obj_rot.clone(), "goal_pos": self.goal_pos.clone(),
            "goal_rot": self.goal_rot.clone(), "ft_pos": self.ft_body_pos_w.clone(), "ft_rot": self.ft_body_rot_w.clone(),
            "joint_vel": self.joint_vel_raw.clone(), "tol": self._current_success_tolerance,
            "reset": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
        }
        return orig(self)

    def wrapped_reset(self, env_ids):
        if hasattr(self, "_last_inputs"):
            self._last_inputs["reset"][env_ids] = True
        return orig_reset(self, env_ids)

    play_mod.P2PPlayEnv._compute_intermediate_values = wrapped
    play_mod.P2PPlayEnv._reset_idx = wrapped_reset
    res = [run(args, pad, obs_u, rew_u, robots) for pad in (False, True)]
    for r in res:
        print("G2 " + json.dumps(r), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
