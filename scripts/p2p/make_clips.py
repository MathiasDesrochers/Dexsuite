"""Lane D, D8: clips of the ported envs through Genesis' camera (one env, 30 fps, 640x480).

Usage: python -m scripts.p2p.make_clips <which> <out.mp4> [--seconds S] [--seed N]
  which = play        : Play, a random policy (uniform actions, through their action pipeline), the goal
                        drawn as a green ghost of the block; the camera is their PlayEnvCfg.viewer.
          pa:<problem> : PreciseAssembly, the scripted placement of D6: the object held at the pre-insert
                        goal (green ghost) for 0.5 s, then released into the fixture.
          pa_up:<problem>: the same released step up (flip block: the failing case).
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch


def _frame(env):
    rgb = env.render()
    return np.asarray(rgb.cpu() if torch.is_tensor(rgb) else rgb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import genesis as gs
    import imageio

    gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu, logging_level="warning")
    torch.manual_seed(args.seed)
    frames = []
    if args.which == "play":
        from dexsuite.environments.p2p.play import P2PPlayEnv

        env = P2PPlayEnv(num_envs=1, cfg={"render.enabled": True}, seed=args.seed)
        env.reset()
        for k in range(int(args.seconds * 60)):
            a = torch.rand(1, env.num_actions, device=env.device) * 2 - 1
            env.step(a)
            if k % 2 == 0:
                frames.append(_frame(env))
    else:
        from dexsuite.environments.p2p._math import quat_from_angle_axis, quat_mul
        from dexsuite.environments.p2p.precise_assembly import P2PPreciseAssemblyEnv

        mode, problem = args.which.split(":", 1)
        env = P2PPreciseAssemblyEnv(
            num_envs=1,
            cfg={"precise_assembly.problem": problem, "precise_assembly.enable_retract": False,
                 "precise_assembly.hole_x_range": [0.0, 0.0], "precise_assembly.hole_y_range": [0.0, 0.0],
                 "render.enabled": True, "render.eye": [0.45, -0.45, 0.85], "render.lookat": [0.0, 0.0, 0.58],
                 "render.fov": 35.0,
                 "domain_randomization.force_prob_range": [1e-9, 1e-9], "domain_randomization.torque_prob_range": [1e-9, 1e-9]},
            seed=args.seed,
        )
        env.reset()
        env._reset_idx = lambda env_ids: None  # keep the seated state on screen
        zero = torch.zeros(1, env.num_actions, device=env.device)
        pre_pos, pre_rot = env.goal_pos.clone(), env.goal_rot.clone()
        for k in range(30):  # 0.5 s held at the pre-insert goal
            env._hold_object_pose = (pre_pos, pre_rot)
            env.step(zero)
            if k % 2 == 0:
                frames.append(_frame(env))
        rot = pre_rot
        if mode == "pa_up":
            x = torch.tensor([[1.0, 0.0, 0.0]], device=env.device)
            rot = quat_mul(pre_rot, quat_from_angle_axis(torch.tensor([math.pi], device=env.device), x))
        env._hold_object_pose = None
        env._write_object_pose(torch.arange(1, device=env.device), pre_pos, rot)
        for k in range(int(args.seconds * 60) - 30):
            env.step(zero)
            if k % 2 == 0:
                frames.append(_frame(env))
    imageio.mimwrite(args.out, frames, fps=30, codec="libx264", quality=8, macro_block_size=8)
    print(f"CLIP {args.out} frames={len(frames)}")


if __name__ == "__main__":
    main()
