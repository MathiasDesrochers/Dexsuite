"""Lane D smoke (P2P D1): ds.make(<task>, manipulator="franka", gripper="leap") builds and steps.

Usage: python -m scripts.p2p.smoke [--task lift] [--n-envs 2] [--steps 20]
Prints the backend, the action/obs sizes, the step rate and whether every number stayed finite.
"""
from __future__ import annotations

import argparse
import time

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="lift")
    ap.add_argument("--n-envs", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()

    import dexsuite as ds
    import genesis as gs

    t0 = time.time()
    env = ds.make(args.task, manipulator="franka", gripper="leap", n_envs=args.n_envs)
    t_build = time.time() - t0
    obs, _ = env.reset()
    act = torch.zeros(env.action_space.shape, device=env.device)
    if args.n_envs > 1 and act.ndim == 1:
        act = act.unsqueeze(0).repeat(args.n_envs, 1)
    finite = True
    t1 = time.time()
    for _ in range(args.steps):
        a = (torch.rand_like(act) * 2 - 1) * 0.2
        obs, rew, term, trunc, info = env.step(a)
        q = obs["state"]["manipulator"]["qpos"]
        finite &= bool(torch.isfinite(q).all()) and bool(torch.isfinite(torch.as_tensor(rew)).all())
    t_step = time.time() - t1
    backend = "gpu" if gs.backend == gs.gpu else "cpu" if gs.backend == gs.cpu else str(gs.backend)
    print(f"SMOKE task={args.task} backend={backend} device={env.device} n_envs={args.n_envs} "
          f"action_dim={env.action_space.shape} arm_dofs={env.robot.arm_ent.n_dofs} hand_dofs={env.robot.hand_ent.n_dofs} "
          f"build_s={t_build:.1f} steps={args.steps} step_s={t_step:.2f} finite={finite}")
    env.close()


if __name__ == "__main__":
    main()
