"""Lane D, D6: the ported PreciseAssembly scores scripted placements right.

Usage: python -m scripts.p2p.pa_check [--n-envs 16] [--problems bigpeg.tol10mm,...] [--out <json>]

Per problem, in every env (the fixture placed at random on the table, as their reset does; the robot parked
at its default pose, away from it): (1) the object is held at the first goal (pre-insert, 5 cm above the final
pose) for 12 steps: it must count as goal 1; (2) it is released there and falls into the fixture under gravity (retract off and
resets held back, so the seated state can be read):
the final goal must count within 90 steps (1.5 s). For the flip block, (2) is also run with the block turned
step up (180 deg about its long axis from the goal, step over the well, same height): it must not count.
Reported per problem and variant: goals counted per env, the object's height over its final pose at the end (mm;
0 = seated), the keypoint distance to the final goal (mm), the steps to the final goal.
"""

from __future__ import annotations

import argparse
import json
import math

import torch


def run(problem: str, n_envs: int, step_up: bool = False) -> dict:
    from dexsuite.environments.p2p._math import quat_from_angle_axis, quat_mul
    from dexsuite.environments.p2p.precise_assembly import P2PPreciseAssemblyEnv

    env = P2PPreciseAssemblyEnv(num_envs=n_envs, cfg={"precise_assembly.problem": problem,
                                                       "precise_assembly.enable_retract": False,
                                                       "domain_randomization.force_prob_range": [1e-9, 1e-9],
                                                       "domain_randomization.torque_prob_range": [1e-9, 1e-9]})
    env.reset()
    # Keep each env's episode after its final goal (their env would end it and reset): read the seated state.
    env._reset_idx = lambda env_ids: None
    dev = env.device
    ids = torch.arange(n_envs, device=dev)
    zero = torch.zeros(n_envs, env.num_actions, device=dev)
    # (1) hold at goal 1
    pre_pos, pre_rot = env.goal_pos.clone(), env.goal_rot.clone()
    for _ in range(12):
        env._hold_object_pose = (pre_pos, pre_rot)
        env.step(zero)
    goals_after_hold = env._successes.clone()
    final_pos = env.hole_pos + 0.0
    # (2) release from the pre-insert pose (optionally step up)
    rot = pre_rot.clone()
    if step_up:
        x = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n_envs, -1)
        rot = quat_mul(rot, quat_from_angle_axis(torch.full((n_envs,), math.pi, device=dev), x))
    env._hold_object_pose = None
    env._write_object_pose(ids, pre_pos, rot)
    env._refresh()
    hit_step = torch.full((n_envs,), -1, dtype=torch.long, device=dev)
    goals_before = env._successes.clone()
    for k in range(90):
        env.step(zero)
        newly = (env._successes > goals_before) & (hit_step < 0)
        hit_step[newly] = k + 1
        if env.retract_phase.all():
            break
    # final goal pose = the last insertion subgoal
    fin_rel = env._insert_pos_rel[-1]
    final_goal_z = env.hole_pos[:, 2] + fin_rel[2]
    height_mm = (env.obj_pos[:, 2] - final_goal_z) * 1000
    env.goal_pos[:] = env.hole_pos + fin_rel  # keypoint distance to the final goal, whatever the counter says
    env.goal_rot[:] = quat_mul(env.hole_quat_wxyz, env._insert_quat_wxyz[-1].expand(n_envs, -1))
    env._compute_intermediate_values()
    kp_mm = env._keypoints_max_dist * 1000
    res = {
        "problem": problem,
        "variant": "step_up" if step_up else "as_goal",
        "envs": n_envs,
        "goal1_counted": int((goals_after_hold >= 1).sum()),
        "final_counted": int((env._successes >= 2).sum()),
        "height_over_final_mm_min": round(float(height_mm.min()), 2),
        "height_over_final_mm_max": round(float(height_mm.max()), 2),
        "keypoint_dist_mm_max": round(float(kp_mm.max()), 2),
        "keypoint_dist_mm_min": round(float(kp_mm.min()), 2),
        "threshold_mm": env._keypoint_success_tolerance_m() * 1000,
        "steps_to_final_max": int(hit_step.max()) if (hit_step > 0).any() else None,
        "hole_moved_per_env": bool((env.hole.get_pos()[:, :2].std(dim=0) > 1e-4).all()) if n_envs > 1 else None,
    }
    env.close()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--problems", default="bigpeg.tol10mm,bigpeg.tol4mm,bigpeg.tol2mm,flipblock.tol4mm")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    import genesis as gs

    gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu, logging_level="warning", performance_mode=True)
    out = []
    for p in args.problems.split(","):
        out.append(run(p, args.n_envs))
        print("PA_CHECK " + json.dumps(out[-1]), flush=True)
        if p.startswith("flipblock"):
            out.append(run(p, args.n_envs, step_up=True))
            print("PA_CHECK " + json.dumps(out[-1]), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
