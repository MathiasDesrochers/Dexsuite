"""Lane TD, decision 20 step 3: the Genesis port's box symmetry and hand stiffness, checked, and against Isaac's rule.

Usage: python -m scripts.p2p.td.sym_check --isaac <lane TI's box_symmetry.py> --out <json> [--n 20000]

1. Cross-sim, function level: the same random object and goal poses (float64), the reward's fixed-size keypoints: the
   nearest-pose distance by the port's _box_symmetry and by lane TI's isaacsimenvs/tasks/play/utils/box_symmetry.py
   (p2p/train-isaac 42a215d; torch only, loaded from the given file). Pass: equal to 1e-6 m (decision 20).
2. The port's rule alone: each of the 4 equal poses scores 0 with the option, its old distance without; the mean turn to a
   random goal against to the nearest of its 4 (the review: 126.5 and 75.1 deg).
3. Env level, Genesis (CPU): object and goal poses written into a Play env and a PreciseAssembly env (big peg; the flip
   block for the mask), then the env's own _keypoints_max_dist and keypoints_rel_goal against Isaac's rule on the same
   tensors (1e-6 m), with the option on and off.
4. robot.hand_stiffness: the hand's kp read back from Genesis (default 3.0, 0.86 when set), and the explicit drive's.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math

import torch


def load_isaac(path):
    spec = importlib.util.spec_from_file_location("isaac_box_symmetry", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rand_quat(n, g, dtype=torch.float64):
    q = torch.randn(n, 4, generator=g, dtype=dtype)
    return q / q.norm(dim=-1, keepdim=True)


def angle_deg(a, b):
    return torch.rad2deg(2 * torch.acos((a * b).sum(-1).abs().clamp(max=1.0)))


def dist(m, op, orot, gp, grot, kp):
    return torch.norm(m.keypoints(op, orot, kp) - m.keypoints(gp, grot, kp), dim=-1).max(dim=-1).values


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--isaac", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--part", default="all", choices=("all", "function", "env", "stiffness"))
    ap.add_argument("--case", default="", help="stiffness: one case per process (default | 0.86 | 0.86_explicit)")
    args = ap.parse_args()
    from dexsuite.environments.p2p import _box_symmetry as gs_bs

    isaac = load_isaac(args.isaac)
    rep = {}
    g = torch.Generator().manual_seed(0)
    n = args.n
    corners = torch.tensor([(1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1)], dtype=torch.float64)
    fixed = torch.tensor((0.141, 0.03025, 0.0271), dtype=torch.float64)  # RewardCfg.fixed_size
    kp = (corners * 0.5 * 1.5 * fixed).unsqueeze(0).expand(n, -1, -1)  # keypoint_scale 1.5
    op, gp = torch.randn(n, 3, generator=g, dtype=torch.float64) * 0.1, torch.randn(n, 3, generator=g, dtype=torch.float64) * 0.1
    orot, grot = rand_quat(n, g), rand_quat(n, g)
    on = torch.ones(n, dtype=torch.bool)

    def done(key):
        print("SYMCHECK", key, json.dumps(rep[key]), flush=True)
        with open(args.out, "w") as fh:
            json.dump(rep, fh, indent=1)

    if args.part in ("all", "function"):
        function_level(gs_bs, isaac, rep, op, orot, gp, grot, kp, on, n)
        for k in ("cross_sim_function", "half_turns", "mean_turn_deg"):
            done(k)
    if args.part in ("all", "env"):
        rep["env_level"] = env_level(gs_bs, isaac)
        rep["env_level_pass_1e-6"] = all(v["dist_max_abs_diff_m"] < 1e-6 and v["rel_goal_max_abs_diff_m"] < 1e-6 for v in rep["env_level"].values())
        done("env_level")
    if args.part in ("all", "stiffness"):
        rep["hand_stiffness"] = stiffness(args.case)
        done("hand_stiffness")


def function_level(gs_bs, isaac, rep, op, orot, gp, grot, kp, on, n):
    # 1. cross-sim, function level
    d_gs = dist(gs_bs, op, orot, gp, gs_bs.nearest_goal_rot(op, orot, gp, grot, kp, on), kp)
    d_is = dist(isaac, op, orot, gp, isaac.nearest_goal_rot(op, orot, gp, grot, kp, on), kp)
    d_off_gs, d_off_is = dist(gs_bs, op, orot, gp, grot, kp), dist(isaac, op, orot, gp, grot, kp)
    rep["cross_sim_function"] = {"n": n, "max_abs_diff_on_m": float((d_gs - d_is).abs().max()),
                                 "max_abs_diff_off_m": float((d_off_gs - d_off_is).abs().max()),
                                 "mean_dist_on_m": float(d_gs.mean()), "mean_dist_off_m": float(d_off_gs.mean())}
    rep["cross_sim_function"]["pass_1e-6"] = rep["cross_sim_function"]["max_abs_diff_on_m"] < 1e-6 and rep["cross_sim_function"]["max_abs_diff_off_m"] < 1e-6

    # 2. the port's rule alone
    worst, far = 0.0, math.inf
    for q in gs_bs.BOX_HALF_TURNS:
        o2 = gs_bs.quat_mul(grot, torch.tensor(q, dtype=torch.float64).expand(n, 4))
        near = gs_bs.nearest_goal_rot(gp, o2, gp, grot, kp, on)
        worst = max(worst, float(dist(gs_bs, gp, o2, gp, near, kp).max()))
        if q != gs_bs.BOX_HALF_TURNS[0]:
            far = min(far, float(dist(gs_bs, gp, o2, gp, grot, kp).min()))
    near = gs_bs.nearest_goal_rot(op, orot, gp, grot, kp, on)
    rep["half_turns"] = {"max_dist_with_option_m": worst, "min_dist_without_m": far, "pass": worst < 1e-9 and far > 0.02}
    rep["mean_turn_deg"] = {"to_the_goal": float(angle_deg(orot, grot).mean()), "to_the_nearest_of_4": float(angle_deg(orot, near).mean()),
                            "review": [126.5, 75.1]}


def env_level(gs_bs, isaac):
    # 3. env level, Genesis CPU
    from dexsuite.environments.p2p.play import P2PPlayEnv
    from dexsuite.environments.p2p.precise_assembly import P2PPreciseAssemblyEnv

    base = {"sim.collision_broad_phase_multiplier": 16, "sim.gpu_split_narrowphase": False, "robot.base": "table",
            "robot.hand_ranges": "B", "robot.hand_collision": "hulls", "robot.hand_drive": "explicit"}
    envrep = {}
    for name, cls, extra in (("play", P2PPlayEnv, {}), ("bigpeg10", P2PPreciseAssemblyEnv, {"precise_assembly.problem": "bigpeg.tol10mm"}),
                             ("flip", P2PPreciseAssemblyEnv, {"precise_assembly.problem": "flipblock.tol4mm"})):
        for sym in (True, False):
            over = dict(base, **extra)
            over["box_symmetry"] = sym
            env = cls(num_envs=8, cfg=over)
            env.reset()
            env.step(torch.zeros(env.num_envs, env.num_actions))
            m = env.num_envs
            gg = torch.Generator().manual_seed(1)
            # goals: the object's own pose, turned by one of the 4 (env i: turn i % 4), or a random rotation
            o_pos, o_rot = env.obj_pos.clone(), env.obj_rot.clone()
            turns = torch.tensor([gs_bs.BOX_HALF_TURNS[i % 4] for i in range(m)], dtype=o_rot.dtype)
            g_rot = gs_bs.quat_mul(o_rot, turns)
            g_rot[m // 2:] = rand_quat(m - m // 2, gg, dtype=o_rot.dtype)
            g_pos = o_pos + torch.randn(m, 3, generator=gg, dtype=o_pos.dtype) * 0.002
            env.goal_pos, env.goal_rot = g_pos, g_rot
            env._compute_intermediate_values()
            env._build_observations()
            mask = env._box_symmetry_mask()
            imask = mask  # the same envs, Isaac's rule
            kpf = env._keypoint_offsets_fixed if env.cfg.reward.fixed_size_keypoint_reward else env._keypoint_offsets
            ref = dist(isaac, o_pos.double(), o_rot.double(), g_pos.double(),
                       isaac.nearest_goal_rot(o_pos.double(), o_rot.double(), g_pos.double(), g_rot.double(), kpf.double(), imask), kpf.double())
            kps = (env._keypoint_offsets * env._object_scale_multiplier.unsqueeze(1)).double()
            gr = isaac.nearest_goal_rot(o_pos.double(), o_rot.double(), g_pos.double(), g_rot.double(), kps, imask)
            ref_rel = isaac.keypoints(o_pos.double(), o_rot.double(), kps) - isaac.keypoints(g_pos.double(), gr, kps)
            got_rel = env._last_obs_clean["keypoints_rel_goal"].double().reshape(m, -1, 3)
            envrep[f"{name}_sym_{sym}"] = {
                "mask": None if mask is None else int(mask.sum()),
                "dist_max_abs_diff_m": float((env._keypoints_max_dist.double() - ref).abs().max()),
                "rel_goal_max_abs_diff_m": float((got_rel - ref_rel).abs().max()),
                "half_turn_envs_dist_m": [round(float(x), 6) for x in env._keypoints_max_dist[: m // 2]],
            }
            print("SYMCHECK env", f"{name}_sym_{sym}", json.dumps(envrep[f"{name}_sym_{sym}"]), flush=True)
            del env
    return envrep


def stiffness(case):
    # 4. hand stiffness
    from dexsuite.environments.p2p.play import P2PPlayEnv

    hs = {}
    cases = (("default", {}), ("0.86", {"robot.hand_stiffness": 0.86}), ("0.86_explicit", {"robot.hand_stiffness": 0.86, "robot.hand_drive": "explicit"}))
    for k, extra in cases:
        if case and k != case:
            continue
        over = {"sim.collision_broad_phase_multiplier": 16, "sim.gpu_split_narrowphase": False}
        over.update(extra)
        env = P2PPlayEnv(num_envs=2, cfg=over)
        kpv = torch.as_tensor(env.robot.hand.get_dofs_kp(dofs_idx_local=env.robot.hand_dofs)).reshape(-1)
        kvv = torch.as_tensor(env.robot.hand.get_dofs_kv(dofs_idx_local=env.robot.hand_dofs)).reshape(-1)
        hs[k] = {"kp": [round(float(kpv.min()), 4), round(float(kpv.max()), 4)], "kv": [round(float(kvv.min()), 4), round(float(kvv.max()), 4)],
                 "explicit_kp": None if not getattr(env, "_hand_explicit", False) else [round(float(env._hand_kp.min()), 4), round(float(env._hand_kp.max()), 4)]}
        del env
    return hs


if __name__ == "__main__":
    main()
