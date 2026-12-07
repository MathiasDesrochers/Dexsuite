"""Lane TD, TDL0: the long run's settings (decision 17) read back from the built Genesis scene.

Usage: python -m scripts.p2p.td.long_check --out <json> [--task p2p_play] [--n-envs 8] [--steps 300] [--set k=v ...]

Builds the env with the long run's settings (robot.base=table, robot.hand_ranges=B, sim.substeps=2,
reward.fingertip_distance_from_pad=true, plus --set), resets it with the reset noise off, and reads back against the
robot spec (5-6, 3): the base's pose, the arm's pose at reset, the palm centre and the four pad centres in the world,
B's 16 hand ranges and the reset pose inside them, robot-table contacts at the first steps after reset (zero actions)
and over a random-action rollout (informative: the policy may touch the table on purpose).
"""

from __future__ import annotations

import argparse
import json

import torch
import yaml

SPEC_BASE_POS = (0.0, 0.55, 0.53)  # robot spec 5
SPEC_BASE_QUAT = (0.70711, 0.0, 0.0, -0.70711)  # wxyz, yaw -90 deg
SPEC_ARM_Q = (1.4779, 1.1025, -1.4798, -2.4115, 1.3064, 1.9718, -1.3369)  # robot spec 6
SPEC_PALM = (-0.0053, 0.0650, 0.7069)  # robot spec 6, checked 12-05 (Isaac, lane I; Genesis, lane D)
SPEC_PADS = ((-0.0185, -0.0947, 0.7142), (-0.0619, -0.0810, 0.7142), (-0.1052, -0.0673, 0.7142), (0.1462, 0.0490, 0.7234))
SPEC_B = {  # robot spec 3, "Training ranges", variant B (rad): A with the side joints at +-2 deg
    "mcp": (-0.1745, 1.5708), "rot": (-0.0349, 0.0349), "pip": (0.0, 1.7453), "dip": (0.0, 1.3963),
    "th_cmc": (-0.1745, 2.094), "th_axl": (-0.1745, 2.443), "th_mcp": (-0.5236, 1.90), "th_ipl": (0.0, 1.88),
}
LONG = {"robot.base": "table", "robot.hand_ranges": "B", "sim.substeps": 2, "reward.fingertip_distance_from_pad": True,
        "sim.collision_broad_phase_multiplier": 16, "sim.gpu_split_narrowphase": False}
NOISE_OFF = {"reset.reset_dof_pos_random_interval_arm": 0.0, "reset.reset_dof_pos_random_interval_fingers": 0.0,
             "reset.reset_dof_vel_random_interval": 0.0}


def _contacts(entity, other) -> int:
    """Valid contacts between an entity and another, summed over envs (Genesis' last-step contact data)."""
    c = entity.get_contacts(with_entity=other)
    v = c.get("valid_mask")
    if v is None:
        return int(len(c.get("link_a", [])))
    return int(torch.as_tensor(v).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="p2p_play", choices=("p2p_play", "p2p_precise_assembly"))
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--hold-steps", type=int, default=30)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    from dexsuite.environments.p2p import _franka_leap as fl
    from dexsuite.environments.p2p.play import P2PPlayEnv
    from dexsuite.environments.p2p.precise_assembly import P2PPreciseAssemblyEnv

    over = dict(LONG)
    over.update(NOISE_OFF)
    for kv in args.set:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)
    cls = P2PPlayEnv if args.task == "p2p_play" else P2PPreciseAssemblyEnv
    env = cls(num_envs=args.n_envs, cfg=over)
    f, rc = env.robot, env.cfg.robot
    rep = {"task": args.task, "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in over.items()},
           "sim_substeps": int(env.cfg.sim.substeps), "pad_reward": bool(env.cfg.reward.fingertip_distance_from_pad)}

    # -- base (as built) and arm pose at reset
    bpos = torch.as_tensor(f.arm.get_pos()).reshape(-1, 3)[0].tolist()
    bquat = torch.as_tensor(f.arm.get_quat()).reshape(-1, 4)[0].tolist()
    qd = max(abs(a - b) for a, b in zip(bquat, SPEC_BASE_QUAT))
    qd = min(qd, max(abs(a + b) for a, b in zip(bquat, SPEC_BASE_QUAT)))  # q and -q are one rotation
    rep["base"] = {"pos": [round(x, 5) for x in bpos], "quat_wxyz": [round(x, 5) for x in bquat],
                   "pos_err_m": round(max(abs(a - b) for a, b in zip(bpos, SPEC_BASE_POS)), 6), "quat_err": round(qd, 6),
                   "cfg_base": rc.base}
    env.reset()
    q = env.joint_pos_raw
    arm_err = (q[:, :7] - torch.tensor(SPEC_ARM_Q, device=q.device)).abs().max().item()
    hand_abs = q[:, 7:].abs().max().item()
    rep["arm_reset"] = {"q_env0": [round(x, 4) for x in q[0, :7].tolist()], "max_err_rad": round(arm_err, 5),
                        "hand_max_abs_rad": round(hand_abs, 5)}

    # -- palm centre and pads at the default pose (hand all zero), world
    palm = env._apply_local_offset(env.palm_pos_w, env.palm_rot_w, env._palm_center_offset, (env.num_envs,))[0]
    pads = env._fingertip_pos_w(True)[0]
    pe = (palm - torch.tensor(SPEC_PALM, device=palm.device)).norm().item()
    pde = (pads - torch.tensor(SPEC_PADS, device=pads.device)).norm(dim=-1)
    rep["palm_centre"] = {"genesis": [round(x, 5) for x in palm.tolist()], "spec": SPEC_PALM, "err_m": round(pe, 5),
                          "pass_1mm": pe <= 0.001}
    rep["pads"] = {"genesis": [[round(x, 5) for x in p] for p in pads.tolist()], "spec": SPEC_PADS,
                   "err_m": [round(x, 5) for x in pde.tolist()], "pass_2mm": bool((pde <= 0.002).all())}

    # -- B's ranges read back from Genesis, the env's scaling, the reset pose inside
    lo, hi = f.hand.get_dofs_limit(dofs_idx_local=f.hand_dofs)
    lo, hi = torch.as_tensor(lo), torch.as_tensor(hi)
    lo, hi = (lo[0], hi[0]) if lo.dim() == 2 else (lo, hi)
    rows, worst = [], 0.0
    for k, j in enumerate(fl.HAND_JOINTS):
        spec = SPEC_B[j] if j.startswith("th_") else SPEC_B[j.split("_")[1]]
        g = (float(lo[k]), float(hi[k]))
        el, eh = float(env._hand_lower[0, k]), float(env._hand_upper[0, k])
        d = max(abs(g[0] - spec[0]), abs(g[1] - spec[1]), abs(el - spec[0]), abs(eh - spec[1]))
        worst = max(worst, d)
        rows.append({"joint": j, "spec": spec, "genesis": (round(g[0], 4), round(g[1], 4)),
                     "env_scaling": (round(el, 4), round(eh, 4)),
                     "reset_inside": bool(((q[:, 7 + k] >= g[0] - 1e-6) & (q[:, 7 + k] <= g[1] + 1e-6)).all())})
    rep["ranges_B"] = {"max_abs_diff_rad": round(worst, 6), "reset_inside_all": all(r["reset_inside"] for r in rows),
                       "rows": rows}

    # -- robot-table contact: the first steps after reset (zero actions), then random actions
    table = env.table
    zero = torch.zeros(env.num_envs, env.num_actions, device=env.device)
    hold_hits = []
    env.reset()
    for _ in range(args.hold_steps):
        env.step(zero)
        hold_hits.append(_contacts(f.arm, table) + _contacts(f.hand, table))
    torch.manual_seed(0)
    rand_hits, steps_with = 0, 0
    for _ in range(args.steps):
        env.step(torch.rand(env.num_envs, env.num_actions, device=env.device) * 2 - 1)
        h = _contacts(f.arm, table) + _contacts(f.hand, table)
        rand_hits += h
        steps_with += int(h > 0)
    rep["robot_table_contacts"] = {"first_step": hold_hits[0], "hold_steps": args.hold_steps,
                                   "hold_total": int(sum(hold_hits)), "random_steps": args.steps,
                                   "random_total": rand_hits, "random_steps_with_contact": steps_with,
                                   "actions_hold": "zeros"}
    rep["pass"] = {"base": rep["base"]["pos_err_m"] <= 1e-4 and rep["base"]["quat_err"] <= 1e-4,
                   "arm_pose": arm_err <= 1e-3, "palm_1mm": rep["palm_centre"]["pass_1mm"], "pads_2mm": rep["pads"]["pass_2mm"],
                   "ranges_B": worst <= 1e-4 and rep["ranges_B"]["reset_inside_all"],
                   "no_table_contact_at_reset": rep["robot_table_contacts"]["hold_total"] == 0}
    with open(args.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    short = {k: v for k, v in rep.items() if k not in ("ranges_B", "settings")}
    short["ranges_B"] = {k: v for k, v in rep["ranges_B"].items() if k != "rows"}
    print("TDL0", json.dumps(short), flush=True)


if __name__ == "__main__":
    main()
