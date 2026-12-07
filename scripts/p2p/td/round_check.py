"""Lane TD, decision 18 (T1, T2): the test round's options read back in Genesis, and the reset fix's table share.

Usage: python -m scripts.p2p.td.round_check --out <json> [--n-envs 512] [--scales 1,0.5,...]

T1: robot.hand_effort_limit (the torque cap read back from Genesis: default and 0.46), reward.fall_penalty (a block
forced off the table in env 0: the term is -penalty there and 0 elsewhere, in Play and in task 1; absent when 0).
T2: the share of N resets (the long run's settings, the training's reset noise) with any robot body touching the table
at the first step, for each scale of one arm joint's noise (reset.reset_dof_pos_arm_scales; --joint, 3 by default), seed 0.
"""

from __future__ import annotations

import argparse
import json

import torch

from scripts.p2p.td.long_check import LONG


def _contact_envs(env) -> tuple[set, list]:
    envs, pen = set(), []
    for ent in (env.robot.arm, env.robot.hand):
        c = ent.get_contacts(with_entity=env.table)
        v = torch.as_tensor(c["valid_mask"])
        p = torch.as_tensor(c["penetration"]) if "penetration" in c else None
        for b, k in v.nonzero().tolist():
            envs.add(b)
            if p is not None:
                pen.append(float(p[b, k]))
    return envs, pen


def check_cap(cls, value) -> list:
    over = dict(LONG)
    if value is not None:
        over["robot.hand_effort_limit"] = value
    env = cls(num_envs=2, cfg=over)
    lo, hi = env.robot.hand.get_dofs_force_range(dofs_idx_local=env.robot.hand_dofs)
    lo, hi = torch.as_tensor(lo).reshape(-1), torch.as_tensor(hi).reshape(-1)
    return [round(float(lo.min()), 5), round(float(lo.max()), 5), round(float(hi.min()), 5), round(float(hi.max()), 5)]


def check_fall(cls, penalty, extra) -> dict:
    over = dict(LONG)
    over.update(extra)
    over["reward.fall_penalty"] = penalty
    env = cls(num_envs=4, cfg=over)
    env.reset()
    z = torch.zeros(env.num_envs, env.num_actions, device=env.device)
    env.step(z)
    pos = torch.as_tensor(env.object.get_pos()).clone()
    pos[0, 2] = 0.05  # env 0's block on the floor, under the fall line (0.1 m)
    env.object.set_pos(pos[0:1], envs_idx=torch.tensor([0], device=env.device))
    env.step(z)
    term = env._reward_terms.get("fall_penalty")
    fall = env._termination_reasons["fall"]
    return {"penalty": penalty, "fall": fall.tolist(), "term": None if term is None else [round(float(x), 3) for x in term],
            "pass": (term is None and not penalty) or (term is not None and abs(float(term[0]) + penalty) < 1e-4
                                                      and float(term[1:].abs().max()) == 0.0 and bool(fall[0]))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-envs", type=int, default=512)
    ap.add_argument("--scales", default="1,0.75,0.5,0.4,0.3,0.2,0.1,0")
    ap.add_argument("--joint", type=int, default=3, help="the arm joint (1-7) whose noise is scaled; the others at 1")
    args = ap.parse_args()
    from dexsuite.environments.p2p.play import P2PPlayEnv
    from dexsuite.environments.p2p.precise_assembly import P2PPreciseAssemblyEnv

    rep = {"cap_default": check_cap(P2PPlayEnv, None), "cap_0.46": check_cap(P2PPlayEnv, 0.46)}
    rep["fall_play_0"] = check_fall(P2PPlayEnv, 0.0, {})
    rep["fall_play_300"] = check_fall(P2PPlayEnv, 300.0, {})
    rep["fall_pa_300"] = check_fall(P2PPreciseAssemblyEnv, 300.0, {"precise_assembly.problem": "bigpeg.tol10mm"})
    print("ROUND T1", json.dumps(rep), flush=True)

    env = P2PPlayEnv(num_envs=args.n_envs, cfg=dict(LONG), seed=0)
    z = torch.zeros(env.num_envs, env.num_actions, device=env.device)
    rows = []
    for s in [float(x) for x in args.scales.split(",")]:
        sc = [1.0] * 7
        sc[args.joint - 1] = s
        env.cfg.reset.reset_dof_pos_arm_scales = ",".join(str(x) for x in sc)
        torch.manual_seed(0)
        env.reset()
        env.step(z)
        envs, pen = _contact_envs(env)
        palm = env._apply_local_offset(env.palm_pos_w, env.palm_rot_w, env._palm_center_offset, (env.num_envs,))[:, 2]
        row = {"joint": args.joint, "scale": s, "envs_touching": len(envs), "of": env.num_envs, "share_pct": round(100.0 * len(envs) / env.num_envs, 2),
               "pen_max_m": round(max(pen), 4) if pen else 0.0, "palm_z_min": round(float(palm.min()), 3),
               "palm_z_p5": round(float(palm.quantile(0.05)), 3)}
        rows.append(row)
        print("ROUND T2", json.dumps(row), flush=True)
    rep["reset_share"] = rows
    with open(args.out, "w") as fh:
        json.dump(rep, fh, indent=1)


if __name__ == "__main__":
    main()
