"""Lane D, decision 2 diagnosis: how hard the hand squeezes the peg in Genesis along lane I's scripted motion.

Usage: python -m scripts.p2p.pinch_diag --plan <scripted_close_lift_plan.npz> [--times 3.9 4.2 4.5] [--noslip 10]

Replays the plan as replay_close_lift.py does and, at the given times, sums the contact forces on the peg from
the hand's links (world frame, per link and in total): the horizontal part is the squeeze, the vertical part is
what holds the peg up (its weight is 0.128 kg x 9.81 = 1.26 N). Printed per env for starts 0-3 and as medians.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--times", nargs="*", type=float, default=[3.9, 4.2, 4.5, 5.0])
    ap.add_argument("--noslip", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    plan = dict(np.load(args.plan, allow_pickle=True))
    import genesis as gs

    gs.init(backend=gs.cpu, logging_level="warning")
    from dexsuite.environments.p2p import _franka_leap as fl
    from dexsuite.environments.p2p.play import TABLE_SIZE

    starts = torch.as_tensor(plan["block_start_poses"], dtype=torch.float32)
    B = starts.shape[0]
    targets = torch.as_tensor(plan["joint_targets"], dtype=torch.float32)
    dt = float(plan["control_dt"]) / 2
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=1),
        rigid_options=gs.options.RigidOptions(dt=dt, noslip_iterations=args.noslip, enable_self_collision=True, max_collision_pairs=16),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=0.5))
    robot = fl.add_franka_leap(scene, B, base_pos=tuple(float(v) for v in plan["robot_base"]))
    scene.add_entity(gs.morphs.Box(size=TABLE_SIZE, pos=(0.0, 0.0, 0.38), fixed=True), material=gs.materials.Rigid(friction=0.5))
    bs = tuple(float(v) for v in plan["block_size"])
    rho = float(plan["block_mass"]) / (bs[0] * bs[1] * bs[2])
    block = scene.add_entity(gs.morphs.Box(size=bs, pos=(0.0, 0.0, 0.6)), material=gs.materials.Rigid(rho=rho, friction=0.5))
    scene.build(n_envs=B)
    f = fl.finish_franka_leap(robot)
    fl.set_contact_frictions(scene.sim.rigid_solver, f)
    block.set_pos(starts[:, :3], zero_velocity=True)
    block.set_quat(starts[:, 3:7], zero_velocity=True)
    q0 = targets[0].expand(B, -1)
    f.arm.set_dofs_position(q0[:, :7], dofs_idx_local=f.arm_dofs, zero_velocity=True)
    f.hand.set_dofs_position(q0[:, 7:], dofs_idx_local=f.hand_dofs, zero_velocity=True)
    hand_links = {l.idx: l.name for l in f.hand.links}
    t = plan["t"]
    want = sorted(int(np.searchsorted(t, x)) for x in args.times)
    res = []
    for k in range(max(want) + 1):
        tk = targets[k].expand(B, -1)
        f.arm.control_dofs_position(tk[:, :7], dofs_idx_local=f.arm_dofs)
        f.hand.control_dofs_position(tk[:, 7:], dofs_idx_local=f.hand_dofs)
        scene.step()
        scene.step()
        if k in want:
            c = block.get_contacts(with_entity=f.hand)
            la, lb = np.asarray(c["link_a"]), np.asarray(c["link_b"])
            fa = np.asarray(c["force_a"])
            valid = np.asarray(c.get("valid_mask", np.ones(la.shape, bool)))
            row = {"t": float(t[k]), "envs": []}
            for b in range(B):
                per = {}
                tot = np.zeros(3)
                for i in range(la.shape[-1]):
                    if not valid[b, i]:
                        continue
                    link = lb[b, i] if la[b, i] == block.links[0].idx else la[b, i]
                    sgn = 1.0 if la[b, i] == block.links[0].idx else -1.0
                    fv = sgn * fa[b, i]  # force on the block
                    tot += fv
                    nm = hand_links.get(int(link), str(link))
                    per[nm] = per.get(nm, np.zeros(3)) + fv
                squeeze = sum(np.linalg.norm(v[:2]) for v in per.values())
                row["envs"].append({"total_N": [round(float(x), 3) for x in tot], "squeeze_sum_N": round(float(squeeze), 3),
                                    "lift_N": round(float(tot[2]), 3),
                                    "per_link": {kk: [round(float(x), 3) for x in v] for kk, v in per.items()}})
            sq = [e["squeeze_sum_N"] for e in row["envs"]]
            lf = [e["lift_N"] for e in row["envs"]]
            row["squeeze_median_N"], row["lift_median_N"] = float(np.median(sq)), float(np.median(lf))
            print(f"t={row['t']:.2f} squeeze sum (median over starts) {row['squeeze_median_N']:.2f} N, up force {row['lift_median_N']:.2f} N (weight 1.26)")
            for b in range(min(B, 3)):
                print("   start", b, row["envs"][b]["per_link"])
            res.append(row)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
