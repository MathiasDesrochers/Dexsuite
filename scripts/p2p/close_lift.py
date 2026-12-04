"""Lane D, D3: the scripted close and lift at the cap in Genesis (lane D's own, until lane I's file exists).

Usage: python -m scripts.p2p.close_lift [--n-envs 16] [--out <json>] [--frames <dir>] [--max-collision-pairs P]

The task-1 peg (P2P tasks spec 3: a 160 x 50 x 40 mm box, 400 kg/m^3, 128 g) rests on a small fixed support
under the LEAP at the default arm pose (DexSuite home_q, base at the spec's (0, 0.8, 0); the palm faces down),
its 50 mm side between the thumb and the fingers. Each env starts the peg a little differently (16 starts:
x +-5 mm, y +-10 mm, yaw +-5 deg, seeded). Timeline at 60 Hz, 2 physics steps of 1/120 s each:
  0.0-0.5 s settle, hand open;  0.5-1.0 s the hand's targets ramp to a closed pose far past contact (so every
  loaded joint pushes at the 0.23 N m cap), held;  1.5-3.5 s the arm lifts the hand 20 cm (joint targets
  interpolated to an IK solution 20 cm above);  3.5-5.5 s hold.
Measured per env: the peg's slip relative to the palm (its position in the palm frame, from the end of the
close to every later step: max and final, mm), its rotation relative to the palm (deg), whether it is still
held at the end (lifted >= 15 cm), the largest applied hand torque (|control force| read back, N m), and the
contacts per env (for sizing max_collision_pairs).
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

PEG = (0.05, 0.16, 0.04)  # x (between thumb and fingers) 50 mm, y 160 mm, z 40 mm tall: tasks spec 3's 160x50x40
PEG_RHO = 400.0
#: Lane D's grip: where the peg's centre sits in the LEAP palm frame before the close (measured in the first
#: setup, 12-04: palm (0.36704, 0.83998, 0.57327) aligned with the world, peg centre (0.322, 0.83, 0.497)).
PEG_IN_PALM = (-0.04504, -0.00998, -0.07627)
HAND_CLOSED = {
    "if_mcp": 1.7, "if_pip": 1.5, "if_dip": 1.2,
    "mf_mcp": 1.7, "mf_pip": 1.5, "mf_dip": 1.2,
    "rf_mcp": 1.7, "rf_pip": 1.5, "rf_dip": 1.2,
    "th_cmc": 1.8, "th_axl": 0.0, "th_mcp": 1.2, "th_ipl": 0.8,
}
DT = 1.0 / 120.0
DECIM = 2


def quat_to_mat_t(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--out", default="")
    ap.add_argument("--frames", default="", help="write a PNG of env 0 here every --frame-every policy steps")
    ap.add_argument("--frame-every", type=int, default=6)
    ap.add_argument("--mp4", default="", help="also assemble the frames into this mp4 (60 / frame-every fps)")
    ap.add_argument("--max-collision-pairs", type=int, default=300)
    ap.add_argument("--noslip", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--xy-noise", type=float, default=0.01, help="decision 2's shared protocol: +-1 cm")
    ap.add_argument("--yaw-noise-deg", type=float, default=10.0, help="decision 2's shared protocol: +-10 deg")
    args = ap.parse_args()

    import genesis as gs

    gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu, logging_level="warning", performance_mode=True)
    from genesis.utils.misc import qd_to_torch

    from dexsuite.environments.p2p import _franka_leap as fl

    B = args.n_envs
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1),
        rigid_options=gs.options.RigidOptions(
            dt=DT, noslip_iterations=args.noslip, enable_self_collision=True, max_collision_pairs=args.max_collision_pairs
        ),
        vis_options=gs.options.VisOptions(show_world_frame=False, rendered_envs_idx=[0]),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=0.5))
    robot = fl.add_franka_leap(scene, B)
    # Placed after the build, relative to the palm at the default pose (batch_fixed_verts: movable per env).
    support = scene.add_entity(
        gs.morphs.Box(size=(0.04, 0.12, 0.02), pos=(0.0, 0.0, 0.3), fixed=True, batch_fixed_verts=True),
        material=gs.materials.Rigid(friction=0.5),
    )
    peg = scene.add_entity(
        gs.morphs.Box(size=PEG, pos=(0.0, 0.0, 0.4)),
        material=gs.materials.Rigid(rho=PEG_RHO, friction=0.5),
        surface=gs.surfaces.Default(color=(0.2, 0.4, 0.9)),
    )
    cam = None
    if args.frames:
        cam = scene.add_camera(res=(640, 480), pos=(0.45, -0.45, 0.95), lookat=(0.0, 0.05, 0.68), fov=45, GUI=False)
    scene.build(n_envs=B, env_spacing=(1.0, 1.0))
    f = fl.finish_franka_leap(robot)
    solver = scene.sim.rigid_solver
    fl.set_contact_frictions(solver, f)
    dev = gs.device

    q_arm0 = torch.tensor(fl.ARM_DEFAULT_Q, device=dev).repeat(B, 1)
    q_hand0 = torch.zeros(B, 16, device=dev)
    f.arm.set_dofs_position(q_arm0, dofs_idx_local=f.arm_dofs)
    f.hand.set_dofs_position(q_hand0, dofs_idx_local=f.hand_dofs)
    f.arm.control_dofs_position(q_arm0, dofs_idx_local=f.arm_dofs)
    f.hand.control_dofs_position(q_hand0, dofs_idx_local=f.hand_dofs)

    # The nominal peg: lane D's grip, the peg centre at PEG_IN_PALM in the palm frame, its axes the palm's
    # (palm down at the default pose, so the peg lies flat), resting on the support.
    palm_p = f.hand.get_links_pos(links_idx_local=[f.palm_link_local])[0, 0]
    palm_q = f.hand.get_links_quat(links_idx_local=[f.palm_link_local])[0, 0]
    Rp0 = quat_to_mat_t(palm_q)
    nominal = palm_p + Rp0 @ torch.tensor(PEG_IN_PALM, device=dev)
    # 16 starts: decision 2's shared protocol (seeded; +-1 cm in x and y, +-10 deg in yaw); start 0 nominal.
    g = torch.Generator().manual_seed(args.seed)
    dxy = (torch.rand(B, 2, generator=g) * 2 - 1) * args.xy_noise
    yaw = (torch.rand(B, generator=g) * 2 - 1) * math.radians(args.yaw_noise_deg)
    dxy[0], yaw[0] = 0.0, 0.0
    pos = nominal.cpu().repeat(B, 1)
    pos[:, :2] += dxy
    pos[:, 2] += 0.002
    qz = torch.stack((torch.cos(yaw / 2), torch.zeros(B), torch.zeros(B), torch.sin(yaw / 2)), dim=-1)
    from dexsuite.environments.p2p._math import quat_mul

    quat = quat_mul(qz, palm_q.cpu().expand(B, -1))
    peg.set_pos(pos.to(dev), zero_velocity=True)
    peg.set_quat(quat.to(dev), zero_velocity=True)
    sup = pos.clone()
    sup[:, 2] = nominal[2].item() - PEG[2] / 2 - 0.01
    support.set_pos(sup.to(dev))
    support.set_quat(quat.to(dev))

    # The lift: IK for the attachment link 20 cm above, same orientation.
    att = f.arm.get_link("attachment")
    att_pos = f.arm.get_links_pos(links_idx_local=[att.idx_local])[:, 0]
    att_quat = f.arm.get_links_quat(links_idx_local=[att.idx_local])[:, 0]
    q_up = f.arm.inverse_kinematics(link=att, pos=att_pos + torch.tensor([0, 0, 0.20], device=dev), quat=att_quat,
                                    init_qpos=None, max_solver_iters=100, pos_tol=1e-5, rot_tol=1e-4)
    q_up = torch.as_tensor(q_up, device=dev).reshape(B, -1)[:, : len(f.arm_dofs)]
    f.arm.set_dofs_position(q_arm0, dofs_idx_local=f.arm_dofs)  # IK may move the state

    closed = torch.zeros(16, device=dev)
    for j, v in HAND_CLOSED.items():
        closed[fl.HAND_JOINTS.index(j)] = v
    lo, hi = f.hand.get_dofs_limit(dofs_idx_local=f.hand_dofs)
    lo, hi = torch.as_tensor(lo, device=dev).reshape(-1, 16)[0], torch.as_tensor(hi, device=dev).reshape(-1, 16)[0]
    closed = torch.minimum(torch.maximum(closed, lo), hi)

    T_settle, T_close, T_closehold, T_lift, T_hold = 0.5, 0.5, 0.5, 2.0, 2.0
    n_steps = int(round((T_settle + T_close + T_closehold + T_lift + T_hold) * 60))
    t_close_end = int(round((T_settle + T_close + T_closehold) * 60))
    t_lift_end = int(round((T_settle + T_close + T_closehold + T_lift) * 60))
    rel0 = relR0 = None
    slip_max = torch.zeros(B, device=dev)
    rot_max = torch.zeros(B, device=dev)
    tau_max = torch.zeros(B, device=dev)
    cmax = torch.zeros(B, dtype=torch.long, device=dev)
    peg_z0 = None
    frames = 0
    for k in range(n_steps):
        t = k / 60.0
        if t < T_settle:
            qh, qa = q_hand0, q_arm0
        elif t < T_settle + T_close:
            a = (t - T_settle) / T_close
            qh, qa = q_hand0 + a * (closed - q_hand0), q_arm0
        elif k < t_close_end:
            qh, qa = closed.expand(B, -1), q_arm0
        elif k < t_lift_end:
            a = (k - t_close_end) / (t_lift_end - t_close_end)
            qh, qa = closed.expand(B, -1), q_arm0 + a * (q_up - q_arm0)
        else:
            qh, qa = closed.expand(B, -1), q_up
        f.arm.control_dofs_position(qa, dofs_idx_local=f.arm_dofs)
        f.hand.control_dofs_position(qh, dofs_idx_local=f.hand_dofs)
        for _ in range(DECIM):
            scene.step()
            tau = torch.as_tensor(f.hand.get_dofs_control_force(dofs_idx_local=f.hand_dofs), device=dev).abs().max(dim=-1).values
            tau_max = torch.maximum(tau_max, tau)
            nc = qd_to_torch(solver.collider._collider_state.n_contacts).reshape(-1).long().to(dev)
            cmax = torch.maximum(cmax, nc)
        palm_p = f.hand.get_links_pos(links_idx_local=[f.palm_link_local])[:, 0]
        palm_q = f.hand.get_links_quat(links_idx_local=[f.palm_link_local])[:, 0]
        Rp = quat_to_mat_t(palm_q)
        pp = peg.get_pos()
        Rg = quat_to_mat_t(peg.get_quat())
        rel = torch.einsum("bji,bj->bi", Rp, pp - palm_p)
        relR = Rp.transpose(1, 2) @ Rg
        if k == t_close_end - 1:
            rel0, relR0 = rel.clone(), relR.clone()
            peg_z0 = pp[:, 2].clone()
        if rel0 is not None and k >= t_close_end:
            slip_max = torch.maximum(slip_max, torch.norm(rel - rel0, dim=-1))
            dR = relR0.transpose(1, 2) @ relR
            ang = torch.rad2deg(torch.acos(((dR.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1)))
            rot_max = torch.maximum(rot_max, ang)
        if cam is not None and k % args.frame_every == 0:
            import imageio

            rgb = np.asarray(cam.render(rgb=True)[0])
            rgb = rgb[0] if rgb.ndim == 4 else rgb
            imageio.imwrite(f"{args.frames}/f{frames:04d}.png", rgb)
            frames += 1
    final_slip = torch.norm(rel - rel0, dim=-1)
    dRf = relR0.transpose(1, 2) @ relR
    rot_final = torch.rad2deg(torch.acos(((dRf.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1)))
    lifted = pp[:, 2] - peg_z0
    held = lifted > 0.15
    dropped = lifted < 0.05  # decision 2's drop: the peg ends under 5 cm above where it rested
    res = {
        "n_envs": B,
        "peg_size_m": PEG,
        "peg_mass_kg": PEG[0] * PEG[1] * PEG[2] * PEG_RHO,
        "hand_closed_targets": HAND_CLOSED,
        "noslip_iterations": args.noslip,
        "max_collision_pairs": args.max_collision_pairs,
        "held": int(held.sum()),
        "dropped": int(dropped.sum()),
        "shared_dpos_mm_median": round(float(final_slip[~dropped].median()) * 1000, 2) if (~dropped).any() else None,
        "shared_dpos_mm_max": round(float(final_slip[~dropped].max()) * 1000, 2) if (~dropped).any() else None,
        "shared_drot_deg_median": round(float(rot_final[~dropped].median()), 2) if (~dropped).any() else None,
        "shared_drot_deg_max": round(float(rot_final[~dropped].max()), 2) if (~dropped).any() else None,
        "xy_noise_m": args.xy_noise, "yaw_noise_deg": args.yaw_noise_deg, "seed": args.seed,
        "lift_m": [round(float(v), 4) for v in lifted],
        "slip_max_mm": [round(float(v) * 1000, 2) for v in slip_max],
        "slip_final_mm": [round(float(v) * 1000, 2) for v in final_slip],
        "rot_max_deg": [round(float(v), 2) for v in rot_max],
        "slip_max_mm_median": round(float(slip_max.median()) * 1000, 2),
        "slip_max_mm_max": round(float(slip_max.max()) * 1000, 2),
        "slip_final_mm_median": round(float(final_slip.median()) * 1000, 2),
        "hand_torque_max_Nm": round(float(tau_max.max()), 4),
        "contacts_per_env_max": int(cmax.max()),
        "frames": frames,
    }
    if args.mp4 and frames:
        import imageio

        imgs = [imageio.imread(f"{args.frames}/f{i:04d}.png") for i in range(frames)]
        imageio.mimwrite(args.mp4, imgs, fps=max(1, 60 // args.frame_every), codec="libx264", quality=8, macro_block_size=8)
        res["mp4"] = args.mp4
    print("CLOSE_LIFT " + json.dumps(res))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
