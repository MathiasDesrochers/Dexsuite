"""Lane D, step 8 (D7): lane I's scripted close and lift replayed in Genesis, recorded in lane I's format.

Usage: python -m scripts.p2p.replay_close_lift --plan <scripted_close_lift_plan.npz> --out <genesis.npz>
       [--frames <dir> --mp4 <clip.mp4>] [--compare <isaac scripted_close_lift.npz> --compare-out <json>]

The plan (lane I, p2p/franka-leap: p2p/data/scripted_close_lift_plan.npz; its README there) gives the 23
joint targets per 1/60 s control step (canonical order: panda_joint1..7, then the LEAP's MJCF joint names,
the port's own order), 16 block starts, the robot's base and the block (task 1's peg). This script builds the
same scene in Genesis with the port's robot (Franka + LEAP to the robot spec, noslip 10, contact pairs under
max(a, b) giving lane I's average-combine pairs) and their table (Play: centre (0, 0, 0.38), 0.475 x 0.4 x 0.3),
starts every env from the plan's first targets at rest, holds each control step's targets for 2 physics steps
of 1/120 s, and records lane I's measured keys: block pose, palm body pose (``link7``, the body Isaac merges
the palm into, and the LEAP ``palm`` too), joint positions, the 4 pad centres, and the slip (block displacement
in link7's frame since the lift's start, mm).

With --compare it puts Genesis' block path next to Isaac's: per start and step, the position difference
(mm) and the rotation between them (deg), max and mean over the motion and over its lift and hold.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch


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


def quat_angle_deg_np(q1, q2):
    d = np.abs((q1 * q2).sum(-1)).clip(max=1.0)
    return np.degrees(2 * np.arccos(d))


def _qmat(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def export_robot_urdf(entities, out_dir):
    """Every link of the robot's entities as a URDF link whose visuals are the meshes Genesis draws (baked
    into the link frame as OBJ files), for their blender_render_rollout.py (it hangs each URDF link's visuals
    on the recorded body of the same name). Returns the body names, entity by entity."""
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names, links, mats = [], [], []
    for ei, ent in enumerate(entities):
        for link in ent.links:
            bname = f"e{ei}_{link.name}"
            names.append(bname)
            vis = []
            for vi, vg in enumerate(link.vgeoms):
                V = np.asarray(vg.init_vverts, dtype=float) @ _qmat(vg.init_quat).T + np.asarray(vg.init_pos, dtype=float)
                F = np.asarray(vg.init_vfaces, dtype=int)
                fn = f"{bname}_{vi}.obj"
                with open(out / fn, "w") as fh:
                    fh.write("".join(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in V))
                    fh.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))
                col = getattr(vg, "_color", None)
                rgba = [float(v) for v in (col if col is not None else (0.7, 0.7, 0.72, 1.0))][:4]
                if len(rgba) == 3:
                    rgba.append(1.0)
                mname = f"m_{bname}_{vi}"
                mats.append(f'<material name="{mname}"><color rgba="{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}"/></material>')
                vis.append(f'<visual><origin xyz="0 0 0" rpy="0 0 0"/><geometry><mesh filename="{fn}"/></geometry>'
                           f'<material name="{mname}"/></visual>')
            links.append(f'<link name="{bname}">{"".join(vis)}</link>')
    xml = '<?xml version="1.0"?>\n<robot name="franka_leap_genesis">' + "".join(mats) + "".join(links) + "</robot>\n"
    (out / "franka_leap_genesis.urdf").write_text(xml)
    return names, str((out / "franka_leap_genesis.urdf").resolve())


def shared_measure(d: dict, table_top: float) -> dict:
    """Decision 2's measure, the same for lanes I and D (P2P Log 12-04): the peg's pose in the palm body's frame
    (link7; the LEAP palm is rigid on it) at the end of the hold against the end of the close, over the 16
    seeded starts; a drop = the peg's centre ends under 5 cm above the table."""
    t, pt = d["t"], d["phase_times"]
    kc = int(np.searchsorted(t, pt[2], side="right")) - 1  # last control step of the close
    kh = len(t) - 1  # end of the hold
    bp, pp = d["measured_block_pose"], d["measured_palm_body_pose"]

    def rel(k):
        R = np.stack([_qmat(q) for q in pp[k, :, 3:7]])
        p = np.einsum("bji,bj->bi", R, bp[k, :, :3] - pp[k, :, :3])
        Rb = np.stack([_qmat(q) for q in bp[k, :, 3:7]])
        return p, np.einsum("bji,bjk->bik", R, Rb)

    p0, R0 = rel(kc)
    p1, R1 = rel(kh)
    dpos = np.linalg.norm(p1 - p0, axis=-1) * 1000
    dR = np.einsum("bji,bjk->bik", R0, R1)
    drot = np.degrees(np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    dropped = (bp[kh, :, 2] - table_top) < 0.05
    held = ~dropped
    return {
        "t_end_of_close": float(t[kc]), "t_end_of_hold": float(t[kh]),
        "held": int(held.sum()), "dropped": int(dropped.sum()),
        "dpos_mm": [round(float(v), 2) for v in dpos], "drot_deg": [round(float(v), 2) for v in drot],
        "dpos_mm_median_held": float(np.median(dpos[held])) if held.any() else None,
        "dpos_mm_max_held": float(dpos[held].max()) if held.any() else None,
        "drot_deg_median_held": float(np.median(drot[held])) if held.any() else None,
        "dropped_starts": [int(i) for i in np.nonzero(dropped)[0]],
    }


def compare(gen: dict, isaac: dict) -> dict:
    gp, ip = gen["measured_block_pose"], isaac["measured_block_pose"]
    T = min(gp.shape[0], ip.shape[0])
    dpos = np.linalg.norm(gp[:T, :, :3] - ip[:T, :, :3], axis=-1) * 1000  # (T, 16) mm
    drot = quat_angle_deg_np(gp[:T, :, 3:7], ip[:T, :, 3:7])
    t = gen["t"][:T]
    pt = gen["phase_times"]
    lift = t >= pt[2]
    out = {
        "steps_compared": int(T),
        "pos_diff_mm": {"max": float(dpos.max()), "mean": float(dpos.mean()),
                         "lift_hold_max": float(dpos[lift].max()), "lift_hold_mean": float(dpos[lift].mean()),
                         "final_per_start": [round(float(v), 2) for v in dpos[-1]]},
        "rot_diff_deg": {"max": float(drot.max()), "mean": float(drot.mean()),
                          "lift_hold_max": float(drot[lift].max()), "lift_hold_mean": float(drot[lift].mean())},
    }
    if "slip_mm" in isaac:
        out["slip_final_mm"] = {"genesis": [round(float(v), 2) for v in gen["slip_mm"][-1]],
                                "isaac": [round(float(v), 2) for v in isaac["slip_mm"][-1]]}
    gz = gp[-1, :, 2] - gp[0, :, 2]
    iz = ip[T - 1, :, 2] - ip[0, :, 2]
    out["held_at_end"] = {"genesis": int((gz > 0.15).sum()), "isaac": int((iz > 0.15).sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--frame-every", type=int, default=2)
    ap.add_argument("--compare", default="")
    ap.add_argument("--compare-out", default="")
    ap.add_argument("--noslip", type=int, default=10)
    ap.add_argument("--friction-cone", default="", choices=("", "pyramidal", "elliptic"),
                    help="Genesis >= 1.2.3 only (decision 2's candidate); empty = the version's default")
    ap.add_argument("--impratio", type=float, default=0.0, help="Genesis >= 1.2.3, with the elliptic cone; 0 = default")
    ap.add_argument("--record-dir", default="", help="also write env 0 in their render_assembly_sequence.py format")
    args = ap.parse_args()

    plan = dict(np.load(args.plan, allow_pickle=True))
    import genesis as gs

    gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu, logging_level="warning", performance_mode=True)
    from genesis.utils.misc import qd_to_torch

    from dexsuite.environments.p2p import _franka_leap as fl
    from dexsuite.environments.p2p.play import TABLE_SIZE

    names = [str(n) for n in plan["joint_names"]]
    assert names[:7] == [f"panda_joint{i}" for i in range(1, 8)] and tuple(names[7:]) == fl.HAND_JOINTS, names
    starts = torch.as_tensor(plan["block_start_poses"], dtype=torch.float32)
    B = starts.shape[0]
    targets = torch.as_tensor(plan["joint_targets"], dtype=torch.float32)
    T = targets.shape[0]
    dt = float(plan["control_dt"]) / 2

    cone_kw = {}
    if args.friction_cone:
        cone_kw["friction_cone"] = getattr(gs.friction_cone, args.friction_cone)
    if args.impratio:
        cone_kw["impratio"] = args.impratio
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=1),
        rigid_options=gs.options.RigidOptions(dt=dt, noslip_iterations=args.noslip, enable_self_collision=True,
                                              max_collision_pairs=16, **cone_kw),
        vis_options=gs.options.VisOptions(show_world_frame=False, rendered_envs_idx=[0]),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=0.5))
    robot = fl.add_franka_leap(scene, B, base_pos=tuple(float(v) for v in plan["robot_base"]))
    scene.add_entity(gs.morphs.Box(size=TABLE_SIZE, pos=(0.0, 0.0, 0.38), fixed=True), material=gs.materials.Rigid(friction=0.5))
    bs = tuple(float(v) for v in plan["block_size"])
    rho = float(plan["block_mass"]) / (bs[0] * bs[1] * bs[2])
    block = scene.add_entity(gs.morphs.Box(size=bs, pos=(0.0, 0.0, 0.6)), material=gs.materials.Rigid(rho=rho, friction=0.5),
                             surface=gs.surfaces.Default(color=(0.2, 0.4, 0.9)))
    cam = None
    if args.frames:
        base = plan["robot_base"]
        cam = scene.add_camera(res=(640, 480), pos=(0.55, -0.45, 0.85), lookat=(0.0, 0.1, 0.6), fov=45, GUI=False)
    scene.build(n_envs=B, env_spacing=(1.0, 1.0))
    f = fl.finish_franka_leap(robot)
    solver = scene.sim.rigid_solver
    fl.set_contact_frictions(solver, f)
    dev = gs.device

    block.set_pos(starts[:, :3].to(dev), zero_velocity=True)
    block.set_quat(starts[:, 3:7].to(dev), zero_velocity=True)
    q0 = targets[0].to(dev).expand(B, -1)
    f.arm.set_dofs_position(q0[:, :7], dofs_idx_local=f.arm_dofs, zero_velocity=True)
    f.hand.set_dofs_position(q0[:, 7:], dofs_idx_local=f.hand_dofs, zero_velocity=True)
    link7 = f.arm.get_link("link7").idx_local
    pads = torch.tensor(fl.FINGERTIP_PAD_OFFSETS, device=dev)

    # The robot's entities: the arm, the mount spacer between them, the hand.
    rec_ents =[e for e in scene.sim.rigid_solver.entities if e is f.arm or e is f.hand or (e.idx > f.arm.idx and e.idx < f.hand.idx)]
    body_pos, body_quat = [], []
    rec = {k: [] for k in ("measured_block_pose", "measured_palm_body_pose", "measured_leap_palm_pose", "measured_joint_pos",
                           "measured_pad_pos", "hand_torque_max", "contacts")}
    frames = 0
    for k in range(T):
        tk = targets[k].to(dev).expand(B, -1)
        f.arm.control_dofs_position(tk[:, :7], dofs_idx_local=f.arm_dofs)
        f.hand.control_dofs_position(tk[:, 7:], dofs_idx_local=f.hand_dofs)
        tau = torch.zeros(B, device=dev)
        nc = torch.zeros(B, dtype=torch.long, device=dev)
        for _ in range(2):
            scene.step()
            tau = torch.maximum(tau, torch.as_tensor(f.hand.get_dofs_control_force(dofs_idx_local=f.hand_dofs), device=dev).abs().max(-1).values)
            nc = torch.maximum(nc, qd_to_torch(solver.collider._collider_state.n_contacts).reshape(-1).long().to(dev))
        rec["measured_block_pose"].append(torch.cat((block.get_pos(), block.get_quat()), -1).cpu().numpy())
        rec["measured_palm_body_pose"].append(torch.cat((f.arm.get_links_pos(links_idx_local=[link7])[:, 0],
                                                         f.arm.get_links_quat(links_idx_local=[link7])[:, 0]), -1).cpu().numpy())
        rec["measured_leap_palm_pose"].append(torch.cat((f.hand.get_links_pos(links_idx_local=[f.palm_link_local])[:, 0],
                                                         f.hand.get_links_quat(links_idx_local=[f.palm_link_local])[:, 0]), -1).cpu().numpy())
        rec["measured_joint_pos"].append(torch.cat((f.arm.get_dofs_position(dofs_idx_local=f.arm_dofs),
                                                    f.hand.get_dofs_position(dofs_idx_local=f.hand_dofs)), -1).cpu().numpy())
        tp = f.hand.get_links_pos(links_idx_local=f.tip_links_local)
        tq = f.hand.get_links_quat(links_idx_local=f.tip_links_local)
        R = quat_to_mat_t(tq)
        rec["measured_pad_pos"].append((tp + torch.einsum("btij,tj->bti", R, pads)).cpu().numpy())
        rec["hand_torque_max"].append(tau.cpu().numpy())
        if args.record_dir:
            body_pos.append(np.concatenate([e.get_links_pos()[0].cpu().numpy() for e in rec_ents], 0))
            body_quat.append(np.concatenate([e.get_links_quat()[0].cpu().numpy() for e in rec_ents], 0))
        rec["contacts"].append(nc.cpu().numpy())
        if cam is not None and k % args.frame_every == 0:
            import imageio

            rgb = np.asarray(cam.render(rgb=True)[0])
            rgb = rgb[0] if rgb.ndim == 4 else rgb
            imageio.imwrite(f"{args.frames}/f{frames:04d}.png", rgb)
            frames += 1
    out = dict(plan)
    for kk, v in rec.items():
        out[kk] = np.stack(v)
    # slip: block displacement in link7's frame since the lift's start (lane I's definition)
    t = plan["t"]
    k0 = int(np.searchsorted(t, plan["phase_times"][2]))
    bp, pp = out["measured_block_pose"], out["measured_palm_body_pose"]
    Rp = quat_to_mat_t(torch.as_tensor(pp[:, :, 3:7]))
    rel = torch.einsum("tbji,tbj->tbi", Rp, torch.as_tensor(bp[:, :, :3] - pp[:, :, :3])).numpy()
    out["slip_mm"] = np.linalg.norm(rel[k0:] - rel[k0], axis=-1) * 1000
    out["sim"] = np.array(f"genesis {gs.__version__} (lane D port, noslip {args.noslip}"
                          + (f", friction_cone {args.friction_cone}" if args.friction_cone else "")
                          + (f", impratio {args.impratio}" if args.impratio else "") + ")")
    np.savez(args.out, **out)
    lifted = bp[-1, :, 2] - bp[0, :, 2]
    shared = shared_measure(out, table_top=0.38 + TABLE_SIZE[2] / 2)
    np.savez(args.out, **out, **{f"shared_{k}": np.asarray(v) for k, v in shared.items() if isinstance(v, list)})
    summary = {
        "shared_measure": {k: v for k, v in shared.items() if not isinstance(v, list) or k in ("dpos_mm", "drot_deg", "dropped_starts")},
        "starts": B, "steps": T, "held_at_end": int((lifted > 0.15).sum()),
        "lift_m_min": float(lifted.min()), "slip_final_mm_median": float(np.median(out["slip_mm"][-1])),
        "slip_final_mm_max": float(out["slip_mm"][-1].max()), "slip_max_mm_max": float(out["slip_mm"].max()),
        "hand_torque_max_Nm": float(out["hand_torque_max"].max()), "contacts_max": int(out["contacts"].max()),
    }
    if args.record_dir:
        from pathlib import Path

        rd = Path(args.record_dir)
        names, urdf = export_robot_urdf(rec_ents, rd / "robot")
        np.savez_compressed(rd / "rollout_0.npz", body_names=np.array(names), body_pos=np.stack(body_pos),
                            body_quat=np.stack(body_quat), object_pos=out["measured_block_pose"][:, 0, :3],
                            object_quat=out["measured_block_pose"][:, 0, 3:7])
        start = plan["block_start_poses"][0]
        top = 0.38 + TABLE_SIZE[2] / 2
        rplan = {
            "robot": "franka_leap (DexSuite port, Genesis)", "fps": 60, "hold_end_s": 1.0,
            "stages": [{"problem": "laneI_scripted_close_lift", "visuals": [{"box": list(bs), "tf": np.eye(4).tolist()}]}],
            "base_meshes": [], "hole_pos": [float(start[0]), float(start[1]), float(top)],
            "table_xy": [0.0, 0.0], "table_top": float(top), "table_size": [TABLE_SIZE[0], TABLE_SIZE[1]],
            "robot_urdf": urdf,
            "camera": {"eye": [0.55, -0.70, 0.40], "lookat": [0.0, 0.12, 0.12], "orbit_deg": 20.0},
            "record_only": True,
        }
        (rd / "plan.json").write_text(json.dumps(rplan, indent=1))
        summary["record_dir"] = str(rd)
    if args.mp4 and frames:
        import imageio

        imgs = [imageio.imread(f"{args.frames}/f{i:04d}.png") for i in range(frames)]
        imageio.mimwrite(args.mp4, imgs, fps=max(1, 60 // args.frame_every), codec="libx264", quality=8, macro_block_size=8)
        summary["mp4"] = args.mp4
    if args.compare:
        isaac = dict(np.load(args.compare, allow_pickle=True))
        summary["compare"] = compare(out, isaac)
        if args.compare_out:
            with open(args.compare_out, "w") as fh:
                json.dump(summary["compare"], fh, indent=1)
    print("REPLAY " + json.dumps(summary))


if __name__ == "__main__":
    main()
