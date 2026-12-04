"""Lane D, D2: Franka + LEAP as built in the fork, read back from Genesis, against the P2P robot spec.

Usage: python -m scripts.p2p.check_robot [--out <json>]

Reads back from the built scene (not from our constants): every joint's limits, kp, kv, force range,
armature, passive damping and friction loss, by joint name; the geoms' contact friction (fingertip links
vs the rest) and the noslip setting; then, at the default pose with the base at the spec's (0, 0.8, 0),
the `palm` body's world pose, the palm centre the policy sees, and the 4 pad centres. The pad centres are
measured here: the area-weighted centre of each distal link's tip mesh faces that face the palm side
(normal within 45 deg of the link's -x, the LEAP's palm side on the distal links, PTL's DexSuite note),
on the convexified mesh Genesis collides with. They are printed in each link's frame (to fill
FINGERTIP_PAD_OFFSETS) and in the world.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch


def _np(x):
    if isinstance(x, (tuple, list)):
        return [_np(v) for v in x]
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _row(x):
    a = _np(x)
    if a.ndim >= 2:
        a = a[0]
    return [round(float(v), 6) for v in a.reshape(-1)]


def quat_to_mat(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def pad_centre_in_link(link, palm_dir=np.array([-1.0, 0.0, 0.0]), cos_max=math.cos(math.radians(45))):
    """Area-weighted centre of the palm-facing faces of the link's mesh geoms, in the link frame."""
    import genesis as gs

    acc, area_sum, n_faces = np.zeros(3), 0.0, 0
    for g in link.geoms:
        if g.type != gs.GEOM_TYPE.MESH:
            continue
        R = quat_to_mat(np.asarray(g.init_quat, dtype=float))
        p = np.asarray(g.init_pos, dtype=float)
        v = np.asarray(g.init_verts, dtype=float) @ R.T + p
        f = np.asarray(g.init_faces, dtype=int)
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        n = np.cross(b - a, c - a)
        area2 = np.linalg.norm(n, axis=1)
        nz = area2 > 1e-12
        n_unit = np.zeros_like(n)
        n_unit[nz] = n[nz] / area2[nz, None]
        cen = (a + b + c) / 3.0
        # Outward normals: flip any pointing toward the mesh centroid.
        flip = ((cen - v.mean(axis=0)) * n_unit).sum(axis=1) < 0
        n_unit[flip] *= -1
        sel = nz & ((n_unit @ palm_dir) > cos_max)
        w = area2[sel] / 2.0
        acc += (cen[sel] * w[:, None]).sum(axis=0)
        area_sum += w.sum()
        n_faces += int(sel.sum())
    if area_sum == 0:
        return None, 0
    return acc / area_sum, n_faces


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--interim", action="store_true", help="the spec's interim base (0, 0.8, 0) and DexSuite home_q")
    args = ap.parse_args()

    from dexsuite.environments.p2p import _franka_leap as fl
    from dexsuite.environments.p2p.play import P2PPlayEnv

    base = fl.BASE_POS_KUKA if args.interim else fl.BASE_POS
    q_def = fl.ARM_HOME_Q_DEXSUITE if args.interim else fl.ARM_DEFAULT_Q
    env = P2PPlayEnv(num_envs=1, cfg={"assets.num_blocks": 1, "robot.base_pos": list(base), "robot.arm_default_q": list(q_def)})
    r, solver = env.robot, env.solver
    res: dict = {"base_pos": list(base), "arm_default_q": list(q_def)}

    # -- drives and limits, by joint name ------------------------------------------------------------
    def entity_table(ent, names, dofs):
        lo, hi = ent.get_dofs_limit(dofs_idx_local=dofs)
        frl, frh = ent.get_dofs_force_range(dofs_idx_local=dofs)
        cols = {
            "lower": _row(lo), "upper": _row(hi),
            "kp": _row(ent.get_dofs_kp(dofs_idx_local=dofs)), "kv": _row(ent.get_dofs_kv(dofs_idx_local=dofs)),
            "force_lo": _row(frl), "force_hi": _row(frh),
            "armature": _row(ent.get_dofs_armature(dofs_idx_local=dofs)),
            "damping": _row(ent.get_dofs_damping(dofs_idx_local=dofs)),
            "frictionloss": _row(ent.get_dofs_frictionloss(dofs_idx_local=dofs)),
        }
        return {n: {k: v[i] for k, v in cols.items()} for i, n in enumerate(names)}

    res["arm"] = entity_table(r.arm, fl.ARM_JOINTS, r.arm_dofs)
    res["hand"] = entity_table(r.hand, fl.HAND_JOINTS, r.hand_dofs)
    res["genesis_hand_dof_order"] = [
        j.name for j in sorted((j for j in r.hand.joints if j.n_dofs > 0), key=lambda j: j.dofs_idx_local[0])
    ]

    # -- spec comparison ---------------------------------------------------------------------------------
    spec_hand_limits = {
        "mcp": (-0.314, 2.23), "rot": (-1.047, 1.047), "pip": (-0.506, 1.885), "dip": (-0.366, 2.042),
        "th_cmc": (-0.349, 2.094), "th_axl": (-0.47, 2.443), "th_mcp": (-1.20, 1.90), "th_ipl": (-1.34, 1.88),
    }
    bad = []
    for j in fl.HAND_JOINTS:
        key = j if j.startswith("th_") else j.split("_")[1]
        lo, hi = spec_hand_limits[key]
        d = res["hand"][j]
        if abs(d["lower"] - lo) > 1e-4 or abs(d["upper"] - hi) > 1e-4:
            bad.append(f"{j} limits {d['lower']},{d['upper']} != {lo},{hi}")
        for k, want in (("kp", fl.HAND_KP), ("kv", fl.HAND_KV), ("force_hi", fl.HAND_EFFORT),
                        ("armature", fl.HAND_ARMATURE), ("frictionloss", fl.HAND_FRICTIONLOSS)):
            if abs(d[k] - want) > 1e-6:
                bad.append(f"{j} {k} {d[k]} != {want}")
    for i, j in enumerate(fl.ARM_JOINTS):
        d = res["arm"][j]
        for k, want in (("kp", fl.ARM_KP_SPEC[i]), ("kv", fl.ARM_KV_SPEC[i]), ("force_hi", fl.ARM_EFFORT_SPEC[i]),
                        ("armature", 0.1), ("damping", 1.0)):
            if abs(d[k] - want) > 1e-3 * max(1.0, abs(want)):
                bad.append(f"{j} {k} {d[k]} != {want}")
    res["spec_mismatches"] = bad

    # -- contact friction ---------------------------------------------------------------------------------
    fr = None
    for name in ("geoms_info",):
        info = getattr(solver, name, None)
        if info is not None and hasattr(info, "friction"):
            from genesis.utils.misc import qd_to_numpy

            fr = qd_to_numpy(info.friction).reshape(-1)
    tip_idx = {g.idx for li in r.tip_links_local for g in r.hand.links[li].geoms}
    if fr is not None:
        res["friction"] = {
            "fingertip_geoms": sorted({round(float(fr[i]), 4) for i in tip_idx}),
            "other_geoms": sorted({round(float(fr[i]), 4) for i in range(len(fr)) if i not in tip_idx}),
            "n_fingertip_geoms": len(tip_idx),
        }
    res["noslip_iterations"] = int(getattr(solver._options, "noslip_iterations", -1))
    res["dt"] = float(solver._options.dt) if getattr(solver._options, "dt", None) else env.cfg.sim.dt

    # -- default pose: write it exactly (no reset noise) ---------------------------------------------------
    ids = torch.arange(1, device=env.device)
    q = env._default_joint_pos[:1].clone()
    env._write_joint_state(ids, q, torch.zeros_like(q))
    env._refresh()
    palm_p = _np(env.palm_pos_w)[0]
    palm_q = _np(env.palm_rot_w)[0]
    R = quat_to_mat(palm_q)
    centre = palm_p + R @ np.asarray(fl.PALM_CENTER_OFFSET)
    res["palm_body_world"] = {"pos": [round(float(v), 5) for v in palm_p], "quat_wxyz": [round(float(v), 6) for v in palm_q]}
    res["palm_centre_world"] = [round(float(v), 5) for v in centre]
    res["palm_centre_offset_in_palm"] = list(fl.PALM_CENTER_OFFSET)
    links = {l.name: l for l in r.arm.links}
    att = links["attachment"]
    att_p = _np(r.arm.get_links_pos(links_idx_local=[att.idx_local]))[0, 0]
    att_q = _np(r.arm.get_links_quat(links_idx_local=[att.idx_local]))[0, 0]
    Ra = quat_to_mat(att_q)
    rel_p = Ra.T @ (palm_p - att_p)
    rel_R = Ra.T @ R
    want_R = quat_to_mat([0.7071068, 0, 0, -0.7071068])
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(want_R.T @ rel_R) - 1) / 2))))
    res["palm_in_attachment"] = {"pos": [round(float(v), 5) for v in rel_p], "turn_from_adapter_quat_deg": round(ang, 2)}

    tip_body_p = _np(env.ft_body_pos_w)[0]
    tip_body_q = _np(env.ft_body_rot_w)[0]
    pads = {}
    for k, li in enumerate(r.tip_links_local):
        link = r.hand.links[li]
        off, nf = pad_centre_in_link(link)
        wp = tip_body_p[k] + quat_to_mat(tip_body_q[k]) @ off if off is not None else None
        pads[fl.FINGERTIP_LINKS[k]] = {
            "offset_in_link": [round(float(v), 5) for v in off] if off is not None else None,
            "faces": nf,
            "world": [round(float(v), 5) for v in wp] if wp is not None else None,
            "link_origin_world": [round(float(v), 5) for v in tip_body_p[k]],
        }
    res["pad_centres"] = pads
    print("CHECK_ROBOT " + json.dumps(res))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
    env.close()


if __name__ == "__main__":
    main()
