"""Lane TD, TD0: the LEAP's self-collision in Genesis as the robot spec's list (P2P plan decision 11).

Usage: python -m scripts.p2p.hand_selfcoll --out <json> [--isaac <lane I robot_check_filter_a.json>]
       [--hand-xml <alternative right_hand.xml>] [--neutral-auto] [--pairs-only]

Builds the port's Franka + LEAP (``_franka_leap.add_franka_leap``, the spec's base and default arm pose) with
self-collision on and the port's solver options (dt 1/120, noslip 10, 50 iterations, 16 collision pairs),
on a ground plane with no table or object (lane I moved theirs away), and measures:

1. **The filter.** Which robot link pairs Genesis lets collide, from the collider's own pair table, against
   the spec's list (robot spec section 5) read in Isaac's bodies: Isaac merges ``attachment``, the mount and
   the LEAP ``palm`` into ``panda_link7``, so a pair is filtered in Isaac when both links map to the same Isaac
   body or when the two Isaac bodies are in the spec's list. Genesis filters parent-child pairs (also through
   fixed joints), the MJCF's ``<exclude>`` pairs (as contype/conaffinity bits), and, unless
   ``enable_neutral_collision``, every pair whose hulls overlap at qpos0 (all joints 0).
2. **The thumb at reset:** every joint at the default pose (arm default, hand all 0) held 0.5 s (60 steps).
3. **The reach:** env e drives canonical joint e to its lower limit for 3.5 s, then its upper for 3.5 s, the
   others held at the default pose; reached = the mean of the last 0.25 s of each hold. Lane I's I3 protocol
   (``isaac_robot_check.py``), so the numbers sit next to Isaac's. At the end of each hold the robot's own
   contacts in that env are listed by link pair (what stops the joint).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

# The spec's self-collision filter (robot spec section 5), in Isaac's bodies after the merge (the palm =
# panda_link7) with the MJCF's names for the hand: the Panda's links each with its neighbour, then per finger
# palm-bs, bs-px, px-md, md-ds, palm-px; thumb palm-mp, mp-bs, bs-px, px-ds, palm-bs; plus palm-th_px (Q3).
ISAAC_PALM = "panda_link7"
SPEC_FILTER: tuple[tuple[str, str], ...] = (
    *((f"panda_link{i}", f"panda_link{i + 1}") for i in range(7)),
    *(pair for f in ("if", "mf", "rf") for pair in (
        (ISAAC_PALM, f"{f}_bs"), (f"{f}_bs", f"{f}_px"), (f"{f}_px", f"{f}_md"), (f"{f}_md", f"{f}_ds"),
        (ISAAC_PALM, f"{f}_px"))),
    (ISAAC_PALM, "th_mp"), ("th_mp", "th_bs"), ("th_bs", "th_px"), ("th_px", "th_ds"), (ISAAC_PALM, "th_bs"),
    (ISAAC_PALM, "th_px"),  # decision 11 (Q3), 12-05
)
#: Decision 12 (12-06): Isaac also filters each finger's dip-mcp_joint (md-bs). Counted with --hand-collision hulls.
SPEC_FILTER_DEC12: tuple[tuple[str, str], ...] = (("if_bs", "if_md"), ("mf_bs", "mf_md"), ("rf_bs", "rf_md"))
#: Genesis links Isaac merges into panda_link7 (its palm body).
MERGED_INTO_LINK7 = ("link7", "attachment", "palm")


def isaac_body(link_name: str, entity_tag: str) -> str:
    """The Isaac body a Genesis link belongs to (lane I's URDF after the importer's merge)."""
    if entity_tag == "mount" or link_name in MERGED_INTO_LINK7:
        return ISAAC_PALM
    if entity_tag == "arm" and link_name.startswith("link"):
        return "panda_" + link_name
    return link_name


def link_filter(solver, tags: dict[int, str]) -> dict:
    """Per robot link pair with collision geoms: does Genesis let it collide (any geom pair valid)?"""
    pair_idx = np.asarray(solver.collider._collision_pair_idx)
    geoms = [g for g in solver.geoms if id(g.entity) in tags]
    by_link: dict[int, list[int]] = {}
    for g in geoms:
        by_link.setdefault(g.link.idx, []).append(g.idx)
    links = sorted(by_link)
    name = {li: solver.links[li].name for li in links}
    tag = {li: tags[id(solver.links[li].entity)] for li in links}
    out = []
    for a_i, la in enumerate(links):
        for lb in links[a_i + 1:]:
            valid = False
            for ga in by_link[la]:
                for gb in by_link[lb]:
                    i, j = min(ga, gb), max(ga, gb)
                    if pair_idx[i, j] >= 0:
                        valid = True
                        break
                if valid:
                    break
            ia, ib = isaac_body(name[la], tag[la]), isaac_body(name[lb], tag[lb])
            spec_filtered = ia == ib or (ia, ib) in SPEC_FILTER or (ib, ia) in SPEC_FILTER
            out.append({"a": f"{tag[la]}:{name[la]}", "b": f"{tag[lb]}:{name[lb]}", "isaac": [ia, ib],
                        "genesis_collides": valid, "spec_collides": not spec_filtered})
    return {
        "links_with_collision_geoms": [f"{tag[li]}:{name[li]} ({len(by_link[li])})" for li in links],
        "pairs": out,
        "filtered_in_genesis_not_in_spec": [(p["a"], p["b"]) for p in out if not p["genesis_collides"] and p["spec_collides"]],
        "collide_in_genesis_filtered_in_spec": [(p["a"], p["b"]) for p in out if p["genesis_collides"] and not p["spec_collides"]],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--isaac", default="", help="lane I's robot_check_filter_a.json (I3 with the spec + Q3's pair)")
    ap.add_argument("--hand-xml", default="", help="build the LEAP from this MJCF instead of the fork's right_hand.xml")
    ap.add_argument("--neutral-auto", action="store_true",
                    help="Genesis' default: drop every pair overlapping at qpos0 (enable_neutral_collision=False)")
    ap.add_argument("--max-pairs", type=int, default=16, help="max_collision_pairs (the port's Play: 16)")
    ap.add_argument("--hold-s", type=float, default=3.5)
    ap.add_argument("--pairs-only", action="store_true")
    ap.add_argument("--no-merge-filter", action="store_true",
                    help="skip the port's apply_spec_self_collision_filter (link7 and the spacer vs the palm's pairs)")
    ap.add_argument("--hand-collision", default="boxes", choices=("boxes", "hulls"),
                    help="lane G (G6): the port's hand-collision option; hulls also counts decision 12's pairs as the spec's")
    ap.add_argument("--hand-ranges", default="maker", choices=("maker", "A", "B"),
                    help="lane G (G6): the hand's joint ranges for the reach (decision 13's training ranges)")
    args = ap.parse_args()
    global SPEC_FILTER
    if args.hand_collision == "hulls":
        SPEC_FILTER = SPEC_FILTER + SPEC_FILTER_DEC12

    import genesis as gs

    gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu, logging_level="warning", performance_mode=True)
    if args.hand_xml:
        from dexsuite.models.grippers.leap.leap import LeapRight

        LeapRight.model_path = args.hand_xml
    from dexsuite.environments.p2p import _franka_leap as fl

    dt = 1.0 / 120.0
    canon = list(fl.CANONICAL_JOINTS)
    N = 1 if args.pairs_only else len(canon)
    t0 = time.time()
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=1),
        rigid_options=gs.options.RigidOptions(
            dt=dt, noslip_iterations=10, iterations=50, enable_self_collision=True,
            max_collision_pairs=args.max_pairs, enable_neutral_collision=not args.neutral_auto),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=fl.FRICTION_TABLE))
    robot = fl.add_franka_leap(scene, N, hand_collision=args.hand_collision)
    scene.build(n_envs=N, env_spacing=(2.0, 2.0))
    solver = scene.sim.rigid_solver
    f = fl.finish_franka_leap(robot)
    fl.set_contact_frictions(solver, f)
    merged_dropped = [] if args.no_merge_filter else fl.apply_spec_self_collision_filter(solver, f)
    if args.hand_collision == "hulls" and not args.no_merge_filter:
        merged_dropped += fl.apply_link_pairs_filter(solver, f, fl.HULL_EXTRA_FILTER)
    fl.set_hand_training_ranges(solver, f, args.hand_ranges)
    tags = {id(robot.arm_ent): "arm", id(robot.hand_ent): "hand"}
    for ent in solver.entities:
        if id(ent) not in tags and ent is not robot.arm_ent and any(l.parent_idx >= 0 for l in ent.links[:1]):
            tags[id(ent)] = "mount"  # the spacer entity attached between the arm and the hand
    report = {
        "genesis": gs.__version__, "build_s": round(time.time() - t0, 1),
        "options": {"enable_self_collision": True, "enable_neutral_collision": not args.neutral_auto,
                    "max_collision_pairs": args.max_pairs, "noslip_iterations": 10, "dt": dt},
        "hand_xml": args.hand_xml or "fork right_hand.xml", "hand_collision": args.hand_collision, "hand_ranges": args.hand_ranges,
        "merge_filter_dropped": [list(p) for p in merged_dropped],
        "spec_filter_isaac_bodies": [list(p) for p in SPEC_FILTER],
    }
    report["filter"] = link_filter(solver, tags)
    report["geoms"] = [f"{g.idx}:{tags.get(id(g.entity), 'other')}:{g.link.name}" for g in solver.geoms]
    flt = report["filter"]
    print("TD0 filtered in Genesis, not in the spec:", flt["filtered_in_genesis_not_in_spec"], flush=True)
    print("TD0 collide in Genesis, filtered in the spec:", flt["collide_in_genesis_filtered_in_spec"], flush=True)
    if args.pairs_only:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=1)
        return

    dev = gs.device
    arm, hand = f.arm, f.hand
    q_def = torch.tensor(list(fl.ARM_DEFAULT_Q) + [0.0] * len(fl.HAND_JOINTS), device=dev, dtype=torch.float32)
    q_def = q_def.unsqueeze(0).repeat(N, 1)

    def set_targets(q):
        arm.control_dofs_position(q[:, :7], dofs_idx_local=f.arm_dofs)
        hand.control_dofs_position(q[:, 7:], dofs_idx_local=f.hand_dofs)

    def qpos():
        return torch.cat([arm.get_dofs_position(dofs_idx_local=f.arm_dofs),
                          hand.get_dofs_position(dofs_idx_local=f.hand_dofs)], dim=1)

    arm.set_dofs_position(q_def[:, :7], dofs_idx_local=f.arm_dofs, zero_velocity=True)
    hand.set_dofs_position(q_def[:, 7:], dofs_idx_local=f.hand_dofs, zero_velocity=True)
    set_targets(q_def)
    link_name = {l.idx: (tags.get(id(l.entity), "?") + ":" + l.name) for l in solver.links}
    nc_max = 0
    nb_max = 0
    from genesis.utils.misc import qd_to_torch

    def step(n):
        nonlocal nc_max, nb_max
        for _ in range(n):
            scene.step()
            st = solver.collider._collider_state
            nc_max = max(nc_max, int(qd_to_torch(st.n_contacts).max()))
            nb_max = max(nb_max, int(qd_to_torch(st.n_broad_pairs).max()))

    def self_contacts():
        c = solver.collider.get_contacts(as_tensor=False, to_torch=True)
        per_env = []
        for e in range(N):
            pairs: dict[str, float] = {}
            la, lb, fo = c["link_a"][e].tolist(), c["link_b"][e].tolist(), c["force"][e]
            for k, (a, b) in enumerate(zip(la, lb)):
                na, nb = link_name.get(a, "?"), link_name.get(b, "?")
                if na.split(":")[0] not in ("arm", "hand", "mount") or nb.split(":")[0] not in ("arm", "hand", "mount"):
                    continue
                key = " - ".join(sorted((na, nb)))
                pairs[key] = round(pairs.get(key, 0.0) + float(torch.linalg.norm(fo[k])), 4)
            per_env.append(pairs)
        return per_env

    step(60)  # 0.5 s at the default pose, as lane I's settle
    q0 = qpos()
    reset = {j: round(float(q0[0, k]), 4) for k, j in enumerate(canon)}
    report["thumb_at_reset_rad"] = {j: reset[j] for j in ("th_cmc", "th_axl", "th_mcp", "th_ipl")}
    report["hand_at_reset_rad"] = {j: reset[j] for j in fl.HAND_JOINTS}
    report["self_contacts_at_reset_env0"] = self_contacts()[0]
    print("TD0 thumb at reset", report["thumb_at_reset_rad"], "contacts", report["self_contacts_at_reset_env0"], flush=True)

    def _lims(ent, dofs):
        lo, hi = ent.get_dofs_limit(dofs_idx_local=dofs)
        lo, hi = torch.as_tensor(lo), torch.as_tensor(hi)
        return (lo[0], hi[0]) if lo.dim() == 2 else (lo, hi)

    (alo, ahi), (hlo, hhi) = _lims(arm, f.arm_dofs), _lims(hand, f.hand_dofs)
    lim_lo, lim_hi = torch.cat([alo, hlo]).to(dev).float(), torch.cat([ahi, hhi]).to(dev).float()
    ar = torch.arange(N, device=dev)
    hold = int(round(args.hold_s / dt))
    tail = int(round(0.25 / dt))
    sweep: dict[str, dict] = {}
    for phase, lim in (("lower", lim_lo), ("upper", lim_hi)):
        tgt = q_def.clone()
        tgt[ar, ar] = lim[ar]
        set_targets(tgt)
        tails = []
        for k in range(hold):
            step(1)
            if k >= hold - tail:
                tails.append(qpos()[ar, ar].clone())
        reached = torch.stack(tails).mean(0)
        blockers = self_contacts()
        for e, j in enumerate(canon):
            sweep.setdefault(j, {})[phase] = {"commanded": round(float(lim[e]), 4), "reached": round(float(reached[e]), 4),
                                              "error": round(float(reached[e] - lim[e]), 4), "self_contacts": blockers[e]}
    report["sweep"] = sweep
    report["contacts_per_env_max"] = int(nc_max)
    report["broad_phase_candidates_per_env_max"] = int(nb_max)

    if args.isaac:
        isaac = json.load(open(args.isaac))
        i3 = isaac["I3_sweep"]
        irs = isaac.get("default_pose", {}).get("joint_pos_reached", {})
        rows = []
        for j in canon:
            ij = ("panda_" + j) if j.startswith("joint") else j
            for phase in ("lower", "upper"):
                g, i = sweep[j][phase]["reached"], i3[ij][phase]["reached"]
                rows.append({"joint": j, "limit": phase, "commanded": sweep[j][phase]["commanded"],
                             "genesis": g, "isaac": round(i, 4), "genesis_minus_isaac": round(g - i, 4)})
        report["vs_isaac"] = {"source": args.isaac, "rows": rows,
                              "thumb_at_reset_isaac": {j: round(irs[j], 4) for j in ("th_cmc", "th_axl", "th_mcp", "th_ipl") if j in irs}}
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    for j in canon:
        s = sweep[j]
        line = f"TD0 sweep {j:7s} lo {s['lower']['commanded']:+.3f}->{s['lower']['reached']:+.3f}  hi {s['upper']['commanded']:+.3f}->{s['upper']['reached']:+.3f}"
        if args.isaac:
            ij = ("panda_" + j) if j.startswith("joint") else j
            line += f"   isaac lo {i3[ij]['lower']['reached']:+.3f} hi {i3[ij]['upper']['reached']:+.3f}"
        print(line, flush=True)
    print("TD0 contacts per env max", nc_max, "broad-phase candidates max", nb_max, "done", flush=True)


if __name__ == "__main__":
    main()
