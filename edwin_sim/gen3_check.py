"""The Gen3 lite's own checks: the model against Kinova's guide, the gripper, and one arm alone in physics.

    python -m edwin_sim.gen3_check [--out f.json] [--no-physics]

Prints one JSON line per check. Physics: one arm on an empty table (Genesis) takes a cube, puts it somewhere else, and
its fingers are followed through their travel, empty and gripping.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from edwin_sim import gen3lite as G
from edwin_sim import layout_gen3_lite as L


def against_the_guide():
    import mujoco

    ik = G.IK()
    m = mujoco.MjModel.from_xml_path(G.model_source())
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)                                    # every joint at 0: the arm straight up
    shoulder = d.xanchor[m.joint("joint_2").id]
    p, R = ik.fk(np.zeros(6))
    centre = p + R[:, 2] * G.CENTRE_Z
    deg = np.degrees(m.jnt_range[:6])
    act = {m.actuator(i).name: (m.actuator_ctrlrange[i], m.actuator_forcerange[i]) for i in range(m.nu)}
    return {
        "reach_shoulder_to_gripper_centre_mm": round(1000 * float(centre[2] - shoulder[2]), 1), "guide_reach_mm": 760,
        "shoulder_height_mm": round(1000 * float(shoulder[2]), 1), "guide_shoulder_height_mm": 243.3,
        "limits_deg_model": np.round(deg, 1).tolist(), "limits_deg_guide": G.GUIDE_LIMIT_DEG.tolist(),
        "motor_range_deg_in_dexsuite_file": {k: np.round(np.degrees(v[0]), 1).tolist() for k, v in act.items()},
        "motor_force_in_dexsuite_file": {k: v[1].tolist() for k, v in act.items()},
        "motor_torque_used_Nm": G.TORQUE.tolist(), "speed_limit_rad_s": G.QD_MAX.tolist(),
        "acceleration_limit_rad_s2": G.QDD_MAX.tolist(), "mass_kg": round(float(m.body_mass.sum()), 2), "guide_mass_kg": 5.4,
    }


def gripper():
    gap, tip, outer = G.Grip.table()
    z = G.Grip.Z
    k = [i for i, x in enumerate(z) if 0.124 <= x <= 0.150]
    rows = []
    for a in (G.GRIP_CLOSED, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, G.GRIP_OPEN):
        i = int(np.argmin(np.abs(G.Grip.ANGLES - a)))
        rows.append({"angle": round(float(G.Grip.ANGLES[i]), 3), "gap_mm_at_z124": round(1000 * float(gap[i, k[0]]), 1),
                     "gap_mm_at_z150": round(1000 * float(gap[i, k[-1]]), 1), "tip_z_mm": round(1000 * float(tip[i]), 1),
                     "finger_thick_mm_at_z124": round(1000 * float(outer[i, k[0]] - gap[i, k[0]] / 2), 1),
                     "finger_thick_mm_at_z150": round(1000 * float(outer[i, k[-1]] - gap[i, k[-1]] / 2), 1)})
    return {"rows": rows, "finger_width_mm": 24, "note": "from the finger meshes' convex hulls"}


def refuses_the_camera_on_the_arm():
    """Joint poses, inside the limits, where the only thing wrong is the camera (or its collar) against the arm's own
    body: the planner must refuse them, and refuse a move that passes through one."""
    from edwin_sim.gen3lite_arm import table_solid
    from edwin_sim.gen3lite_plan import Planner

    pl = Planner(1, {1: L.arm_base_pose(1)}, L.HOME_Q, table_solid(L))
    rng = np.random.default_rng(0)
    seen, moves = 0, []
    for _ in range(20000):
        q = rng.uniform(pl.lo, pl.hi)
        h = pl.hits(q, 0.0)
        if h and all(x.startswith("the camera") or x.endswith("the camera") for x in h) and "table" not in " ".join(h):
            seen += 1
            for _ in range(20 if len(moves) < 20 else 0):      # a straight move, free at both ends, this pose its middle
                d = rng.normal(size=6)
                d *= 0.5 / np.max(np.abs(d))
                if pl.hits(q - d, 0.0) or pl.hits(q + d, 0.0):
                    continue
                way = [q - d + 2 * d * f for f in np.linspace(0, 1, 41)]
                moves.append({"q_deg": np.round(np.degrees(q), 1).tolist(), "hits": h,
                              "joint move": pl.joint(q - d, q + d, 0.0)[1] or "NOT REFUSED",
                              "timed": pl.timed([way], 0.0)[1] or "NOT REFUSED"})
                break
    refused = [m["joint move"] != "NOT REFUSED" and m["timed"] != "NOT REFUSED" for m in moves]
    return {"poses_tried": 20000, "refused_only_for_the_camera": seen, "moves_through_such_a_pose": len(moves),
            "moves_refused": sum(refused), "not_refused": [m for m, r in zip(moves, refused) if not r],
            "example": moves[0] if moves else None}


def one_arm():
    """One arm alone in Genesis: the model as MuJoCo has it, the finger coupling, a cube moved."""
    from edwin_sim import gen3lite_arm, moves_gen3
    from edwin_sim.scene import Table

    out = {}

    def only_one(t, gs, sc):
        out["entities"] = len(sc.entities)

    t = Table.build("shape", robot="gen3_lite", cameras=False, before_build=only_one, cubes_per_arm=1)
    arm = t.arms[1]
    cam = [lk for lk in arm.ent.links if lk.name == "camera_link"][0]
    out["camera_shapes_that_collide"] = len(cam.geoms)
    out["camera_shapes_drawn"] = len(cam.vgeoms)
    out["camera_and_collar_kg"] = round(float(cam.get_mass()), 3) if hasattr(cam, "get_mass") else None
    p, R = arm.hand_pose()
    pm, Rm = arm.planner.fk(arm.q())
    out["genesis_vs_mujoco_hand"] = {"mm": round(1000 * float(np.linalg.norm(p - pm)), 4),
                                     "rad": round(float(np.linalg.norm(G.rotvec(R @ Rm.T))), 5)}

    def fingers():
        q = arm.ent.get_dofs_position(arm.jf).cpu().numpy().reshape(-1).astype(float)
        want = np.array([q[0], -q[0], G.tip_angle(q[0]), G.tip_angle(q[0])])
        return float(np.max(np.abs(q - want)))

    worst = 0.0
    for g in (0.3, 0.6, G.GRIP_OPEN, 0.3, G.GRIP_CLOSED):
        arm.grip(g, 0.5)
        worst = max(worst, fingers())
    out["fingers_off_their_coupling_empty_rad"] = round(worst, 4)
    pid = next(k for k, x in t.pieces.items() if x.owner == 1)
    grips = []
    weld = arm.weld

    def watch(p):
        grips.append({"finger_angle": round(arm.grip_angle(), 3), "off_coupling_rad": round(fingers(), 4),
                      "expected_angle": round(moves_gen3.cube_grasp(L.CUBE, 0.0).g_hold, 3)})
        weld(p)

    arm.weld = watch
    r = t.do_move(1, pid, "D4")
    out["gripping"] = grips
    out["cube_moved"] = {k: r[k] for k in ("ok", "reason", "error_m", "sim_s", "qd_max", "lag_rad") if k in r}
    out["torque_limit"] = gen3lite_arm.G.TORQUE.tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-physics", action="store_true")
    a = ap.parse_args()
    res = {}
    for name, f in (("guide", against_the_guide), ("gripper", gripper), ("camera", refuses_the_camera_on_the_arm)) + (
            () if a.no_physics else (("physics", one_arm),)):
        res[name] = f()
        print(json.dumps({name: res[name]}), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
