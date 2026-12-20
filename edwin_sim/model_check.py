"""Check the SO-101 model in Genesis and measure what sizes the scenes.

    python -m edwin_sim.model_check --out ~/edwin-coord/shots/model

Writes ``model_check.json`` (every number below) and a few PNGs:
1. the model loads with the real joint names and limits;
2. the gripper opens and closes;
3. forward kinematics: Genesis' gripper link pose against MuJoCo's on the same MJCF, random joint angles;
4. IK reaches top-down poses (error after setting the IK's joints);
5. the reach: top-down grasp point at piece height, per direction, and the longest stretch to the table;
6. the jaw: the tips' gap fully open (geometry and Genesis' link poses), and the useful grasp width,
   by picking cubes of growing size and lifting them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from edwin_sim import so101
from edwin_sim.world import World


def build(world: World, with_cube: float | None = None, cube_pos=(0.2, 0.0)):
    gs = world.gs
    sc = world.scene
    sc.add_entity(gs.morphs.Plane(), surface=gs.surfaces.Default(color=(0.55, 0.5, 0.45)))
    ent = sc.add_entity(gs.morphs.MJCF(file=so101.model_path(), pos=(0, 0, 0)))
    cube = None
    if with_cube:
        w = with_cube
        cube = sc.add_entity(
            gs.morphs.Box(size=(w, w, w), pos=(cube_pos[0], cube_pos[1], w / 2 + 1e-4)),
            material=gs.materials.Rigid(rho=600.0, friction=0.9),
            surface=gs.surfaces.Default(color=(0.2, 0.5, 0.9)),
        )
    return ent, cube


def fk_vs_mujoco(ent, n=50, seed=0):
    import mujoco

    m = mujoco.MjModel.from_xml_path(so101.model_path())
    d = mujoco.MjData(m)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    rng = np.random.default_rng(seed)
    lo, hi = [t.cpu().numpy() for t in ent.get_dofs_limit()]
    link = ent.get_link("gripper")
    perr, rerr = [], []
    for _ in range(n):
        q = rng.uniform(lo, hi)
        ent.set_dofs_position(q)
        gp = link.get_pos().cpu().numpy().reshape(-1)
        gq = link.get_quat().cpu().numpy().reshape(-1)
        names = [m.joint(i).name for i in range(m.njnt)]
        for j, name in enumerate(so101.JOINTS):
            d.qpos[m.jnt_qposadr[names.index(name)]] = q[j]
        mujoco.mj_kinematics(m, d)
        mp, mq = d.xpos[bid].copy(), d.xquat[bid].copy()
        perr.append(float(np.linalg.norm(gp - mp)))
        dot = abs(float(np.dot(gq / np.linalg.norm(gq), mq / np.linalg.norm(mq))))
        rerr.append(float(2 * math.acos(min(1.0, dot))))
    return {"n": n, "max_pos_err_m": max(perr), "max_rot_err_rad": max(rerr)}


def ik_checks(arm, n=20, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        r = rng.uniform(0.12, 0.26)
        a = rng.uniform(-1.2, 1.2)
        z = rng.uniform(0.03, 0.15)
        yaw = rng.uniform(-math.pi, math.pi)
        lp = np.array([0.0, 0.0, -0.090])
        pax = arm.pan_axis()
        target = np.array([pax[0] + r * math.cos(a), pax[1] + r * math.sin(a), z])
        q, ok, pe, re = arm.ik(target, yaw, lp, init_q=arm.home)
        arm.ent.set_dofs_position(q)
        got = arm.local_to_world(lp)
        _, gq = arm.grip_pose()
        m = so101.quat_to_mat(gq)
        down_err = float(math.acos(np.clip(m[2, 2], -1, 1)))   # gripper z vs world z
        yaw_err = abs(so101.wrap(math.atan2(m[1, 0], m[0, 0]) - yaw))
        out.append({"target": target.round(4).tolist(), "yaw": round(yaw, 3), "ok": ok,
                    "pos_err_m": float(np.linalg.norm(got - target)), "down_err_rad": down_err,
                    "yaw_err_rad": yaw_err})
    return out


def reach_scan(arm, z_point: float, local_point, yaws_rel=(0.0, math.pi / 2), dirs_deg=range(-90, 91, 15)):
    """For each direction from the pan axis: the radii where a top-down grasp at height z_point works."""
    pax = arm.pan_axis()
    res = {}
    for dd in dirs_deg:
        a = math.radians(dd)
        oks = []
        for r in np.arange(0.04, 0.42, 0.005):
            target = np.array([pax[0] + r * math.cos(a), pax[1] + r * math.sin(a), z_point])
            good = False
            for yr in yaws_rel:
                q, ok, pe, re = arm.ik(target, a + yr, local_point, init_q=arm.home)
                if ok:
                    good = True
                    break
            oks.append((round(float(r), 3), good))
        rs = [r for r, g in oks if g]
        res[str(dd)] = {"min_r": min(rs) if rs else None, "max_r": max(rs) if rs else None,
                        "holes": [r for r, g in oks if not g and rs and min(rs) < r < max(rs)]}
    return res


def stretch_reach(arm):
    """Longest horizontal distance from the pan axis to the fixed jaw's tip with the tip 2 mm over the table."""
    pax = arm.pan_axis()
    best = 0.0
    lp = np.array([so101.FIXED_TIP_FACE_X, 0.0, so101.TIP_Z])
    for r in np.arange(0.30, 0.50, 0.0025):
        target = np.array([pax[0] + r, pax[1], 0.002])
        qs, err = arm.ent.inverse_kinematics(link=arm.grip_link, pos=target, local_point=lp,
                                            rot_mask=[False, False, False], init_qpos=np.array([0, 1.2, -1.0, 0.3, 0, 0.0]),
                                            max_samples=10, max_solver_iters=80, dofs_idx_local=so101.ARM_DOFS,
                                            return_error=True)
        if float(np.linalg.norm(err.cpu().numpy().reshape(-1)[:3])) < 1e-3:
            best = float(r)
    return best


def jaw_gap_genesis(ent, q):
    """Tip gap at gripper angle q, from Genesis' link poses (moving jaw tip corner minus fixed tip face, gripper x)."""
    qq = ent.get_dofs_position().cpu().numpy().reshape(-1)
    qq[so101.GRIP_DOF] = q
    ent.set_dofs_position(qq)
    gl, ml = ent.get_link("gripper"), ent.get_link("moving_jaw_so101_v1")
    gp, gq = gl.get_pos().cpu().numpy().reshape(-1), gl.get_quat().cpu().numpy().reshape(-1)
    mp, mq = ml.get_pos().cpu().numpy().reshape(-1), ml.get_quat().cpu().numpy().reshape(-1)
    tip_w = mp + so101.quat_to_mat(mq) @ np.array([so101.MJ_TIP[0], so101.MJ_TIP[1], 0.019])
    tip_g = so101.quat_to_mat(gq).T @ (tip_w - gp)
    return float(tip_g[0] - so101.FIXED_TIP_FACE_X), tip_g.tolist()


def grasp_trial(width: float, out_png: str | None = None):
    """Pick a cube of side ``width`` top-down 24 cm in front of the arm, lift 4 cm, hold 1 s. Returns a dict."""
    world = World()
    ent, cube = build(world, with_cube=width, cube_pos=(0.24, 0.0))
    cam = world.scene.add_camera(res=(480, 360), pos=(0.44, -0.25, 0.22), lookat=(0.24, 0.0, 0.07), fov=45, GUI=False)
    world.scene.build()
    arm = so101.Arm(world, ent, 1, (0, 0, 0), 0.0)
    ent.set_dofs_position(arm.home)
    ent.control_dofs_position(arm.home)
    world.step(30)
    c0 = cube.get_pos().cpu().numpy().reshape(-1)
    lp = so101.grasp_local_point(width, width)
    yaw = math.pi / 2  # closing axis across the arm's direction
    above = c0 + np.array([0, 0, 0.045])
    gopen = so101.q_for_gap(width + so101.FIXED_SIDE_GAP + 0.008)
    t0 = time.time()
    arm.set_gripper(gopen, 0.3, 0.05)
    q, ok, pe, re = arm.ik(above, yaw, lp)
    if not ok:
        return {"width": width, "ok": False, "why": f"IK above failed ({pe*1000:.1f} mm)"}
    arm.move_q(q)
    ok, why = arm.move_line(above, c0, yaw, lp)
    if not ok:
        return {"width": width, "ok": False, "why": why}
    arm.set_gripper(so101.GRIP_Q_LO, 0.5, 0.3)
    ok, why = arm.move_line(c0, c0 + np.array([0, 0, 0.04]), yaw, lp)
    if not ok:
        return {"width": width, "ok": False, "why": "lift: " + why}
    world.step(100)
    c1 = cube.get_pos().cpu().numpy().reshape(-1)
    held_q = float(arm.q()[so101.GRIP_DOF])
    lifted = float(c1[2] - c0[2])
    if out_png:
        import imageio
        imageio.imwrite(out_png, cam.render(rgb=True)[0])
    return {"width": width, "ok": bool(lifted > 0.035), "lifted_m": lifted, "gripper_q_holding": held_q,
            "gap_at_hold_m": so101.tip_gap(held_q), "open_q": gopen, "wall_s": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/edwin-coord/shots/model"))
    ap.add_argument("--part", default="all", choices=["all", "kin", "grasp", "grasp1"])
    ap.add_argument("--width", type=float, default=0.025)
    ap.add_argument("--widths", default="0.010,0.015,0.020,0.025,0.030,0.035,0.040,0.045,0.050")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    path = os.path.join(a.out, "model_check.json")
    if os.path.exists(path):
        res = json.load(open(path))
    if a.part in ("all", "kin"):
        world = World()
        ent, _ = build(world)
        cam = world.scene.add_camera(res=(640, 480), pos=(0.45, -0.45, 0.35), lookat=(0.12, 0.0, 0.1), fov=50, GUI=False)
        world.scene.build()
        arm = so101.Arm(world, ent, 1, (0, 0, 0), 0.0)
        res["joints"] = [{"name": j.name, "dof": int(j.dofs_idx_local[0]),
                          "lo": float(arm.q_lo[j.dofs_idx_local[0]]), "hi": float(arm.q_hi[j.dofs_idx_local[0]])}
                         for j in ent.joints]
        res["pan_axis_xy_m"] = arm.pan_axis().tolist()
        ent.set_dofs_position(arm.home)
        ent.control_dofs_position(arm.home)
        world.step(50)
        import imageio
        imageio.imwrite(os.path.join(a.out, "so101_home.png"), cam.render(rgb=True)[0])
        # gripper opens and closes (nothing between the jaws)
        arm.set_gripper(so101.GRIP_Q_HI, 0.6, 0.5)
        q_open = float(arm.q()[so101.GRIP_DOF])
        imageio.imwrite(os.path.join(a.out, "so101_open.png"), cam.render(rgb=True)[0])
        arm.set_gripper(so101.GRIP_Q_LO, 0.6, 0.5)
        q_closed = float(arm.q()[so101.GRIP_DOF])
        res["gripper"] = {"cmd_open": so101.GRIP_Q_HI, "reached_open": q_open,
                          "cmd_closed": so101.GRIP_Q_LO, "reached_closed": q_closed}
        res["fk_vs_mujoco"] = fk_vs_mujoco(ent)
        ik = ik_checks(arm)
        res["ik"] = {"n": len(ik), "n_ok": sum(r["ok"] for r in ik),
                     "max_pos_err_m_ok": max([r["pos_err_m"] for r in ik if r["ok"]] or [None]),
                     "max_down_err_rad_ok": max([r["down_err_rad"] for r in ik if r["ok"]] or [None]),
                     "max_yaw_err_rad_ok": max([r["yaw_err_rad"] for r in ik if r["ok"]] or [None]),
                     "cases": ik}
        # jaw geometry
        g_open, tip_open = jaw_gap_genesis(ent, so101.GRIP_Q_HI)
        g0, _ = jaw_gap_genesis(ent, 0.0)
        g_lo, _ = jaw_gap_genesis(ent, so101.GRIP_Q_LO)
        best_q = max(np.linspace(0, so101.GRIP_Q_HI, 200), key=so101.tip_gap)
        res["jaw"] = {"tip_gap_full_open_geometry_m": so101.tip_gap(so101.GRIP_Q_HI),
                      "tip_gap_full_open_genesis_m": g_open, "moving_tip_full_open_gripper_frame": tip_open,
                      "tip_gap_q0_m": g0, "tip_gap_closed_limit_m": g_lo,
                      "max_tip_gap_over_range_m": so101.tip_gap(float(best_q)), "at_q": float(best_q),
                      "finger_length_m": so101.PALM_Z - so101.TIP_Z}
        # reach: grasp point at a 25 mm cube's centre on the table
        lp = so101.grasp_local_point(0.025, 0.025)
        res["reach_topdown_25mm_cube"] = reach_scan(arm, 0.0125, lp)
        res["reach_stretch_tip_on_table_m"] = stretch_reach(arm)
        json.dump(res, open(path, "w"), indent=1)
    if a.part == "grasp1":   # one trial per process: Genesis renders one scene per process
        r = grasp_trial(a.width, os.path.join(a.out, f"grasp_{int(round(a.width*1000))}mm.png"))
        print("RESULT " + json.dumps(r, default=float), flush=True)
        return
    if a.part in ("all", "grasp"):
        import subprocess
        import sys
        trials = []
        for w in [float(x) for x in a.widths.split(",")]:
            out = subprocess.run([sys.executable, "-m", "edwin_sim.model_check", "--part", "grasp1", "--width", str(w),
                                  "--out", a.out], capture_output=True, text=True).stdout
            line = [ln for ln in out.splitlines() if ln.startswith("RESULT ")]
            r = json.loads(line[-1][7:]) if line else {"width": w, "ok": False, "why": "process failed"}
            print(r, flush=True)
            trials.append(r)
        res["grasp_trials"] = trials
        oks = [t["width"] for t in trials if t["ok"]]
        res["useful_grasp_width_m"] = {"min_ok": min(oks) if oks else None, "max_ok": max(oks) if oks else None}
        json.dump(res, open(path, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("ik", "reach_topdown_25mm_cube", "grasp_trials")}, indent=1))


if __name__ == "__main__":
    main()
