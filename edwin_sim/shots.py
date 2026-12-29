"""The screenshots of a scene: the overview (the ``scene`` view) and each fixed camera (``cam_a``, ``cam_b``), with
every arm at home, and with each arm above one of its pieces (or above the tower for Jenga).

    python -m edwin_sim.shots --scene shape            # -> ~/edwin-coord/shots/shape/*.png
    python -m edwin_sim.shots --scene jenga_leaning --only overview
    python -m edwin_sim.shots --scene shape --only eye       # what arm 1's own camera sees above its piece, and the scene then
    python -m edwin_sim.shots --closeup --out <folder>       # the SO-101's gripper with its camera, alone, from four sides

Rendering is offscreen (EGL). The arm goes above the piece with the same motions ``do_move`` uses (home, ready, pan,
a straight line down to the approach height), stops there for the picture, and goes home.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from edwin_sim import layout as L
from edwin_sim import scenes, so101, so101_camera


def save(t, cam, path, small=False):
    import imageio

    img = t.render(cam)
    if small and img.shape[1] > 960:
        import cv2

        img = cv2.resize(img, (img.shape[1] * 3 // 4, img.shape[0] * 3 // 4), interpolation=cv2.INTER_AREA)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    imageio.imwrite(path, img)
    return path


def above_point(t, arm_id):
    """(point, yaw, local point) the arm's gripper goes to for its 'above a piece' picture."""
    arm = t.arms[arm_id]
    mine = [p for p in t.pieces.values() if p.owner == arm_id and p.movable]
    if mine:
        p = mine[0]
        pos, q = p.pose()
        if p.kind == "disc":
            lp = scenes.disc_grasp_lp(t)
            g = scenes.plan_grasp(arm, pos, [0.0, math.pi / 2, math.pi, -math.pi / 2], lp)
        else:
            lp = so101.grasp_local_point(p.size[0], p.size[2])
            g = scenes.plan_grasp(arm, pos, scenes._prefer(arm, scenes._yaw_options(so101.yaw_of_quat(q)), pos), lp,
                                  approach=0.08)
        if g is not None:
            return np.r_[pos[:2], g[3]], g[0], lp
    # Jenga: above the tower's top, on this arm's side
    top = max(p.pose()[0][2] for p in t.pieces.values() if p.kind == "block")
    c = np.zeros(2)
    lp = np.array([0.0, 0.0, so101.TIP_Z])
    f = -np.asarray(scenes.L.ARM_DIRS[arm_id], float)
    for back in (0.06, 0.08, 0.10):
        pt = np.r_[c - f * back, top + 0.06]
        for yaw in (math.atan2(f[1], f[0]) + math.pi / 2, math.atan2(f[1], f[0])):
            q, ok, _, _ = arm.ik(pt, yaw, lp, init_q=arm.ready_q(0.0))
            if ok:
                return pt, yaw, lp
    return None


def eye_camera(t, gs, scene):
    """One more camera: what an SO-101's own D435i sees, once put on an arm (``so101_camera.look_from``)."""
    t.cams["eye"] = scene.add_camera(res=(1280, 720), pos=(0, 0, 1), lookat=(0, 0, 0), up=(0, 1, 0), fov=so101_camera.FOV_V,
                                     GUI=False, near=0.015, far=4.0)


# The bracket's design was drawn from these sides: (degrees up, degrees round from the gripper's x toward its y). The
# fourth is cut through the middle between the fingers (x = -5 mm): only what is behind it shows. The last two: the lenses.
SIDES = {"camera_side": (20, 50), "jaw_end": (10, -20), "up_the_fingers": (-60, 70), "cut": (0, 0), "along_x": (0, 0),
         "lenses": (-22, 62), "lenses_low": (-35, 35)}
HANGING_Q = np.array([0.0, 1.05, math.pi / 2 - 1.05, 0.0, 0.0, 0.0])     # reaching out, the gripper hanging free, fingers down


def closeup(out, grips=(0.35, 1.55), fov=14.0, wide=0.21, rgb=so101_camera.ORANGE):
    """One arm alone, fingers down, its gripper from the design's sides: moving finger nearly closed, then wide open."""
    import imageio

    from edwin_sim.world import World

    w = World()
    gs, sc = w.gs, w.scene
    sc.add_entity(gs.morphs.Plane(pos=(0.0, 0.0, -0.75)), surface=gs.surfaces.Default(color=L.LOOK["floor"]))
    e = sc.add_entity(gs.morphs.MJCF(file=so101_camera.model_path(rgb)))
    middle, dist = np.array([0.015, 0.018, -0.045]), wide / 2 / math.tan(math.radians(fov / 2))
    cams = {n: sc.add_camera(res=(1080, 1080), pos=(0, 0, 1), lookat=(0, 0, 0), up=(0, 1, 0), fov=fov, GUI=False, near=near,
                             far=6.0) for n, near in (("whole", 0.05), ("cut", dist + middle[0] + 0.005))}
    sc.build()
    arm = so101.Arm(w, e, 1, (0.0, 0.0, 0.0), 0.0, home=L.HOME_Q, camera=True)
    os.makedirs(out, exist_ok=True)
    files = []
    for k, g in enumerate(grips):
        q = HANGING_Q.copy()
        q[so101.GRIP_DOF] = g
        e.set_dofs_position(q)
        e.control_dofs_position(q)
        w.step()                       # Genesis redraws the arm only after a step
        p, r = arm.grip_pose()
        R = so101.quat_to_mat(r)
        at = p + R @ middle
        for name, (up, round_) in SIDES.items():
            a, b = math.radians(up), math.radians(round_)
            z = R @ np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)])
            x = np.cross(R[:, 2], z)
            x /= np.linalg.norm(x)
            T = np.eye(4)
            T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, at + z * dist
            cam = cams.get(name, cams["whole"])
            cam.set_pose(transform=T)
            files.append(os.path.join(out, f"{name}_{'open' if k else 'closed'}.png"))
            imageio.imwrite(files[-1], np.asarray(cam.render()[0]))
    print(json.dumps({"files": files}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene")
    ap.add_argument("--closeup", action="store_true")
    ap.add_argument("--config", default="{}")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="overview: just the pictures with every arm at home; eye: just what "
                                                 "arm 1's own camera sees above its piece, and the scene at that moment")
    a = ap.parse_args()
    if a.closeup:
        return closeup(a.out or os.path.expanduser("~/edwin-coord/shots/closeup"))
    from edwin_sim.scene import Table

    out = a.out or os.path.expanduser(f"~/edwin-coord/shots/{a.scene}")
    if a.only == "eye":
        t = Table.build(a.scene, scene_res=(1280, 720), before_build=eye_camera, **json.loads(a.config))
        tgt = above_point(t, 1)
        ok, why = t.arms[1].go_to(*tgt)
        t.world.step(20)
        so101_camera.look_from(t.cams["eye"], t.arms[1])
        print(json.dumps({"scene": a.scene, "ok": ok, "why": why,
                          "files": [save(t, c, os.path.join(out, f"{c}.png")) for c in ("eye", "scene")]}))
        return
    t = Table.build(a.scene, cameras=True, cam_res=L.CAM_RES, **json.loads(a.config))
    done = [save(t, "scene", os.path.join(out, "overview.png"), small=True)]
    done += [save(t, cn, os.path.join(out, f"{cn}_home.png"), small=True) for cn in t.L.SCENE_CAMERAS]
    if t.robot != "so_101":
        done.append(save(t, "top", os.path.join(out, "top.png")))
    if a.only != "overview":
        for arm_id in sorted(t.arms):
            arm = t.arms[arm_id]
            if t.robot != "so_101":
                from edwin_sim.moves_gen3 import go_above

                pid = next((k for k, p in t.pieces.items() if p.owner == arm_id and p.kind != "block"), None)
                ok, why = go_above(t, arm_id, pid) if pid else (False, "no piece of its own")
                if not ok:
                    print(f"arm {arm_id}: {why}")
                done.append(save(t, "scene", os.path.join(out, f"arm{arm_id}_above_scene.png"), small=True))
                arm.go_home()
                continue
            tgt = above_point(t, arm_id)
            if tgt is None:
                print(f"arm {arm_id}: no pose above a piece solves")
                continue
            ok, why = arm.go_to(*tgt)
            t.world.step(20)
            done.append(save(t, "scene", os.path.join(out, f"arm{arm_id}_above_scene.png"), small=True))
            done += [save(t, cn, os.path.join(out, f"arm{arm_id}_above_{cn}.png"), small=True) for cn in L.SCENE_CAMERAS]
            arm.come_back(tgt[2])
            t.world.step(20)
    print(json.dumps({"scene": a.scene, "files": done}))


if __name__ == "__main__":
    main()
