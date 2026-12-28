"""The screenshots of a scene: the overview (the ``scene`` view) and each fixed camera (``cam_a``, ``cam_b``), with
every arm at home, and with each arm above one of its pieces (or above the tower for Jenga).

    python -m edwin_sim.shots --scene shape            # -> ~/edwin-coord/shots/shape/*.png
    python -m edwin_sim.shots --scene jenga_leaning --only overview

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
from edwin_sim import scenes, so101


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--config", default="{}")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="overview: just the pictures with every arm at home")
    a = ap.parse_args()
    from edwin_sim.scene import Table

    out = a.out or os.path.expanduser(f"~/edwin-coord/shots/{a.scene}")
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
