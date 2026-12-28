"""Write ``shape.json``, the arm's outline, from the meshes of this repo's Gen3 lite. Run once: ``python -m edwin_real.shape``.

Also prints the gripper's table (``model.GRIP_*``). Needs mujoco, for reading the meshes and placing the fingers.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.abspath(os.path.join(HERE, "..", "dexsuite", "models", "manipulators", "gen3_lite", "assets",
                                     "gen3_lite.xml"))
BODY = {"shoulder": "shoulder_link", "upper arm": "arm_link", "forearm": "forearm_link",
        "lower wrist": "lower_wrist_link", "upper wrist": "upper_wrist_link", "hand": "gripper_base_link"}
FINGERS = ("right_finger_prox_link", "right_finger_dist_link", "left_finger_prox_link", "left_finger_dist_link")
OPEN, CLOSED = 0.96, -0.09          # rad, right_finger_bottom_joint (Kinova's ROS package)


def directions(n=400):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    a = math.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    return np.c_[r * np.cos(a), r * np.sin(a), z]


def extremes(v, dirs):
    return v[np.unique(np.argmax(v @ dirs.T, axis=0))]


def set_fingers(m, d, x):
    """Place the four finger parts for the driven joint at ``x`` rad (the finger's own linkage, as the model ties it)."""
    import mujoco

    t = 0.149 - 0.676 * x
    for n, v in (("right_finger_bottom_joint", x), ("left_finger_bottom_joint", -x),
                 ("right_finger_tip_joint", t), ("left_finger_tip_joint", t)):
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = v


def body_points(m, d, body, inside):
    """Vertices of a body's solid meshes, in the frame of the body ``inside``."""
    import mujoco

    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, inside)
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b or not m.geom_contype[g]:
            continue
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
        w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
        out.append((w - d.xpos[f]) @ d.xmat[f].reshape(3, 3))
    return np.vstack(out)


def main():
    import mujoco

    m = mujoco.MjModel.from_xml_path(MODEL)
    d = mujoco.MjData(m)
    dirs = directions()
    links = {}
    mujoco.mj_kinematics(m, d)
    for name, body in BODY.items():
        links[name] = [extremes(body_points(m, d, body, body), dirs)]
    print("ratio  gap mm (10 mm from the tips)  tips mm from the last joint")
    for r in np.linspace(0, 1, 22):
        set_fingers(m, d, OPEN + r * (CLOSED - OPEN))
        mujoco.mj_kinematics(m, d)
        P = {f: body_points(m, d, f, "gripper_base_link") for f in FINGERS}
        links["hand"].append(extremes(np.vstack(list(P.values())), dirs))
        rt, lt = P["right_finger_dist_link"], P["left_finger_dist_link"]
        z = max(rt[:, 2].max(), lt[:, 2].max())
        a, b = rt[np.abs(rt[:, 2] - z + 0.010) < 0.003], lt[np.abs(lt[:, 2] - z + 0.010) < 0.003]
        print(f"{r:.4f}  {1000 * (b[:, 1].min() - a[:, 1].max()):6.1f}  {1000 * z:6.1f}")
    links["hand"] = [extremes(np.vstack(links["hand"]), directions(900))]
    out = {"what": "The points that stick out the most on each moving part of a Kinova Gen3 lite, in the part's own "
                   "frame, mm. The hand's cover the fingers from open to closed.",
           "made_by": "python -m edwin_real.shape",
           "links_mm": {k: np.round(1000 * v[0], 2).tolist() for k, v in links.items()}}
    with open(os.path.join(HERE, "shape.json"), "w", newline="\n") as f:
        json.dump(out, f)
        f.write("\n")
    print({k: len(v[0]) for k, v in links.items()}, "points")


if __name__ == "__main__":
    main()
