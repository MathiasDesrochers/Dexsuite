"""The camera on a Gen3 lite's gripper, read from ``gen3lite_camera.json`` (the only place its numbers are written).

``camera_on_gripper()`` gives everything in metres in Kinova's ``gripper_base_link`` frame: where the colour lens is,
where it looks, the 4 x 4 pose for a Genesis or OpenGL camera (x right, y up, looking along -z), and the solid bodies
(camera, collar) for collisions and pictures.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

PATH = os.path.join(os.path.dirname(__file__), "gen3lite_camera.json")


def camera_on_gripper(path: str = PATH) -> dict:
    with open(path) as f:
        c = json.load(f)
    mm = 0.001
    a = math.radians(c["tilt_deg"])
    lens = np.array(c["lens_mm"], float) * mm
    view = np.array([-math.sin(a), 0.0, math.cos(a)])        # where the lens looks
    wide = np.array([0.0, 1.0, 0.0])                         # the picture's wide side
    high = np.cross(view, wide)                              # the third side of the body
    # OpenGL camera: looks along its -z, x to the right, y up. Up is away from the gripper (+x), so the fingers come
    # in at the picture's bottom edge.
    up = -high if high[0] < 0 else high
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = np.cross(view, up), up, -view, lens
    s = c["camera"]["size_mm"]
    middle = lens - view * s["deep"] * mm / 2 + wide * c["camera"]["bar_goes_toward_y"] * c["camera"]["lens_off_middle_mm"] * mm
    k = c["collar"]
    lo = np.array([k["arm_x_mm"][0], k["arm_y_mm"][0], k["arm_z_mm"][0]], float) * mm
    hi = np.array([k["arm_x_mm"][1], k["arm_y_mm"][1], k["arm_z_mm"][1]], float) * mm
    solids = [
        {"name": "camera", "shape": "box", "pos": middle, "R": np.column_stack([up, wide, np.cross(up, wide)]),
         "size": np.array([s["high"], s["wide"], s["deep"]], float) * mm, "mass": c["camera"]["mass_g"] / 1000.0},
        {"name": "collar", "shape": "cylinder", "pos": np.array([0.0, 0.0, sum(k["ring_z_mm"]) / 2 * mm]), "R": np.eye(3),
         "size": np.array([k["ring_r_mm"], k["ring_z_mm"][1] - k["ring_z_mm"][0]], float) * mm,      # radius, height
         "mass": k["mass_g"] / 1000.0},
        {"name": "collar_arm", "shape": "box", "pos": (lo + hi) / 2, "R": np.eye(3), "size": hi - lo, "mass": 0.0},
    ]
    return {"lens": lens, "view": view, "up": up, "T": T, "solids": solids, "source": c["source"]}
