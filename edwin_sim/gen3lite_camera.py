"""The camera on a Gen3 lite's gripper, read from ``gen3lite_camera.json`` (the only place its numbers are written).

``camera_on_gripper()`` gives everything in metres in Kinova's ``gripper_base_link`` frame: where the colour lens is,
where it looks, the 4 x 4 pose for a Genesis or OpenGL camera (x right, y up, looking along -z), and the solid bodies
(camera, its plug, collar) for collisions and pictures.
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
    # the plug goes on from the bar's end, along it, ``from_back_mm`` in front of the camera's back
    end = c["camera"]["bar_goes_toward_y"]
    g = c["plug"]
    p = g["size_mm"]
    plug = (lens - view * (s["deep"] - g["from_back_mm"]) * mm
            + wide * end * (c["camera"]["lens_off_middle_mm"] + s["wide"] / 2 + p["long"] / 2) * mm)
    turned = np.column_stack([up, wide, np.cross(up, wide)])
    ring = c["collar"]["ring"]
    solids = [
        {"name": "camera", "shape": "box", "pos": middle, "R": turned,
         "size": np.array([s["high"], s["wide"], s["deep"]], float) * mm, "mass": c["camera"]["mass_g"] / 1000.0},
        {"name": "camera_plug", "shape": "box", "pos": plug, "R": turned,
         "size": np.array([p["wide"], p["long"], p["thick"]], float) * mm, "mass": 0.0},
        {"name": "collar", "shape": "cylinder", "pos": np.array([0.0, 0.0, sum(ring["z_mm"]) / 2 * mm]), "R": np.eye(3),
         "size": np.array([ring["r_mm"], ring["z_mm"][1] - ring["z_mm"][0]], float) * mm,      # radius, height
         "mass": ring["mass_g"] / 1000.0},
    ]
    for name, k in c["collar"]["boxes"].items():
        lo, hi = np.array([k["x_mm"], k["y_mm"], k["z_mm"]], float).T * mm
        solids.append({"name": name, "shape": "box", "pos": (lo + hi) / 2, "R": np.eye(3), "size": hi - lo,
                       "mass": k["mass_g"] / 1000.0})
    return {"lens": lens, "view": view, "up": up, "T": T, "solids": solids, "source": c["source"]}
