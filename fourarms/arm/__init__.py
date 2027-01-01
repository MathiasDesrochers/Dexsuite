"""The arm: a Kinova Gen3 lite with its printed holder and its camera on, as a MuJoCo model.

    spec = arm.spec()                       # an MjSpec: one arm, its base at 0
    arm.LENS                                # (4, 4): the colour lens in the gripper's frame, x right, y up, looking along -z
    arm.mount(arm.STRAIGHT)["T"]            # the same for an arm that only looks: its camera doesn't lean toward the fingers

Metres and radians here, as MuJoCo has them. The gripper's frame is ``gripper_base_link``: origin at the last joint, z toward the fingertips,
y along the fingers' opening, x out of the broad side with the camera. What the holder and the camera are, in numbers: ``camera.json``.
What is drawn of them: ``holder/`` (OBJ, metres). The arm's own model and licence: Kinova's, by way of MuJoCo Menagerie and DexSuite.
"""

from __future__ import annotations

import functools
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "gen3_lite.xml")
JOINTS = [f"joint_{i}" for i in range(1, 7)]
FINGERS = ["right_finger_bottom_joint", "left_finger_bottom_joint", "right_finger_tip_joint", "left_finger_tip_joint"]
HAND = "gripper_base_link"
GRIP_CLOSED, GRIP_OPEN = -0.09, 0.96               # rad, the driven finger joint
TORQUE = (10.0, 14.0, 10.0, 7.0, 7.0, 7.0)         # N m, Kinova's description
GRIP_TORQUE = 1.2                                  # N m at the driven joint: about 15 N at the pads (Kinova gives no force)
SOLID, DRAWN = 3, 2                                # the groups of what collides and of what is drawn
FOV_V, PICTURE = 42.0, (1280, 720)                 # the colour camera: Intel's datasheet, degrees up and down (69 across), and pixels

BLACK = (0.04, 0.04, 0.045)
# {file: its colour, or None: the holder's own}
HOLDER = {"collar_front": None, "collar_back": None, "collar_liner": (0.16, 0.16, 0.17), "collar_screws": (0.30, 0.30, 0.32)}
CAMERA = {"d435i_body": (0.80, 0.81, 0.83), "d435i_glass": BLACK, "d435i_rings": (0.52, 0.54, 0.58), "d435i_lenses": (0.10, 0.12, 0.20), "d435i_plug": BLACK}
LENS_IN_CAMERA = np.array([-0.0325, 0.0, -0.02505])      # in the camera's meshes: from the middle of its back


def finger_angles(g: float) -> tuple[float, float, float, float]:
    """The four finger joints (``FINGERS``) for the driven joint's angle: the coupling in Kinova's description."""
    tip = 0.149 - 0.676 * g
    return g, -g, tip, tip


def quat(R) -> list[float]:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q.tolist()


with open(os.path.join(HERE, "camera.json"), encoding="utf-8") as _f:
    _CAMERA = json.load(_f)
LEANING, STRAIGHT = float(_CAMERA["tilt_deg"]), float(_CAMERA["straight_deg"])     # degrees toward the fingers: an arm that moves cubes, one that only looks


@functools.lru_cache(maxsize=4)
def mount(tilt: float = LEANING) -> dict:
    """Where the lens is ("T"), and the simple "solids" that stand for the holder, the camera and its plug (metres, gripper's frame). ``tilt``:
    ``LEANING`` or ``STRAIGHT``."""
    c, mm, a = _CAMERA, 0.001, math.radians(tilt)
    lens = np.array(c["lens_mm"], float) * mm
    view = np.array([-math.sin(a), 0.0, math.cos(a)])           # where the lens looks
    wide = np.array([0.0, 1.0, 0.0])                            # the picture's wide side
    up = -np.cross(view, wide)                                  # away from the gripper: the fingers come in at the bottom of the picture
    up = up if up[0] > 0 else -up
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = np.cross(view, up), up, -view, lens
    s, g, end = c["camera"]["size_mm"], c["plug"], c["camera"]["bar_goes_toward_y"]
    off = c["camera"]["lens_off_middle_mm"]
    turned = np.column_stack([up, wide, np.cross(up, wide)])
    p, ring = g["size_mm"], c["collar"]["ring"]
    solids = [("camera", "box", lens - view * s["deep"] * mm / 2 + wide * end * off * mm, turned, np.array([s["high"], s["wide"], s["deep"]]) * mm, c["camera"]["mass_g"]),
              ("camera_plug", "box", lens - view * (s["deep"] - g["from_back_mm"]) * mm + wide * end * (off + s["wide"] / 2 + p["long"] / 2) * mm, turned,
               np.array([p["wide"], p["long"], p["thick"]]) * mm, 0.0),
              ("collar", "cylinder", np.array([0, 0, sum(ring["z_mm"]) / 2 * mm]), np.eye(3), np.array([ring["r_mm"], ring["z_mm"][1] - ring["z_mm"][0]]) * mm, ring["mass_g"])]
    for name, k in c["collar"]["boxes"].items():
        lo, hi = np.array([k["x_mm"], k["y_mm"], k["z_mm"]], float).T * mm
        solids.append((name, "box", (lo + hi) / 2, np.eye(3), hi - lo, k["mass_g"]))
    return {"T": T, "solids": solids}


LENS = mount()["T"]


def spec(tint=(0.45, 0.45, 0.47), camera: bool = True, drawn: bool = True, tilt: float = LEANING):
    """The arm as an MjSpec. ``tint``: the holder's colour. ``camera``: the holder and the camera are on, as ``tilt`` says (``mount``). ``drawn``
    False: only what collides."""
    import mujoco

    s = mujoco.MjSpec.from_file(XML)
    s.meshdir = os.path.join(HERE, "meshes")
    if camera:
        hand = next(b for b in s.bodies if b.name == HAND)
        link = hand.add_body(name="camera_link")
        T = mount(tilt)["T"]
        for name, shape, pos, R, size, grams in mount(tilt)["solids"]:
            box = shape == "box"
            g = link.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX if box else mujoco.mjtGeom.mjGEOM_CYLINDER, pos=list(pos), quat=quat(R),
                              size=list(size / 2) if box else [size[0], size[1] / 2, 0.0])
            g.mass, g.contype, g.conaffinity, g.group = max(grams / 1000, 1e-3), 1, 1, SOLID
        if drawn:
            for parts, pos, R in ((HOLDER, np.zeros(3), np.eye(3)), (CAMERA, T[:3, 3] - T[:3, :3] @ LENS_IN_CAMERA, T[:3, :3])):
                for name, rgb in parts.items():
                    file = name + "_straight" * (name == "collar_front" and tilt == STRAIGHT)
                    s.add_mesh(name=name, file=os.path.join(HERE, "holder", file + ".obj"))
                    g = link.add_geom(name=name + " drawn", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, pos=list(pos), quat=quat(R))
                    g.rgba, g.mass, g.contype, g.conaffinity, g.group = [*(tint if rgb is None else rgb), 1.0], 0.0, 0, 0, DRAWN
    for g in list(s.geoms):
        if g.group == 1:                                     # the fingertips' drawn half, in a group of its own
            g.group = DRAWN
        elif g.group == 0 and g.type == mujoco.mjtGeom.mjGEOM_MESH:      # and their solid half
            g.group = SOLID
    if not drawn:
        for g in list(s.geoms):
            if g.group == DRAWN:
                s.delete(g)
    for a in s.actuators:
        if a.target in JOINTS:
            t = TORQUE[JOINTS.index(a.target)]
            a.forcerange = [-t, t]
        else:
            a.forcerange = [-GRIP_TORQUE, GRIP_TORQUE]
    return s
