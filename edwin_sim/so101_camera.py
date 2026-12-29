"""The SO-101 with its camera: an Intel RealSense D435i on the bracket printed for it, screwed to the gripper.

The scene setting ``arm_camera`` turns it on (the default for the SO-101) or off (the bare arm, ``so101.xml`` as it is).
Off, nothing here is used. The real arms' code (``edwin_real/so101``) plans with the bare arm.

    Table.build("shape")                       # the four arms carry their camera
    Table.build("shape", arm_camera=False)     # the bare arms

What is drawn and what collides are two things: the bracket's and the camera's own shapes are drawn (``meshes``), and
simple boxes collide. Every number is in the gripper body's frame (``gripper`` in ``so101.xml``: x across the
fingers, toward the moving one; y out of the side with the two nut pockets; z toward the wrist, the fingers along -z),
in metres, read from the bracket's design (28 Dec 2026), not measured on a printed one.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile

import numpy as np

from edwin_sim import meshes

HERE = os.path.dirname(os.path.abspath(__file__))
BRACKET_MESH = "so101_d435i_bracket.stl"       # in the gripper's frame, metres

TILT = math.radians(-20.0)                      # about x: the lens looks 20 deg toward the fingertips
CAMERA_POS = (0.0246, 0.0424, -0.0324)          # the middle of the camera's body
CAMERA_SIZE = (0.090, 0.025, 0.025)
CAMERA_KG, BRACKET_KG = 0.075, 0.026
BRACKET_COM = (0.0163, 0.0407, -0.0177)
PLUG_POS, PLUG_SIZE = (0.0625, 0.0, 0.0084), (0.035, 0.0185, 0.008)     # a straight USB plug, in the camera's own frame
PLATE_POS, PLATE_SIZE = (0.007, 0.027, -0.01825), (0.046, 0.006, 0.0235)
SHELF_POS, SHELF_SIZE = (0.01955, 0.0431, -0.0164), (0.0711, 0.0426, 0.0055)
BACK = np.array([0.0, 0.0, CAMERA_SIZE[2] / 2])   # the middle of the camera's back face, where the drawn one starts
# The colour lens, on the camera's front window (its front is -z of its own frame): over the middle between the fingers.
LENS_IN_CAMERA = BACK + meshes.LENS
FOV_V = 42.0                                    # deg, the colour picture's height (Intel: 69 x 42)

ORANGE = (0.95, 0.45, 0.10)
BODIES = ("wrist_d435i", "wrist_bracket")       # the two links the camera adds to the arm

# Seen from above with the fingers down: the camera, its plug and the bracket (then the two fingers, as for the bare arm).
_X0, _X1, _Y0, _Y1 = -0.0204, 0.1046, 0.024, 0.0635
FOOTPRINT = np.array([[_X0, _Y0], [_X0, _Y1], [_X1, _Y0], [_X1, _Y1], [(_X0 + _X1) / 2, _Y1], [_X0, (_Y0 + _Y1) / 2],
                      [_X1, (_Y0 + _Y1) / 2],
                      [-0.0195, -0.009], [-0.0195, 0.009], [0.030, -0.009], [0.030, 0.009]])
SIDE = math.atan2(0.0424, 0.042)                # the way the camera sticks out of the gripper, from +x


def on(config: dict | None) -> bool:
    """Whether a scene's arms carry the camera: the SO-101's do unless ``arm_camera`` is false."""
    from edwin_sim.robots import DEFAULT, robot_of

    return robot_of(config) == DEFAULT and bool((config or {}).get("arm_camera", True))


def reach_path(scene: str) -> str:
    """The reach table of a scene for the arm with its camera (planned, not driven)."""
    return os.path.join(HERE, "reach", "so_101_camera", f"{scene}.json")


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def lens_pose() -> np.ndarray:
    """(4, 4): the colour lens in the gripper's frame, as a picture's camera: x to the picture's right, y up, looking
    along -z."""
    R = rot_x(TILT)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(CAMERA_POS) + R @ np.asarray(LENS_IN_CAMERA)
    return T


def look_from(cam, arm) -> None:
    """Puts a Genesis camera at the lens of the camera ``arm`` carries, as its gripper is now."""
    from edwin_sim.so101 import quat_to_mat

    p, r = arm.grip_pose()
    G = np.eye(4)
    G[:3, :3], G[:3, 3] = quat_to_mat(r), p
    cam.set_pose(transform=G @ lens_pose())


def _v(x) -> str:
    return " ".join(f"{float(k):.6g}" for k in x)


def _bodies(rgb) -> str:
    """The camera and the bracket as MJCF bodies of the gripper. Genesis draws only the shapes that don't collide."""
    q = _v((math.cos(TILT / 2), math.sin(TILT / 2), 0.0, 0.0))
    half = lambda s: _v(np.asarray(s) / 2)
    solid = 'type="box" group="3" contype="1" conaffinity="1" mass="0"'
    seen = 'type="mesh" group="2" contype="0" conaffinity="0" mass="0"'
    drawn = "\n                  ".join(f'<geom name="{n} seen" {seen} mesh="{n}" pos="{_v(BACK)}" rgba="{_v(c)} 1"/>'
                                      for n, c in meshes.D435I.items())
    return f"""<body name="wrist_d435i" pos="{_v(CAMERA_POS)}" quat="{q}">
                  <inertial pos="0 0 0" mass="{CAMERA_KG}" diaginertia="1e-5 5.5e-5 5.5e-5"/>
                  <geom name="d435i_box" {solid} size="{half(CAMERA_SIZE)}"/>
                  <geom name="d435i_plug" {solid} pos="{_v(PLUG_POS)}" size="{half(PLUG_SIZE)}"/>
                  {drawn}
                </body>
                <body name="wrist_bracket" pos="0 0 0">
                  <inertial pos="{_v(BRACKET_COM)}" mass="{BRACKET_KG}" diaginertia="1.2e-5 1.4e-5 1.8e-5"/>
                  <geom name="bracket_plate" {solid} pos="{_v(PLATE_POS)}" size="{half(PLATE_SIZE)}"/>
                  <geom name="bracket_shelf" {solid} pos="{_v(SHELF_POS)}" quat="{q}" size="{half(SHELF_SIZE)}"/>
                  <geom name="so101_d435i_bracket seen" {seen} mesh="so101_d435i_bracket" rgba="{_v(rgb)} 1"/>
                </body>
                """


def model_path(rgb=ORANGE) -> str:
    """The arm's own model file with the camera and its bracket on the gripper, the bracket in colour ``rgb``. Written
    once to the temp folder (its name carries what's in it); returns the file's path."""
    from edwin_sim import so101

    src = os.path.abspath(so101.model_path())
    with open(src, encoding="utf-8") as f:
        xml = f.read()
    assets = os.path.join(os.path.dirname(src), "assets")
    files = {"so101_d435i_bracket": BRACKET_MESH, **{n: n + ".obj" for n in meshes.D435I}}
    near = lambda name: os.path.relpath(os.path.join(meshes.HERE, name), assets).replace("\\", "/")
    ours = "".join(f'\n    <mesh name="{n}" file="{near(f)}"/>' for n, f in files.items())
    for old, new in (('meshdir="assets"', f'meshdir="{assets.replace(chr(92), "/")}"'),
                     ("<!-- Link moving_jaw_so101_v1 -->", _bodies(rgb) + "<!-- Link moving_jaw_so101_v1 -->"),
                     ("<asset>", "<asset>" + ours)):
        assert xml.count(old) == 1, f"so101.xml changed: {old}"
        xml = xml.replace(old, new)
    d = os.path.join(tempfile.gettempdir(), f"edwin_sim_{os.getuid() if hasattr(os, 'getuid') else 'u'}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"so101_camera_{hashlib.sha1(xml.encode()).hexdigest()[:12]}.xml")
    if not os.path.exists(path):
        tmp = path + f".{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(xml)
        os.replace(tmp, path)
    return path
