"""The shared table: where the 4 SO-101 stand, the centre zone, the supply slots, the colours.

Every number here is chosen from what model_check measured on the SO-101 in sim (shots/model/model_check.json):
- top-down grasp reach about 0.26 m from the shoulder_pan axis at the boards' height, nothing above
  0.09 m over the arm's own base, so each arm stands on a riser and the boards sit in its best zone;
- useful grasp width 20 to 35 mm: cubes are 22 mm;
- jaws need about 14 mm (fixed side) and 15 mm (moving side, opened 3 mm) beside a piece: spots 40 mm apart;
- the other arms' risers and shoulders, and a carrying gripper, need room: the arms stand
  0.165 m from the centre (closer, a gripper working the grid's outer row hit the next arm's shoulder in sim).

World frame: the table top is z = 0, its centre the origin. The ``scene`` view (clips) is from the -y side, so arm 1 is
at the image's bottom edge and the ids go clockwise as seen from above: 1 at -y, 2 at -x, 3 at +y, 4 at +x.
"""

from __future__ import annotations

import math

import numpy as np

TABLE_SIZE = 0.62          # m, square table
TABLE_THICK = 0.03
RISER_H = 0.13             # m, each arm's base stands on a riser this high
RISER_SIZE = (0.13, 0.11)  # m, along the arm, across
D_ARM = 0.165              # m, table centre to each arm's shoulder_pan axis
PAN_OFFSET = 0.0388        # m, base origin to the shoulder_pan axis (so101.xml, measured in model_check)

PITCH = 0.040              # m, spot pitch on the shape grid
CUBE = 0.022               # m, cube side
# Sizes the scene builders ask of a layout: the marks on the table, a blocking tile, the tic-tac-toe boards.
SIZES = {"spot_mark": 0.032, "slot_mark": 0.030, "tile": (0.030, 0.030, 0.004), "ttt_pitch": {3: 0.045, 4: 0.045},
         "cell_mark": {3: 0.040, 4: 0.040}, "board_rim": 0.012}

ARM_DIRS = {1: (0.0, -1.0), 2: (-1.0, 0.0), 3: (0.0, 1.0), 4: (1.0, 0.0)}

# The moves are scripted: what counts is where everything is in the world, not what a camera sees (each arm carries one,
# ``so101_camera.py``). Two fixed cameras watch the table and film the demo: Intel RealSense D435i colour streams (datasheet 69 x 42 deg,
# 1920 x 1080 at most) on tripods beside the table. ``pos``: the colour lens (m); ``lookat``: the point of the table
# its image centre looks at. PROVISIONAL, NOT MEASURED: the two poses below are placeholders until
# ``python -m edwin_sim.camcover --search`` has run (S1d stopped before it did). Do not build from them.
CAM_FOV_H, CAM_FOV_V = 69.0, 42.0
CAM_RES = (1920, 1080)
SCENE_CAMERAS = {
    "cam_a": {"pos": (-0.424, -0.424, 0.85), "lookat": (0.0, 0.0, 0.03)},
    "cam_b": {"pos": (0.424, 0.424, 0.85), "lookat": (0.0, 0.0, 0.03)},
}
# A proposal for 4 printed markers (AprilTags, square, this side) flat on the table, for the real cameras to find the
# table's frame: the free strip outside the supply corners. Centres (m). No detection code here.
MARKER_SIZE = 0.040
MARKERS = {"tag0": (-0.277, -0.277), "tag1": (-0.277, 0.277), "tag2": (0.277, 0.277), "tag3": (0.277, -0.277)}
LOOK = {      # colours; slot: None = a pale tint of the owner's pieces
    "floor": (0.32, 0.33, 0.35), "spot": (0.70, 0.70, 0.68), "target": (0.55, 0.80, 0.55), "slot": None,
    "rack": (0.30, 0.45, 0.85), "rack_wall": (0.30, 0.45, 0.85, 0.35),
}
VIEWS = {     # the pictures' cameras: high and steep, so arm 1's upright home body doesn't hide the board
    "scene": {"pos": (0.0, -0.36, 1.18), "lookat": (0.0, -0.01, 0.0), "fov": 40},
    "top": {"pos": (0.0, 0.0, 1.30), "lookat": (0.0, 0.0, 0.0), "up": (0.0, 1.0, 0.0), "fov": 28},
}
TEAMS_DEFAULT = {"A": [1, 3], "B": [2, 4]}

# Home: upright over the riser, gripper up and back; nothing more than 0.042 m in front of the pan axis and
# no self-contact (searched on the collision shapes: tighter folds make the shoulder, upper arm and wrist hulls
# overlap in Genesis, and the arm jams).
HOME_Q = np.array([0.0, -1.50, 0.90, -1.55, 0.0, 0.0])

COLORS = {
    "red": (0.85, 0.15, 0.12), "blue": (0.15, 0.35, 0.85), "green": (0.15, 0.65, 0.25),
    "yellow": (0.95, 0.80, 0.10), "orange": (0.95, 0.50, 0.10), "purple": (0.55, 0.25, 0.70),
    "white": (0.92, 0.92, 0.90), "black": (0.12, 0.12, 0.12), "wood": (0.78, 0.62, 0.40),
}
ARM_COLORS = {1: "red", 2: "blue", 3: "green", 4: "yellow"}
TEAM_COLORS = {"A": "red", "B": "blue"}


def arm_pan_xy(arm: int) -> np.ndarray:
    d = np.array(ARM_DIRS[arm])
    return d * D_ARM


def arm_base_pose(arm: int):
    """(pos (3,), yaw rad) of the arm's base origin; the arm faces the table centre."""
    d = np.array(ARM_DIRS[arm])
    pos = np.r_[d * (D_ARM + PAN_OFFSET), RISER_H]
    yaw = math.atan2(-d[1], -d[0])
    return pos, yaw


def riser_pose(arm: int):
    d = np.array(ARM_DIRS[arm])
    c = d * (D_ARM + PAN_OFFSET - 0.005)
    size = (RISER_SIZE[0], RISER_SIZE[1], RISER_H) if abs(d[0]) > 0.5 else (RISER_SIZE[1], RISER_SIZE[0], RISER_H)
    return np.r_[c, RISER_H / 2.0], size


def arm_frame(arm: int, forward: float, lateral: float) -> np.ndarray:
    """World (x, y) of a point ``forward`` toward the centre and ``lateral`` to the arm's left of its pan axis."""
    d = np.array(ARM_DIRS[arm])
    f = -d                      # toward the centre
    left = np.array([-f[1], f[0]])
    return arm_pan_xy(arm) + forward * f + lateral * left


def grid(n: int, pitch: float = PITCH, center=(0.0, 0.0)):
    """Spots of an n x n grid: dict id -> (x, y). Rows A.. from -y to +y, columns 1.. from -x to +x."""
    out = {}
    off = (n - 1) / 2.0
    for r in range(n):
        for c in range(n):
            x = center[0] + (c - off) * pitch
            y = center[1] + (r - off) * pitch
            out[f"{chr(ord('A') + r)}{c + 1}"] = (x, y)
    return out


def corner_slots(pitch: float = 0.045, inner: float = 0.135):
    """Supply slots: a 3 x 3 block in each table corner, split between the corner's two arms.

    A slot belongs to the arm for which it lies to the side and in front (the shoulder_pan reaches +-110 deg, so
    slots behind an arm's pan line are out of its reach); the diagonal ones are shared out so each arm has 9.
    Returns dict arm -> list of (x, y).
    """
    out = {a: [] for a in ARM_DIRS}
    vals = [inner, inner + pitch, inner + 2 * pitch]
    # corners and the two arms that share each: (sx, sy), arm on the y axis, arm on the x axis
    corners = [((-1, -1), 1, 2), ((-1, 1), 3, 2), ((1, 1), 3, 4), ((1, -1), 1, 4)]
    for k, ((sx, sy), ay, ax) in enumerate(corners):
        diag = []
        for i, u in enumerate(vals):
            for j, v in enumerate(vals):
                x, y = sx * u, sy * v
                if u > v:          # farther along x: lateral-front for the arm on the y axis
                    out[ay].append((x, y))
                elif v > u:
                    out[ax].append((x, y))
                else:
                    diag.append((x, y))
        # 3 diagonal slots per corner: alternate which arm gets two
        first, second = (ay, ax) if k % 2 == 0 else (ax, ay)
        out[first] += [diag[0], diag[2]]
        out[second] += [diag[1]]
    return out


def place_reach_ok(arm: int, xy) -> bool:
    """Cheap pre-filter: inside the pan's +-110 deg and the measured top-down radius (0.04 to 0.26 m)."""
    p = np.asarray(xy) - arm_pan_xy(arm)
    f = -np.array(ARM_DIRS[arm])
    r = float(np.linalg.norm(p))
    ang = math.degrees(math.acos(np.clip(np.dot(p, f) / max(r, 1e-9), -1, 1)))
    return 0.04 <= r <= 0.262 and ang <= 110.0


# Keep-out of an arm standing at home, seen from above: its shoulder (and the riser under it) within this radius
# of the pan axis, plus the riser's box. Used to pick a grasp yaw and carrying path that keep clear.
KEEP_R = 0.05


def other_axes(arm: int):
    return [arm_pan_xy(a) for a in ARM_DIRS if a != arm]


def riser_rects(exclude: int | None = None):
    """(center xy, half sizes) of the risers, as rectangles seen from above."""
    out = []
    for a in ARM_DIRS:
        if a == exclude:
            continue
        c, size = riser_pose(a)
        out.append((np.asarray(c[:2]), np.array([size[0] / 2, size[1] / 2])))
    return out


def rect_dist(p, c, h):
    """Signed distance from 2D point p to an axis-aligned rectangle (negative inside)."""
    d = np.abs(np.asarray(p) - c) - h
    out = np.linalg.norm(np.maximum(d, 0.0))
    return float(out if out > 0 else max(d[0], d[1]))
