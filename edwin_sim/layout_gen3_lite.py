"""The shared table for 4 Kinova Gen3 lite: where the arms stand, the boards, the supply slots, the pieces' sizes.
The same names as ``layout.py`` (the SO-101's), so the scene builders take either.

World frame: the table top is z = 0, its centre the origin; arm 1 at -y, 2 at -x, 3 at +y, 4 at +x.

What sets the sizes (``gen3lite.py``, ``gen3lite_plan.py``; the results doc has the measurements):
- pointing straight down with the fingertips at the table, the gripper reaches 0.16 to 0.51 m from the base's axis;
  over the Connect Four rack (0.23 m) only to 0.45 m;
- the fingers are up to 16 mm thick beside a 40 mm cube and open 6 mm a side: 68 mm from one cube to the next;
- the base's plate is about 110 mm across and its clamp slides over the table's edge: the edge is 60 mm behind the axis.
"""

from __future__ import annotations

import math

import numpy as np

from edwin_sim.layout import (ARM_COLORS, ARM_DIRS, COLORS, TEAM_COLORS, TEAMS_DEFAULT, grid as _grid,  # noqa: F401
                              rect_dist)  # noqa: F401

# On paper (plancheck, every other place taken), every arm reaches every place of the four boards and its own slots with
# the bases 300 to 335 mm from the centre, whether they stand straight on the table, on Kinova's plate (about 30 mm) or
# on the plate and its quick connect (about 60 mm). At 290 on a plate the shape board's A3 is lost, at 340
# straight on the table the rack's c7.
D_ARM = 0.32               # m, table centre to each arm's base axis (joint 1)
BASE_Z = 0.0               # m, the base's underside above the table (0: straight on the table)
EDGE = 0.06                # m, the table's edge behind the base's axis
TABLE_SIZE = 2 * (D_ARM + EDGE)
TABLE_THICK = 0.03

PITCH = 0.068              # m, spot pitch on the shape grid
CUBE = 0.040               # m, cube side
SLOT_INNER = 0.210         # m, the supply slots' first row and column, from the table's middle lines

# Home: folded back, the elbow behind the base, the hand over the shoulder. Searched on the collision shapes with the
# camera on: nothing more than 50 mm in front of the base's axis or 90 mm to its side, 12 mm between any two links.
HOME_Q = np.array([0.0, 0.915, 2.25, 1.44, 2.399, 1.468])

SIZES = {
    "spot_mark": 0.056, "slot_mark": 0.052, "tile": (0.052, 0.052, 0.006),
    "ttt_pitch": {3: 0.110, 4: 0.085}, "cell_mark": {3: 0.102, 4: 0.077}, "board_rim": 0.012,
}

# Colours (S5c's asks, for a clear picture): nothing on the table has an arm's or a team's colour but the pieces.
LOOK = {"floor": (0.85, 0.85, 0.86), "spot": (0.74, 0.74, 0.73), "target": (0.74, 0.60, 0.90), "slot": (0.80, 0.80, 0.79),
        "rack": (0.52, 0.55, 0.60, 0.40), "rack_wall": (0.70, 0.73, 0.78, 0.0)}

# Connect Four: discs of 36 mm, 18 thick, in a rack on the table's diagonal.
C4 = {
    "cols": 7, "rows": 6,
    "disc_d": 0.036, "disc_t": 0.018,
    "cell_w": 0.042, "sep": 0.004, "gap": 0.024, "wall_t": 0.004, "base_h": 0.010, "top_margin": 0.004,
    "angle_deg": 45.0,
    "foot": (0.030, 0.14, 0.008),          # along the rack, across, high
    "chock": (0.020, 0.004, 0.008, 0.0194),  # along the disc's axis, thick, high, middle's distance from the disc's
    # Which waiting places (0-based indices into corner_slots) hold discs first: omits inner slot 4 (arms 1, 3) and 5
    # (arms 2, 4) that stood behind the rack's far end column, mirroring arms 2 and 4 about the rack's diagonal (S5c).
    "supply_slots": {
        "1": [0, 1, 2, 4, 6, 8, 3, 5, 7],
        "2": [0, 1, 2, 3, 5, 7, 4, 6, 8],
        "3": [0, 1, 2, 4, 6, 8, 3, 5, 7],
        "4": [0, 1, 2, 3, 5, 7, 4, 6, 8],
    },
}

# A disc waits with its flat side to its arm, so the hand comes with its camera to the side, never over the rack or
# toward the arm's own base.
DISCS_FACE_ARM = True

SCENE_CAMERAS: dict = {}                   # no fixed cameras yet (the arms carry theirs)
MARKERS: dict = {}
# The scene view looks over arm 1 folded at home (0.50 m high), so it hides none of the board.
VIEWS = {"scene": {"pos": (0.0, -0.40, 1.80), "lookat": (0.0, -0.03, 0.0), "fov": 36},
         "top": {"pos": (0.0, 0.0, 2.05), "lookat": (0.0, 0.0, 0.0), "up": (0.0, 1.0, 0.0), "fov": 28}}


def arm_pan_xy(arm: int) -> np.ndarray:
    return np.array(ARM_DIRS[arm]) * D_ARM


def arm_base_pose(arm: int):
    """(pos (3,), yaw) of the arm's base; the arm faces the table's centre."""
    d = np.array(ARM_DIRS[arm])
    return np.r_[d * D_ARM, BASE_Z], math.atan2(-d[1], -d[0])


def arm_frame(arm: int, forward: float, lateral: float) -> np.ndarray:
    d = np.array(ARM_DIRS[arm])
    f = -d
    return arm_pan_xy(arm) + forward * f + lateral * np.array([-f[1], f[0]])


def grid(n: int, pitch: float | None = None, center=(0.0, 0.0)):
    return _grid(n, PITCH if pitch is None else pitch, center)


def corner_slots(pitch: float | None = None, inner: float | None = None):
    """Supply slots, 9 an arm, the same for the four seats: {arm: [(x, y), ...]}.

    Seen from an arm: a row of 7 along the board's near side (one on each side of the middle, then out to the corners;
    the corner's own slot goes to the arm that has it on its left), then one more behind it at each end. Filled in the order
    its camera sees them best together with the board (S5c): the two ends of the row, half hidden by the open fingers,
    come after the five others, then the two behind."""
    p, i = pitch or PITCH, inner or SLOT_INNER
    row = [(-i, 0), (-i - p, 0), (i + p, 0), (-i + p, 0), (i - p, 0), (-i - 2 * p, 0), (i + 2 * p, 0),
           (-i - 2 * p, p), (i + 2 * p, p)]                       # (to the arm's left (-) or right, behind the row)
    out = {}
    for a, d in ARM_DIRS.items():
        d = np.array(d, float)                                    # from the centre to the arm
        right = np.array([-d[1], d[0]])                           # the arm's right hand, facing the centre
        out[a] = [tuple(float(x) for x in d * (i + back) + right * side) for side, back in row]
    return out


def place_reach_ok(arm: int, xy) -> bool:
    """Cheap filter before any reach table: inside the straight-down reach at the table's height."""
    return 0.165 <= float(np.linalg.norm(np.asarray(xy) - arm_pan_xy(arm))) <= 0.505
