"""Write ``edwin_sim/layout_real.json``: where everything is on the table, for the real build.

    python -m edwin_sim.layout_real

Everything comes from ``layout.py`` and ``scenes.C4``: change them, not the json, and run this again.
"""

from __future__ import annotations

import json
import math
import os

from edwin_sim import layout as L
from edwin_sim import scenes

HERE = os.path.dirname(os.path.abspath(__file__))


def mm(*v):
    return [round(1000 * float(x), 1) + 0.0 for x in v]


def build() -> dict:
    pitch, height, offs = scenes.c4_geometry()
    u, n = scenes.c4_frame()
    c = scenes.C4
    arms = {}
    for a in L.ARM_DIRS:
        pos, yaw = L.arm_base_pose(a)
        rc, size = L.riser_pose(a)
        arms[str(a)] = {
            "pan_axis_xy": mm(*L.arm_pan_xy(a)),
            "base_origin_xyz": mm(*pos),
            "faces_deg_from_x": round(math.degrees(yaw), 1),
            "riser_centre_xyz": mm(*rc),
            "riser_size_xyz": mm(*size),
        }
    board = {
        "shape_spots": {k: mm(*v) for k, v in L.grid(5).items()},
        "tictactoe_cells": {k: mm(*v) for k, v in L.grid(3, pitch=0.045).items()},
        "tictactoe4_cells": {k: mm(*v) for k, v in L.grid(4, pitch=0.045).items()},
        "connect4_column_tops_xyz": {f"c{i + 1}": mm(*(u * o), height) for i, o in enumerate(offs)},
    }
    return {
        "units": "mm, measured from the centre of the table's top surface",
        "axes": {
            "x": "toward arm 4 (arm 2 is at -x)",
            "y": "toward arm 3 (arm 1 is at -y)",
            "z": "up from the table top",
            "seen_from_above": "arms 1, 2, 3, 4 go clockwise, starting at -y",
        },
        "note": "pan_axis_xy is the axis of each arm's first motor (shoulder pan): the point to set on the real table. "
                "base_origin_xyz is the origin of the SO-101 model's base part.",
        "table": {"size_xy": mm(L.TABLE_SIZE, L.TABLE_SIZE), "thickness": mm(L.TABLE_THICK)[0]},
        "arms": arms,
        "home_joints_deg": [round(math.degrees(float(q)), 1) for q in L.HOME_Q],
        "cube_side": mm(L.CUBE)[0],
        "board_places_xy": board,
        "supply_slots_xy": {str(a): {f"s{a}_{k + 1}": mm(*xy) for k, xy in enumerate(sl)}
                            for a, sl in L.corner_slots().items()},
        "connect4_rack": {
            "centre_xy": [0.0, 0.0], "long_axis_deg_from_x": c["angle_deg"], "columns": c["cols"], "rows": c["rows"],
            "column_pitch": mm(pitch)[0], "column_inner_width": mm(c["cell_w"])[0], "inner_gap": mm(c["gap"])[0],
            "wall_thickness": mm(c["wall_t"])[0], "separator_thickness": mm(c["sep"])[0],
            "floor_height": mm(c["base_h"])[0], "height": mm(height)[0],
            "outer_length": mm(c["cols"] * pitch + c["sep"])[0],
            "disc_diameter": mm(c["disc_d"])[0], "disc_thickness": mm(c["disc_t"])[0],
        },
        "cameras": {cn: {"lens_xyz": mm(*cm["pos"]), "looks_at_xyz": mm(*cm["lookat"]),
                         "fov_deg_h_v": [L.CAM_FOV_H, L.CAM_FOV_V], "resolution": list(L.CAM_RES)}
                    for cn, cm in L.SCENE_CAMERAS.items()},
        "markers": {"proposal": "AprilTags flat on the table, the print to be picked", "side": mm(L.MARKER_SIZE)[0],
                    "centres_xy": {k: mm(*v) for k, v in L.MARKERS.items()}},
    }


def main():
    path = os.path.join(HERE, "layout_real.json")
    with open(path, "w", newline="\n") as f:
        json.dump(build(), f, indent=1)
        f.write("\n")
    print(path)


if __name__ == "__main__":
    main()
