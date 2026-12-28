"""Write ``edwin_sim/layout_real_gen3_lite.json``: where everything stands on the real table of the Gen3 lite arms.

    python -m edwin_sim.layout_real_gen3

The numbers come from the scenes themselves (``layout_gen3_lite.py`` through the scene builders), in mm: change the
layout, not the json, and run this again.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

from edwin_sim import gen3lite as G
from edwin_sim import layout_gen3_lite as L
from edwin_sim.gen3lite_camera import camera_on_gripper
from edwin_sim.plancheck_gen3 import PaperTable

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "layout_real_gen3_lite.json")
BOARDS = ("shape", "tictactoe", "tictactoe4", "connect4")


def mm(*v):
    return [round(1000 * float(x), 1) + 0.0 for x in v]


def deg(q):
    return [round(math.degrees(float(x)), 1) + 0.0 for x in q]


def build() -> dict:
    tables = {s: PaperTable(s) for s in BOARDS}
    c = tables["connect4"].config["c4"]
    slots = {s: {k: mm(*p.xy) for k, p in t.places.items() if p.kind == "slot"} for s, t in tables.items()}
    if any(slots[s] != slots["shape"] for s in BOARDS):
        raise SystemExit("the supply slots differ from board to board: write them per board")
    arms = {}
    for a in L.ARM_DIRS:
        pos, yaw = L.arm_base_pose(a)
        arms[str(a)] = {"base_axis_xy": mm(*pos[:2]), "base_underside_z": mm(pos[2])[0], "faces_deg_from_x": deg([yaw])[0]}
    chock = c["chock"]
    return {
        "units": "mm, from the centre of the table's top surface; angles in degrees",
        "axes": {"x": "toward arm 4 (arm 2 is at -x)", "y": "toward arm 3 (arm 1 is at -y)", "z": "up from the table's top",
                 "seen_from_above": "arms 1, 2, 3, 4 go clockwise, starting at the bottom (-y)"},
        "table": {"size_xy": mm(L.TABLE_SIZE, L.TABLE_SIZE), "edge_behind_each_base_axis": mm(L.EDGE)[0]},
        "arms": arms,
        "how_to_place_a_base": "base_axis_xy is the axis of joint 1, the middle of the round base. faces_deg_from_x: the "
                               "way the arm reaches when joint 1 reads 0, turned from +x toward +y: always at the "
                               "table's centre. Check it with joint 1 at 0 before fixing a base for good. base_underside_z is 0 in the simulation (the base straight on the table). "
                               "On Kinova's plate, or its plate and quick connect, measure that height and put it in "
                               "layout_gen3_lite.BASE_Z: planned on paper, everything stays in reach up to 60 mm.",
        "home_joints_deg": deg(L.HOME_Q), "joints": G.JOINTS,
        "pieces": {"cube_side": mm(L.CUBE)[0], "disc_diameter": mm(c["disc_d"])[0], "disc_thickness": mm(c["disc_t"])[0]},
        "board_places_xy": {
            "shape": {k: mm(*p.xy) for k, p in tables["shape"].places.items() if p.kind == "spot"},
            "tictactoe": {k: mm(*p.xy) for k, p in tables["tictactoe"].places.items() if p.kind == "cell"},
            "tictactoe4": {k: mm(*p.xy) for k, p in tables["tictactoe4"].places.items() if p.kind == "cell"},
        },
        "board_pitch": {"shape": mm(L.PITCH)[0], "tictactoe": mm(L.SIZES["ttt_pitch"][3])[0],
                        "tictactoe4": mm(L.SIZES["ttt_pitch"][4])[0]},
        "connect4_column_tops_xyz": {k: mm(*p.xy, p.z) for k, p in tables["connect4"].places.items() if p.kind == "column"},
        "connect4_rack": {
            "centre_xy": [0.0, 0.0], "long_axis_deg_from_x": c["angle_deg"], "columns": c["cols"], "rows": c["rows"],
            "outer_length": mm(c["width"])[0], "height": mm(c["height"])[0], "column_pitch": mm(c["pitch"])[0],
            "column_inner_width": mm(c["cell_w"])[0], "divider_thickness": mm(c["sep"])[0],
            "inner_gap_between_walls": mm(c["gap"])[0], "wall_thickness": mm(c["wall_t"])[0],
            "floor_height": mm(c["base_h"])[0], "feet_along_across_high": mm(*c["foot"])},
        "supply_slots_xy": {str(a): {k: v for k, v in slots["shape"].items() if tables["shape"].places[k].owner == a}
                            for a in L.ARM_DIRS},
        "connect4_supply": {
            "how": "each disc stands on its edge between two small blocks, one at each end of its rim, its flat side to its "
                   "arm: axis along " + ", ".join(f"{'x' if tables['connect4'].places[f's{a}_1'].extra['axis_x'] else 'y'} "
                                                  f"for arm {a}" for a in L.ARM_DIRS),
            "block_along_axis": mm(chock[0])[0], "block_thickness": mm(chock[1])[0], "block_height": mm(chock[2])[0],
            "block_middle_from_disc_middle": mm(chock[3])[0]},
        "camera_on_the_gripper": {
            "frame": "gripper_base_link: z toward the fingertips, y the way the fingers open, x the camera's side",
            "lens_xyz": mm(*camera_on_gripper()["lens"]), "source": camera_on_gripper()["source"]},
    }


def main():
    with open(OUT, "w", newline="\n") as f:
        json.dump(build(), f, indent=1)
        f.write("\n")
    print(OUT)


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    main()
