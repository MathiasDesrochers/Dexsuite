"""Task 1 (the big peg) and task 2 (the flip block) of the P2P tasks spec, built from boxes for Genesis.

Each problem is their ``evaluation.problems.Problem`` in spirit: an object, a receptive fixture and the
insertion subgoals in the fixture's frame (their ``make_pre_insert_sequence``: a pre-insert pose 5 cm above
the final pose, then the final pose). Fixtures are generated URDFs of boxes only (tasks spec 1: "Holes and
pockets are built from boxes, never meshes"), their root at the centre of the fixture's footprint on the
table top (so ``hole_z_offset`` is 0).

Masses (12-05, tasks spec 1): each object weighs its print (PLA, 0.8 mm shell, 15 % infill), with a solid
inertia at that effective density: the peg about 87 g, the flip block about 79 g (128 and 115 g at 400 kg/m^3
before).

Task 1 (tasks spec 3): a 160 x 50 x 40 mm peg (x long), printed -> 87 g, inserted long axis down 50 mm
deep with their canonical insert pose (body +x pointing down: -90 deg about y). The hole: a 10 mm base
plate and four walls 50 mm tall and 30 mm thick around an opening of (40 + 2t) mm along x by (50 + 2t) mm
along y (the peg's section once turned: its body z along x, its body y along y), t = 10, 4, 2 mm per side.
At the final pose the peg's bottom rests on the base plate, so its centre is 10 + 80 = 90 mm above the root.

Task 2 (tasks spec 4): a stepped block, base 120 x 60 x 30 mm with a 60 x 60 x 20 mm step on top of its +x
half (120 x 60 x 50 overall), printed -> 79 g, body origin at the base box's centre. Its pocket: a fixture
60 mm tall with a 10 mm base plate, a 30 mm recess of (120 + 2t) x (60 + 2t) and, under the recess's -x
half, a (60 + 2t) x (60 + 2t) well 20 mm deeper; t = 4 mm. The goal is the block step down with the step
in the well and its top flush with the fixture top: 180 deg about y in the fixture frame (the step, on the
block's +x, lands at -x), base centre at 45 mm. Step up it can't reach that pose.
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

Pose7 = tuple  # (x, y, z, qx, qy, qz, qw), xyzw as theirs

PRINT_INFILL = 0.15  # tasks spec 1: the task objects' infill (a slicer default)
INSERTION_SUCCESS_TOLERANCE = 0.01  # their default (evaluation.problems.DEFAULT_INSERTION_SUCCESS_TOLERANCE)


def make_pre_insert_sequence(final_pose: Pose7, pre_insert_offset: float = 0.05) -> tuple[Pose7, Pose7]:
    """Theirs (evaluation/problems/__init__.py), for a vertical insertion (direction (0, 0, -1))."""
    x, y, z, qx, qy, qz, qw = (float(v) for v in final_pose)
    return (x, y, z + pre_insert_offset, qx, qy, qz, qw), (x, y, z, qx, qy, qz, qw)


@dataclass
class Box:
    size: tuple  # full extents, m
    pos: tuple  # centre in the link frame, m


@dataclass
class P2PProblem:
    name: str
    object_boxes: list  # [Box]
    object_bbox: tuple  # overall extents (their object_scale * object_base_size)
    fixture_boxes: list  # [Box]
    insert_pose_rel_receptive: tuple
    start_mode: str = "play"  # "play": their Play reset (random orientation drop); "upright_yaw": flat, yaw in +-180
    insertion_success_tolerance: float = INSERTION_SUCCESS_TOLERANCE
    hole_z_offset: float = 0.0
    notes: dict = field(default_factory=dict)

    @property
    def object_volume(self) -> float:
        return sum(b.size[0] * b.size[1] * b.size[2] for b in self.object_boxes)

    @property
    def object_density(self) -> float:
        """The print's effective density (tasks spec 1) over the union of the object's boxes."""
        from ._blocks import printed_density

        return float(printed_density(union_area(self.object_boxes), self.object_volume, PRINT_INFILL))

    @property
    def object_mass(self) -> float:
        return self.object_volume * self.object_density


def union_area(boxes: list) -> float:
    """Outer surface of axis-aligned boxes that touch face to face without overlapping (the flip block's base
    and step): every box's area minus twice each touching face's shared patch."""
    area = sum(2 * (b.size[0] * b.size[1] + b.size[1] * b.size[2] + b.size[0] * b.size[2]) for b in boxes)
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            lo = [max(a.pos[k] - a.size[k] / 2, b.pos[k] - b.size[k] / 2) for k in range(3)]
            hi = [min(a.pos[k] + a.size[k] / 2, b.pos[k] + b.size[k] / 2) for k in range(3)]
            ext = [h - l for l, h in zip(lo, hi)]
            touching = [k for k in range(3) if abs(ext[k]) < 1e-9]
            if len(touching) == 1 and all(ext[k] > 1e-9 for k in range(3) if k != touching[0]):
                k = touching[0]
                area -= 2 * ext[(k + 1) % 3] * ext[(k + 2) % 3]
    return area


def _bigpeg_hole_boxes(t: float) -> list:
    ox, oy = 0.040 + 2 * t, 0.050 + 2 * t  # opening along x (peg body z), along y (peg body y)
    w, h, base = 0.030, 0.050, 0.010
    fx, fy = ox + 2 * w, oy + 2 * w  # footprint
    zc = base + h / 2
    return [
        Box((fx, fy, base), (0.0, 0.0, base / 2)),  # base plate
        Box((w, fy, h), (+(ox / 2 + w / 2), 0.0, zc)),  # +x wall
        Box((w, fy, h), (-(ox / 2 + w / 2), 0.0, zc)),  # -x wall
        Box((ox, w, h), (0.0, +(oy / 2 + w / 2), zc)),  # +y wall
        Box((ox, w, h), (0.0, -(oy / 2 + w / 2), zc)),  # -y wall
    ]


def _flip_pocket_boxes(t: float) -> list:
    rx, ry = 0.120 + 2 * t, 0.060 + 2 * t  # recess
    wx = 0.060 + 2 * t  # well length along x, under the recess's -x half
    w, top, base = 0.030, 0.060, 0.010
    recess_floor = top - 0.030  # 0.030
    fx, fy = rx + 2 * w, ry + 2 * w
    x_well_end = -rx / 2 + wx  # the well spans x in [-rx/2, x_well_end]
    filler_len = rx / 2 - x_well_end
    return [
        Box((fx, fy, base), (0.0, 0.0, base / 2)),  # base plate (the well's floor)
        Box((filler_len, ry, recess_floor - base), (x_well_end + filler_len / 2, 0.0, (base + recess_floor) / 2)),  # recess floor, +x part
        Box((w, fy, top - base), (+(rx / 2 + w / 2), 0.0, (base + top) / 2)),  # walls
        Box((w, fy, top - base), (-(rx / 2 + w / 2), 0.0, (base + top) / 2)),
        Box((rx, w, top - base), (0.0, +(ry / 2 + w / 2), (base + top) / 2)),
        Box((rx, w, top - base), (0.0, -(ry / 2 + w / 2), (base + top) / 2)),
    ]


_S2 = math.sqrt(0.5)
#: Their canonical peg insert orientation (body +x down), xyzw.
_PEG_DOWN_XYZW = (0.0, -_S2, 0.0, _S2)
#: Flip block goal orientation in the pocket frame: 180 deg about y, xyzw.
_FLIP_GOAL_XYZW = (0.0, 1.0, 0.0, 0.0)


def build_problems() -> dict:
    probs = {}
    peg = [Box((0.160, 0.050, 0.040), (0.0, 0.0, 0.0))]
    for t_mm in (10, 4, 2):
        t = t_mm / 1000.0
        final = (0.0, 0.0, 0.010 + 0.080) + _PEG_DOWN_XYZW
        probs[f"bigpeg.tol{t_mm}mm"] = P2PProblem(
            name=f"bigpeg.tol{t_mm}mm",
            object_boxes=peg,
            object_bbox=(0.160, 0.050, 0.040),
            fixture_boxes=_bigpeg_hole_boxes(t),
            insert_pose_rel_receptive=make_pre_insert_sequence(final),
            notes={"opening_mm": (40 + 2 * t_mm, 50 + 2 * t_mm), "depth_mm": 50},
        )
    block = [Box((0.120, 0.060, 0.030), (0.0, 0.0, 0.0)), Box((0.060, 0.060, 0.020), (0.030, 0.0, 0.025))]
    final = (0.0, 0.0, 0.045) + _FLIP_GOAL_XYZW
    probs["flipblock.tol4mm"] = P2PProblem(
        name="flipblock.tol4mm",
        object_boxes=block,
        object_bbox=(0.120, 0.060, 0.050),
        fixture_boxes=_flip_pocket_boxes(0.004),
        insert_pose_rel_receptive=make_pre_insert_sequence(final),
        start_mode="upright_yaw",
        notes={"recess_mm": (128, 68, 30), "well_mm": (68, 68, 20)},
    )
    return probs


PROBLEMS = build_problems()


# -- URDF writers -------------------------------------------------------------------------------------------


def _box_xml(b: Box) -> str:
    return (
        f'<collision><origin xyz="{b.pos[0]} {b.pos[1]} {b.pos[2]}" rpy="0 0 0"/>'
        f'<geometry><box size="{b.size[0]} {b.size[1]} {b.size[2]}"/></geometry></collision>'
        f'<visual><origin xyz="{b.pos[0]} {b.pos[1]} {b.pos[2]}" rpy="0 0 0"/>'
        f'<geometry><box size="{b.size[0]} {b.size[1]} {b.size[2]}"/></geometry></visual>'
    )


def _inertial(boxes: list, density: float):
    ms = [density * b.size[0] * b.size[1] * b.size[2] for b in boxes]
    m = sum(ms)
    com = [sum(mi * b.pos[k] for mi, b in zip(ms, boxes)) / m for k in range(3)]
    ixx = iyy = izz = 0.0
    for mi, b in zip(ms, boxes):
        lx, ly, lz = b.size
        dx, dy, dz = (b.pos[k] - com[k] for k in range(3))
        ixx += mi * (ly * ly + lz * lz) / 12 + mi * (dy * dy + dz * dz)
        iyy += mi * (lx * lx + lz * lz) / 12 + mi * (dx * dx + dz * dz)
        izz += mi * (lx * lx + ly * ly) / 12 + mi * (dx * dx + dy * dy)
    return m, com, (ixx, iyy, izz)


def write_urdf(name: str, boxes: list, out_dir: str | None = None, density: float | None = None) -> str:
    """One link of boxes; with a density, its exact composite inertial (as their generate_objects does)."""
    out_dir = out_dir or os.path.join(os.environ.get("TMPDIR", tempfile.gettempdir()), "p2p_urdf")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    body = "".join(_box_xml(b) for b in boxes)
    if density is not None:
        m, com, (ixx, iyy, izz) = _inertial(boxes, density)
        body += (
            f'<inertial><origin xyz="{com[0]} {com[1]} {com[2]}" rpy="0 0 0"/><mass value="{m}"/>'
            f'<inertia ixx="{ixx}" iyy="{iyy}" izz="{izz}" ixy="0" ixz="0" iyz="0"/></inertial>'
        )
    else:
        body += '<inertial><mass value="10.0"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>'
    xml = f'<?xml version="1.0"?>\n<robot name="{name}"><link name="{name}_root">{body}</link></robot>\n'
    path = os.path.join(out_dir, f"{name}_{os.getpid()}.urdf")
    with open(path, "w") as fh:
        fh.write(xml)
    return path
