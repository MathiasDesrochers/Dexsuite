"""Franka Panda + LEAP right hand, built to the P2P robot spec.

Every number here comes from ``Master/Research/Projects/Play2Perfect-LEAP/01 - Docs/P2P robot spec.md``
(section in brackets). The robot itself is DexSuite's: ``franka`` (``panda_nohand.xml``) with the ``leap``
gripper on its ``leap`` adapter, built by ``ModularRobot`` exactly as ``ds.make(..., manipulator="franka",
gripper="leap")`` builds it. This module only sets the spec's values over the models' own.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# -- joints, by name (spec 1: Genesis orders DoFs breadth first, so never by index) -------------------
ARM_JOINTS: tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 8))
#: Policy-facing hand order: the MJCF's document order (index, middle, ring, thumb; each base to tip).
HAND_JOINTS: tuple[str, ...] = (
    "if_mcp", "if_rot", "if_pip", "if_dip",
    "mf_mcp", "mf_rot", "mf_pip", "mf_dip",
    "rf_mcp", "rf_rot", "rf_pip", "rf_dip",
    "th_cmc", "th_axl", "th_mcp", "th_ipl",
)
CANONICAL_JOINTS: tuple[str, ...] = ARM_JOINTS + HAND_JOINTS
NUM_JOINTS = len(CANONICAL_JOINTS)  # 23 (spec "In one minute")

# -- palm and fingertips (spec 6) ---------------------------------------------------------------------
PALM_LINK = "palm"
#: The palm centre the policy sees, in the ``palm`` body's frame (spec 6, changed 12-04 from lane I's
#: measurement): their own new-hand rule, the Sharpa's palm centre relative to the middle MCP carried onto
#: the LEAP. Not DexSuite's leap TCP (0, -0.035, 0.09), which sits 9 cm behind the palm.
PALM_CENTER_OFFSET = (-0.0408, -0.0272, -0.0380)
#: 4 fingertips, thumb last (spec 6).
FINGERTIP_LINKS: tuple[str, ...] = ("if_ds", "mf_ds", "rf_ds", "th_ds")
NUM_FINGERTIPS = len(FINGERTIP_LINKS)
#: Pad centres in each distal link's frame: the area-weighted centre of the tip mesh's palm-side faces
#: (normal within 45 deg of the link's -x), measured by scripts/p2p/check_robot.py on the convexified
#: tip meshes (lane D, D2). The overview compares them with lane I's (spec 6, to fill).
FINGERTIP_PAD_OFFSETS: tuple[tuple[float, float, float], ...] = (
    (-0.01084, -0.03341, 0.01424),  # if_ds  (measured 12-04, logs/d2_check_robot.json)
    (-0.01084, -0.03341, 0.01424),  # mf_ds
    (-0.01084, -0.03341, 0.01424),  # rf_ds
    (-0.01081, -0.04552, -0.01476),  # th_ds
)

# -- drives (spec 4) ------------------------------------------------------------------------------------
#: The arm's are the MJCF's actuators, read by Genesis as written (checked by check_robot.py).
ARM_KP_SPEC = (4500.0, 4500.0, 3500.0, 3500.0, 2000.0, 2000.0, 2000.0)
ARM_KV_SPEC = (450.0, 450.0, 350.0, 350.0, 200.0, 200.0, 200.0)
ARM_EFFORT_SPEC = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)
HAND_KP = 3.0
HAND_KV = 0.1
HAND_EFFORT = 0.23  # N m, an estimate (spec 4)
HAND_ARMATURE = 0.001
HAND_FRICTIONLOSS = 0.01

# -- training ranges (spec 3, "Training ranges", decision 13, 12-06) ------------------------------------------
#: What the policy may use, narrower than the maker's ranges (the MJCF's, kept as the hand's physical model): their rule
#: for the Sharpa (their *_restricted URDF). With the maker's ranges the LEAP's Isaac Play rode the limits into a claw.
#: Variant A: the pilots' (both sims). B (their +-2 deg side joints): the long runs' main line in both sims (decision 17,
#: 12-07; robot.hand_ranges=B).
_RANGES_A = {
    "mcp": (-0.1745, 1.5708), "rot": (-0.2618, 0.2618), "pip": (0.0, 1.7453), "dip": (0.0, 1.3963),
    "th_cmc": (-0.1745, 2.094), "th_axl": (-0.1745, 2.443), "th_mcp": (-0.5236, 1.90), "th_ipl": (0.0, 1.88),
}
HAND_TRAINING_RANGES: dict = {
    "A": {j: _RANGES_A[j] if j.startswith("th_") else _RANGES_A[j.split("_")[1]] for j in HAND_JOINTS},
    "B": {j: ((-0.0349, 0.0349) if j.endswith("_rot") else (_RANGES_A[j] if j.startswith("th_") else _RANGES_A[j.split("_")[1]]))
          for j in HAND_JOINTS},
}


def set_hand_training_ranges(solver, fl, variant: str | None) -> dict | None:
    """After scene.build(): the hand's joint ranges = the spec's training ranges (variant "A" or "B"; None or
    "maker" keeps the MJCF's). The env reads its ranges back from Genesis afterwards, so the joint limits, the action
    scaling, the observation scaling and the reset sampling all follow, as Isaac's URDF limits do there."""
    if variant in (None, "", "maker"):
        return None
    ranges = HAND_TRAINING_RANGES[variant]
    lo = torch.tensor([ranges[j][0] for j in HAND_JOINTS], dtype=torch.float32)
    hi = torch.tensor([ranges[j][1] for j in HAND_JOINTS], dtype=torch.float32)
    dofs = [fl.hand.dof_start + d for d in fl.hand_dofs]
    solver.set_dofs_limit(lo, hi, dofs_idx=dofs)
    return ranges


# -- default pose and base (spec 5, 6; filled 12-04 from lane I's reach search and IK, p2p/franka-leap 13cabb9) --
#: Palm down, its centre on the KUKA's palm centre at their default pose.
ARM_DEFAULT_Q = (-0.9077, -0.9044, -0.4547, -2.4091, -0.3525, 1.5582, -0.1140)
BASE_POS = (0.0, 0.4, 0.2)
BASE_QUAT = (1.0, 0.0, 0.0, 0.0)
#: The table-mounted base (spec 5-6, decision 10 amended 12-06; lane I step 11 at the overview's y = 0.55): on the table
#: top's height, facing the table's centre, yaw -90 deg (quat wxyz 0.70711, 0, 0, -0.70711), with its default arm pose
#: (joint margin 0.660 rad). For every launch from 12-07 on (the long runs, decision 17); the pilots keep the old base.
_S = 0.5 ** 0.5
TABLE_BASE_POS = (0.0, 0.55, 0.53)
TABLE_BASE_QUAT = (_S, 0.0, 0.0, -_S)
TABLE_ARM_DEFAULT_Q = (1.4779, 1.1025, -1.4798, -2.4115, 1.3064, 1.9718, -1.3369)
#: robot.base presets: (base_pos, base_quat, arm_default_q).
BASES = {
    "old": (BASE_POS, BASE_QUAT, ARM_DEFAULT_Q),
    "table": (TABLE_BASE_POS, TABLE_BASE_QUAT, TABLE_ARM_DEFAULT_Q),
}


def resolve_base(robot_cfg) -> None:
    """robot.base = "old" or "table" sets base_pos, base_quat and arm_default_q together; "" keeps the three fields as
    given (their defaults are the old base)."""
    name = getattr(robot_cfg, "base", "") or ""
    if not name:
        return
    if name not in BASES:
        raise KeyError(f"unknown robot.base {name!r}: one of {sorted(BASES)} or empty")
    pos, quat, q = BASES[name]
    robot_cfg.base_pos, robot_cfg.base_quat, robot_cfg.arm_default_q = tuple(pos), tuple(quat), tuple(q)


#: The interim values the port used before (DexSuite's home_q and the KUKA's base), kept for the D2 record.
ARM_HOME_Q_DEXSUITE = (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, -0.785)
BASE_POS_KUKA = (0.0, 0.8, 0.0)

# -- contact friction under Genesis' max(a, b) (spec 5) -----------------------------------------------
FRICTION_FINGERTIP = 1.0
FRICTION_ROBOT = 0.5
FRICTION_OBJECT = 0.5
FRICTION_TABLE = 0.5


@dataclass
class FrankaLeap:
    """Handles to the built robot and its index maps (canonical order <-> Genesis local DoFs)."""

    robot: object  # dexsuite ModularRobot
    arm: object  # Genesis entity (7 DoFs)
    hand: object  # Genesis entity (16 DoFs)
    arm_dofs: list[int]  # local DoF index of ARM_JOINTS[k]
    hand_dofs: list[int]  # local DoF index of HAND_JOINTS[k]
    palm_link_local: int
    tip_links_local: list[int]


#: What the hand collides with (lane G, G6, decision 21): "boxes", the MuJoCo Menagerie MJCF's 67 boxes and 4 tip meshes
#: (the default, every run before G6); "hulls", one convex hull per link, Isaac's shapes (the URDF's hulls that lane TI's
#: build_urdf.py writes, at the URDF's collision origins: right_hand_hulls.xml, scripts/p2p/g/make_leap_hulls.py).
HAND_COLLISIONS = ("boxes", "hulls")
#: Isaac's filter since decision 12 (12-06) also drops each finger's dip-mcp_joint (here md-bs): the hulls touch there,
#: the boxes never did. Applied with the hulls only.
HULL_EXTRA_FILTER: tuple[tuple[str, str], ...] = (("if_bs", "if_md"), ("mf_bs", "mf_md"), ("rf_bs", "rf_md"))


def hand_model_path(hand_collision: str = "boxes") -> str | None:
    """The LEAP MJCF for a hand-collision option (None: the gripper's own, the boxes)."""
    if hand_collision not in HAND_COLLISIONS:
        raise ValueError(f"hand_collision must be one of {HAND_COLLISIONS}, got {hand_collision!r}")
    if hand_collision == "boxes":
        return None
    from pathlib import Path

    from dexsuite.models.grippers.leap.leap import LeapRight

    return str(Path(LeapRight.model_path).with_name("right_hand_hulls.xml"))


def add_franka_leap(scene, n_envs: int, base_pos=BASE_POS, base_quat=BASE_QUAT, hand_collision: str = "boxes"):
    """Add DexSuite's franka + leap to an unbuilt scene, as ModularRobot builds it for ds.make."""
    from dexsuite.core.registry import GRIP_REG, MANIP_REG
    from dexsuite.core.robots.modular_robot import ModularRobot
    from dexsuite.options import ControllerOptions
    from dexsuite.utils import set_n_envs

    set_n_envs(n_envs)
    ctrl = ControllerOptions(name="joint_position", config={"normalized": False, "clip": False})
    gripper = GRIP_REG["leap"]()
    path = hand_model_path(hand_collision)
    if path is not None:
        gripper.model_path = path  # this instance only; the class keeps the boxes' MJCF
    return ModularRobot(
        manipulator=MANIP_REG["franka"](),
        gripper=gripper,
        arm_control_options=ctrl,
        gripper_control_options=ControllerOptions(name="joint_position", config={"normalized": False, "clip": False}),
        scene=scene,
        base_pos=tuple(base_pos),
        quat=tuple(base_quat),
    )


def _local_dof(entity, joint_name: str) -> int:
    joint = entity.get_joint(joint_name)
    idx = joint.dofs_idx_local
    return int(idx[0] if hasattr(idx, "__len__") else idx)


def finish_franka_leap(robot, hand_effort: float = HAND_EFFORT, hand_kp: float | None = None) -> FrankaLeap:
    """After scene.build(): install DexSuite's PD, then the spec's hand drives (spec 4). hand_effort: the torque cap on
    every hand joint (N m; robot.hand_effort_limit, decision 18's test round: 0.46 in its 'str' arm)."""
    robot.install_pd()
    arm, hand = robot.arm_ent, robot.hand_ent
    arm_dofs = [_local_dof(arm, j) for j in ARM_JOINTS]
    hand_dofs = [_local_dof(hand, j) for j in HAND_JOINTS]
    n = len(hand_dofs)
    kp = HAND_KP if hand_kp is None or hand_kp <= 0 else float(hand_kp)  # robot.hand_stiffness (decision 20); <= 0: the spec's
    hand.set_dofs_kp(torch.full((n,), kp), hand_dofs)
    hand.set_dofs_kv(torch.full((n,), HAND_KV), hand_dofs)
    hand.set_dofs_force_range(torch.full((n,), -float(hand_effort)), torch.full((n,), float(hand_effort)), hand_dofs)
    hand.set_dofs_armature(torch.full((n,), HAND_ARMATURE), hand_dofs)
    hand.set_dofs_frictionloss(torch.full((n,), HAND_FRICTIONLOSS), hand_dofs)
    names = [link.name for link in hand.links]
    return FrankaLeap(
        robot=robot,
        arm=arm,
        hand=hand,
        arm_dofs=arm_dofs,
        hand_dofs=hand_dofs,
        palm_link_local=names.index(PALM_LINK),
        tip_links_local=[names.index(n_) for n_ in FINGERTIP_LINKS],
    )


# -- self-collision (spec 5, decision 11) -----------------------------------------------------------------
#: The spec filters these hand bodies against the palm. Isaac merges link7, the attachment, the mount's spacer
#: and the LEAP palm into one body (panda_link7), so there they skip link7 and the spacer too. Genesis keeps
#: link7 and the spacer as bodies of their own: apply_spec_self_collision_filter() drops those pairs after the
#: build. The palm's own pairs are the MJCF's <exclude> list (right_hand.xml, set to the spec's on 12-05) and
#: Genesis' parent-child rule; the scene runs with enable_neutral_collision=True so that Genesis drops no other
#: pair (by default it drops every pair overlapping at qpos0: link7 against the three finger bases here).
PALM_FILTERED_BODIES: tuple[str, ...] = ("if_bs", "mf_bs", "rf_bs", "th_mp", "if_px", "mf_px", "rf_px", "th_bs", "th_px")


def apply_spec_self_collision_filter(solver, fl: FrankaLeap) -> list[tuple[str, str]]:
    """After scene.build(): drop link7's and the mount spacer's geom pairs with PALM_FILTERED_BODIES (spec 5,
    read in Isaac's merged palm body). Returns the link pairs dropped."""
    import numpy as np

    palm = fl.hand.links[fl.palm_link_local]
    merged = []
    li = palm.parent_idx  # the spacer (or link7's attachment when there is no spacer), then up to link7
    while li >= 0:
        link = solver.links[li]
        merged.append(link)
        if link.name == "link7" or link.entity is fl.arm and link.name.startswith("link"):
            break
        li = link.parent_idx
    targets = [fl.hand.get_link(n) for n in PALM_FILTERED_BODIES]
    info = solver.collider._collider_info
    table = np.asarray(solver.collider._collision_pair_idx).copy()
    dropped = []
    for a in merged:
        for b in targets:
            hit = False
            for ga in a.geoms:
                for gb in b.geoms:
                    i, j = min(ga.idx, gb.idx), max(ga.idx, gb.idx)
                    if table[i, j] >= 0:
                        table[i, j] = -1
                        hit = True
            if hit:
                dropped.append((a.name, b.name))
    if dropped:
        info.collision_pair_idx.from_numpy(table)
        solver.collider._collision_pair_idx = table
    return dropped


def apply_link_pairs_filter(solver, fl: FrankaLeap, pairs) -> list[tuple[str, str]]:
    """After scene.build(): drop every geom pair between the hand links named in `pairs` (e.g. HULL_EXTRA_FILTER).
    Returns the link pairs dropped."""
    import numpy as np

    info = solver.collider._collider_info
    table = np.asarray(solver.collider._collision_pair_idx).copy()
    dropped = []
    for na, nb in pairs:
        a, b = fl.hand.get_link(na), fl.hand.get_link(nb)
        hit = False
        for ga in a.geoms:
            for gb in b.geoms:
                i, j = min(ga.idx, gb.idx), max(ga.idx, gb.idx)
                if table[i, j] >= 0:
                    table[i, j] = -1
                    hit = True
        if hit:
            dropped.append((na, nb))
    if dropped:
        info.collision_pair_idx.from_numpy(table)
        solver.collider._collision_pair_idx = table
    return dropped


def set_contact_frictions(solver, fl: FrankaLeap) -> dict[str, int]:
    """Every geom 0.5 (robot, object, table, ground), then the fingertip links' geoms 1.0 (spec 5).

    Genesis takes max(a, b) per pair, so fingertip-object = 1.0, other robot-object = 0.5, object-table = 0.5,
    the pairs of their Play.yaml under PhysX's average (fingertips 1.5, the rest 0.5).
    """
    n = solver.n_geoms
    solver.set_geoms_friction(torch.full((n,), FRICTION_ROBOT), list(range(n)))
    tip_geoms = []
    for li in fl.tip_links_local:
        link = fl.hand.links[li]
        tip_geoms += [g.idx for g in link.geoms]
    solver.set_geoms_friction(torch.full((len(tip_geoms),), FRICTION_FINGERTIP), tip_geoms)
    return {"geoms": n, "fingertip_geoms": len(tip_geoms)}
