"""Define the SO-101 manipulator model.

The MJCF is TheRobotStudio's ``Simulation/SO101/so101_new_calib.xml`` (SO-ARM100 repo, commit 141aea7,
Apache-2.0, license in ``assets/LICENSE``) with the real joint names and limits kept, so scripted joint motions
can run on the real arms through LeRobot. Our changes, all marked ``edwin_sim`` in ``assets/so101.xml``: the
palm and both jaws collide through boxes fitted to their meshes instead of their convex hulls. The arm
here is bare; ``edwin_sim`` adds the RealSense D435i and its printed bracket (``edwin_sim/so101_camera.py``).
"""

from __future__ import annotations

from typing import ClassVar

import torch

from dexsuite.core.components import IntegratedManipulatorModel
from dexsuite.core.registry import register_manipulator
from dexsuite.utils.models_utils import package_asset_path


@register_manipulator("so_101")
class SO101(IntegratedManipulatorModel):
    """Represent the SO-101 follower arm with its rotary single-jaw gripper."""

    model_path: str = package_asset_path(__package__, "so101.xml")
    dof: int = 6

    joint_names: ClassVar[list[str]] = [
        "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
    ]

    control_dofs_index: ClassVar[list[int]] = [0, 1, 2, 3, 4]

    root_link: str = "base"

    end_link: str = "gripper"

    # Folded, gripper pointing down near the base: leaves the table's centre clear.
    home_q: torch.Tensor = torch.tensor(
        [0.0, -1.70, 1.55, 1.10, 0.0],
        dtype=torch.float32,
    )

    builtin_gripper_dof: int = 1

    builtin_gripper_control_dofs_index: ClassVar[list[int]] = [5]
    builtin_gripper_root_link: str = "gripper"

    builtin_gripper_q_lo: torch.Tensor = torch.tensor([-0.1745], dtype=torch.float32)
    builtin_gripper_q_hi: torch.Tensor = torch.tensor([1.7453], dtype=torch.float32)
    builtin_gripper_home_q: torch.Tensor = torch.tensor([0.0], dtype=torch.float32)
    # Grasp point between the jaws, 14 mm above the fixed jaw's tip (gripper frame; the fingers point along -z).
    builtin_gripper_tcp_pose: torch.Tensor = torch.tensor(
        [0.0, 0.0, -0.090, 0.0, 0.0, 0.0],
        dtype=torch.float32,
    )
