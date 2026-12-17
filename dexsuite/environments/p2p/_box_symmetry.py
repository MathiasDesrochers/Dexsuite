"""Play2Perfect-LEAP, decision 20 (the code review, section 1.2), the Genesis port's copy of lane TI's rule
(p2p/train-isaac 42a215d, isaacsimenvs/tasks/play/utils/box_symmetry.py): a plain box has 4 poses that look the same
(itself and its half-turns about its own three axes), but the goal's keypoints, compared index by index, accept only one.
With ``box_symmetry`` on, envs whose object is a plain box (exactly one box: the block set and the big peg, not the
stepped flip block) take, for the keypoint distance (reward, success) and for ``keypoints_rel_goal``, the nearest of the
goal's 4 equal poses (the max over keypoints, as the env's distance). wxyz quaternions, as the port's _math.
"""

from __future__ import annotations

import torch

from ._math import quat_apply, quat_mul

#: wxyz: identity, then the half-turns about the box's own x, y and z (right-multiplied onto the goal's rotation).
BOX_HALF_TURNS = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def keypoints(pos: torch.Tensor, rot: torch.Tensor, kp_offsets: torch.Tensor) -> torch.Tensor:
    """(N, K, 3) keypoints of poses (N, 3), (N, 4) wxyz with object-frame offsets (N, K, 3) (P2PPlayEnv._keypoints_world)."""
    n, k, _ = kp_offsets.shape
    rot_r = rot.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
    return pos.unsqueeze(1) + quat_apply(rot_r, kp_offsets.reshape(-1, 3)).reshape(n, k, 3)


def nearest_goal_rot(obj_pos, obj_rot, goal_pos, goal_rot, kp_offsets, mask):
    """The goal's rotation, replaced where ``mask`` is true by the one of its 4 equal poses whose keypoints are nearest
    the object's. mask None: the goal's rotation unchanged (the option off)."""
    if mask is None:
        return goal_rot
    obj_kp = keypoints(obj_pos, obj_rot, kp_offsets)
    dists, rots = [], []
    for q in BOX_HALF_TURNS:
        r = quat_mul(goal_rot, torch.tensor(q, device=goal_rot.device, dtype=goal_rot.dtype).expand_as(goal_rot))
        dists.append(torch.norm(obj_kp - keypoints(goal_pos, r, kp_offsets), dim=-1).max(dim=-1).values)
        rots.append(r)
    k = torch.stack(dists, dim=1).argmin(dim=1)
    near = torch.stack(rots, dim=1)[torch.arange(goal_rot.shape[0], device=goal_rot.device), k]
    return torch.where(mask.unsqueeze(-1), near, goal_rot)
