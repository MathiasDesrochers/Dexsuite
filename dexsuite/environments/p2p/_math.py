"""Quaternion helpers, wxyz, written to match ``isaaclab.utils.math`` (the functions their task code calls)."""

from __future__ import annotations

import torch


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product q1 * q2 (wxyz), as isaaclab.utils.math.quat_mul."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate v by q (wxyz), as isaaclab.utils.math.quat_apply."""
    shape = v.shape
    q = q.reshape(-1, 4)
    v = v.reshape(-1, 3)
    xyz = q[:, 1:]
    t = xyz.cross(v, dim=-1) * 2
    return (v + q[:, 0:1] * t + xyz.cross(t, dim=-1)).view(shape)


def quat_apply_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return quat_apply(quat_conjugate(q), v)


def quat_from_angle_axis(angle: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    theta = (angle / 2).unsqueeze(-1)
    xyz = torch.nn.functional.normalize(axis, dim=-1) * theta.sin()
    return torch.cat((theta.cos(), xyz), dim=-1)


def random_orientation(num: int, device) -> torch.Tensor:
    """Uniform random rotations, as isaaclab.utils.math.random_orientation (normalised 4-d Gaussian)."""
    return torch.nn.functional.normalize(torch.randn((num, 4), device=device, dtype=torch.float32), dim=-1)


def to_xyzw(q_wxyz: torch.Tensor) -> torch.Tensor:
    """isaaclab.utils.math.convert_quat(q, to="xyzw")."""
    return torch.roll(q_wxyz, shifts=-1, dims=-1)


def quat_angle_deg(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Angle (degrees) of the rotation between q1 and q2."""
    d = (q1 * q2).sum(-1).abs().clamp(max=1.0)
    return torch.rad2deg(2.0 * torch.acos(d))
