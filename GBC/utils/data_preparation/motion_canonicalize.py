"""Remove frame-0 world yaw from a motion so the encoder latent is heading-invariant.

Body-local joint axis-angles (poses[..., 3:66]) are already invariant to a global
rotation; only the root orientation (poses[..., :3]) and translation carry world yaw.
"""

from __future__ import annotations

from typing import Tuple

import torch

from GBC.utils.base.math_utils import (
    angle_axis_to_quaternion,
    matrix_from_quat,
    quat_from_matrix,
    quat_inv,
    quaternion_to_angle_axis,
    yaw_quat,
)

# P5 canonical-FPS contract: pinned constant shared by all JEPA go/no-go rows.
# Matches unitree_g1.yaml base.fps; held constant across scratch/mae/jepa so
# temporal masks cover identical physical horizons.
CANONICAL_FPS: float = 20.0


def canonicalize_motion(poses: torch.Tensor, trans: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``poses (B,T,66)``, ``trans (B,T,3)`` -> yaw-canonicalized copies.

    Rotates the world frame by the inverse of frame-0 heading yaw. Body pose
    (``poses[..., 3:66]``) is returned unchanged.
    """
    orient_aa = poses[..., :3]
    q = angle_axis_to_quaternion(orient_aa)            # (B,T,4) wxyz
    M = matrix_from_quat(q)                             # (B,T,3,3)
    yq0 = yaw_quat(q[:, 0])                              # (B,4) frame-0 yaw-only
    M_inv = matrix_from_quat(quat_inv(yq0))             # (B,3,3) = R_z(-yaw0)
    M_canon = M_inv[:, None] @ M                         # (B,T,3,3)
    orient_canon = quaternion_to_angle_axis(quat_from_matrix(M_canon))
    trans_canon = torch.einsum("bij,btj->bti", M_inv, trans)
    poses_canon = poses.clone()
    poses_canon[..., :3] = orient_canon
    return poses_canon, trans_canon
