from __future__ import annotations

import unittest

import torch

from GBC.utils.base.math_utils import (
    angle_axis_to_quaternion, quaternion_to_angle_axis,
    matrix_from_quat, quat_from_matrix, quat_from_euler_xyz,
)
from GBC.utils.data_preparation.motion_canonicalize import canonicalize_motion


def _random_motion(b=2, t=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    poses = torch.zeros(b, t, 66)
    poses[..., :3] = 0.3 * torch.randn(b, t, 3, generator=g)   # root orient (aa)
    poses[..., 3:66] = 0.1 * torch.randn(b, t, 63, generator=g)  # body
    trans = torch.randn(b, t, 3, generator=g)
    return poses, trans


def _apply_world_yaw(poses, trans, phi):
    b = poses.shape[0]
    yaw = torch.full((b,), float(phi))
    zeros = torch.zeros(b)
    q_phi = quat_from_euler_xyz(zeros, zeros, yaw)              # (B,4) wxyz
    M_phi = matrix_from_quat(q_phi)                            # (B,3,3)
    q = angle_axis_to_quaternion(poses[..., :3])               # (B,T,4)
    M = matrix_from_quat(q)                                    # (B,T,3,3)
    M_rot = M_phi[:, None] @ M
    poses2 = poses.clone()
    poses2[..., :3] = quaternion_to_angle_axis(quat_from_matrix(M_rot))
    trans2 = torch.einsum("bij,btj->bti", M_phi, trans)
    return poses2, trans2


class TestCanonicalize(unittest.TestCase):
    def test_yaw_invariance(self):
        poses, trans = _random_motion()
        p_c, t_c = canonicalize_motion(poses, trans)
        for phi in (0.7, -2.1, 3.0):
            pr, tr = _apply_world_yaw(poses, trans, phi)
            pr_c, tr_c = canonicalize_motion(pr, tr)
            self.assertTrue(torch.allclose(p_c[..., :3], pr_c[..., :3], atol=1e-4),
                            f"orient not yaw-invariant at phi={phi}")
            self.assertTrue(torch.allclose(t_c, tr_c, atol=1e-4),
                            f"trans not yaw-invariant at phi={phi}")

    def test_body_pose_untouched(self):
        poses, trans = _random_motion()
        p_c, _ = canonicalize_motion(poses, trans)
        self.assertTrue(torch.allclose(p_c[..., 3:66], poses[..., 3:66]))

    def test_frame0_heading_zeroed(self):
        # After canonicalization, frame-0 root orientation has ~zero yaw.
        poses, trans = _random_motion()
        p_c, _ = canonicalize_motion(poses, trans)
        from GBC.utils.base.math_utils import yaw_quat
        q0 = angle_axis_to_quaternion(p_c[:, 0, :3])
        yq0 = yaw_quat(q0)
        # yaw-only quat ~ identity (w≈±1, z≈0)
        self.assertTrue(torch.allclose(yq0[:, 3].abs(), torch.zeros_like(yq0[:, 3]), atol=1e-3))


import numpy as np

from GBC.utils.data_preparation.motion_canonicalize import CANONICAL_FPS


class TestCanonicalFps(unittest.TestCase):
    def test_constant_value(self):
        self.assertEqual(CANONICAL_FPS, 20.0)  # matches unitree_g1.yaml base.fps

    def test_resample_aligns_length(self):
        from GBC_MUJICA.data_preparation.gbc_retargeting.amass_sequence10_dataset import (
            resample_motion_arrays,
        )
        poses = np.random.randn(120, 66).astype(np.float32)
        trans = np.random.randn(120, 3).astype(np.float32)
        p2, t2 = resample_motion_arrays(poses, trans, source_fps=120.0, target_fps=CANONICAL_FPS)
        self.assertEqual(p2.shape[0], t2.shape[0])
        self.assertAlmostEqual(p2.shape[0], int(round(120 * CANONICAL_FPS / 120.0)), delta=1)
