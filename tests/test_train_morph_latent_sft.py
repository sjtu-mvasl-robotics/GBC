"""Smoke test for SFT trainer loss assembly + one optimizer step.

Uses a synthetic batch (no real assets, no GBC_MUJICA data pipeline needed).
This test must pass in any environment where PyTorch + the GBC model code is
available, regardless of urdf_parser_py / human_body_prior / real asset files.
"""

from __future__ import annotations

import unittest

import torch

from GBC.utils.data_preparation.morphology_conditioned_retargeter import (
    MotionLatentRetargeter, masked_action_l2, latent_smoothness_loss,
    build_synthetic_robot_spec, batch_robot_specs,
)
from GBC.utils.data_preparation.motion_canonicalize import canonicalize_motion


def _toy_rb(batch):
    names = [f"j{i}" for i in range(8)]
    parents = [-1, 0, 1, 2, 0, 4, 0, 6]
    spec = build_synthetic_robot_spec("toy", names, parents, seed=0)
    return batch_robot_specs([spec] * batch)


class TestSftStep(unittest.TestCase):
    def test_one_step_decreases_or_finite(self):
        torch.manual_seed(0)
        model = MotionLatentRetargeter(d_model=64, z_dim=64, slot_latent_dim=16,
                                       encoder_graph_layers=1, encoder_temporal_layers=1,
                                       encoder_num_heads=4, morphology_num_heads=4,
                                       decoder_num_heads=4)
        b, t = 2, 8
        poses = torch.randn(b, t, 66); trans = torch.randn(b, t, 3)
        poses, trans = canonicalize_motion(poses, trans)
        pose_aa = poses[..., 3:66].reshape(b, t, 21, 3)
        root_pose = torch.cat([poses[..., :3], trans, torch.zeros(b, t, 3)], dim=-1)  # (B,T,9)
        beta = torch.randn(b, 16)
        rb = _toy_rb(b)
        k = rb["node_features"].shape[1]
        ref = torch.randn(b, t, k)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        out = model(pose_aa=pose_aa, root_pose=root_pose, robot_batch=rb, beta=beta, sample=False)
        loss = 1000.0 * masked_action_l2(out["actions"], ref, rb.get("dof_padding_mask")) \
               + 1e-3 * latent_smoothness_loss(out["z"])
        self.assertTrue(torch.isfinite(loss))
        opt.zero_grad(); loss.backward(); opt.step()
        self.assertTrue(any(p.grad is not None for p in model.cmad.parameters()))


if __name__ == "__main__":
    unittest.main()
