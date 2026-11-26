"""Asset-gated tests for G1 robot_batch builder and FK link loss.

Tests skip when:
- G1 URDF asset file is absent, OR
- required Python dep (urdf_parser_py / human_body_prior) is not installed.

This keeps the CI suite green (pass-or-skip, never error) in environments
where only the pure-PyTorch deps are present.
"""

from __future__ import annotations

import os
import unittest

import torch
import yaml

CFG = "GBC_MUJICA/GBC_MUJICA/data_preparation/humanoid_cfg/unitree_g1.yaml"


def _urdf_present() -> bool:
    if not os.path.exists(CFG):
        return False
    try:
        base = yaml.safe_load(open(CFG))["base"]
    except Exception:
        return False
    return os.path.exists(base.get("urdf_path", ""))


def _urdf_parser_available() -> bool:
    try:
        import urdf_parser_py  # noqa: F401
        return True
    except ImportError:
        return False


def _assets_present() -> bool:
    """True iff URDF + SMPLH + DMPLS + fits are all present."""
    if not os.path.exists(CFG):
        return False
    try:
        base = yaml.safe_load(open(CFG))["base"]
    except Exception:
        return False
    return all(os.path.exists(base.get(k, "")) for k in
               ("urdf_path", "smplh_model_path", "dmpls_model_path", "smpl_fits_dir"))


def _human_body_prior_available() -> bool:
    try:
        import human_body_prior  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(_urdf_present() and _urdf_parser_available(),
                     "G1 URDF asset not present or urdf_parser_py not installed")
class TestG1RobotBatch(unittest.TestCase):
    def test_keys_and_k(self):
        from GBC.utils.data_preparation.g1_sft_helpers import build_g1_robot_batch
        rb, spec = build_g1_robot_batch(CFG, device="cpu", batch_size=3)
        for key in ("node_features", "slot_assignment", "hop_matrix", "control_mode"):
            self.assertIn(key, rb)
        self.assertEqual(rb["node_features"].shape[0], 3)        # batched
        self.assertEqual(spec.num_dofs, 29)                       # G1 = 29 DoF


@unittest.skipUnless(_assets_present() and _urdf_parser_available() and _human_body_prior_available(),
                     "G1/SMPLH assets not present or urdf_parser_py/human_body_prior not installed")
class TestG1FkLoss(unittest.TestCase):
    def test_fk_loss_finite(self):
        from GBC.utils.data_preparation.g1_sft_helpers import make_g1_fk_bundle, g1_fk_link_loss
        from GBC_MUJICA.data_preparation.gbc_retargeting.train_sequence_retargeter import load_fit
        bundle = make_g1_fk_bundle(CFG, device="cpu")
        fit = load_fit(yaml.safe_load(open(CFG))["base"]["smpl_fits_dir"], "cpu")
        b, t = 2, 8
        poses = torch.zeros(b, t, 66)
        actions = torch.zeros(b, t, 29)
        loss = g1_fk_link_loss(bundle, actions, poses, fit, device="cpu")
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(loss.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
