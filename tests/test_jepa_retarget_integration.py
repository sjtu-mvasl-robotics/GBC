from __future__ import annotations

import unittest

import torch

from GBC.utils.data_preparation.morphology_conditioned_retargeter import (
    MorphologyFreeMotionEncoder,
    MotionLatentRetargeter,
    build_synthetic_robot_spec,
    batch_robot_specs,
    masked_action_l2,
)
from GBC.utils.data_preparation.motion_jepa import MotionJEPAModule, MotionMaskCfg


def _synth(b=2, t=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(b, t, 21, 3, generator=g),
            torch.randn(b, t, 9, generator=g),
            torch.randn(b, 16, generator=g))


def _spec(batch):
    names = [f"j{i}" for i in range(6)]
    parents = [-1, 0, 1, 1, 0, 0]
    spec = build_synthetic_robot_spec("toy", names, parents, seed=0)
    sb = batch_robot_specs([spec] * batch)
    return sb


class TestJEPAIntegration(unittest.TestCase):
    def test_load_jepa_mfme_into_retargeter(self):
        torch.manual_seed(0)
        mfme = MorphologyFreeMotionEncoder(d_model=64, z_dim=64, slot_latent_dim=16,
                                           graph_layers=1, temporal_layers=1, num_heads=4)
        jepa = MotionJEPAModule(mfme, MotionMaskCfg(), num_slots=6,
                                pred_d_model=32, pred_layers=1, pred_heads=4, max_window=32)
        pose, root, beta = _synth()
        jepa(pose, root, beta, generator=torch.Generator().manual_seed(0))["loss"].backward()

        rt = MotionLatentRetargeter(d_model=64, z_dim=64, slot_latent_dim=16,
                                    encoder_graph_layers=1, encoder_temporal_layers=1,
                                    encoder_num_heads=4, morphology_num_heads=4,
                                    decoder_num_heads=4)
        missing, unexpected = rt.mfme.load_state_dict(jepa.online_encoder.state_dict(), strict=False)
        self.assertEqual(list(unexpected), [])  # mask token is extra-tolerant via strict=False

    def test_default_schema_unchanged(self):
        rt = MotionLatentRetargeter(d_model=64, z_dim=64, slot_latent_dim=16,
                                    encoder_graph_layers=1, encoder_temporal_layers=1,
                                    encoder_num_heads=4, morphology_num_heads=4,
                                    decoder_num_heads=4)
        pose, root, beta = _synth()
        out = rt(pose_aa=pose, root_pose=root, robot_batch=_spec(2), beta=beta, sample=False)
        for k in ("mu", "logvar", "z", "slot_latents", "graph_hidden", "part_mask",
                  "m_per_dof", "m_cls", "actions"):
            self.assertIn(k, out)

    def test_frozen_mfme_still_trains_cmad(self):
        rt = MotionLatentRetargeter(d_model=64, z_dim=64, slot_latent_dim=16,
                                    encoder_graph_layers=1, encoder_temporal_layers=1,
                                    encoder_num_heads=4, morphology_num_heads=4,
                                    decoder_num_heads=4)
        for p in rt.mfme.parameters():
            p.requires_grad_(False)
        pose, root, beta = _synth()
        sb = _spec(2)
        out = rt(pose_aa=pose, root_pose=root, robot_batch=sb, beta=beta, sample=False)
        target = torch.zeros_like(out["actions"])
        loss = masked_action_l2(out["actions"], target, sb.get("dof_padding_mask"))
        loss.backward()
        self.assertTrue(all(p.grad is None for p in rt.mfme.parameters()))
        self.assertTrue(any(p.grad is not None for p in rt.cmad.parameters()))
