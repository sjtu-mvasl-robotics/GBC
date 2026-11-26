from __future__ import annotations

import unittest

import torch

from GBC.utils.data_preparation.morphology_conditioned_retargeter import (
    MorphologyFreeMotionEncoder,
    MotionLatentRetargeter,
)


def _synth(b=2, t=8, device="cpu", seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    pose = torch.randn(b, t, 21, 3, generator=g, device=device)
    root = torch.randn(b, t, 9, generator=g, device=device)
    beta = torch.randn(b, 16, generator=g, device=device)
    return pose, root, beta


class TestLocalityDefaults(unittest.TestCase):
    def test_mfme_locality_config(self):
        mfme = MorphologyFreeMotionEncoder(d_model=64, z_dim=64, slot_latent_dim=16, num_heads=4)
        self.assertTrue(mfme.encoder.per_slot_temporal)
        self.assertEqual(len(mfme.encoder.graph_blocks), 1)            # graph_layers default = 1
        self.assertFalse(mfme.encoder.graph_blocks[0].root_global_hub)  # tree slot edges
        rt = MotionLatentRetargeter(d_model=64, z_dim=64, slot_latent_dim=16,
                                    encoder_num_heads=4, morphology_num_heads=4, decoder_num_heads=4)
        self.assertTrue(rt.mfme.encoder.per_slot_temporal)
        self.assertEqual(len(rt.mfme.encoder.graph_blocks), 1)


class TestSlotTimeMask(unittest.TestCase):
    def test_none_mask_is_identity(self):
        torch.manual_seed(0)
        mfme = MorphologyFreeMotionEncoder(d_model=64, z_dim=64, slot_latent_dim=16,
                                           graph_layers=1, temporal_layers=1, num_heads=4)
        mfme.eval()
        pose, root, beta = _synth()
        out_a = mfme(pose, root, beta, sample=False)
        out_b = mfme(pose, root, beta, slot_time_mask=None, sample=False)
        self.assertTrue(torch.allclose(out_a["graph_hidden"], out_b["graph_hidden"], atol=1e-6))

    def test_mask_changes_output(self):
        torch.manual_seed(0)
        mfme = MorphologyFreeMotionEncoder(d_model=64, z_dim=64, slot_latent_dim=16,
                                           graph_layers=1, temporal_layers=1, num_heads=4)
        mfme.eval()
        pose, root, beta = _synth()
        b, t, s = 2, 8, 6
        mask = torch.zeros(b, t, s, dtype=torch.bool)
        mask[:, 4:, 2] = True  # hide left_arm in second half
        out_full = mfme(pose, root, beta, sample=False)
        out_masked = mfme(pose, root, beta, slot_time_mask=mask, sample=False)
        self.assertFalse(torch.allclose(out_full["graph_hidden"], out_masked["graph_hidden"], atol=1e-5))
        self.assertEqual(out_masked["graph_hidden"].shape, (b, t, s, 64))


from GBC.utils.data_preparation.motion_jepa import MotionMaskCfg, MotionMaskGenerator


class TestMaskGenerator(unittest.TestCase):
    def test_shape_and_dtype(self):
        gen = MotionMaskGenerator(MotionMaskCfg(), num_slots=6)
        mask = gen(batch_size=4, window=16, generator=torch.Generator().manual_seed(0))
        self.assertEqual(mask.shape, (4, 16, 6))
        self.assertEqual(mask.dtype, torch.bool)

    def test_some_but_not_all_masked(self):
        gen = MotionMaskGenerator(MotionMaskCfg(), num_slots=6)
        mask = gen(batch_size=8, window=32, generator=torch.Generator().manual_seed(1))
        ratio = mask.float().mean().item()
        self.assertGreater(ratio, 0.0)
        self.assertLess(ratio, 1.0)

    def test_root_mostly_visible(self):
        # global_root (slot 0) is kept visible most of the time.
        cfg = MotionMaskCfg(keep_global_root_prob=1.0)
        gen = MotionMaskGenerator(cfg, num_slots=6)
        mask = gen(batch_size=64, window=16, generator=torch.Generator().manual_seed(2))
        self.assertEqual(mask[:, :, 0].any().item(), False)


from GBC.utils.data_preparation.motion_jepa import MotionJEPAPredictor


class TestPredictor(unittest.TestCase):
    def test_output_shapes(self):
        torch.manual_seed(0)
        pred = MotionJEPAPredictor(d_model=64, slot_latent_dim=16, num_slots=6,
                                   pred_d_model=32, num_layers=2, num_heads=4, max_window=64)
        ctx = torch.randn(2, 8, 6, 64)
        out_graph, out_slot = pred(ctx)
        self.assertEqual(out_graph.shape, (2, 8, 6, 64))
        self.assertEqual(out_slot.shape, (2, 8, 6, 16))


from GBC.utils.data_preparation.motion_jepa import motion_jepa_loss, ema_update


class TestLossAndEMA(unittest.TestCase):
    def test_loss_zero_when_equal(self):
        x = torch.randn(10, 64)
        loss = motion_jepa_loss(x, x.clone())
        self.assertLess(loss.item(), 1e-6)

    def test_loss_positive_and_target_detached(self):
        pred = torch.randn(10, 64, requires_grad=True)
        target = torch.randn(10, 64, requires_grad=True)
        loss = motion_jepa_loss(pred, target)
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        self.assertIsNone(target.grad)  # target is detached inside the loss
        self.assertIsNotNone(pred.grad)

    def test_ema_moves_target_toward_online(self):
        online = torch.nn.Linear(4, 4)
        target = torch.nn.Linear(4, 4)
        with torch.no_grad():
            for p in target.parameters():
                p.zero_()
        before = target.weight.clone()
        ema_update(online, target, momentum=0.9)
        after = target.weight.clone()
        self.assertFalse(torch.allclose(before, after))
        # after = 0.9*0 + 0.1*online
        self.assertTrue(torch.allclose(after, 0.1 * online.weight, atol=1e-6))


from GBC.utils.data_preparation.motion_jepa import MotionJEPAModule, MotionMaskCfg


def _mfme_small():
    return MorphologyFreeMotionEncoder(d_model=64, z_dim=64, slot_latent_dim=16,
                                       graph_layers=1, temporal_layers=1, num_heads=4)


class TestJEPAModule(unittest.TestCase):
    def test_forward_returns_finite_loss(self):
        torch.manual_seed(0)
        mod = MotionJEPAModule(_mfme_small(), MotionMaskCfg(), num_slots=6,
                               pred_d_model=32, pred_layers=2, pred_heads=4, max_window=64)
        pose, root, beta = _synth(b=2, t=16)
        out = mod(pose, root, beta, generator=torch.Generator().manual_seed(0))
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertGreater(out["loss"].item(), 0.0)

    def test_target_encoder_has_no_grad(self):
        mod = MotionJEPAModule(_mfme_small(), MotionMaskCfg(), num_slots=6,
                               pred_d_model=32, pred_layers=2, pred_heads=4, max_window=64)
        self.assertFalse(any(p.requires_grad for p in mod.target_encoder.parameters()))
        pose, root, beta = _synth(b=2, t=16)
        out = mod(pose, root, beta, generator=torch.Generator().manual_seed(0))
        out["loss"].backward()
        self.assertTrue(all(p.grad is None for p in mod.target_encoder.parameters()))
        self.assertTrue(any(p.grad is not None for p in mod.online_encoder.parameters()))

    def test_ema_step_changes_target(self):
        mod = MotionJEPAModule(_mfme_small(), MotionMaskCfg(), num_slots=6,
                               pred_d_model=32, pred_layers=2, pred_heads=4, max_window=64)
        with torch.no_grad():
            for p in mod.online_encoder.parameters():
                p.add_(0.5)
        before = [p.clone() for p in mod.target_encoder.parameters()]
        mod.update_target(momentum=0.99)
        after = list(mod.target_encoder.parameters())
        self.assertTrue(any(not torch.allclose(a, b) for a, b in zip(after, before)))


class TestMaskGeneratorCUDA(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "cuda")
    def test_cuda_generator_no_device_error(self):
        gen = MotionMaskGenerator(MotionMaskCfg(), num_slots=6)
        cuda_generator = torch.Generator(device="cuda").manual_seed(0)
        mask = gen(batch_size=2, window=16, generator=cuda_generator)
        self.assertEqual(mask.shape, (2, 16, 6))
        self.assertEqual(mask.dtype, torch.bool)


class TestSmokeGate(unittest.TestCase):
    def test_short_run_non_collapse(self):
        from scripts.data_preparation.pretrain_motion_jepa_smoke import run_smoke
        report = run_smoke(steps=30, batch_size=4, window=16, d_model=64, z_dim=64,
                           device="cpu", seed=0)
        self.assertGreater(report["target_std_final"], 1e-3)
        self.assertGreater(report["z_std_final"], 1e-3)
        self.assertLess(report["loss_final"], report["loss_init"])
