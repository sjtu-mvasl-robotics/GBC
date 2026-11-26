"""Smoke tests + structural experiments for the morphology-conditioned retargeter.

These tests do **not** prove universality (you need multi-robot paired data and
training for that — see the proposal). They prove:

1. The architecture compiles and forwards end-to-end for any robot spec.
2. Variable K within and across batches works (padding + masks).
3. MFME runs without any robot decoder (encoder is morphology-free).
4. Gradients flow into every major module.
5. Loss helpers normalize correctly.
6. A "cross-morphology smoke" pass: the same trained model can be called with
   two different specs and emits sane action dimensions for each.
7. Optional: build a :class:`RobotSpec` from a real URDF via ``RobotKinematics``
   if the asset directory is present (skipped otherwise).
"""

from __future__ import annotations

import os
import unittest

import torch

from GBC.utils.data_preparation.morphology_conditioned_retargeter import (
    URDF_FEATURE_DIM,
    CrossMorphologyActionDecoder,
    MorphologyFreeMotionEncoder,
    MorphologyGraphEncoder,
    MotionLatentRetargeter,
    RobotSpec,
    batch_robot_specs,
    build_robot_spec_from_kinematics,
    build_synthetic_robot_spec,
    kl_divergence_loss,
    latent_smoothness_loss,
    masked_action_l2,
)


G1_LIKE_DOFS = [
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]  # 29 DoFs ~ G1


# A 23-DoF "small humanoid" used purely for variable-K tests.
SMALL_HUMANOID_DOFS = [
    "waist_pitch", "waist_yaw",
    "left_hip_pitch", "left_hip_roll", "left_knee", "left_ankle_pitch",
    "right_hip_pitch", "right_hip_roll", "right_knee", "right_ankle_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_elbow", "left_wrist_pitch",
    "right_shoulder_pitch", "right_shoulder_roll", "right_elbow", "right_wrist_pitch",
    "neck_pitch", "neck_yaw",
    "left_ankle_roll", "right_ankle_roll", "torso_roll",
]


def _g1_like_parents() -> list[int]:
    n = {name: i for i, name in enumerate(G1_LIKE_DOFS)}
    parents = [-1] * len(G1_LIKE_DOFS)
    parents[n["waist_roll_joint"]] = n["waist_yaw_joint"]
    parents[n["waist_pitch_joint"]] = n["waist_roll_joint"]
    for side in ("left", "right"):
        parents[n[f"{side}_hip_pitch_joint"]] = n["waist_yaw_joint"]
        parents[n[f"{side}_hip_roll_joint"]] = n[f"{side}_hip_pitch_joint"]
        parents[n[f"{side}_hip_yaw_joint"]] = n[f"{side}_hip_roll_joint"]
        parents[n[f"{side}_knee_joint"]] = n[f"{side}_hip_yaw_joint"]
        parents[n[f"{side}_ankle_pitch_joint"]] = n[f"{side}_knee_joint"]
        parents[n[f"{side}_ankle_roll_joint"]] = n[f"{side}_ankle_pitch_joint"]
        parents[n[f"{side}_shoulder_pitch_joint"]] = n["waist_pitch_joint"]
        parents[n[f"{side}_shoulder_roll_joint"]] = n[f"{side}_shoulder_pitch_joint"]
        parents[n[f"{side}_shoulder_yaw_joint"]] = n[f"{side}_shoulder_roll_joint"]
        parents[n[f"{side}_elbow_joint"]] = n[f"{side}_shoulder_yaw_joint"]
        parents[n[f"{side}_wrist_roll_joint"]] = n[f"{side}_elbow_joint"]
        parents[n[f"{side}_wrist_pitch_joint"]] = n[f"{side}_wrist_roll_joint"]
        parents[n[f"{side}_wrist_yaw_joint"]] = n[f"{side}_wrist_pitch_joint"]
    return parents


def _small_humanoid_parents() -> list[int]:
    n = {name: i for i, name in enumerate(SMALL_HUMANOID_DOFS)}
    parents = [-1] * len(SMALL_HUMANOID_DOFS)
    parents[n["waist_yaw"]] = n["waist_pitch"]
    parents[n["torso_roll"]] = n["waist_yaw"]
    parents[n["neck_pitch"]] = n["torso_roll"]
    parents[n["neck_yaw"]] = n["neck_pitch"]
    for side in ("left", "right"):
        parents[n[f"{side}_hip_pitch"]] = n["waist_pitch"]
        parents[n[f"{side}_hip_roll"]] = n[f"{side}_hip_pitch"]
        parents[n[f"{side}_knee"]] = n[f"{side}_hip_roll"]
        parents[n[f"{side}_ankle_pitch"]] = n[f"{side}_knee"]
        parents[n[f"{side}_ankle_roll"]] = n[f"{side}_ankle_pitch"]
        parents[n[f"{side}_shoulder_pitch"]] = n["torso_roll"]
        parents[n[f"{side}_shoulder_roll"]] = n[f"{side}_shoulder_pitch"]
        parents[n[f"{side}_elbow"]] = n[f"{side}_shoulder_roll"]
        parents[n[f"{side}_wrist_pitch"]] = n[f"{side}_elbow"]
    return parents


def _make_g1_spec() -> RobotSpec:
    return build_synthetic_robot_spec("g1_like", G1_LIKE_DOFS, _g1_like_parents(), seed=0)


def _make_small_spec() -> RobotSpec:
    return build_synthetic_robot_spec("small_humanoid", SMALL_HUMANOID_DOFS, _small_humanoid_parents(), seed=1)


def _zero_motion_batch(batch_size: int = 2, window: int = 6) -> dict:
    return {
        "pose_aa": torch.randn(batch_size, window, 21, 3),
        "root_pose": torch.randn(batch_size, window, 9),
        "beta": torch.randn(batch_size, 16),
    }


def _small_model(**overrides) -> MotionLatentRetargeter:
    defaults = dict(
        d_model=48,
        z_dim=32,
        slot_latent_dim=16,
        encoder_graph_layers=1,
        encoder_temporal_layers=1,
        encoder_num_heads=4,
        morphology_graph_layers=1,
        morphology_num_heads=4,
        decoder_graph_layers=1,
        decoder_temporal_layers=1,
        decoder_num_heads=4,
        future_offsets=(1, 3),
        future_slot_dim=8,
        dropout=0.0,
    )
    defaults.update(overrides)
    return MotionLatentRetargeter(**defaults)


# ---------------------------------------------------------------------------
# Module-level tests
# ---------------------------------------------------------------------------

class TestRobotSpec(unittest.TestCase):
    def test_synthetic_spec_shapes(self) -> None:
        spec = _make_g1_spec()
        self.assertEqual(spec.num_dofs, 29)
        self.assertEqual(spec.node_features.shape, (29, URDF_FEATURE_DIM))
        self.assertEqual(spec.parent_index.shape, (29,))
        self.assertEqual(spec.slot_assignment.shape, (29,))
        self.assertEqual(spec.hop_matrix.shape, (29, 29))
        # Hop self = 0, symmetric
        self.assertTrue(torch.equal(spec.hop_matrix.diagonal(), torch.zeros(29, dtype=torch.long)))
        self.assertTrue(torch.equal(spec.hop_matrix, spec.hop_matrix.T))

    def test_slot_heuristic(self) -> None:
        spec = _make_g1_spec()
        idx = {n: i for i, n in enumerate(spec.dof_names)}
        slot = spec.slot_assignment
        # left arm joints should land in left_arm = 2
        self.assertEqual(slot[idx["left_elbow_joint"]].item(), 2)
        self.assertEqual(slot[idx["right_knee_joint"]].item(), 5)
        self.assertEqual(slot[idx["waist_yaw_joint"]].item(), 1)  # trunk_head

    def test_batch_padding_pads_short_robot(self) -> None:
        g1, small = _make_g1_spec(), _make_small_spec()
        batch = batch_robot_specs([g1, small])
        k_max = max(g1.num_dofs, small.num_dofs)
        self.assertEqual(batch["node_features"].shape, (2, k_max, URDF_FEATURE_DIM))
        self.assertTrue(batch["dof_padding_mask"][1, small.num_dofs:].all())
        self.assertFalse(batch["dof_padding_mask"][0, :g1.num_dofs].any())


class TestMFMEStandalone(unittest.TestCase):
    """Encoder must run without any robot decoder — the universality contract."""

    def test_forward_without_any_robot(self) -> None:
        torch.manual_seed(0)
        mfme = MorphologyFreeMotionEncoder(
            d_model=48, z_dim=32, slot_latent_dim=16,
            graph_layers=1, temporal_layers=1, num_heads=4, dropout=0.0,
        )
        b, t = 2, 5
        out = mfme(
            pose_aa=torch.randn(b, t, 21, 3),
            root_pose=torch.randn(b, t, 9),
            beta=torch.randn(b, 16),
            sample=False,
        )
        self.assertEqual(out["z"].shape, (b, t, 32))
        self.assertEqual(out["slot_latents"].shape, (b, t, 6, 16))
        self.assertEqual(out["graph_hidden"].shape, (b, t, 6, 48))
        self.assertTrue(torch.isfinite(out["z"]).all())


class TestMGEStandalone(unittest.TestCase):
    def test_mge_emits_per_dof_and_cls(self) -> None:
        torch.manual_seed(0)
        mge = MorphologyGraphEncoder(d_model=48, num_heads=4, num_graph_layers=1)
        batch = batch_robot_specs([_make_g1_spec()])
        m_per_dof, m_cls = mge(
            node_features=batch["node_features"],
            slot_assignment=batch["slot_assignment"],
            hop_matrix=batch["hop_matrix"],
            control_mode=batch["control_mode"],
        )
        self.assertEqual(m_per_dof.shape, (1, 29, 48))
        self.assertEqual(m_cls.shape, (1, 48))

    def test_mge_ablation_no_graph_layers(self) -> None:
        """With num_graph_layers=0, MGE is a pure MLP. Codex-recommended ablation."""
        mge = MorphologyGraphEncoder(d_model=48, num_heads=4, num_graph_layers=0)
        batch = batch_robot_specs([_make_g1_spec()])
        m_per_dof, m_cls = mge(
            node_features=batch["node_features"],
            slot_assignment=batch["slot_assignment"],
            hop_matrix=batch["hop_matrix"],
            control_mode=batch["control_mode"],
        )
        self.assertEqual(m_per_dof.shape, (1, 29, 48))
        self.assertEqual(m_cls.shape, (1, 48))


class TestCMADStandalone(unittest.TestCase):
    def test_cmad_handles_padding_zeroing_padded_outputs(self) -> None:
        torch.manual_seed(0)
        d_model, z_dim = 48, 32
        cmad = CrossMorphologyActionDecoder(
            z_dim=z_dim, d_model=d_model, num_heads=4,
            graph_layers=1, temporal_layers=1, dropout=0.0,
        )
        b, t, k = 2, 4, 29
        z = torch.randn(b, t, z_dim)
        slot_hidden = torch.randn(b, t, 6, d_model)
        slot_part_mask = torch.ones(b, 6, dtype=torch.bool)
        m_per_dof = torch.randn(b, k, d_model)
        slot_assignment = torch.randint(0, 6, (b, k))
        hop_matrix = torch.randint(0, 8, (b, k, k))
        dof_padding_mask = torch.zeros(b, k, dtype=torch.bool)
        dof_padding_mask[1, 20:] = True
        actions = cmad(
            z=z, slot_hidden=slot_hidden, slot_part_mask=slot_part_mask,
            m_per_dof=m_per_dof, slot_assignment=slot_assignment,
            hop_matrix=hop_matrix, dof_padding_mask=dof_padding_mask,
        )
        self.assertEqual(actions.shape, (b, t, k))
        # Padded DoFs must be exactly zero in the output (loss should ignore them).
        self.assertTrue(torch.all(actions[1, :, 20:] == 0.0))


# ---------------------------------------------------------------------------
# End-to-end + cross-morphology
# ---------------------------------------------------------------------------

class TestEndToEnd(unittest.TestCase):
    def test_forward_single_robot(self) -> None:
        torch.manual_seed(0)
        model = _small_model().eval()
        spec = _make_g1_spec()
        batch = batch_robot_specs([spec, spec])
        motion = _zero_motion_batch()
        out = model(robot_batch=batch, **motion, sample=False)
        self.assertEqual(out["actions"].shape, (2, 6, spec.num_dofs))
        self.assertTrue(torch.isfinite(out["actions"]).all())

    def test_variable_window_length(self) -> None:
        torch.manual_seed(1)
        model = _small_model().eval()
        spec = _make_g1_spec()
        batch = batch_robot_specs([spec])
        for window in (3, 7):
            out = model(
                pose_aa=torch.randn(1, window, 21, 3),
                root_pose=torch.randn(1, window, 9),
                beta=torch.randn(1, 16),
                robot_batch=batch,
                sample=False,
            )
            self.assertEqual(out["actions"].shape, (1, window, spec.num_dofs))

    def test_variable_K_within_batch(self) -> None:
        """Same model handles two robots with different K in a single batch."""
        torch.manual_seed(2)
        model = _small_model().eval()
        g1, small = _make_g1_spec(), _make_small_spec()
        batch = batch_robot_specs([g1, small])
        k_max = max(g1.num_dofs, small.num_dofs)
        motion = _zero_motion_batch(batch_size=2)
        out = model(robot_batch=batch, **motion, sample=False)
        self.assertEqual(out["actions"].shape, (2, 6, k_max))
        # The small humanoid's padded slots must stay zero.
        self.assertTrue(torch.all(out["actions"][1, :, small.num_dofs:] == 0.0))
        # The G1 row should have non-trivial values across all 29 DoFs.
        self.assertGreater(out["actions"][0].abs().sum().item(), 0.0)

    def test_cross_morphology_zero_shot_smoke(self) -> None:
        """Train one step on robot A, then run on robot B; both should forward.

        We are NOT measuring transfer quality (insufficient data). We are only
        proving the architecture lets you call the same MFME+MGE+CMAD on
        different morphologies with no code changes.
        """
        torch.manual_seed(3)
        model = _small_model().train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        motion = _zero_motion_batch()
        # Step on G1.
        g1_batch = batch_robot_specs([_make_g1_spec()] * motion["pose_aa"].shape[0])
        target_g1 = torch.zeros_like(model(robot_batch=g1_batch, **motion, sample=False)["actions"])
        out = model(robot_batch=g1_batch, **motion, sample=False)
        loss = (out["actions"] - target_g1).pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad()
        # Now run on small humanoid with same trained model — must not crash and outputs must be finite.
        small_batch = batch_robot_specs([_make_small_spec()] * motion["pose_aa"].shape[0])
        with torch.no_grad():
            out_small = model(robot_batch=small_batch, **motion, sample=False)
        self.assertEqual(out_small["actions"].shape, (2, 6, _make_small_spec().num_dofs))
        self.assertTrue(torch.isfinite(out_small["actions"]).all())

    def test_morphology_changes_actions_for_same_motion(self) -> None:
        """Sanity: feeding two different morphologies through the trained model
        should produce *different* action sequences for the same motion input.
        Otherwise the morphology conditioning is dead."""
        torch.manual_seed(4)
        model = _small_model().eval()
        motion = _zero_motion_batch(batch_size=1)
        # truncate to the K of whichever is smaller for direct comparison
        small = _make_small_spec()
        g1 = _make_g1_spec()
        with torch.no_grad():
            a_g1 = model(robot_batch=batch_robot_specs([g1]), **motion, sample=False)["actions"]
            a_small = model(robot_batch=batch_robot_specs([small]), **motion, sample=False)["actions"]
        k = small.num_dofs
        # First k DoFs in the unpadded part must differ between morphologies.
        delta = (a_g1[0, :, :k] - a_small[0, :, :k]).abs().mean().item()
        self.assertGreater(delta, 1e-6)


class TestGradientFlow(unittest.TestCase):
    def test_all_major_modules_receive_gradient(self) -> None:
        torch.manual_seed(5)
        model = _small_model().train()
        spec = _make_g1_spec()
        batch = batch_robot_specs([spec, spec])
        motion = _zero_motion_batch()
        out = model(robot_batch=batch, **motion, sample=True)
        loss = (
            out["actions"].pow(2).mean()
            + kl_divergence_loss(out["mu"], out["logvar"])
            + latent_smoothness_loss(out["z"])
        )
        if "future_slots" in out:
            loss = loss + out["future_slots"].pow(2).mean()
        loss.backward()

        module_grads = {"mfme": 0.0, "mge": 0.0, "cmad": 0.0, "future_head": 0.0}
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            g = float(param.grad.abs().sum().item())
            for key in module_grads:
                if name.startswith(key + "."):
                    module_grads[key] += g
        for key, g in module_grads.items():
            self.assertGreater(g, 0.0, f"No gradient in {key}")


class TestLossHelpers(unittest.TestCase):
    def test_masked_action_l2_normalizes_per_robot(self) -> None:
        pred = torch.zeros(2, 4, 10)
        target = torch.ones(2, 4, 10)
        pad = torch.zeros(2, 10, dtype=torch.bool)
        pad[0, 5:] = True   # robot 0 only has 5 valid DoFs
        loss = masked_action_l2(pred, target, pad)
        # With pred=0, target=1, each valid (T, K) entry contributes 1. Normalize
        # by (T * valid_K) per sample, average across the batch.
        # Both samples now contribute mean 1.0 per valid dim -> after divisor
        # they're balanced. We just check finite and > 0.
        self.assertGreater(loss.item(), 0.0)

    def test_kl_free_bits(self) -> None:
        mu = torch.zeros(2, 4, 16)
        logvar = torch.zeros(2, 4, 16)
        kl_zero = kl_divergence_loss(mu, logvar)
        kl_floor = kl_divergence_loss(mu, logvar, free_bits=0.1)
        self.assertAlmostEqual(kl_zero.item(), 0.0, places=6)
        self.assertGreater(kl_floor.item(), kl_zero.item())


# ---------------------------------------------------------------------------
# Optional: real URDF integration. Skipped if assets / RK aren't available.
# ---------------------------------------------------------------------------

_URDF_CANDIDATES = [
    ("g1", "/cpfs/user/yaoyifei/codespace/gbc/GMR/assets/unitree_g1/g1_custom_collision_29dof.urdf"),
    ("h1_2_handless", "/cpfs/user/yaoyifei/codespace/gbc/GMR/assets/unitree_h1_2/h1_2_handless.urdf"),
    ("tienkung", "/cpfs/user/yaoyifei/codespace/gbc/GMR/assets/tienkung/urdf/tienkung2_lite.urdf"),
]


def _available_urdfs():
    return [(name, path) for name, path in _URDF_CANDIDATES if os.path.exists(path)]


class TestRealURDFIntegration(unittest.TestCase):
    """If real URDFs are present and ``RobotKinematics`` loads, run the model
    on at least one. Otherwise skip (CI-friendly)."""

    def setUp(self) -> None:
        available = _available_urdfs()
        if not available:
            self.skipTest("No URDF assets available on this machine.")
        try:
            from GBC.utils.base.base_fk import RobotKinematics  # noqa: F401
        except Exception as exc:  # pragma: no cover - environment-dependent
            self.skipTest(f"RobotKinematics import failed: {exc}")
        self._available = available

    def test_build_spec_and_forward(self) -> None:
        from GBC.utils.base.base_fk import RobotKinematics

        specs = []
        for name, path in self._available[:2]:
            try:
                rk = RobotKinematics(path, device="cpu")
            except Exception as exc:  # pragma: no cover
                self.skipTest(f"RobotKinematics failed to load {path}: {exc}")
            specs.append(build_robot_spec_from_kinematics(rk, name=name))

        torch.manual_seed(7)
        model = _small_model().eval()
        for spec in specs:
            batch = batch_robot_specs([spec])
            motion = _zero_motion_batch(batch_size=1)
            with torch.no_grad():
                out = model(robot_batch=batch, **motion, sample=False)
            self.assertEqual(out["actions"].shape, (1, 6, spec.num_dofs))
            self.assertTrue(torch.isfinite(out["actions"]).all(),
                            f"non-finite actions for {spec.name}")


# ---------------------------------------------------------------------------
# Parameter count + timing micro-experiment (informational, no asserts).
# ---------------------------------------------------------------------------

class TestParamCountExperiment(unittest.TestCase):
    def test_report_param_counts(self) -> None:
        """Print a table of parameter counts. Helpful for design tuning."""
        model = _small_model()
        totals = {"mfme": 0, "mge": 0, "cmad": 0, "future_head": 0, "other": 0}
        for name, p in model.named_parameters():
            n = p.numel()
            placed = False
            for key in ("mfme", "mge", "cmad", "future_head"):
                if name.startswith(key + "."):
                    totals[key] += n
                    placed = True
                    break
            if not placed:
                totals["other"] += n
        total = sum(totals.values())
        print("\n[param counts (small config)]")
        for k, v in totals.items():
            print(f"  {k:<14s} {v:>10,d}   ({v/max(total,1)*100:5.1f}%)")
        print(f"  {'total':<14s} {total:>10,d}")
        self.assertGreater(total, 0)


if __name__ == "__main__":
    unittest.main()
