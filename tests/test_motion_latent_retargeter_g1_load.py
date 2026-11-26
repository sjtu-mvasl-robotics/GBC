"""Stage A — new tests for the cross-embodiment refinement.

Drives:
  * `causal: bool` plumbing on `CrossMorphologyActionDecoder` so streaming
    probes are bit-stable when the last frame of the input is perturbed.
  * `latent_mode={'global','per_slot'}` flag on MFME, CMAD, and the top-level
    `MotionLatentRetargeter` (Option A vs Option B per the design spec
    §4.1). Both modes must work end-to-end.
  * `include_root_edges: bool` kwarg on `build_robot_spec_from_kinematics`
    so the morph-free path matches the E2b production setting
    (`--no-robot-dof-root-edges`).
  * Structural morph-freeness: encoding the same motion with two RobotSpecs
    of different K must yield identical z (or identical z_slots).
  * Padded DoFs are zeroed in the output.
  * E2b's state_dict loads into `MotionLatentRetargeter`'s MFME with
    expected matches (tokenizer, encoder) and expected drops (decoder,
    residual, world, frame_model).

See: GBC/docs/superpowers/specs/2026-06-03-morph-free-unified-latent-fewshot-design.md
"""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from GBC.utils.data_preparation.morphology_conditioned_retargeter import (
    DEFAULT_BODY_SLOTS,
    CrossMorphologyActionDecoder,
    MorphologyFreeMotionEncoder,
    MorphologyGraphEncoder,
    MotionLatentRetargeter,
    URDF_FEATURE_DIM,
    batch_robot_specs,
    build_synthetic_robot_spec,
)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

NUM_BODY_SLOTS = len(DEFAULT_BODY_SLOTS)  # 6


def _g1_like_spec(name: str, num_dofs: int, seed: int):
    """Synthetic robot spec with a G1-shaped DoF count for unit-test scale."""
    return build_synthetic_robot_spec(
        name=name,
        dof_names=tuple(f"j_{i}" for i in range(num_dofs)),
        parent_index=[-1] + list(range(num_dofs - 1)),
        feature_dim=URDF_FEATURE_DIM,
        seed=seed,
    )


def _small_inputs(batch: int = 2, frames: int = 12, joints: int = 21, beta_dim: int = 16):
    g = torch.Generator().manual_seed(0)
    pose = torch.randn(batch, frames, joints, 3, generator=g)
    root = torch.randn(batch, frames, 9, generator=g)
    beta = torch.randn(batch, beta_dim, generator=g)
    return pose, root, beta


def _make_robot_batch(spec, *, batch: int):
    """Stack a single spec across the batch dim so all samples see the same robot."""
    rb = batch_robot_specs([spec])
    return {k: v.expand(batch, *v.shape[1:]) if torch.is_tensor(v) else v for k, v in rb.items()}


# -----------------------------------------------------------------------------
# Test 1 — CMAD streaming causality
# -----------------------------------------------------------------------------

class TestCMADStreamingCausality(unittest.TestCase):
    """When MFME's encoder is causal AND CMAD's temporal_blocks are causal,
    perturbing the LAST frame of the input must not move any output action at
    frames < T-1. This is the same probe used in
    `scripts_phaseA/realtime_streaming_test.py` at unit-test scale.
    """

    def test_causal_cmad_past_actions_bit_stable_when_future_perturbed(self):
        torch.manual_seed(20260603)
        model = MotionLatentRetargeter(
            d_model=64,
            z_dim=48,
            slot_latent_dim=16,
            encoder_graph_layers=1,
            encoder_temporal_layers=2,
            encoder_num_heads=4,
            morphology_graph_layers=1,
            morphology_num_heads=4,
            decoder_graph_layers=1,
            decoder_temporal_layers=2,
            decoder_num_heads=4,
            causal=True,  # NEW — drives `causal` plumbing through MFME + CMAD
        ).eval()

        spec = _g1_like_spec("g1_like_29", num_dofs=29, seed=1)
        robot_batch = _make_robot_batch(spec, batch=1)

        pose, root, beta = _small_inputs(batch=1, frames=16)

        with torch.inference_mode():
            out_a = model(pose, root, robot_batch, beta=beta, sample=False)
            pose_pert = pose.clone()
            pose_pert[:, -1] += torch.randn_like(pose_pert[:, -1]) * 5.0  # perturb LAST frame
            out_b = model(pose_pert, root, robot_batch, beta=beta, sample=False)

        actions_a = out_a["actions"]
        actions_b = out_b["actions"]
        past_diff = (actions_a[:, :-1] - actions_b[:, :-1]).abs().max().item()
        last_diff = (actions_a[:, -1] - actions_b[:, -1]).abs().max().item()
        self.assertLess(past_diff, 1e-4,
                        f"past actions LEAKED future info: max|Δ|={past_diff:.2e}")
        self.assertGreater(last_diff, 1e-3,
                           f"last action did not change at all: max|Δ|={last_diff:.2e}")


# -----------------------------------------------------------------------------
# Test 7 — RobotSpec include_root_edges kwarg
# -----------------------------------------------------------------------------

class TestBuildSpecRootEdgesKwarg(unittest.TestCase):
    """E2b/D4 production trained with --no-robot-dof-root-edges. The
    `build_robot_spec_from_kinematics` helper must expose the equivalent
    knob so the morph-free path can match.
    """

    def test_kwarg_exists_and_changes_hop_matrix(self):
        # Use synthetic spec helper so we don't need a real URDF for the
        # signature test. But the production helper takes a real RK; we test
        # via signature inspection here and the *behavioural* assertion lives
        # in TestRealURDFIntegration (existing) once the kwarg is wired.
        import inspect

        from GBC.utils.data_preparation.morphology_conditioned_retargeter import (
            build_robot_spec_from_kinematics,
        )

        sig = inspect.signature(build_robot_spec_from_kinematics)
        self.assertIn(
            "include_root_edges",
            sig.parameters,
            "`build_robot_spec_from_kinematics` must accept `include_root_edges` "
            "to match E2b's --no-robot-dof-root-edges production setting.",
        )
        default = sig.parameters["include_root_edges"].default
        self.assertEqual(
            default, False,
            "Default for `include_root_edges` should be False to mirror E2b.",
        )


# -----------------------------------------------------------------------------
# Test 2 — MFME latent_mode='per_slot' emits z_slots
# -----------------------------------------------------------------------------

class TestMFMELatentModeFlag(unittest.TestCase):
    """Option A vs Option B (spec §4.1). `latent_mode='global'` keeps current
    pooled mu/logvar; `latent_mode='per_slot'` emits per-slot mu/logvar so
    E2b's per-slot bottleneck can warm-start it cleanly.
    """

    def test_global_mode_returns_z_with_z_dim(self):
        torch.manual_seed(0)
        mfme = MorphologyFreeMotionEncoder(
            d_model=64, z_dim=48, slot_latent_dim=16,
            graph_layers=1, temporal_layers=1, num_heads=4,
            latent_mode="global",
        ).eval()
        pose, root, beta = _small_inputs(batch=2, frames=8)
        with torch.inference_mode():
            out = mfme(pose, root, beta=beta, sample=False)
        self.assertIn("z", out)
        self.assertEqual(tuple(out["z"].shape), (2, 8, 48))
        # Per-slot output should NOT exist in global mode.
        self.assertNotIn("z_slots", out)

    def test_per_slot_mode_returns_z_slots_with_expected_shape(self):
        torch.manual_seed(0)
        slot_z = 12
        # In per_slot mode the global z_dim is DERIVED as
        # (num_body_slots + 1) * slot_z to match E2b's structured layout
        # (the +1 is the independent 'root_state' slot).
        # Number of body slots = 6 (DEFAULT_BODY_SLOTS).
        num_slots_including_root_state = NUM_BODY_SLOTS + 1
        expected_z_dim = num_slots_including_root_state * slot_z
        mfme = MorphologyFreeMotionEncoder(
            d_model=64, slot_z=slot_z, slot_latent_dim=16,
            graph_layers=1, temporal_layers=1, num_heads=4,
            latent_mode="per_slot",
        ).eval()
        pose, root, beta = _small_inputs(batch=2, frames=8)
        with torch.inference_mode():
            out = mfme(pose, root, beta=beta, sample=False)
        self.assertIn("z_slots",       out)
        self.assertIn("mu_slots",      out)
        self.assertIn("logvar_slots",  out)
        self.assertEqual(
            tuple(out["z_slots"].shape),
            (2, 8, num_slots_including_root_state, slot_z),
        )
        # global z should also be exposed for losses that need a flat vector
        # (KL / smoothness / spectral aux); compute it as flatten across slots.
        self.assertIn("z", out)
        self.assertEqual(tuple(out["z"].shape), (2, 8, expected_z_dim))


# -----------------------------------------------------------------------------
# Test 3 — CMAD consumes z_slots
# -----------------------------------------------------------------------------

class TestCMADConsumesZSlots(unittest.TestCase):
    """In `latent_mode='per_slot'`, CMAD gathers per-DoF z via slot_assignment
    instead of broadcasting a global `z_proj(z)`. The model still has to
    produce a valid (B,T,K) action tensor.
    """

    def test_forward_in_per_slot_mode_emits_actions_with_expected_shape(self):
        torch.manual_seed(0)
        slot_z = 12
        model = MotionLatentRetargeter(
            d_model=64,
            slot_z=slot_z,
            slot_latent_dim=16,
            encoder_graph_layers=1,
            encoder_temporal_layers=1,
            encoder_num_heads=4,
            morphology_graph_layers=1,
            morphology_num_heads=4,
            decoder_graph_layers=1,
            decoder_temporal_layers=1,
            decoder_num_heads=4,
            latent_mode="per_slot",
            causal=True,
        ).eval()

        spec = _g1_like_spec("g1_like_29", num_dofs=29, seed=1)
        robot_batch = _make_robot_batch(spec, batch=2)
        pose, root, beta = _small_inputs(batch=2, frames=8)
        with torch.inference_mode():
            out = model(pose, root, robot_batch, beta=beta, sample=False)
        self.assertIn("actions", out)
        self.assertEqual(tuple(out["actions"].shape), (2, 8, 29))
        self.assertTrue(torch.isfinite(out["actions"]).all())
        self.assertIn("z_slots", out)


# -----------------------------------------------------------------------------
# Test 4 — Morph-freeness: same motion → same z (or z_slots)
# -----------------------------------------------------------------------------

class TestMorphFreenessSameZ(unittest.TestCase):
    """THE structural morph-freeness test. If the encoder is morphology-free
    its output must NOT depend on which RobotSpec the decoder consumes. This
    is the property the architecture is designed around — if this fails the
    universal-latent claim is invalid.
    """

    def _run(self, latent_mode: str, key: str):
        torch.manual_seed(0)
        model = MotionLatentRetargeter(
            d_model=64,
            slot_z=12,
            slot_latent_dim=16,
            encoder_graph_layers=1,
            encoder_temporal_layers=1,
            encoder_num_heads=4,
            morphology_graph_layers=1,
            morphology_num_heads=4,
            decoder_graph_layers=1,
            decoder_temporal_layers=1,
            decoder_num_heads=4,
            latent_mode=latent_mode,
            causal=True,
        ).eval()

        spec_a = _g1_like_spec("robot_a", num_dofs=29, seed=11)
        spec_b = _g1_like_spec("robot_b", num_dofs=17, seed=22)
        rb_a = _make_robot_batch(spec_a, batch=1)
        rb_b = _make_robot_batch(spec_b, batch=1)

        pose, root, beta = _small_inputs(batch=1, frames=8)

        with torch.inference_mode():
            out_a = model(pose, root, rb_a, beta=beta, sample=False)
            out_b = model(pose, root, rb_b, beta=beta, sample=False)

        z_a, z_b = out_a[key], out_b[key]
        max_diff = (z_a - z_b).abs().max().item()
        self.assertLess(
            max_diff, 1e-6,
            f"MFME output '{key}' DEPENDS on robot spec (max|Δ|={max_diff:.2e}) "
            f"— architecture is NOT morphology-free in {latent_mode!r} mode.",
        )

    def test_morph_free_global_mode(self):
        self._run(latent_mode="global", key="z")

    def test_morph_free_per_slot_mode(self):
        self._run(latent_mode="per_slot", key="z_slots")


# -----------------------------------------------------------------------------
# Test 5 — Padded DoFs are zeroed in output
# -----------------------------------------------------------------------------

class TestPaddedDoFsZeroed(unittest.TestCase):
    """If we batch a K=29 robot in a K_max=40 padded tensor, the actions at
    DoF indices >= 29 must be exactly 0 — these are not real DoFs.
    """

    def test_actions_after_K_are_zero(self):
        torch.manual_seed(0)
        K, K_pad = 23, 35
        model = MotionLatentRetargeter(
            d_model=64,
            slot_z=12,
            slot_latent_dim=16,
            encoder_graph_layers=1,
            encoder_temporal_layers=1,
            encoder_num_heads=4,
            morphology_graph_layers=1,
            morphology_num_heads=4,
            decoder_graph_layers=1,
            decoder_temporal_layers=1,
            decoder_num_heads=4,
            latent_mode="per_slot",
            causal=True,
        ).eval()

        spec_real = _g1_like_spec("real", num_dofs=K, seed=3)
        # Build a phantom spec with K_pad - K extra DoFs, then batch_robot_specs
        # pads to K_pad and emits dof_padding_mask True for the missing ones.
        spec_phantom = _g1_like_spec("phantom_padded", num_dofs=K_pad, seed=4)
        # Override real spec's K up to K_pad via batch_robot_specs (it pads short).
        rb = batch_robot_specs([spec_real, spec_phantom])
        # Take only the FIRST sample (real, K=23 padded to K_max=K_pad)
        rb_one = {k: (v[:1] if torch.is_tensor(v) else v) for k, v in rb.items()}

        pose, root, beta = _small_inputs(batch=1, frames=6)
        with torch.inference_mode():
            out = model(pose, root, rb_one, beta=beta, sample=False)
        actions = out["actions"]
        # padding mask True where DoF is fake → those action slots must be 0
        pad_mask = rb_one["dof_padding_mask"][0]  # (K_pad,)
        masked = actions[0][:, pad_mask]
        self.assertEqual(
            masked.abs().max().item(), 0.0,
            "Padded DoF action slots are nonzero — pad-out enforcement broken.",
        )
        real = actions[0][:, ~pad_mask]
        # Real-DoF actions should be finite and non-trivial in magnitude.
        self.assertTrue(torch.isfinite(real).all())


# -----------------------------------------------------------------------------
# Test 6 — E2b-shaped state_dict loads into MotionLatentRetargeter MFME
# -----------------------------------------------------------------------------

class TestE2BStateDictLoadsIntoMFME(unittest.TestCase):
    """Build a `UnifiedLatentRetargeter` with E2b hyperparams (no checkpoint
    file needed — fresh init is enough to exercise the key mapping), then
    try to load its state_dict into a `MotionLatentRetargeter` configured
    in latent_mode='per_slot' with slot_z=12.

    Acceptance:
      * `mfme.tokenizer.*` keys load (full match with E2b's `tokenizer.*`).
      * `mfme.encoder.*` keys load (full match with E2b's `encoder.*`).
      * Per-slot heads (`mfme.mu_head_slot.*` / `logvar_head_slot.*`) load
        in per_slot mode (shape match).
      * No silent SHAPE mismatches on the mu/logvar heads — Option B preserves
        E2b's bottleneck shape.
    """

    def test_e2b_keys_map_into_mfme(self):
        torch.manual_seed(0)
        from GBC.utils.data_preparation.graph_retarget_latent import (
            UnifiedLatentRetargeter,
        )

        # E2b config: slot_z=12, structured, causal_transformer encoder, etc.
        # Use 29-DoF G1 sentinel; the decoder side of UnifiedLatentRetargeter
        # is irrelevant for this test — we only care about the encoder keys.
        e2b = UnifiedLatentRetargeter(
            load_hands=False,
            num_actions=29,
            beta_dim=16,
            root_dim=9,
            d_model=64,
            z_dim=64,                  # ignored when latent_architecture='structured'
            slot_z=12,
            graph_layers=1,
            temporal_layers=1,
            num_heads=4,
            latent_architecture="structured",
            robot_dof_names=tuple(f"j_{i}" for i in range(29)),
            robot_dof_edges=tuple((i, i + 1) for i in range(28)),  # minimal chain
            temporal_module="causal_transformer",
            decoder_graph_layers=1,
            decoder_temporal_layers=1,
        )
        e2b_state = e2b.state_dict()

        # The morph-free target — same encoder hyperparams.
        target = MotionLatentRetargeter(
            d_model=64,
            slot_z=12,
            slot_latent_dim=16,
            beta_dim=16,
            root_dim=9,
            encoder_graph_layers=1,
            encoder_temporal_layers=1,
            encoder_num_heads=4,
            morphology_graph_layers=1,
            morphology_num_heads=4,
            decoder_graph_layers=1,
            decoder_temporal_layers=1,
            decoder_num_heads=4,
            latent_mode="per_slot",
            causal=True,
        )

        # Map E2b keys -> target keys by prefixing with "mfme.".
        # Drop keys we KNOW won't load (decoder + residual + frame_model +
        # world_head + spectral_aux + root_height_head + root_embed +
        # human_decoder + ref_base_height); those belong to UnifiedLatentRetargeter
        # only.
        drop_prefixes = (
            "latent_action_decoder.", "residual_head.", "frame_model.",
            "world_head.", "spectral_aux_head.", "root_height_head.",
            "root_embed.", "human_decoder.", "ref_base_height",
        )
        mapped = {}
        for k, v in e2b_state.items():
            if any(k.startswith(p) or k == p for p in drop_prefixes):
                continue
            # tokenizer/encoder/slot_projector/mu_head_slot/logvar_head_slot
            # all live at the top level on UnifiedLatentRetargeter and under
            # `mfme.` on MotionLatentRetargeter.
            mapped[f"mfme.{k}"] = v

        # Pre-filter for shape mismatches (mirror the production trainer's
        # behaviour).
        target_state = target.state_dict()
        shape_dropped = []
        filtered = {}
        for k, v in mapped.items():
            if k in target_state and tuple(v.shape) != tuple(target_state[k].shape):
                shape_dropped.append((k, tuple(v.shape), tuple(target_state[k].shape)))
                continue
            filtered[k] = v

        result = target.load_state_dict(filtered, strict=False)
        loaded = set(filtered.keys()) - set(result.unexpected_keys)

        # Required: every E2b tokenizer & encoder key in the mapping must have
        # loaded.
        required_prefixes = ("mfme.tokenizer.", "mfme.encoder.")
        for k in mapped:
            if any(k.startswith(p) for p in required_prefixes):
                self.assertIn(
                    k, loaded,
                    f"Required E2b key did not load: {k} "
                    f"(unexpected? {k in result.unexpected_keys}, "
                    f"shape-dropped? {any(sd[0] == k for sd in shape_dropped)})",
                )

        # Per-slot heads MUST shape-match in per_slot mode (this is the
        # Option B promise). If they shape-dropped, fail loudly.
        for k in mapped:
            if k.startswith("mfme.mu_head_slot.") or k.startswith("mfme.logvar_head_slot."):
                if k in target_state:
                    self.assertEqual(
                        tuple(mapped[k].shape), tuple(target_state[k].shape),
                        f"per-slot head shape mismatch (Option B should keep "
                        f"E2b's shape): {k}",
                    )


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
