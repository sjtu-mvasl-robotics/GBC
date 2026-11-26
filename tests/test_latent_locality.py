"""End-to-end spatial-locality gate for the structured UnifiedLatentRetargeter.

This is the primary acceptance test for the latent-locality-leak fix (plan
2026-05-28). It takes the autograd Jacobian of a robot DoF's output w.r.t. the
SMPL-H input joints (pose_aa), through the WHOLE model (tokenizer -> encoder ->
per-slot bottleneck -> routed/masked decoder), so it catches encoder-side
leakage as well as decoder-side (the latent z is per-slot, so a decoder-only
Jacobian would not be enough).

Acceptance: a robot DoF's output depends only on its kinematically-relevant
human region (+ shared root), not on unrelated regions. Concretely:
    leakage = ||d output / d unrelated-region-joints|| / ||d output / d region-joints|| < 0.05

The structured path owns an isolated, pelvis-only 'root_state' slot (no slot
edges, bypasses the joint-tree attention). The decoder shares THAT slot into
every DoF, so root context carries zero limb info and arm/leg isolation holds
with the default --decoder-root-slot-into-arms (True).

Measured at random init (graph_layers=2, the model default; 6 seeds):
    left_hip arm/leg ~ 0.0005 (max 0.001)   left_shoulder leg/arm ~ 0.005 (max 0.006)
i.e. essentially zero cross-region leakage — far under the 0.05 bar.
"""

import unittest

import torch

from GBC.utils.data_preparation.graph_retarget_latent import (
    DEFAULT_SLOT_JOINTS,
    UnifiedLatentRetargeter,
)

# 29-DoF Unitree G1 ordering (legs, waist, arms).
G1_DOF_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_yaw_joint",
    "left_hip_yaw_joint",  # pad to 29; routing is keyword-based so duplicates are fine
)

# Chain edges per limb group (NO root clique) — matches --no-robot-dof-root-edges.
_GROUPS = [list(range(0, 6)), list(range(6, 12)), list(range(12, 15)),
           list(range(15, 22)), list(range(22, 29))]
G1_DOF_EDGES = tuple((a, b) for g in _GROUPS for a, b in zip(g[:-1], g[1:]))

LEFT_ARM_JOINTS = list(DEFAULT_SLOT_JOINTS["left_arm"])   # (15, 17, 19)
LEFT_LEG_JOINTS = list(DEFAULT_SLOT_JOINTS["left_leg"])   # (0, 3, 6, 9)


def _build(seed: int, *, root_slot_into_arms: bool, graph_layers: int = 2,
           decoder_context: str = "masked_graph_hidden") -> UnifiedLatentRetargeter:
    torch.manual_seed(seed)
    return UnifiedLatentRetargeter(
        num_actions=len(G1_DOF_NAMES),
        beta_dim=16,
        d_model=64,
        slot_z=48,
        graph_layers=graph_layers,
        temporal_layers=1,
        num_heads=4,
        frame_embedding_dim=16,
        frame_joint_embedding_dim=16,
        frame_num_heads=4,
        frame_num_layers=1,
        dropout=0.0,
        latent_architecture="structured",
        robot_dof_names=G1_DOF_NAMES,
        robot_dof_edges=G1_DOF_EDGES,
        robot_dof_features=torch.randn(len(G1_DOF_NAMES), 21),
        decoder_graph_layers=graph_layers,
        decoder_temporal_layers=1,
        decoder_context=decoder_context,
        decoder_root_slot_into_arms=root_slot_into_arms,
    ).eval()


def _leak_ratio(model, out_dof_idxs, src_joints, other_joints, seed) -> float:
    """||d(out)/d(src joints)|| / ||d(out)/d(other joints)|| for one batch."""
    torch.manual_seed(1000 + seed)
    batch, window = 2, 8
    pose = torch.randn(batch, window, 21, 3, requires_grad=True)
    root = torch.randn(batch, window, 9)          # root not differentiated
    beta = torch.randn(batch, 16)
    out = model(
        pose_body=pose.reshape(batch, window, 63),
        root_features=root,
        beta=beta,
        sample=False,
        use_frame_path=False,
    )
    objective = (out["actions"][:, :, out_dof_idxs] ** 2).sum()
    (grad,) = torch.autograd.grad(objective, pose)
    src = grad[:, :, src_joints, :].abs().sum().item()
    other = grad[:, :, other_joints, :].abs().sum().item()
    return src / (other + 1e-12)


class LatentLocalityTests(unittest.TestCase):
    SEEDS = range(5)
    BAR = 0.05

    def _hip_out(self, model):
        return [G1_DOF_NAMES.index("left_hip_pitch_joint"),
                G1_DOF_NAMES.index("left_hip_roll_joint")]

    def _shoulder_out(self, model):
        return [G1_DOF_NAMES.index("left_shoulder_pitch_joint"),
                G1_DOF_NAMES.index("left_shoulder_roll_joint")]

    def test_leg_dof_does_not_leak_from_arm(self):
        """left_hip output must depend on left-leg joints, not left-arm joints.

        Uses the default root_slot_into_arms=True: the pure root_state slot is
        shared into every DoF without leaking, so this holds out of the box."""
        ratios = [
            _leak_ratio(_build(s, root_slot_into_arms=True), self._hip_out(None),
                        LEFT_ARM_JOINTS, LEFT_LEG_JOINTS, s)
            for s in self.SEEDS
        ]
        mean = sum(ratios) / len(ratios)
        self.assertLess(mean, self.BAR, f"hip arm/leg leakage {mean:.4f} >= {self.BAR}; ratios={ratios}")

    def test_arm_dof_does_not_leak_from_leg(self):
        """left_shoulder output must depend on left-arm joints, not left-leg joints.

        Default root_slot_into_arms=True is safe BECAUSE the shared root slot is
        the isolated, pelvis-only root_state slot (carries no leg info)."""
        ratios = [
            _leak_ratio(_build(s, root_slot_into_arms=True), self._shoulder_out(None),
                        LEFT_LEG_JOINTS, LEFT_ARM_JOINTS, s)
            for s in self.SEEDS
        ]
        mean = sum(ratios) / len(ratios)
        self.assertLess(mean, self.BAR, f"shoulder leg/arm leakage {mean:.4f} >= {self.BAR}; ratios={ratios}")

    def test_root_state_slot_is_independent_and_shared(self):
        """The structured path owns an isolated 'root_state' slot, and the decoder
        shares THAT slot (pure pelvis) rather than the limb-aggregating global_root."""
        model = _build(0, root_slot_into_arms=True)
        self.assertIn("root_state", model.slots)
        dec = model.latent_action_decoder
        self.assertEqual(model.slots[dec.root_slot_idx], "root_state")
        # root_state has no slot edges -> isolated in GraphFuse (pure pelvis).
        from GBC.utils.data_preparation.graph_retarget_latent import DEFAULT_BODY_EDGES
        edge_slots = {s for e in DEFAULT_BODY_EDGES for s in e}
        self.assertNotIn("root_state", edge_slots)

    def test_structured_encoder_is_slot_local(self):
        """A0 structural invariants: per-slot temporal attention + tree slot graph."""
        model = _build(0, root_slot_into_arms=True)
        self.assertTrue(getattr(model.encoder, "per_slot_temporal", False))
        self.assertFalse(model.encoder.graph_blocks[0].root_global_hub)


class BaselinePreservationTests(unittest.TestCase):
    """The structured locality changes are all gated on latent_architecture ==
    'structured'. The baseline path must keep the legacy encoder behaviour
    (full T*S temporal attention + root-as-global-hub slot graph) and a flat z."""

    def _build_baseline(self, seed):
        torch.manual_seed(seed)
        return UnifiedLatentRetargeter(
            num_actions=29, beta_dim=16, d_model=32, z_dim=64,
            graph_layers=2, temporal_layers=2, num_heads=4,
            frame_embedding_dim=16, frame_joint_embedding_dim=16,
            frame_num_heads=4, frame_num_layers=1, dropout=0.0,
            latent_architecture="baseline",
        ).eval()

    def test_baseline_uses_legacy_encoder(self):
        model = self._build_baseline(0)
        self.assertFalse(getattr(model.encoder, "per_slot_temporal", True))
        self.assertTrue(model.encoder.graph_blocks[0].root_global_hub)
        self.assertEqual(model.z_dim, 64)  # baseline keeps the passed z_dim
        self.assertTrue(hasattr(model, "mu_head"))
        self.assertFalse(hasattr(model, "mu_head_slot"))

    def test_baseline_forward_is_deterministic_and_flat(self):
        torch.manual_seed(7)
        pose = torch.randn(2, 6, 63)
        root = torch.randn(2, 6, 9)
        beta = torch.randn(2, 16)
        out_a = self._build_baseline(0)(pose_body=pose, root_features=root, beta=beta,
                                        sample=False, use_frame_path=False)
        out_b = self._build_baseline(0)(pose_body=pose, root_features=root, beta=beta,
                                        sample=False, use_frame_path=False)
        self.assertEqual(out_a["z"].shape, (2, 6, 64))  # flat global z, not per-slot
        self.assertTrue(torch.allclose(out_a["actions"], out_b["actions"]))


if __name__ == "__main__":
    unittest.main()
