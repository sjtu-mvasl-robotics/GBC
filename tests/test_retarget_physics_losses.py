import unittest
from pathlib import Path

import torch

from GBC.utils.data_preparation.retarget_physics_losses import (
    RetargetPhysicsLossConfig,
    body_shape_prior_loss,
    contact_height_loss,
    feet_distance_barrier_loss,
    foot_ground_penetration_loss,
    foot_sliding_speed_metrics,
    foot_sliding_loss,
    joint_limit_barrier_loss,
    load_mesh_anchor_fit,
    retarget_physics_loss,
)


class RetargetPhysicsLossTest(unittest.TestCase):
    def test_foot_sliding_loss_backpropagates_through_contact_feet(self):
        foot_positions = torch.tensor(
            [
                [
                    [[0.00, 0.00, 0.02], [0.30, 0.00, 0.02]],
                    [[0.05, 0.00, 0.02], [0.30, 0.00, 0.02]],
                    [[0.10, 0.00, 0.02], [0.30, 0.00, 0.02]],
                    [[0.15, 0.00, 0.02], [0.30, 0.00, 0.02]],
                ]
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        feet_contact = torch.tensor([[[1, 0], [1, 0], [1, 0], [1, 0]]], dtype=torch.bool)

        loss = foot_sliding_loss(foot_positions, feet_contact, fps=10.0)
        loss.backward()

        self.assertGreater(loss.item(), 0.0)
        self.assertIsNotNone(foot_positions.grad)
        self.assertGreater(foot_positions.grad.abs().sum().item(), 0.0)
        self.assertGreater(foot_positions.grad[..., 0, :2].abs().sum().item(), 0.0)
        self.assertEqual(foot_positions.grad[..., 1, :2].abs().sum().item(), 0.0)

    def test_foot_sliding_loss_ignores_swing_to_stance_landing_interval(self):
        foot_positions = torch.tensor(
            [
                [
                    [[0.00, 0.00, 0.10]],
                    [[0.50, 0.00, 0.02]],
                    [[0.50, 0.00, 0.02]],
                ]
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        feet_contact = torch.tensor([[[0], [1], [1]]], dtype=torch.bool)

        loss = foot_sliding_loss(foot_positions, feet_contact, fps=20.0)
        loss.backward()

        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(foot_positions.grad.abs().sum().item(), 0.0)

    def test_foot_sliding_loss_penalizes_planted_interval_motion_above_tolerance(self):
        foot_positions = torch.tensor(
            [
                [
                    [[0.00, 0.00, 0.02]],
                    [[0.02, 0.00, 0.02]],
                    [[0.04, 0.00, 0.02]],
                ]
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        feet_contact = torch.ones(1, 3, 1, dtype=torch.bool)

        loss = foot_sliding_loss(
            foot_positions,
            feet_contact,
            fps=20.0,
            speed_tolerance=0.10,
        )
        loss.backward()

        self.assertGreater(loss.item(), 0.0)
        self.assertGreater(foot_positions.grad.abs().sum().item(), 0.0)

    def test_foot_sliding_speed_metrics_report_raw_mps_without_hinge(self):
        foot_positions = torch.tensor(
            [
                [
                    [[0.00, 0.00, 0.02]],
                    [[0.02, 0.00, 0.02]],
                    [[0.04, 0.00, 0.02]],
                ]
            ],
            dtype=torch.float32,
        )
        feet_contact = torch.ones(1, 3, 1, dtype=torch.bool)

        loss = foot_sliding_loss(foot_positions, feet_contact, fps=20.0, speed_tolerance=0.30)
        metrics = foot_sliding_speed_metrics(
            foot_positions,
            feet_contact,
            fps=20.0,
            speed_threshold=0.30,
        )

        self.assertAlmostEqual(loss.item(), 0.01, places=6)
        self.assertAlmostEqual(metrics["mean_mps"].item(), 0.40, places=6)
        self.assertAlmostEqual(metrics["max_mps"].item(), 0.40, places=6)
        self.assertAlmostEqual(metrics["slip_frac"].item(), 1.0, places=6)

    def test_foot_sliding_loss_uses_soft_contact_interval_weights(self):
        foot_positions = torch.tensor(
            [
                [
                    [[0.00, 0.00, 0.02]],
                    [[0.02, 0.00, 0.02]],
                    [[0.04, 0.00, 0.02]],
                ]
            ],
            dtype=torch.float32,
        )
        soft = torch.tensor([[[0.0], [0.5], [1.0]]], dtype=torch.float32)

        per_interval = foot_sliding_loss(
            foot_positions,
            soft,
            fps=20.0,
            reduction="none",
        )

        self.assertEqual(tuple(per_interval.shape), (1, 2, 1))
        self.assertEqual(per_interval[0, 0, 0].item(), 0.0)
        self.assertGreater(per_interval[0, 1, 0].item(), 0.0)

    def test_ground_contact_distance_and_joint_losses_are_differentiable(self):
        foot_positions = torch.tensor(
            [
                [
                    [[0.00, 0.00, -0.04], [0.10, 0.00, 0.08]],
                    [[0.01, 0.00, 0.09], [0.13, 0.00, 0.01]],
                ]
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        feet_contact = torch.ones(1, 2, 2, dtype=torch.bool)

        loss = (
            foot_ground_penetration_loss(foot_positions)
            + contact_height_loss(foot_positions, feet_contact, clearance=0.02)
            + feet_distance_barrier_loss(foot_positions, min_distance=0.20, max_distance=0.50)
        )
        loss.backward()

        self.assertGreater(loss.item(), 0.0)
        self.assertIsNotNone(foot_positions.grad)
        self.assertGreater(foot_positions.grad.abs().sum().item(), 0.0)

        actions = torch.tensor([[[1.2, -1.3, 0.1]]], dtype=torch.float32, requires_grad=True)
        action_min = torch.tensor([-1.0, -1.0, -0.5])
        action_max = torch.tensor([1.0, 1.0, 0.5])

        action_loss = joint_limit_barrier_loss(actions, action_min, action_max)
        action_loss.backward()

        self.assertGreater(action_loss.item(), 0.0)
        self.assertIsNotNone(actions.grad)
        self.assertGreater(actions.grad.abs().sum().item(), 0.0)
        self.assertEqual(actions.grad[..., 2].abs().sum().item(), 0.0)

    def test_aggregate_loss_returns_components_and_backpropagates(self):
        foot_positions = torch.tensor(
            [
                [
                    [[0.00, 0.00, -0.02], [0.12, 0.00, 0.05]],
                    [[0.04, 0.00, 0.04], [0.14, 0.00, 0.05]],
                    [[0.08, 0.00, 0.04], [0.16, 0.00, 0.05]],
                ]
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        actions = torch.tensor([[[1.1, 0.0], [0.0, -1.2], [0.2, 0.1]]], requires_grad=True)
        feet_contact = torch.tensor([[[1, 1], [1, 1], [1, 1]]], dtype=torch.bool)
        action_min = torch.tensor([-1.0, -1.0])
        action_max = torch.tensor([1.0, 1.0])

        losses = retarget_physics_loss(
            foot_positions,
            feet_contact=feet_contact,
            actions=actions,
            action_min=action_min,
            action_max=action_max,
            config=RetargetPhysicsLossConfig(fps=10.0, contact_clearance=0.02),
        )
        losses["total"].backward()

        self.assertIn("foot_slide", losses)
        self.assertIn("ground_penetration", losses)
        self.assertIn("contact_height", losses)
        self.assertIn("feet_distance", losses)
        self.assertIn("joint_limit", losses)
        self.assertGreater(losses["total"].item(), 0.0)
        self.assertIsNotNone(foot_positions.grad)
        self.assertIsNotNone(actions.grad)
        self.assertGreater(foot_positions.grad.abs().sum().item(), 0.0)
        self.assertGreater(actions.grad.abs().sum().item(), 0.0)

    def test_mesh_anchor_fit_reference_can_drive_body_shape_prior(self):
        fixture_path = (
            Path(__file__).resolve().parents[1]
            / "outputs"
            / "mesh_anchor_smplh_fit_g1_posefix_10000"
            / "mesh_anchor_fit.pt"
        )
        if not fixture_path.exists():
            self.skipTest(f"Missing mesh-anchor fit fixture: {fixture_path}")
        reference = load_mesh_anchor_fit(fixture_path)

        self.assertEqual(tuple(reference.beta.shape), (1, 16))
        self.assertEqual(tuple(reference.dmpls.shape), (1, 8))
        self.assertEqual(tuple(reference.scale.shape), (1,))
        self.assertIn("init", reference.fit_poses)

        beta = (reference.beta + 0.05).detach().requires_grad_(True)
        dmpls = (reference.dmpls - 0.02).detach().requires_grad_(True)
        scale = (reference.scale + 0.01).detach().requires_grad_(True)

        loss = body_shape_prior_loss(
            beta,
            reference.beta,
            pred_dmpls=dmpls,
            reference_dmpls=reference.dmpls,
            pred_scale=scale,
            reference_scale=reference.scale,
        )
        loss.backward()

        self.assertGreater(loss.item(), 0.0)
        self.assertGreater(beta.grad.abs().sum().item(), 0.0)
        self.assertGreater(dmpls.grad.abs().sum().item(), 0.0)
        self.assertGreater(scale.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
