import unittest

import torch

from GBC.utils.data_preparation.graph_retarget_latent import (
    DEFAULT_BODY_SLOTS,
    GraphRetargetVAE,
    UnifiedLatentRetargeter,
)


class GraphRetargetVAETests(unittest.TestCase):
    def test_forward_returns_retarget_heads_and_handles_missing_slots(self):
        torch.manual_seed(0)
        batch_size = 2
        window = 5
        num_joints = 21
        action_dim = 29
        beta_dim = 16

        model = GraphRetargetVAE(
            num_human_joints=num_joints,
            robot_action_dim=action_dim,
            beta_dim=beta_dim,
            d_model=64,
            z_dim=128,
            graph_layers=2,
            temporal_layers=1,
            num_heads=4,
            future_offsets=(1, 3),
            dropout=0.0,
        )
        model.eval()

        pose_aa = torch.randn(batch_size, window, num_joints, 3)
        root_pose = torch.randn(batch_size, window, 9)
        beta = torch.randn(batch_size, beta_dim)
        part_mask = torch.ones(batch_size, len(DEFAULT_BODY_SLOTS), dtype=torch.bool)
        part_mask[0, DEFAULT_BODY_SLOTS.index("left_arm")] = False

        with torch.no_grad():
            output = model(pose_aa=pose_aa, root_pose=root_pose, beta=beta, part_mask=part_mask)

        self.assertEqual(output["z"].shape, (batch_size, window, 128))
        self.assertEqual(output["mu"].shape, (batch_size, window, 128))
        self.assertEqual(output["logvar"].shape, (batch_size, window, 128))
        self.assertEqual(output["slot_latents"].shape[:3], (batch_size, window, len(DEFAULT_BODY_SLOTS)))
        self.assertEqual(output["human_pose_aa"].shape, (batch_size, window, num_joints, 3))
        self.assertEqual(output["human_root_pose"].shape, (batch_size, window, 9))
        self.assertEqual(output["robot_root_pose"].shape, (batch_size, window, 9))
        self.assertEqual(output["robot_actions"].shape, (batch_size, window, action_dim))
        self.assertEqual(output["future_slots"].shape[:4], (batch_size, window, 2, len(DEFAULT_BODY_SLOTS)))
        self.assertTrue(torch.isfinite(output["z"]).all())
        self.assertTrue(torch.isfinite(output["robot_actions"]).all())

    def test_unified_latent_is_per_timestep_and_variable_length(self):
        torch.manual_seed(1)
        batch_size = 2
        beta_dim = 16
        action_dim = 29
        robot_dof_edges = tuple((idx, idx + 1) for idx in range(action_dim - 1))
        robot_dof_features = torch.randn(action_dim, 21)
        # Structured path derives z_dim = num_slots * slot_z (overriding z_dim)
        # and appends an isolated 'root_state' slot, so S = 6 + 1 = 7.
        slot_z = 4
        model = UnifiedLatentRetargeter(
            num_actions=action_dim,
            beta_dim=beta_dim,
            d_model=32,
            z_dim=999,  # ignored for structured; derived from slot_z
            slot_z=slot_z,
            graph_layers=1,
            temporal_layers=1,
            num_heads=4,
            frame_embedding_dim=16,
            frame_joint_embedding_dim=16,
            frame_num_heads=4,
            frame_num_layers=1,
            dropout=0.0,
            latent_architecture="structured",
            robot_dof_edges=robot_dof_edges,
            robot_dof_features=robot_dof_features,
        )
        self.assertIn("root_state", model.slots)
        self.assertEqual(len(model.slots), len(DEFAULT_BODY_SLOTS) + 1)
        z_global_dim = model.z_dim
        self.assertEqual(model.z_dim, len(model.slots) * slot_z)
        model.train()

        for window in (3, 7):
            pose_body = torch.randn(batch_size, window, 21 * 3)
            root_features = torch.randn(batch_size, window, 9)
            beta = torch.randn(batch_size, beta_dim)
            output = model(
                pose_body=pose_body,
                root_features=root_features,
                beta=beta,
                sample=False,
                use_frame_path=False,
            )
            self.assertEqual(output["z"].shape, (batch_size, window, z_global_dim))
            self.assertEqual(output["latent_actions"].shape, (batch_size, window, action_dim))
            self.assertEqual(output["actions"].shape, (batch_size, window, action_dim))
            self.assertEqual(output["root_height"].shape, (batch_size, window, 1))
            self.assertTrue(torch.allclose(output["actions"], output["latent_actions"]))
            self.assertTrue(torch.allclose(output["residual"], torch.zeros_like(output["residual"])))
            self.assertTrue(torch.isfinite(output["z"]).all())
            self.assertTrue(torch.isfinite(output["root_height"]).all())

        loss = output["latent_actions"].square().mean() + output["z"].square().mean() + output["root_height"].square().mean()
        loss.backward()
        grad_sum = 0.0
        for name, param in model.named_parameters():
            if ("encoder" in name or "latent_action_decoder" in name) and param.grad is not None:
                grad_sum += float(param.grad.abs().sum().item())
        self.assertGreater(grad_sum, 0.0)
        feature_proj_grad = 0.0
        for name, param in model.named_parameters():
            if name.startswith("latent_action_decoder.robot_dof_feature_proj") and param.grad is not None:
                feature_proj_grad += float(param.grad.abs().sum().item())
        self.assertGreater(feature_proj_grad, 0.0)
        frame_grad = 0.0
        for name, param in model.named_parameters():
            if name.startswith("frame_model.") and param.grad is not None:
                frame_grad += float(param.grad.abs().sum().item())
        self.assertEqual(frame_grad, 0.0)


if __name__ == "__main__":
    unittest.main()
