import unittest

import torch

from GBC.utils.data_preparation.mesh_anchor_smplh_fit import (
    SurfaceAnchorSpec,
    barycentric_sample,
    bbox_surface_vertex_indices,
    default_g1_t_pose_action,
    extreme_patch_grid,
    g1_init_rotation_map,
    g1_surface_anchor_specs,
    resolve_link_name,
    transform_points,
)


class MeshAnchorSmplhFitTests(unittest.TestCase):
    def test_barycentric_sample_keeps_vertex_gradients(self):
        vertices = torch.tensor(
            [[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]],
            requires_grad=True,
        )
        faces = torch.tensor([[0, 1, 2]], dtype=torch.long)
        face_indices = torch.tensor([0], dtype=torch.long)
        bary = torch.tensor([[0.25, 0.25, 0.50]])

        points = barycentric_sample(vertices, faces, face_indices, bary)

        self.assertTrue(torch.allclose(points[0, 0], torch.tensor([0.5, 1.0, 0.0])))
        points.sum().backward()
        self.assertIsNotNone(vertices.grad)
        self.assertTrue(torch.all(vertices.grad[0, :, 0] > 0))

    def test_transform_points_keeps_transform_gradients(self):
        transform = torch.eye(4).unsqueeze(0).requires_grad_()
        local_points = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 1.0]])

        world_points = transform_points(transform, local_points)
        loss = world_points[..., 2].sum()
        loss.backward()

        self.assertEqual(world_points.shape, (1, 2, 3))
        self.assertIsNotNone(transform.grad)
        self.assertGreater(transform.grad[0, 2, 3].item(), 0.0)

    def test_extreme_patch_grid_selects_bottom_patch(self):
        vertices = torch.tensor(
            [
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [-1.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [-1.0, -1.0, 2.0],
                [1.0, -1.0, 2.0],
                [-1.0, 1.0, 2.0],
                [1.0, 1.0, 2.0],
            ]
        )

        patch = extreme_patch_grid(
            vertices,
            normal_axis=2,
            side="min",
            u_axis=0,
            v_axis=1,
            grid_size=(2, 2),
            band_fraction=0.1,
        )

        self.assertEqual(patch.shape, (4, 3))
        self.assertTrue(torch.allclose(patch[:, 2], torch.zeros(4)))
        self.assertEqual(set(patch[:, 0].tolist()), {-1.0, 1.0})
        self.assertEqual(set(patch[:, 1].tolist()), {-1.0, 1.0})

    def test_bbox_surface_vertex_indices_selects_fixed_grid(self):
        vertices = torch.tensor(
            [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [-1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
            ]
        )

        indices = bbox_surface_vertex_indices(vertices, grid_size=(2, 2, 2))

        self.assertEqual(indices.shape, (8,))
        self.assertEqual(set(indices.tolist()), set(range(8)))

    def test_default_g1_t_pose_action_sets_expected_joints(self):
        dof_names = [
            "right_shoulder_roll_joint",
            "left_shoulder_roll_joint",
            "right_elbow_joint",
            "left_elbow_joint",
            "waist_yaw_joint",
        ]

        action = default_g1_t_pose_action(dof_names)

        self.assertTrue(torch.isclose(action[0], torch.tensor(-torch.pi / 2)))
        self.assertTrue(torch.isclose(action[1], torch.tensor(torch.pi / 2)))
        self.assertTrue(torch.isclose(action[2], torch.tensor(torch.pi / 2)))
        self.assertTrue(torch.isclose(action[3], torch.tensor(torch.pi / 2)))
        self.assertEqual(action[4].item(), 0.0)

    def test_g1_init_rotation_map_matches_existing_smplh_fit(self):
        rotation_map = g1_init_rotation_map()

        self.assertEqual(rotation_map["L_Elbow"], (0.0, -torch.pi / 2, 0.0))
        self.assertEqual(rotation_map["R_Elbow"], (0.0, torch.pi / 2, 0.0))

    def test_resolve_link_name_uses_ordered_candidates(self):
        link_meshes = {"head_link": [], "left_hand": []}

        link_name = resolve_link_name(link_meshes, ("floating_head", "head_link"))

        self.assertEqual(link_name, "head_link")
        self.assertIsNone(resolve_link_name(link_meshes, ("missing_a", "missing_b")))

    def test_g1_anchor_specs_are_explicit_preset_specs(self):
        specs = g1_surface_anchor_specs()
        by_name = {spec.name: spec for spec in specs}

        self.assertTrue(all(isinstance(spec, SurfaceAnchorSpec) for spec in specs))
        self.assertIn("head_link", by_name["head_surface"].robot_link_candidates)
        self.assertIn("left_shoulder_roll_link", by_name["left_shoulder_surface"].robot_link_candidates)
        self.assertIn("waist_yaw_link", by_name["waist_surface"].robot_link_candidates)
        self.assertIn("torso_link", by_name["torso_surface"].robot_link_candidates)


if __name__ == "__main__":
    unittest.main()
