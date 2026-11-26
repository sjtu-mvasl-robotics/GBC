import unittest

import torch

from GBC.utils.data_preparation.mesh_anchor_smplh_fit import (
    SurfaceAnchorSpec,
    barycentric_sample,
    bbox_surface_vertex_indices,
    default_g1_t_pose_action,
    default_gr3_t_pose_action,
    default_h1_t_pose_action,
    extreme_patch_grid,
    g1_init_rotation_map,
    g1_surface_anchor_specs,
    gr3_init_rotation_map,
    gr3_surface_anchor_specs,
    h1_init_rotation_map,
    h1_surface_anchor_specs,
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

    # Fields that describe the SMPL-H (human) side of an anchor. These are
    # morphology-independent and MUST be identical across robot presets — only
    # robot_link_candidates may differ. Guards the shared-builder refactor.
    HUMAN_FIELDS = (
        "human_mode", "weight", "human_joint_indices", "human_side_axis",
        "human_side_sign", "human_normal_axis", "human_u_axis", "human_v_axis",
        "human_grid_size_2d", "human_grid_size_3d", "human_band_fraction",
        "human_candidate_count",
    )

    def test_g1_preset_human_side_regression(self):
        # The refactor onto a shared builder must leave G1's spec byte-identical.
        # Pin the per-anchor human-side values that produced the existing fit.
        by_name = {s.name: s for s in g1_surface_anchor_specs()}
        self.assertEqual(
            [s.name for s in g1_surface_anchor_specs()],
            ["pelvis_surface", "waist_surface", "torso_surface", "left_foot_sole",
             "right_foot_sole", "head_surface", "left_hand_surface",
             "right_hand_surface", "left_shoulder_surface", "right_shoulder_surface"],
        )
        self.assertEqual(by_name["pelvis_surface"].human_joint_indices, (0, 1, 2))
        self.assertEqual(by_name["pelvis_surface"].human_candidate_count, 700)
        self.assertEqual(by_name["pelvis_surface"].weight, 2.0)
        self.assertEqual(by_name["waist_surface"].human_joint_indices, (3, 6))
        self.assertEqual(by_name["waist_surface"].weight, 2.5)
        self.assertEqual(by_name["torso_surface"].human_joint_indices, (6, 9, 12))
        self.assertEqual(by_name["head_surface"].human_joint_indices, (15,))
        self.assertEqual(by_name["head_surface"].weight, 3.0)
        self.assertEqual(by_name["left_hand_surface"].human_joint_indices, tuple(range(22, 37)))
        self.assertEqual(by_name["right_hand_surface"].human_joint_indices, tuple(range(37, 52)))
        self.assertEqual(by_name["left_foot_sole"].human_side_sign, 1.0)
        self.assertEqual(by_name["right_foot_sole"].human_side_sign, -1.0)
        self.assertEqual(by_name["left_shoulder_surface"].human_joint_indices, (16,))
        self.assertEqual(by_name["right_shoulder_surface"].human_candidate_count, 350)

    def test_gr3_shares_g1_human_side_only_links_differ(self):
        g1 = {s.name: s for s in g1_surface_anchor_specs()}
        gr3 = {s.name: s for s in gr3_surface_anchor_specs()}
        # same set of semantic anchors
        self.assertEqual(set(g1), set(gr3))
        # every human-side field identical; the human anchor is morph-independent
        for name in g1:
            for field in self.HUMAN_FIELDS:
                self.assertEqual(
                    getattr(g1[name], field), getattr(gr3[name], field),
                    msg=f"{name}.{field} differs between G1 and GR3 presets",
                )
            # but robot link candidates are GR3-specific (no G1 link names leak in)
            self.assertNotEqual(g1[name].robot_link_candidates, gr3[name].robot_link_candidates)

    def test_gr3_anchor_specs_use_gr3_urdf_links(self):
        by_name = {s.name: s for s in gr3_surface_anchor_specs()}
        # primary candidate per slot = the GR3 v2.1 visual-mesh link
        self.assertEqual(by_name["pelvis_surface"].robot_link_candidates[0], "base_link")
        self.assertEqual(by_name["torso_surface"].robot_link_candidates[0], "torso_link")
        self.assertEqual(by_name["head_surface"].robot_link_candidates[0], "head_pitch_link")
        self.assertEqual(by_name["left_foot_sole"].robot_link_candidates[0], "left_foot_roll_link")
        self.assertEqual(by_name["right_foot_sole"].robot_link_candidates[0], "right_foot_roll_link")
        self.assertEqual(by_name["left_hand_surface"].robot_link_candidates[0], "left_hand_roll_link")
        self.assertEqual(by_name["left_shoulder_surface"].robot_link_candidates[0], "left_upper_arm_roll_link")
        # no stale Fourier-GR1 / Unitree names survive in the GR3 preset
        flat = [c for s in gr3_surface_anchor_specs() for c in s.robot_link_candidates]
        for stale in ("pelvis", "left_rubber_hand", "Link_arm_l_06", "head_link", "left_ankle_roll_link"):
            self.assertNotIn(stale, flat)

    def test_h1_shares_g1_human_side_only_links_differ(self):
        g1 = {s.name: s for s in g1_surface_anchor_specs()}
        h1 = {s.name: s for s in h1_surface_anchor_specs()}
        self.assertEqual(set(g1), set(h1))
        for name in g1:
            for field in self.HUMAN_FIELDS:
                self.assertEqual(
                    getattr(g1[name], field), getattr(h1[name], field),
                    msg=f"{name}.{field} differs between G1 and H1 presets",
                )
            self.assertNotEqual(g1[name].robot_link_candidates, h1[name].robot_link_candidates)

    def test_h1_anchor_specs_use_h1_2_urdf_links(self):
        by_name = {s.name: s for s in h1_surface_anchor_specs()}
        self.assertEqual(by_name["pelvis_surface"].robot_link_candidates[0], "pelvis")
        self.assertEqual(by_name["waist_surface"].robot_link_candidates[0], "torso_link")
        self.assertEqual(by_name["torso_surface"].robot_link_candidates[0], "logo_link")
        self.assertEqual(by_name["left_foot_sole"].robot_link_candidates[0], "left_ankle_roll_link")
        self.assertEqual(by_name["right_foot_sole"].robot_link_candidates[0], "right_ankle_roll_link")
        self.assertEqual(by_name["left_hand_surface"].robot_link_candidates[0], "left_wrist_yaw_link")
        self.assertEqual(by_name["right_hand_surface"].robot_link_candidates[0], "right_wrist_yaw_link")
        self.assertEqual(by_name["left_shoulder_surface"].robot_link_candidates[0], "left_shoulder_pitch_link")
        flat = [c for s in h1_surface_anchor_specs() for c in s.robot_link_candidates]
        for stale in ("left_rubber_hand", "Link_arm_l_06", "left_foot_roll_link", "head_pitch_link"):
            self.assertNotIn(stale, flat)

    def test_default_gr3_t_pose_action_sets_expected_joints(self):
        dof_names = [
            "left_shoulder_roll_joint", "right_shoulder_roll_joint",
            "left_elbow_pitch_joint", "waist_yaw_joint",
        ]
        action = default_gr3_t_pose_action(dof_names)
        self.assertTrue(torch.isclose(action[0], torch.tensor(torch.pi / 2)))
        self.assertTrue(torch.isclose(action[1], torch.tensor(-torch.pi / 2)))
        self.assertEqual(action[2].item(), 0.0)   # elbow stays straight
        self.assertEqual(action[3].item(), 0.0)
        # signs respect the URDF roll limits (L upper 1.92, R lower -1.92)
        self.assertLess(action[0].item(), 1.9199)
        self.assertGreater(action[1].item(), -1.9199)

    def test_gr3_init_rotation_map_is_empty(self):
        # GR3 rests with straight arms -> no SMPL-H elbow pre-bend (unlike G1).
        self.assertEqual(gr3_init_rotation_map(), {})

    def test_default_h1_t_pose_action_matches_h1_2_arm_joints(self):
        dof_names = [
            "right_shoulder_roll_joint",
            "left_shoulder_roll_joint",
            "right_elbow_joint",
            "left_elbow_joint",
            "torso_joint",
        ]
        action = default_h1_t_pose_action(dof_names)
        self.assertTrue(torch.isclose(action[0], torch.tensor(-torch.pi / 2)))
        self.assertTrue(torch.isclose(action[1], torch.tensor(torch.pi / 2)))
        self.assertTrue(torch.isclose(action[2], torch.tensor(torch.pi / 2)))
        self.assertTrue(torch.isclose(action[3], torch.tensor(torch.pi / 2)))
        self.assertEqual(action[4].item(), 0.0)

    def test_h1_init_rotation_map_matches_existing_h1_joint_fit_pose(self):
        self.assertEqual(h1_init_rotation_map(), g1_init_rotation_map())


if __name__ == "__main__":
    unittest.main()
