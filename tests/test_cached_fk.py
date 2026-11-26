import importlib.util
import os
import unittest

import torch


UNITREE_G1_URDF = "/cpfs/user/yaoyifei/datasets/unitree_ros/robots/g1_description/g1_29dof.urdf"
FOOT_LINKS = ("left_ankle_roll_link", "right_ankle_roll_link")


@unittest.skipIf(importlib.util.find_spec("urdf_parser_py") is None, "urdf_parser_py is not installed")
@unittest.skipIf(not os.path.exists(UNITREE_G1_URDF), "Unitree G1 URDF fixture is missing")
class CachedTargetLinkKinematicsTest(unittest.TestCase):
    def test_cached_fk_matches_robot_kinematics_positions_and_gradients(self):
        from GBC.utils.base.base_fk import RobotKinematics
        from GBC.utils.base.cached_fk import CachedTargetLinkKinematics

        torch.manual_seed(0)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        reference = RobotKinematics(UNITREE_G1_URDF, device=device)
        reference.set_target_links(list(FOOT_LINKS))
        cached = CachedTargetLinkKinematics(UNITREE_G1_URDF, FOOT_LINKS, device=device)

        actions = torch.randn(16, reference.num_dofs, device=reference.device) * 0.2
        ref_actions = actions.detach().clone().requires_grad_(True)
        cached_actions = actions.detach().clone().requires_grad_(True)

        ref_feet = reference(ref_actions)
        cached_feet = cached(cached_actions)

        max_position_error = (ref_feet - cached_feet).abs().max().item()
        self.assertLess(max_position_error, 1e-5)

        ref_loss = ref_feet.square().mean()
        cached_loss = cached_feet.square().mean()
        ref_loss.backward()
        cached_loss.backward()

        self.assertTrue(torch.isfinite(cached_actions.grad).all())
        self.assertGreater(cached_actions.grad.abs().sum().item(), 0.0)
        max_grad_error = (ref_actions.grad - cached_actions.grad).abs().max().item()
        self.assertLess(max_grad_error, 1e-5)

    def test_dof_graph_is_derived_from_robot_kinematic_tree(self):
        from GBC.utils.base.base_fk import RobotKinematics
        from GBC.utils.base.cached_fk import CachedTargetLinkKinematics

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        reference = RobotKinematics(UNITREE_G1_URDF, device=device)
        cached = CachedTargetLinkKinematics(UNITREE_G1_URDF, FOOT_LINKS, device=device)

        edges = reference.get_dof_edges()
        cached_edges = cached.get_dof_edges()
        self.assertEqual(edges, cached_edges)
        self.assertGreater(len(edges), 0)

        for source, target in edges:
            self.assertIsInstance(source, int)
            self.assertIsInstance(target, int)
            self.assertGreaterEqual(source, 0)
            self.assertGreaterEqual(target, 0)
            self.assertLess(source, reference.num_dofs)
            self.assertLess(target, reference.num_dofs)
            self.assertLess(source, target)

        edge_names = reference.get_dof_edge_names()
        self.assertEqual(len(edge_names), len(edges))
        self.assertEqual(len(set(edge_names)), len(edge_names))

    def test_dof_features_are_derived_from_robot_urdf(self):
        from GBC.utils.base.base_fk import RobotKinematics
        from GBC.utils.base.cached_fk import CachedTargetLinkKinematics

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        reference = RobotKinematics(UNITREE_G1_URDF, device=device)
        cached = CachedTargetLinkKinematics(UNITREE_G1_URDF, FOOT_LINKS, device=device)

        feature_names = reference.get_dof_feature_names()
        features = reference.get_dof_features()
        cached_features = cached.get_dof_features()

        self.assertEqual(tuple(feature_names), cached.get_dof_feature_names())
        self.assertEqual(features.shape, (reference.num_dofs, len(feature_names)))
        self.assertEqual(cached_features.shape, features.shape)
        self.assertTrue(torch.isfinite(features).all())
        self.assertLess((features - cached_features).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
