import torch

from GBC.utils.data_preparation.encoder_geometry import (
    EncoderGeometryInputs,
    encoder_body_joint_indices,
)


def test_encoder_body_joint_indices_is_one_to_twentyone_inclusive():
    idx = encoder_body_joint_indices()
    assert len(idx) == 21
    assert idx[0] == 1
    assert idx[-1] == 21
    assert 0 not in idx


def test_encoder_geometry_inputs_shapes_and_contact_only_on_feet():
    foot_joint_pose_aa_indices = (5, 6)
    g = EncoderGeometryInputs(
        joint_pos=torch.zeros(2, 4, 21, 3),
        joint_vel=torch.zeros(2, 4, 21, 3),
        joint_contact=torch.zeros(2, 4, 21, 1),
    )
    g.joint_contact[:, :, foot_joint_pose_aa_indices[0], 0] = 1.0
    g.joint_contact[:, :, foot_joint_pose_aa_indices[1], 0] = 1.0
    assert g.joint_pos.shape == (2, 4, 21, 3)
    assert g.joint_contact.shape == (2, 4, 21, 1)
    non_foot_mask = torch.ones(21, dtype=torch.bool)
    non_foot_mask[list(foot_joint_pose_aa_indices)] = False
    assert torch.all(g.joint_contact[:, :, non_foot_mask, 0] == 0.0)
