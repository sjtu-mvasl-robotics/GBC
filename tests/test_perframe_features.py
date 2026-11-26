import torch

from GBC.utils.data_preparation.perframe_features import (
    axis_angle_to_matrix,
    axis_angle_to_rot6d,
    finite_diff_velocity,
)


def test_axis_angle_to_matrix_identity():
    aa = torch.zeros(2, 3, 4, 3)
    rot = axis_angle_to_matrix(aa)
    assert rot.shape == (2, 3, 4, 3, 3)
    eye = torch.eye(3).expand_as(rot)
    assert torch.allclose(rot, eye, atol=1e-6)


def test_axis_angle_to_rot6d_zero_is_identity_first_two_cols():
    aa = torch.zeros(1, 1, 1, 3)
    rot6d = axis_angle_to_rot6d(aa)
    expected = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).view(1, 1, 1, 6)
    assert rot6d.shape == (1, 1, 1, 6)
    assert torch.allclose(rot6d, expected, atol=1e-6)


def test_finite_diff_velocity_zero_for_static_motion():
    positions = torch.zeros(3, 8, 4, 3)
    positions[..., 0] = 1.5
    velocity = finite_diff_velocity(positions, fps=20.0)
    assert velocity.shape == positions.shape
    assert torch.allclose(velocity, torch.zeros_like(velocity), atol=1e-6)


def test_finite_diff_velocity_linear_motion():
    positions = torch.zeros(1, 4, 1, 3)
    positions[0, :, 0, 0] = torch.tensor([0.0, 0.1, 0.2, 0.3])
    velocity = finite_diff_velocity(positions, fps=10.0)
    assert torch.allclose(velocity[0, 1, 0, 0], torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(velocity[0, 2, 0, 0], torch.tensor(1.0), atol=1e-5)
