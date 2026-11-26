import torch

from GBC.utils.data_preparation.retarget_physics_losses import foot_sliding_loss
from GBC_MUJICA.data_preparation.gbc_retargeting.retarget_loss_utils import (
    transform_surface_points_to_world,
)
from GBC_MUJICA.data_preparation.gbc_retargeting.train_graph_latent import (
    build_arg_parser,
    contact_from_source_feet,
)


def test_contact_from_source_feet_uses_velocity_not_height():
    feet = torch.zeros(1, 5, 2, 3)
    feet[:, :, 0, 2] = torch.linspace(0.5, 1.0, 5)
    feet[:, :, 1, 0] = torch.linspace(0.0, 1.0, 5)

    contact = contact_from_source_feet(
        feet,
        fps=20.0,
        speed_threshold=0.20,
        soft=False,
    )

    assert tuple(contact.shape) == (1, 5, 2)
    assert contact[0, :, 0].tolist() == [False, True, True, True, True]
    assert contact[0, :, 1].tolist() == [False, False, False, False, False]


def test_contact_from_source_feet_soft_is_in_unit_interval():
    feet = torch.zeros(1, 4, 1, 3)
    contact = contact_from_source_feet(
        feet,
        fps=20.0,
        speed_threshold=0.20,
        speed_band=0.10,
        soft=True,
    )

    assert contact.dtype == torch.float32
    assert torch.all(contact >= 0.0)
    assert torch.all(contact <= 1.0)
    assert contact[0, 1:, 0].min().item() > 0.5


def test_arg_parser_exposes_source_contact_physics_flags():
    defaults = build_arg_parser().parse_args([])
    assert defaults.physics_contact_source == "source_smplh"
    assert defaults.foot_slide_metric_speed_tol == 0.05

    args = build_arg_parser().parse_args(
        [
            "--physics-contact-source",
            "source_smplh",
            "--source-contact-speed-threshold",
            "0.15",
            "--source-contact-speed-band",
            "0.05",
            "--foot-slide-speed-tol",
            "0.03",
            "--foot-slide-metric-speed-tol",
            "0.07",
        ]
    )

    assert args.physics_contact_source == "source_smplh"
    assert args.source_contact_speed_threshold == 0.15
    assert args.source_contact_speed_band == 0.05
    assert args.foot_slide_speed_tol == 0.03
    assert args.foot_slide_metric_speed_tol == 0.07


def test_world_space_slide_includes_root_xyz_translation():
    surface = torch.zeros(1, 3, 1, 1, 3, dtype=torch.float32, requires_grad=True)
    root_xyz = torch.tensor(
        [[[0.0, 0.0, 0.8], [0.10, 0.0, 0.8], [0.20, 0.0, 0.8]]],
        dtype=torch.float32,
        requires_grad=True,
    )

    world = transform_surface_points_to_world(surface, root_xyz=root_xyz)
    centers = world[..., :2].mean(dim=3)
    contact = torch.ones(1, 3, 1, dtype=torch.bool)
    loss = foot_sliding_loss(centers, contact, fps=10.0)
    loss.backward()

    assert loss.item() > 0.0
    assert root_xyz.grad is not None
    assert root_xyz.grad.abs().sum().item() > 0.0
