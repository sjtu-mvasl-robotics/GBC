"""Render/eval checkpoint-construction parity for SMPL-H fit graph models."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import numpy as np


_RENDER_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts" / "data_preparation" / "render_compare_to_gmr.py"
)


def _load_render_module():
    spec = importlib.util.spec_from_file_location("render_compare_to_gmr", _RENDER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_model_preserves_smplh_fit_graph_checkpoint_args():
    rc = _load_render_module()
    ckpt = {
        "model": {},
        "robot_dof_names": ["hip", "knee"],
        "config": {
            "args": {
                "model_arch": "motion_latent",
                "latent_mode": "per_slot",
                "latent_architecture": "structured",
                "slot_z": 12,
                "slot_latent_dim": 16,
                "d_model": 48,
                "z_dim": 32,
                "graph_layers": 1,
                "temporal_layers": 1,
                "num_heads": 4,
                "morphology_graph_layers": 1,
                "morphology_num_heads": 4,
                "decoder_graph_layers": 1,
                "decoder_temporal_layers": 1,
                "decoder_num_heads": 4,
                "human_decoder_graph_layers": 1,
                "human_decoder_num_heads": 4,
                "unified_human_decoder": True,
                "temporal_module": "causal_transformer",
                "morph_fit_graph": "smplh",
                "morph_fit_graph_layers": 1,
                "root_height_source": "learned_fit_graph",
                "morph_descriptor_kind": "none",
            }
        },
    }

    model = rc.build_model(ckpt, fit_beta_dim=16, device=torch.device("cpu"))

    assert model.morph_fit_graph == "smplh"
    assert model.root_height_source == "learned_fit_graph"
    assert model.fit_graph_encoder is not None
    assert model.fit_stand_height_head is not None


def test_infer_with_geometry_can_return_reconstruction_metrics():
    rc = _load_render_module()

    class FakeModel:
        def __call__(self, *, pose_body, root_features, beta, sample, base_blend, **kwargs):
            b, t, _ = pose_body.shape
            return {
                "latent_actions": torch.zeros(b, t, 2, device=pose_body.device),
                "root_height": root_features[..., 5:6],
                "human_pose_aa_recon": pose_body.view(b, t, 21, 3),
                "human_root_recon": root_features,
                "fit_stand_height": torch.full((b, 1), 0.75, device=pose_body.device),
            }

    poses = np.zeros((8, 165), dtype=np.float32)
    trans = np.zeros((8, 3), dtype=np.float32)
    trans[:, 2] = 0.9

    pred, root_h, metrics = rc.infer_with_geometry(
        FakeModel(),
        poses,
        trans,
        beta=torch.zeros(1, 16),
        body_model=None,
        fit={"scale": torch.tensor([1.0])},
        args_ckpt={"root_feature_mode": "scaled_abs_z"},
        device=torch.device("cpu"),
        window=4,
        stride=2,
        return_metrics=True,
    )

    assert pred.shape == (8, 2)
    assert root_h.shape == (8,)
    assert metrics["human_pose_recon_mse"] == 0.0
    assert metrics["human_root_recon_mse"] == 0.0
    assert metrics["fit_stand_height_mean"] == 0.75


def test_infer_with_geometry_can_return_decoded_root_xyz():
    rc = _load_render_module()

    class FakeModel:
        def __call__(self, *, pose_body, root_features, beta, sample, base_blend, **kwargs):
            b, t, _ = pose_body.shape
            xyz = torch.zeros(b, t, 3, device=pose_body.device)
            xyz[..., 0] = root_features[..., 3]
            xyz[..., 1] = root_features[..., 4]
            xyz[..., 2] = 0.7 + root_features[..., 5]
            return {
                "latent_actions": torch.zeros(b, t, 2, device=pose_body.device),
                "root_height": xyz[..., 2:3],
                "root_xyz": xyz,
            }

    poses = np.zeros((8, 165), dtype=np.float32)
    trans = np.zeros((8, 3), dtype=np.float32)
    trans[:, 0] = np.linspace(0.0, 0.7, 8)
    trans[:, 1] = np.linspace(0.0, -0.7, 8)
    trans[:, 2] = 0.2

    pred, root_h, root_xyz = rc.infer_with_geometry(
        FakeModel(),
        poses,
        trans,
        beta=torch.zeros(1, 16),
        body_model=None,
        fit={"scale": torch.tensor([1.0])},
        args_ckpt={"root_feature_mode": "scaled_abs_z"},
        device=torch.device("cpu"),
        window=4,
        stride=2,
        return_root_xyz=True,
    )

    assert pred.shape == (8, 2)
    assert root_h.shape == (8,)
    assert root_xyz.shape == (8, 3)
    np.testing.assert_allclose(root_xyz[:, 2], root_h, atol=1e-6)
    np.testing.assert_allclose(root_xyz[:, 0], trans[:, 0] - trans[0, 0], atol=1e-6)
    np.testing.assert_allclose(root_xyz[:, 1], trans[:, 1] - trans[0, 1], atol=1e-6)
