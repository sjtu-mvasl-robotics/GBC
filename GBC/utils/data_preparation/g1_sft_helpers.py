"""G1-specific glue for the morphology-conditioned SFT trainer: robot_batch + FK loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

import torch
import yaml

# CachedTargetLinkKinematics (and its transitive dep urdf_parser_py) are only
# needed at call-time, not import-time.  Import lazily inside the functions
# that actually use them so the module can be imported in envs without
# urdf_parser_py (e.g. CI / plain-PyTorch inference).
if TYPE_CHECKING:
    from GBC.utils.base.cached_fk import CachedTargetLinkKinematics

from GBC.utils.data_preparation.morphology_conditioned_retargeter import (
    RobotSpec,
    batch_robot_specs,
    build_robot_spec_from_kinematics,
)


def _load_cfg(cfg_path: str) -> dict:
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def build_g1_robot_batch(cfg_path: str, device, batch_size: int) -> Tuple[Dict[str, torch.Tensor], RobotSpec]:
    from GBC.utils.base.base_fk import RobotKinematics

    cfg = _load_cfg(cfg_path)
    urdf = cfg["base"]["urdf_path"]
    rk = RobotKinematics(urdf_path=urdf, device=str(device))
    spec = build_robot_spec_from_kinematics(rk, name="unitree_g1").to(device)
    rb = batch_robot_specs([spec] * batch_size)
    rb = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in rb.items()}
    return rb, spec


@dataclass
class G1FkBundle:
    fk: Any  # CachedTargetLinkKinematics; typed via TYPE_CHECKING above
    body_model: Any
    reshape_idx: List[int]
    joint_weights: torch.Tensor


def make_g1_fk_bundle(cfg_path: str, device) -> G1FkBundle:
    from GBC.utils.base.cached_fk import CachedTargetLinkKinematics  # lazy: needs urdf_parser_py
    from human_body_prior.body_model.body_model import BodyModel
    from GBC_MUJICA.data_preparation.gbc_retargeting.train_sequence_retargeter import (
        SMPLH_BODY_NAMES,
    )

    cfg = _load_cfg(cfg_path)
    base = cfg["base"]
    mapping = cfg["smplh"]["mapping_table"]
    mapping_keys = list(mapping.keys())
    target_links = list(mapping.values())
    reshape_idx = [SMPLH_BODY_NAMES.index(k) for k in mapping_keys]

    fk = CachedTargetLinkKinematics(base["urdf_path"], target_links, device=str(device))
    body_model = BodyModel(
        bm_fname=base["smplh_model_path"], dmpl_fname=base["dmpls_model_path"],
        num_betas=16, num_dmpls=8,
    ).to(device)
    jw = torch.tensor(cfg["poseformer"]["joint_weights"], dtype=torch.float32, device=device)
    return G1FkBundle(fk=fk, body_model=body_model, reshape_idx=reshape_idx, joint_weights=jw)


def g1_fk_link_loss(bundle: G1FkBundle, actions: torch.Tensor, poses: torch.Tensor,
                    fit: Dict[str, torch.Tensor], device) -> torch.Tensor:
    from GBC_MUJICA.data_preparation.gbc_retargeting.train_sequence_retargeter import (
        compute_gt_joints, fk_positions,
    )
    gt = compute_gt_joints(bundle.body_model, poses, fit, bundle.reshape_idx, device)  # (B,T,L,3)
    pred = fk_positions(bundle.fk, actions)                                            # (B,T,L,3)
    jw = bundle.joint_weights.view(1, 1, -1, 1)
    return ((pred - gt) * jw).square().mean()
