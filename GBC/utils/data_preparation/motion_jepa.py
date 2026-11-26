"""Motion-JEPA: self-supervised feature-prediction pretraining for the MFME.

See docs/superpowers/plans/2026-05-28-jepa-gonogo-ablation-design.md (P2) and
2026-05-27-jepa-universal-motion-latent-plan.md (section 4).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MotionMaskCfg:
    temporal_block_lengths: Tuple[int, ...] = (8, 16, 32)
    num_temporal_blocks: int = 2
    slot_block_sizes: Tuple[int, ...] = (1, 2, 3)
    keep_global_root_prob: float = 0.75
    future_only_prob: float = 0.50
    mask_ratio_range: Tuple[float, float] = (0.25, 0.55)


class MotionMaskGenerator:
    """Produces ``Bool[B, T, S]`` slot-time masks (True = hidden from context)."""

    def __init__(self, cfg: MotionMaskCfg, num_slots: int, root_slot: int = 0):
        self.cfg = cfg
        self.num_slots = int(num_slots)
        self.root_slot = int(root_slot)

    def __call__(
        self, batch_size: int, window: int, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        cfg = self.cfg
        mask = torch.zeros(batch_size, window, self.num_slots, dtype=torch.bool)

        _dev = generator.device if generator is not None else "cpu"

        def randint(hi: int) -> int:
            return int(torch.randint(hi, (1,), generator=generator, device=_dev).item())

        def rand() -> float:
            return float(torch.rand((1,), generator=generator, device=_dev).item())

        for b in range(batch_size):
            future_only = rand() < cfg.future_only_prob
            for _ in range(cfg.num_temporal_blocks):
                blk = cfg.temporal_block_lengths[randint(len(cfg.temporal_block_lengths))]
                blk = min(blk, window)
                if future_only:
                    start = max(0, window - blk)
                else:
                    start = randint(max(1, window - blk + 1))
                sblk = cfg.slot_block_sizes[randint(len(cfg.slot_block_sizes))]
                s0 = randint(self.num_slots)
                slots = [(s0 + i) % self.num_slots for i in range(sblk)]
                for s in slots:
                    if s == self.root_slot and rand() < cfg.keep_global_root_prob:
                        continue
                    mask[b, start:start + blk, s] = True

            # Enforce mask-ratio band by random add/drop on this sample.
            lo, hi = cfg.mask_ratio_range
            total = window * self.num_slots
            target = lo + rand() * (hi - lo)
            cur = mask[b].float().mean().item()
            if cur > hi:
                idx = mask[b].nonzero(as_tuple=False)
                drop = int((cur - target) * total)
                perm = torch.randperm(idx.shape[0], generator=generator, device=_dev)[:max(0, drop)]
                for j in perm.tolist():
                    t_, s_ = idx[j].tolist()
                    mask[b, t_, s_] = False
        return mask


class MotionJEPAPredictor(nn.Module):
    """Refine context ``graph_hidden`` into target-space predictions per position."""

    def __init__(
        self,
        d_model: int,
        slot_latent_dim: int,
        num_slots: int,
        pred_d_model: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        max_window: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_slots = int(num_slots)
        self.in_proj = nn.Linear(d_model, pred_d_model)
        self.time_embed = nn.Embedding(max_window, pred_d_model)
        self.slot_embed = nn.Embedding(num_slots, pred_d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=pred_d_model, nhead=num_heads, dim_feedforward=4 * pred_d_model,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.graph_head = nn.Sequential(nn.LayerNorm(pred_d_model), nn.Linear(pred_d_model, d_model))
        self.slot_head = nn.Sequential(nn.LayerNorm(pred_d_model), nn.Linear(pred_d_model, slot_latent_dim))

    def forward(self, context_hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, s, _ = context_hidden.shape
        x = self.in_proj(context_hidden)  # (B, T, S, P)
        tid = torch.arange(t, device=x.device)
        sid = torch.arange(s, device=x.device)
        x = x + self.time_embed(tid).view(1, t, 1, -1) + self.slot_embed(sid).view(1, 1, s, -1)
        x = x.reshape(b, t * s, -1)
        x = self.encoder(x)
        x = x.reshape(b, t, s, -1)
        return self.graph_head(x), self.slot_head(x)


def motion_jepa_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Smooth-L1 between layer-normalized prediction and detached target."""
    d = pred.shape[-1]
    p = F.layer_norm(pred, (d,))
    y = F.layer_norm(target.detach(), (d,))
    return F.smooth_l1_loss(p, y)


@torch.no_grad()
def ema_update(online: nn.Module, target: nn.Module, momentum: float) -> None:
    for po, pt in zip(online.parameters(), target.parameters()):
        pt.data.mul_(momentum).add_(po.data, alpha=1.0 - momentum)
    for bo, bt in zip(online.buffers(), target.buffers()):
        bt.data.copy_(bo.data)


class MotionJEPAModule(nn.Module):
    """Online MFME + EMA target MFME + predictor, trained with feature prediction."""

    def __init__(
        self,
        encoder: nn.Module,           # a MorphologyFreeMotionEncoder (online)
        mask_cfg: MotionMaskCfg,
        num_slots: int,
        slot_loss_weight: float = 0.25,
        pred_d_model: int = 256,
        pred_layers: int = 2,
        pred_heads: int = 4,
        max_window: int = 256,
    ):
        super().__init__()
        self.online_encoder = encoder
        self.target_encoder = copy.deepcopy(encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.predictor = MotionJEPAPredictor(
            d_model=encoder.d_model, slot_latent_dim=encoder.slot_projector[-1].out_features,
            num_slots=num_slots, pred_d_model=pred_d_model, num_layers=pred_layers,
            num_heads=pred_heads, max_window=max_window,
        )
        self.mask_gen = MotionMaskGenerator(mask_cfg, num_slots=num_slots)
        self.slot_loss_weight = float(slot_loss_weight)

    def forward(
        self,
        pose_aa: torch.Tensor,
        root_pose: torch.Tensor,
        beta: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        b, t = pose_aa.shape[0], pose_aa.shape[1]
        mask = self.mask_gen(b, t, generator=generator).to(pose_aa.device)

        with torch.no_grad():
            tgt = self.target_encoder(pose_aa, root_pose, beta, sample=False)
        ctx = self.online_encoder(pose_aa, root_pose, beta, sample=False, slot_time_mask=mask)

        pred_graph, pred_slot = self.predictor(ctx["graph_hidden"])
        m = mask  # (B, T, S)
        if m.any():
            lg = motion_jepa_loss(pred_graph[m], tgt["graph_hidden"][m])
            ls = motion_jepa_loss(pred_slot[m], tgt["slot_latents"][m])
        else:
            lg = pred_graph.sum() * 0.0
            ls = pred_slot.sum() * 0.0
        loss = lg + self.slot_loss_weight * ls

        with torch.no_grad():
            tgt_std = tgt["graph_hidden"].std().detach()
            pred_std = pred_graph.std().detach()
            z_std = ctx["z"].std().detach()
        return {
            "loss": loss, "loss_graph": lg.detach(), "loss_slot": ls.detach(),
            "target_std": tgt_std, "pred_std": pred_std, "z_std": z_std,
            "mask_ratio": m.float().mean().detach(),
        }

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        ema_update(self.online_encoder, self.target_encoder, momentum)
