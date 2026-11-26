"""Synthetic Phase-0 smoke gate for Motion-JEPA (no real data).

Trains the JEPA module on random synthetic motion and checks non-collapse +
a frozen future-slot probe vs an untrained encoder. Structural sanity only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn

from GBC.utils.data_preparation.morphology_conditioned_retargeter import (
    MorphologyFreeMotionEncoder,
)
from GBC.utils.data_preparation.motion_jepa import MotionJEPAModule, MotionMaskCfg


def _synth(b, t, device, generator):
    pose = torch.randn(b, t, 21, 3, device=device, generator=generator)
    root = torch.randn(b, t, 9, device=device, generator=generator)
    beta = torch.randn(b, 16, device=device, generator=generator)
    return pose, root, beta


def _probe_error(encoder: nn.Module, device: str, generator: torch.Generator) -> float:
    """Frozen-encoder linear probe: predict next-frame z-pool from current frame."""
    encoder.eval()
    probe = nn.Linear(encoder.z_dim, encoder.z_dim).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-3)
    last = 0.0
    for _ in range(50):
        pose, root, beta = _synth(8, 16, device, generator)
        with torch.no_grad():
            z = encoder(pose, root, beta, sample=False)["z"]  # (B, T, z)
        pred = probe(z[:, :-1])
        loss = ((pred - z[:, 1:].detach()) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        last = loss.item()
    return last


def run_smoke(steps=300, batch_size=16, window=32, d_model=256, z_dim=256,
              device="cpu", seed=0) -> Dict[str, float]:
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    mfme = MorphologyFreeMotionEncoder(d_model=d_model, z_dim=z_dim, slot_latent_dim=32,
                                       temporal_layers=2, num_heads=8).to(device)
    mod = MotionJEPAModule(mfme, MotionMaskCfg(), num_slots=6,
                           pred_d_model=128, pred_layers=2, pred_heads=4,
                           max_window=window).to(device)
    opt = torch.optim.Adam([p for p in mod.parameters() if p.requires_grad], lr=2e-4)

    # Untrained-encoder probe baseline (before training).
    untrained_probe = _probe_error(MorphologyFreeMotionEncoder(
        d_model=d_model, z_dim=z_dim, slot_latent_dim=32,
        temporal_layers=2, num_heads=8).to(device),
        device, torch.Generator(device=device).manual_seed(seed + 1))

    losses, tgt_std, z_std = [], 0.0, 0.0
    for step in range(steps):
        pose, root, beta = _synth(batch_size, window, device, gen)
        out = mod(pose, root, beta, generator=gen)
        opt.zero_grad(); out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step()
        mod.update_target(momentum=0.996)
        losses.append(out["loss"].item())
        tgt_std, z_std = out["target_std"].item(), out["z_std"].item()

    trained_probe = _probe_error(mod.online_encoder, device,
                                 torch.Generator(device=device).manual_seed(seed + 1))
    report = {
        "loss_init": float(sum(losses[:10]) / max(1, len(losses[:10]))),
        "loss_final": float(sum(losses[-10:]) / max(1, len(losses[-10:]))),
        "target_std_final": float(tgt_std),
        "z_std_final": float(z_std),
        "probe_untrained": float(untrained_probe),
        "probe_jepa": float(trained_probe),
        "probe_improves": bool(trained_probe < untrained_probe),
        "steps": steps,
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="outputs/jepa_motion_smoke.json")
    args = ap.parse_args()
    report = run_smoke(steps=args.steps, device=args.device)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report["target_std_final"] > 1e-3, "COLLAPSE: target std ~ 0"
    assert report["z_std_final"] > 1e-3, "COLLAPSE: z std ~ 0"
    print("SMOKE GATE PASSED" if report["loss_final"] < report["loss_init"] else "SMOKE GATE: loss did not fall")


if __name__ == "__main__":
    main()
