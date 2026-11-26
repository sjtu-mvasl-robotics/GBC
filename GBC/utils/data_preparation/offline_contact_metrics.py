from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from GBC.utils.base.math_utils import (
    contact_surface_height_metric,
    foot_slide_metric,
    foot_velocity_contact_mask,
    foot_velocity_contact_probability,
    ground_penetration_metric,
)


def _as_tensor(value: Any, name: str) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.detach().cpu().float()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value).float()
    return torch.as_tensor(value, dtype=torch.float32)


def _to_float(value: Any) -> float:
    if torch.is_tensor(value):
        value = value.detach().cpu()
        if value.numel() != 1:
            raise ValueError(f"Expected scalar tensor, got shape {tuple(value.shape)}")
        return float(value.item())
    return float(value)


def _surface_points(surface_pos_w: torch.Tensor) -> torch.Tensor:
    if surface_pos_w.shape[-1] < 3:
        raise ValueError(f"target_surface_w must have xyz in last dim, got {tuple(surface_pos_w.shape)}")
    if surface_pos_w.dim() == 3:
        return surface_pos_w[:, :, None, :3]
    if surface_pos_w.dim() == 4:
        return surface_pos_w[..., :3]
    raise ValueError(
        "target_surface_w must have shape (T,F,3) or (T,F,P,3), "
        f"got {tuple(surface_pos_w.shape)}"
    )


def _contact_centers(surface: torch.Tensor) -> torch.Tensor:
    return surface.mean(dim=2)


def _surface_flat(surface: torch.Tensor) -> torch.Tensor:
    return surface.reshape(surface.shape[0], surface.shape[1] * surface.shape[2], 3)


def _maybe_list(values: torch.Tensor) -> list[float]:
    return [float(v) for v in values.detach().cpu().reshape(-1).tolist()]


def compute_contact_surface_metric_report(
    source_feet_w: torch.Tensor | np.ndarray,
    target_surface_w: torch.Tensor | np.ndarray,
    *,
    fps: float,
    speed_threshold: float = 0.20,
    speed_band: float = 0.10,
    speed_tol: float = 0.05,
    ground_z: float = 0.0,
    contact_clearance: float = 0.03,
    length_scale: float = 1.0,
    xy_only: bool = True,
) -> dict[str, Any]:
    """Compute offline source-contact and target-surface physical metrics.

    Contact is inferred only from source foot velocity. Height is evaluated on
    the target geometry supplied by the caller: reconstructed SMPL-H foot
    surfaces, robot sole mesh samples, or virtual sole points.
    """
    source = _as_tensor(source_feet_w, "source_feet_w")
    surface = _surface_points(_as_tensor(target_surface_w, "target_surface_w"))
    if source.dim() != 3 or source.shape[-1] < 2:
        raise ValueError(f"source_feet_w must have shape (T,F,2|3), got {tuple(source.shape)}")
    if source.shape[:2] != surface.shape[:2]:
        raise ValueError(
            f"source feet shape {tuple(source.shape[:2])} must match target surface "
            f"{tuple(surface.shape[:2])}"
        )

    contact = foot_velocity_contact_mask(
        source,
        fps=fps,
        speed_threshold=speed_threshold,
        xy_only=xy_only,
    )
    contact_prob = foot_velocity_contact_probability(
        source,
        fps=fps,
        speed_threshold=speed_threshold,
        speed_band=speed_band,
        xy_only=xy_only,
    )

    centers = _contact_centers(surface)
    slide = foot_slide_metric(
        centers,
        contact=contact,
        fps=fps,
        speed_tol=speed_tol,
        length_scale=length_scale,
    )
    height = contact_surface_height_metric(
        surface,
        contact_prob,
        ground_z=ground_z,
        clearance=contact_clearance,
        length_scale=length_scale,
    )
    penetration = ground_penetration_metric(
        _surface_flat(surface),
        ground_z=ground_z,
        length_scale=length_scale,
    )

    by_foot = contact.float().mean(dim=0) if contact.numel() else torch.zeros(source.shape[1])
    prob_by_foot = contact_prob.mean(dim=0) if contact_prob.numel() else torch.zeros(source.shape[1])
    report: dict[str, Any] = {
        "frames": int(source.shape[0]),
        "feet": int(source.shape[1]),
        "surface_points_per_foot": int(surface.shape[2]),
        "source_contact_fraction": _to_float(contact.float().mean()) if contact.numel() else 0.0,
        "source_contact_fraction_by_foot": _maybe_list(by_foot),
        "source_contact_probability_mean": _to_float(contact_prob.mean()) if contact_prob.numel() else 0.0,
        "source_contact_probability_mean_by_foot": _maybe_list(prob_by_foot),
        "contact_height_mean_abs_m": _to_float(height["mean_abs_height"]),
        "contact_height_rmse_beyond_clearance_m": _to_float(height["rmse_beyond_clearance"]),
        "contact_height_high_frac": _to_float(height["high_frac"]),
        "surface_min_z_mean_m": _to_float(height["surface_min_z_mean"]),
        "surface_min_z_min_m": _to_float(height["surface_min_z_min"]),
        "surface_min_z_max_m": _to_float(height["surface_min_z_max"]),
        "ground_penetration_mean_m": _to_float(penetration["mean_depth"]),
        "ground_penetration_max_m": _to_float(penetration["max_depth"]),
        "ground_penetration_frame_frac": _to_float(penetration["pen_frac"]),
        "foot_slide_mean_mps": _to_float(slide["mean_slip"]),
        "foot_slide_max_mps": _to_float(slide["max_slip"]),
        "foot_slide_frac": _to_float(slide["slip_frac"]),
        "config": {
            "source_contact": "velocity_only",
            "fps": float(fps),
            "speed_threshold_mps": float(speed_threshold),
            "speed_band_mps": float(speed_band),
            "speed_tol_mps": float(speed_tol),
            "xy_only": bool(xy_only),
            "ground_z": float(ground_z),
            "contact_clearance_m": float(contact_clearance),
            "length_scale": float(length_scale),
        },
    }
    return report


def _load_payload(path: Path) -> Mapping[str, Any]:
    if path.suffix == ".npz":
        data = np.load(path, allow_pickle=True)
        return {key: data[key] for key in data.files}
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected mapping payload in {path}, got {type(payload).__name__}")
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline contact/surface metrics. Input .pt/.pth or .npz must contain "
            "`source_feet_w` with shape (T,F,3) and `target_surface_w` with "
            "shape (T,F,3) or (T,F,P,3)."
        )
    )
    parser.add_argument("--input", required=True, help="Input .pt/.pth/.npz payload.")
    parser.add_argument("--output", required=True, help="Output metrics JSON path.")
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--speed-threshold", type=float, default=0.20)
    parser.add_argument("--speed-band", type=float, default=0.10)
    parser.add_argument("--speed-tol", type=float, default=0.05)
    parser.add_argument("--ground-z", type=float, default=0.0)
    parser.add_argument("--contact-clearance", type=float, default=0.03)
    parser.add_argument("--length-scale", type=float, default=1.0)
    parser.add_argument("--xyz-velocity", action="store_true", help="Use xyz speed instead of horizontal xy speed.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    payload = _load_payload(Path(args.input))
    if "source_feet_w" not in payload or "target_surface_w" not in payload:
        raise KeyError("input payload must contain `source_feet_w` and `target_surface_w`")
    report = compute_contact_surface_metric_report(
        payload["source_feet_w"],
        payload["target_surface_w"],
        fps=args.fps,
        speed_threshold=args.speed_threshold,
        speed_band=args.speed_band,
        speed_tol=args.speed_tol,
        ground_z=args.ground_z,
        contact_clearance=args.contact_clearance,
        length_scale=args.length_scale,
        xy_only=not args.xyz_velocity,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
