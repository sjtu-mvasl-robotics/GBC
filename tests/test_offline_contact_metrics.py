import json
from pathlib import Path

import torch

from GBC.utils.data_preparation.offline_contact_metrics import (
    compute_contact_surface_metric_report,
    main,
)


def test_compute_contact_surface_metric_report_uses_velocity_only_source_contact():
    T = 8
    source = torch.zeros(T, 2, 3)
    source[:, 0, 2] = torch.linspace(0.5, 0.9, T)
    source[:, 1, 0] = torch.linspace(0.0, 1.0, T)

    target_surface = torch.zeros(T, 2, 2, 3)
    target_surface[:, 0, :, 2] = 0.01
    target_surface[:, 1, :, 2] = 0.20
    target_surface[3, 0, 0, 2] = -0.02

    report = compute_contact_surface_metric_report(
        source,
        target_surface,
        fps=20.0,
        speed_threshold=0.20,
        speed_band=0.05,
        contact_clearance=0.03,
    )

    assert report["frames"] == T
    assert report["feet"] == 2
    assert report["surface_points_per_foot"] == 2
    assert report["source_contact_fraction"] == 7 / 16
    assert report["source_contact_fraction_by_foot"] == [7 / 8, 0.0]
    assert report["contact_height_mean_abs_m"] <= 0.03
    assert abs(report["ground_penetration_max_m"] - 0.02) < 1e-6
    assert report["foot_slide_mean_mps"] == 0.0
    assert report["config"]["source_contact"] == "velocity_only"


def test_offline_contact_metrics_cli_reads_pt_and_writes_json(tmp_path: Path):
    source = torch.zeros(5, 1, 3)
    surface = torch.zeros(5, 1, 1, 3)
    surface[:, 0, 0, 2] = 0.01
    input_path = tmp_path / "metrics_input.pt"
    output_path = tmp_path / "metrics.json"
    torch.save({"source_feet_w": source, "target_surface_w": surface}, input_path)

    rc = main([
        "--input",
        str(input_path),
        "--output",
        str(output_path),
        "--fps",
        "20",
        "--speed-threshold",
        "0.20",
    ])

    assert rc == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["frames"] == 5
    assert abs(payload["source_contact_fraction"] - 4 / 5) < 1e-6
    assert abs(payload["contact_height_mean_abs_m"] - 0.01) < 1e-6
