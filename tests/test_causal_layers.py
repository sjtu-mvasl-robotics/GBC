"""Causality unit tests for the E1 causal_transformer path.

Gold-standard perturb-last-frame test: perturb ONLY the final time step of the
input and check the output.

  - Causal layer:   outputs at t < T-1 must be UNCHANGED (future cannot leak into
                    the past); output at t = T-1 MUST change.
  - Acausal layer:  outputs at t < T-1 DO change (future leaks back) — asserted to
                    guard against a silent no-op where `causal=False` accidentally
                    behaves causally.

Run:
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC \
    python -m pytest GBC/tests/test_causal_layers.py -q
  # or directly:
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC \
    python GBC/tests/test_causal_layers.py
"""

import torch

from GBC.utils.data_preparation.graph_retarget_latent import (
    GraphTemporalEncoder,
    TemporalConvBlock,
)

PAST_TOL = 1e-5   # past frames must be bit-stable (numerical noise only)
CHANGE_TOL = 1e-3  # the perturbed frame's output must visibly move


def test_causal_temporal_conv():
    torch.manual_seed(0)
    blk = TemporalConvBlock(d_model=16, kernel_size=5, causal=True).eval()
    B, T, S, D = 2, 20, 4, 16
    x = torch.randn(B, T, S, D)
    with torch.no_grad():
        y0 = blk(x)
        x_pert = x.clone()
        x_pert[:, T - 1] += torch.randn(B, S, D) * 10.0  # perturb LAST frame only
        y1 = blk(x_pert)
    past_diff = (y0[:, : T - 1] - y1[:, : T - 1]).abs().max().item()
    last_diff = (y0[:, T - 1] - y1[:, T - 1]).abs().max().item()
    assert past_diff < PAST_TOL, f"causal conv leaked future into past: {past_diff}"
    assert last_diff > CHANGE_TOL, f"causal conv last frame did not change: {last_diff}"


def test_acausal_temporal_conv_does_leak():
    """Sanity: the default (acausal) conv MUST leak the last frame backwards,
    otherwise the causal test above could pass on a broken no-op layer."""
    torch.manual_seed(0)
    blk = TemporalConvBlock(d_model=16, kernel_size=5, causal=False).eval()
    B, T, S, D = 2, 20, 4, 16
    x = torch.randn(B, T, S, D)
    with torch.no_grad():
        y0 = blk(x)
        x_pert = x.clone()
        x_pert[:, T - 1] += torch.randn(B, S, D) * 10.0
        y1 = blk(x_pert)
    # symmetric padding K//2=2 -> frames T-2, T-3 see the perturbed last frame.
    past_diff = (y0[:, : T - 1] - y1[:, : T - 1]).abs().max().item()
    assert past_diff > CHANGE_TOL, f"acausal conv unexpectedly causal: {past_diff}"


def test_causal_temporal_encoder():
    torch.manual_seed(0)
    enc = GraphTemporalEncoder(
        d_model=16, num_heads=4, per_slot_temporal=True, causal=True
    ).eval()
    assert enc.is_causal is True
    assert enc.total_lookahead_frames == 0
    B, T = 2, 20
    S = len(enc.slots)
    D = 16
    slot_tokens = torch.randn(B, T, S, D)
    part_mask = torch.ones(B, S, dtype=torch.bool)
    with torch.no_grad():
        y0 = enc(slot_tokens, part_mask)
        slot_pert = slot_tokens.clone()
        slot_pert[:, T - 1] += 10.0
        y1 = enc(slot_pert, part_mask)
    past_diff = (y0[:, : T - 1] - y1[:, : T - 1]).abs().max().item()
    last_diff = (y0[:, T - 1] - y1[:, T - 1]).abs().max().item()
    assert past_diff < PAST_TOL, f"causal encoder leaked future into past: {past_diff}"
    assert last_diff > CHANGE_TOL, f"causal encoder last frame did not change: {last_diff}"


def test_acausal_encoder_does_leak():
    torch.manual_seed(0)
    enc = GraphTemporalEncoder(
        d_model=16, num_heads=4, per_slot_temporal=True, causal=False
    ).eval()
    assert enc.is_causal is False
    assert enc.total_lookahead_frames == -1
    B, T = 2, 20
    S = len(enc.slots)
    D = 16
    slot_tokens = torch.randn(B, T, S, D)
    part_mask = torch.ones(B, S, dtype=torch.bool)
    with torch.no_grad():
        y0 = enc(slot_tokens, part_mask)
        slot_pert = slot_tokens.clone()
        slot_pert[:, T - 1] += 10.0
        y1 = enc(slot_pert, part_mask)
    past_diff = (y0[:, : T - 1] - y1[:, : T - 1]).abs().max().item()
    assert past_diff > CHANGE_TOL, f"acausal encoder unexpectedly causal: {past_diff}"


def test_causal_encoder_rejects_non_per_slot():
    """Block-causal over the flattened (T*S) sequence is unsupported and must raise."""
    torch.manual_seed(0)
    enc = GraphTemporalEncoder(
        d_model=16, num_heads=4, per_slot_temporal=False, causal=True
    ).eval()
    B, T = 2, 8
    S = len(enc.slots)
    slot_tokens = torch.randn(B, T, S, 16)
    part_mask = torch.ones(B, S, dtype=torch.bool)
    raised = False
    try:
        enc(slot_tokens, part_mask)
    except ValueError:
        raised = True
    assert raised, "causal encoder must reject per_slot_temporal=False"


if __name__ == "__main__":
    test_causal_temporal_conv()
    print("PASS test_causal_temporal_conv")
    test_acausal_temporal_conv_does_leak()
    print("PASS test_acausal_temporal_conv_does_leak")
    test_causal_temporal_encoder()
    print("PASS test_causal_temporal_encoder")
    test_acausal_encoder_does_leak()
    print("PASS test_acausal_encoder_does_leak")
    test_causal_encoder_rejects_non_per_slot()
    print("PASS test_causal_encoder_rejects_non_per_slot")
    print("ALL CAUSALITY TESTS PASSED")
