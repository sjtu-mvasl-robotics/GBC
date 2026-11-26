"""Unit tests for block-causal clip-compression (block_causal_compress.py).

Perturbations use NOISE, not a constant offset: the encoder is pre-norm, and
LayerNorm is invariant to a per-token constant added across all channels, so a
constant perturbation would be erased before attention and falsely "prove"
causality. Random perturbations are non-degenerate.

The defining properties, each checked by a perturbation test:
  * Encoder: within a block, frames are bidirectional (perturbing frame 0 moves
    frame 1's output in the SAME block); across blocks it is causal (perturbing a
    FUTURE block leaves PAST-block outputs bit-stable).
  * Compressor: shape only (non-overlapping, so causality is structural).
  * Upsampler: perturbing a FUTURE clip token leaves PAST-block frames stable;
    perturbing a PAST token DOES move future frames.

Run:
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC \
    python GBC/tests/test_block_causal_compress.py
"""

import torch

from GBC.utils.data_preparation.block_causal_compress import (
    BlockCausalRoPEEncoder,
    BlockCausalUpsampler,
    BlockCompressor,
    build_block_causal_mask,
)

PAST_TOL = 1e-5
CHANGE_TOL = 1e-3


def test_block_causal_mask():
    m = build_block_causal_mask(6, 3, torch.device("cpu"), allowed_true=True)
    assert m.shape == (6, 6)
    # block 0 (frames 0..2): may attend only block 0.
    assert m[0:3, 0:3].all()
    assert not m[0:3, 3:6].any()
    # block 1 (frames 3..5): may attend block 0 AND block 1 (bidirectional within).
    assert m[3:6, 0:3].all()
    assert m[3:6, 3:6].all()


def test_encoder_within_block_bidirectional():
    torch.manual_seed(0)
    enc = BlockCausalRoPEEncoder(d_model=16, num_heads=4, num_layers=2, block_size=3).eval()
    B, T, S, D = 2, 6, 4, 16  # 2 blocks of 3
    x = torch.randn(B, T, S, D)
    with torch.no_grad():
        y0 = enc(x)
        xp = x.clone()
        xp[:, 0] += torch.randn(B, S, D) * 5.0  # perturb frame 0 (block 0)
        y1 = enc(xp)
    # frame 1 is in the SAME block as frame 0 -> must change (bidirectional within block).
    assert (y0[:, 1] - y1[:, 1]).abs().max().item() > CHANGE_TOL


def test_encoder_across_block_causal():
    torch.manual_seed(0)
    enc = BlockCausalRoPEEncoder(d_model=16, num_heads=4, num_layers=2, block_size=3).eval()
    assert enc.is_causal is True
    assert enc.total_lookahead_frames == 2  # block_size - 1
    B, T, S, D = 2, 9, 4, 16  # 3 blocks of 3
    x = torch.randn(B, T, S, D)
    with torch.no_grad():
        y0 = enc(x)
        xp = x.clone()
        xp[:, 8] += torch.randn(B, S, D) * 5.0  # perturb a frame in the LAST block (block 2)
        y1 = enc(xp)
    # blocks 0 and 1 (frames 0..5) precede block 2 -> must be unchanged.
    assert (y0[:, 0:6] - y1[:, 0:6]).abs().max().item() < PAST_TOL
    # the perturbed block itself does change.
    assert (y0[:, 6:9] - y1[:, 6:9]).abs().max().item() > CHANGE_TOL


def test_encoder_past_perturb_propagates_forward():
    torch.manual_seed(0)
    enc = BlockCausalRoPEEncoder(d_model=16, num_heads=4, num_layers=2, block_size=3).eval()
    B, T, S, D = 2, 9, 4, 16
    x = torch.randn(B, T, S, D)
    with torch.no_grad():
        y0 = enc(x)
        xp = x.clone()
        xp[:, 0] += torch.randn(B, S, D) * 5.0  # perturb block 0
        y1 = enc(xp)
    # later blocks attend back to block 0 -> they must change.
    assert (y0[:, 3:9] - y1[:, 3:9]).abs().max().item() > CHANGE_TOL


def test_compressor_shape():
    comp = BlockCompressor(d_model=16, block_size=3).eval()
    B, T, S, D = 2, 9, 4, 16
    out = comp(torch.randn(B, T, S, D))
    assert out.shape == (B, 3, S, D)  # K = 9/3


def test_upsampler_block_causal():
    torch.manual_seed(0)
    up = BlockCausalUpsampler(d_model=16, num_heads=4, block_size=3).eval()
    B, K, S, D = 2, 3, 4, 16
    tok = torch.randn(B, K, S, D)
    with torch.no_grad():
        y0 = up(tok)  # (B, 9, S, D)
        assert y0.shape == (B, 9, S, D)
        tp = tok.clone()
        tp[:, 2] += torch.randn(B, S, D) * 5.0  # perturb the LAST clip token (block 2)
        y1 = up(tp)
    # frames of blocks 0,1 (0..5) must not see clip token 2.
    assert (y0[:, 0:6] - y1[:, 0:6]).abs().max().item() < PAST_TOL
    # block 2's frames (6..8) do change.
    assert (y0[:, 6:9] - y1[:, 6:9]).abs().max().item() > CHANGE_TOL


def test_graph_temporal_encoder_block_causal():
    """Integration: GraphTemporalEncoder(block_size=k) = graph fusion (per-frame)
    + block-causal RoPE temporal. Past blocks must stay bit-stable when a future
    block is perturbed (graph fusion is per-frame, so it cannot leak across time)."""
    from GBC.utils.data_preparation.graph_retarget_latent import GraphTemporalEncoder

    torch.manual_seed(0)
    enc = GraphTemporalEncoder(
        d_model=16, num_heads=4, per_slot_temporal=True, block_size=3
    ).eval()
    assert enc.is_causal is True
    assert enc.total_lookahead_frames == 2
    S = len(enc.slots)
    B, T, D = 2, 9, 16  # 3 blocks of 3
    x = torch.randn(B, T, S, D)
    pm = torch.ones(B, S, dtype=torch.bool)
    with torch.no_grad():
        y0 = enc(x, pm)
        xp = x.clone()
        xp[:, 8] += torch.randn(B, S, D) * 5.0  # perturb last block
        y1 = enc(xp, pm)
    assert (y0[:, :6] - y1[:, :6]).abs().max().item() < PAST_TOL
    assert (y0[:, 6:] - y1[:, 6:]).abs().max().item() > CHANGE_TOL


def test_upsampler_past_token_propagates():
    torch.manual_seed(0)
    up = BlockCausalUpsampler(d_model=16, num_heads=4, block_size=3).eval()
    B, K, S, D = 2, 3, 4, 16
    tok = torch.randn(B, K, S, D)
    with torch.no_grad():
        y0 = up(tok)
        tp = tok.clone()
        tp[:, 0] += torch.randn(B, S, D) * 5.0  # perturb the FIRST clip token
        y1 = up(tp)
    # all frames may see token 0 -> all change.
    assert (y0 - y1).abs().max().item() > CHANGE_TOL


if __name__ == "__main__":
    fns = [
        test_block_causal_mask,
        test_encoder_within_block_bidirectional,
        test_encoder_across_block_causal,
        test_encoder_past_perturb_propagates_forward,
        test_compressor_shape,
        test_upsampler_block_causal,
        test_graph_temporal_encoder_block_causal,
        test_upsampler_past_token_propagates,
    ]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print("ALL BLOCK-CAUSAL TESTS PASSED")
