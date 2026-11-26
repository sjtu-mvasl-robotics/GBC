"""Guard: the --init-ckpt shape-pre-filter drops same-name shape-mismatched keys.

PyTorch's load_state_dict(strict=False) silently allows missing/extra keys but
still raises on same-name shape mismatches. The trainer's --init-ckpt block
adds a pre-filter step (lines ~1918-1948 in train_graph_latent.py) that drops
those mismatches and logs them via the init_partial_load payload's
shape_dropped_keys field. Without this filter, loading a 29-DoF G1 checkpoint
into a 27-DoF H1-2 model crashes immediately.

This test simulates the cross-embodiment load with a minimal pair of tiny
models (different last-dim only) and asserts:
  - load succeeds
  - the shape-mismatched key was dropped (re-initialized in the target model)
  - same-shape keys were carried through

Run:
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
    python GBC/tests/test_init_ckpt_shape_filter.py
"""

import torch
import torch.nn as nn


class TinyModel(nn.Module):
    def __init__(self, n_dof: int):
        super().__init__()
        # Shape-independent of n_dof — should carry through.
        self.shared_proj = nn.Linear(16, 16)
        # Index-dependent on n_dof — shape mismatch when n_dof changes.
        self.dof_embed = nn.Embedding(n_dof, 16)
        # Final per-DoF projection — also shape-dependent.
        self.head = nn.Linear(16, n_dof)


def shape_filter(init_state, model_state):
    """Mirror of the pre-filter in train_graph_latent.py."""
    shape_dropped = []
    filtered = {}
    for k, v in init_state.items():
        if k in model_state and tuple(v.shape) != tuple(model_state[k].shape):
            shape_dropped.append(
                {"key": k, "ckpt_shape": list(v.shape), "model_shape": list(model_state[k].shape)}
            )
            continue
        filtered[k] = v
    return filtered, shape_dropped


def test_shape_filter_drops_mismatch_and_carries_match():
    src = TinyModel(n_dof=29)
    dst = TinyModel(n_dof=27)

    # Sentinel values so we can detect "did the weight transfer?"
    with torch.no_grad():
        src.shared_proj.weight.fill_(0.5)
        dst.shared_proj.weight.fill_(0.0)

    src_state = src.state_dict()
    filtered, dropped = shape_filter(src_state, dst.state_dict())

    dropped_keys = {entry["key"] for entry in dropped}
    assert "dof_embed.weight" in dropped_keys, (
        f"expected dof_embed.weight in shape_dropped, got {dropped_keys}"
    )
    assert "head.weight" in dropped_keys, (
        f"expected head.weight in shape_dropped, got {dropped_keys}"
    )
    assert "head.bias" in dropped_keys, (
        f"expected head.bias in shape_dropped, got {dropped_keys}"
    )
    assert "shared_proj.weight" not in dropped_keys, (
        "shape-independent key shared_proj.weight should NOT have been dropped"
    )
    assert "shared_proj.bias" not in dropped_keys, (
        "shape-independent key shared_proj.bias should NOT have been dropped"
    )

    # The filtered state should load into dst without errors (strict=False).
    result = dst.load_state_dict(filtered, strict=False)
    # Mismatched keys appear as "missing" from dst's POV.
    missing = set(result.missing_keys)
    assert "dof_embed.weight" in missing
    assert "head.weight" in missing
    assert "head.bias" in missing
    assert not result.unexpected_keys, (
        f"unexpected keys after filter: {result.unexpected_keys}"
    )

    # The shape-independent weight was carried through.
    assert torch.allclose(dst.shared_proj.weight, torch.full_like(dst.shared_proj.weight, 0.5))


def test_shape_filter_empty_when_shapes_all_match():
    src = TinyModel(n_dof=27)
    dst = TinyModel(n_dof=27)
    filtered, dropped = shape_filter(src.state_dict(), dst.state_dict())
    assert dropped == [], f"expected no drops with matching shapes, got {dropped}"
    assert set(filtered.keys()) == set(src.state_dict().keys())


if __name__ == "__main__":
    test_shape_filter_drops_mismatch_and_carries_match()
    test_shape_filter_empty_when_shapes_all_match()
    print("OK: shape-pre-filter drops shape-mismatched keys and preserves matches")
