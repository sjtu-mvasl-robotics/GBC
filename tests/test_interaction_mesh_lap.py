"""Tests for interaction_mesh_laplacian_loss — FAITHFUL OmniRetarget port
(uniform weights, kNN-sparse topology, raw difference, single global scale
match). Pins the properties that make it a stable cross-embodiment supervision:
  1. translation invariant
  2. global-scale match → shape-match is ~0 at ANY source size (no kinematic
     floor), via the single detached α scalar (NOT per-point RMS)
  3. rotation SENSITIVE (orientation must match)
  4. different relative config → loss > 0
  5. BOUNDED gradient on a near-rest (low-motion) frame — the property the
     first attempt failed (RMS 1/sr blow-up → −15 action spikes)
  6. uniform-weight operator is position-INDEPENDENT (the stability source)

Run:
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
    python GBC/tests/test_interaction_mesh_lap.py
"""
import torch

from GBC_MUJICA.data_preparation.gbc_retargeting.train_graph_latent import (
    interaction_mesh_laplacian_loss as lap_loss,
)


def _src(B=2, T=5, K=13, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, K, 3, generator=g)


def test_translation_invariant():
    s = _src()
    r = s.clone() * 0.6 + torch.randn(2, 5, 13, 3, generator=torch.Generator().manual_seed(1)) * 0.05
    base = lap_loss(r, s)
    shifted = lap_loss(r + torch.tensor([1.3, -2.0, 0.7]), s)
    assert torch.allclose(base, shifted, atol=1e-6), (base, shifted)
    print("PASS test_translation_invariant")


def test_shape_match_zero_at_any_size():
    s = _src(seed=3)
    for alpha in (1.0, 0.5, 2.0):
        # robot = a scaled copy of the source shape ⇒ identical relative config
        l = lap_loss(alpha * s, s)
        assert l < 1e-8, (alpha, float(l))
    print("PASS test_shape_match_zero_at_any_size (size gap removed by global alpha)")


def test_rotation_sensitive():
    s = _src(seed=4)
    th = torch.tensor(0.5236)
    Rz = torch.tensor([[torch.cos(th), -torch.sin(th), 0.0],
                       [torch.sin(th), torch.cos(th), 0.0],
                       [0.0, 0.0, 1.0]])
    r_rot = torch.einsum("ij,btkj->btki", Rz, s.clone())
    assert lap_loss(s, s) < 1e-8 < lap_loss(r_rot, s), (
        float(lap_loss(s, s)), float(lap_loss(r_rot, s)))
    print("PASS test_rotation_sensitive")


def test_different_config_positive_and_grad():
    s = _src(seed=5)
    r = _src(seed=6).requires_grad_(True)
    l = lap_loss(r, s)
    assert l > 1e-4, float(l)
    l.backward()
    assert torch.isfinite(r.grad).all() and r.grad.abs().sum() > 0
    print(f"PASS test_different_config_positive_and_grad (loss {float(l):.3f})")


def test_bounded_grad_on_near_rest_frame():
    """The 1st-attempt killer: a low-motion frame (tiny relative motion) must
    NOT produce a huge gradient. Uniform weights + raw (no 1/sr) ⇒ bounded."""
    g = torch.Generator().manual_seed(7)
    s = _src(seed=7)
    # near-rest robot: almost collinear / tightly clustered offsets from source
    r = (s * 0.01).detach().clone().requires_grad_(True)
    l = lap_loss(r, s)
    l.backward()
    gmax = r.grad.abs().max().item()
    assert torch.isfinite(r.grad).all(), "grad must be finite on near-rest frame"
    assert gmax < 50.0, f"grad must stay bounded on low-motion frame, got {gmax}"
    print(f"PASS test_bounded_grad_on_near_rest_frame (max grad {gmax:.3f}, finite & bounded)")


def test_uniform_operator_position_independent():
    """Uniform-weight Laplacian operator depends only on topology, not on the
    magnitude of positions: scaling the SOURCE (which sets topology+alpha) by a
    constant leaves the loss unchanged (topology = kNN is scale-free)."""
    s = _src(seed=8)
    r = _src(seed=9)
    l1 = lap_loss(r, s)
    l2 = lap_loss(r, s * 3.0)   # source scaled — kNN topology identical, alpha rescales
    assert torch.allclose(l1, l2, atol=1e-5), (float(l1), float(l2))
    print("PASS test_uniform_operator_position_independent")


if __name__ == "__main__":
    test_translation_invariant()
    test_shape_match_zero_at_any_size()
    test_rotation_sensitive()
    test_different_config_positive_and_grad()
    test_bounded_grad_on_near_rest_frame()
    test_uniform_operator_position_independent()
    print("\nOK: faithful Laplacian — translation invariant, shape-match=0 at any "
          "size, rotation-sensitive, BOUNDED grad on low-motion frames (stable), "
          "position-independent uniform operator.")
