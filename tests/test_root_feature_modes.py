"""Parity + no-leak tests for root-feature construction and encoder beta.

History (2026-06-10): render_compare_to_gmr.py carried a hardcoded legacy_rel
mirror of make_root_features while the graph trainer fed scaled_abs_z — every
render gave the encoder relative z (≈0) where training gave absolute z (≈0.8),
corrupting root-height predictions at render time. These tests pin:
  1. trainer ↔ render parity per root_feature_mode (the mirror cannot drift)
  2. abs_z mode is INDEPENDENT of the per-robot fit scale (no robot leak)
  3. encoder_beta(source=zero) removes the robot-fitted SMPL beta from the
     encoder input (no robot leak), default stays back-compat ("fit")

Run:
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
    python GBC/tests/test_root_feature_modes.py
"""
import argparse
import importlib.util
from pathlib import Path

import torch

from GBC_MUJICA.data_preparation.gbc_retargeting.train_graph_latent import (
    encoder_beta,
    make_graph_root_features,
)

_RENDER_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts" / "data_preparation" / "render_compare_to_gmr.py"
)


def _load_render_make_root_features():
    spec = importlib.util.spec_from_file_location("render_compare_to_gmr", _RENDER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_root_features


def _random_motion(B=2, T=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    poses = torch.randn(B, T, 165, generator=g) * 0.2
    # random-walk trans with a realistic absolute pelvis height ~0.95
    steps = torch.randn(B, T, 3, generator=g) * 0.02
    trans = steps.cumsum(dim=1)
    trans[..., 2] += 0.95
    return poses, trans


def test_trainer_render_parity_scaled_abs_z(render_fn):
    poses, trans = _random_motion(seed=1)
    fit = {"beta": torch.zeros(1, 16), "scale": torch.tensor([0.77])}
    a = make_graph_root_features(poses, trans, fit, mode="scaled_abs_z")
    b = render_fn(poses, trans, mode="scaled_abs_z", scale=0.77)
    assert torch.allclose(a, b, atol=1e-6), (a - b).abs().max()
    # sanity: z channel (idx 5) is absolute scaled, not relative
    assert (a[..., 5] - 0.95 * 0.77).abs().max() < 0.2
    print("PASS test_trainer_render_parity_scaled_abs_z")


def test_trainer_render_parity_abs_z(render_fn):
    poses, trans = _random_motion(seed=2)
    fit = {"beta": torch.zeros(1, 16), "scale": torch.tensor([0.77])}
    a = make_graph_root_features(poses, trans, fit, mode="abs_z")
    b = render_fn(poses, trans, mode="abs_z", scale=123.0)  # scale must be ignored
    assert torch.allclose(a, b, atol=1e-6), (a - b).abs().max()
    # abs_z == scaled_abs_z at scale 1
    fit1 = {"beta": torch.zeros(1, 16), "scale": torch.tensor([1.0])}
    c = make_graph_root_features(poses, trans, fit1, mode="scaled_abs_z")
    assert torch.allclose(a, c, atol=1e-6)
    print("PASS test_trainer_render_parity_abs_z")


def test_abs_z_is_fit_independent():
    poses, trans = _random_motion(seed=3)
    out = []
    for s in (0.5, 1.0, 2.0):
        fit = {"beta": torch.randn(1, 16), "scale": torch.tensor([s])}
        out.append(make_graph_root_features(poses, trans, fit, mode="abs_z"))
    assert torch.equal(out[0], out[1]) and torch.equal(out[1], out[2]), (
        "abs_z must not depend on the per-robot fit scale"
    )
    # while scaled_abs_z MUST depend on it (guards against silently dead scale)
    f_a = make_graph_root_features(poses, trans, {"scale": torch.tensor([0.5])}, mode="scaled_abs_z")
    f_b = make_graph_root_features(poses, trans, {"scale": torch.tensor([2.0])}, mode="scaled_abs_z")
    assert not torch.allclose(f_a, f_b)
    print("PASS test_abs_z_is_fit_independent")


def test_render_legacy_rel_matches_old_formula(render_fn):
    poses, trans = _random_motion(seed=4)
    out = render_fn(poses, trans, mode="legacy_rel")
    root_orient = poses[..., :3]
    trans_rel = trans - trans[:, :1, :]
    trans_vel = torch.zeros_like(trans_rel)
    trans_vel[:, 1:] = trans_rel[:, 1:] - trans_rel[:, :-1]
    golden = torch.cat([root_orient, trans_rel, trans_vel], dim=-1)
    assert torch.allclose(out, golden, atol=1e-6)
    print("PASS test_render_legacy_rel_matches_old_formula")


_AMASS_CLIP = (
    "/cpfs/user/yaoyifei/datasets/AMASS_FULL/ACCAD/Male2Walking_c3d/"
    "B18 -  Walk to leap to walk_poses.npz"  # real leap: non-rest poses REQUIRED
)
_SMPLH = "/cpfs/user/yaoyifei/datasets/smplh/male/model.npz"


def _real_amass_motion(n_frames=30):
    import numpy as np
    npz = np.load(_AMASS_CLIP)
    step = max(1, npz["poses"].shape[0] // n_frames)
    poses = torch.from_numpy(npz["poses"][::step][:n_frames].astype("float32"))[None]
    trans = torch.from_numpy(npz["trans"][::step][:n_frames].astype("float32"))[None]
    return poses, trans


def _body_model():
    from human_body_prior.body_model.body_model import BodyModel
    return BodyModel(bm_fname=_SMPLH, num_betas=16)


def test_kin_clearance_identity_on_real_motion(render_fn):
    """ch5 == lowest-joint world z (zero-beta bm), pelvis_z == z_kin + ch5,
    and ONLY ch5 differs from abs_z. Real leap clip — rest poses would hide
    pose-dependent errors (see feedback_smoke_test_must_be_nonrest)."""
    bm = _body_model()
    poses, trans = _real_amass_motion()
    fit = {"beta": torch.randn(1, 16), "scale": torch.tensor([0.77])}
    feat = make_graph_root_features(poses, trans, fit, mode="kin_clearance", body_model=bm)
    # independent golden clearance
    B, T = poses.shape[:2]
    with torch.no_grad():
        out = bm(root_orient=poses[..., :3].reshape(B * T, 3),
                 pose_body=poses[..., 3:66].reshape(B * T, 63),
                 trans=trans.reshape(B * T, 3))
        J = out.Jtr[:, :22]
    golden_clear = J[:, :, 2].min(dim=1).values.reshape(B, T)
    pelvis_z = J[:, 0, 2].reshape(B, T)
    z_kin = pelvis_z - golden_clear
    assert torch.allclose(feat[..., 5], golden_clear, atol=1e-5)
    assert torch.allclose(z_kin + feat[..., 5], pelvis_z, atol=1e-5), "identity must be exact"
    # the leap must be visible in the channel (real clip, real flight)
    assert golden_clear.max() > 0.5 and golden_clear.median() < 0.1
    # every other channel identical to abs_z
    feat_abs = make_graph_root_features(poses, trans, fit, mode="abs_z")
    keep = [0, 1, 2, 3, 4, 6, 7, 8]
    assert torch.allclose(feat[..., keep], feat_abs[..., keep], atol=1e-6)
    assert not torch.allclose(feat[..., 5], feat_abs[..., 5])
    print("PASS test_kin_clearance_identity_on_real_motion")
    return bm, poses, trans, fit, feat


def test_trainer_render_parity_kin_clearance(render_fn, bm, poses, trans, fit, feat):
    b = render_fn(poses, trans, mode="kin_clearance", scale=123.0, body_model=bm)
    assert torch.allclose(feat, b, atol=1e-6), (feat - b).abs().max()
    print("PASS test_trainer_render_parity_kin_clearance")


def test_kin_clearance_fit_independent(bm, poses, trans):
    outs = [make_graph_root_features(
        poses, trans, {"beta": torch.randn(1, 16), "scale": torch.tensor([s])},
        mode="kin_clearance", body_model=bm) for s in (0.5, 2.0)]
    assert torch.equal(outs[0], outs[1]), "kin_clearance must not depend on fit"
    print("PASS test_kin_clearance_fit_independent")


def test_kin_clearance_requires_body_model(render_fn, poses, trans, fit):
    for fn, kw in ((make_graph_root_features, dict(fit=fit)), (render_fn, {})):
        try:
            fn(poses, trans, mode="kin_clearance", **kw)
            raise AssertionError(f"{fn.__name__} must raise without body_model")
        except RuntimeError as e:
            assert "body_model" in str(e)
    print("PASS test_kin_clearance_requires_body_model")


def test_abs_z_clearance_layout(render_fn):
    """10-dim: ch0-8 == abs_z exactly, ch9 == clearance (lowest joint z).
    Real leap clip so the appended channel actually carries the airborne spike."""
    from GBC_MUJICA.data_preparation.gbc_retargeting.train_graph_latent import (
        root_feature_dim_for_mode, make_graph_root_features as mk)
    assert root_feature_dim_for_mode("abs_z_clearance") == 10
    assert root_feature_dim_for_mode("abs_z") == 9
    bm = _body_model()
    poses, trans = _real_amass_motion()
    fit = {"beta": torch.randn(1, 16), "scale": torch.tensor([0.77])}
    feat = mk(poses, trans, fit, mode="abs_z_clearance", body_model=bm)
    feat_abs = mk(poses, trans, fit, mode="abs_z")
    assert feat.shape[-1] == 10 and feat_abs.shape[-1] == 9
    # ch0-8 identical to abs_z (anchor preserved — this is the kinz regression fix)
    assert torch.allclose(feat[..., :9], feat_abs, atol=1e-6)
    # ch9 == golden clearance, and it carries the leap
    feat_kc = mk(poses, trans, fit, mode="kin_clearance", body_model=bm)
    assert torch.allclose(feat[..., 9], feat_kc[..., 5], atol=1e-6)
    assert feat[..., 9].max() > 0.5, "appended channel must carry the airborne spike"
    print("PASS test_abs_z_clearance_layout")
    return bm, poses, trans, fit, feat


def test_abs_z_clearance_parity_and_fit_free(render_fn, bm, poses, trans, fit, feat):
    from GBC_MUJICA.data_preparation.gbc_retargeting.train_graph_latent import make_graph_root_features as mk
    b = render_fn(poses, trans, mode="abs_z_clearance", scale=123.0, body_model=bm)
    assert torch.allclose(feat, b, atol=1e-6), (feat - b).abs().max()
    f2 = mk(poses, trans, {"beta": torch.randn(1, 16), "scale": torch.tensor([2.0])},
            mode="abs_z_clearance", body_model=bm)
    assert torch.equal(feat, f2), "abs_z_clearance must not depend on fit"
    print("PASS test_abs_z_clearance_parity_and_fit_free")


def test_pad_root_dim_tensor():
    from GBC_MUJICA.data_preparation.gbc_retargeting.train_graph_latent import pad_root_dim_tensor as pad
    d = 64
    # encoder root_proj weight: (d, 9) -> (d, 10): copy 9 cols, zero col 9
    ck = torch.randn(d, 9); md = torch.zeros(d, 10)
    out = pad(ck, md, 10)
    assert out is not None and out.shape == (d, 10)
    assert torch.equal(out[:, :9], ck) and torch.all(out[:, 9] == 0)
    # output head bias: (9,) -> (10,)
    cb = torch.randn(9); out_b = pad(cb, torch.zeros(10), 10)
    assert torch.equal(out_b[:9], cb) and out_b[9] == 0
    # robot-DoF mismatch (29 vs 27) must NOT trigger (axis != new_rd=10)
    assert pad(torch.randn(64, 29), torch.zeros(64, 27), 10) is None
    # already-correct shape (no diff) -> None
    assert pad(torch.randn(d, 10), torch.zeros(d, 10), 10) is None
    # two-axis mismatch -> None (not a clean root-dim expansion)
    assert pad(torch.randn(8, 9), torch.zeros(10, 10), 10) is None
    print("PASS test_pad_root_dim_tensor")


def test_spectral_aux_root_width_follows_mode():
    """The spectral-aux 'root' substream IS make_graph_root_features(...), so
    its declared width must track root_feature_mode — abs_z_clearance is 10,
    everything else 9. Regression for the stale hardcoded root=9 (would make
    the spectral_aux head predict 9 against a 10-wide target)."""
    import argparse
    from GBC_MUJICA.data_preparation.gbc_retargeting.train_graph_latent import (
        _spectral_aux_substream_dims)
    for mode, want in (("abs_z", 9), ("scaled_abs_z", 9), ("kin_clearance", 9),
                       ("abs_z_clearance", 10)):
        ns = argparse.Namespace(root_feature_mode=mode,
                                spectral_aux_include_action=False)
        dims = _spectral_aux_substream_dims(ns, num_actions=29)
        assert dims["root"] == want, (mode, dims["root"])
    # absent mode attr → back-compat 9
    ns0 = argparse.Namespace(spectral_aux_include_action=False)
    assert _spectral_aux_substream_dims(ns0, 29)["root"] == 9
    print("PASS test_spectral_aux_root_width_follows_mode")


def test_encoder_beta_source():
    fit = {"beta": torch.randn(1, 16)}
    ns_fit = argparse.Namespace(encoder_beta_source="fit")
    ns_zero = argparse.Namespace(encoder_beta_source="zero")
    ns_legacy = argparse.Namespace()  # attr absent → back-compat "fit"
    b_fit = encoder_beta(fit, 4, ns_fit)
    b_zero = encoder_beta(fit, 4, ns_zero)
    b_legacy = encoder_beta(fit, 4, ns_legacy)
    assert b_fit.shape == (4, 16) and torch.equal(b_fit, fit["beta"].expand(4, -1))
    assert b_zero.shape == (4, 16) and (b_zero == 0).all(), "zero source must zero the beta"
    assert torch.equal(b_legacy, b_fit), "absent flag must keep legacy fit behaviour"
    print("PASS test_encoder_beta_source")


if __name__ == "__main__":
    render_fn = _load_render_make_root_features()
    test_trainer_render_parity_scaled_abs_z(render_fn)
    test_trainer_render_parity_abs_z(render_fn)
    test_abs_z_is_fit_independent()
    test_render_legacy_rel_matches_old_formula(render_fn)
    test_encoder_beta_source()
    bm, poses, trans, fit, feat = test_kin_clearance_identity_on_real_motion(render_fn)
    test_trainer_render_parity_kin_clearance(render_fn, bm, poses, trans, fit, feat)
    test_kin_clearance_fit_independent(bm, poses, trans)
    test_kin_clearance_requires_body_model(render_fn, poses, trans, fit)
    bm2, p2, t2, f2, feat2 = test_abs_z_clearance_layout(render_fn)
    test_abs_z_clearance_parity_and_fit_free(render_fn, bm2, p2, t2, f2, feat2)
    test_pad_root_dim_tensor()
    test_spectral_aux_root_width_follows_mode()
    print("\nOK: root-feature parity pinned, abs_z/zero-beta are fit-free, legacy "
          "preserved, kin_clearance exact, abs_z_clearance keeps anchor + appends "
          "clearance, root-dim padding clean.")
