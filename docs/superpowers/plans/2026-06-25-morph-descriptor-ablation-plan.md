# Morphology-Descriptor Conditioning — Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans (inline) to implement task-by-task.
> Steps use checkbox (`- [ ]`) syntax. **This repo is NOT a git repo** — there are no
> commits; each task's final step is "run the relevant test file(s) green" as the checkpoint.
> **Python env:** all tests/training use `/root/miniconda3/envs/GBC/bin/python` with
> `PYTHONPATH=GBC:GBC_MUJICA` from repo root `/cpfs/user/yaoyifei/codespace/gbc`.

**Goal:** Condition the morph-free retargeter's decoder on a fit-derived per-robot
morphology descriptor, behind flags, and DLC-ablate which encoding/injection improves
GR3 zero-shot.

**Architecture:** Descriptor = fixed-dim SMPL-H bone lengths from each robot's fit
(`morphology_descriptor.py`). A zero-initialized `MorphDescriptorAdapter` injects it at
the single morphology chokepoint `MotionLatentRetargeter.encode_morphology` — either as
a post-MGE token bias (`add`) or a pre-graph node-hidden bias (`node_aug`). Trainers
compute the descriptor per robot from its own fit and pass it in `robot_batch`. Zero-init
means a warm-started model starts identical to the morph-free baseline.

**Tech Stack:** PyTorch, human_body_prior BodyModel, existing MGE/CMAD/RootDecoder,
DLC submit scripts.

**Spec:** `GBC/docs/superpowers/specs/2026-06-25-morph-descriptor-ablation-spec.md`

---

## File Structure

- **Create** `GBC/GBC/utils/data_preparation/morphology_descriptor.py` — descriptor
  extractor (pure function of fit + BodyModel). One responsibility: fit → `(D,)` vector.
- **Create** `GBC/tests/test_morphology_descriptor.py` — descriptor unit tests.
- **Modify** `GBC/GBC/utils/data_preparation/morphology_conditioned_retargeter.py`
  - `MorphologyGraphEncoder.forward` (≈660): optional `node_bias` kwarg.
  - new class `MorphDescriptorAdapter`.
  - `MotionLatentRetargeter.__init__` (≈1328): new args + build adapter + maybe-unused.
  - `MotionLatentRetargeter.encode_morphology` (≈1651): apply adapter.
- **Modify** `GBC/tests/test_morphology_conditioned_retargeter.py` (or new
  `GBC/tests/test_morph_descriptor_injection.py`) — adapter + zero-init identity tests.
- **Modify** `GBC_MUJICA/.../gbc_retargeting/train_graph_latent.py` — `add_morph_descriptor_args`,
  build descriptor into `_rb` (≈2248), pass dim to model ctor (≈2211).
- **Modify** `GBC_MUJICA/.../gbc_retargeting/train_cotrain_motion_latent.py` — per-robot
  descriptor in `build_robot_context` (≈271), args, model ctor dim.
- **Create** `scripts_phaseA/submit_cotrain_morph_{b0,add,addroot,nodeaug}_dlc.sh`.
- **Create** `scripts_phaseA/eval_gr3_zeroshot_morph.py` — render + metrics per ckpt.

---

## Task 1: Descriptor extractor `morphology_descriptor.py`

**Files:**
- Create: `GBC/GBC/utils/data_preparation/morphology_descriptor.py`
- Test: `GBC/tests/test_morphology_descriptor.py`

- [ ] **Step 1: Write the module**

```python
"""Per-robot morphology descriptor derived from the SMPL-H mesh-anchor fit.

Fixed-dim, robot-INDEPENDENT (same SMPL-H kintree for every robot incl. unseen GR3),
so one shared MLP conditions the decoder. This is the per-limb morphology the fit
captures (beta/dmpls/scale) but currently discards. Encoder stays morph-free; only the
decoder sees this. Spec: docs/superpowers/specs/2026-06-25-morph-descriptor-ablation-spec.md
"""
from __future__ import annotations
from typing import Optional
import torch

# SMPL-H body joint order (matches MeshAnchorSMPLHFitter.smplh_body_names).
_SMPLH_BODY_NAMES = [
    "Pelvis", "L_Hip", "R_Hip", "Torso", "L_Knee", "R_Knee", "Spine", "L_Ankle",
    "R_Ankle", "Chest", "L_Toe", "R_Toe", "Neck", "L_Thorax", "R_Thorax", "Head",
    "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
]
_J = {n: i for i, n in enumerate(_SMPLH_BODY_NAMES)}

# (name, a, b, mirror_a, mirror_b) — L/R-averaged bones average |a-b| with |ma-mb|;
# widths/torso/head set mirror to None.
_BONELEN_SPEC = [
    ("upper_leg", "L_Hip", "L_Knee", "R_Hip", "R_Knee"),
    ("lower_leg", "L_Knee", "L_Ankle", "R_Knee", "R_Ankle"),
    ("upper_arm", "L_Shoulder", "L_Elbow", "R_Shoulder", "R_Elbow"),
    ("lower_arm", "L_Elbow", "L_Wrist", "R_Elbow", "R_Wrist"),
    ("shoulder_width", "L_Shoulder", "R_Shoulder", None, None),
    ("hip_width", "L_Hip", "R_Hip", None, None),
    ("torso", "Pelvis", "Chest", None, None),
    ("head", "Neck", "Head", None, None),
]
BONELEN_DIM = len(_BONELEN_SPEC)  # 8


def descriptor_dim(kind: str, beta_dim: int = 16) -> int:
    if kind == "none":
        return 0
    if kind == "bonelen":
        return BONELEN_DIM
    if kind == "betascale":
        return int(beta_dim) + 1
    raise ValueError(f"unknown descriptor kind {kind!r}")


def _smplh_joints(body_model, beta, dmpls, scale, device) -> torch.Tensor:
    out = body_model(betas=beta.to(device), dmpls=dmpls.to(device))
    return (out.Jtr[0] - out.Jtr[0, 0:1, :]) * float(scale)   # (>=22, 3) root-relative, scaled


def _raw_bonelengths(joints: torch.Tensor) -> torch.Tensor:
    vals = []
    for _name, a, b, ma, mb in _BONELEN_SPEC:
        d = (joints[_J[a]] - joints[_J[b]]).norm()
        if ma is not None:
            d = 0.5 * (d + (joints[_J[ma]] - joints[_J[mb]]).norm())
        vals.append(d)
    return torch.stack(vals)   # (8,)


def neutral_bonelengths(body_model, device="cpu", num_betas=16, num_dmpls=8) -> torch.Tensor:
    beta = torch.zeros(1, num_betas)
    dmpls = torch.zeros(1, num_dmpls)
    return _raw_bonelengths(_smplh_joints(body_model, beta, dmpls, 1.0, device))


def morphology_descriptor_from_fit(fit, body_model, kind="bonelen", device="cpu") -> torch.Tensor:
    """Return the (D,) descriptor for one robot's fit as CPU float32."""
    if kind == "none":
        return torch.zeros(0)
    if kind == "betascale":
        beta = fit["beta"][0].detach().float().cpu()
        scale = torch.log(fit["scale"].detach().float().cpu().reshape(1).clamp_min(1e-3))
        return torch.cat([beta, scale])
    if kind == "bonelen":
        joints = _smplh_joints(body_model, fit["beta"], fit["dmpls"], float(fit["scale"]), device)
        raw = _raw_bonelengths(joints).detach().float().cpu()
        ref = neutral_bonelengths(body_model, device,
                                  num_betas=fit["beta"].shape[-1],
                                  num_dmpls=fit["dmpls"].shape[-1]).detach().float().cpu()
        return raw / ref.clamp_min(1e-6) - 1.0
    raise ValueError(f"unknown descriptor kind {kind!r}")
```

- [ ] **Step 2: Write the failing test**

```python
"""Tests for morphology_descriptor: bone-length descriptor from a SMPL-H fit.
Run: PYTHONPATH=GBC:GBC_MUJICA python GBC/tests/test_morphology_descriptor.py
"""
import torch
from GBC.utils.data_preparation.morphology_descriptor import (
    descriptor_dim, BONELEN_DIM, _raw_bonelengths, _J,
    morphology_descriptor_from_fit, _SMPLH_BODY_NAMES,
)


class _StubBody:
    """Fake BodyModel: returns fixed Jtr regardless of beta/dmpls so the pure
    descriptor math is testable without the real SMPL-H model."""
    def __init__(self, jtr):  # jtr: (22,3)
        self._jtr = jtr
    def __call__(self, betas=None, dmpls=None):
        import types
        return types.SimpleNamespace(Jtr=self._jtr.unsqueeze(0))


def _skeleton(scale=1.0):
    J = torch.zeros(22, 3)
    # plant joints so bones have known lengths * scale
    J[_J["L_Hip"]]      = torch.tensor([0.1, 0.0, 0.0]) * scale
    J[_J["L_Knee"]]     = torch.tensor([0.1, 0.0, -0.4]) * scale
    J[_J["L_Ankle"]]    = torch.tensor([0.1, 0.0, -0.8]) * scale
    J[_J["R_Hip"]]      = torch.tensor([-0.1, 0.0, 0.0]) * scale
    J[_J["R_Knee"]]     = torch.tensor([-0.1, 0.0, -0.4]) * scale
    J[_J["R_Ankle"]]    = torch.tensor([-0.1, 0.0, -0.8]) * scale
    J[_J["L_Shoulder"]] = torch.tensor([0.2, 0.0, 0.5]) * scale
    J[_J["L_Elbow"]]    = torch.tensor([0.2, 0.0, 0.2]) * scale
    J[_J["L_Wrist"]]    = torch.tensor([0.2, 0.0, 0.0]) * scale
    J[_J["R_Shoulder"]] = torch.tensor([-0.2, 0.0, 0.5]) * scale
    J[_J["R_Elbow"]]    = torch.tensor([-0.2, 0.0, 0.2]) * scale
    J[_J["R_Wrist"]]    = torch.tensor([-0.2, 0.0, 0.0]) * scale
    J[_J["Pelvis"]]     = torch.tensor([0.0, 0.0, 0.0])
    J[_J["Chest"]]      = torch.tensor([0.0, 0.0, 0.4]) * scale
    J[_J["Neck"]]       = torch.tensor([0.0, 0.0, 0.55]) * scale
    J[_J["Head"]]       = torch.tensor([0.0, 0.0, 0.7]) * scale
    return J


def test_descriptor_dim():
    assert descriptor_dim("none") == 0
    assert descriptor_dim("bonelen") == 8 == BONELEN_DIM
    assert descriptor_dim("betascale", beta_dim=16) == 17


def test_raw_bonelengths_known_skeleton():
    J = _skeleton(1.0)
    b = _raw_bonelengths(J)
    assert b.shape == (8,)
    assert abs(b[0].item() - 0.4) < 1e-5    # upper_leg
    assert abs(b[1].item() - 0.4) < 1e-5    # lower_leg
    assert abs(b[4].item() - 0.4) < 1e-5    # shoulder_width = |0.2-(-0.2)|


def test_bonelen_descriptor_centered_and_scales():
    neutral = _StubBody(_skeleton(1.0))
    fit_neutral = {"beta": torch.zeros(1, 16), "dmpls": torch.zeros(1, 8), "scale": torch.tensor([1.0])}
    d0 = morphology_descriptor_from_fit(fit_neutral, neutral, kind="bonelen")
    assert torch.allclose(d0, torch.zeros(8), atol=1e-5)   # ratio-to-self - 1 = 0
    big = _StubBody(_skeleton(1.0))                          # stub ignores scale arg...
    fit_big = {"beta": torch.zeros(1, 16), "dmpls": torch.zeros(1, 8), "scale": torch.tensor([1.5])}
    d1 = morphology_descriptor_from_fit(fit_big, big, kind="bonelen")
    assert torch.all(d1 > 0.49) and torch.all(d1 < 0.51)    # scale 1.5 -> +0.5 everywhere


def test_betascale_descriptor():
    fit = {"beta": torch.arange(16).float().unsqueeze(0), "dmpls": torch.zeros(1, 8), "scale": torch.tensor([2.0])}
    d = morphology_descriptor_from_fit(fit, None, kind="betascale")
    assert d.shape == (17,)
    assert abs(d[-1].item() - torch.log(torch.tensor(2.0)).item()) < 1e-5


if __name__ == "__main__":
    test_descriptor_dim()
    test_raw_bonelengths_known_skeleton()
    test_bonelen_descriptor_centered_and_scales()
    test_betascale_descriptor()
    print("OK morphology_descriptor")
```

- [ ] **Step 3: Run test to verify it passes**

Run: `cd /cpfs/user/yaoyifei/codespace/gbc && PYTHONPATH=GBC:GBC_MUJICA /root/miniconda3/envs/GBC/bin/python GBC/tests/test_morphology_descriptor.py`
Expected: `OK morphology_descriptor`

- [ ] **Step 4: Verify on REAL fits** (integration sanity, GBC env)

Run a one-off (not committed) that loads the real BodyModel + G1/GR3 fits and prints the
two descriptors; assert GR3 bone-length descriptor componentwise ≥ G1's on legs/arms
(GR3 is the bigger robot — verified in `project_gr3_smplh_fit`):

```bash
PYTHONPATH=GBC:GBC_MUJICA /root/miniconda3/envs/GBC/bin/python - <<'PY'
import torch
from human_body_prior.body_model.body_model import BodyModel
from GBC.utils.data_preparation.morphology_descriptor import morphology_descriptor_from_fit
bm = BodyModel(bm_fname="/cpfs/user/yaoyifei/datasets/smplh/male/model.npz",
               dmpl_fname="/cpfs/user/yaoyifei/datasets/dmpls/male/model.npz",
               num_betas=16, num_dmpls=8).to("cuda:0")
g1 = torch.load("GBC_MUJICA/fits_unitree_g1/smplh/smplh_fit_unitree_g1.pt")
gr3 = torch.load("GBC_MUJICA/fits_fourier_gr3/smplh/smplh_fit_fourier_gr3.pt")
dg1 = morphology_descriptor_from_fit(g1, bm, "bonelen", "cuda:0")
dgr3 = morphology_descriptor_from_fit(gr3, bm, "bonelen", "cuda:0")
print("G1 :", [round(x,3) for x in dg1.tolist()])
print("GR3:", [round(x,3) for x in dgr3.tolist()])
assert (dgr3[:4] > dg1[:4]).all(), "GR3 limbs must read longer than G1"
print("OK: GR3 limbs > G1 in descriptor space")
PY
```
Expected: prints both, `OK: GR3 limbs > G1`.

---

## Task 2: `node_bias` hook on MGE + `MorphDescriptorAdapter`

**Files:**
- Modify: `GBC/GBC/utils/data_preparation/morphology_conditioned_retargeter.py`
- Test: `GBC/tests/test_morph_descriptor_injection.py`

- [ ] **Step 1: Add optional `node_bias` to `MorphologyGraphEncoder.forward`**

In `MorphologyGraphEncoder.forward` (after `x = x + self.control_embed(control_mode)`,
≈ line 671), add a `node_bias` parameter and term. New signature + body:

```python
    def forward(
        self,
        node_features: torch.Tensor,        # (B, K, F)
        slot_assignment: torch.Tensor,      # (B, K) long
        hop_matrix: torch.Tensor,           # (B, K, K) long
        control_mode: torch.Tensor,         # (B, K) long
        dof_padding_mask: Optional[torch.Tensor] = None,
        node_bias: Optional[torch.Tensor] = None,   # (B, d_model) added to every node pre-graph
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, k, _ = node_features.shape
        x = self.feature_proj(node_features)
        x = x + self.slot_embed(slot_assignment)
        x = x + self.control_embed(control_mode)
        if node_bias is not None:
            x = x + node_bias.unsqueeze(1)      # (B, 1, d) broadcast over K, before graph layers
        # ... rest unchanged (cls cat, graph layers, return x[:,1:], x[:,0]) ...
```
(Default `None` keeps every existing caller behavior identical.)

- [ ] **Step 2: Add `MorphDescriptorAdapter`** (place after `RootDecoder`, before
`MotionLatentRetargeter`, ≈ line 1299):

```python
class MorphDescriptorAdapter(nn.Module):
    """Inject a per-robot morphology descriptor into the decoder's morphology tokens.

    Zero-initialized at the descriptor->model boundary so a model warm-started from a
    morph-free ckpt starts IDENTICAL to the baseline and only learns to ADD signal.

    inject:
      "add"      -> bias the post-MGE tokens: m_cls += MLP_cls(d); m_per_dof += MLP_dof(d)
      "node_aug" -> bias the pre-graph node hidden (graph-propagated): MGE node_bias = MLP_node(d)
    target (add only): "both" (root m_cls + joints m_per_dof) | "cls_only" (root only)
    """
    def __init__(self, descriptor_dim: int, d_model: int, inject: str, target: str = "both"):
        super().__init__()
        self.inject = str(inject)
        self.target = str(target)
        if self.inject == "add":
            self.cls_mlp = nn.Sequential(nn.Linear(descriptor_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            nn.init.zeros_(self.cls_mlp[-1].weight); nn.init.zeros_(self.cls_mlp[-1].bias)
            if self.target == "both":
                self.dof_mlp = nn.Sequential(nn.Linear(descriptor_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
                nn.init.zeros_(self.dof_mlp[-1].weight); nn.init.zeros_(self.dof_mlp[-1].bias)
        elif self.inject == "node_aug":
            self.node_mlp = nn.Sequential(nn.Linear(descriptor_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            nn.init.zeros_(self.node_mlp[-1].weight); nn.init.zeros_(self.node_mlp[-1].bias)
        else:
            raise ValueError(f"unknown morph inject {self.inject!r}")

    def node_bias(self, descriptor: torch.Tensor) -> torch.Tensor:   # (B, d_model)
        return self.node_mlp(descriptor)

    def apply_tokens(self, m_per_dof: torch.Tensor, m_cls: torch.Tensor,
                     descriptor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        m_cls = m_cls + self.cls_mlp(descriptor)
        if self.target == "both":
            m_per_dof = m_per_dof + self.dof_mlp(descriptor).unsqueeze(1)
        return m_per_dof, m_cls
```

- [ ] **Step 3: Write the failing test**

```python
"""MorphDescriptorAdapter + MGE node_bias: zero-init identity & descriptor flow.
Run: PYTHONPATH=GBC:GBC_MUJICA python GBC/tests/test_morph_descriptor_injection.py
"""
import torch
from GBC.utils.data_preparation.morphology_conditioned_retargeter import (
    MorphDescriptorAdapter, MorphologyGraphEncoder, URDF_FEATURE_DIM,
)


def _mge_inputs(b=2, k=5, d=16):
    nf = torch.randn(b, k, URDF_FEATURE_DIM)
    sa = torch.zeros(b, k, dtype=torch.long)
    hop = torch.zeros(b, k, k, dtype=torch.long)
    cm = torch.zeros(b, k, dtype=torch.long)
    return nf, sa, hop, cm


def test_node_bias_default_is_noop():
    torch.manual_seed(0)
    mge = MorphologyGraphEncoder(d_model=32, num_graph_layers=1).eval()
    nf, sa, hop, cm = _mge_inputs()
    a1 = mge(nf, sa, hop, cm)
    a2 = mge(nf, sa, hop, cm, node_bias=None)
    assert torch.allclose(a1[0], a2[0]) and torch.allclose(a1[1], a2[1])


def test_add_adapter_zero_init_identity():
    torch.manual_seed(0)
    ad = MorphDescriptorAdapter(8, 32, inject="add", target="both").eval()
    m_per_dof = torch.randn(2, 5, 32); m_cls = torch.randn(2, 32)
    desc = torch.randn(2, 8)
    p2, c2 = ad.apply_tokens(m_per_dof, m_cls, desc)
    assert torch.allclose(p2, m_per_dof) and torch.allclose(c2, m_cls)   # zero-init -> identity
    # after perturbing the zero-inited head, the descriptor MUST change the tokens
    torch.nn.init.normal_(ad.cls_mlp[-1].weight, std=0.5)
    _, c3 = ad.apply_tokens(m_per_dof, m_cls, desc)
    assert not torch.allclose(c3, m_cls)


def test_add_cls_only_leaves_per_dof():
    ad = MorphDescriptorAdapter(8, 32, inject="add", target="cls_only").eval()
    assert not hasattr(ad, "dof_mlp")
    m_per_dof = torch.randn(2, 5, 32); m_cls = torch.randn(2, 32)
    p2, _ = ad.apply_tokens(m_per_dof, m_cls, torch.randn(2, 8))
    assert torch.allclose(p2, m_per_dof)   # per-dof untouched in cls_only


def test_node_aug_zero_init_identity():
    torch.manual_seed(0)
    ad = MorphDescriptorAdapter(8, 32, inject="node_aug").eval()
    nb = ad.node_bias(torch.randn(2, 8))
    assert torch.allclose(nb, torch.zeros(2, 32))   # zero-init -> zero bias
    torch.nn.init.normal_(ad.node_mlp[-1].weight, std=0.5)
    assert not torch.allclose(ad.node_bias(torch.randn(2, 8)), torch.zeros(2, 32))


if __name__ == "__main__":
    test_node_bias_default_is_noop()
    test_add_adapter_zero_init_identity()
    test_add_cls_only_leaves_per_dof()
    test_node_aug_zero_init_identity()
    print("OK morph descriptor injection")
```

- [ ] **Step 4: Run**

Run: `cd /cpfs/user/yaoyifei/codespace/gbc && PYTHONPATH=GBC:GBC_MUJICA /root/miniconda3/envs/GBC/bin/python GBC/tests/test_morph_descriptor_injection.py`
Expected: `OK morph descriptor injection`

---

## Task 3: Wire adapter into `MotionLatentRetargeter`

**Files:**
- Modify: `GBC/GBC/utils/data_preparation/morphology_conditioned_retargeter.py`
- Test: extend `GBC/tests/test_morph_descriptor_injection.py`

- [ ] **Step 1: Add ctor args** to `MotionLatentRetargeter.__init__` signature (after
`root_height_factorized: bool = False,`, ≈ line 1364):

```python
        morph_descriptor_dim: int = 0,
        morph_descriptor_inject: str = "add",     # "add" | "node_aug"
        morph_descriptor_target: str = "both",    # "both" | "cls_only"  (add only)
```

- [ ] **Step 2: Build adapter** in `__init__`. Replace the `self.mge = MorphologyGraphEncoder(...)`
block (≈1411) — MGE feature_dim is unchanged (node_aug uses node_bias, not width), so only
add the adapter AFTER the `self.root_decoder = RootDecoder(...)` block (≈1521):

```python
        # ----- Morphology descriptor adapter (optional) --------------------
        self.morph_descriptor_dim = int(morph_descriptor_dim)
        self.morph_descriptor_inject = str(morph_descriptor_inject)
        self.morph_adapter = None
        if self.morph_descriptor_dim > 0:
            self.morph_adapter = MorphDescriptorAdapter(
                descriptor_dim=self.morph_descriptor_dim,
                d_model=d_model,
                inject=self.morph_descriptor_inject,
                target=str(morph_descriptor_target),
            )
```

- [ ] **Step 3: Apply adapter in `encode_morphology`** (replace body, ≈1651):

```python
    def encode_morphology(self, robot_batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        desc = robot_batch.get("morph_descriptor")
        node_bias = None
        if self.morph_adapter is not None and desc is not None and self.morph_adapter.inject == "node_aug":
            node_bias = self.morph_adapter.node_bias(desc)
        m_per_dof, m_cls = self.mge(
            node_features=robot_batch["node_features"],
            slot_assignment=robot_batch["slot_assignment"],
            hop_matrix=robot_batch["hop_matrix"],
            control_mode=robot_batch["control_mode"],
            dof_padding_mask=robot_batch.get("dof_padding_mask"),
            node_bias=node_bias,
        )
        if self.morph_adapter is not None and desc is not None and self.morph_adapter.inject == "add":
            m_per_dof, m_cls = self.morph_adapter.apply_tokens(m_per_dof, m_cls, desc)
        return m_per_dof, m_cls
```
(The unified-human path calls `encode_morphology(human_batch)` with NO `morph_descriptor`
key → `desc is None` → neutral, which is correct: the human IS the neutral reference.)

- [ ] **Step 4: `morph_descriptor` must survive `_expand_robot_batch`.** It already does:
`_expand_robot_batch` (≈1612) expands any tensor whose `shape[0]==1` to B. The descriptor
is stored `(1, D)` and expands to `(B, D)`. No change needed. Verify in the test below.

- [ ] **Step 5: Add the model-level test** to `test_morph_descriptor_injection.py`:

```python
def _tiny_model(morph_dim=0, inject="add", target="both"):
    from GBC.utils.data_preparation.morphology_conditioned_retargeter import (
        MotionLatentRetargeter, build_synthetic_robot_spec, batch_robot_specs,
    )
    m = MotionLatentRetargeter(
        num_human_joints=21, num_actions=6, d_model=32, z_dim=32,
        latent_mode="per_slot", slot_z=12, morphology_num_heads=4, encoder_num_heads=4,
        decoder_num_heads=4, human_decoder_num_heads=4,
        morph_descriptor_dim=morph_dim, morph_descriptor_inject=inject,
        morph_descriptor_target=target,
    ).eval()
    spec = build_synthetic_robot_spec(num_dofs=6, feature_dim=None, seed=0)
    rb = batch_robot_specs([spec])
    return m, rb


def test_model_zero_init_matches_baseline_at_step0():
    torch.manual_seed(0)
    m, rb = _tiny_model(morph_dim=8, inject="add", target="both")
    B, T = 2, 8
    pose = torch.randn(B, T, 21 * 3); root = torch.randn(B, T, m.root_dim)
    # with a NONZERO descriptor vs no descriptor -> identical at init (zero-init adapter)
    rb_d = {**rb, "morph_descriptor": torch.randn(1, 8)}
    m.set_robot_batch(rb_d); out_d = m(pose, root, sample=False)
    m.set_robot_batch(rb);   out_0 = m(pose, root, sample=False)
    assert torch.allclose(out_d["actions"], out_0["actions"], atol=1e-5)
    assert torch.allclose(out_d["root_xyz"], out_0["root_xyz"], atol=1e-5)
    # perturb adapter -> outputs diverge (descriptor actually flows)
    torch.nn.init.normal_(m.morph_adapter.cls_mlp[-1].weight, std=0.5)
    m.set_robot_batch(rb_d); out_p = m(pose, root, sample=False)
    assert not torch.allclose(out_p["root_xyz"], out_0["root_xyz"], atol=1e-5)


def test_node_aug_model_runs():
    m, rb = _tiny_model(morph_dim=8, inject="node_aug")
    rb_d = {**rb, "morph_descriptor": torch.randn(1, 8)}
    m.set_robot_batch(rb_d)
    out = m(torch.randn(2, 8, 63), torch.randn(2, 8, m.root_dim), sample=False)
    assert out["actions"].shape == (2, 8, 6)
```

Add these two calls to the `__main__` block. **Check** `build_synthetic_robot_spec`'s
real signature first (morphology_conditioned_retargeter.py:215) and adjust the call.

- [ ] **Step 6: Run full model test**

Run: `cd /cpfs/user/yaoyifei/codespace/gbc && PYTHONPATH=GBC:GBC_MUJICA /root/miniconda3/envs/GBC/bin/python GBC/tests/test_morph_descriptor_injection.py`
Expected: `OK morph descriptor injection`

- [ ] **Step 7: Regression — existing model tests still green**

Run: `PYTHONPATH=GBC:GBC_MUJICA /root/miniconda3/envs/GBC/bin/python GBC/tests/test_morphology_conditioned_retargeter.py`
Expected: existing suite passes unchanged (default `morph_descriptor_dim=0` → adapter None →
all paths byte-identical).

---

## Task 4: Trainer wiring (single-robot + cotrain)

**Files:**
- Modify: `GBC_MUJICA/.../gbc_retargeting/train_graph_latent.py`
- Modify: `GBC_MUJICA/.../gbc_retargeting/train_cotrain_motion_latent.py`

- [ ] **Step 1: Shared arg helper** in `train_graph_latent.py` (near the other
`add_argument` blocks; define a module-level function so cotrain can import it):

```python
def add_morph_descriptor_args(parser):
    parser.add_argument("--morph-descriptor-kind", choices=("none", "bonelen", "betascale"),
                        default="none", help="per-robot fit-derived morphology descriptor fed "
                        "to the decoder (encoder stays morph-free). none = current behavior.")
    parser.add_argument("--morph-descriptor-inject", choices=("add", "node_aug"), default="add",
                        help="add = bias post-MGE tokens; node_aug = pre-graph node bias.")
    parser.add_argument("--morph-descriptor-target", choices=("both", "cls_only"), default="both",
                        help="add-only: both = root+joints; cls_only = root (m_cls) only.")
```
Call `add_morph_descriptor_args(parser)` in the single-robot argparser, and in
`train_cotrain_motion_latent.py`'s argparser (import the helper from train_graph_latent).

- [ ] **Step 2: Pass descriptor dim to the model ctor** — single-robot, ≈ ctor call line 2211,
add kwargs computed from args:

```python
            morph_descriptor_dim=__import__("GBC.utils.data_preparation.morphology_descriptor",
                fromlist=["descriptor_dim"]).descriptor_dim(
                    getattr(args, "morph_descriptor_kind", "none"), beta_dim=fit["beta"].shape[-1]),
            morph_descriptor_inject=getattr(args, "morph_descriptor_inject", "add"),
            morph_descriptor_target=getattr(args, "morph_descriptor_target", "both"),
```
(Prefer a clean top-of-file `from GBC.utils.data_preparation.morphology_descriptor import
descriptor_dim, morphology_descriptor_from_fit` and use `descriptor_dim(...)` here.)

- [ ] **Step 3: Build the descriptor into `_rb`** — single-robot, immediately before
`model.set_robot_batch(_rb)` (≈2253):

```python
        if getattr(args, "morph_descriptor_kind", "none") != "none":
            _desc = morphology_descriptor_from_fit(fit, body_model,
                        kind=args.morph_descriptor_kind, device=device)
            _rb["morph_descriptor"] = _desc.to(device).unsqueeze(0)   # (1, D)
        model.set_robot_batch(_rb)
```

- [ ] **Step 4: Cotrain per-robot descriptor** — `train_cotrain_motion_latent.py`,
`build_robot_context`, right after `rb["rest_root_height"] = ...` (≈272). Each context
already loaded its own `fit` (line 167) and shares `body_model`:

```python
    if getattr(args, "morph_descriptor_kind", "none") != "none":
        from GBC.utils.data_preparation.morphology_descriptor import morphology_descriptor_from_fit
        rb["morph_descriptor"] = morphology_descriptor_from_fit(
            fit, body_model, kind=args.morph_descriptor_kind, device=device).to(device).unsqueeze(0)
```
And in the cotrain model ctor (≈333, built from `fit0`), add the same three
`morph_descriptor_*` kwargs (dim from `descriptor_dim(args.morph_descriptor_kind, fit0["beta"].shape[-1])`).
`set_robot_batch(c.robot_batch)` (lines 427, 500) already carries the per-robot descriptor.

- [ ] **Step 5: Smoke both trainers** (1-step dry run on G1, GBC env). Confirm:
(a) `--morph-descriptor-kind none` reproduces current behavior; (b) `bonelen add` runs and
logs a finite loss. Use the smallest existing smoke invocation for `train_graph_latent.py`
with `--morph-descriptor-kind bonelen --morph-descriptor-inject add`. Expected: no shape
errors, finite loss, `morph_descriptor` present in the pinned batch.

---

## Task 5: DLC ablation submit scripts

**Files:**
- Create: `scripts_phaseA/submit_cotrain_morph_b0_dlc.sh` (control — no descriptor)
- Create: `scripts_phaseA/submit_cotrain_morph_add_dlc.sh` (A1: add both)
- Create: `scripts_phaseA/submit_cotrain_morph_addroot_dlc.sh` (A2: add cls_only)
- Create: `scripts_phaseA/submit_cotrain_morph_nodeaug_dlc.sh` (A3: node_aug)

- [ ] **Step 1:** Copy `scripts_phaseA/submit_cotrain_dlc.sh` to each, changing only
(i) `DATE`/`SAVE_DIR`/`JOB_NAME` to a per-cell tag, and (ii) appending the morph flags to
the `train_cotrain_motion_latent` invocation. B0 appends nothing (or `--morph-descriptor-kind none`);
the three treatment cells append:
```
  --morph-descriptor-kind bonelen --morph-descriptor-inject add  --morph-descriptor-target both     # A1
  --morph-descriptor-kind bonelen --morph-descriptor-inject add  --morph-descriptor-target cls_only # A2
  --morph-descriptor-kind bonelen --morph-descriptor-inject node_aug                                # A3
```
All four keep the **same** `INIT_CKPT` (morph-free warm start), EPOCHS, BS, WINDOW, STRIDE.

- [ ] **Step 2: `DRY_RUN=1` each script** and inspect the emitted `dlc` command (the
template supports `DRY_RUN=1` per the script header). Expected: correct flags, distinct
SAVE_DIR per cell, `INIT_CKPT` present, proxy unset.

- [ ] **Step 3: Submit B0 + A1 first** (cheapest informative pair). Capture job IDs; record
in memory. Submit A2/A3 once B0/A1 are running cleanly (avoid burst). **Do not** claim any
result before eval (Task 6).

---

## Task 6: GR3 zero-shot evaluation harness

**Files:**
- Create: `scripts_phaseA/eval_gr3_zeroshot_morph.py`

- [ ] **Step 1: Write the eval** — given a cell ckpt: (a) build the model, load ckpt,
`set_robot_batch` for GR3 **with GR3's `morph_descriptor`** (from GR3's own fit), (b) run a
fixed AMASS clip set through GR3 zero-shot (reuse `render_gr3_zeroshot.py` builders), (c)
render front/side overlays, (d) compute the physical/morph-aware metrics from
`GBC.utils.base.math_utils` (ground-penetration, source-anchored foot-slide, balance/CoM,
root-height vs GR3 kinematic stand height), (e) also report G1/H1-2 val l2m (guard). Print a
one-row summary per cell. (Mirror the existing `render_gr3_zeroshot.py` model/robot setup;
add the `morph_descriptor` to the GR3 robot_batch exactly as the trainer does.)

- [ ] **Step 2: Run on the morph-free baseline ckpt first** to establish reference numbers
(B0 ≈ current cotrain ckpt). Save the metric row. This is the bar every cell must clear.

- [ ] **Step 3: After each DLC cell finishes**, run the eval; render GR3; compare against the
decision rules in the spec (§6). A cell "works" iff GR3 zero-shot improves (visual + ≥1
physical metric, esp. root height) AND G1/H1-2 val held. Record verdict + paths in memory.

---

## Self-Review notes (gaps the executor must close)

- **`build_synthetic_robot_spec` signature** (Task 3 Step 5) — confirm real params at
  morphology_conditioned_retargeter.py:215 before using; the test call is illustrative.
- **Exact ctor-call line numbers drift** — Tasks 3/4 cite ≈ lines; match on surrounding
  code, not line number.
- **`body_model` availability in cotrain** — confirm `build_robot_context` has `body_model`
  in scope when adding the descriptor (it's returned by the function; the fit/body_model are
  built in setup). If `body_model` is created after `rb`, move the descriptor line below it.
- **Eval reuse** — `render_gr3_zeroshot.py` currently builds GR3 robot_batch WITHOUT a
  descriptor; the eval harness must add `morph_descriptor` for descriptor-trained ckpts and
  OMIT it for B0 (the ckpt's `morph_adapter is None`). Gate on `model.morph_adapter`.
- **No-git checkpoints** — after each task, the named test file(s) must run green; there is
  no commit step.
