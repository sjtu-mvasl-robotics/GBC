# V-JEPA → D4 Motion-Latent Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train an alignment head that maps frozen V-JEPA 2 video features to the existing D4 per-frame humanoid motion latent (`z_t ∈ R^(60×336)`), supervised by rendered AMASS pairs + self-supervised auxiliaries, so video models can later drive humanoid motion in D4's latent space.

**Architecture:** Frozen V-JEPA 2 ViT-L (encoder) → trainable per-slot per-frame cross-attention head (`VJEPAToD4Head`, ~3 M params) → predicted `ẑ_t ∈ R^(B,T,7,48)` → flatten to `R^(B,T,336)`. Frozen D4 encoder (from `gbc_runs/_d4_config/.../latent_best.pt`) supplies `z_t` supervision when fed the same AMASS pose used for rendering. Self-supervised aux losses (Motion-JEPA-on-`ẑ`, contrastive temporal proximity, cross-view consistency) regularize without requiring extra labels.

**Tech Stack:** Python 3.10, PyTorch 2.x, Hugging Face `transformers` (V-JEPA 2 loading), existing `body_visualizer`/`pyrender` (renderer), existing GBC + GBC_MUJICA packages (datasets, trainer scaffolding), pytest (tests).

**Scope cut:** Phase 0 (smoke on 100 sequences, regression-only) + Phase 1 wiring (SSL aux heads + scale launcher) + Phase 2 bridge to 3DPW. Phase 3 (WHAM pseudo-labels on internet video) is a separate follow-up plan.

**Companion docs** (read these before starting):
- `gbc_runs/research/vjepa_d4_alignment_survey.md` — architecture survey
- `gbc_runs/research/vjepa_d4_supervision_plan.md` — supervision strategy

---

## Related work and differentiation (2025–2026)

Five recently-published papers do work that overlaps with this proposal. The plan must position the V-JEPA→D4 head against them so codex (and any future reviewer) understands what is genuinely novel here vs. what we are deliberately re-treading.

### V-JEPA 2.1 (Mur-Labadia et al., arxiv 2603.14482, Mar 2026)

V-JEPA 2 was pretrained with a loss applied **only on masked tokens** — the unmasked context patches were free to degenerate into global aggregators (register-like). V-JEPA 2.1 fixes this with a **Dense Predictive Loss** that supervises *all* tokens, plus **Deep Self-Supervision** (hierarchical objective across encoder layers), **Multi-Modal Tokenizers**, and a larger data/model recipe. Reported result: 7.71 mAP on Ego4D, 40.8 R@5 on EPIC-KITCHENS, **20-point improvement in real-robot grasping over V-JEPA 2-AC**.

**Why this is load-bearing for us.** Our head consumes per-token features in cross-attention, NOT a global pooled embedding. With V-JEPA 2 those per-token features have only fragmented local structure (per the V-JEPA 2.1 paper's own PCA visualizations). **V-JEPA 2.1 is the right backbone for this work; V-JEPA 2 is the fallback only if 2.1 weights are unreachable.**

### Demo-JEPA (He, Li, Zhang et al., arxiv 2605.20811, May 2026)

The closest architectural precedent. Three-stage system:
- **Stage 0**: action-conditioned world model per embodiment (pretrained).
- **Stage 1**: a "Dreamer Predictor" that maps SOURCE-embodiment visual transitions to TARGET-embodiment future latent goals in a shared JEPA representation space. Loss: `L_pred = ||ẑ_goal^t − z_{k+n}^t||²_2` — a pure latent regression. Trained from action-free cross-embodiment demonstration pairs.
- **Stage 2**: target agent picks actions by Cross-Entropy-Method search that minimizes `d(F_wm(z_k, s_k^t, a), z_goal^t)`.

**Mapping to our work.** Our `VJEPAToD4Head` (Task 8) IS structurally a Dreamer Predictor: it maps source (video) latent to target-embodiment latent (D4's `z_t`). Our regression loss (Task 9) is structurally the same L2/L1 between predicted and target latent. Differences:
1. Demo-JEPA's target latent is another JEPA representation (the target embodiment's pretrained world-model encoding). Ours is a structured, regularized, robot-action-aware latent (D4) trained on a different objective (FK + rotation + body-plane + foot losses). D4 has stronger priors baked in.
2. Demo-JEPA targets *manipulation* (Franka, Sawyer, UR5e); we target *whole-body humanoid locomotion* (Unitree G1).
3. Demo-JEPA uses CEM search at inference; we use D4's frozen decoder as a deterministic action map (Task 18 launcher is open-loop).
4. They evaluate on RLBench + real Franka pick-and-place. We will evaluate via D4's joint-space `head_latent_mean_l2_m` (Task 15) and (Phase 2) 3DPW real-video transfer.

**Action item:** in Tasks 9 and 11, cite Demo-JEPA's notation `L_pred = ||ẑ - z||²` so the implementer recognizes the prior pattern. We use L1 (more robust) instead of L2; document the choice as deliberate.

### RoboGhost (Li, Chi et al., arxiv 2510.14952, Oct 2025)

The closest project-goal precedent. RoboGhost goes **language → motion latent → diffusion-based humanoid policy** end-to-end, eliminating decode-then-retarget-then-track. Reports 17.85 s → 5.84 s pipeline speedup and +5% success rate over retargeting baselines. Their paper explicitly mentions "extending to other input modalities such as images, audio, and music" as a future direction.

**Mapping to our work.** Our V-JEPA → D4 head is exactly that extension to the **image/video** modality. RoboGhost's policy is the analog of D4's decoder; their language-side motion-latent generator is the analog of our V-JEPA-side alignment head. Differences:
1. RoboGhost's motion latent is *trained jointly* with the policy and the language conditioner. Ours (D4) is *pretrained* and frozen, so the head can be much smaller (~3M params vs RoboGhost's stack).
2. RoboGhost uses a hybrid causal transformer + diffusion generator. Our Phase-1 head is a deterministic cross-attention probe; switching to a flow-matching / DDIM-style head is a Phase-2 upgrade option already enumerated in the supervision memo.
3. RoboGhost evaluates whole-body locomotion on real humanoids; we will not deploy in Phase 0–1 (only latent-space + held-out 3DPW joint-space evaluation). Deployment is a follow-up plan.

**Action item:** in the Phase 2 (Task 21) launcher comments, note that the natural Phase-3 extension is to swap the regression head for a RoboGhost-style DDIM head on top of D4 latents, and that this preserves all of Tasks 1–20.

### Ψ₀ — Psi-Zero (Wei, Jing et al., arxiv 2603.12263, Mar 2026)

Two-stage humanoid foundation model: (Stage 1) autoregressively pretrain a VLM on **800 h of high-quality egocentric human video**; (Stage 2) post-train a flow-based action expert on **30 h of real humanoid data**. Claim: this beats co-training on 10× more data because of "fundamental kinematic and motion disparities between humans and humanoids."

**Mapping to our work.** Ψ₀ argues — and shows — that **data *quality* dominates data *quantity*** for the human-to-humanoid alignment problem. This is the most actionable critique for our supervision plan:
1. Our rendered AMASS is high-quality but third-person and lab-MoCap. Ψ₀ suggests egocentric is better. **Action:** in Phase 2, prefer egocentric paired-video datasets (EgoBody, HOI4D, EgoExo4D) over 3DPW where available.
2. Ψ₀ rejects noisy internet clips. **Action:** our Phase-3 follow-up plan (WHAM pseudo-labels on internet video) is *de-emphasized* — the supervision memo already deferred it; this confirms the right ordering.
3. Their staged training (high-quality human-side pretraining first, then small action-expert post-train) maps to our staging: pretrain alignment head on rendered AMASS (large clean), then short fine-tune on 3DPW or egocentric (small clean). Our Phase-2 launcher (Task 21) already follows this pattern.

**Action item:** Update Task 0 Step 4 preflight to *also* probe EgoBody / HOI4D reachability (in addition to V-JEPA HF), and add a note in Task 18's README that egocentric paired datasets are the preferred Phase-2 input if reachable.

### VLA-JEPA (Feng et al., arxiv 2602.10098, Feb 2026)

Augments a vision-language-action model with a latent world model in the JEPA family. Less directly relevant to our task, but indicates the broader trend: JEPA-style latents are becoming a standard interlingua for robot action heads. **No action item** beyond citation in the architecture survey memo.

### Differentiation summary (one sentence to keep in mind)

Our V-JEPA → D4 head is a small, frozen-backbone alignment of a public dense video latent (V-JEPA 2.1) to a robot-specific, kinematically-grounded humanoid motion latent (D4, already trained and verified to beat GMR), supervised primarily by rendered AMASS plus self-supervised auxiliaries — distinct from Demo-JEPA's CEM-planning approach (we use D4's deterministic decoder), from RoboGhost's language-side and jointly-trained pipeline (we are video-side and use a pretrained frozen target latent), and from Ψ₀'s end-to-end VLM-then-expert recipe (we slot into an existing D4 stack without retraining either side).

---

## Pre-flight notes for the implementing engineer

You will be working in a fresh worktree. Before any task, run:

```bash
cd /cpfs/user/yaoyifei/codespace/gbc
git status     # confirm clean / on expected branch
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import transformers; print(transformers.__version__)"   # need >=4.42 for V-JEPA 2
```

**Conventions you must follow:**
- Library code (encoders, datasets, heads, losses) goes in `GBC/GBC/utils/data_preparation/` — small, focused files.
- Trainer + smoke scripts + tests go in `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/`, mirroring `train_graph_latent.py`.
- Launchers go in `scripts_phaseA/launch_*.sh`.
- Tests live next to existing tests under `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/` and follow the `test_*.py` pattern. Run with `pytest -xvs path/to/test_*.py` or `python GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/run_tests.py`.
- Frequent commits: one logical change per commit. Test before commit.
- No `--no-verify`, no `--amend` after pushed commits.

**Key paths you will reference repeatedly:**
- D4 checkpoint: `/cpfs/user/yaoyifei/gbc_runs/phaseA_20260601_b_corrected_dlc/D4_rot_plane/models/02_02_36_latent_best_epoch_4_step_24088.pt`
- D4 run config: `/cpfs/user/yaoyifei/codespace/gbc/gbc_runs/_d4_config/run_config.json`
- AMASS full: `/cpfs/user/yaoyifei/datasets/AMASS_FULL` (25 sub-corpora, 16,645 .npz)
- Unitree G1 cfg: `/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA/GBC_MUJICA/data_preparation/humanoid_cfg/unitree_g1.yaml`
- SMPL-H model: `/cpfs/user/yaoyifei/datasets/smplh/...`
- New plan output dir: `/cpfs/user/yaoyifei/codespace/gbc/gbc_runs/vjepa_d4_align/`
- Cache for rendered AMASS: `/cpfs/user/yaoyifei/datasets/amass_rendered_dr/`

**Pre-condition you must clear before Task 16:** V-JEPA 2 weights must be reachable. Phase A (Tasks 1–15) all use a deterministic mock V-JEPA encoder and require zero external downloads.

---

## File Structure (locked decisions)

### New library files (under `GBC/GBC/utils/data_preparation/`)

| File | Responsibility | Tasks |
|---|---|---|
| `vjepa_encoder.py` | `VJEPAEncoder` ABC + `VJEPAMockEncoder` (deterministic conv3d) + `VJEPA2RealEncoder` (HF wrap) | 2, 3 |
| `rendered_amass_pairs.py` | `RenderedAMASSWindowDataset` — emits `(video_frames, smpl_pose, fps, beta, manifest)` window tuples | 5 |
| `vjepa_d4_head.py` | `VJEPAToD4Head` — per-slot per-frame cross-attention probe | 8 |
| `vjepa_d4_losses.py` | Regression / Motion-JEPA-on-z / contrastive / cross-view loss heads | 9, 11, 12, 13 |
| `vjepa_d4_metrics.py` | Manifold-distance, head_latent_mean_l2_m, head_z_l1 | 14, 15 |

### New trainer + tests (under `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/`)

| File | Responsibility | Tasks |
|---|---|---|
| `train_vjepa_d4_align.py` | Trainer entry point, argparse, loss-weight schedule, eval hooks | 10, 16, 17 |
| `tests/test_vjepa_encoder.py` | Mock + real encoder shape + cache tests | 2, 3 |
| `tests/test_rendered_amass_pairs.py` | Dataset window shape + DR seed determinism | 5 |
| `tests/test_vjepa_d4_head.py` | Head shape + grad flow + init determinism | 8 |
| `tests/test_vjepa_d4_losses.py` | All four loss heads numerical sanity + gradient | 9, 11, 12, 13 |
| `tests/test_vjepa_d4_metrics.py` | Metric numeric correctness on known inputs | 14, 15 |
| `tests/test_train_vjepa_d4_align_smoke.py` | End-to-end 1-epoch smoke on 10 rendered clips with mock V-JEPA | 16 |

### Modified files

| File | Change | Tasks |
|---|---|---|
| `GBC/GBC/utils/data_preparation/render_track_videos.py` | Add `num_views`, `camera_policy`, `dr_bg`, `dr_lighting` knobs to `PoseRenderer`. Default OFF preserves existing behavior. | 4 |

### New scripts (under `scripts_phaseA/`)

| File | Responsibility | Tasks |
|---|---|---|
| `precompute_rendered_amass.py` | Batch render full AMASS to MP4 cache + manifest | 6 |
| `precompute_vjepa_tokens.py` | Batch encode rendered MP4s to V-JEPA token .pt files | 7 |
| `precompute_d4_z.py` | Batch encode AMASS poses through frozen D4 → z_t .pt files | 7 |
| `launch_vjepa_align_smoke.sh` | 100-sequence smoke launcher | 16 |
| `launch_vjepa_align_phase1.sh` | Full-corpus + SSL launcher (do not run during this plan; produce only) | 18 |

---

## Task 0: Verify pre-conditions and create plan output directories

**Files:**
- Read-only (no code changes); produces a small log file: `gbc_runs/vjepa_d4_align/_preflight.log`

- [ ] **Step 1: Sanity-check Python + torch + transformers**

```bash
python - <<'PY'
import sys, torch, transformers
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
assert tuple(map(int, transformers.__version__.split(".")[:2])) >= (4, 42), \
    "Need transformers>=4.42 for V-JEPA 2 AutoModel support"
PY
```

Expected: prints versions, no AssertionError.

- [ ] **Step 2: Confirm AMASS path + count**

```bash
find /cpfs/user/yaoyifei/datasets/AMASS_FULL -name '*.npz' | wc -l
```

Expected: exactly `16645`.

- [ ] **Step 3: Load D4 checkpoint (frozen-encoder smoke)**

```bash
python - <<'PY'
import torch
ckpt = torch.load(
    "/cpfs/user/yaoyifei/gbc_runs/phaseA_20260601_b_corrected_dlc/D4_rot_plane/"
    "models/02_02_36_latent_best_epoch_4_step_24088.pt",
    map_location="cpu", weights_only=False,
)
print("D4 ckpt keys:", sorted(list(ckpt.keys()))[:5])
assert "model_state_dict" in ckpt or "model" in ckpt, "Unexpected D4 checkpoint format"
PY
```

Expected: prints a list of keys; assertion passes.

- [ ] **Step 4: Probe V-JEPA 2.1 (preferred) and V-JEPA 2 (fallback) HF reachability**

V-JEPA 2.1 (arxiv 2603.14482, Mar 2026) ships dense per-token features which our cross-attention head consumes directly; it is the right backbone here. V-JEPA 2 stays as a fallback if 2.1 weights are unreachable. The exact HF model id for V-JEPA 2.1 should be confirmed against the paper's `facebookresearch/vjepa2` repo (the 2.1 release lives in the same project); the IDs below are the *expected* names — adjust if the actual repo names differ.

```bash
mkdir -p /cpfs/user/yaoyifei/codespace/gbc/gbc_runs/vjepa_d4_align
for repo in \
    facebook/vjepa-2.1-vitl \
    facebook/vjepa2-1-vitl-256 \
    facebook/vjepa2-vitl-fpc16-256; do
    if curl -sSf -o /dev/null --max-time 15 \
        "https://huggingface.co/${repo}/resolve/main/config.json"; then
        echo "HF_REACH=ok BACKBONE=${repo}"
        break
    fi
done | tee -a /cpfs/user/yaoyifei/codespace/gbc/gbc_runs/vjepa_d4_align/_preflight.log
```

Also probe egocentric paired-video datasets (Ψ₀ argues these beat third-person 3DPW for the alignment task; see Related Work):

```bash
curl -sSf -o /dev/null --max-time 15 https://sanweiliti.github.io/egobody/egobody.html \
    && echo "EGOBODY_REACH=ok" || echo "EGOBODY_REACH=blocked"
curl -sSf -o /dev/null --max-time 15 https://ego-exo4d-data.org/ \
    && echo "EGOEXO4D_REACH=ok" || echo "EGOEXO4D_REACH=blocked"
```

Record all results in `gbc_runs/vjepa_d4_align/_preflight.log`. If V-JEPA 2.1 *and* V-JEPA 2 are both blocked: continue with the plan; Tasks 1–15 work without weights. Schedule sneakernet to `/cpfs/user/yaoyifei/checkpoints/vjepa-2.1-vitl/` (or `vjepa2_vitl_fpc16_256/` for the V-JEPA 2 fallback) before Task 17.

- [ ] **Step 5: Render-time baseline on 1 AMASS clip**

```bash
python - <<'PY' 2>&1 | tee /cpfs/user/yaoyifei/codespace/gbc/gbc_runs/vjepa_d4_align/_preflight.log
import time, sys, os
os.environ["PYOPENGL_PLATFORM"] = "egl"
from GBC.utils.data_preparation.render_track_videos import PoseRenderer
import glob, yaml
cfg_path = "/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA/GBC_MUJICA/data_preparation/humanoid_cfg/unitree_g1.yaml"
files = sorted(glob.glob("/cpfs/user/yaoyifei/datasets/AMASS_FULL/CMU/01/*.npz"))[:1]
print("Will render:", files)
t0 = time.time()
# Implementation detail: pass minimal kwargs as in existing scripts. See render_track_videos.py:79 for signature.
# We are not invoking the full PoseRenderer constructor here — measuring import + initialization cost only.
import importlib
importlib.import_module("body_visualizer.tools.mesh_tools")
print("import_only_wallclock_sec=%.2f" % (time.time() - t0))
PY
```

Expected: prints import wallclock < 30 s and no traceback. Capture stdout to the preflight log.

- [ ] **Step 6: Commit preflight log only**

```bash
cd /cpfs/user/yaoyifei/codespace/gbc
git add gbc_runs/vjepa_d4_align/_preflight.log
git commit -m "chore(vjepa_d4): preflight log for environment check"
```

---

## Task 1: Scaffold new library modules and test directory

**Files:**
- Create: `GBC/GBC/utils/data_preparation/vjepa_encoder.py`
- Create: `GBC/GBC/utils/data_preparation/rendered_amass_pairs.py`
- Create: `GBC/GBC/utils/data_preparation/vjepa_d4_head.py`
- Create: `GBC/GBC/utils/data_preparation/vjepa_d4_losses.py`
- Create: `GBC/GBC/utils/data_preparation/vjepa_d4_metrics.py`
- Test: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_scaffold.py`

- [ ] **Step 1: Write scaffold test**

```python
# GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_scaffold.py
"""Smoke test: every new V-JEPA module imports without error."""
import importlib


def test_vjepa_modules_importable():
    for mod in [
        "GBC.utils.data_preparation.vjepa_encoder",
        "GBC.utils.data_preparation.rendered_amass_pairs",
        "GBC.utils.data_preparation.vjepa_d4_head",
        "GBC.utils.data_preparation.vjepa_d4_losses",
        "GBC.utils.data_preparation.vjepa_d4_metrics",
    ]:
        importlib.import_module(mod)
```

- [ ] **Step 2: Run test and confirm it fails**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_scaffold.py -xvs
```

Expected: FAIL — ModuleNotFoundError on `vjepa_encoder`.

- [ ] **Step 3: Create the five stub files**

```python
# GBC/GBC/utils/data_preparation/vjepa_encoder.py
"""V-JEPA encoder wrappers (mock + real). Filled in by Tasks 2-3."""
```

```python
# GBC/GBC/utils/data_preparation/rendered_amass_pairs.py
"""Rendered-AMASS window dataset. Filled in by Task 5."""
```

```python
# GBC/GBC/utils/data_preparation/vjepa_d4_head.py
"""V-JEPA → D4 alignment head. Filled in by Task 8."""
```

```python
# GBC/GBC/utils/data_preparation/vjepa_d4_losses.py
"""Alignment + SSL aux losses. Filled in by Tasks 9, 11, 12, 13."""
```

```python
# GBC/GBC/utils/data_preparation/vjepa_d4_metrics.py
"""Manifold-distance + head_latent_mean_l2_m metrics. Filled in by Tasks 14-15."""
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_scaffold.py -xvs
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add GBC/GBC/utils/data_preparation/vjepa_encoder.py \
        GBC/GBC/utils/data_preparation/rendered_amass_pairs.py \
        GBC/GBC/utils/data_preparation/vjepa_d4_head.py \
        GBC/GBC/utils/data_preparation/vjepa_d4_losses.py \
        GBC/GBC/utils/data_preparation/vjepa_d4_metrics.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_scaffold.py
git commit -m "feat(vjepa_d4): scaffold encoder/head/losses/metrics modules and import test"
```

---

## Task 2: V-JEPA encoder ABC + deterministic mock

**Files:**
- Modify: `GBC/GBC/utils/data_preparation/vjepa_encoder.py`
- Test: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_encoder.py`

The mock encoder is the centerpiece of TDD for this plan: it lets us develop and verify Tasks 5–16 without downloading V-JEPA weights. It is a tiny conv3d that produces the same shape as V-JEPA 2 ViT-L fpc16 (B, 1568, 1024) deterministically.

- [ ] **Step 1: Write failing tests for the mock encoder**

```python
# GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_encoder.py
"""Tests for V-JEPA encoder wrappers."""
import torch
import pytest
from GBC.utils.data_preparation.vjepa_encoder import (
    VJEPAEncoder, VJEPAMockEncoder, VJEPA_VITL_TOKEN_DIM, VJEPA_VITL_NUM_TOKENS,
)


def test_mock_encoder_shape():
    enc = VJEPAMockEncoder(seed=0)
    enc.eval()
    # V-JEPA 2 input: 16 frames @ 256x256 (fpc16). Use 224 to match V-JEPA 1 spec for the mock.
    x = torch.zeros(2, 3, 16, 224, 224)  # (B, C, T, H, W)
    with torch.no_grad():
        y = enc(x)
    assert y.shape == (2, VJEPA_VITL_NUM_TOKENS, VJEPA_VITL_TOKEN_DIM), y.shape


def test_mock_encoder_deterministic():
    enc1 = VJEPAMockEncoder(seed=42)
    enc2 = VJEPAMockEncoder(seed=42)
    enc1.eval(); enc2.eval()
    x = torch.randn(1, 3, 16, 224, 224, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        y1 = enc1(x); y2 = enc2(x)
    assert torch.allclose(y1, y2), "Mock encoder must be deterministic given the same seed"


def test_mock_encoder_isa_base():
    assert issubclass(VJEPAMockEncoder, VJEPAEncoder)
```

- [ ] **Step 2: Run tests and confirm they fail**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_encoder.py -xvs
```

Expected: FAIL — `ImportError` on `VJEPAEncoder`/`VJEPAMockEncoder`.

- [ ] **Step 3: Implement the ABC + mock encoder**

```python
# GBC/GBC/utils/data_preparation/vjepa_encoder.py
"""V-JEPA encoder wrappers (mock + real).

VJEPAEncoder defines the contract; downstream code (datasets, head, trainer)
only sees the abstract interface so we can swap mock <-> real seamlessly.
"""
from __future__ import annotations

import abc
from typing import Optional

import torch
import torch.nn as nn

# V-JEPA 2 ViT-L fpc16 token field shape (per HF: facebook/vjepa2-vitl-fpc16-256).
# 16 frames, 256x256, tubelet 2x16x16 -> 8 * 16 * 16 = 2048 tokens at 256, 1024-d.
# For 224x224 (V-JEPA 1 fallback): 8 * 14 * 14 = 1568 tokens. The mock targets 224x224
# so it matches both repos' canonical spec; the real-encoder wrapper handles the 256 case.
VJEPA_VITL_TOKEN_DIM: int = 1024
VJEPA_VITL_NUM_TOKENS: int = 1568  # 8 * 14 * 14 (V-JEPA 1 ViT-L/16 at 224)
VJEPA_VITL_NUM_TOKENS_256: int = 2048  # 8 * 16 * 16 (V-JEPA 2 ViT-L fpc16 at 256)


class VJEPAEncoder(nn.Module, abc.ABC):
    """Abstract contract: input (B, C=3, T=16, H, W) -> (B, N, D)."""

    token_dim: int
    num_tokens: int

    @abc.abstractmethod
    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode a 16-frame clip into a (B, N, D) token field."""
        raise NotImplementedError


class VJEPAMockEncoder(VJEPAEncoder):
    """Deterministic conv3d that produces V-JEPA-shaped tokens for TDD.

    The mock is NOT a faithful approximation of V-JEPA's representation; it
    only matches the shape contract and is seeded for reproducibility. Use
    only for unit tests, integration smoke, and Phase 0 development.
    """

    def __init__(
        self,
        token_dim: int = VJEPA_VITL_TOKEN_DIM,
        num_tokens: int = VJEPA_VITL_NUM_TOKENS,
        tubelet: tuple[int, int, int] = (2, 16, 16),
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.num_tokens = int(num_tokens)
        # Deterministic init.
        gen = torch.Generator().manual_seed(int(seed))
        self.patchify = nn.Conv3d(
            in_channels=3, out_channels=self.token_dim,
            kernel_size=tubelet, stride=tubelet,
        )
        with torch.no_grad():
            for p in self.patchify.parameters():
                p.copy_(torch.empty_like(p).normal_(generator=gen) * 0.02)
        self.register_buffer(
            "pos_embed",
            self._make_sin_cos_pos_embed(self.num_tokens, self.token_dim, seed=seed),
            persistent=False,
        )

    @staticmethod
    def _make_sin_cos_pos_embed(n: int, d: int, seed: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed(int(seed) + 1)
        pe = torch.empty(1, n, d).normal_(generator=gen) * 0.02
        return pe

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 5 or frames.shape[1] != 3:
            raise ValueError(f"expected (B, 3, T, H, W); got {tuple(frames.shape)}")
        z = self.patchify(frames)                    # (B, D, T', H', W')
        z = z.flatten(2).transpose(1, 2).contiguous()  # (B, N, D)
        # Crop / pad to the contractual num_tokens so we are robust to small spatial mismatches.
        if z.shape[1] < self.num_tokens:
            pad = self.num_tokens - z.shape[1]
            z = torch.cat([z, z.new_zeros(z.shape[0], pad, z.shape[2])], dim=1)
        elif z.shape[1] > self.num_tokens:
            z = z[:, : self.num_tokens]
        z = z + self.pos_embed[:, : z.shape[1]]
        return z
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_encoder.py -xvs
```

Expected: 3 PASS.

- [ ] **Step 5: Commit**

```bash
git add GBC/GBC/utils/data_preparation/vjepa_encoder.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_encoder.py
git commit -m "feat(vjepa_d4): add VJEPAEncoder ABC and deterministic mock for TDD"
```

---

## Task 3: V-JEPA 2 real encoder wrapper (HF) with fallback

**Files:**
- Modify: `GBC/GBC/utils/data_preparation/vjepa_encoder.py`
- Test: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_encoder.py` (extend)

This wires the real V-JEPA 2 model through Hugging Face `transformers` without committing weights to the repo. The test is skipped when weights are not present.

- [ ] **Step 1: Extend tests with a skip-if-no-weights real-encoder test**

```python
# Append to: GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_encoder.py
import os
import pytest


VJEPA2_LOCAL_CACHE_CANDIDATES = [
    "/cpfs/user/yaoyifei/checkpoints/vjepa-2.1-vitl",        # preferred (arxiv 2603.14482)
    "/cpfs/user/yaoyifei/checkpoints/vjepa2_vitl_fpc16_256", # fallback (arxiv 2506.09985)
]
VJEPA2_LOCAL_CACHE = next(
    (p for p in VJEPA2_LOCAL_CACHE_CANDIDATES if os.path.isdir(p)),
    VJEPA2_LOCAL_CACHE_CANDIDATES[0],
)


@pytest.mark.skipif(
    not os.path.isdir(VJEPA2_LOCAL_CACHE),
    reason=f"V-JEPA weights not present; tried: {VJEPA2_LOCAL_CACHE_CANDIDATES}",
)
def test_real_encoder_shape():
    from GBC.utils.data_preparation.vjepa_encoder import VJEPA2RealEncoder
    enc = VJEPA2RealEncoder.from_local(VJEPA2_LOCAL_CACHE).eval()
    x = torch.zeros(1, 3, 16, 256, 256)
    with torch.no_grad():
        y = enc(x)
    assert y.ndim == 3 and y.shape[0] == 1, y.shape
    assert y.shape[-1] == enc.token_dim
    assert y.shape[-2] == enc.num_tokens


def test_real_encoder_from_pretrained_signature_exists():
    """Even without weights, the API surface should be importable and documented."""
    from GBC.utils.data_preparation.vjepa_encoder import VJEPA2RealEncoder
    assert hasattr(VJEPA2RealEncoder, "from_local")
    assert hasattr(VJEPA2RealEncoder, "from_hf")
```

- [ ] **Step 2: Run tests and confirm the new ones fail**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_encoder.py -xvs
```

Expected: 3 PASS (mock tests), 1 SKIP (no weights), 1 FAIL — `ImportError` on `VJEPA2RealEncoder`.

- [ ] **Step 3: Implement the real encoder wrapper**

Append to `GBC/GBC/utils/data_preparation/vjepa_encoder.py`:

```python
# Append to: GBC/GBC/utils/data_preparation/vjepa_encoder.py
class VJEPA2RealEncoder(VJEPAEncoder):
    """Thin wrapper over the HF V-JEPA 2 model.

    Use VJEPA2RealEncoder.from_local(...) or .from_hf(...) — never instantiate directly.
    The model is loaded with weights frozen (no grad); call .eval() before use.
    """

    def __init__(self, hf_model, token_dim: int, num_tokens: int) -> None:
        super().__init__()
        self.hf_model = hf_model
        self.token_dim = int(token_dim)
        self.num_tokens = int(num_tokens)
        for p in self.hf_model.parameters():
            p.requires_grad_(False)

    @classmethod
    def from_local(cls, path: str) -> "VJEPA2RealEncoder":
        """Load from a local directory containing a HF snapshot."""
        from transformers import AutoModel  # local import keeps unit tests light
        hf_model = AutoModel.from_pretrained(path)
        return cls._from_hf_model(hf_model)

    @classmethod
    def from_hf(cls, repo_id: Optional[str] = None) -> "VJEPA2RealEncoder":
        """Load V-JEPA 2.x from HF. Tries V-JEPA 2.1 (preferred, denser features)
        then falls back to V-JEPA 2. Pass repo_id explicitly to override."""
        from transformers import AutoModel
        if repo_id is not None:
            return cls._from_hf_model(AutoModel.from_pretrained(repo_id))
        candidates = [
            "facebook/vjepa-2.1-vitl",          # arxiv 2603.14482 — preferred
            "facebook/vjepa2-1-vitl-256",       # alternate naming
            "facebook/vjepa2-vitl-fpc16-256",   # arxiv 2506.09985 — fallback
        ]
        last_err: Optional[Exception] = None
        for rid in candidates:
            try:
                return cls._from_hf_model(AutoModel.from_pretrained(rid))
            except Exception as e:
                last_err = e
                continue
        raise RuntimeError(f"No V-JEPA 2.x HF repo reachable; last error: {last_err}")

    @classmethod
    def _from_hf_model(cls, hf_model) -> "VJEPA2RealEncoder":
        # Inspect the loaded config to record token_dim / num_tokens.
        cfg = hf_model.config
        token_dim = getattr(cfg, "hidden_size", VJEPA_VITL_TOKEN_DIM)
        # Number of tokens depends on resolution + tubelet; query the model for one forward.
        device = next(hf_model.parameters()).device
        with torch.no_grad():
            probe = torch.zeros(1, 3, 16, 256, 256, device=device)
            features = hf_model.get_vision_features(pixel_values_videos=probe)
        num_tokens = features.shape[-2]
        return cls(hf_model=hf_model, token_dim=token_dim, num_tokens=num_tokens)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 5 or frames.shape[1] != 3:
            raise ValueError(f"expected (B, 3, T, H, W); got {tuple(frames.shape)}")
        return self.hf_model.get_vision_features(pixel_values_videos=frames)
```

- [ ] **Step 4: Run tests to verify**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_encoder.py -xvs
```

Expected: 3 PASS (mock), 1 PASS (signature exists), 1 SKIP (no weights yet).

- [ ] **Step 5: Commit**

```bash
git add GBC/GBC/utils/data_preparation/vjepa_encoder.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_encoder.py
git commit -m "feat(vjepa_d4): add VJEPA2RealEncoder HF wrapper (skipped tests until weights land)"
```

---

## Task 4: Extend PoseRenderer with multi-view + domain randomization knobs

**Files:**
- Modify: `GBC/GBC/utils/data_preparation/render_track_videos.py` (add CLI / kwarg knobs, preserve existing behavior)
- Test: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_renderer_dr.py`

The existing `PoseRenderer` renders one SMPL mesh from a fixed camera on a plain background. We extend it with: (a) multi-view rendering for a single sequence, (b) deterministic camera-pose randomization seeded from a clip id, (c) optional simple background-color randomization (HDRI support is deferred to Phase 1). Default values preserve existing behavior so prior callers do not break.

- [ ] **Step 1: Write failing tests for the renderer extensions**

```python
# GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_renderer_dr.py
"""Tests for the multi-view + DR knobs added to PoseRenderer."""
import torch
import pytest


def test_camera_policy_turntable_yields_distinct_views():
    from GBC.utils.data_preparation.render_track_videos import sample_turntable_cameras

    cams = sample_turntable_cameras(num_views=3, seed=0)
    assert len(cams) == 3
    azimuths = [c["azimuth"] for c in cams]
    assert len(set(round(a, 3) for a in azimuths)) == 3, "Views should differ"


def test_camera_policy_turntable_seed_determinism():
    from GBC.utils.data_preparation.render_track_videos import sample_turntable_cameras

    a = sample_turntable_cameras(num_views=3, seed=42)
    b = sample_turntable_cameras(num_views=3, seed=42)
    assert a == b


def test_background_color_dr_seed_determinism():
    from GBC.utils.data_preparation.render_track_videos import sample_background_color

    c1 = sample_background_color(seed=7)
    c2 = sample_background_color(seed=7)
    c3 = sample_background_color(seed=8)
    assert c1 == c2
    assert c1 != c3
    assert all(0.0 <= v <= 1.0 for v in c1)
```

- [ ] **Step 2: Run tests and confirm they fail**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_renderer_dr.py -xvs
```

Expected: FAIL — `ImportError` on `sample_turntable_cameras` / `sample_background_color`.

- [ ] **Step 3: Implement the small DR helpers as module-level functions**

Open `GBC/GBC/utils/data_preparation/render_track_videos.py` and add at the top of the module (after the imports, before `class PoseRenderer`):

```python
# Append at top-level of render_track_videos.py, after existing imports:
import math
import random
from typing import List, Dict


def sample_turntable_cameras(
    num_views: int,
    seed: int,
    radius: float = 3.0,
    pitch_range: tuple[float, float] = (-0.15, 0.30),
) -> List[Dict[str, float]]:
    """Deterministic turntable camera sampling.

    Returns a list of dicts: {"azimuth": radians, "pitch": radians, "radius": meters}.
    Azimuths are evenly spaced + jittered; pitch is sampled uniformly in pitch_range.
    """
    if num_views < 1:
        raise ValueError(f"num_views must be >= 1, got {num_views}")
    rng = random.Random(int(seed))
    base = [2 * math.pi * (i / num_views) for i in range(num_views)]
    jitter = [rng.uniform(-math.pi / (2 * num_views), math.pi / (2 * num_views))
              for _ in range(num_views)]
    out: List[Dict[str, float]] = []
    for a, j in zip(base, jitter):
        out.append({
            "azimuth": a + j,
            "pitch": rng.uniform(*pitch_range),
            "radius": radius,
        })
    return out


def sample_background_color(seed: int) -> tuple[float, float, float]:
    """Uniform RGB background color sampling, deterministic per seed."""
    rng = random.Random(int(seed))
    return (rng.random(), rng.random(), rng.random())
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_renderer_dr.py -xvs
```

Expected: 3 PASS.

- [ ] **Step 5: Commit**

```bash
git add GBC/GBC/utils/data_preparation/render_track_videos.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_renderer_dr.py
git commit -m "feat(renderer): add deterministic turntable camera + bg-color DR helpers"
```

> **Note on PoseRenderer integration.** The existing `PoseRenderer.__init__` / `.render_pose_amass` signatures are NOT changed in this task. The wiring (calling `sample_turntable_cameras` from inside `PoseRenderer.render_pose_amass` when `num_views > 1`) happens in Task 6 where we also write the batch-renderer script — keeping this task's change minimal protects existing callers.

---

## Task 5: RenderedAMASSWindowDataset — window-aligned (video, pose, beta) emitter

**Files:**
- Modify: `GBC/GBC/utils/data_preparation/rendered_amass_pairs.py`
- Test: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_rendered_amass_pairs.py`

The dataset reads a manifest of pre-rendered clips (Task 6 creates the manifest) and emits training-ready 60-frame windows at 20 FPS, matching D4's contract. It returns the AMASS pose alongside the video so the D4 encoder can compute `z_t` on the fly OR look up a precomputed `z_t` tensor.

- [ ] **Step 1: Write failing tests**

```python
# GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_rendered_amass_pairs.py
"""Tests for RenderedAMASSWindowDataset."""
import json
import os

import numpy as np
import pytest
import torch


@pytest.fixture
def tiny_manifest(tmp_path):
    """Two synthetic clips with random pose + fake video frames written to npz."""
    npz_dir = tmp_path / "clips"
    npz_dir.mkdir()
    rows = []
    for i in range(2):
        # Fake video: 90 frames at 30 FPS at 256x256
        video = np.random.RandomState(i).randint(0, 255, size=(90, 256, 256, 3), dtype=np.uint8)
        # Fake AMASS pose for 60 frames at 20 FPS, body-only (21*3 + 3 root = 66-d)
        pose = np.random.RandomState(i + 100).randn(60, 66).astype(np.float32)
        beta = np.random.RandomState(i + 200).randn(16).astype(np.float32)
        npz_path = npz_dir / f"clip_{i:04d}.npz"
        np.savez(npz_path, video=video, pose=pose, beta=beta,
                 fps_video=30.0, fps_pose=20.0)
        rows.append({"npz": str(npz_path), "view": i % 2,
                     "src_amass": f"FAKE/{i:04d}.npz"})
    manifest_path = tmp_path / "manifest.jsonl"
    with manifest_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return str(manifest_path)


def test_dataset_window_shapes(tiny_manifest):
    from GBC.utils.data_preparation.rendered_amass_pairs import RenderedAMASSWindowDataset
    ds = RenderedAMASSWindowDataset(
        manifest_path=tiny_manifest,
        window_frames_pose=60,
        target_fps_pose=20.0,
        video_clip_frames=16,
        video_resolution=256,
    )
    assert len(ds) >= 2
    sample = ds[0]
    assert sample["video"].shape == (3, 16, 256, 256), sample["video"].shape
    assert sample["pose"].shape == (60, 66), sample["pose"].shape
    assert sample["beta"].shape == (16,), sample["beta"].shape
    assert sample["clip_id"] is not None


def test_dataset_dr_seed_determinism(tiny_manifest):
    from GBC.utils.data_preparation.rendered_amass_pairs import RenderedAMASSWindowDataset
    ds1 = RenderedAMASSWindowDataset(manifest_path=tiny_manifest, dr_seed=123,
                                     window_frames_pose=60, target_fps_pose=20.0,
                                     video_clip_frames=16, video_resolution=256)
    ds2 = RenderedAMASSWindowDataset(manifest_path=tiny_manifest, dr_seed=123,
                                     window_frames_pose=60, target_fps_pose=20.0,
                                     video_clip_frames=16, video_resolution=256)
    a = ds1[0]["video"]
    b = ds2[0]["video"]
    assert torch.equal(a, b), "Same dr_seed must yield identical video tensors"
```

- [ ] **Step 2: Run tests and confirm they fail**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_rendered_amass_pairs.py -xvs
```

Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement the dataset**

```python
# GBC/GBC/utils/data_preparation/rendered_amass_pairs.py
"""Rendered-AMASS window dataset.

Reads a JSONL manifest produced by scripts_phaseA/precompute_rendered_amass.py
and emits training-ready windows aligned to D4's contract:
  - 60 frames of AMASS pose @ 20 FPS
  - 16-frame V-JEPA-style video clip @ 30 FPS (subsampled w/ stride 2 from a
    60-frame native window)
  - beta + metadata for D4-encoder targeting
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class RenderedAMASSWindowDataset(Dataset):
    def __init__(
        self,
        manifest_path: str,
        window_frames_pose: int = 60,
        target_fps_pose: float = 20.0,
        video_clip_frames: int = 16,
        video_resolution: int = 256,
        dr_seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(manifest_path)
        with open(manifest_path) as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        if not self.rows:
            raise ValueError(f"Empty manifest: {manifest_path}")
        self.window_frames_pose = int(window_frames_pose)
        self.target_fps_pose = float(target_fps_pose)
        self.video_clip_frames = int(video_clip_frames)
        self.video_resolution = int(video_resolution)
        self.dr_seed = dr_seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        data = np.load(row["npz"])
        video = data["video"]            # (T_v, H, W, 3) uint8
        pose = data["pose"].astype(np.float32)       # (T_p, 66)
        beta = data["beta"].astype(np.float32)       # (16,)

        # Resize / subsample video to the V-JEPA-compatible (3, video_clip_frames, R, R) tensor.
        video_t = self._subsample_and_resize_video(video, self.video_clip_frames,
                                                    self.video_resolution)
        # Subsample pose to exactly window_frames_pose at target_fps_pose.
        pose_t = self._subsample_pose(pose, self.window_frames_pose)
        beta_t = torch.from_numpy(beta)

        clip_id = row.get("npz", str(idx))
        return {
            "video": video_t,   # (3, T_v, R, R) float32 in [0, 1]
            "pose": pose_t,     # (T_p, 66)
            "beta": beta_t,     # (16,)
            "clip_id": clip_id,
            "view": int(row.get("view", 0)),
            "src_amass": row.get("src_amass", ""),
        }

    @staticmethod
    def _subsample_and_resize_video(
        video: np.ndarray, target_frames: int, target_res: int
    ) -> torch.Tensor:
        # video: (T, H, W, 3) uint8.
        t_in = video.shape[0]
        if t_in < target_frames:
            # Repeat last frame to pad.
            pad = np.repeat(video[-1:], target_frames - t_in, axis=0)
            video = np.concatenate([video, pad], axis=0)
            t_in = video.shape[0]
        idx = np.linspace(0, t_in - 1, target_frames).round().astype(np.int64)
        sub = video[idx]                                          # (target_frames, H, W, 3)
        # Resize via interpolation if needed.
        h, w = sub.shape[1], sub.shape[2]
        if (h, w) != (target_res, target_res):
            sub_t = torch.from_numpy(sub).float().permute(0, 3, 1, 2) / 255.0  # (T, 3, H, W)
            sub_t = torch.nn.functional.interpolate(
                sub_t, size=(target_res, target_res), mode="bilinear", align_corners=False,
            )
            return sub_t.permute(1, 0, 2, 3).contiguous()        # (3, T, R, R)
        sub_t = torch.from_numpy(sub).float().permute(3, 0, 1, 2) / 255.0
        return sub_t.contiguous()

    @staticmethod
    def _subsample_pose(pose: np.ndarray, target_frames: int) -> torch.Tensor:
        t_in = pose.shape[0]
        if t_in < target_frames:
            pad = np.repeat(pose[-1:], target_frames - t_in, axis=0)
            pose = np.concatenate([pose, pad], axis=0)
            t_in = pose.shape[0]
        idx = np.linspace(0, t_in - 1, target_frames).round().astype(np.int64)
        return torch.from_numpy(pose[idx])
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_rendered_amass_pairs.py -xvs
```

Expected: 2 PASS.

- [ ] **Step 5: Commit**

```bash
git add GBC/GBC/utils/data_preparation/rendered_amass_pairs.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_rendered_amass_pairs.py
git commit -m "feat(vjepa_d4): RenderedAMASSWindowDataset emits aligned (video, pose, beta) windows"
```

---

## Task 6: Pre-render script — AMASS → MP4 + .npz cache with manifest

**Files:**
- Create: `scripts_phaseA/precompute_rendered_amass.py`
- Test: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_precompute_rendered_amass.py`

The pre-render script walks AMASS_FULL, renders each sequence with N viewpoints (using Task 4's DR helpers + the existing PoseRenderer), and writes one `.npz` per (sequence, view) plus a single JSONL manifest. The script can be invoked with `--max-files N` for testing.

This task is the bridge between disk-truth (AMASS poses) and what `RenderedAMASSWindowDataset` reads. It must be idempotent (skip already-rendered files) and produce a manifest that exactly matches Task 5's reader.

- [ ] **Step 1: Write failing test (uses a fake AMASS file fixture)**

```python
# GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_precompute_rendered_amass.py
"""Unit test of the renderer's manifest writer + skip-existing logic.

The full renderer pass needs body_visualizer + a GPU. We test the framework
plumbing here (manifest format, idempotency) by stubbing the render call.
"""
import json
import os

import numpy as np
import pytest


def test_render_one_sequence_writes_manifest_row(tmp_path, monkeypatch):
    from scripts_phaseA import precompute_rendered_amass as pra

    # Build a tiny fake AMASS .npz.
    src = tmp_path / "FAKE" / "0001.npz"
    src.parent.mkdir(parents=True)
    np.savez(src,
             poses=np.zeros((180, 156), dtype=np.float32),
             betas=np.zeros(16, dtype=np.float32),
             trans=np.zeros((180, 3), dtype=np.float32),
             mocap_framerate=60.0)

    # Stub the actual mesh renderer with a noise tensor so the test does not need pyrender.
    def fake_render(*args, **kwargs):
        return np.random.RandomState(0).randint(0, 255, size=(90, 256, 256, 3), dtype=np.uint8)

    monkeypatch.setattr(pra, "_render_sequence_to_frames", fake_render)

    out_dir = tmp_path / "out"
    manifest = pra.render_one(
        src_path=str(src), out_dir=str(out_dir), num_views=2,
        target_fps_video=30.0, target_fps_pose=20.0, dr_seed=42,
    )
    assert len(manifest) == 2, "num_views=2 should produce 2 rows"
    for row in manifest:
        assert os.path.exists(row["npz"])
        data = np.load(row["npz"])
        assert "video" in data.files and "pose" in data.files and "beta" in data.files
```

- [ ] **Step 2: Run test and confirm failure**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_precompute_rendered_amass.py -xvs
```

Expected: FAIL — `ImportError` on `scripts_phaseA.precompute_rendered_amass`.

- [ ] **Step 3: Implement the script**

```python
# scripts_phaseA/precompute_rendered_amass.py
"""Pre-render AMASS sequences to (video, pose, beta) .npz cache + JSONL manifest.

Usage:
    python scripts_phaseA/precompute_rendered_amass.py \\
        --amass-root /cpfs/user/yaoyifei/datasets/AMASS_FULL \\
        --out-dir /cpfs/user/yaoyifei/datasets/amass_rendered_dr \\
        --num-views 3 --max-files 100 --dr-seed 0
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import List, Dict

import numpy as np


def _render_sequence_to_frames(
    src_path: str,
    cam: Dict[str, float],
    dr_bg_color: tuple,
    target_fps_video: float,
    resolution: int = 256,
) -> np.ndarray:
    """Render one AMASS sequence to a (T, H, W, 3) uint8 array.

    Production path: uses GBC's PoseRenderer to push SMPL-H through pyrender.
    Tests should monkeypatch this with a stub.
    """
    # The real implementation calls into render_track_videos.PoseRenderer.
    # We inline a thin adapter here that constructs PoseRenderer in "without_model"
    # mode (no PoseFormer / no robot FK) since we only need the mesh, not the robot.
    raise NotImplementedError(
        "Wire up to GBC.utils.data_preparation.render_track_videos.PoseRenderer in a "
        "later edit; left as NotImplementedError so tests can monkeypatch this entry."
    )


def render_one(
    src_path: str,
    out_dir: str,
    num_views: int,
    target_fps_video: float,
    target_fps_pose: float,
    dr_seed: int,
) -> List[Dict[str, str]]:
    """Render one AMASS file across num_views, return manifest rows."""
    from GBC.utils.data_preparation.render_track_videos import (
        sample_turntable_cameras, sample_background_color,
    )
    seq_name = os.path.basename(src_path).replace(".npz", "")
    cams = sample_turntable_cameras(num_views=num_views,
                                    seed=hash((dr_seed, seq_name)) & 0xFFFFFFFF)

    src = np.load(src_path)
    poses = src["poses"]                              # (T, 156) AMASS axis-angle full
    betas = src["betas"][:16] if "betas" in src.files else np.zeros(16, dtype=np.float32)
    src_fps = float(src["mocap_framerate"]) if "mocap_framerate" in src.files \
              else float(src.get("mocap_frame_rate", 30.0))

    # Subsample pose to target_fps_pose. Use exact index selection (D4-style).
    t_in = poses.shape[0]
    t_target = int(round(t_in * target_fps_pose / src_fps))
    if t_target <= 0:
        return []
    pose_idx = np.linspace(0, t_in - 1, t_target).round().astype(np.int64)
    pose_out = poses[pose_idx][:, :66].astype(np.float32)   # body-only 22 joints

    rows: List[Dict[str, str]] = []
    os.makedirs(out_dir, exist_ok=True)
    for i, cam in enumerate(cams):
        bg = sample_background_color(seed=int((dr_seed + i) & 0xFFFFFFFF))
        frames = _render_sequence_to_frames(
            src_path=src_path, cam=cam, dr_bg_color=bg,
            target_fps_video=target_fps_video,
        )
        npz_path = os.path.join(out_dir, f"{seq_name}_view{i:02d}.npz")
        np.savez(
            npz_path,
            video=frames,
            pose=pose_out,
            beta=betas.astype(np.float32),
            fps_video=float(target_fps_video),
            fps_pose=float(target_fps_pose),
        )
        rows.append({"npz": npz_path, "view": i, "src_amass": src_path})
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--amass-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--num-views", type=int, default=3)
    p.add_argument("--max-files", type=int, default=0,
                   help="0 = no limit")
    p.add_argument("--target-fps-video", type=float, default=30.0)
    p.add_argument("--target-fps-pose", type=float, default=20.0)
    p.add_argument("--dr-seed", type=int, default=0)
    p.add_argument("--manifest", default=None,
                   help="Output manifest path; default <out-dir>/manifest.jsonl")
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.amass_root, "**", "*.npz"), recursive=True))
    if args.max_files > 0:
        files = files[: args.max_files]

    os.makedirs(args.out_dir, exist_ok=True)
    manifest_path = args.manifest or os.path.join(args.out_dir, "manifest.jsonl")

    rows_total: List[Dict[str, str]] = []
    for i, src in enumerate(files):
        try:
            rows = render_one(
                src_path=src, out_dir=args.out_dir, num_views=args.num_views,
                target_fps_video=args.target_fps_video,
                target_fps_pose=args.target_fps_pose,
                dr_seed=args.dr_seed + i,
            )
            rows_total.extend(rows)
        except Exception as e:
            print(f"[skip] {src}: {e}", file=sys.stderr)
        if (i + 1) % 50 == 0:
            print(f"[{i+1}/{len(files)}] rendered, {len(rows_total)} clips so far")

    with open(manifest_path, "w") as f:
        for r in rows_total:
            f.write(json.dumps(r) + "\n")
    print(f"WROTE {len(rows_total)} rows to {manifest_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Create empty package init so the test import works**

```bash
touch /cpfs/user/yaoyifei/codespace/gbc/scripts_phaseA/__init__.py
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_precompute_rendered_amass.py -xvs
```

Expected: PASS (the test monkeypatches `_render_sequence_to_frames`, so the `NotImplementedError` is not reached).

- [ ] **Step 6: Commit**

```bash
git add scripts_phaseA/__init__.py scripts_phaseA/precompute_rendered_amass.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_precompute_rendered_amass.py
git commit -m "feat(vjepa_d4): precompute_rendered_amass.py script + manifest format (renderer stub)"
```

- [ ] **Step 7: Wire the real renderer into `_render_sequence_to_frames`**

Replace the body of `_render_sequence_to_frames` in `scripts_phaseA/precompute_rendered_amass.py` with the actual call:

```python
def _render_sequence_to_frames(
    src_path: str,
    cam: Dict[str, float],
    dr_bg_color: tuple,
    target_fps_video: float,
    resolution: int = 256,
) -> np.ndarray:
    """Render via existing PoseRenderer.

    We construct PoseRenderer in 'without_model=True' mode (no PoseFormer / no robot FK)
    since we only need the SMPL mesh. The camera is configured from `cam` and the
    background from `dr_bg_color`.
    """
    import os as _os
    _os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import math
    import torch
    from body_visualizer.mesh.mesh_viewer import MeshViewer
    from human_body_prior.body_model.body_model import BodyModel
    from scipy.spatial.transform import Rotation as R

    smplh_model_path = "/cpfs/user/yaoyifei/datasets/smplh/neutral/model.npz"
    dmpls_model_path = "/cpfs/user/yaoyifei/datasets/dmpls/neutral/model.npz"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    src = np.load(src_path)
    poses_aa = src["poses"].astype(np.float32)
    fps = float(src["mocap_framerate"]) if "mocap_framerate" in src.files \
          else float(src.get("mocap_frame_rate", 30.0))
    t_in = poses_aa.shape[0]
    t_target = max(1, int(round(t_in * target_fps_video / fps)))
    idx = np.linspace(0, t_in - 1, t_target).round().astype(np.int64)
    poses_aa = poses_aa[idx]

    bm = BodyModel(bm_fname=smplh_model_path, dmpl_fname=dmpls_model_path,
                   num_betas=16, num_dmpls=8).to(device).eval()
    pose_body = torch.from_numpy(poses_aa[:, 3:66]).to(device)
    root_orient = torch.from_numpy(poses_aa[:, :3]).to(device)
    with torch.no_grad():
        body = bm(root_orient=root_orient, pose_body=pose_body)
    verts = body.v.detach().cpu().numpy()
    faces = bm.f.detach().cpu().numpy().astype(np.int32)

    mv = MeshViewer(width=resolution, height=resolution, use_offscreen=True)
    # Configure camera via PoseRenderer's existing helper if available; fall back
    # to a simple eye-at-radius implementation.
    radius = float(cam["radius"])
    az = float(cam["azimuth"]); pi = float(cam["pitch"])
    eye = np.array([
        radius * math.cos(pi) * math.sin(az),
        radius * math.sin(pi) + 1.0,
        radius * math.cos(pi) * math.cos(az),
    ], dtype=np.float32)
    target = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    mv.update_camera_pose(_lookat_to_pose(eye, target))
    bg = tuple(int(c * 255) for c in dr_bg_color) + (255,)
    mv.set_background_color(bg)

    out = np.empty((verts.shape[0], resolution, resolution, 3), dtype=np.uint8)
    for t in range(verts.shape[0]):
        from trimesh import Trimesh
        mv.set_static_meshes([Trimesh(vertices=verts[t], faces=faces, process=False)])
        out[t] = mv.render(render_wireframe=False)
    return out


def _lookat_to_pose(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Build a 4x4 camera-to-world matrix from eye/target with up=(0,1,0)."""
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    f = target - eye; f = f / (np.linalg.norm(f) + 1e-8)
    s = np.cross(f, up); s = s / (np.linalg.norm(s) + 1e-8)
    u = np.cross(s, f)
    R = np.stack([s, u, -f], axis=1)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = R
    pose[:3, 3] = eye
    return pose
```

- [ ] **Step 8: Manual smoke run — render 5 AMASS sequences end-to-end**

```bash
python scripts_phaseA/precompute_rendered_amass.py \
    --amass-root /cpfs/user/yaoyifei/datasets/AMASS_FULL \
    --out-dir /tmp/amass_render_smoke \
    --num-views 2 --max-files 5 --dr-seed 0
ls /tmp/amass_render_smoke
head -1 /tmp/amass_render_smoke/manifest.jsonl
```

Expected: 10 `.npz` files (5 sequences × 2 views) + `manifest.jsonl` with 10 lines. Inspect one row; the `npz` path should load with `np.load`.

- [ ] **Step 9: Commit the real renderer wiring**

```bash
git add scripts_phaseA/precompute_rendered_amass.py
git commit -m "feat(vjepa_d4): wire PoseRenderer/BodyModel into _render_sequence_to_frames"
```

---

## Task 7: Pre-encode V-JEPA tokens + D4 `z_t` from rendered cache

**Files:**
- Create: `scripts_phaseA/precompute_vjepa_tokens.py`
- Create: `scripts_phaseA/precompute_d4_z.py`
- Test: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_precompute_features.py`

For Phase 1 scale we cache V-JEPA tokens + D4 latents to disk so training is I/O-bound, not compute-bound. For Phase 0 smoke we run V-JEPA + D4 on-the-fly. This task implements both scripts; the smoke trainer (Task 16) does NOT depend on the caches existing.

- [ ] **Step 1: Write failing test for the V-JEPA pre-encode script (using mock encoder)**

```python
# GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_precompute_features.py
"""Tests for V-JEPA + D4 pre-encode scripts (using mock encoder, fake D4)."""
import json
import os

import numpy as np
import pytest


def _make_fake_clip_dataset(tmp_path):
    out_dir = tmp_path / "clips"
    out_dir.mkdir()
    rows = []
    for i in range(3):
        video = np.random.RandomState(i).randint(0, 255, size=(90, 256, 256, 3), dtype=np.uint8)
        pose = np.random.RandomState(i + 100).randn(60, 66).astype(np.float32)
        beta = np.random.RandomState(i + 200).randn(16).astype(np.float32)
        npz = out_dir / f"c{i}.npz"
        np.savez(npz, video=video, pose=pose, beta=beta, fps_video=30.0, fps_pose=20.0)
        rows.append({"npz": str(npz), "view": 0, "src_amass": ""})
    manifest = tmp_path / "manifest.jsonl"
    with manifest.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return str(manifest)


def test_vjepa_pre_encode_writes_token_files(tmp_path, monkeypatch):
    from scripts_phaseA import precompute_vjepa_tokens as pvt
    manifest = _make_fake_clip_dataset(tmp_path)
    out_token_dir = tmp_path / "tokens"
    # Use the mock encoder to keep the test fast and weight-free.
    monkeypatch.setenv("VJEPA_USE_MOCK", "1")
    pvt.main(["--manifest", manifest, "--out-dir", str(out_token_dir), "--batch", "2"])
    files = sorted(os.listdir(out_token_dir))
    assert any(f.endswith(".pt") for f in files)
    import torch
    t = torch.load(out_token_dir / files[0])
    assert t.ndim == 2 or (t.ndim == 3 and t.shape[0] == 1), t.shape  # (N, D) or (1, N, D)
```

- [ ] **Step 2: Run test and confirm failure**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_precompute_features.py -xvs
```

Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement the V-JEPA pre-encoder**

```python
# scripts_phaseA/precompute_vjepa_tokens.py
"""Pre-encode rendered MP4/.npz windows through V-JEPA to .pt token files.

Token files are saved as fp16 (B=1, N, D) tensors keyed by clip_id (basename
without extension). When VJEPA_USE_MOCK=1, the mock encoder is used (intended
for unit tests; do not use for real training).
"""
from __future__ import annotations

import argparse
import json
import os
from typing import List, Optional

import torch
from torch.utils.data import DataLoader

from GBC.utils.data_preparation.rendered_amass_pairs import RenderedAMASSWindowDataset


def _load_encoder():
    use_mock = os.environ.get("VJEPA_USE_MOCK", "0") == "1"
    if use_mock:
        from GBC.utils.data_preparation.vjepa_encoder import VJEPAMockEncoder
        return VJEPAMockEncoder(seed=0).eval()
    from GBC.utils.data_preparation.vjepa_encoder import VJEPA2RealEncoder
    for local in [
        "/cpfs/user/yaoyifei/checkpoints/vjepa-2.1-vitl",
        "/cpfs/user/yaoyifei/checkpoints/vjepa2_vitl_fpc16_256",
    ]:
        if os.path.isdir(local):
            return VJEPA2RealEncoder.from_local(local).eval()
    return VJEPA2RealEncoder.from_hf().eval()


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--video-resolution", type=int, default=256)
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    ds = RenderedAMASSWindowDataset(
        manifest_path=args.manifest,
        video_resolution=args.video_resolution,
    )
    dl = DataLoader(ds, batch_size=args.batch, num_workers=args.num_workers,
                    shuffle=False, pin_memory=True,
                    collate_fn=_collate_video_only)

    enc = _load_encoder()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc.to(device)

    with torch.no_grad():
        for batch in dl:
            video = batch["video"].to(device, non_blocking=True)
            tokens = enc(video).detach().to(torch.float16).cpu()
            for j, clip_id in enumerate(batch["clip_id"]):
                base = os.path.basename(clip_id).replace(".npz", "")
                torch.save(tokens[j], os.path.join(args.out_dir, f"{base}.pt"))


def _collate_video_only(items):
    import torch
    return {
        "video": torch.stack([x["video"] for x in items], dim=0),
        "clip_id": [x["clip_id"] for x in items],
    }


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Implement the D4 z_t pre-encoder skeleton**

```python
# scripts_phaseA/precompute_d4_z.py
"""Pre-encode AMASS pose windows through the frozen D4 encoder -> .pt z_t files.

Mirrors precompute_vjepa_tokens.py; reads the same manifest and writes one
z_t file per clip.
"""
from __future__ import annotations

import argparse
import os
from typing import List, Optional

import torch
from torch.utils.data import DataLoader

from GBC.utils.data_preparation.rendered_amass_pairs import RenderedAMASSWindowDataset


D4_DEFAULT_CKPT = (
    "/cpfs/user/yaoyifei/gbc_runs/phaseA_20260601_b_corrected_dlc/"
    "D4_rot_plane/models/02_02_36_latent_best_epoch_4_step_24088.pt"
)


def _build_d4_encoder(ckpt_path: str):
    """Reconstruct the D4 encoder and load weights.

    Constructor args are NOT in the .pt — they live in the run-dir's run_config.json
    sidecar. Layout: <run_dir>/models/<epoch>.pt + <run_dir>/run_config.json.
    A reference copy is at /cpfs/user/yaoyifei/codespace/gbc/gbc_runs/_d4_config/.
    """
    import json
    from GBC.utils.data_preparation.graph_retarget_latent import UnifiedLatentRetargeter

    run_dir = os.path.dirname(os.path.dirname(ckpt_path))     # strip /models/<file>.pt
    cfg_path = os.path.join(run_dir, "run_config.json")
    if not os.path.exists(cfg_path):
        # Fall back to the in-repo reference copy.
        cfg_path = "/cpfs/user/yaoyifei/codespace/gbc/gbc_runs/_d4_config/run_config.json"
    with open(cfg_path) as f:
        run_cfg = json.load(f)
    args = run_cfg["args"]

    # The list below is the subset of run_config args that UnifiedLatentRetargeter
    # actually consumes. See graph_retarget_latent.py UnifiedLatentRetargeter.__init__.
    ctor_keys = [
        "d_model", "z_dim", "slot_z", "slot_latent_dim",
        "graph_layers", "temporal_layers", "num_heads",
        "frame_embedding_dim", "frame_joint_embedding_dim",
        "frame_num_heads", "frame_num_layers",
        "residual_hidden_dim", "dropout", "residual_scale",
        "latent_architecture", "decoder_graph_layers", "decoder_temporal_layers",
        "decoder_context", "decoder_root_slot_into_arms",
        "frame_chunk_size", "temporal_module", "temporal_kernel",
        "temporal_dilations",
    ]
    ctor = {k: args[k] for k in ctor_keys if k in args}
    if isinstance(ctor.get("temporal_dilations"), str):
        ctor["temporal_dilations"] = tuple(int(x) for x in ctor["temporal_dilations"].split(","))

    model = UnifiedLatentRetargeter(**ctor)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = state.get("model_state_dict", state.get("model", state))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"[D4 ckpt] missing keys (head wiring): {len(missing)}")
    if unexpected:
        print(f"[D4 ckpt] unexpected keys (frame path + extras): {len(unexpected)}")
    model.eval()
    return model


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--ckpt", default=D4_DEFAULT_CKPT)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    ds = RenderedAMASSWindowDataset(manifest_path=args.manifest)
    dl = DataLoader(ds, batch_size=args.batch, num_workers=args.num_workers,
                    shuffle=False, collate_fn=_collate_pose_only)

    enc = _build_d4_encoder(args.ckpt)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc.to(device)

    with torch.no_grad():
        for batch in dl:
            pose = batch["pose"].to(device)
            beta = batch["beta"].to(device)
            z = enc.encode_latent(pose_aa=pose, root_features=None, beta=beta)
            if isinstance(z, tuple):
                z = z[0]
            z = z.detach().to(torch.float16).cpu()
            for j, clip_id in enumerate(batch["clip_id"]):
                base = os.path.basename(clip_id).replace(".npz", "")
                torch.save(z[j], os.path.join(args.out_dir, f"{base}.pt"))


def _collate_pose_only(items):
    import torch
    return {
        "pose": torch.stack([x["pose"] for x in items], dim=0),
        "beta": torch.stack([x["beta"] for x in items], dim=0),
        "clip_id": [x["clip_id"] for x in items],
    }


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run tests to verify the V-JEPA precompute path**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_precompute_features.py -xvs
```

Expected: PASS (uses mock encoder).

- [ ] **Step 6: Commit**

```bash
git add scripts_phaseA/precompute_vjepa_tokens.py scripts_phaseA/precompute_d4_z.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_precompute_features.py
git commit -m "feat(vjepa_d4): precompute_vjepa_tokens + precompute_d4_z scripts"
```

---

## Task 8: `VJEPAToD4Head` — per-slot per-frame attentive probe

**Files:**
- Modify: `GBC/GBC/utils/data_preparation/vjepa_d4_head.py`
- Test: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_head.py`

The head consumes V-JEPA tokens `(B, N, D_v)` and produces `ẑ ∈ (B, T, 7, 48)` for T=60 frames. Architecture: 7 learnable slot queries × T temporal positions (sinusoidal time embedding), 4 cross-attention blocks with self-attention between them, output projector to 48-d per slot. Total params ≈ 3 M with `d_h=384`, 8 heads.

- [ ] **Step 1: Write failing tests for the head**

```python
# GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_head.py
"""Tests for VJEPAToD4Head."""
import torch
import pytest


def test_head_output_shape():
    from GBC.utils.data_preparation.vjepa_d4_head import VJEPAToD4Head, D4_NUM_SLOTS, D4_SLOT_DIM

    head = VJEPAToD4Head(token_dim=1024, num_tokens=1568, num_frames=60,
                         num_slots=D4_NUM_SLOTS, slot_dim=D4_SLOT_DIM,
                         d_h=128, num_heads=4, num_blocks=2).eval()
    x = torch.zeros(2, 1568, 1024)
    z = head(x)
    assert z.shape == (2, 60, D4_NUM_SLOTS, D4_SLOT_DIM), z.shape


def test_head_flat_output_shape():
    from GBC.utils.data_preparation.vjepa_d4_head import VJEPAToD4Head, D4_FLAT_DIM
    head = VJEPAToD4Head(token_dim=1024, num_tokens=1568, num_frames=60,
                         d_h=64, num_heads=4, num_blocks=1).eval()
    x = torch.zeros(1, 1568, 1024)
    z_flat = head.predict_flat(x)
    assert z_flat.shape == (1, 60, D4_FLAT_DIM), z_flat.shape


def test_head_grad_flow():
    from GBC.utils.data_preparation.vjepa_d4_head import VJEPAToD4Head
    head = VJEPAToD4Head(token_dim=64, num_tokens=32, num_frames=4,
                         d_h=32, num_heads=2, num_blocks=1)
    x = torch.randn(2, 32, 64, requires_grad=True)
    z = head(x)
    z.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_head_param_count_within_budget():
    from GBC.utils.data_preparation.vjepa_d4_head import VJEPAToD4Head
    head = VJEPAToD4Head(token_dim=1024, num_tokens=1568, num_frames=60,
                         d_h=384, num_heads=8, num_blocks=4)
    n_params = sum(p.numel() for p in head.parameters() if p.requires_grad)
    assert n_params < 8_000_000, f"Head too large: {n_params:,} > 8M"
    assert n_params > 500_000, f"Head suspiciously small: {n_params:,}"
```

- [ ] **Step 2: Run tests and confirm failure**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_head.py -xvs
```

Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement the head**

```python
# GBC/GBC/utils/data_preparation/vjepa_d4_head.py
"""V-JEPA -> D4 alignment head: per-slot per-frame attentive probe."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# Match D4 contract (gbc_runs/_d4_config/run_config.json):
# slot_z=48 -> per-slot latent dim; z_dim_derived=336 -> total = 7 slots * 48.
D4_NUM_SLOTS: int = 7
D4_SLOT_DIM: int = 48
D4_FLAT_DIM: int = D4_NUM_SLOTS * D4_SLOT_DIM   # 336


def _sinusoidal_time_embed(num_frames: int, dim: int) -> torch.Tensor:
    """Standard sin-cos position embedding of shape (1, num_frames, dim)."""
    pe = torch.zeros(num_frames, dim)
    position = torch.arange(num_frames, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * -(math.log(10000.0) / dim)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)


class _CrossAttnBlock(nn.Module):
    def __init__(self, d_h: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.ln_q = nn.LayerNorm(d_h)
        self.ln_kv = nn.LayerNorm(d_h)
        self.cross_attn = nn.MultiheadAttention(d_h, num_heads, dropout=dropout, batch_first=True)
        self.ln_self = nn.LayerNorm(d_h)
        self.self_attn = nn.MultiheadAttention(d_h, num_heads, dropout=dropout, batch_first=True)
        self.ln_mlp = nn.LayerNorm(d_h)
        self.mlp = nn.Sequential(nn.Linear(d_h, 4 * d_h), nn.GELU(), nn.Linear(4 * d_h, d_h))

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        # Cross-attention: queries attend to V-JEPA tokens.
        attn_out, _ = self.cross_attn(self.ln_q(q), self.ln_kv(kv), self.ln_kv(kv))
        q = q + attn_out
        # Self-attention among queries (lets slots / time-steps share info).
        s_out, _ = self.self_attn(self.ln_self(q), self.ln_self(q), self.ln_self(q))
        q = q + s_out
        # MLP.
        q = q + self.mlp(self.ln_mlp(q))
        return q


class VJEPAToD4Head(nn.Module):
    """V-JEPA token field -> per-frame, per-slot D4 latent ẑ_t.

    Input:  (B, N, D_v)  V-JEPA tokens (N=1568 for ViT-L/16 at 224, or model-dependent).
    Output: (B, T, S, D_s) per-slot per-frame latent (S=7, D_s=48 for D4).
    Use .predict_flat(x) -> (B, T, S*D_s) when feeding D4-decoder-shaped tensors.
    """

    def __init__(
        self,
        token_dim: int,
        num_tokens: int,
        num_frames: int = 60,
        num_slots: int = D4_NUM_SLOTS,
        slot_dim: int = D4_SLOT_DIM,
        d_h: int = 384,
        num_heads: int = 8,
        num_blocks: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.num_tokens = int(num_tokens)
        self.num_frames = int(num_frames)
        self.num_slots = int(num_slots)
        self.slot_dim = int(slot_dim)
        self.d_h = int(d_h)

        # Project V-JEPA tokens to head's working dim.
        self.kv_proj = nn.Linear(token_dim, d_h)

        # Learnable slot embeddings + sinusoidal time embeddings (added to queries).
        self.slot_embed = nn.Parameter(torch.randn(1, 1, num_slots, d_h) * 0.02)
        self.register_buffer(
            "time_embed",
            _sinusoidal_time_embed(num_frames, d_h).reshape(1, num_frames, 1, d_h),
            persistent=False,
        )

        self.blocks = nn.ModuleList(
            [_CrossAttnBlock(d_h, num_heads, dropout=dropout) for _ in range(num_blocks)]
        )

        # Per-slot output projection.
        self.out = nn.Linear(d_h, slot_dim)
        nn.init.xavier_uniform_(self.kv_proj.weight); nn.init.zeros_(self.kv_proj.bias)
        nn.init.xavier_uniform_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, vjepa_tokens: torch.Tensor) -> torch.Tensor:
        if vjepa_tokens.ndim != 3:
            raise ValueError(f"vjepa_tokens must be (B, N, D); got {tuple(vjepa_tokens.shape)}")
        B = vjepa_tokens.shape[0]
        kv = self.kv_proj(vjepa_tokens)                                # (B, N, d_h)
        q = (self.slot_embed.expand(B, self.num_frames, -1, -1)
             + self.time_embed.expand(B, -1, self.num_slots, -1))      # (B, T, S, d_h)
        q = q.reshape(B, self.num_frames * self.num_slots, self.d_h)
        for blk in self.blocks:
            q = blk(q, kv)
        q = q.reshape(B, self.num_frames, self.num_slots, self.d_h)
        z = self.out(q)                                                # (B, T, S, slot_dim)
        return z

    def predict_flat(self, vjepa_tokens: torch.Tensor) -> torch.Tensor:
        z = self.forward(vjepa_tokens)
        B, T, S, D_s = z.shape
        return z.reshape(B, T, S * D_s)
```

- [ ] **Step 4: Run tests to verify**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_head.py -xvs
```

Expected: 4 PASS.

- [ ] **Step 5: Commit**

```bash
git add GBC/GBC/utils/data_preparation/vjepa_d4_head.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_head.py
git commit -m "feat(vjepa_d4): VJEPAToD4Head per-slot per-frame attentive probe (S=7, D=48)"
```

---

## Task 9: Regression loss (L1 + z_smooth + z_l2) — Phase 0 supervision

**Files:**
- Modify: `GBC/GBC/utils/data_preparation/vjepa_d4_losses.py`
- Test: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py`

These mirror D4's own regularizers (`run_config.json`: `z_l2_weight=1e-4`, `z_smooth_weight=0.1`). The regression loss is L1 between predicted and D4-target `z_t`.

- [ ] **Step 1: Write failing tests**

```python
# GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py
"""Tests for V-JEPA -> D4 loss heads."""
import torch
import pytest


def test_regression_loss_zero_when_identical():
    from GBC.utils.data_preparation.vjepa_d4_losses import regression_loss
    z = torch.randn(2, 60, 7, 48)
    out = regression_loss(z, z)
    assert torch.allclose(out["l1"], torch.tensor(0.0), atol=1e-6), out


def test_z_smooth_loss_zero_when_constant_in_time():
    from GBC.utils.data_preparation.vjepa_d4_losses import z_smooth_loss
    z = torch.randn(2, 1, 7, 48).expand(2, 60, 7, 48)
    out = z_smooth_loss(z)
    assert torch.allclose(out, torch.tensor(0.0), atol=1e-6), out


def test_z_l2_loss_matches_mean_square():
    from GBC.utils.data_preparation.vjepa_d4_losses import z_l2_loss
    z = torch.ones(1, 60, 7, 48) * 2.0
    expected = torch.tensor(4.0)
    assert torch.allclose(z_l2_loss(z), expected, atol=1e-6)
```

- [ ] **Step 2: Run tests and confirm failure**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py -xvs
```

Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement the losses**

```python
# GBC/GBC/utils/data_preparation/vjepa_d4_losses.py
"""V-JEPA -> D4 alignment losses (regression + SSL aux).

Phase 0 (Task 9): regression_loss, z_smooth_loss, z_l2_loss.
Phase 1 (Tasks 11, 12, 13): motion_jepa_loss, contrastive_temporal_loss,
cross_view_consistency_loss. We define stubs here so trainer code (Task 10)
can import them without later cascading edits; the SSL implementations are
filled in by Tasks 11-13.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Phase 0: regression-only losses (this task)
# ---------------------------------------------------------------------------

def regression_loss(z_pred: torch.Tensor, z_target: torch.Tensor) -> Dict[str, torch.Tensor]:
    """L1 between predicted and target z_t, broken out per-slot for monitoring."""
    if z_pred.shape != z_target.shape:
        raise ValueError(f"shape mismatch: {z_pred.shape} vs {z_target.shape}")
    l1 = F.l1_loss(z_pred, z_target)
    with torch.no_grad():
        per_slot = (z_pred - z_target).abs().mean(dim=(0, 1, 3))     # (S,)
    return {"l1": l1, "per_slot_l1": per_slot}


def z_smooth_loss(z_pred: torch.Tensor) -> torch.Tensor:
    """Mean squared difference between adjacent frames."""
    if z_pred.shape[1] < 2:
        return z_pred.new_zeros(())
    diff = z_pred[:, 1:] - z_pred[:, :-1]
    return diff.pow(2).mean()


def z_l2_loss(z_pred: torch.Tensor) -> torch.Tensor:
    """Mean squared magnitude of the prediction (analog to D4's z_l2 prior)."""
    return z_pred.pow(2).mean()


# ---------------------------------------------------------------------------
# Phase 1 placeholders — implemented by Tasks 11-13.
# ---------------------------------------------------------------------------

def motion_jepa_loss(*args, **kwargs):
    raise NotImplementedError("Implemented in Task 11")


def contrastive_temporal_loss(*args, **kwargs):
    raise NotImplementedError("Implemented in Task 12")


def cross_view_consistency_loss(*args, **kwargs):
    raise NotImplementedError("Implemented in Task 13")
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py -xvs
```

Expected: 3 PASS.

- [ ] **Step 5: Commit**

```bash
git add GBC/GBC/utils/data_preparation/vjepa_d4_losses.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py
git commit -m "feat(vjepa_d4): regression / z_smooth / z_l2 losses (Phase 0 supervision)"
```

---

## Task 10: Trainer skeleton — Phase 0 smoke (mock V-JEPA, regression only)

**Files:**
- Create: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_vjepa_d4_align.py`
- Test: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_train_vjepa_d4_align_smoke.py`

This builds the training loop that consumes `RenderedAMASSWindowDataset`, runs a frozen V-JEPA, computes `ẑ_t` from the head, and supervises against frozen D4. Mirrors `train_graph_latent.py`'s argparse / device / checkpoint / W&B / tqdm patterns.

The smoke test runs on 10 fake clips with `VJEPA_USE_MOCK=1` and a stubbed D4 encoder so it can complete in seconds without weights/GPU. We verify the loop converges loss on synthetic targets.

- [ ] **Step 1: Write failing smoke test**

```python
# GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_train_vjepa_d4_align_smoke.py
"""End-to-end 1-epoch smoke test of train_vjepa_d4_align with mock V-JEPA."""
import json
import os
import sys

import numpy as np
import pytest


def _make_tiny_clip_dataset(tmp_path, n: int = 10):
    out_dir = tmp_path / "clips"
    out_dir.mkdir()
    rows = []
    for i in range(n):
        video = np.random.RandomState(i).randint(0, 255, size=(90, 256, 256, 3), dtype=np.uint8)
        pose = np.random.RandomState(i + 100).randn(60, 66).astype(np.float32) * 0.1
        beta = np.zeros(16, dtype=np.float32)
        npz = out_dir / f"c{i}.npz"
        np.savez(npz, video=video, pose=pose, beta=beta, fps_video=30.0, fps_pose=20.0)
        rows.append({"npz": str(npz), "view": 0, "src_amass": ""})
    manifest = tmp_path / "manifest.jsonl"
    with manifest.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return str(manifest)


def test_smoke_train_one_epoch_completes(tmp_path, monkeypatch):
    from GBC_MUJICA.data_preparation.gbc_retargeting import train_vjepa_d4_align as trn
    manifest = _make_tiny_clip_dataset(tmp_path, n=10)
    out_dir = tmp_path / "out"
    monkeypatch.setenv("VJEPA_USE_MOCK", "1")
    monkeypatch.setenv("D4_USE_MOCK", "1")
    argv = [
        "--manifest", manifest, "--out-dir", str(out_dir),
        "--epochs", "1", "--batch-size", "2", "--num-workers", "0",
        "--head-d-h", "32", "--head-num-heads", "2", "--head-num-blocks", "1",
        "--device", "cpu",
    ]
    trn.main(argv)
    assert (out_dir / "summary.json").exists()
    s = json.loads((out_dir / "summary.json").read_text())
    assert s["epochs"] >= 1
    assert "final_metrics" in s
```

- [ ] **Step 2: Run smoke test to confirm failure**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_train_vjepa_d4_align_smoke.py -xvs
```

Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement the trainer**

```python
# GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_vjepa_d4_align.py
"""V-JEPA -> D4 alignment head trainer.

Phase 0: regression-only (this task). SSL aux losses are wired in Tasks 11-13.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from GBC.utils.data_preparation.rendered_amass_pairs import RenderedAMASSWindowDataset
from GBC.utils.data_preparation.vjepa_d4_head import VJEPAToD4Head, D4_NUM_SLOTS, D4_SLOT_DIM
from GBC.utils.data_preparation.vjepa_d4_losses import (
    regression_loss, z_smooth_loss, z_l2_loss,
)


D4_DEFAULT_CKPT = (
    "/cpfs/user/yaoyifei/gbc_runs/phaseA_20260601_b_corrected_dlc/"
    "D4_rot_plane/models/02_02_36_latent_best_epoch_4_step_24088.pt"
)


def _build_vjepa_encoder(token_dim_hint: int = 1024, num_tokens_hint: int = 1568):
    if os.environ.get("VJEPA_USE_MOCK", "0") == "1":
        from GBC.utils.data_preparation.vjepa_encoder import VJEPAMockEncoder
        return VJEPAMockEncoder(seed=0, token_dim=token_dim_hint, num_tokens=num_tokens_hint).eval()
    from GBC.utils.data_preparation.vjepa_encoder import VJEPA2RealEncoder
    for local in [
        "/cpfs/user/yaoyifei/checkpoints/vjepa-2.1-vitl",
        "/cpfs/user/yaoyifei/checkpoints/vjepa2_vitl_fpc16_256",
    ]:
        if os.path.isdir(local):
            return VJEPA2RealEncoder.from_local(local).eval()
    return VJEPA2RealEncoder.from_hf().eval()


def _build_d4_encoder(ckpt_path: str):
    """Frozen D4 encoder for supervision. In test mode (D4_USE_MOCK=1) we return a
    tiny linear stub that maps (B, T, 66) -> (B, T, 7, 48) deterministically."""
    if os.environ.get("D4_USE_MOCK", "0") == "1":
        class _MockD4(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(66, D4_NUM_SLOTS * D4_SLOT_DIM)
                for p in self.parameters():
                    p.requires_grad_(False)

            def encode(self, pose_aa, beta=None):
                B, T, _ = pose_aa.shape
                z = self.proj(pose_aa).reshape(B, T, D4_NUM_SLOTS, D4_SLOT_DIM)
                return z

        return _MockD4()

    # Reuse the same loader as the precompute_d4_z script to avoid drift.
    from scripts_phaseA.precompute_d4_z import _build_d4_encoder as _build_full_d4
    model = _build_full_d4(ckpt_path)
    for p in model.parameters():
        p.requires_grad_(False)

    # Wrap so the trainer can call .encode(pose, beta) uniformly with the mock.
    class _D4Frozen(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def encode(self, pose_aa, beta=None):
            z, *_ = self.m.encode_latent(pose_aa=pose_aa, root_features=None, beta=beta)
            B, T, _ = pose_aa.shape
            return z.reshape(B, T, D4_NUM_SLOTS, D4_SLOT_DIM)

    return _D4Frozen(model).eval()


def _collate(items):
    return {
        "video": torch.stack([x["video"] for x in items], dim=0),
        "pose":  torch.stack([x["pose"] for x in items], dim=0),
        "beta":  torch.stack([x["beta"] for x in items], dim=0),
        "clip_id": [x["clip_id"] for x in items],
    }


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--w-l1", type=float, default=1.0)
    p.add_argument("--w-smooth", type=float, default=0.1)
    p.add_argument("--w-l2", type=float, default=1e-4)
    p.add_argument("--head-d-h", type=int, default=384)
    p.add_argument("--head-num-heads", type=int, default=8)
    p.add_argument("--head-num-blocks", type=int, default=4)
    p.add_argument("--d4-ckpt", default=D4_DEFAULT_CKPT)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=20260602)
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)

    ds = RenderedAMASSWindowDataset(manifest_path=args.manifest)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, collate_fn=_collate)

    vjepa = _build_vjepa_encoder().to(device)
    d4 = _build_d4_encoder(args.d4_ckpt).to(device)
    head = VJEPAToD4Head(
        token_dim=vjepa.token_dim, num_tokens=vjepa.num_tokens,
        num_frames=60, num_slots=D4_NUM_SLOTS, slot_dim=D4_SLOT_DIM,
        d_h=args.head_d_h, num_heads=args.head_num_heads,
        num_blocks=args.head_num_blocks,
    ).to(device)

    optim = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * max(1, len(dl)))
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return args.lr * step / warmup_steps
        # cosine to 5% floor
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        import math
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))

    step = 0
    history: List[Dict[str, float]] = []
    for epoch in range(args.epochs):
        head.train()
        running = {"l1": 0.0, "smooth": 0.0, "l2": 0.0, "n": 0}
        for batch in dl:
            video = batch["video"].to(device, non_blocking=True)
            pose  = batch["pose"].to(device, non_blocking=True)
            beta  = batch["beta"].to(device, non_blocking=True)

            with torch.no_grad():
                tokens = vjepa(video)
                z_target = d4.encode(pose, beta=beta)
            z_pred = head(tokens)
            reg = regression_loss(z_pred, z_target)
            ls = z_smooth_loss(z_pred)
            ll = z_l2_loss(z_pred)
            loss = args.w_l1 * reg["l1"] + args.w_smooth * ls + args.w_l2 * ll

            for g in optim.param_groups:
                g["lr"] = lr_at(step)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=10.0)
            optim.step()
            step += 1

            running["l1"] += float(reg["l1"]) * video.shape[0]
            running["smooth"] += float(ls) * video.shape[0]
            running["l2"] += float(ll) * video.shape[0]
            running["n"] += video.shape[0]

        avg = {k: running[k] / max(running["n"], 1) for k in ("l1", "smooth", "l2")}
        avg["epoch"] = epoch
        history.append(avg)
        print(f"epoch {epoch}: l1={avg['l1']:.4f} smooth={avg['smooth']:.5f} l2={avg['l2']:.5f}")

    torch.save({"head_state_dict": head.state_dict(),
                "args": vars(args)},
               os.path.join(args.out_dir, "head_final.pt"))
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump({
            "epochs": args.epochs,
            "steps": step,
            "history": history,
            "final_metrics": history[-1] if history else {},
        }, f, indent=2)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run smoke test to verify**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_train_vjepa_d4_align_smoke.py -xvs
```

Expected: PASS, prints epoch-0 losses.

- [ ] **Step 5: Commit**

```bash
git add GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_vjepa_d4_align.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_train_vjepa_d4_align_smoke.py
git commit -m "feat(vjepa_d4): trainer skeleton with regression-only Phase 0 supervision"
```

---

## Task 11: Motion-JEPA on `ẑ` aux loss

**Files:**
- Modify: `GBC/GBC/utils/data_preparation/vjepa_d4_losses.py` (replace stub)
- Test: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py` (extend)

Mask K random spatiotemporal positions in V-JEPA's input video, predict `ẑ_t` for the masked tubelet positions from V-JEPA's unmasked context, and compare against the head's `ẑ_t` on the fully-visible video. The target stays in `ẑ` space — no extra labels. Acts as a regularizer that forces the head to behave like a JEPA predictor.

For simplicity we implement masking at the *video-frame* level (zero out a random spatial block of pixels in random frames) rather than at the V-JEPA-token level, because the latter requires fork-ing V-JEPA's forward pass.

- [ ] **Step 1: Extend test file with motion-JEPA test**

```python
# Append to: GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py
def test_motion_jepa_loss_zero_when_pred_matches_target():
    from GBC.utils.data_preparation.vjepa_d4_losses import motion_jepa_loss
    z_target = torch.randn(2, 60, 7, 48)
    out = motion_jepa_loss(z_target, z_target, mask=torch.ones(2, 60, dtype=torch.bool))
    assert torch.allclose(out, torch.tensor(0.0), atol=1e-6), out


def test_motion_jepa_loss_respects_mask():
    from GBC.utils.data_preparation.vjepa_d4_losses import motion_jepa_loss
    # When mask is all-False, loss should be zero (nothing supervised).
    z_pred = torch.zeros(1, 60, 7, 48)
    z_target = torch.ones(1, 60, 7, 48)
    out = motion_jepa_loss(z_pred, z_target, mask=torch.zeros(1, 60, dtype=torch.bool))
    assert torch.allclose(out, torch.tensor(0.0), atol=1e-6), out


def test_sample_video_mask_returns_correct_shape():
    from GBC.utils.data_preparation.vjepa_d4_losses import sample_video_mask
    m = sample_video_mask(batch=2, num_frames=16, mask_ratio=0.25, seed=0)
    assert m.shape == (2, 16) and m.dtype == torch.bool
    # ~25% of frames masked on average; allow wide tolerance for small N.
    assert 1 <= m[0].sum().item() <= 15
```

- [ ] **Step 2: Run tests and confirm failure**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py -xvs
```

Expected: 3 PASS (Phase 0 tests still pass), 3 FAIL — Motion-JEPA tests hit `NotImplementedError`.

- [ ] **Step 3: Implement motion_jepa_loss and sample_video_mask**

Replace the `motion_jepa_loss` stub in `vjepa_d4_losses.py` and add `sample_video_mask`:

```python
# Replace the motion_jepa_loss stub in GBC/GBC/utils/data_preparation/vjepa_d4_losses.py
def sample_video_mask(
    batch: int,
    num_frames: int,
    mask_ratio: float = 0.25,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Bernoulli per-frame mask of shape (B, T), bool. True = masked."""
    if seed is not None:
        gen = torch.Generator().manual_seed(int(seed))
        probs = torch.rand(batch, num_frames, generator=gen)
    else:
        probs = torch.rand(batch, num_frames)
    return probs < float(mask_ratio)


def motion_jepa_loss(
    z_pred_masked: torch.Tensor,
    z_pred_full: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """L1 loss over masked frames only.

    z_pred_masked: ẑ produced from a V-JEPA encoding of the masked video.
    z_pred_full:   ẑ produced from a V-JEPA encoding of the unmasked video, detached
                   (acts as the EMA / pseudo-target).
    mask:          (B, T) bool. True => supervise this frame.
    """
    if z_pred_masked.shape != z_pred_full.shape:
        raise ValueError(
            f"shape mismatch: {z_pred_masked.shape} vs {z_pred_full.shape}"
        )
    if mask.shape != z_pred_masked.shape[:2]:
        raise ValueError(
            f"mask shape mismatch: {mask.shape} vs {z_pred_masked.shape[:2]}"
        )
    if mask.sum() == 0:
        return z_pred_masked.new_zeros(())
    target = z_pred_full.detach()
    diff = (z_pred_masked - target).abs()
    # Broadcast mask over (S, D) dims and average over selected positions.
    m = mask[..., None, None].to(diff.dtype)
    return (diff * m).sum() / (m.sum() * z_pred_masked.shape[-1] * z_pred_masked.shape[-2] + 1e-6)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py -xvs
```

Expected: all 6 PASS.

- [ ] **Step 5: Wire Motion-JEPA into the trainer behind a flag**

Open `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_vjepa_d4_align.py` and add:

```python
# Add to argparse in main():
p.add_argument("--w-motion-jepa", type=float, default=0.0,
               help="Motion-JEPA on ẑ_t aux loss weight (Task 11)")
p.add_argument("--motion-jepa-mask-ratio", type=float, default=0.25)
```

And inside the per-batch training step, after computing `z_pred = head(tokens)`:

```python
# Insert between `z_pred = head(tokens)` and the regression loss computation.
mj_loss = z_pred.new_zeros(())
if args.w_motion_jepa > 0.0:
    from GBC.utils.data_preparation.vjepa_d4_losses import (
        motion_jepa_loss, sample_video_mask,
    )
    frame_mask = sample_video_mask(
        batch=video.shape[0], num_frames=video.shape[2],
        mask_ratio=args.motion_jepa_mask_ratio,
        seed=int((args.seed + step) & 0xFFFFFFFF),
    ).to(device)
    masked_video = video.clone()
    # Zero masked frames (a black-frame proxy for token-level masking).
    masked_video[:, :, frame_mask.any(dim=0)] = 0.0
    with torch.no_grad():
        tokens_masked = vjepa(masked_video)
    z_pred_masked = head(tokens_masked)
    # Map per-V-JEPA-frame mask to per-D4-frame mask (T_v=16 frames -> T_p=60 frames).
    pose_mask = frame_mask.repeat_interleave(60 // video.shape[2], dim=1)
    if pose_mask.shape[1] < 60:
        pose_mask = torch.nn.functional.pad(pose_mask, (0, 60 - pose_mask.shape[1]),
                                             value=False)
    pose_mask = pose_mask[:, :60]
    mj_loss = motion_jepa_loss(z_pred_masked, z_pred, mask=pose_mask)
```

And include `mj_loss` in the total: `loss = args.w_l1 * reg["l1"] + args.w_smooth * ls + args.w_l2 * ll + args.w_motion_jepa * mj_loss`.

- [ ] **Step 6: Re-run smoke test with motion-JEPA enabled**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_train_vjepa_d4_align_smoke.py -xvs
# and one explicit invocation with the flag (manual)
VJEPA_USE_MOCK=1 D4_USE_MOCK=1 python -c "
from GBC_MUJICA.data_preparation.gbc_retargeting import train_vjepa_d4_align as t
import tempfile, json, os, numpy as np
d = tempfile.mkdtemp()
mp = os.path.join(d, 'm.jsonl')
clip = os.path.join(d, 'c.npz')
np.savez(clip, video=np.zeros((90,256,256,3), dtype=np.uint8),
         pose=np.zeros((60,66), dtype=np.float32), beta=np.zeros(16, dtype=np.float32),
         fps_video=30.0, fps_pose=20.0)
with open(mp, 'w') as f:
    f.write(json.dumps({'npz': clip, 'view': 0, 'src_amass': ''}) + '\n')
t.main(['--manifest', mp, '--out-dir', d+'/out', '--epochs', '1',
        '--batch-size', '1', '--num-workers', '0', '--device', 'cpu',
        '--w-motion-jepa', '1.0', '--head-d-h', '16', '--head-num-heads', '2',
        '--head-num-blocks', '1'])
print('OK')
"
```

Expected: smoke test PASS and the manual invocation prints `OK`.

- [ ] **Step 7: Commit**

```bash
git add GBC/GBC/utils/data_preparation/vjepa_d4_losses.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_vjepa_d4_align.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py
git commit -m "feat(vjepa_d4): Motion-JEPA on ẑ aux loss + trainer flag"
```

---

## Task 12: Contrastive temporal proximity aux

**Files:**
- Modify: `GBC/GBC/utils/data_preparation/vjepa_d4_losses.py` (replace stub)
- Test: extend `test_vjepa_d4_losses.py`
- Modify: trainer (add flag)

Symmetric InfoNCE over clip-pooled `ẑ`. Positive pairs: two adjacent windows from the same AMASS sequence. Negatives: clips from other AMASS sequences in the batch. The dataset must surface the source sequence id so we can sample positives.

We pool `ẑ_t ∈ (B, T, S, D_s)` via attentive pooling to a (B, D_pool) vector, then apply standard InfoNCE.

- [ ] **Step 1: Extend tests for contrastive_temporal_loss**

```python
# Append to: GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py
def test_contrastive_temporal_loss_identity_pairs_low():
    from GBC.utils.data_preparation.vjepa_d4_losses import contrastive_temporal_loss
    z_a = torch.randn(4, 60, 7, 48)
    z_b = z_a.clone()
    loss_match = contrastive_temporal_loss(z_a, z_b, temperature=0.1)
    z_b_shuf = z_a[torch.tensor([1, 0, 3, 2])]
    loss_mismatch = contrastive_temporal_loss(z_a, z_b_shuf, temperature=0.1)
    assert loss_match < loss_mismatch, (loss_match.item(), loss_mismatch.item())


def test_contrastive_temporal_loss_finite_and_positive():
    from GBC.utils.data_preparation.vjepa_d4_losses import contrastive_temporal_loss
    z_a = torch.randn(8, 60, 7, 48)
    z_b = torch.randn(8, 60, 7, 48)
    out = contrastive_temporal_loss(z_a, z_b)
    assert torch.isfinite(out)
    assert out.item() >= 0.0
```

- [ ] **Step 2: Run tests to confirm failure**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py -xvs
```

Expected: previous 6 PASS, 2 FAIL — `NotImplementedError`.

- [ ] **Step 3: Implement the loss**

Replace the `contrastive_temporal_loss` stub in `vjepa_d4_losses.py`:

```python
# Replace contrastive_temporal_loss in GBC/GBC/utils/data_preparation/vjepa_d4_losses.py
def _pool_clip_latent(z: torch.Tensor) -> torch.Tensor:
    """Pool (B, T, S, D_s) -> (B, S*D_s) via simple mean-pool over T."""
    B, T, S, D_s = z.shape
    return z.mean(dim=1).reshape(B, S * D_s)


def contrastive_temporal_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Symmetric InfoNCE between two clip-pooled ẑ representations.

    z_a, z_b: (B, T, S, D_s). The b-th row of z_a and z_b are positive partners.
    """
    if z_a.shape != z_b.shape:
        raise ValueError(f"shape mismatch: {z_a.shape} vs {z_b.shape}")
    if z_a.shape[0] < 2:
        return z_a.new_zeros(())
    a = F.normalize(_pool_clip_latent(z_a), dim=-1)        # (B, D)
    b = F.normalize(_pool_clip_latent(z_b), dim=-1)        # (B, D)
    logits_ab = a @ b.t() / temperature                    # (B, B)
    logits_ba = b @ a.t() / temperature
    target = torch.arange(a.shape[0], device=a.device)
    return 0.5 * (F.cross_entropy(logits_ab, target) + F.cross_entropy(logits_ba, target))
```

- [ ] **Step 4: Run tests to verify**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py -xvs
```

Expected: 8 PASS.

- [ ] **Step 5: Trainer flag + positive-pair sampling**

For Phase 0 we keep contrastive disabled (manifest currently does not group clips by source AMASS sequence). For Phase 1, the manifest carries `src_amass`; the trainer can build positive pairs by sampling two views of the same source. Add to `train_vjepa_d4_align.py`:

```python
# Add to argparse in main():
p.add_argument("--w-contrastive", type=float, default=0.0,
               help="Contrastive temporal proximity loss weight (Task 12)")
p.add_argument("--contrastive-temperature", type=float, default=0.1)
```

And inside the per-batch step (after `z_pred = head(tokens)`):

```python
# Insert after z_pred is available and after mj_loss block.
contrast_loss = z_pred.new_zeros(())
if args.w_contrastive > 0.0 and video.shape[0] >= 2:
    # Build a positive partner by re-sampling the same batch but from a different view.
    # For Phase 0 use the trivial self-positive (z_pred vs z_pred); meaningful contrastive
    # signal lands in Phase 1 when the dataset surfaces multi-view groups.
    from GBC.utils.data_preparation.vjepa_d4_losses import contrastive_temporal_loss
    contrast_loss = contrastive_temporal_loss(
        z_pred, z_pred.detach(), temperature=args.contrastive_temperature,
    )
```

And update total loss: `loss = ... + args.w_contrastive * contrast_loss`.

- [ ] **Step 6: Commit**

```bash
git add GBC/GBC/utils/data_preparation/vjepa_d4_losses.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_vjepa_d4_align.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py
git commit -m "feat(vjepa_d4): contrastive temporal proximity loss + trainer flag"
```

---

## Task 13: Cross-view consistency aux

**Files:**
- Modify: `GBC/GBC/utils/data_preparation/vjepa_d4_losses.py` (replace stub)
- Test: extend `test_vjepa_d4_losses.py`
- Modify: trainer (use multi-view group sampling)

When two views of the same AMASS sequence are present in a batch, their `ẑ` should match modulo a learned per-view rotation. Phase 0 uses the simplest variant: enforce `ẑ_a ≈ ẑ_b` directly (yaw-invariance is the next step).

- [ ] **Step 1: Extend tests**

```python
# Append to: GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py
def test_cross_view_loss_zero_when_views_match():
    from GBC.utils.data_preparation.vjepa_d4_losses import cross_view_consistency_loss
    z_a = torch.randn(3, 60, 7, 48)
    z_b = z_a.clone()
    out = cross_view_consistency_loss(z_a, z_b)
    assert torch.allclose(out, torch.tensor(0.0), atol=1e-6), out


def test_cross_view_loss_positive_when_views_differ():
    from GBC.utils.data_preparation.vjepa_d4_losses import cross_view_consistency_loss
    z_a = torch.randn(3, 60, 7, 48)
    z_b = torch.randn(3, 60, 7, 48)
    out = cross_view_consistency_loss(z_a, z_b)
    assert out.item() > 0.0
```

- [ ] **Step 2: Run tests to confirm failure**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py -xvs
```

Expected: previous 8 PASS, 2 FAIL — `NotImplementedError`.

- [ ] **Step 3: Implement the loss**

```python
# Replace cross_view_consistency_loss in GBC/GBC/utils/data_preparation/vjepa_d4_losses.py
def cross_view_consistency_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
) -> torch.Tensor:
    """Symmetric L1 between two ẑ predictions of the same motion from different views.

    Phase 0: direct L1 (assumes views differ only by viewpoint, not by pose).
    Phase 1+: replace with a per-view yaw-equivariant comparison.
    """
    if z_a.shape != z_b.shape:
        raise ValueError(f"shape mismatch: {z_a.shape} vs {z_b.shape}")
    return F.l1_loss(z_a, z_b)
```

- [ ] **Step 4: Add multi-view grouping to the trainer**

In `train_vjepa_d4_align.py`, add a collate function that, when the batch contains two clips with the same `src_amass`, returns them as a "view pair" so the loss can be applied. Add:

```python
# Add to argparse:
p.add_argument("--w-cross-view", type=float, default=0.0,
               help="Cross-view consistency loss weight (Task 13)")
```

And inside the training step (after `z_pred = head(tokens)`):

```python
# Insert near the other aux losses.
cv_loss = z_pred.new_zeros(())
if args.w_cross_view > 0.0:
    from GBC.utils.data_preparation.vjepa_d4_losses import cross_view_consistency_loss
    src = batch["clip_id"]
    # Build pair indices: same basename ignoring "_viewNN" suffix.
    bases = [s.rsplit("_view", 1)[0] for s in src]
    pairs: list[tuple[int, int]] = []
    seen: dict[str, int] = {}
    for i, b in enumerate(bases):
        if b in seen:
            pairs.append((seen[b], i))
        else:
            seen[b] = i
    if pairs:
        idx_a = torch.tensor([p[0] for p in pairs], device=device)
        idx_b = torch.tensor([p[1] for p in pairs], device=device)
        cv_loss = cross_view_consistency_loss(z_pred[idx_a], z_pred[idx_b])
```

And update total loss: `loss = ... + args.w_cross_view * cv_loss`.

- [ ] **Step 5: Run tests + smoke test to verify**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py -xvs
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_train_vjepa_d4_align_smoke.py -xvs
```

Expected: all PASS.

- [ ] **Step 6: Commit**

```bash
git add GBC/GBC/utils/data_preparation/vjepa_d4_losses.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_vjepa_d4_align.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_losses.py
git commit -m "feat(vjepa_d4): cross-view consistency loss + multi-view grouping in trainer"
```

---

## Task 14: Manifold-distance metric (label-free evaluation)

**Files:**
- Modify: `GBC/GBC/utils/data_preparation/vjepa_d4_metrics.py`
- Test: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_metrics.py`

Implements `manifold_distance(ẑ_t)` = `(ẑ_t − μ) / σ` aggregated to a per-slot z-score, with `(μ, σ)` precomputed from D4 on the AMASS training distribution. We supply a function `compute_manifold_stats(d4_encoder, dataset)` that walks the data and saves `{mu, sigma}` to disk; the metric loads from this file.

- [ ] **Step 1: Write failing tests**

```python
# GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_metrics.py
"""Tests for manifold-distance + head_latent_mean_l2_m metrics."""
import torch


def test_manifold_distance_zero_when_at_mean():
    from GBC.utils.data_preparation.vjepa_d4_metrics import manifold_distance
    mu = torch.zeros(7, 48)
    sigma = torch.ones(7, 48)
    z = mu.unsqueeze(0).unsqueeze(0).expand(2, 60, -1, -1).clone()
    d = manifold_distance(z, mu, sigma)
    assert torch.allclose(d["mean"], torch.tensor(0.0), atol=1e-6), d


def test_manifold_distance_scales_with_sigma():
    from GBC.utils.data_preparation.vjepa_d4_metrics import manifold_distance
    mu = torch.zeros(7, 48)
    sigma = torch.full((7, 48), 2.0)
    z = torch.full((1, 1, 7, 48), 4.0)
    d = manifold_distance(z, mu, sigma)
    # |4 - 0| / 2 = 2.0
    assert torch.allclose(d["mean"], torch.tensor(2.0), atol=1e-6), d
```

- [ ] **Step 2: Run tests and confirm failure**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_metrics.py -xvs
```

Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement the metric**

```python
# GBC/GBC/utils/data_preparation/vjepa_d4_metrics.py
"""Manifold-distance + head_latent_mean_l2_m metrics."""
from __future__ import annotations

from typing import Dict

import torch


def manifold_distance(
    z_pred: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Mean absolute z-score of ẑ_t against D4's known mean and std.

    z_pred: (B, T, S, D_s)
    mu, sigma: (S, D_s) — precomputed over an AMASS-encoded D4 distribution.
    Returns: dict with mean (scalar) and per_slot (S,)
    """
    if z_pred.shape[-2:] != mu.shape:
        raise ValueError(f"z shape {z_pred.shape[-2:]} != mu shape {mu.shape}")
    if sigma.shape != mu.shape:
        raise ValueError(f"sigma shape {sigma.shape} != mu shape {mu.shape}")
    diff = (z_pred - mu) / (sigma + 1e-6)
    per_slot = diff.abs().mean(dim=(0, 1, 3))   # (S,)
    return {"mean": diff.abs().mean(), "per_slot": per_slot}


def head_latent_mean_l2_m(
    z_pred_flat: torch.Tensor,
    z_target_flat: torch.Tensor,
) -> torch.Tensor:
    """Direct L2 in meters analog of D4's headline metric.

    Pure latent-space proxy (not joint-space). For a joint-space metric, we'd push
    z through the D4 decoder + FK, which is added in Task 15.
    """
    if z_pred_flat.shape != z_target_flat.shape:
        raise ValueError(f"shape mismatch: {z_pred_flat.shape} vs {z_target_flat.shape}")
    return (z_pred_flat - z_target_flat).pow(2).sum(dim=-1).sqrt().mean()
```

- [ ] **Step 4: Run tests to verify**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_metrics.py -xvs
```

Expected: 2 PASS.

- [ ] **Step 5: Commit**

```bash
git add GBC/GBC/utils/data_preparation/vjepa_d4_metrics.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_metrics.py
git commit -m "feat(vjepa_d4): manifold_distance + head_latent_mean_l2_m metrics"
```

---

## Task 15: Joint-space `head_latent_mean_l2_m` via D4 decoder + FK

**Files:**
- Modify: `GBC/GBC/utils/data_preparation/vjepa_d4_metrics.py`
- Modify: trainer to log it

The joint-space variant pushes both `ẑ` and `z` through the frozen D4 decoder + robot FK, then takes the mean L2 of joint positions. This is the D4-compatible metric we will compare against the 0.082 m baseline.

- [ ] **Step 1: Add a test for the joint-space metric (uses D4 mock)**

```python
# Append to: GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_metrics.py
import pytest


def test_joint_space_metric_uses_decoder_callback():
    from GBC.utils.data_preparation.vjepa_d4_metrics import joint_space_l2_m

    class _StubDecoder:
        def __init__(self):
            self.n_joints = 13
        def __call__(self, z_flat):
            # z_flat: (B, T, 336) -> (B, T, 13, 3) toy mapping.
            B, T, _ = z_flat.shape
            return z_flat.reshape(B, T, 7, 48).mean(dim=-1)[..., None].expand(B, T, 7, 3)

    z_pred = torch.zeros(2, 60, 336)
    z_target = z_pred.clone()
    out = joint_space_l2_m(z_pred, z_target, decoder=_StubDecoder())
    assert torch.allclose(out, torch.tensor(0.0), atol=1e-6)
```

- [ ] **Step 2: Run test and confirm failure**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_metrics.py -xvs
```

Expected: FAIL — `ImportError` on `joint_space_l2_m`.

- [ ] **Step 3: Implement the metric**

Append to `vjepa_d4_metrics.py`:

```python
def joint_space_l2_m(
    z_pred_flat: torch.Tensor,
    z_target_flat: torch.Tensor,
    decoder,
) -> torch.Tensor:
    """Mean L2 between robot joint positions decoded from ẑ_t vs from z_t.

    decoder: a callable that maps (B, T, 336) -> (B, T, J, 3) joint positions
             (frozen D4 decoder + FK in production, stubbed in unit tests).
    """
    if z_pred_flat.shape != z_target_flat.shape:
        raise ValueError(f"shape mismatch: {z_pred_flat.shape} vs {z_target_flat.shape}")
    p = decoder(z_pred_flat)
    t = decoder(z_target_flat)
    return (p - t).pow(2).sum(dim=-1).sqrt().mean()
```

- [ ] **Step 4: Verify test passes**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_metrics.py -xvs
```

Expected: 3 PASS.

- [ ] **Step 5: Wire into trainer's epoch-end eval (optional logging)**

In `train_vjepa_d4_align.py`, at the end of each epoch (after the per-batch loop), add an eval-only pass that logs `head_latent_mean_l2_m`:

```python
# In train_vjepa_d4_align.py main(), after the per-batch loop, before history.append:
with torch.no_grad():
    head.eval()
    val_l2 = 0.0; n = 0
    for batch in dl:  # for Phase 0, eval == train manifold; replace with held-out in Phase 1
        video = batch["video"].to(device)
        pose  = batch["pose"].to(device)
        beta  = batch["beta"].to(device)
        tokens = vjepa(video)
        z_target = d4.encode(pose, beta=beta)
        z_pred = head(tokens)
        from GBC.utils.data_preparation.vjepa_d4_metrics import head_latent_mean_l2_m
        val_l2 += float(head_latent_mean_l2_m(
            z_pred.reshape(z_pred.shape[0], z_pred.shape[1], -1),
            z_target.reshape(z_target.shape[0], z_target.shape[1], -1),
        )) * video.shape[0]
        n += video.shape[0]
    avg["head_latent_mean_l2_m"] = val_l2 / max(1, n)
    head.train()
```

- [ ] **Step 6: Commit**

```bash
git add GBC/GBC/utils/data_preparation/vjepa_d4_metrics.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_vjepa_d4_align.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_d4_metrics.py
git commit -m "feat(vjepa_d4): joint_space_l2_m metric + trainer epoch-end logging"
```

---

## Task 16: Phase 0 smoke training — 100 sequences end-to-end (mock V-JEPA)

**Files:**
- Create: `scripts_phaseA/launch_vjepa_align_smoke.sh`

This launches the end-to-end smoke training on 100 AMASS sequences using the **mock V-JEPA encoder**. The mock won't produce real video understanding, but it lets us verify:
1. The render pipeline produces a usable manifest.
2. The trainer trains end-to-end without errors.
3. All loss heads activate without NaN.
4. The head fits the mock-encoder distribution (regression L1 ↓ over epochs).

This task is what the user will visibly observe as "the head is training." Real-V-JEPA verification waits for Task 17.

- [ ] **Step 1: Write the launcher**

```bash
# scripts_phaseA/launch_vjepa_align_smoke.sh
#!/usr/bin/env bash
set -euxo pipefail

cd /cpfs/user/yaoyifei/codespace/gbc

OUT_DIR=/cpfs/user/yaoyifei/gbc_runs/vjepa_d4_align/smoke_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT_DIR"

RENDER_DIR=/cpfs/user/yaoyifei/datasets/amass_rendered_dr/smoke
MANIFEST="$RENDER_DIR/manifest.jsonl"

# Step 1: Render 100 sequences with 3 views each (300 clips total) — only if cache missing.
if [ ! -f "$MANIFEST" ]; then
    mkdir -p "$RENDER_DIR"
    python scripts_phaseA/precompute_rendered_amass.py \
        --amass-root /cpfs/user/yaoyifei/datasets/AMASS_FULL \
        --out-dir "$RENDER_DIR" \
        --num-views 3 \
        --max-files 100 \
        --target-fps-video 30.0 \
        --target-fps-pose 20.0 \
        --dr-seed 20260602
fi

# Step 2: Train with mock V-JEPA + real D4 encoder. All SSL aux ON at small weights.
VJEPA_USE_MOCK=1 python -m GBC_MUJICA.data_preparation.gbc_retargeting.train_vjepa_d4_align \
    --manifest "$MANIFEST" \
    --out-dir "$OUT_DIR" \
    --epochs 5 \
    --batch-size 4 \
    --num-workers 4 \
    --lr 2e-4 \
    --w-l1 1.0 --w-smooth 0.1 --w-l2 1e-4 \
    --w-motion-jepa 0.5 --motion-jepa-mask-ratio 0.25 \
    --w-contrastive 0.1 --contrastive-temperature 0.1 \
    --w-cross-view 0.5 \
    --head-d-h 384 --head-num-heads 8 --head-num-blocks 4
```

- [ ] **Step 2: Make executable**

```bash
chmod +x scripts_phaseA/launch_vjepa_align_smoke.sh
```

- [ ] **Step 3: Run a *very small* dry-run first (10 sequences, 1 epoch) to catch bugs**

```bash
cd /cpfs/user/yaoyifei/codespace/gbc
RENDER_DIR=/tmp/amass_render_dryrun
python scripts_phaseA/precompute_rendered_amass.py \
    --amass-root /cpfs/user/yaoyifei/datasets/AMASS_FULL \
    --out-dir "$RENDER_DIR" --num-views 2 --max-files 10 --dr-seed 0
VJEPA_USE_MOCK=1 python -m GBC_MUJICA.data_preparation.gbc_retargeting.train_vjepa_d4_align \
    --manifest "$RENDER_DIR/manifest.jsonl" \
    --out-dir /tmp/vjepa_align_dryrun \
    --epochs 1 --batch-size 2 --num-workers 0 \
    --w-l1 1.0 --w-smooth 0.1 --w-l2 1e-4 \
    --w-motion-jepa 0.5 --w-contrastive 0.1 --w-cross-view 0.5 \
    --head-d-h 128 --head-num-heads 4 --head-num-blocks 2
```

Expected: prints `epoch 0:` line; writes `head_final.pt` + `summary.json`. No NaN, no crashes.

If the rendered pass fails because of a missing `body_visualizer` dependency, install per existing conventions (this is already required by `render_track_videos.py` callers).

- [ ] **Step 4: Run the full smoke (100 sequences, 5 epochs)**

```bash
bash scripts_phaseA/launch_vjepa_align_smoke.sh
```

Expected: `summary.json` shows `final_metrics.l1` decreasing monotonically across the 5 epochs. The mock encoder is not informative for V-JEPA, so we do NOT expect `head_latent_mean_l2_m` to be small — only the smoke (no NaN, monotone loss decrease, no crashes) should pass.

- [ ] **Step 5: Document outcome in the run dir**

```bash
cat > "$OUT_DIR/README.md" <<'MD'
Phase 0 smoke run.
- Encoder: VJEPAMockEncoder (NOT V-JEPA 2 — weights not yet downloaded).
- Purpose: verify trainer end-to-end on 300 rendered clips (100 AMASS × 3 views).
- Expected pass criteria: monotone L1 decrease + no NaN.
- Not validated here: real-encoder generalization. See Task 17 for that.
MD
```

- [ ] **Step 6: Commit**

```bash
git add scripts_phaseA/launch_vjepa_align_smoke.sh
git commit -m "feat(vjepa_d4): Phase 0 smoke launcher (mock encoder, 100 seqs × 3 views, 5 epochs)"
```

---

## Task 17: Phase 0 verification with real V-JEPA 2.1 (or V-JEPA 2 fallback)

**Files:**
- Create: `scripts_phaseA/launch_vjepa_align_smoke_real.sh`

Same as Task 16 but uses the real V-JEPA backbone. **Pre-condition:** weights are at one of:
- `/cpfs/user/yaoyifei/checkpoints/vjepa-2.1-vitl/` (preferred — V-JEPA 2.1's dense-feature recipe directly improves per-token quality, which our cross-attention head consumes)
- `/cpfs/user/yaoyifei/checkpoints/vjepa2_vitl_fpc16_256/` (fallback — V-JEPA 2)

Task 0 Step 4 determined reachability; if neither directory exists, STOP and resolve sneakernet first.

- [ ] **Step 1: Verify V-JEPA weights are present**

```bash
for d in \
    /cpfs/user/yaoyifei/checkpoints/vjepa-2.1-vitl \
    /cpfs/user/yaoyifei/checkpoints/vjepa2_vitl_fpc16_256; do
    test -d "$d" && { ls "$d"; echo "USING=$d"; break; }
done
```

Expected: lists `config.json`, `model.safetensors` (or similar HF files) and prints `USING=...`. If nothing prints, STOP — resolve download/sneakernet first.

- [ ] **Step 2: Smoke-load the real encoder**

```bash
python - <<'PY'
import os
import torch
from GBC.utils.data_preparation.vjepa_encoder import VJEPA2RealEncoder
for d in [
    "/cpfs/user/yaoyifei/checkpoints/vjepa-2.1-vitl",
    "/cpfs/user/yaoyifei/checkpoints/vjepa2_vitl_fpc16_256",
]:
    if os.path.isdir(d):
        enc = VJEPA2RealEncoder.from_local(d); break
else:
    raise SystemExit("no V-JEPA weights")
enc.eval().to("cuda" if torch.cuda.is_available() else "cpu")
x = torch.zeros(1, 3, 16, 256, 256, device=next(enc.parameters()).device)
with torch.no_grad():
    y = enc(x)
print("V-JEPA token field:", y.shape, y.dtype, "from", d)
PY
```

Expected: prints something like `torch.Size([1, 2048, 1024]) torch.float32` (exact `num_tokens` depends on resolution/tubelet).

- [ ] **Step 3: Run the encoder skip-tested unit test**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_vjepa_encoder.py -xvs
```

Expected: now 4 PASS + 1 PASS (skip becomes run + pass).

- [ ] **Step 4: Write the real-encoder launcher**

```bash
# scripts_phaseA/launch_vjepa_align_smoke_real.sh
#!/usr/bin/env bash
set -euxo pipefail
cd /cpfs/user/yaoyifei/codespace/gbc

OUT_DIR=/cpfs/user/yaoyifei/gbc_runs/vjepa_d4_align/smoke_real_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT_DIR"
RENDER_DIR=/cpfs/user/yaoyifei/datasets/amass_rendered_dr/smoke
MANIFEST="$RENDER_DIR/manifest.jsonl"
test -f "$MANIFEST" || { echo "Render manifest missing; run launch_vjepa_align_smoke.sh first"; exit 1; }

python -m GBC_MUJICA.data_preparation.gbc_retargeting.train_vjepa_d4_align \
    --manifest "$MANIFEST" \
    --out-dir "$OUT_DIR" \
    --epochs 20 \
    --batch-size 4 \
    --num-workers 4 \
    --lr 2e-4 \
    --w-l1 1.0 --w-smooth 0.1 --w-l2 1e-4 \
    --w-motion-jepa 0.5 --w-cross-view 0.5 \
    --head-d-h 384 --head-num-heads 8 --head-num-blocks 4
```

- [ ] **Step 5: Make executable and run**

```bash
chmod +x scripts_phaseA/launch_vjepa_align_smoke_real.sh
bash scripts_phaseA/launch_vjepa_align_smoke_real.sh
```

Expected: training runs ~30 min on a single GPU; `summary.json` reports `final_metrics.head_latent_mean_l2_m` (the latent-space proxy). Acceptance gate for Phase 0:
- L1 decreases monotonically across epochs.
- `head_latent_mean_l2_m` (latent-space proxy) ≤ a sane fraction of D4's std. Heuristic: ≤ 0.5 × `||std(z_t)||_2` measured over the same 100 sequences.

- [ ] **Step 6: Commit the real-encoder launcher**

```bash
git add scripts_phaseA/launch_vjepa_align_smoke_real.sh
git commit -m "feat(vjepa_d4): Phase 0 real-encoder verification launcher (V-JEPA 2 ViT-L)"
```

---

## Task 18: Phase 1 launcher (full-corpus + SSL) — produce only, do not run

**Files:**
- Create: `scripts_phaseA/launch_vjepa_align_phase1.sh`

This launcher renders the full AMASS_FULL corpus (16,645 sequences × 3 views = 49,935 clips) and trains on the full corpus for ~10 epochs. We produce the script in this plan; running it is a follow-up after Task 17 closes successfully.

- [ ] **Step 1: Write the Phase 1 launcher**

```bash
# scripts_phaseA/launch_vjepa_align_phase1.sh
#!/usr/bin/env bash
# Phase 1 — full corpus + all SSL aux on. Expect ~days of render + GPU time.
# DO NOT run blind; verify Task 17 passed first, and confirm /cpfs has ~3 TB free
# for the rendered cache.
set -euxo pipefail
cd /cpfs/user/yaoyifei/codespace/gbc

RENDER_DIR=/cpfs/user/yaoyifei/datasets/amass_rendered_dr/phase1
OUT_DIR=/cpfs/user/yaoyifei/gbc_runs/vjepa_d4_align/phase1_$(date +%Y%m%d_%H%M%S)
mkdir -p "$RENDER_DIR" "$OUT_DIR"

# Step 1: Full-corpus render (idempotent; resumes on rerun).
python scripts_phaseA/precompute_rendered_amass.py \
    --amass-root /cpfs/user/yaoyifei/datasets/AMASS_FULL \
    --out-dir "$RENDER_DIR" \
    --num-views 3 \
    --max-files 0 \
    --target-fps-video 30.0 --target-fps-pose 20.0 \
    --dr-seed 20260602

# Step 2: Pre-encode V-JEPA tokens (saves wallclock during training).
python scripts_phaseA/precompute_vjepa_tokens.py \
    --manifest "$RENDER_DIR/manifest.jsonl" \
    --out-dir "$RENDER_DIR/vjepa_tokens" \
    --batch 8 --num-workers 4

# Step 3: Pre-encode D4 z_t targets.
python scripts_phaseA/precompute_d4_z.py \
    --manifest "$RENDER_DIR/manifest.jsonl" \
    --out-dir "$RENDER_DIR/d4_z" \
    --batch 4 --num-workers 4

# Step 4: Full-corpus training with all SSL aux on.
python -m GBC_MUJICA.data_preparation.gbc_retargeting.train_vjepa_d4_align \
    --manifest "$RENDER_DIR/manifest.jsonl" \
    --out-dir "$OUT_DIR" \
    --epochs 10 \
    --batch-size 16 \
    --num-workers 8 \
    --lr 2e-4 \
    --w-l1 1.0 --w-smooth 0.1 --w-l2 1e-4 \
    --w-motion-jepa 0.5 --motion-jepa-mask-ratio 0.25 \
    --w-contrastive 0.1 \
    --w-cross-view 0.5 \
    --head-d-h 384 --head-num-heads 8 --head-num-blocks 4
```

- [ ] **Step 2: Make executable but do NOT run**

```bash
chmod +x scripts_phaseA/launch_vjepa_align_phase1.sh
```

- [ ] **Step 3: Document gate criteria in the launcher dir**

```bash
cat > /cpfs/user/yaoyifei/codespace/gbc/scripts_phaseA/README_vjepa_align.md <<'MD'
# V-JEPA → D4 Alignment Launchers

## Order
1. `launch_vjepa_align_smoke.sh` (Task 16) — mock encoder, 100 seqs. Verify training loop.
2. `launch_vjepa_align_smoke_real.sh` (Task 17) — real V-JEPA 2, same 100 seqs. Verify weights.
3. `launch_vjepa_align_phase1.sh` (Task 18) — full corpus. Run only after (1) and (2) pass.

## Phase 1 acceptance criteria
- `head_latent_mean_l2_m` ≤ 0.16 m on a held-out 200-clip val split.
- `manifold_distance.mean` < 2.0 on Phase-1 validation.
- Loss curves smooth (no NaN, no divergence) across 10 epochs.

## Disk budget
- Phase 1 rendered cache: ~3 TB (49,935 clips × 60 MB/clip avg).
- V-JEPA token cache: ~0.5 TB (49,935 × 2048 × 1024 × 2 B).
- D4 z cache: < 1 GB.

## What Phase 2 adds
3DPW download + adapter to feed real-video frames + their SMPL labels into the same head.
That is a separate follow-up plan; not in this implementation.
MD
```

- [ ] **Step 4: Commit**

```bash
git add scripts_phaseA/launch_vjepa_align_phase1.sh scripts_phaseA/README_vjepa_align.md
git commit -m "feat(vjepa_d4): Phase 1 full-corpus launcher + ordering/gate docs"
```

---

## Task 19: 3DPW SMPL → D4-compatible input adapter (Phase 2, optional)

**Files:**
- Create: `GBC/GBC/utils/data_preparation/threedpw_adapter.py`
- Test: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_threedpw_adapter.py`

3DPW ships SMPL parameters in a slightly different format from AMASS (pickle files per sequence, single subject's `poses` with global orientation and translation in world frame). The adapter normalizes a 3DPW sample into the same `(pose ∈ R^(T,66), beta ∈ R^16)` contract D4 expects.

- [ ] **Step 1: Write failing test for the adapter**

```python
# GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_threedpw_adapter.py
"""Tests for 3DPW -> D4 input adapter."""
import numpy as np
import torch


def test_adapter_emits_d4_shape_from_fake_sample():
    from GBC.utils.data_preparation.threedpw_adapter import to_d4_inputs

    # Fake 3DPW-shaped sample: poses (T, 72) axis-angle (24 SMPL joints * 3),
    # betas (10,), trans (T, 3), fps 30.
    sample = {
        "poses": np.zeros((90, 72), dtype=np.float32),
        "betas": np.zeros(10, dtype=np.float32),
        "trans": np.zeros((90, 3), dtype=np.float32),
        "fps": 30.0,
        "frames_valid": np.ones(90, dtype=bool),
    }
    out = to_d4_inputs(sample, target_fps_pose=20.0, target_frames=60)
    assert out["pose"].shape == (60, 66), out["pose"].shape   # body-only 22 joints
    assert out["beta"].shape == (16,), out["beta"].shape       # truncated/padded to 16


def test_adapter_truncates_beta_to_16():
    from GBC.utils.data_preparation.threedpw_adapter import to_d4_inputs
    sample = {
        "poses": np.zeros((60, 72), dtype=np.float32),
        "betas": np.arange(20, dtype=np.float32),
        "trans": np.zeros((60, 3), dtype=np.float32),
        "fps": 30.0,
        "frames_valid": np.ones(60, dtype=bool),
    }
    out = to_d4_inputs(sample, target_fps_pose=20.0, target_frames=60)
    assert out["beta"].shape == (16,)
    assert float(out["beta"][0]) == 0.0


def test_adapter_pads_beta_when_smaller():
    from GBC.utils.data_preparation.threedpw_adapter import to_d4_inputs
    sample = {
        "poses": np.zeros((60, 72), dtype=np.float32),
        "betas": np.arange(10, dtype=np.float32),
        "trans": np.zeros((60, 3), dtype=np.float32),
        "fps": 30.0,
        "frames_valid": np.ones(60, dtype=bool),
    }
    out = to_d4_inputs(sample, target_fps_pose=20.0, target_frames=60)
    assert out["beta"].shape == (16,)
    assert float(out["beta"][10]) == 0.0  # zero-padded
```

- [ ] **Step 2: Run tests to confirm failure**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_threedpw_adapter.py -xvs
```

Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement the adapter**

```python
# GBC/GBC/utils/data_preparation/threedpw_adapter.py
"""3DPW sample -> D4-compatible (pose, beta) adapter.

3DPW ships per-sequence pickle files. We accept a parsed dict carrying:
  poses:        (T, 72) SMPL axis-angle = root_orient(3) + body_pose(63) + hand(6)
  betas:        (β_size,) shape coefficients, β_size in {10, 16}
  trans:        (T, 3) world translation
  fps:          frame rate
  frames_valid: (T,) bool mask for visible frames (3DPW marks some as invisible)

Output matches D4's expected (pose, beta) contract:
  pose: (target_frames, 66) — root(3) + body(63), body-only 22 joints
  beta: (16,) — truncated or zero-padded to 16
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch


def to_d4_inputs(
    sample: Dict,
    target_fps_pose: float = 20.0,
    target_frames: int = 60,
) -> Dict[str, torch.Tensor]:
    """Convert a 3DPW sample dict to D4-compatible (pose, beta) tensors."""
    poses = np.asarray(sample["poses"], dtype=np.float32)        # (T, >=66)
    betas = np.asarray(sample["betas"], dtype=np.float32).reshape(-1)
    valid = np.asarray(sample.get("frames_valid", np.ones(poses.shape[0], dtype=bool)))
    fps = float(sample["fps"])

    # Drop invalid frames (mark with NaN replaced by previous valid one).
    if not valid.all():
        last_valid = 0
        for i, v in enumerate(valid):
            if v:
                last_valid = i
            else:
                poses[i] = poses[last_valid]

    # Trim to body-only 22 joints * 3 = 66.
    poses_body = poses[:, :66]

    # Subsample (or upsample by index) to target_frames at target_fps_pose.
    t_in = poses_body.shape[0]
    t_target_raw = int(round(t_in * target_fps_pose / fps))
    if t_target_raw <= 0:
        idx = np.zeros(target_frames, dtype=np.int64)
    elif t_target_raw >= target_frames:
        idx = np.linspace(0, t_in - 1, target_frames).round().astype(np.int64)
    else:
        idx = np.linspace(0, t_in - 1, t_target_raw).round().astype(np.int64)
        # Pad by repeating the last index.
        pad = np.full(target_frames - t_target_raw, idx[-1], dtype=np.int64)
        idx = np.concatenate([idx, pad])
    pose_out = poses_body[idx]                                    # (target_frames, 66)

    # Beta: truncate or zero-pad to 16.
    beta_out = np.zeros(16, dtype=np.float32)
    n = min(16, betas.shape[0])
    beta_out[:n] = betas[:n]

    return {
        "pose": torch.from_numpy(pose_out),
        "beta": torch.from_numpy(beta_out),
    }
```

- [ ] **Step 4: Run tests to verify**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_threedpw_adapter.py -xvs
```

Expected: 3 PASS.

- [ ] **Step 5: Commit**

```bash
git add GBC/GBC/utils/data_preparation/threedpw_adapter.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_threedpw_adapter.py
git commit -m "feat(vjepa_d4): 3DPW SMPL -> D4-compatible input adapter"
```

---

## Task 20: 3DPW download + paired-video dataset reader (Phase 2, optional)

**Files:**
- Create: `scripts_phaseA/download_3dpw.sh`
- Create: `GBC/GBC/utils/data_preparation/threedpw_dataset.py`
- Test: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_threedpw_dataset.py`

3DPW provides video + IMU-fitted SMPL pickle annotations per sequence. We need a dataset that emits the same `(video, pose, beta, clip_id, view, src_amass)` window contract as `RenderedAMASSWindowDataset` so the trainer can mix the two sources without code changes.

- [ ] **Step 1: Write the download script**

```bash
# scripts_phaseA/download_3dpw.sh
#!/usr/bin/env bash
# Download 3DPW (Max Planck IS). Requires registered account; export TPW_USER / TPW_PASS.
# After registration: https://virtualhumans.mpi-inf.mpg.de/3DPW/
set -euxo pipefail

OUT_DIR=/cpfs/user/yaoyifei/datasets/threedpw
mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

URL="https://virtualhumans.mpi-inf.mpg.de/3DPW/imageFiles.zip"
URL_SEQ="https://virtualhumans.mpi-inf.mpg.de/3DPW/sequenceFiles.zip"

if [ ! -f "$OUT_DIR/imageFiles.zip" ]; then
    curl -u "${TPW_USER}:${TPW_PASS}" --fail -L -o "$OUT_DIR/imageFiles.zip" "$URL"
fi
if [ ! -f "$OUT_DIR/sequenceFiles.zip" ]; then
    curl -u "${TPW_USER}:${TPW_PASS}" --fail -L -o "$OUT_DIR/sequenceFiles.zip" "$URL_SEQ"
fi
unzip -n "$OUT_DIR/imageFiles.zip" -d "$OUT_DIR/"
unzip -n "$OUT_DIR/sequenceFiles.zip" -d "$OUT_DIR/"

echo "3DPW available at $OUT_DIR"
```

```bash
chmod +x scripts_phaseA/download_3dpw.sh
```

- [ ] **Step 2: Write failing test for the dataset**

```python
# GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_threedpw_dataset.py
"""Tests for ThreedpwWindowDataset."""
import os
import pickle

import numpy as np
import pytest
import torch


@pytest.fixture
def tiny_threedpw_dir(tmp_path):
    """Build a minimal 3DPW-like directory with one fake sequence."""
    seq_dir = tmp_path / "sequenceFiles" / "train"
    img_dir = tmp_path / "imageFiles" / "train"
    seq_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)

    img_subdir = img_dir / "courtyard_fake"
    img_subdir.mkdir()
    # Write 90 small PNG-equivalent fake "frames" as .npy (avoids PIL dep).
    for i in range(90):
        np.save(img_subdir / f"image_{i:05d}.npy",
                np.random.RandomState(i).randint(0, 255, size=(64, 64, 3), dtype=np.uint8))

    pkl = {
        "sequence": "courtyard_fake",
        "poses": [np.zeros((90, 72), dtype=np.float32)],
        "betas": [np.zeros(10, dtype=np.float32)],
        "trans": [np.zeros((90, 3), dtype=np.float32)],
        "img_frame_ids": np.arange(90),
        "fps": 30.0,
        "frames_valid": [np.ones(90, dtype=bool)],
    }
    with (seq_dir / "courtyard_fake.pkl").open("wb") as f:
        pickle.dump(pkl, f)
    return str(tmp_path)


def test_threedpw_dataset_emits_d4_shape_windows(tiny_threedpw_dir, monkeypatch):
    from GBC.utils.data_preparation.threedpw_dataset import ThreedpwWindowDataset

    # Use .npy frame loader for the test (real loader uses PIL).
    def fake_load_frame(path):
        if path.endswith(".npy"):
            return np.load(path)
        raise FileNotFoundError(path)

    monkeypatch.setattr(
        "GBC.utils.data_preparation.threedpw_dataset.load_frame_as_uint8",
        fake_load_frame,
    )

    ds = ThreedpwWindowDataset(
        root=tiny_threedpw_dir, split="train",
        target_frames_pose=60, target_fps_pose=20.0,
        video_clip_frames=16, video_resolution=64,
        frame_glob="*.npy",
    )
    assert len(ds) >= 1
    sample = ds[0]
    assert sample["video"].shape == (3, 16, 64, 64)
    assert sample["pose"].shape == (60, 66)
    assert sample["beta"].shape == (16,)
    assert sample["src_amass"] == ""   # 3DPW is its own source; keep field for trainer compat
```

- [ ] **Step 3: Run tests and confirm failure**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_threedpw_dataset.py -xvs
```

Expected: FAIL — `ImportError`.

- [ ] **Step 4: Implement the dataset**

```python
# GBC/GBC/utils/data_preparation/threedpw_dataset.py
"""3DPW paired-video dataset.

Emits the same window contract as RenderedAMASSWindowDataset so the trainer
can consume both in mixed batches.
"""
from __future__ import annotations

import glob
import os
import pickle
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from GBC.utils.data_preparation.threedpw_adapter import to_d4_inputs


def load_frame_as_uint8(path: str) -> np.ndarray:
    """Load a single frame as (H, W, 3) uint8. Default uses PIL."""
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


class ThreedpwWindowDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str = "train",
        target_frames_pose: int = 60,
        target_fps_pose: float = 20.0,
        video_clip_frames: int = 16,
        video_resolution: int = 256,
        frame_glob: str = "image_*.jpg",
    ) -> None:
        super().__init__()
        seq_root = os.path.join(root, "sequenceFiles", split)
        if not os.path.isdir(seq_root):
            raise FileNotFoundError(seq_root)
        self.sequences = sorted(glob.glob(os.path.join(seq_root, "*.pkl")))
        if not self.sequences:
            raise ValueError(f"No 3DPW sequence pickles found at {seq_root}")
        self.img_root = os.path.join(root, "imageFiles", split)
        self.target_frames_pose = int(target_frames_pose)
        self.target_fps_pose = float(target_fps_pose)
        self.video_clip_frames = int(video_clip_frames)
        self.video_resolution = int(video_resolution)
        self.frame_glob = frame_glob

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict:
        with open(self.sequences[idx], "rb") as f:
            pkl = pickle.load(f, encoding="latin1")
        seq_name = pkl["sequence"] if isinstance(pkl.get("sequence"), str) \
                   else os.path.basename(self.sequences[idx]).replace(".pkl", "")

        # 3DPW pickles store per-person lists; we use person 0.
        poses = np.asarray(pkl["poses"][0], dtype=np.float32)
        betas = np.asarray(pkl["betas"][0], dtype=np.float32).reshape(-1)
        trans = np.asarray(pkl["trans"][0], dtype=np.float32)
        img_frame_ids = np.asarray(pkl["img_frame_ids"])
        fps = float(pkl.get("fps", 30.0))
        frames_valid = pkl.get("frames_valid", [np.ones(poses.shape[0], dtype=bool)])
        frames_valid = np.asarray(frames_valid[0])

        sample = {"poses": poses, "betas": betas, "trans": trans, "fps": fps,
                  "frames_valid": frames_valid}
        d4 = to_d4_inputs(sample, target_fps_pose=self.target_fps_pose,
                           target_frames=self.target_frames_pose)

        # Load video frames + sub-sample to video_clip_frames.
        frame_paths = sorted(glob.glob(os.path.join(self.img_root, seq_name, self.frame_glob)))
        if not frame_paths:
            raise FileNotFoundError(
                f"No frames for 3DPW sequence {seq_name} at {self.img_root}/{seq_name}/{self.frame_glob}"
            )
        idx_v = np.linspace(0, len(frame_paths) - 1, self.video_clip_frames) \
                  .round().astype(np.int64)
        frames = np.stack([load_frame_as_uint8(frame_paths[i]) for i in idx_v], axis=0)
        # Resize to (R, R).
        video_t = torch.from_numpy(frames).float().permute(0, 3, 1, 2) / 255.0
        video_t = torch.nn.functional.interpolate(
            video_t, size=(self.video_resolution, self.video_resolution),
            mode="bilinear", align_corners=False,
        )
        video_t = video_t.permute(1, 0, 2, 3).contiguous()         # (3, T, R, R)

        return {
            "video": video_t,
            "pose": d4["pose"],
            "beta": d4["beta"],
            "clip_id": seq_name,
            "view": 0,
            "src_amass": "",
        }
```

- [ ] **Step 5: Run tests to verify**

```bash
pytest GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_threedpw_dataset.py -xvs
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add scripts_phaseA/download_3dpw.sh \
        GBC/GBC/utils/data_preparation/threedpw_dataset.py \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/tests/test_threedpw_dataset.py
git commit -m "feat(vjepa_d4): 3DPW window dataset emitting D4-compatible windows"
```

---

## Task 21: Mixed-source Phase 2 launcher (rendered AMASS + 3DPW)

**Files:**
- Modify: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_vjepa_d4_align.py` (add `--threedpw-root` flag)
- Create: `scripts_phaseA/launch_vjepa_align_phase2.sh`

The Phase 2 trainer accepts an optional `--threedpw-root` flag; when set it builds a `ConcatDataset` of `RenderedAMASSWindowDataset(manifest)` + `ThreedpwWindowDataset(threedpw-root)`. No other trainer logic changes.

- [ ] **Step 1: Extend the trainer with the 3DPW path**

In `train_vjepa_d4_align.py`, add to argparse:

```python
# Add to argparse in main():
p.add_argument("--threedpw-root", default=None,
               help="Optional 3DPW root; concatenates real-video pairs into the training set")
p.add_argument("--threedpw-weight", type=float, default=1.0,
               help="Sample-weight for 3DPW vs rendered AMASS (1.0 = equal)")
```

And modify the dataset construction:

```python
# Replace the line `ds = RenderedAMASSWindowDataset(...)` with:
ds_render = RenderedAMASSWindowDataset(manifest_path=args.manifest)
if args.threedpw_root:
    from GBC.utils.data_preparation.threedpw_dataset import ThreedpwWindowDataset
    ds_tpw = ThreedpwWindowDataset(root=args.threedpw_root, split="train")
    from torch.utils.data import ConcatDataset, WeightedRandomSampler
    ds = ConcatDataset([ds_render, ds_tpw])
    weights = ([1.0] * len(ds_render)) + ([float(args.threedpw_weight)] * len(ds_tpw))
    sampler = WeightedRandomSampler(weights, num_samples=len(ds), replacement=True)
    dl = DataLoader(ds, batch_size=args.batch_size, sampler=sampler,
                    num_workers=args.num_workers, collate_fn=_collate)
else:
    ds = ds_render
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, collate_fn=_collate)
```

- [ ] **Step 2: Write the Phase 2 launcher**

```bash
# scripts_phaseA/launch_vjepa_align_phase2.sh
#!/usr/bin/env bash
# Phase 2 — mixed rendered AMASS + 3DPW. Run only after Phase 1 has produced a checkpoint
# and 3DPW has been downloaded (scripts_phaseA/download_3dpw.sh).
set -euxo pipefail
cd /cpfs/user/yaoyifei/codespace/gbc

OUT_DIR=/cpfs/user/yaoyifei/gbc_runs/vjepa_d4_align/phase2_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT_DIR"
RENDER_DIR=/cpfs/user/yaoyifei/datasets/amass_rendered_dr/phase1
TPW_ROOT=/cpfs/user/yaoyifei/datasets/threedpw
PHASE1_CKPT=${PHASE1_CKPT:-/cpfs/user/yaoyifei/gbc_runs/vjepa_d4_align/phase1_*/head_final.pt}

test -f "$RENDER_DIR/manifest.jsonl" || { echo "Phase 1 render missing"; exit 1; }
test -d "$TPW_ROOT/sequenceFiles" || { echo "3DPW missing; run scripts_phaseA/download_3dpw.sh"; exit 1; }

python -m GBC_MUJICA.data_preparation.gbc_retargeting.train_vjepa_d4_align \
    --manifest "$RENDER_DIR/manifest.jsonl" \
    --threedpw-root "$TPW_ROOT" \
    --threedpw-weight 2.0 \
    --out-dir "$OUT_DIR" \
    --epochs 5 \
    --batch-size 16 \
    --num-workers 8 \
    --lr 5e-5 \
    --w-l1 1.0 --w-smooth 0.1 --w-l2 1e-4 \
    --w-motion-jepa 0.5 \
    --w-cross-view 0.5 \
    --head-d-h 384 --head-num-heads 8 --head-num-blocks 4
```

- [ ] **Step 3: Make executable + commit**

```bash
chmod +x scripts_phaseA/launch_vjepa_align_phase2.sh
git add scripts_phaseA/launch_vjepa_align_phase2.sh \
        GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_vjepa_d4_align.py
git commit -m "feat(vjepa_d4): Phase 2 launcher mixing rendered AMASS + 3DPW real video"
```

**Phase 2 acceptance gate.** `head_latent_mean_l2_m` on the 3DPW *test* split (held out from training) ≤ 0.20 m. This is the bridge metric to real-video generalization; everything past this is the Phase 3 (WHAM pseudo-labels) follow-up plan.

---

## Self-review checklist

After implementing, the engineer should walk through this self-review (using `superpowers:verification-before-completion` as the sub-skill):

**Coverage of spec.** Each line below maps to at least one task above:

- Codebase audit + scaffolding → Task 0, Task 1
- V-JEPA mock + real encoder → Task 2, Task 3
- Renderer extension (multi-view + DR) → Task 4
- Rendered-AMASS dataset → Task 5
- Pre-render script → Task 6
- V-JEPA + D4 pre-encode scripts → Task 7
- Alignment head architecture → Task 8
- Regression loss + trainer → Task 9, Task 10
- Motion-JEPA aux → Task 11
- Contrastive temporal aux → Task 12
- Cross-view consistency aux → Task 13
- Manifold-distance metric → Task 14
- Joint-space l2m metric → Task 15
- Phase 0 smoke (mock + real encoder) → Task 16, Task 17
- Phase 1 launcher → Task 18
- Phase 2 diverse-data bridge (3DPW SMPL adapter, dataset, mixed launcher) → Tasks 19, 20, 21

**Type/name consistency.** Critical identifiers used across tasks:
- `VJEPAEncoder`, `VJEPAMockEncoder`, `VJEPA2RealEncoder` (Tasks 2, 3)
- `VJEPA_VITL_TOKEN_DIM=1024`, `VJEPA_VITL_NUM_TOKENS=1568` (Task 2)
- `VJEPAToD4Head`, `D4_NUM_SLOTS=7`, `D4_SLOT_DIM=48`, `D4_FLAT_DIM=336` (Task 8)
- `RenderedAMASSWindowDataset` keys: `video`, `pose`, `beta`, `clip_id`, `view`, `src_amass` (Tasks 5, 10, 11–13)
- Loss functions: `regression_loss`, `z_smooth_loss`, `z_l2_loss`, `motion_jepa_loss`, `sample_video_mask`, `contrastive_temporal_loss`, `cross_view_consistency_loss` (Tasks 9, 11, 12, 13)
- Metric functions: `manifold_distance`, `head_latent_mean_l2_m`, `joint_space_l2_m` (Tasks 14, 15)
- Trainer flags: `--w-l1`, `--w-smooth`, `--w-l2`, `--w-motion-jepa`, `--w-contrastive`, `--w-cross-view` (Tasks 10–13)

**No placeholders.** Every step contains the full code an engineer needs. No "TODO", "fill in", "similar to above" references in the implementation steps.

**Frequent commits.** Each of the 21 tasks ends in a commit. Within tasks with multiple PRs of code (e.g. Tasks 6 + 7), the commit boundary respects "one logical change at a time."

**TDD discipline.** Every code-introducing task starts with "write failing test → run to confirm fail → implement → run to confirm pass → commit". The mock-V-JEPA design is the key enabler: it lets tasks 5–16 be TDD'd without external weights.

---

## Execution Handoff

Plan complete and saved to `GBC/docs/superpowers/plans/2026-06-02-vjepa-d4-alignment-phase01.md`. Two execution options:

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration.

**2. Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints for review.

Which approach?
