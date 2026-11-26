# Morphology-Descriptor Conditioning — Experiment Spec

**Date:** 2026-06-25
**Status:** design → implement → DLC ablate
**Owner:** unified-latent cross-embodiment retargeter (GBC)

---

## 1. Problem & motivation

The retargeter is morphology-free at the encoder (good — keeps the latent shared and
zero-shot-able) and morphology-conditioned at the decoder. But the decoder's *only*
morphology signal is the URDF per-DoF feature vector (`rk.get_dof_features()`) fed to
MGE. The per-robot **SMPL-H mesh-anchor fit** (`beta/dmpls/scale`, now produced for
G1, H1-2, **and GR3** — see `project_gr3_smplh_fit`) captures rich per-limb morphology
in *human-shape space* — the same space the latent lives in — and is currently used
only to shape metric GT joints. It never reaches the network.

**Hypothesis.** Injecting a compact, fit-derived **morphology descriptor** into the
decoder gives it a human-shape-space prior the raw URDF graph lacks, improving
**GR3 zero-shot** retargeting (the held-out morphology), especially **root height**
(the documented failure: H1-2 sinks 0.4 m, see `ref_base_height_must_be_inferred`).

**Central risk.** Only **n=2 training morphologies** (G1, H1-2). A descriptor→behavior
map fit on 2 points can memorize ("descriptor≈G1 ⇒ G1 behavior") and fail to
extrapolate to GR3. Mitigations: (a) low-dim, physically-meaningful, ratio-normalized
descriptor; (b) light injection; (c) **zero-init** so each cell starts identical to the
morph-free baseline and only *adds* signal; (d) the decisive metric is GR3 zero-shot,
not G1/H1-2 train loss.

---

## 2. What enters the network (the single door)

```
node_features (B,K,F)  ──MGE──▶  m_per_dof (B,K,d) ──▶ CMAD (joints)
   (URDF per-DoF geom)     └────▶  m_cls (B,d)      ──▶ RootDecoder (root xyz)
```

`MotionLatentRetargeter.encode_morphology` (morphology_conditioned_retargeter.py:1651)
is the single function producing `(m_per_dof, m_cls)`; every forward path calls it.
The descriptor is injected there.

---

## 3. Encoding — the descriptor `d_robot`

Fixed-dimension, **robot-independent SMPL-H kintree** (so one shared MLP handles all
robots and unseen GR3), computed once per robot from its own fit.

### 3a. `bonelen` (primary, D=8)
Per-bone lengths from `BodyModel(beta,dmpls).Jtr[0] * scale` along the SMPL-H body
kintree, each expressed as **ratio-to-neutral-human − 1** (centered at 0 = average
human, so an unseen robot near-human reads ≈0):

| idx | bone | SMPL-H joints | symmetry |
|----|------|---------------|----------|
| 0 | upper_leg | Hip→Knee | L/R averaged |
| 1 | lower_leg | Knee→Ankle | L/R averaged |
| 2 | upper_arm | Shoulder→Elbow | L/R averaged |
| 3 | lower_arm | Elbow→Wrist | L/R averaged |
| 4 | shoulder_width | L_Shoulder↔R_Shoulder | width |
| 5 | hip_width | L_Hip↔R_Hip | width |
| 6 | torso | Pelvis→Chest | — |
| 7 | head | Neck→Head | — |

Neutral reference = same bones on `beta=0, dmpls=0, scale=1`. Descriptor = `bone/ref − 1`.

### 3b. `betascale` (descriptor-form control, D=17)
Raw `cat([fit["beta"][0] (16), log(fit["scale"])])`. Higher-dim, less interpretable.
Deferred — only run on the winning injection if `bonelen` shows signal.

Sanity (already measured, `verify_gr3_fit.py`): GR3 upper+lower leg 0.786 m vs G1 0.701,
arm 0.463 vs 0.416 → the descriptor will read clearly different for GR3, G1, H1-2.

---

## 4. Decoding — injection methods (the ablation axis)

All gated by `--morph-descriptor-inject`; all **zero-init** at the descriptor→model
boundary so warm-start == baseline at step 0.

- **`add`** — `m_cls += MLP_cls(d)`, `m_per_dof += MLP_dof(d)` (broadcast over K).
  Lightest; biases the existing morphology tokens. Splittable root-only / +joints.
  Warm-start clean (new modules, zero-init last layer).
- **`node_aug`** — append `Linear(d)` columns to `node_features` before MGE; widen
  `mge.feature_proj` input. Graph-native (both tokens become fit-aware via MGE).
  Warm-start needs a **feature_proj zero-pad** on load (new input columns → 0 weight).

`film` (γ,β modulation of CMAD+RootDecoder hidden) is **deferred** — most expressive,
most overfit-prone at n=2, and most invasive. Add only if `add`/`node_aug` win.

---

## 5. Ablation matrix (DLC, warm-start from current cotrain ckpt)

All cells: G1 + H1-2 cotrain, identical schedule, **warm-start from the morph-free
cotrain ckpt** (`INIT_CKPT` default in `submit_cotrain_dlc.sh`), `bonelen` descriptor.

| cell | descriptor | injection | tests |
|------|------------|-----------|-------|
| **B0** | none | morph-free (continue training; control) | is the baseline drift |
| **A1** | bonelen | `add` (m_cls + m_per_dof) | full conditioning |
| **A2** | bonelen | `add` (m_cls only) | is it ALL about root height? |
| **A3** | bonelen | `node_aug` | injection-style ablation |

Follow-up (only on the winner): `betascale` descriptor-form; `film` injection.

---

## 6. Metrics & success criteria

Primary = **GR3 zero-shot** (held-out morphology). Guard = G1/H1-2 val (no
cannibalization). All evaluated against GR3's **own** fit GT now (`fourier_gr3.yaml`).

1. **GR3 zero-shot quality** (the point):
   - Visual: render GR3 on a fixed clip set (`render_gr3_zeroshot.py`); a cell must look
     **≥ baseline** (no new foot-skate, penetration, root sink, limb collapse).
   - Physical/morph-aware metrics (the `math_utils` toolkit + GMR-floor-relative l2m):
     ground-penetration, source-anchored foot-slide, balance/CoM, root-height error vs
     GR3 kinematic stand height.
2. **No cannibalization:** G1 val l2m must stay ≤ baseline + 0.003; H1-2 val l2m must not
   regress beyond its kinematic floor (~0.203, see `project_cotrain_unified_decoder`).
3. **Zero-init sanity:** at step 0, each cell's outputs must equal B0's (descriptor
   contributes 0) — verified by a unit test, not just trusted.

**Decision rules:**
- A cell "works" iff it **improves GR3 zero-shot** (visual + ≥1 physical metric) **without**
  breaking guard (2). Root-height improvement on GR3 is the headline signal.
- If A2 (root-only) ≈ A1 (full): the win is root height → keep the cheap root-only form.
- If no cell beats B0 on GR3: the descriptor is redundant with the URDF graph at n=2 →
  report negative result, defer descriptor-conditioning until n≥3 morphologies.

---

## 7. Out of scope
- Encoder-side morphology (would reintroduce the fit leak — `feedback_no_fit_in_encoder_inputs`).
- `film` injection and `betascale` descriptor (follow-ups).
- New training data / new robots beyond GR3 eval.
- RL / deployment.
