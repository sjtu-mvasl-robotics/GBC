# Morph-Free Unified Latent + Few-Shot Cross-Embodiment — Design Spec

**Date:** 2026-06-03
**Author:** session continued from `CROSS_EMBODIMENT_HANDOFF.md` after codex review
**Supersedes:** the cross-morph parts of `2026-06-03-cross-embodiment-h1_2-design.md`
(that doc remains valid as the *H1-2-specific*, single-target, fast-path cell;
this doc is the *long-term, multi-robot, few-shot* design it sits inside)
**Companion:** `MORPHOLOGY_CONDITIONED_LATENT_PROPOSAL.md` (architectural rationale,
unchanged; this doc adds the practical few-shot curriculum + the G1-only
validation gate)

---

## 0. TL;DR

1. **Existing H1-2 spec is per-robot, not morph-free.** It rebuilds
   `UnifiedLatentRetargeter` with new `num_actions/dof_names/edges/features` for
   each target robot. The decoder body has parameters whose shape is tied to a
   specific DoF count (`dof_embed`, `residual_head`, `frame_model.decoder`,
   `world_head`); those are unconditionally re-initialised per robot. It
   transfers the encoder; it does not transfer the decoder. That is fine for
   *one* new robot. It does not scale to N.
2. **A morph-free decoder already exists in the repo and is untrained in
   production.** `GBC/GBC/utils/data_preparation/morphology_conditioned_retargeter.py`
   implements `MotionLatentRetargeter = MFME + MGE + CMAD` (9 test classes
   covering RobotSpec / MFME / MGE / CMAD / end-to-end / gradient / loss / real
   URDF / param-count, in `GBC/tests/test_morphology_conditioned_retargeter.py`,
   479 lines). The trainer `train_graph_latent.py` instantiates
   `UnifiedLatentRetargeter`, never `MotionLatentRetargeter`. The morph design
   has only been smoke-tested on synthetic data — see
   `GBC/outputs/{morph_latent_experiments_REPORT.md,MORPH_LATENT_VS_MUJICA_COMPARISON.md}`.
3. **The user-imposed first gate is Stage A: prove the morph-free architecture
   matches E2b/T4 on G1 alone.** No cross-robot data, no multi-robot batching —
   just `MotionLatentRetargeter(robot_batch=G1_spec)` trained on the same
   AMASS+GMR data we trained E2b on, with the E2b loss recipe. Acceptance: val
   `l2m ≤ 0.090` (within 12% of E2b 0.0804) within 8 epochs. If this fails, we
   are not architecture-ready; cross-robot work is premature.
4. **Cross-robot data stays small.** Primary = G1 (full AMASS+GMR). Support =
   a few hours of motion on H1 / H1-2 / GR1 (≪ G1 size). Oversample support
   robots; do not weight by dataset size.
5. **E2b stays the encoder baseline; T4 is a later add-on.** Stage A inherits
   the E2b encoder (`causal_transformer`, `slot_z=12`) as MFME's temporal
   backbone, frozen or with low-LR fine-tune.

---

## 1. Two specs, one stack — how this doc relates to the H1-2 spec

```
                                  ┌────────────────────────────────────────┐
                                  │  long-term universal-decoder track     │  THIS DOC
                                  │  MotionLatentRetargeter (MFME+MGE+CMAD)│
                                  │  Stage A → Stage B → Stage C…          │
                                  └────────────────────────────────────────┘
                                                  ▲
                                                  │ later
                                                  │
┌─────────────────────────────────────────────┐   │
│  short-term H1-2 cell — works today         │───┘
│  UnifiedLatentRetargeter rebuilt per robot  │
│  Stages 1 / 2 / 3 in cross-embodiment-h1_2-design.md
└─────────────────────────────────────────────┘
```

If you have a deadline on a single second robot, the H1-2 spec is the faster
path: encoder transfers, decoder is index-dependent and re-trained per robot,
no new architecture. This spec is the path for "we want to add the 5th robot
without writing a 5th decoder."

The two share infrastructure:

| Shared piece | Both specs use it |
|---|---|
| `--init-ckpt` + shape-mismatch pre-filter | yes (this doc more aggressively) |
| `--encoder-frozen` | yes — MFME freeze in Stage A/B; encoder freeze in H1-2 Stage 3 |
| `--freeze-graph-body` | yes — CMAD-only fine-tune in Stage C ≅ heads-only in H1-2 Stage 2 |
| `humanoid_cfg/*.yaml` (G1, G1-23, H1-2, H1-2-handless, GR1, OpenLoong, Turin) | yes |
| GMR-retargeted AMASS per robot | yes |
| E2b checkpoint as init source | yes |

---

## 2. Stage A — G1-only validation gate (REQUIRED FIRST)

**Question this stage answers:** can the morph-free architecture reconstruct
G1 motion at E2b/T4 quality, with **no robot-specific decoder parameters**?

Without this gate we will not know whether cross-robot failures (later) are
caused by morphology generalisation, by the new architecture itself, or by
init bugs. Stage A factors that confound out.

### 2.1 Setup

- **Model:** `MotionLatentRetargeter(MFME, MGE, CMAD)` with:
  - MFME: same hyperparams as E2b's encoder (d_model=256, graph_layers=2,
    temporal_layers=4 via `causal_transformer`, slot_z=12, the +`root_state`
    slot; structured tokenizer). MFME's `mu_head` / `logvar_head` emit
    per-slot mu/logvar with width slot_z=12.
  - MGE: defaults from `morphology_conditioned_retargeter.py:446-481`
    (`URDF_FEATURE_DIM=21`, d_model=256, num_heads=8, num_graph_layers=2,
    `max_hops=8`, additive hop+same-slot biases, CLS token).
  - CMAD: defaults from `:594-627` (d_model=256, decoder_graph_layers=2,
    decoder_temporal_layers=2, `_SoftSlotCrossAttention` with bias init `+1`
    on diagonal and root column).
- **Data:** same as E2b — AMASS subset retargeted to G1 via GMR. Same train/val
  split. Same `--window 60 --batch-size 16`.
- **Loss recipe:** the **E2b recipe verbatim** from
  `checkpoints/e2b_sz12_baseline/run_config.json`:
  - FK action recon (the dominant loss in E2b)
  - rotation chord (`--use-transform-loss --transform-loss-rot-weight 1.0`)
  - GMR FK target (`--fk-target-from-gmr`)
  - body_plane (already gradient-guarded; weight 1000 stays for parity with
    E2b; flip to 200 only if Stage A also validates the rebalance separately)
  - KL with `--kl-weight 1e-5` summed over (num_slots+1)*slot_z = 84 dims
- **Init from E2b:** load `e2b_sz12_baseline.pt` with the new
  shape-mismatch-filter loader (`train_graph_latent.py:1943-1990` — already
  exists). Map:
  - E2b `tokenizer.*` → MFME `tokenizer.*` (same `SkeletalJointTokenizer`)
  - E2b `encoder.*` → MFME `encoder.*` (same `GraphTemporalEncoder` with
    causal=True)
  - E2b `mu_head_slot.*` / `logvar_head_slot.*` → MFME `mu_head` /
    `logvar_head` (shape may differ; see §4 table)
  - Everything else: random init, expected.
- **MFME freeze policy in Stage A:** **trainable** (no `--encoder-frozen`).
  Reason: we want a clean answer to "does the new decoder, learning from a
  warm-started encoder, match E2b" — not "does the new decoder learn off a
  frozen encoder it has never co-adapted with."
- **Schedule:** 8 epochs, same LR (`2e-5`), warmup, dropout as E2b.

### 2.2 Acceptance — Stage A is "passed" iff

1. **Quality:** best val `l2m ≤ 0.090` (within 12% of E2b 0.0804). Soft pass
   if `≤ 0.100` and the 4-panel renders are visually comparable to E2b.
2. **Streaming bit-stability:** end-to-end past-actions stable when future
   perturbed, max|Δ| `< 1e-4` (same probe as `realtime_streaming_test.py`).
   Required because MFME inherits E2b's causal encoder and CMAD must not leak
   the future — verify the `_SoftSlotCrossAttention` and `temporal_blocks` in
   CMAD respect causality. CMAD's per-frame self-attention is fine
   (no temporal mixing inside); `temporal_blocks` are `TemporalConvBlock` —
   instantiate with `causal=True` (already supported in
   `graph_retarget_latent.py:707-733` after the E1 patch).
3. **No NaN:** loss never goes NaN for 8 epochs. If body_plane weight 1000
   reproduces the E2b loss balance, this should already hold (the gradient
   guard is in place).
4. **Init proven non-trivial:** ablation with random-init MFME (no E2b
   warm-start) reaches val `l2m ≤ 0.110` within 8 epochs. If it does, the
   warm-start is not load-bearing — note it. If it does not, the warm-start is
   doing real work and Stage B/C must preserve it.

### 2.3 Failure modes and what they mean

| Symptom | Likely cause | Action |
|---|---|---|
| val l2m plateaus at ≥ 0.13 | CMAD's slot-aware cross-attention under-routes | Initialise `slot_pair_bias` more aggressively (eg +2 on diagonal); re-train |
| NaN within first epoch | KL collapse or body_plane explosion | Drop body_plane to 200 (already-pending rebalance); apply logvar clamp from NaN handoff |
| Streaming probe leaks (max\|Δ\| > 1e-3) | CMAD `temporal_blocks` defaulted to acausal | Re-instantiate with `causal=True`; smoke + DLC again |
| Random-init reaches same val l2m as warm-start | MFME warm-start contributes nothing | Either remove the warm-start to simplify, or investigate why E2b's encoder doesn't help (probably MFME shape doesn't match → silent shape-mismatch drop) |

### 2.4 Stage A is a hard gate

If Stage A fails on quality (val l2m > 0.10 after 8 epochs and renders are
visibly worse than E2b), do not proceed to Stage B. Either:
- Diagnose and fix CMAD/MGE (most likely culprit: `_SoftSlotCrossAttention`'s
  default slot bias under-weights the assigned slot for G1's specific
  DoF → slot mapping), or
- Fall back to the H1-2 spec's per-robot rebuild path; the universal-decoder
  ambition waits for a different architecture.

The user's explicit instruction: *"first stage we should not rush to integrate
multi robot configuration training. Verify the G1 original convergence first
and see if it can reconstruct motions like E2 and T4."*

---

## 3. The morph-free architecture

This section recapitulates what is already in
`morphology_conditioned_retargeter.py`, with line refs, so the reader does
not need to re-derive. No new architecture is proposed here.

```
                       SMPL-H pose (B, T, 21, 3) + root (B, T, 9) + β (B, 16)
                                          │
                                          ▼
                ┌─────────────────────────────────────────────┐
                │ MorphologyFreeMotionEncoder (MFME)          │  :322-431
                │  - SkeletalJointTokenizer (per-slot)        │
                │  - GraphTemporalEncoder (causal in Stage A) │
                │  - mu_head / logvar_head                    │
                │  outputs: z (B,T,z_dim), graph_hidden       │
                │           (B,T,6,d), slot_latents, mu, lv   │
                └─────────────────────────────────────────────┘
                                          │     z, graph_hidden, part_mask
       robot_batch (per-DoF feats,        │
       slot assignment, hop matrix,       ▼
       control mode, padding)──▶ ┌────────────────────────┐
                                 │ MorphologyGraphEncoder │  :438-528
                                 │  - feature_proj (MLP)  │
                                 │  - slot/control embed  │
                                 │  - 2 GraphormerLayer   │
                                 │    + hop & same-slot   │
                                 │    additive bias       │
                                 │  - CLS token           │
                                 │  outputs: m_per_dof    │
                                 │  (B,K,d), m_cls (B,d)  │
                                 └────────────────────────┘
                                          │     m_per_dof + z + dof_pos_embed
                                          ▼
                ┌─────────────────────────────────────────────┐
                │ CrossMorphologyActionDecoder (CMAD)         │  :585-686
                │  1. _SoftSlotCrossAttention(q → slot_hid)   │
                │     bias: +1 on (assigned, target) diagonal │
                │     +1 on (assigned, root) column           │
                │  2. GraphormerLayer × decoder_graph_layers  │
                │     hop + same-slot bias                    │
                │  3. TemporalConvBlock × decoder_temporal_   │
                │     layers (causal=True in Stage A)         │
                │  4. action_head: per-DoF scalar             │
                │  outputs: actions (B, T, K), padding=0      │
                └─────────────────────────────────────────────┘
```

Compared to the production `UnifiedLatentRetargeter.latent_action_decoder`
(a `RobotGraphActionDecoder` at `graph_retarget_latent.py:813-1004`), the
**critical structural change** is:

| Production decoder | CMAD |
|---|---|
| `dof_embed = nn.Embedding(num_actions, d_model)` (fixed K) | `m_per_dof = MGE(robot_batch)` (variable K, URDF-derived) |
| Robot edges baked at construction (`robot_dof_edges` arg) | `hop_matrix` from `robot_batch`, additive bias per layer |
| Action head: `Linear(d_model, num_actions)` (fixed K) | Per-DoF scalar head: shared `Linear(d_model, 1)` over K tokens |
| `residual_head` of shape `[num_actions]` | None (no residual path) |

The fixed-K parameters in the production decoder are exactly the parameters
that cannot transfer across robots. CMAD has none of them.

### 3.1 What MFME freezing actually means

In Stage A, MFME is trainable so the encoder can co-adapt with CMAD. Once
Stage A converges, **MFME is frozen for Stages B/C/D** (low-LR unfreeze in
Stage D optional). The freeze prefixes for `MotionLatentRetargeter` (the
top-level orchestrator at `:693-836`) are:

```python
ENCODER_FROZEN_PREFIXES_MORPH = (
    "mfme.tokenizer.",
    "mfme.encoder.",
    "mfme.slot_projector.",
    "mfme.mu_head.",
    "mfme.logvar_head.",
)
```

These are different from the production trainer's `--encoder-frozen` prefixes
(which target `UnifiedLatentRetargeter`'s slot-z `mu_head_slot.` /
`logvar_head_slot.`, plus `tokenizer.` / `encoder.` / `root_embed.` /
`human_decoder.` / `slot_projector.` / `ref_base_height` — see
`train_graph_latent.py:2007-2018`). Treat them as a parallel CLI flag
(`--mfme-frozen`) in the new trainer rather than overloading `--encoder-frozen`.

---

## 4. Reusable-vs-non-reusable parameter table (E2b/T4 → MotionLatentRetargeter)

The H1-2 spec asks "can the encoder transfer?" This table asks "for each named
module in E2b and T4, what is its fate when initialising
`MotionLatentRetargeter`?"

| Source module (E2b / T4) | Target module | Reusability | Notes |
|---|---|---|---|
| `tokenizer.*` (SkeletalJointTokenizer) | `mfme.tokenizer.*` | **Reusable directly** | Same class, same args (`num_human_joints=21`, beta_dim=16, root_dim=9, structured slots, joint_geometry_dim=0, etc.). Verify with state-dict key equality. |
| `encoder.*` (GraphTemporalEncoder with `causal=True` for E2b) | `mfme.encoder.*` | **Reusable directly** | Same class. Stage A inherits E2b's causal flag verbatim. |
| `slot_projector.*` | `mfme.slot_projector` | **Reusable directly** | Both are `Sequential(LayerNorm, Linear(d_model, slot_latent_dim))`. |
| `mu_head_slot.*` / `logvar_head_slot.*` (per-slot, output shape `[num_slots, slot_z]`) | `mfme.mu_head` / `mfme.logvar_head` (global pooled, output shape `[z_dim]`) | **SHAPE MISMATCH — partial reuse only** | MFME's heads emit a global `z`, not per-slot. Either (a) reshape E2b's per-slot heads' input/output to match (init `mfme.mu_head.weight` by averaging across slots), or (b) keep MFME's per-slot heads (recommended; see §4.1) and load E2b directly. Decide before Stage A starts. |
| `root_embed.*` | none (MFME does not have a top-level root_embed; root is fused inside the tokenizer) | **Do not reuse** | Drop silently. |
| `human_decoder.*` (SMPL-H reconstruction head) | none (MotionLatentRetargeter does not have a SMPL-H reconstruction path) | **Do not reuse** | Decide whether to ADD a `human_decoder` to MFME for the cycle-consistency aux loss (§6). If yes, then this is **reusable directly** under a new prefix. |
| `ref_base_height` (buffer) | `mfme.ref_base_height` (if added) | Reusable if MFME exposes it | Currently MFME does not. Add as a non-persistent buffer if you keep root-height loss. |
| `latent_action_decoder.robot_dof_feature_proj.*` (per-DoF feature projector) | `mge.feature_proj.*` (first `Linear(F, d_model)` only) | **Initialize only, partial reuse** | Production projector is `Linear(21, d_model)`; MGE's `feature_proj` is a 2-layer MLP. Init the first layer's weight; leave the rest random. Probably not worth it. **Skip.** |
| `latent_action_decoder.graph_blocks.*` | `cmad.graph_layers.*` | **Initialize only** | Production blocks are `GraphTokenBlock` (`graph_retarget_latent.py:167-192`); MGE/CMAD use `GraphormerLayer` (different module). Same shape for `qkv` / `proj` / `norm1` / `norm2` / `ffn` only if you implement both with identical layer signatures — they do not (GraphTokenBlock has separate q,k,v; GraphormerLayer has fused qkv). **Random init.** |
| `latent_action_decoder.cross_attn.*` / `cross_norm.*` / `context_proj.*` | none (CMAD uses `_SoftSlotCrossAttention` with different bias) | **Do not reuse** | Different module. |
| `latent_action_decoder.z_slot_embed.*` / `root_slot_embed.*` | none | **Do not reuse** | Production decoder reads per-slot z directly via these embeds; CMAD reads `m_per_dof + z_proj(z)` where `z` is global. |
| `latent_action_decoder.beta_embed.*` | none | **Do not reuse** | CMAD does not consume beta directly (β enters via the encoder). |
| `latent_action_decoder.dof_embed.*` (shape `[num_actions, d_model]`) | none | **Do not reuse — by design** | This parameter is the G1-specific entrypoint we are removing. |
| `latent_action_decoder.temporal_blocks.*` | `cmad.temporal_blocks.*` | **Reusable directly** | Same `TemporalConvBlock` class, same `d_model`. Set `causal=True` to match Stage A's streaming. |
| `latent_action_decoder.head.*` (output `Linear(d_model, num_actions)`) | `cmad.action_head.*` (output `Linear(d_model, 1)`) | **Do not reuse** | Output dim differs structurally. |
| `residual_head.*` (shape `[num_actions]`) | none | **Do not reuse — by design** | No residual path in CMAD. |
| `frame_model.*` (PoseTransformer base) | none | **Do not reuse — by design** | No teacher base in `MotionLatentRetargeter`. If a teacher path is needed later, add it as a separate per-robot module. |
| `root_height_head.*` | none in MFME today | **Do not reuse** | Add if you need root-height loss; otherwise drop. |
| `world_head.*` (T4/E2b only if `--world-aux-weight>0`) | none | **Do not reuse** | Off in E2b; skip. |
| `spectral_aux_head.*` (off in E2b) | none | **Do not reuse** | Off in E2b. |
| **T4 only:** `block_compressor.*` / `block_upsampler.*` | (Stage E) `mfme.block_compressor.*` / `mfme.block_upsampler.*` | **Reusable directly (in Stage E)** | If you port T-series to MotionLatentRetargeter, the block-causal toolkit transfers cleanly. **Stage E only — out of scope until A/B/C succeed.** |

### 4.1 The mu/logvar shape question (decision required before Stage A code)

MFME as-shipped (`morphology_conditioned_retargeter.py:398-399`) emits one
global `(B, T, z_dim)` mu/logvar by `_masked_mean`-pooling across slots. E2b
emits per-slot `(B, T, num_slots+1, slot_z)`. Two paths:

**Option A — keep MFME global mu/logvar.** Cleaner CMAD interface (`z_proj`
expects a flat vector). E2b heads cannot transfer; lose the warm-start of
the bottleneck layer (small parameter share, but psychologically important).

**Option B — port E2b's per-slot heads into MFME, expand CMAD to consume per-slot z.**
Direct E2b warm-start on the bottleneck. CMAD's `z_proj` becomes
`PerSlotGather + Linear` or a per-slot scatter into the DoF queries. More
invasive but architecturally consistent with E2b's per-slot latent.

**Recommendation:** **Option B**, because it preserves what makes E2b's latent
compact (84 dims/frame) and gives CMAD a per-slot key already. Specifically:
- MFME outputs `z_slots (B, T, 7, slot_z=12)` instead of `z (B, T, z_dim)`.
- CMAD's per-DoF query construction changes from
  `q = m_per_dof + z_proj(z) + dof_pos_embed` to
  `q = m_per_dof + z_slot_lookup(z_slots, slot_assignment) + dof_pos_embed`
  where `z_slot_lookup` gathers the per-DoF slot's z and projects it.
- `_SoftSlotCrossAttention`'s keys/values become a concatenation of
  `graph_hidden` and `z_slots` so per-slot z stays visible after cross-attn.

This is implementable in <100 LoC inside `morphology_conditioned_retargeter.py`.
It IS a code change for Stage A. Document the decision in
`MORPH_LATENT_VS_MUJICA_COMPARISON.md` afterwards.

---

## 5. Staged training curriculum (A → E)

### Stage A — G1-only validation gate (§2 above)

- Data: G1 only, full AMASS+GMR (same split as E2b)
- Model: MotionLatentRetargeter, MFME trainable, MGE+CMAD random or
  warm-started per §4
- Pass condition: val l2m ≤ 0.090 in 8 epochs, streaming probe bit-stable,
  no NaN
- **Hard gate. If it fails, stop and diagnose.**

### Stage B — add small support sets from other robots

- Data: G1 (full) + H1-2-handless (small, ~1-2h of motion) + GR1 (small).
  Use existing GMR exports if present; if not, generate them for a small clip
  set per robot.
- Sampling: **oversample support robots** — make each batch contain ≥1 robot
  that isn't G1, even though G1 dominates the dataset. Implementation:
  per-batch round-robin over robots, not uniform-by-clip-count sampling.
- MFME: **frozen**.
- MGE + CMAD: trainable.
- Init: from Stage A's best ckpt.
- Epochs: 4-6.
- Pass: per-robot val l2m within 1.5× of single-robot G1 val l2m (Stage A).

### Stage C — heads/adapters-only few-shot for a new robot

- Data: G1 (no new data) + tiny support set for a brand-new robot (eg
  Fourier GR1 if not in Stage B; eg OpenLoong v3 — both YAMLs exist in
  `humanoid_cfg/`).
- MFME + MGE + most of CMAD: frozen.
- Trainable: CMAD's per-DoF scalar `action_head`, the new robot's MGE feature
  projection on the (already present) MGE feature_proj, and the
  `_SoftSlotCrossAttention.slot_pair_bias` parameter (rebroadcast or
  per-robot fine-tune).
- Epochs: 2-4.
- Pass: visual quality on 4-panel renders for the new robot; val l2m within
  2× of G1 baseline (acceptable degradation for tiny-data adaptation).

### Stage D (optional) — low-LR encoder unfreeze

- Triggered only if Stage B/C show the latent has drifted away from MFME's
  human-motion structure (diagnosable by: pre-Stage-A MFME reconstruction MSE
  on AMASS vs post-Stage-B; if it grows >2×, the latent specialised).
- MFME unfreeze at 0.1× the CMAD LR.
- Add a regularising loss: `λ · MSE(MFME(pose_aa)_z, z_anchor)` where
  `z_anchor` is the frozen-MFME baseline z. Pins the latent to its origin.
- Epochs: 2-4.

### Stage E (optional, far future) — T-series port

- Wrap MFME's encoder with the block-causal toolkit
  (`block_causal_compress.py` — already exists and unit-tested):
  - `BlockCompressor` after `GraphTemporalEncoder`
  - `BlockCausalUpsampler` before CMAD reads `graph_hidden`
- Preserves the bottleneck semantics: per-frame `graph_hidden` does NOT
  bypass the clip-level latent.
- The T4 decoder is currently acausal. For Stage E, instantiate CMAD's
  `temporal_blocks` with `causal=True` from the start (no legacy ckpt to
  preserve).
- **Out of scope until A/B/C succeed.** This is a stretch goal.

---

## 6. Loss recipe

Stage A: inherit E2b's recipe verbatim. Listed for explicitness.

```
L_total = λ_action_recon * L_action_recon(actions, gmr_target)
        + λ_rot_chord  * L_transform_rot(actions, gmr_target)        # weight 1.0
        + λ_body_plane * L_body_plane(body_forward_vector)            # weight 1000 (gradient-guarded)
        + λ_foot_l2    * L_foot_l2(left_foot, right_foot)             # weight 1000 (gradient-safe — see [[project-nan-rootcause]])
        + λ_kl         * KL(mu, logvar)                                # weight 1e-5, summed over (num_slots+1)*slot_z
```

Stage B: add a per-robot weighting term that normalises K (DoF count)
across robots so high-K robots don't dominate the gradient. Use
`masked_action_l2` (`:842-858`) which already does this normalisation.

Stage D (if triggered): add `λ_z_anchor * MSE(z, z_anchor)` to pin MFME.

**Open items (deferred):** cycle-consistency loss
(`MORPHOLOGY_CONDITIONED_LATENT_PROPOSAL.md §3 S4`), free-bits KL floor
(`kl_divergence_loss(..., free_bits=...)` already implemented at `:861-872`).
These are not needed in Stage A; revisit after B/C.

---

## 7. Acceptance / smoke tests

### 7.1 Existing tests we leverage (already green; do not break)

- `GBC/tests/test_morphology_conditioned_retargeter.py` (479 lines, 9 classes):
  - `TestRobotSpec` — RobotSpec construction
  - `TestMFMEStandalone` — MFME runs without a robot
  - `TestMGEStandalone` — MGE runs without motion
  - `TestCMADStandalone` — CMAD runs
  - `TestEndToEnd` — full forward
  - `TestGradientFlow` — backward + step
  - `TestLossHelpers` — `masked_action_l2`, `kl_divergence_loss`,
    `latent_smoothness_loss`
  - `TestRealURDFIntegration` — uses RobotKinematics + real URDF
  - `TestParamCountExperiment` — verifies param count under expected config
- `GBC/tests/test_causal_layers.py` (5/5) — causal `TemporalConvBlock` /
  `GraphTemporalEncoder` (CMAD's `temporal_blocks` re-use these)
- `GBC/tests/test_init_ckpt_shape_filter.py` (existing) — shape-mismatch
  loader correctness (will exercise E2b → MFME load)

### 7.2 NEW tests to add for Stage A

```
GBC/tests/test_motion_latent_retargeter_g1_load.py   # NEW
```

| Test | What it asserts |
|---|---|
| `test_e2b_loads_into_mfme_with_expected_drops` | Load E2b state-dict into `MotionLatentRetargeter`; assert: `mfme.tokenizer.*` 100% loaded; `mfme.encoder.*` 100% loaded; `mfme.mu_head.*` shape-dropped (Option A) OR shape-matched (Option B per §4.1 decision); CMAD entries all missing (random init); residual/world/spectral/frame_model all skipped |
| `test_g1_robot_spec_round_trip` | `build_robot_spec_from_kinematics(rk_g1)` → 29 DoFs → `batch_robot_specs([spec])` → `MGE(...)` produces `m_per_dof.shape == (1, 29, d_model)` with no NaN; `dof_padding_mask` all-False |
| `test_forward_two_robots_same_z` | Build two `RobotSpec`s for G1 (full) and a G1-subset (sliced; eg 23 DoFs). Encode SAME human motion with both. `mfme(...)` output `z` must be **identical** (morph-free). Assert `torch.allclose(z_full, z_sliced, atol=1e-6)`. **This is the structural morph-freeness test.** |
| `test_streaming_causality_cmad` | Build MotionLatentRetargeter with `causal=True` everywhere. Perturb pose at frame T-1. Assert all output actions at frames <T-1 are bit-stable (max\|Δ\| < 1e-4). Mirrors `realtime_streaming_test.py` at unit-test scale. |
| `test_padded_dofs_are_zeroed` | Build a `RobotSpec` with K=29 (G1) but pad to K_max=40. Forward. Assert `actions[:, :, 29:].abs().max() == 0`. |

Run before any DLC submit. Target: all 5 pass.

### 7.3 Tiny-data Stage-A smoke (local, gate before DLC)

```
scripts_phaseA/smoke_morph_stageA_local.sh    # NEW (mirror of smoke_e1_local.sh)
```

- `--max-files 16 --epochs 2 --batch-size 4`
- `--init-ckpt checkpoints/e2b_sz12_baseline/e2b_sz12_baseline.pt`
- Single GPU, ~10 min wall.
- Pass: loss strictly decreases, no NaN, val l2m at epoch 2 ≤ ep1 val l2m.

### 7.4 G1-only DLC submit script (Stage A)

```
scripts_phaseA/submit_morph_stageA_dlc.sh     # NEW
```

- One cell: `--cfg unitree_g1.yaml`, 8 epochs, BS=16, WINDOW=60, STRIDE=30,
  LR=2e-5 — same as E2b.
- Job name: `gbc_morph_stageA_g1_0603`.

---

## 8. Code changes (the smallest set that unlocks Stage A)

Do NOT do a full architecture refactor. Three surgical changes:

### 8.1 Add a Stage-A trainer entry point

Two options:
- **Option (a)** — extend `train_graph_latent.py` with a
  `--model-arch {unified, motion_latent}` flag. Pro: shared CLI, shared
  data pipeline. Con: bloats an already-large file (147KB).
- **Option (b)** — new `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_motion_latent.py`,
  copying the data pipeline and loss machinery from `train_graph_latent.py`,
  but instantiating `MotionLatentRetargeter`. Pro: keeps the production
  trainer untouched (no regression risk for E2b/T4 retrain). Con: code
  duplication; some.

**Recommend Option (b).** Justification:
- The production trainer is a known-good artefact running real DLC jobs.
- Stage A is exploratory; if it fails we throw the trainer away.
- The data pipeline (`Dataset`, `Sampler`, AMASS loaders) is the bulk of the
  shared code; factor that out only if Stage A succeeds.

Action: a follow-up plan should specify the exact functions to copy. This
spec just commits to the trainer existing.

### 8.2 Patch `morphology_conditioned_retargeter.py` for Option B mu/logvar (§4.1)

Lines to change (~80 LoC total):
- `:398-399` — replace `mu_head` / `logvar_head` with per-slot heads
  `mu_head_slot` / `logvar_head_slot` that output `(B, T, num_slots+1, slot_z)`.
- `:418-431` (forward) — replace `pooled` and `mu/logvar` lines with per-slot
  versions; emit `z_slots` instead of `z`.
- `:594-686` (CMAD) — accept `z_slots` and gather per-DoF via
  `slot_assignment`. Adjust `q` construction.

Add unit test `test_motion_latent_retargeter_g1_load.py::test_forward_with_z_slots_shape`.

### 8.3 Build the G1 RobotSpec at runtime in the new trainer

```python
from GBC.utils.base.base_fk import RobotKinematics
from GBC.utils.data_preparation.morphology_conditioned_retargeter import (
    MotionLatentRetargeter, build_robot_spec_from_kinematics, batch_robot_specs,
)

rk = RobotKinematics(urdf_path=base_cfg["urdf_path"], ...)
g1_spec = build_robot_spec_from_kinematics(rk, name="unitree_g1")
robot_batch = batch_robot_specs([g1_spec])  # B=1, K=29
robot_batch = {k: v.to(device) for k, v in robot_batch.items()}
# At training time: repeat / expand robot_batch tensors across the batch dim
# (G1 same spec for every sample; for Stage B, sample per-robot per batch).
```

This is ~20 LoC inside the new trainer.

### 8.4 Do NOT delete the production trainer or UnifiedLatentRetargeter

Both stay. E2b / T4 / D4 ckpts must still load and run for: rendering,
streaming probes, the existing H1-2 cell, ablations. The two architectures
coexist until Stage A proves the new one matches the old.

---

## 9. Workflow at a glance

```
# Phase 0 — get to Stage A
1. §8.2 patch (z_slots in MFME/CMAD)
2. Add new tests (§7.2) — must pass
3. Add new trainer (§8.1 Option b) — must produce a checkpoint on local smoke
4. §7.3 local smoke — must show loss decrease
5. §7.4 DLC submit — 8 epochs, monitor

# Stage A acceptance (§2.2)
6. Best val l2m ≤ 0.090 → PASS, proceed to Stage B planning
   Otherwise → diagnose per §2.3, stop cross-robot work

# Phase 1 — Stage B / C / D / E
7-N. Plan each stage in its own follow-up doc, gated on Stage A pass
```

---

## 10. Inconsistencies and gaps caught during review

These are concrete drift items between current docs and current code; fix
them as a side-effect of writing Stage A code, or note them.

1. **`MORPHOLOGY_CONDITIONED_LATENT_PROPOSAL.md` §5 refactor checklist** (lines
   234-267) says "Delete `_build_robot_dof_edges`," "Rename file to
   `motion_latent.py`," "Rename class to `MotionLatentRetargeter`." None of
   these were done in the production trainer. `morphology_conditioned_retargeter.py`
   was added as a *parallel* file; `graph_retarget_latent.py` still has
   `_build_robot_dof_edges` (used by the production decoder; correctly so).
   **Action:** leave the proposal's "delete" items un-acted; they only apply
   if/when MotionLatentRetargeter REPLACES UnifiedLatentRetargeter, which is
   not the current plan.

2. **`MORPH_LATENT_VS_MUJICA_COMPARISON.md` §5** suggests a "fair comparison"
   path that runs the morph design on real data; that plan was never
   executed. Stage A in this doc effectively runs it.

3. **`morph_latent_experiments_REPORT.md`** reports synthetic-data convergence
   on a single-robot toy and a "morphology ablation (the central claim)" but
   without real-data numbers. None of its numbers are comparable to E2b/T4.

4. **`2026-06-03-cross-embodiment-h1_2-design.md` §7.3** describes the
   `--init-ckpt` shape-mismatch pre-filter as "Required loader change —
   INSUFFICIENT as-is." That change is **already in production** at
   `train_graph_latent.py:1943-1990`. The H1-2 spec is stale on this point.
   **Action:** in the H1-2 spec, mark §7.3 as "implemented" (link this doc).

5. **`CROSS_EMBODIMENT_HANDOFF.md` Phase 1** says "Add an `--encoder-frozen`
   (or similar) flag." The flag exists (`train_graph_latent.py:2527-2537`)
   along with `--freeze-graph-body` (`:2538-2549`) and the shape-mismatch
   pre-filter. The handoff is stale on this point. **Action:** add a note to
   the handoff pointing at this spec.

6. **MFME's `mu_head` shape** (`morphology_conditioned_retargeter.py:398-399`)
   pools across slots, dropping the per-slot bottleneck that makes E2b
   compact. §4.1 of this doc forces the decision before Stage A starts.

7. **CMAD's `temporal_blocks` default acausal.** `TemporalConvBlock` defaults
   `causal=False`. CMAD does not pass `causal=True`. For Stage A streaming
   correctness this MUST be wired explicitly:
   `TemporalConvBlock(d_model, dropout, causal=True)` at
   `morphology_conditioned_retargeter.py:620`. **Action:** add a `causal: bool`
   constructor arg to `CrossMorphologyActionDecoder`; default True for Stage A.

8. **`build_robot_spec_from_kinematics` BFS may misorder parent edges** for
   topologies where `RobotKinematics.get_dof_edges(include_root_edges=True)`
   contains the root clique (hip<->waist<->hip). G1 uses
   `--no-robot-dof-root-edges` in E2b, so the production decoder never sees
   those edges. **Action:** pass `include_root_edges=False` in
   `build_robot_spec_from_kinematics` to match production (or expose it as a
   kwarg).

9. **`humanoid_cfg/` has 8 YAMLs** (G1, G1-23, H1-2, H1-2-handless, GR1,
   OpenLoong v3, Turin G1, Turin V3) but only G1 and (planned) H1-2 are
   exercised. Stage B will need GMR exports for at least one of the others.
   Confirm `/cpfs/user/yaoyifei/datasets/amass_gmr_convert/` coverage before
   Stage B.

---

## 11. Risks and open questions

| Risk | Mitigation |
|---|---|
| Stage A val l2m plateaus 20% above E2b → the morph-free decoder is genuinely worse on a single robot | Falls back to the H1-2 spec's per-robot path. Universal-decoder ambition postponed. |
| `_SoftSlotCrossAttention` over-routes to wrong slot for G1's specific DoF→slot mapping | Init bias more aggressively; visualize attention weights; consider hard masking. |
| MFME warm-start from E2b is silently dropped (shape mismatch on mu/logvar) → "warm-start" is a no-op | §4.1 Option B avoids this. Add `test_e2b_loads_into_mfme_with_expected_drops` to make it visible. |
| Stage B robot-balanced sampling over-fits the support robots | Add per-robot val l2m to the dashboard; halt if G1 val l2m regresses >10% from Stage A. |
| Decoder graph-attention's hop bias misbehaves at K=29 (G1) since MGE was tested on synthetic K | `TestRealURDFIntegration` already covers this; rerun with G1's actual hop matrix and verify attention entropy is sane. |
| Stage E port (T-series) gates on Stage A success — risk of locking E2b as the only baseline forever | Acceptable. T4's edge over E2b (0.0801 vs 0.0804) is within noise. |

**Open questions for the next session:**

1. **§4.1 Option A vs Option B** — confirm Option B before code changes.
2. **Stage B robot list** — H1-2-handless + GR1 (both have YAMLs), or pick
   the easier one first?
3. **Should Stage A's CMAD be causal-from-scratch, or wire causal=True only
   when E2b weights load successfully?** Recommend always causal — there is
   no acausal baseline to preserve for the morph-free decoder.

---

## 12. Acceptance summary — the one paragraph

Stage A passes iff `MotionLatentRetargeter` trained on G1 only, MFME
warm-started from E2b (per §4.1 Option B), reaches val `l2m ≤ 0.090` in 8
epochs, streaming probe bit-stable, no NaN. If yes, the morph-free
architecture is real; proceed to Stage B with H1-2 / GR1 small support
sets. If no, fall back to the H1-2 spec's per-robot path and treat the
morph-free decoder as a research artefact, not a production direction.

---

## References

- `GBC/GBC/utils/data_preparation/morphology_conditioned_retargeter.py` —
  the morph-free model (already exists, untrained in production)
- `GBC/GBC/utils/data_preparation/MORPHOLOGY_CONDITIONED_LATENT_PROPOSAL.md` —
  architectural rationale (unchanged)
- `GBC/GBC/utils/data_preparation/graph_retarget_latent.py` — production
  `UnifiedLatentRetargeter`
- `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_graph_latent.py` —
  production trainer (do not modify in Phase 0)
- `GBC/docs/superpowers/specs/2026-06-03-cross-embodiment-h1_2-design.md` —
  H1-2 specific cell (still valid; this doc is its parent)
- `scripts_phaseA/CROSS_EMBODIMENT_HANDOFF.md` — session handoff (stale on
  some implementation points; this doc supersedes those)
- `GBC/outputs/MORPH_LATENT_VS_MUJICA_COMPARISON.md` — prior comparison
- `GBC/outputs/morph_latent_experiments_REPORT.md` — prior synthetic-data
  experiments
- `GBC/tests/test_morphology_conditioned_retargeter.py` — 9 test classes
  covering the morph-free design (all green)
- `checkpoints/e2b_sz12_baseline/{e2b_sz12_baseline.pt, run_config.json}` —
  Stage A init source
