# Morph-Descriptor Ablation — Status & Plan for Review

**Date:** 2026-06-26
**For:** Codex review of (a) results-so-far interpretation and (b) the proposed next-step plan.
**Companion docs:** design spec `2026-06-25-morph-descriptor-ablation-spec.md`; impl plan
`../plans/2026-06-25-morph-descriptor-ablation-plan.md`.

---

## 1. Goal & hypothesis (recap)

Make the cross-embodiment retargeter morphology-AWARE by feeding each robot's fit-derived
per-limb morphology descriptor into the **decoder** (encoder stays morph-free — no fit leak).
Hypothesis: this gives the decoder a human-shape-space prior the raw URDF graph lacks, improving
**GR3 zero-shot** (held-out morphology), especially root height (the documented sink failure).

**Central risk:** only **n=2 training morphologies** (G1, H1-2). A descriptor→behavior map fit on
2 points may memorize and fail to extrapolate to GR3.

---

## 2. Implementation status — DONE & verified

- `morphology_descriptor.py`: `bonelen` (8 SMPL-H bone lengths, ratio-to-neutral, D=8) + `betascale`
  (D=17). Tests 4/4. On real fits: G1 small (−0.12..−0.45), GR3 near-neutral, GR3>G1 all limbs.
- `MorphDescriptorAdapter` + MGE `node_bias` at the single chokepoint `encode_morphology`.
  **Zero-init** ⇒ warm-started model == morph-free baseline at step 0. Injection tests 7/7.
- Wiring **empirically proven** (zero-init means a no-crash smoke proves nothing, so proved by
  perturbing the adapter): production `forward` (used by `compute_losses`/`evaluate`) reads the
  pinned descriptor and changes output (add/both Δact 0.10 Δroot 0.29; add/cls_only Δact **0.00**
  root-only Δroot 0.27; node_aug Δact 0.15 Δroot 0.14). Inference ckpt-load
  (`render_gr3_zeroshot.build_model`) builds the adapter and loads its weights exactly.
- Trainers: per-robot descriptor from each robot's OWN fit; flags `--morph-descriptor-kind/-inject/-target`;
  warm-start safe (strict=False).
- Eval harness `scripts_phaseA/eval_gr3_zeroshot_morph.py`: GR3 zero-shot → root-z vs GR3 kinematic
  stand (0.87), foot ground-penetration via GR3 FK (xyzw root quat via scipy, unit-checked),
  action jerk/std. Seeded (forward has residual noise even at sample=False) → reproducible.
- DLC: `scripts_phaseA/submit_cotrain_morph_dlc.sh CELL=b0|add|addroot|nodeaug`. All cells
  warm-start from the **unified-G1 single-robot** ckpt (`unified_human_g1_0605`, 0.0836), 12 epochs,
  identical E2b recipe; only morph flags differ.

GR3's own SMPL-H fit (prerequisite) is done & wired (`fits_fourier_gr3/smplh/`, `fourier_gr3.yaml`).

---

## 3. Experiment status — 2 of 4 cells complete

| cell | descriptor / inject | status | ckpt |
|------|---------------------|--------|------|
| b0 (control) | none (morph-free) | **DEAD** — stalled at epoch 1, metrics 19 h stale | none |
| add | bonelen / add / both | **DEAD** — never wrote a byte (env/start hang) | none |
| addroot | bonelen / add / cls_only | DONE (12 ep) | `cotrain_morph_addroot_dlc_0625/models/cotrain_best.pt` |
| nodeaug | bonelen / node_aug / both | DONE (12 ep) | `cotrain_morph_nodeaug_dlc_0625/models/cotrain_best.pt` |

b0/add died from **transient DLC infra** (a GPU-quota race ran 2 first; the other 2 hung), not a
code bug: b0 has no adapter (identical to the known-good morph-free recipe) and the `add` cell ran
17 clean train steps in a local smoke. Two near-identical jobs succeeded.

---

## 4. Results so far

**Train/val (both completed cells stable, no NaN):**

| cell | G1 val l2m (ep12) | H1-2 val l2m | G1 train | H1-2 train |
|------|-------------------|--------------|----------|------------|
| addroot | 0.0889 | 0.1976 | 0.0617 | 0.0746 |
| nodeaug | 0.0894 | 0.1968 | 0.0605 | 0.0738 |

Reference (memory): morph-free baselines G1≈0.085, H1-2≈0.196 (the H1-2 kinematic floor). So G1 val
is **~0.004 higher** than the morph-free reference (small possible cost, but the matched control b0
is not yet available); H1-2 held at floor (no cannibalization).

**GR3 zero-shot (8 clips, `cotrain_epoch_12.pt`; GR3 kinematic stand z = 0.87 m):**

| cell | root_z mean | \|mean−stand\| | root_z min..max | penetration mean / max (m) | action_std |
|------|-------------|----------------|-----------------|----------------------------|------------|
| addroot | 0.502 | 0.368 | 0.000 .. 1.032 | 0.267 / 0.514 | 0.240 |
| nodeaug | 0.525 | 0.345 | 0.020 .. 1.057 | 0.240 / 0.417 | 0.239 |
| (ref) G1-only init ckpt | 0.025 | 0.845 | — | 0.66 | 0.295 |

---

## 5. Honest interpretation (for review)

1. **The descriptor cells do NOT close the morph gap.** Both still leave GR3's root ~0.35 m below
   its kinematic standing height on average and ~0.25 m of foot penetration. Better than the sunk
   G1-only init — but most of that gain is the cotrain itself, not the descriptor.
2. **The decisive comparison is impossible without b0.** b0 (matched morph-free cotrain) is the
   control that isolates the descriptor's marginal effect. It's dead. Comparing the descriptor cells
   to the G1-only init or to remembered baselines is not a clean A/B.
3. **GR3 zero-shot is unstable** — root_z spans ~0 .. ~1.05 across clips (bimodal: some sink, some
   float). The `mean` summary hides this; per-clip variance is the real story.
4. addroot ≈ nodeaug (nodeaug marginally better on both root-z and penetration), within 8-clip noise.

---

## 6. Open questions / risks I want reviewed

- **R1 — Warm-start confound.** All cells init from the **G1-only** ckpt, which is itself terrible at
  GR3. Is b0-vs-treatment from this init a clean test, or should all cells warm-start from a
  **morph-free cotrain** ckpt (so the GR3 baseline is already cotrain-level and the descriptor's
  marginal effect is isolated)? Note b0 *is* the morph-free cotrain, so the clean test = (resubmit
  b0) then compare; a separate cotrain warm-start would be circular.
- **R2 — Eval metric.** root_z mean is a poor summary of bimodal behavior. Propose adding: median,
  per-clip table, fraction-of-clips-stable (|root_z−stand|<0.1 AND pen<0.05), and **rendered GR3
  videos** (not yet produced) before any verdict. Is the penetration definition (lowest link world z
  via GR3 FK + GMR root quat) the right physical proxy, or should it use the foot links only +
  source-anchored stance?
- **R3 — n=2 generalization.** Is 2 morphologies simply too few for a descriptor→behavior map to
  extrapolate? If b0 ≈ treatments on GR3, the verdict is "descriptor redundant with the URDF graph
  at n=2 → negative result, defer to n≥3." Is that the right call, or is there a cheaper way to add
  morphologies (e.g., synthetic limb-scaled URDF variants) to test the hypothesis properly?
- **R4 — Zero-init adapter + 12 epochs.** The adapter starts at 0 and only the last layer gets
  gradient at step 0 (first layer gated by zero last-layer weight). Is 12 epochs enough for it to
  learn a non-trivial mapping, or is the descriptor under-trained?
- **R5 — G1 val +0.004.** Small but consistent across both cells. Real cost or noise? (b0 settles it.)

---

## 7. Proposed next-step plan (the part to review)

1. **Resubmit b0 + add** (dead cells) — required for the decisive comparison. Same scripts.
2. When all 4 land: run `eval_gr3_zeroshot_morph.py` on each **and render GR3 videos**; build the
   per-clip + stability-fraction view (R2).
3. **Decision (per design spec §6):** a cell "works" iff it beats b0 on GR3 (root-z + penetration +
   visual) without breaking G1/H1-2 val. If addroot≈add (root-only ≈ full) the win is root height →
   keep the cheap root-only form. If no cell beats b0 → negative result (R3).
4. Only if a cell beats b0: run the `betascale` descriptor-form + `film` injection follow-ups.

**Question for the reviewer:** is this plan sound, or should I change the warm-start (R1), the eval
metric (R2), or the morphology-count strategy (R3) before spending more DLC?

---

## 8. Continuation log - 2026-06-26 Codex

- Confirmed 0625 dead-cell DLC state:
  - b0 `dlc1ilaqyy667dkm`: `Failed`, wrote epoch-1 metrics through step 280, no checkpoint.
  - add `dlc1j59xqixqahlh`: `Failed`, wrote a zero-byte `metrics.jsonl`, no checkpoint.
- Resubmitted the two required matched cells with fresh 0626 save dirs:
  - b0 `dlc6lya6iuodsd9g`, job `gbc_cotrain_morph_b0_w60_b16_0626`,
    save dir `/cpfs/user/yaoyifei/gbc_runs/cotrain_morph_b0_dlc_0626`.
  - add `dlc7zw93es29z88e`, job `gbc_cotrain_morph_add_w60_b16_0626`,
    save dir `/cpfs/user/yaoyifei/gbc_runs/cotrain_morph_add_dlc_0626`.
- First poll after submit: both jobs were `EnvPreparing` at 2026-06-26T04:14Z and had not yet
  written files into their 0626 save dirs.

---

## 9. Continuation log - 2026-06-29 Codex

This section supersedes the stale status in sections 3-5 for `add` and `b0`; earlier sections are
kept as the original review snapshot.

### 9.1 DLC / run status

| cell | latest status | evidence |
|------|---------------|----------|
| b0 | still missing matched control | 0625 `dlc1ilaqyy667dkm` failed with exit 137 after writing epoch-1 train metrics through step 280; 0626 `dlc6lya6iuodsd9g` failed with exit 137 before metrics beyond zero-byte file. |
| add | DONE (12 ep) | 0626 `dlc7zw93es29z88e` succeeded; `cotrain_morph_add_dlc_0626/models/cotrain_best.pt` and epoch 1-12 ckpts exist. |
| addroot | DONE (12 ep) | unchanged from 0625. |
| nodeaug | DONE (12 ep) | unchanged from 0625. |

`b0` failure investigation:

- Both b0 DLC attempts ended as container SIGKILL/exit 137 with no Python traceback. Pod events only
  show `Stopping container pytorch`; no code-level exception was emitted.
- The 0625 b0 run reached normal context/model/warm-start/epoch0 validation and trained through
  step 280 before the 137. The 0626 b0 run was killed earlier during startup/import.
- A local minimal b0 smoke on 2026-06-29 completed context build for G1/H1-2, warm-start, epoch0
  GR3-independent validation, one tiny train epoch, checkpoint write, and `done`. This rules out a
  basic Python/config crash in `--morph-descriptor-kind none`.
- Interpretation: current evidence points to DLC/container SIGKILL rather than a b0 codepath bug.
  The matched control is still required for the decisive ablation.

Action taken: resubmitted b0 as 0629 job `dlc1jf6qyy9nf4gw`,
`gbc_cotrain_morph_b0_w60_b16_0629`, save dir
`/cpfs/user/yaoyifei/gbc_runs/cotrain_morph_b0_dlc_0629`. First poll: `EnvPreparing` with pod
`dlc1jf6qyy9nf4gw-master-0`; follow-up poll at DLC duration 255s was still `EnvPreparing`, and the
save dir had not been created yet.

### 9.2 Cotrain metrics comparison

Best-epoch validation:

| run | best epoch | mean val | G1 val | H1-2 val | G1 train | H1-2 train |
|-----|------------|----------|--------|----------|----------|------------|
| prior morph-free cotrain warmstart 0605 | 8 | 0.140933 | 0.087593 | 0.194274 | 0.041408 | 0.042396 |
| addroot 0625 | 7 | 0.140332 | 0.087692 | 0.192973 | 0.068369 | 0.081360 |
| nodeaug 0625 | 2 | **0.137909** | **0.084655** | **0.191163** | 0.113373 | 0.123534 |
| add 0626 | 4 | 0.140980 | 0.085975 | 0.195985 | 0.078424 | 0.089975 |

Epoch-12 validation:

| run | mean val | G1 val | H1-2 val | G1 train | H1-2 train |
|-----|----------|--------|----------|----------|------------|
| addroot 0625 | 0.143279 | 0.088918 | 0.197640 | 0.061690 | 0.074608 |
| nodeaug 0625 | 0.143067 | 0.089367 | 0.196768 | 0.060485 | 0.073762 |
| add 0626 | 0.144207 | 0.089382 | 0.199032 | 0.061167 | 0.074137 |

Readout:

- `node_aug` has the best cotrain validation among completed descriptor cells (best mean 0.1379),
  and it is also the only completed descriptor cell clearly better than the prior morph-free cotrain
  warmstart number on validation.
- `add/both` is not an improvement over the prior cotrain baseline on mean validation and is worse
  than `node_aug`. Its best epoch is 4; epoch 12 regresses.
- `addroot` is roughly baseline-level on cotrain metrics. Its training loss is lower by epoch 12,
  but validation does not improve accordingly.
- These are still not the decisive descriptor-vs-no-descriptor result because the matched b0
  control is missing.

### 9.3 GR3 zero-shot eval / render

Best checkpoints, 8 clips, GR3 kinematic stand z = 0.870 m:

| run | ckpt | root_z mean | \|mean-stand\| | root_z min..max | penetration mean / max | action_jerk | action_std |
|-----|------|-------------|----------------|-----------------|------------------------|-------------|------------|
| addroot | `cotrain_best.pt` | 0.537 | 0.333 | 0.035 .. 1.036 | 0.2660 / 0.5121 | 121.1537 | 0.2419 |
| nodeaug | `cotrain_best.pt` | **0.680** | **0.190** | 0.230 .. 1.116 | **0.1842 / 0.3285** | 128.4690 | 0.2597 |
| add | `cotrain_best.pt` | 0.564 | 0.306 | 0.021 .. 1.034 | 0.2869 / 0.4764 | 119.9265 | 0.2523 |

Epoch-12 checkpoints, 8 clips:

| run | root_z mean | \|mean-stand\| | root_z min..max | penetration mean / max | action_std |
|-----|-------------|----------------|-----------------|------------------------|------------|
| addroot | 0.502 | 0.368 | 0.000 .. 1.032 | 0.267 / 0.514 | 0.240 |
| nodeaug | 0.525 | 0.345 | 0.020 .. 1.057 | 0.240 / 0.417 | 0.239 |
| add | 0.501 | 0.369 | -0.038 .. 1.012 | 0.2738 / 0.4775 | 0.2460 |

Render files generated:

- add best:
  `/cpfs/user/yaoyifei/gbc_runs/cotrain_morph_add_dlc_0626/renders_gr3_morph_best_eval/A1_-_Stand_poses__compare.mp4`
  and
  `/cpfs/user/yaoyifei/gbc_runs/cotrain_morph_add_dlc_0626/renders_gr3_morph_best_eval/A10_-_lie_to_crouch_poses__compare.mp4`.
- add epoch12:
  `/cpfs/user/yaoyifei/gbc_runs/cotrain_morph_add_dlc_0626/renders_gr3_morph_eval/A1_-_Stand_poses__compare.mp4`
  and
  `/cpfs/user/yaoyifei/gbc_runs/cotrain_morph_add_dlc_0626/renders_gr3_morph_eval/A10_-_lie_to_crouch_poses__compare.mp4`.

Visual readout:

- `add/both` best can stand on the static clip, but remains slightly low
  (`model root z [0.829,0.861]` vs GMR `[0.861,0.867]`) and has visible leg/foot mismatch.
- `add/both` dynamic lie-to-crouch is still wrong: it is too high/too open compared with the GMR
  crouch and has bad contact geometry (`model root z [0.073,0.925]` vs GMR `[0.182,0.746]`).
- `add/both` epoch12 is worse than its best checkpoint on standing height
  (`[0.797,0.824]` vs GMR `[0.861,0.867]`) and remains wrong dynamically.
- Across completed descriptor cells, `node_aug` best is currently the strongest GR3 result. It
  preserves height and reduces penetration much better than `addroot` or `add`, but it still does
  not solve dynamic crouch/contact.

### 9.4 Current decision

Continue waiting for / monitoring b0 0629. Until that matched control completes, do not claim a
positive descriptor effect. The current completed-cell ranking is:

1. `node_aug`: best completed descriptor cell on both cotrain validation and GR3 zero-shot.
2. `addroot`: baseline-level cotrain, mediocre GR3; root-only is not enough.
3. `add/both`: completed but not better than `node_aug`; render confirms dynamic GR3 is still poor.
