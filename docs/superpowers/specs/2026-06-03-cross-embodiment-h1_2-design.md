# Cross-Embodiment H1-2 — Design Spec

**Date:** 2026-06-03
**Author:** session-2026-06-03
**Scope:** First cross-embodiment cell for the unified-latent retargeter.
**Predecessor:** `scripts_phaseA/CROSS_EMBODIMENT_HANDOFF.md`, [[project-realtime-baselines]], [[project-d-series-verdict]]
**Revision 2026-06-03 (post-codex review):** corrected DoF count 23→27, added URDF preflight (unnamed-material fix), added shape-mismatch pre-filter for ckpt load, dropped wrong fps==20 sanity check, added `--require-reference-actions`, resolved human_decoder trainable-claim conflict.
**Revision 2026-06-03b (post-user pivot):** restructured into a staged hierarchy — Stage 1 pure zero-shot via GNN graph-swap is now the **primary** test, not the fallback. Stage 2 = few-shot fine-tune of index-dependent heads only. Stage 3 = full encoder-frozen retrain (the original spec's plan, demoted to last-resort). Data prep scope reduced to a small AMASS subset (~200 clips) before any decision to scale up. Local training only — no DLC submit until/unless Stage 3 is reached. The fps caveat is removed: the dataloader's `target_fps=args.fps` (line 1544) already resamples on-the-fly, so 30 Hz GMR output is fine.

## 1. Goal — staged hierarchy

**Primary question (Stage 1):** can the *existing* G1-trained E2b decoder,
with its GNN structure **swapped** to H1-2's kinematic graph (and the
H1-2-specific `robot_dof_features` buffer), produce sensible retargeting
on H1-2 with **zero training**? This is the cleanest test of
"morphology-agnostic by construction."

**Secondary question (Stage 2, conditional on Stage 1 failure):** is the
gap closable by fine-tuning **only** the index-dependent layers
(`dof_embed`, `head.3`, `residual_head.0/7`) — i.e., the per-DoF I/O
projections — on a small AMASS subset, while keeping the GNN graph
blocks and the encoder frozen?

**Tertiary question (Stage 3, conditional on Stage 2 failure):** is the
gap closable by the full encoder-frozen decoder retrain (the
original-spec approach)?

Each stage is gated on the prior stage's verdict; the experiment stops
at whichever stage produces an acceptable result.

Target robot for all three stages: **Unitree H1-2 handless** (**27 DoF**:
2*6 leg + 1 waist + 2*7 arm; the "handless" name refers to absent hand
sub-joints, not absent wrist DoFs — wrists still carry roll/pitch/yaw).
It is the only candidate where URDF, GMR SMPL-X→robot IK config, and a
GBC_MUJICA humanoid YAML all already exist on this device, **but it
still requires a one-shot URDF preflight** (see §4.0) — the shipped URDF
has unnamed `<material>` tags that crash `urdf_parser_py`.

### 1.1 Why the staged ordering is informative

The `RobotGraphActionDecoder` receives per-DoF information via two
parallel paths (verified in `graph_retarget_latent.py` lines 894-960):

- `dof_embed[d]` — pure integer-index embedding. Position-meaningful
  only within a single robot's DoF ordering; **semantically
  meaningless across robots** (G1 index 0 is one joint, H1-2 index 0
  is a different one). Same for the final per-DoF projection layers
  (`head.3`, `residual_head.0/7`) and any enabled `world_head.*`.
- `robot_dof_feature_proj(robot_dof_features[d])` — FK-derived
  per-DoF features (axis xyz + body location + so on), projected by
  a Linear→GELU→LayerNorm. **The projection's weight shape depends
  only on the feature dim F, not on N_dof** — so it transfers as-is
  between robots that produce the same-F feature.
- `robot_dof_features` itself is a **non-persistent buffer**
  (`persistent=False`) — it lives outside the state_dict and is
  rebuilt from the new robot's FK at every model instantiation.

Architectural consequence: if the decoder has been trained to lean
heavily on `feature_token` (the projected `robot_dof_features`) and
less on `dof_embed`, then a graph-swap with index-dependent layers
re-initialized at random might still produce coherent motion — because
the semantically-meaningful path (`feature_token`) is preserved exactly.
This is what Stage 1 tests. Stage 2 tests the residual: if Stage 1 is
"motion-like but joint-misaligned," fine-tuning *only* the index
layers should close the gap fast. Stage 3 falls back to retraining the
graph blocks too.

Non-goal for this spec: multi-robot joint training, zero-shot to unseen
robots, the unified-decoder-with-morph-specific-GNN direction. Those are
Phase 2 (see §9).

## 2. Why H1-2 handless (not any other robot)

Survey of (URDF on disk) × (GMR SMPL-X IK config present) × (GBC_MUJICA humanoid
YAML present):

| robot                       | URDF | GMR smplx IK            | GBC_MUJICA YAML                   | ready? |
| --------------------------- | ---- | ----------------------- | --------------------------------- | ------ |
| unitree_g1                  | ✓    | smplx_to_g1.json        | unitree_g1.yaml                   | baseline (E2b) |
| **unitree_h1_2_handless**   | ✓ (URDF needs material-name preflight, §4.0) | smplx_to_h1_2.json | unitree_h1_2_handless.yaml | **yes after preflight** |
| unitree_h1_2 (with neck)    | ✓    | smplx_to_h1_2.json      | unitree_h1_2.yaml (stale path)    | path needs patch |
| unitree_h1                  | ✓    | smplx_to_h1.json        | — no YAML                         | needs YAML authoring |
| booster_t1 / booster_t1_29dof | ✓ | smplx_to_t1*.json     | — no YAML                         | needs YAML authoring |
| fourier_gr3                 | ✓    | smplx_to_gr3.json       | — only fourier_gr1.yaml (different generation) | needs YAML authoring |
| openloong                   | ✓    | — (TBD per GMR README)  | openloong_v3.yaml                 | GMR cannot retarget |
| turin_g1 / turin_v3         | ✗    | ✗                       | YAML exists                       | nothing wired |
| fourier_gr1                 | ✗    | ✗                       | YAML exists                       | nothing wired |

Conclusion: H1-2 handless is the only **near**-zero-authoring target. Adding
a second robot would cost ~1-2h per new GBC_MUJICA YAML (mapping_table,
flipper class, foot/lr labels, etc.). Deferred to Phase 2.

`unitree_h1_2_handless.yaml`'s `urdf_path` already points to
`/cpfs/user/yaoyifei/codespace/gbc/GMR/assets/unitree_h1_2/h1_2_handless.urdf`,
which exists. The `with-neck` h1_2 YAML points to a non-existent
`unitree_ros/h1_2_description/` and is **not** used by this cell.

Important caveat (codex review): the shipped H1-2 URDF has 29 `<material>`
tags total, but the per-link occurrences inside `<visual>` lack a `name=`
attribute (e.g. line 25, 49, 78, 107, …). `urdf_parser_py` (used by
`CachedTargetLinkKinematics` in the trainer's FK init) rejects unnamed
materials. §4.0 makes this a blocking preflight step.

## 3. End-to-end plan — staged

```
Preflight (§4.0): fix urdf <material> tags, produce parser-clean H1-2 URDF
   │
   ▼
GMR retarget a SMALL subset (~200 clips) → reference_actions_unitree_h1_2_small/
   │ (NOT full AMASS; full conversion deferred to Stage 3 if ever needed)
   │
   ├──► Stage 1 — Zero-shot graph-swap (§5)
   │      build new model w/ H1-2 dof_names/dof_edges (fresh init);
   │      load E2b ckpt with shape-pre-filter (§7.3.1) —
   │      kept: graph_blocks, cross_attn, robot_dof_feature_proj, encoder;
   │      dropped (random init): dof_embed, head.3, residual_head, world_head.
   │      No optimizer, no gradient steps. Forward over the 200-clip val
   │      split, compute l2m vs GMR ground truth, render 4-panel.
   │      DECISION GATE → if motion is coherent and val l2m < threshold T1:
   │        STOP, report zero-shot success.
   │      else continue to Stage 2.
   │
   ├──► Stage 2 — Few-shot heads-only fine-tune (§6)
   │      same shape-filtered model;
   │      FREEZE encoder + graph_blocks + cross_attn + robot_dof_feature_proj;
   │      TRAINABLE: dof_embed, head.3, residual_head.0/7, (optional) world_head.
   │      Train on the same 200-clip subset, ~5-10 epochs, single local GPU.
   │      DECISION GATE → if val l2m < threshold T2 within ≤10 epochs:
   │        STOP, report few-shot success.
   │      else continue to Stage 3.
   │
   └──► Stage 3 — Full encoder-frozen retrain (§7, original-spec plan)
          ONLY at this stage: expand GMR conversion to full AMASS.
          Then: --encoder-frozen + --allow-cross-module-init
          + shape-pre-filter, train decoder + heads end-to-end as in
          revision 1 of this spec. Local GPU first; submit to DLC only
          if local wall-clock is prohibitive.
```

Across all three stages, the encoder path (`tokenizer`, `encoder`,
`mu_head_slot`, `logvar_head_slot`) is frozen. The variable is what
**else** is frozen/trainable in the decoder.

## 4. Data prep — GMR retarget AMASS to H1-2

### 4.0 URDF preflight (BLOCKING — required before §4.1, §5, §7)

The H1-2 handless URDF at
`GMR/assets/unitree_h1_2/h1_2_handless.urdf` contains `<material>` tags
without a `name=` attribute (at least 29 occurrences inside `<visual>`
blocks). The trainer's FK init path
(`CachedTargetLinkKinematics` → `urdf_parser_py`) raises on these.

Two acceptable fixes:

1. **(Recommended) Generate a parser-clean copy.** Write a small one-shot
   script that reads the original URDF, assigns synthetic names
   (`mat_<linkname>_<index>` or just `unnamed_<i>`) to every nameless
   `<material>` tag, and writes the result to
   `GBC_MUJICA/assets_patched/unitree_h1_2/h1_2_handless.urdf`. Point
   `unitree_h1_2_handless.yaml` at the patched path. Keep the original
   untouched (it's a vendored asset from the GMR repo).
2. **(Acceptable) Edit `unitree_h1_2_handless.yaml`'s `urdf_path` to a
   manually-cleaned URDF** kept under `GBC_MUJICA/assets_patched/...`.

Acceptance: a stand-alone parse test passes —

```python
from urdf_parser_py.urdf import URDF
URDF.from_xml_file("<path/to/patched/h1_2_handless.urdf>")
```

— without raising. Add this as `GBC/tests/test_h1_2_urdf_parses.py` so
future asset refreshes catch regressions.

This step MUST land before any smoke or DLC run; otherwise the trainer
crashes during FK initialization, not at a step that produces an
interpretable error.

### 4.1 Inputs

- AMASS SMPL-X clips: `/cpfs/user/yaoyifei/datasets/AMASS_FULL` (same set G1
  was trained on).
- GMR repo: `/cpfs/user/yaoyifei/codespace/gbc/GMR`.
- GMR IK config: `GMR/general_motion_retargeting/ik_configs/smplx_to_h1_2.json`.
- Robot XML: `GMR/assets/unitree_h1_2/h1_2_handless.xml` (already
  wired in `ROBOT_XML_DICT["unitree_h1_2"]`).

### 4.2 Outputs

**Stage 1 + Stage 2 (small subset):**

- `/cpfs/user/yaoyifei/datasets/amass_gmr_convert/reference_actions_unitree_h1_2_small/`
- ~200 clips sampled from across the AMASS shards G1 was trained on, so
  the val split is comparable to G1's. Concretely: take the same shard
  list E2b used, sample uniformly, cap at 200. Convert minutes-not-hours.
- Subdir tree mirrors G1's (`ACCAD/...`, `BioMotionLab_NTroje/...`, etc.)
  so the dataloader's enumeration logic is unchanged.
- Each `.pt` file has the existing dict schema: `reference_actions [T, 27]`,
  `dof_names: List[str]` (**length 27**), `fps` (whatever GMR emits;
  typically ≈30 Hz — the dataloader's `target_fps=args.fps` resamples
  internally, no action needed), `source_path`, `source_amass_file`,
  `source_smplx_file`, `gmr_export`.

**Stage 3 (full subset), ONLY if reached:**

- `/cpfs/user/yaoyifei/datasets/amass_gmr_convert/reference_actions_unitree_h1_2/`
- Full AMASS shard list. Same schema as above. Hours of wall-clock.
- Do not generate this until Stage 2's verdict says "needed."

### 4.3 Procedure

1. Locate the script(s) that produced the G1 dataset. Candidates from
   `GMR/scripts/`:
   - `run_amass_gmr_convert_shards.sh` (shell driver, likely the entrypoint)
   - `smplx_to_robot_dataset.py` or `smplx_to_robot.py` (Python worker)
   - `amass_smplh_to_g1_gt.py` (older G1-specific)
   Use the same driver that produced
   `/cpfs/user/yaoyifei/datasets/amass_gmr_convert/reference_actions/`
   (inspect a sample `.pt`'s `gmr_export` field for the originating script
   if needed — the field stores the path the converter wrote to).
2. Run the converter with `--robot unitree_h1_2` (or whatever the driver's
   robot-selector flag is) and the output dir from §4.2. Reuse the same
   AMASS-shard list so the resulting `reference_actions_unitree_h1_2/`
   contains the same clips as G1's `reference_actions/` — this guarantees
   the train/val split derived later from the directory listing is
   apples-to-apples with G1's E2b training. If the driver exposes an
   `--expected-dofs` (or equivalent) safety flag, pass **27** to catch
   silent retargeting failures that would otherwise pad/truncate the
   action vector.
3. Sanity-check one output `.pt`:
   - `reference_actions.shape == (T, 27)`. **Not** 23 (the "handless" name
     refers to absent hand sub-joints; the wrist still has roll/pitch/yaw).
     **Not** 29 (that's G1).
   - `len(dof_names) == 27` and the names match
     `unitree_h1_2_handless.yaml`'s expected joints. If they don't, the
     decoder will compare against the wrong target ordering.
   - `fps` is finite. No specific value required — the dataloader's
     `target_fps=args.fps` (line 1544) resamples on-the-fly. G1's
     existing `.pt` samples report ≈29.96–30.0; training proceeded fine.
4. Wall-clock estimate:
   - **Small subset (200 clips):** order of minutes (Stage 1 + Stage 2).
   - **Full AMASS:** order of hours (Stage 3, deferred).

Open question for the implementation plan: which exact AMASS subset was used
for E2b's training (was it the full `AMASS_FULL/` tree or a filtered list)?
Recover from E2b's `run_config.json` or from `manifest.txt` if the trainer
emits one — needed to make the H1-2 shard list identical.

### 4.4 Failure modes to watch

- IK divergence on hard clips → empty/short `.pt` files. Existing G1
  conversion presumably already drops these; reuse whatever filter the G1
  pipeline uses.
- DoF naming mismatch between the GMR export (uses MuJoCo XML joint names)
  and the GBC_MUJICA YAML's `dof_names` (URDF order). If the lists disagree,
  add a reorder step in the dataloader rather than re-running GMR. Log the
  mapping for review.

## 5. Stage 1 — Zero-shot graph-swap (no training)

### 5.1 Operation

A standalone Python script (no training loop, no optimizer). One-shot run:

1. Read `unitree_h1_2_handless.yaml` and the **patched** URDF (§4.0). Build
   the H1-2 FK object (`fk = build_fk_from_cfg(...)`) — this gives
   `fk.num_dofs == 27`, `fk.get_dof_features() → (27, F)`, and the
   robot's `dof_edges`/`dof_names`.
2. Construct a fresh `UnifiedLatentRetargeter` **with H1-2's**
   `robot_dof_names`, `robot_dof_edges`, `robot_dof_features`. The
   constructor uses these to size `dof_embed`, `head.3`, `residual_head`,
   the GNN edge index, and the non-persistent `robot_dof_features`
   buffer — all at H1-2 dimensions from the start.
3. Load the G1 E2b checkpoint via the same loader code path used by
   training, with the **shape-pre-filter from §7.3.1 active**. Result:
   - **Loaded weights:** encoder path, `graph_blocks`, `cross_attn`,
     `robot_dof_feature_proj` (shape-independent of N_dof), and any
     other layers whose shape happens to match between G1 and H1-2.
   - **Re-initialized at random:** `dof_embed`, `head.3`, `residual_head.0`,
     `residual_head.7`, optional `world_head.*`, plus anything else the
     pre-filter drops. These end up at whatever the constructor's
     default init produced.
   - The encoder buffers (`mu_head_slot.*`, `logvar_head_slot.*`) load
     fine because their shapes only depend on `slot_z` and `d_model`,
     not on the new robot's DoF count.
4. `model.eval()`, no gradient, no optimizer.
5. Iterate the 200-clip val set. For each clip:
   - Run `model.forward(...)` to get predicted actions `[T, 27]`.
   - Compare against the GMR-converted reference actions for the same
     clip via the trainer's existing l2m metric.
   - Save predicted actions to disk for the renderer.
6. Aggregate `val l2m`, log per-clip stats, render the 4-panel
   comparison.

No new CLI flag is required to *implement* this; it lives entirely in
a new script `scripts_phaseA/zero_shot_h1_2.py`. The script imports the
trainer's loader helpers (`load_state_dict_with_shape_filter`,
`build_fk_from_cfg`) — these need to be exposed as importable functions
if they're currently inlined in `train_graph_latent.py`'s `main()`. If
inlining can't be cleanly factored, the script may instead invoke the
trainer with a new `--mode eval-only` short-circuit that runs steps
1-6 above and exits before optimizer construction.

### 5.2 Acceptance criteria (Stage 1)

A "zero-shot success" verdict requires ALL of:

- `val l2m` on the 200-clip H1-2 set is finite and **below threshold
  T1**. T1 is set during implementation by first running the same
  zero-shot script with a **scrambled** H1-2 graph (shuffle `dof_edges`,
  shuffle `robot_dof_features` rows) — that gives the "random GNN"
  baseline; T1 := 0.7 × scrambled-baseline. Beating this is the bar
  for "the GNN structure carries signal."
- 4-panel render shows a non-static, recognizable-as-human motion.
  Hard call; the verdict is recorded as one of: `coherent`,
  `motion-like but joint-misaligned`, `degenerate`.
- Streaming probe (per §11.4) passes: encoder is the same E2b causal
  path, decoder is per-frame, end-to-end should still be bit-stable.

If `val l2m < T1` **and** the render is `coherent`, STOP the
experiment and report Stage 1 success.

If `val l2m < T1` but the render is `motion-like but joint-misaligned`
(coordinated motion, wrong joints firing), proceed to Stage 2 — this is
exactly the case Stage 2 is designed to test (only the per-DoF I/O
mapping needs alignment).

If `val l2m ≥ T1`, proceed to Stage 2 regardless of the render.

### 5.3 Why this might work — and why it might not

**Pro:** The graph blocks operate on `(token = z_slot_proj + dof_embed +
feature_token + ...)`. If during G1 training the model learned to rely
primarily on `feature_token` (the FK-derived semantics) for per-DoF
identity, then a fresh H1-2 `feature_token` should slot in and the graph
attention should still produce coherent token interactions. The
random per-DoF output projection (`head.3`) will inject per-DoF noise,
but if the *direction* of the output (which joints to actuate together)
is determined upstream, only the *scale*/*sign* per DoF needs alignment
— and that's exactly what Stage 2 fixes.

**Con:** If G1 training entangled `dof_embed` and `head.3` with the
graph blocks (the most likely outcome — there's no regularizer pushing
the model toward semantic disentanglement), then random `dof_embed` +
random `head.3` will dominate, and the output will be incoherent
regardless of the graph blocks. In that case Stage 1 fails by design
and the experiment proceeds to Stage 2.

## 6. Stage 2 — Few-shot heads-only fine-tune

### 6.1 Operation

The same `UnifiedLatentRetargeter` instance built in Stage 1
(post-shape-filter load) is used. Freezing scheme:

- **Frozen** (no gradient): encoder path (`tokenizer.`, `encoder.`,
  `mu_head_slot.`, `logvar_head_slot.`) PLUS the graph-equivariant
  decoder body — specifically `latent_action_decoder.graph_blocks.*`,
  `latent_action_decoder.cross_attn.*`, `latent_action_decoder.cross_norm.*`,
  `latent_action_decoder.context_proj.*`,
  `latent_action_decoder.z_slot_embed.*`,
  `latent_action_decoder.root_slot_embed.*`,
  `latent_action_decoder.beta_embed.*`,
  `latent_action_decoder.robot_dof_feature_proj.*`,
  and any temporal-decoder modules inside `latent_action_decoder`.
- **Trainable** (the "heads"): `latent_action_decoder.dof_embed.*`,
  `latent_action_decoder.head.*` (all sub-layers — the per-DoF output
  MLP), `residual_head.*`, `world_head.*` (if enabled),
  `root_height_head.*`. These are exactly the layers re-initialized by
  the Stage 1 shape-filter, plus a couple of small heads downstream.

Implementation: a new CLI flag `--freeze-graph-body` on top of
`--encoder-frozen`. With both set, `train_graph_latent.py` extends the
frozen-prefix list to cover the additional `latent_action_decoder.*`
sub-modules listed above. The `--encoder-frozen` flag's behavior stays
as in §7.2 (no change to Stage 3 semantics).

```python
parser.add_argument(
    "--freeze-graph-body",
    action="store_true",
    default=False,
    help=(
        "On top of --encoder-frozen, also freeze the decoder's "
        "graph-equivariant body (graph_blocks, cross_attn, "
        "robot_dof_feature_proj, z/root/beta embed, context_proj, "
        "temporal_decoder if any). Trainable set becomes ONLY the "
        "index-dependent heads (dof_embed, head, residual_head, "
        "world_head if enabled, root_height_head). For Stage 2 "
        "few-shot cross-embodiment heads-only fine-tune."
    ),
)
```

### 6.2 Training settings (Stage 2)

- Reuse the 200-clip H1-2 subset from §4.2 (no full AMASS conversion
  yet).
- Loss recipe: see §8.
- Epochs: cap at 10 (few-shot bar — if it doesn't converge fast, the
  experiment moves on).
- Batch size: as large as a single local GPU fits at `window=60`
  (probably 16–32 on a 24 GB card; 64 on a 48 GB card).
- Optimizer: AdamW, `lr=2e-5` (same as E2b).
- No DLC submit; runs locally on a single GPU.

### 6.3 Acceptance criteria (Stage 2)

- `val l2m` reaches **threshold T2** within ≤ 10 epochs. T2 := 0.5 ×
  Stage-1 zero-shot val l2m, OR an absolute floor of 0.12 (chosen as a
  visually-coherent threshold for similar-morph robots; revisit after
  Stage 1's number lands).
- The training curve shows the loss decreasing monotonically over the
  first 3 epochs — Stage 2 is "few-shot" only if it converges fast; a
  slow-converging Stage 2 means the graph body needed adaptation too,
  which is Stage 3 territory.
- The 4-panel render quality crosses from
  `motion-like but joint-misaligned` (Stage 1) → `coherent`.
- Streaming probe still passes (decoder is per-frame; only its index
  layers changed).

If all four hold, STOP and report Stage 2 success. Else, proceed to
Stage 3.

## 7. Stage 3 — Full encoder-frozen retrain (`--encoder-frozen` flag)

This is the **fallback** stage. It assumes Stage 1 and Stage 2 both
failed to produce coherent H1-2 motion under their respective
trainable-set restrictions, and that the only remaining hypothesis is
"the graph body itself needs to adapt to H1-2 — index-only adaptation
is insufficient."

The implementation matches the original spec (revision 1), now scoped
explicitly to Stage 3.

### 7.1 New CLI flag (`--encoder-frozen`)

```python
parser.add_argument(
    "--encoder-frozen",
    action="store_true",
    default=False,
    help=(
        "After --init-ckpt loads weights, freeze the encoder modules "
        "(tokenizer, slot_embed, graph_blocks, temporal_encoder, "
        "mu_head_slot, logvar_head_slot). Decoder + DoF-shape heads remain "
        "trainable. Use for cross-embodiment transfer: train a new robot's "
        "decoder on top of a pre-trained encoder."
    ),
)
```

### 7.2 Freeze step

Insert after the existing `--init-ckpt` load block in `train_graph_latent.py`
(currently around line 1918-1948) and before the optimizer is constructed
(line ~1950).

Module-structure note (verified against
`GBC/GBC/utils/data_preparation/graph_retarget_latent.py`): the encoder
path lives as **separate attributes** on `UnifiedLatentRetargeter`, not
under a single `model.encoder` namespace. The slot-z heads
(`mu_head_slot`, `logvar_head_slot`) are part of the encoder path because
they project encoder hidden states to the latent. The decoder lives under
`latent_action_decoder.*` and contains its **own** `graph_blocks` —
critically, a bare `"graph_blocks"` prefix would freeze the decoder's
blocks too, breaking training. Use the qualified list below.

```python
if args.encoder_frozen:
    if not args.init_ckpt:
        raise ValueError("--encoder-frozen requires --init-ckpt.")

    # Verified against UnifiedLatentRetargeter (graph_retarget_latent.py).
    # All four are top-level model attributes; "encoder." covers
    # self.encoder.slot_embed / self.encoder.graph_blocks /
    # self.encoder.temporal_encoder by virtue of nested naming.
    frozen_prefixes = (
        "tokenizer.",
        "encoder.",
        "mu_head_slot.",
        "logvar_head_slot.",
    )

    frozen_param_count = 0
    frozen_param_names = []
    for name, param in model.named_parameters():
        if name.startswith(frozen_prefixes):
            param.requires_grad_(False)
            frozen_param_count += param.numel()
            frozen_param_names.append(name)

    emit_payload({
        "stage": "encoder_frozen",
        "frozen_prefixes": list(frozen_prefixes),
        "frozen_param_count": int(frozen_param_count),
        "frozen_param_sample": frozen_param_names[:10],  # for sanity
        "trainable_param_count": int(
            sum(p.numel() for p in model.parameters() if p.requires_grad)
        ),
    })
```

Modules that **stay trainable** (this list is for the unit test, not for
the freeze code):

- `latent_action_decoder.*` — the per-robot `RobotGraphActionDecoder`,
  including its own `graph_blocks` and the DoF-shape-dependent
  `robot_dof_feature_proj`.
- `world_head.*` (if `--no-world-head` is not set).
- `root_height_head.*`.
- `spectral_aux_head.*` (if enabled by `--spectral-aux-weight > 0` or
  `--causal-spec-aux-weight > 0`).

The existing `trainable_params = [p for p in model.parameters() if p.requires_grad]`
collection (line ~1950) automatically picks up the post-freeze trainable
set, so the optimizer needs no further change.

### 7.3 Interaction with `--allow-cross-module-init` — INSUFFICIENT as-is (shared with Stage 1, Stage 2)

**Codex review finding (verified against the loader code at lines 1918–1948):**
the current `--init-ckpt` block only filters by key-set membership (`missing
= model_keys - init_keys`, `unexpected = init_keys - model_keys`). It does
**not** compare tensor shapes for keys that exist in **both** the ckpt and
the new model. PyTorch's `load_state_dict(strict=False)` silently accepts
missing/extra keys but **still raises** on same-name-different-shape
tensors.

Going from G1 (29 DoF) → H1-2 (27 DoF), the following same-name keys exist
in both ckpts but have different last-dim shape (codex enumeration, to be
re-verified at implementation time against the actual state-dict diff):

- `frame_model.decoder.*` — PoseTransformer's per-DoF output projection.
- `latent_action_decoder.dof_embed.*` — per-DoF embedding lookup.
- `latent_action_decoder.head.3.*` — final DoF-projection layer of the
  decoder head MLP.
- `residual_head.0.*` and `residual_head.7.*` — first and last layers of
  the residual MLP (input dim and output dim both depend on N_dof).
- `world_head.*` — only if enabled (depends on the action-dim setting).

### 7.3.1 Required loader change — pre-filter by shape

Before calling `model.load_state_dict(init_state, strict=...)`, drop any
key from `init_state` whose tensor shape doesn't match the target
`model.state_dict()`'s shape for that key. Implementation (insert in
`train_graph_latent.py` right before the `effective_strict` check at line
~1923):

```python
model_state = model.state_dict()
shape_dropped = []
filtered_state = {}
for k, v in init_state.items():
    if k in model_state and tuple(v.shape) != tuple(model_state[k].shape):
        shape_dropped.append({
            "key": k,
            "ckpt_shape": tuple(v.shape),
            "model_shape": tuple(model_state[k].shape),
        })
        continue
    filtered_state[k] = v
init_state = filtered_state
```

Then expose `shape_dropped` in the existing `init_partial_load` payload
(line ~1937):

```python
emit_payload({
    "stage": "init_partial_load",
    "missing_keys": list(load_result.missing_keys),
    "unexpected_keys": list(load_result.unexpected_keys),
    "shape_dropped_keys": shape_dropped,   # NEW
    "requested_strict": bool(args.init_strict),
})
```

Effect: every DoF-shape-dependent tensor whose shape changed gets dropped
from the load and re-initialized from the freshly-constructed model
(random init, per the module's `__init__`). The filtered-out keys appear
in the run log as `shape_dropped_keys` for audit.

`--allow-cross-module-init` stays — it handles **new** decoder modules
(`latent_action_decoder.robot_dof_feature_proj.*` if it was absent in the
G1 ckpt) that show up as `missing`. The two mechanisms compose: shape
filter handles "same key, different shape," `allow-cross-module-init`
handles "new key entirely."

### 7.3.2 Acceptance for the smoke run (Stage 3)

After load, the `init_partial_load` payload should report:

- `shape_dropped_keys` is non-empty and includes (at minimum) entries from
  the codex list above (`frame_model.decoder.*`, `latent_action_decoder.head.3.*`,
  `residual_head.0.*`, `residual_head.7.*`). Exact keys may differ once
  observed against the live model; the smoke run is what makes them
  authoritative.
- `missing_keys` and `unexpected_keys` are within the existing whitelist
  (the `allowed_missing` list at line 1925), OR `--allow-cross-module-init`
  is explicitly passed and the missing keys all start with allowed
  prefixes.

### 7.4 Unit test

Add `GBC/tests/test_encoder_frozen.py`:

```python
def test_encoder_frozen_zero_grad():
    # Build small model with H1-2-ish dof config, load E2b ckpt with
    # --allow-cross-module-init equivalent, apply freeze, run one forward
    # + backward, assert grad is None or all-zero on encoder params and
    # non-zero on decoder/head params.
```

This guards against future encoder refactors silently un-freezing modules.

## 8. Loss recipe (Stage 2 + Stage 3)

Use the **rebalanced** recipe from `scripts_phaseA/submit_e2a_rebalanced_dlc.sh`
(approved per memory [[project-realtime-baselines]]), NOT the raw E2b recipe.
Reason: the raw E2b config silently has `foot_slide_weight=1.0` and
`action_smooth_weight=1.0` which are inert at that magnitude. Carrying the
gotcha into a cross-embodiment cell muddies the analysis ("did the encoder
generalize, or did one of the losses misbehave?").

Concretely, copy from `submit_e2a_rebalanced_dlc.sh`:

- `--body-plane-weight 200` (was 1000 in E2b)
- `--foot-slide-weight 50` (was 1.0)
- `--action-smooth-weight 50` (was 1.0)
- everything else: identical to E2b (`--temporal-module causal_transformer`,
  `--slot-z 12`, `--graph-layers 2`, `--decoder-context masked_graph_hidden`,
  `--decoder-root-slot-into-arms`, `--no-robot-dof-root-edges`,
  `--sample-latent`, `--use-transform-loss`,
  `--transform-loss-rot-weight 1.0`, `--fk-target-from-gmr`,
  `--window 60 --batch-size 16 --lr 2e-5 --epochs 8`).

### 8.1 Human-recon weights must be zero (codex review)

The rebalanced recipe (inherited from `smoke_e1_local.sh`) sets
`--latent-human-recon-weight 100`. Verified in
`graph_retarget_latent.py`: `self.human_decoder = RetargetDecoder(...)` is
trainable, and the trainer's total-loss aggregator (line 923–924) adds
`args.latent_human_recon_weight * latent_human_pose_recon_loss` (plus the
root-recon term). With the weight at 100, `human_decoder.*` would receive
non-trivial gradients during H1-2 training, contradicting the spec's
claim that only the robot decoder + DoF-shape heads update.

Resolution (single approach, not menu): **set both human-recon weights to 0
for this cell.**

```
--latent-human-recon-weight 0
--latent-human-root-recon-weight 0
```

Rationale: the human-recon path operates in SMPL-H pose space and is
unrelated to the cross-embodiment claim (it's a regularizer used during
encoder pretraining on G1). Disabling it for the H1-2 cell makes the
trainable partition clean: only `latent_action_decoder.*`, `world_head.*`,
`root_height_head.*`, `residual_head.*`, and (if enabled)
`spectral_aux_head.*` see gradient. `human_decoder.*` and `frame_model.*`
are inert and treated as frozen.

The alternative (extend `--encoder-frozen` to also cover
`human_decoder.*` and `frame_model.*`) is more invasive and doesn't
change the result — the gradient is zero either way. Pick weight=0 for
simplicity; revisit if a future cell needs human-recon regularization on
the new robot.

### 8.2 Consequence for the metric bar

Val l2m on H1-2 is **not** directly comparable to E2b's `val l2m = 0.0804`
on G1. The bar for this cell is "does the frozen-encoder + rebalanced-recipe
path converge for the new robot?" Use the loss-curve shape and visual
quality, not the absolute number, as the success signal.

## 9. Workflow — scripts and commands per stage

### 9.1 New files

**Shared preflight + data prep:**

- `scripts_phaseA/patch_h1_2_urdf.py` — preflight tool, writes
  `GBC_MUJICA/assets_patched/unitree_h1_2/h1_2_handless.urdf` with named
  materials (§4.0).
- `scripts_phaseA/run_h1_2_gmr_convert.sh` — wraps the GMR convert call
  (§4) with the H1-2 robot flag, output dir, and `--expected-dofs 27`
  if the converter supports it. Has a `--limit 200` mode for the
  Stage-1/Stage-2 small subset, default no-cap for Stage 3.

**Stage 1 (zero-shot):**

- `scripts_phaseA/zero_shot_h1_2.py` — loads E2b with shape-pre-filter
  into a fresh H1-2 model, runs inference over the 200-clip val set,
  computes l2m, saves predicted actions. No optimizer.
- `scripts_phaseA/zero_shot_h1_2_scrambled.py` — same script, but
  shuffles `dof_edges` and `robot_dof_features` rows before forward.
  Establishes the T1 threshold baseline (§5.2).

**Stage 2 (few-shot heads-only):**

- `scripts_phaseA/fewshot_h1_2_local.sh` — local trainer call with
  `--encoder-frozen --freeze-graph-body`, 200-clip subset, ≤10 epochs.

**Stage 3 (full encoder-frozen retrain — only if reached):**

- `scripts_phaseA/train_cross_h1_2_stage3.sh` — local trainer (default).
- `scripts_phaseA/submit_cross_h1_2_dlc.sh` — DLC fallback (only if
  local wall-clock is prohibitive; see §9.3).

**Eval (shared):**

- `scripts_phaseA/run_4panel_valset_h1_2.sh` — adapt the G1 4-panel
  render to the H1-2 URDF. Used after every stage.

**Tests:**

- `GBC/tests/test_h1_2_urdf_parses.py` — URDF parse guard (§4.0).
- `GBC/tests/test_init_ckpt_shape_filter.py` — guard for the new
  shape-pre-filter (§7.3.1): construct a model with N_dof=27, load a
  29-dim ckpt, assert that shape-mismatched keys appear in
  `shape_dropped_keys` and the load succeeds.
- `GBC/tests/test_encoder_frozen.py` — guard unit test for the
  `--encoder-frozen` flag (§7.4).
- `GBC/tests/test_freeze_graph_body.py` — guard for `--freeze-graph-body`
  (Stage 2): assert that only the index-dependent heads have non-zero
  grad after one backward.

### 9.2 Stage-3 smoke (local, gate before any further training)

```bash
# scripts_phaseA/smoke_cross_h1_2_local.sh
# Prerequisite: §4.0 URDF preflight already produced
#   GBC_MUJICA/assets_patched/unitree_h1_2/h1_2_handless.urdf
# Prerequisite: unitree_h1_2_handless.yaml urdf_path updated to that file.
# Prerequisite: §4 GMR convert finished writing reference_actions_unitree_h1_2/

HUMANOID_NAME=unitree_h1_2 python -m \
  GBC_MUJICA.data_preparation.gbc_retargeting.train_graph_latent \
  --cfg GBC_MUJICA/.../humanoid_cfg/unitree_h1_2_handless.yaml \
  --init-ckpt checkpoints/e2b_sz12_baseline/e2b_sz12_baseline.pt \
  --allow-cross-module-init \
  --encoder-frozen \
  --require-reference-actions \
  --reference-actions-dir /cpfs/.../reference_actions_unitree_h1_2 \
  --latent-human-recon-weight 0 \
  --latent-human-root-recon-weight 0 \
  --epochs 1 --max-files 16 --batch-size 4 --files-per-batch 4 \
  --window 60 --stride 30 --num-workers 2 --val-batches 2 \
  --lr 2e-5 \
  [rest of rebalanced recipe from §8 — body-plane 200, foot-slide 50, action-smooth 50, etc.]
  --save-dir gbc_runs/_smoke_cross_h1_2_local
```

Acceptance criteria for the smoke run:

1. URDF parse test `GBC/tests/test_h1_2_urdf_parses.py` passes (gate
   before any training invocation).
2. `stage: "encoder_frozen"` payload appears in `metrics.jsonl` with
   `frozen_param_count > 0` and `trainable_param_count > 0`. The
   `frozen_param_sample` list should include items whose prefix matches
   the four frozen-prefix entries from §7.2.
3. `stage: "init_partial_load"` payload includes a non-empty
   `shape_dropped_keys` list (§7.3.2). Capture this list to the run log
   so future cells reusing this pattern can grep it.
4. Per-batch `reference_action_coverage == 1.0` over the smoke run
   (verified via the `reference_action_coverage_sum / batch_count`
   metric, trainer line 1397). If `--require-reference-actions` is
   active and any batch lacks reference actions, the trainer raises —
   the smoke run should never see that fault.
5. Total loss decreases over the 1 epoch (not flat, not NaN, not
   exploding). Specifically the `weighted_rot_term` and any
   `latent_action_loss` term decrease; `latent_human_pose_recon_loss`
   stays at 0 (because the weight is 0).
6. `arch/is_causal == 1` and `arch/total_lookahead_frames == 0` (encoder
   is E2b, must remain streaming).
7. No state-dict load errors. The only acceptable load warnings are the
   ones surfaced in `init_partial_load`.

If any of (1)–(7) fails, DO NOT launch the full Stage 3 training. Fix
in the smoke first.

### 9.3 Stage 3 — local training first, DLC only if needed

**Default: train locally on a single GPU.** Most local devices are idle,
so submitting a 1-GPU pytorchjob to DLC adds queue latency for no gain.
The trainer command is identical to the smoke (§9.2) except for
`--epochs 8 --max-files 0` (the latter disables the 16-file cap) and
the full data dir.

Stage 3 data: by the time you reach Stage 3 you've decided the small
subset is insufficient, so generate the full `reference_actions_unitree_h1_2/`
per §4.2's "Stage 3 outputs" before launching this run.

```bash
# scripts_phaseA/train_cross_h1_2_stage3.sh — local Stage-3 trainer
HUMANOID_NAME=unitree_h1_2 CUDA_VISIBLE_DEVICES=0 python -m \
  GBC_MUJICA.data_preparation.gbc_retargeting.train_graph_latent \
  --cfg GBC_MUJICA/.../humanoid_cfg/unitree_h1_2_handless.yaml \
  --init-ckpt checkpoints/e2b_sz12_baseline/e2b_sz12_baseline.pt \
  --allow-cross-module-init \
  --encoder-frozen \
  --require-reference-actions \
  --reference-actions-dir /cpfs/.../reference_actions_unitree_h1_2 \
  --latent-human-recon-weight 0 --latent-human-root-recon-weight 0 \
  --epochs 8 --batch-size 16 --window 60 --stride 30 --lr 2e-5 \
  [rest of rebalanced recipe from §8 — body-plane 200, foot-slide 50, action-smooth 50] \
  --save-dir /cpfs/user/yaoyifei/gbc_runs/phaseA_20260603_cross_h1_2_stage3/
```

**DLC submit (optional, only if local wall-clock is prohibitive):**
if a Stage 3 epoch on the local device takes longer than ~2 hours and
you want parallelism (or the local GPUs are unavailable), fork the
local script into `scripts_phaseA/submit_cross_h1_2_dlc.sh` patterned
after `submit_e2a_rebalanced_dlc.sh`. Log the job-ID to
`scripts_phaseA/cross_h1_2_jobs_0603.txt`. Otherwise skip DLC.

### 9.4 Eval (all stages)

Three checks on the (small-subset for Stages 1+2; full-subset for Stage 3)
val split. Stage 1 has no `--val-ratio`-style split because it doesn't
train — the entire 200-clip subset is the eval set. Stages 2 + 3 keep
the trainer's default `--val-ratio 0.1`.

1. **val l2m.** Primary scalar. Compared per stage:
   - Stage 1 zero-shot: against the scrambled-graph baseline.
   - Stage 2 few-shot: across epochs, monotonic decrease expected.
   - Stage 3 full retrain: across epochs, monotonic decrease + final
     value below Stage 2's best.
2. **4-panel render** (`run_4panel_valset_h1_2.sh`, 5 clips spanning
   walk / reach / jump / squat / idle). Adapt `build_model` in
   `GBC/scripts/data_preparation/render_compare_to_gmr.py` if it needs
   to know the H1-2 URDF (it should already, via cfg). Run after every
   stage; tag each as `coherent` / `motion-like but joint-misaligned`
   / `degenerate`.
3. **Streaming probe** (`realtime_streaming_test.py` with the candidate
   ckpt). Encoder is frozen and bit-stable; the per-frame decoder
   should leave end-to-end past-actions bit-stable when future is
   perturbed. Expected: `max|Δ| == 0.00e+00`, ~6 ms/frame on a clean
   GPU.

### 9.5 Success criteria — the cell as a whole

The cell is **successful** if any one of the three stages produces:
- A 4-panel render judged `coherent`, AND
- A val l2m that beats the scrambled-graph baseline (for Stage 1) or
  shows the expected per-epoch decrease (Stages 2 + 3), AND
- A bit-stable streaming probe.

The cell is **strongly successful** at Stage 1 (pure zero-shot wins
without any per-robot training) — this is the hypothesis-of-interest.

Recording the verdict matters as much as the verdict itself: write a
short markdown report after each stage at
`scripts_phaseA/cross_h1_2_stage{1,2,3}_verdict_0603.md` capturing val
l2m, render tag, streaming Δ, and the decision (stop vs proceed).

The stronger claim "encoder is morph-agnostic across the supported
robot zoo" needs at least one further cell on a non-Unitree robot
(Phase 11 / §11).

## 10. Risks and mitigations

| risk                                                      | mitigation |
| --------------------------------------------------------- | ---------- |
| H1-2 URDF parse crash (unnamed `<material>` tags)         | §4.0 preflight + `GBC/tests/test_h1_2_urdf_parses.py` block training until the patched URDF passes. |
| GMR-convert script for G1 is not reusable as-is for H1-2  | Read the script first (§4.3 step 1); if it hardcodes G1, fork it to a `..._h1_2.py` variant. |
| H1-2 GMR retargeting itself is poor (handoff notes "TBD" for some columns in GMR README) | The `smplx → h1_2` IK config exists and is in the supported set; the TBD entries are for non-SMPL-X sources (BVH, FBX) which we don't use. Spot-check 5 random clips visually before training. |
| Same-name shape mismatch (29-DoF → 27-DoF) crashes `load_state_dict` even with `strict=False` | §7.3.1 adds an explicit pre-filter step; `shape_dropped_keys` is logged in `init_partial_load` for audit. Smoke acceptance (§9.2 item 3) verifies the list is non-empty. Applies to all 3 stages. |
| `human_decoder` quietly trains during a "frozen encoder" stage | §8.1 sets `--latent-human-recon-weight 0` and `--latent-human-root-recon-weight 0`. Smoke acceptance (§9.2 item 5) checks that `latent_human_pose_recon_loss` stays at 0. Applies to Stages 2 + 3. |
| Inert-weight gotcha from raw E2b recipe sneaks in via copy-paste | §8 mandates the rebalanced recipe explicitly; Stage-3 submit script (if produced) must NOT inherit from `submit_e1_e2_dlc.sh` verbatim — it inherits from `submit_e2a_rebalanced_dlc.sh`. |
| NaN per [[project-nan-rootcause]] (logvar clamp + isfinite-skip + metric-freeze guards still not applied) | Smoke run will detect early. If NaN appears locally or in DLC, refer to `scripts_phaseA/NAN_DEBUG_PROMPT.md`; don't blindly retry. |
| Encoder freezing inadvertently leaves a head trainable due to ambiguous prefix matching | Unit test (§7.4) asserts the frozen-vs-trainable partition; if a future refactor moves a module, the test catches it. Applies to Stages 2 + 3. |
| Batches without reference actions silently weaken the cross-embodiment claim | `--require-reference-actions` is mandatory in §9.2/§9.3; smoke acceptance (§9.2 item 4) verifies coverage == 1.0. |
| Wrong DoF count assumed in spec (initially 23, actually 27) | §2 corrected; §4.3 step 3 sanity-checks (T, 27) and len(dof_names)==27. If the converter silently writes 23 or 29, smoke crashes at the FK step with a clear shape error. |
| Stage 1 zero-shot reads as "success" only because the metric or render bar was too loose | §5.2 anchors T1 to a scrambled-graph baseline (same script, shuffled `dof_edges` + `dof_features`). Beating the scrambled baseline is the "the GNN structure carries signal" bar. Render verdict is recorded categorically, not numerically. |
| Stage 2 trainable set is wrong (extra layer left frozen or unfrozen) | `test_freeze_graph_body.py` asserts the exact partition. The verdict report (§9.5) includes `frozen_param_sample` + `trainable_param_count` from the run log for cross-check. |
| Stage 2 converges slowly (>5 epochs) but eventually passes T2 — false "few-shot" signal | §6.3 requires monotonic decrease over the first 3 epochs. A slow-converging Stage 2 is marked as "Stage 2 ambiguous" in the verdict report and the experiment proceeds to Stage 3 anyway. |
| Small subset (200 clips) doesn't span the motion distribution well — Stage 1/2 verdict is unrepresentative | Sample uniformly across AMASS shards in §4.3 step 2, not by file index. Spot-check that walk / reach / squat / jump / idle are all represented. |
| H1-2 GMR fps mismatch with trainer | GMR output is ≈30 Hz, trainer resamples to `--fps 20`. §4.3 step 3 only checks fps is finite and ≥20. Do not require fps==20. |

## 11. Phase 2 — what this cell unlocks

If H1-2 transfer is clean, the project's stated next direction (per session
2026-06-03 user note) is:

> "see if this project has potential of using 1 unified decoder, together
> with the morph-specific GNN design, to zero-shot on other robots"

Concrete next steps (NOT in this spec's scope):

1. Author a second GBC_MUJICA YAML for a GMR-supported robot
   (`unitree_h1` is the smallest delta; `booster_t1_29dof` is a true
   different-morph test).
2. Joint training with `robot_embedding_dim` (already a constructor arg in
   `UnifiedLatentRetargeter` per handoff §3 Phase 4). Single decoder, single
   encoder, sees both robots' data with a robot-id embedding routing.
3. Zero-shot probe: take the joint-trained decoder and run it on a 3rd
   robot's GNN connectivity (no fine-tune). Measure val l2m vs an oracle
   single-robot decoder for that 3rd robot.

The success of step 3 is the actual "unified decoder is morph-agnostic"
claim. This spec only validates step 0 (encoder is morph-agnostic given a
fresh per-robot decoder).

## 12. Open items for the implementation plan

These are deferred to the writing-plans step, not decided here:

- Exact AMASS shard list / filter used for E2b's training (§4.3 step 3
  open question). Stages 1 + 2 sample 200 clips from this list
  uniformly.
- Exact GMR-convert driver to reuse vs. fork, and whether it exposes
  `--robot unitree_h1_2`, `--limit <N>`, and `--expected-dofs <N>`
  flags (§4.3 step 2).
- The T1 and T2 thresholds for Stage 1 / Stage 2 acceptance. T1 is set
  empirically by the scrambled-graph baseline; T2 by the formula in
  §6.3 but should be confirmed against the Stage-1 number actually
  observed. The implementation plan locks these only after Stage 1
  runs once.
- The authoritative list of shape-mismatched keys for 29→27. Codex
  enumerated likely entries (`frame_model.decoder.*`,
  `latent_action_decoder.dof_embed.*`, `latent_action_decoder.head.3.*`,
  `residual_head.0.*`, `residual_head.7.*`, optional `world_head.*`).
  The Stage-1 forward pass's `shape_dropped_keys` payload becomes the
  canonical list; `GBC/tests/test_init_ckpt_shape_filter.py` should be
  updated against it.
- Where the patched H1-2 URDF lives. This spec proposes
  `GBC_MUJICA/assets_patched/unitree_h1_2/`; alternative: a sibling dir
  next to the original GMR asset, with the original kept untouched. The
  writing-plans step picks one and updates
  `unitree_h1_2_handless.yaml` accordingly.
- How to factor the trainer's loader + FK-build helpers so
  `zero_shot_h1_2.py` (§5) can reuse them without duplicating code.
  Two options: (a) extract module-level helper functions, (b) add a
  `--mode eval-only` short-circuit. The writing-plans step picks one.
- Whether to add a `--freeze-modules <prefix>,<prefix>` general flag
  now or keep `--encoder-frozen` + `--freeze-graph-body` as two
  single-purpose booleans (this spec picks the booleans for YAGNI; the
  general flag is a Phase-2 ask).
- Local-GPU selection: which CUDA device to claim (env var
  `CUDA_VISIBLE_DEVICES`), and how to avoid stomping on a peer's run.
  The implementation plan checks `nvidia-smi` before launch and
  documents the chosen device in the verdict report.
- Whether to capture the H1-2 `train/val` split file explicitly (yes,
  recommended — write `manifest_h1_2_small.txt` next to each stage's
  ckpt/output for reproducibility).

## 13. References

- `scripts_phaseA/CROSS_EMBODIMENT_HANDOFF.md` — source brief.
- `scripts_phaseA/realtime_streaming_test.py`, `realtime_streaming_real_input.py` — streaming probe.
- `scripts_phaseA/submit_e1_e2_dlc.sh`, `submit_e2a_rebalanced_dlc.sh` — DLC submit templates.
- `scripts_phaseA/smoke_e1_local.sh` — local smoke template.
- `GBC/tests/test_causal_layers.py`, `test_block_causal_compress.py`,
  `test_loss_guards.py` — existing test patterns to follow for §7.4
  and the new Stage-1/2 guards.
- `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_graph_latent.py` — trainer (CLI args, init-ckpt load, optimizer construction).
- `GBC/GBC/utils/data_preparation/graph_retarget_latent.py` — `UnifiedLatentRetargeter` definition (verify encoder module structure here during §7.2 implementation; also the source of truth for the per-DoF path analysis in §1.1).
- `GBC_MUJICA/GBC_MUJICA/data_preparation/humanoid_cfg/unitree_h1_2_handless.yaml` — target robot config.
- `GMR/general_motion_retargeting/ik_configs/smplx_to_h1_2.json` — IK config for the retargeting pass.
- `GMR/scripts/run_amass_gmr_convert_shards.sh`, `smplx_to_robot_dataset.py`, `amass_smplh_to_g1_gt.py` — convert pipeline candidates.
- Memory: [[project-realtime-baselines]], [[project-d-series-verdict]],
  [[project-nan-rootcause]], [[reference-gbc-dlc-submission]].
