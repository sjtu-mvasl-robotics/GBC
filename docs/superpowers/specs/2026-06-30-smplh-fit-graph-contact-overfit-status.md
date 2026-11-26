# SMPL-H Fit Graph / Contact Overfit Status

**Date:** 2026-06-30

## Scope

This note records the corrected small-scale G1 walking overfit experiment after dropping the
zero-shot GR3 direction for now.

The corrected motivation is:

- source input should come from the original AMASS/SMPL-H motion, not from robot-fitted SMPL-H;
- decode/eval should use the robot SMPL-H fit shape to test height scaling and reconstruction;
- root height should be predicted by the model, not supplied as a fixed runtime hyperparameter;
- source-contact labels should be derived from source foot velocity, not source foot height.

## Data And Config

- Config: `/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/unitree_g1_contact_overfit.yaml`
- AMASS subset: `/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/amass_subset`
- Reference actions: `/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/reference_actions`
- G1 SMPL-H fit: `/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA/fits_unitree_g1/smplh/smplh_fit_unitree_g1.pt`
- Eval clip: `TotalCapture/s3/walking1_poses.pkl`, 240 frames at 20 FPS for metric, 160 frames for mp4 render.

## Runs

| label | run dir | architecture | fit graph | root height source |
| --- | --- | --- | --- | --- |
| old unified | `train_g1_tiny_133908` | `unified` | none | old root-height head |
| A1 | `train_g1_a1_motion_no_fitgraph_141714` | `motion_latent`, structured | none | raw/model root slot |
| A2 | `train_g1_a2_motion_fitgraph_141808` | `motion_latent`, structured | SMPL-H fit graph | learned fit graph |

A2 log confirms the graph path is active: `morph_fit_graph=smplh`,
`root_height_source=learned_fit_graph`, and `fit_stand_height_available=1.0`.

## Training Metrics

Last validation snapshot:

| run | latent_mean_l2_m | foot_l2_m | trainer foot_slide | trainer contact_h | root_z_loss | root_z_std | fit_stand_h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 final | 0.127686 | 0.232821 | 0.002014 | 0.004925 | 0.002349 | 0.045801 | n/a |
| A2 final | 0.126939 | 0.222754 | 0.002190 | 0.000375 | 0.001579 | 0.030349 | 0.796905 |

Training-side readout: A2 is slightly better on reconstruction, foot L2, root-z loss, and contact
height. The learned fit graph also gives a reasonable root-z prior at initialization, while A1
initial starts with root z near zero and severe penetration.

## Offline Source-Contact Metric

Metric contract:

- source contact label: velocity-only contact from original AMASS SMPL-H L/R foot joints;
- target surface: robot FK ankle links with virtual toe/heel sole offsets;
- exported predictions use model `root_xyz`, with root xy stitched from the model trajectory and
  anchored to the GMR first xy.

Output summary:
`/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/offline_eval_a1a2_rootxyz/combined_source_contact_summary.json`

| row | foot_slide_mps | contact_height_m | penetration_max_m | high_frac | root_z_range_m |
| --- | ---: | ---: | ---: | ---: | --- |
| GMR GT | 0.044932 | 0.009159 | 0.027722 | 0.015835 | n/a |
| old unified final | 0.557167 | 0.046990 | 0.066037 | n/a | mean 0.758, std 0.0087 |
| A1 final | 0.646926 | 0.054676 | 0.070144 | 0.676785 | 0.7287..0.9527 |
| A2 final | 0.623553 | 0.021999 | 0.062057 | 0.295198 | 0.7472..0.8534 |

Initial/best/final A1/A2 metric files are under:
`/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/offline_eval_a1a2_rootxyz/`.

## Render

Rendered compare videos:

- A2 final:
  `/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/visual_render_a1a2_rootxyz/A2_fitgraph_final_160/compare.mp4`
- A1 final:
  `/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/visual_render_a1a2_rootxyz/A1_no_fitgraph_final_160/compare.mp4`

Frame snapshots:

- A2: `.../A2_fitgraph_final_160/compare_t4.jpg`
- A1: `.../A1_no_fitgraph_final_160/compare_t4.jpg`

Visual readout: after exporting model `root_xyz`, neither A1 nor A2 final shows the earlier
severe whole-body floating/sinking. A2 looks height-stabilized relative to A1, but the motion still
does not match GMR well: leg pose and stance timing remain visibly off.

## Interpretation

1. The current A2 experiment validates that the SMPL-H fit graph path is wired and improves root-z
   stability on this small G1 walking overfit. Contact height drops from A1 final 5.47 cm to A2
   final 2.20 cm, and the high-contact-height fraction drops from 0.677 to 0.295.
2. This does not yet validate cross-shape height inference. The run has only one robot morphology
   (G1), so the fit graph is effectively constant across the experiment.
3. Foot slide remains much worse than GMR: A2 final is 0.624 m/s vs GMR 0.045 m/s. The current
   trainer metrics make foot_slide look good, but the source-contact/world-surface metric exposes
   that the reconstructed robot is not planting feet correctly.
4. Old unified is not a clean A/B against A1/A2 because it used a different architecture and root
   export path. It has lower offline foot_slide than A2, but worse contact height than A2 and no
   graph-conditioned root-height mechanism.

## Next Needed Work

- Run the same corrected `motion_latent` fit-graph experiment on at least G1 + H1, or use controlled
  fit-shape perturbations, before claiming graph-based height inference.
- Add the source-contact surface metric as an offline eval gate for every run; trainer-internal
  FK/contact metrics are not sufficient.
- Consider a training loss that uses source velocity contact labels and target robot sole surface
  height/slide, while keeping one unified latent rather than bucketing motion types.
- Continue improving the structured graph path so robot graph tokens and SMPL-H fit graph tokens
  are both explicit model inputs instead of relying on incidental scalar height supervision.

## A3 Source-Contact Slide Run

Run dir:
`/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/train_g1_a3_source_contact_slide`

Selected checkpoint:
`/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/train_g1_a3_source_contact_slide/models/30_16_11_latent_final_epoch_8_step_40.pt`

Render:
`/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/visual_render_source_contact_slide/A3_final_160/compare.mp4`

Offline source-contact metrics:

| Row | foot_slide_mean_mps | contact_height_mean_abs_m | ground_penetration_max_m |
| --- | ---: | ---: | ---: |
| GMR_gt | 0.044932 | 0.009159 | 0.027722 |
| A2_fitgraph_final | 0.623553 | 0.021999 | 0.062057 |
| A3_source_contact_slide_final | 0.403993 | 0.034023 | 0.073251 |

A3 improves offline foot slide relative to A2 final (`0.403993` vs `0.623553` m/s) and stays below
the earlier A1 contact-height threshold (`0.034023` vs `0.054676` m). It regresses contact height
relative to A2 (`0.021999` m) and still remains far from GMR foot slide (`0.044932` m/s), so this is
a useful direction but not a solved contact result. The A3 `compare_t4.jpg` frame does not show the
previous severe whole-body floating/sinking failure, though the pose still visibly diverges from GMR.

## Coordinate Contract Follow-Up

Training-side physical loss before this follow-up used robot FK foot-surface points in the robot/root
frame and added only `root_height` to z inside `RobotFootSurfaceLoss.surface_points()`. The
`train_graph_latent.py` calls passed `root_height=output["root_height"]` and
`root_height=output["latent_root_height"]`, but did not pass root xy translation or root rotation.
So trainer `foot_slide` was measuring local/body-frame sole velocity, not the world-frame sole
velocity used by the rendered/offline source-contact metric.

Render/offline export uses model `root_xyz` when `--use-model-root-xyz` is enabled: root xy is
stitched from the decoded model trajectory and anchored to the GMR first xy, while root z comes from
decoded `root_xyz[..., 2]`. The exported motion still uses the template/GMR `root_rot`; the current
training batch carries `reference_root_pos` but not a matching `reference_root_rot`, so this
follow-up only changes the unambiguous world translation part.

Change attempted after A3:

- Added `transform_surface_points_to_world(surface, root_xyz, root_rot=None)` in
  `retarget_loss_utils.py`. It applies optional `(B,T,3,3)` body-to-world root rotation and `(B,T,3)`
  root translation with differentiable torch ops.
- `RobotFootSurfaceLoss.forward()` now preserves the old z-only path when `root_xyz` is absent, but
  when `root_xyz` is present it computes local foot surfaces without adding `root_height`, then
  transforms them to world coordinates before foot-slide/contact/penetration losses.
- `train_graph_latent.py` now passes `output["root_xyz"]` and `output["latent_root_xyz"]` into the
  robot foot-surface physics loss during train/eval, and logs `physics_root_xyz_available`.
- `teacher_physics` in eval uses `batch["reference_root_pos"]` when available, so teacher readouts
  are also translated into the same world-position convention.

Current limitation: yaw/root rotation is still not wired into trainer physical loss because the
dataset/reference-action batch does not expose `reference_root_rot`, and the model currently decodes
`root_xyz` but not root orientation. The new helper accepts `root_rot` so that part can be added once
the batch/model contract is explicit.

## A4 World-Translation Contact Loss Run

Run dir:
`/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/train_g1_a4_world_contact_slide`

Selected checkpoint:
`/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/train_g1_a4_world_contact_slide/models/30_20_12_latent_final_epoch_8_step_40.pt`

Render:
`/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/visual_render_world_contact_slide/A4_final_160/compare.mp4`

Offline source-contact metrics:

| Row | foot_slide_mean_mps | contact_height_mean_abs_m | ground_penetration_max_m |
| --- | ---: | ---: | ---: |
| GMR_gt | 0.044932 | 0.009159 | 0.027722 |
| A2_fitgraph_final | 0.623553 | 0.021999 | 0.062057 |
| A3_source_contact_slide_final | 0.403993 | 0.034023 | 0.073251 |
| A4_world_contact_slide_final | 0.336591 | 0.063261 | 0.103004 |

A4 trainer metrics confirm the loss now uses decoded world root translation: `physics_root_xyz_available`
is `1.0`, validation `foot_slide` falls from `1.753537` at epoch 0 to `0.061826` at epoch 8, and
the old A3 end-state mismatch (`trainer foot_slide=0.024659` vs offline `0.403993`) is no longer
explained by ignoring root xy motion. The offline rendered metric also improves relative to A3
(`0.336591` vs `0.403993` m/s), but it is still far from GMR (`0.044932` m/s).

The downside is clear in the same offline report: contact height and penetration regress beyond A3.
Render export reports `pred_root_height range=[0.6382,0.7548]` while GMR z is `[0.7589,0.7935]`,
so this change exposed the slide signal but does not by itself keep the world-space sole height
well-conditioned. The next contact-loss pass should couple world-space slide with stronger/cleaner
root-z or surface-height supervision, and then add root rotation once `reference_root_rot` or a
decoded root orientation is part of the training contract.

## A5-A8 Local Overfit Search

The `0.33` m/s A4 slide gap is not explained by a single scalar weight. Oracle recombination on A4
showed both decoded root trajectory and predicted dofs contribute:

| Combo | foot_slide_mean_mps | contact_height_mean_abs_m | ground_penetration_max_m | root_xy_span |
| --- | ---: | ---: | ---: | --- |
| GMR dof + GMR root | 0.040059 | 0.009067 | 0.027722 | `[1.461, 2.114]` |
| A4 dof + A4 root | 0.336591 | 0.063261 | 0.103004 | `[0.235, 0.196]` |
| A4 dof + GMR root | 0.482522 | 0.038892 | 0.000000 | `[1.461, 2.114]` |
| GMR dof + A4 root | 0.448657 | 0.099046 | 0.150261 | `[0.235, 0.196]` |

Runs tried after that:

| Run | Main change | Trainer result | Offline result |
| --- | --- | --- | --- |
| A5 | A4 plus actual primary `foot_slide/contact/penetration` weights and `latent_root_z_weight=5000` | val `foot_slide=0.052`, low penetration | offline slide `0.338903`, root span still `[0.129, 0.233]` |
| A6 | single training clip (`s3/walking1`) with all 10-frame windows, root/action/contact weights | train foot L2 `0.054`, root z good, train slide `1.097` | offline slide `0.438269`, root span `[0.460, 1.255]` |
| A7 | A6 plus strong slide (`200`), strong reference action, foot-surface match, no noise | train slide reached `0.112` mid-run but final `0.201`; val briefly hit GT scale | offline slide `0.459706`, root span `[0.333, 0.616]` |
| A8 | long training window (`160`, stride `40`) to match render horizon | root xy loss remained high; train slide `3.460` | not exported; trainer already worse |

A7 oracle recombination still split the blame across both branches:

| Combo | foot_slide_mean_mps | contact_height_mean_abs_m | ground_penetration_max_m | root_xy_span |
| --- | ---: | ---: | ---: | --- |
| A7 dof + GMR root | 0.303211 | 0.009272 | 0.032123 | `[1.461, 2.114]` |
| GMR dof + A7 root | 0.387422 | 0.017043 | 0.056489 | `[0.333, 0.616]` |

Interpretation: short-window training can produce low trainer/val slide on some windows, but the
exported 160-frame trajectory remains wrong because root xy is only supervised as short-window
relative displacement and the action/sole trajectory is still not close enough to GMR. Long-window
training did not fix this with the current RootDecoder/optimization setup. The next useful change is
not another scalar-weight sweep; it should make the root trajectory contract explicit, e.g. train or
export root xy as velocity/integrated displacement over the render horizon, carry/reference root
orientation, and add an offline source-contact metric gate directly on exported windows.

## Metric Contract Review Follow-Up

Claude review agreed with the local audit on two metric-contract issues:

- Trainer `foot_slide` is an optimization loss (`mean(relu(speed - tol)^2)`) while offline
  `foot_slide_mean_mps` is raw planted foot speed in m/s, so their magnitudes are not comparable.
  The trainer now logs raw `foot_slide_mean_mps`, `foot_slide_max_mps`, and `foot_slide_frac`
  alongside the existing squared loss for primary, latent, and eval teacher paths. The raw
  `foot_slide_frac` uses `--foot-slide-metric-speed-tol` (default `0.05` m/s), separate from the
  squared-hinge loss dead zone `--foot-slide-speed-tol`.
- The corrected source-contact contract should be the default. `--physics-contact-source` now
  defaults to `source_smplh`; `target_fit` remains available only as the legacy pelvis-relative
  fallback.

Still open: training still passes root translation but not root rotation into
`RobotFootSurfaceLoss`, because `reference_root_rot` / decoded root orientation are not part of the
batch/model contract yet. The root-xy horizon mismatch also remains; the next experiment should
separately test long-horizon or velocity-integrated root xy supervision against the new raw m/s logs.
