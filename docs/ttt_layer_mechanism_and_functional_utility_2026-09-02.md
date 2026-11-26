# TTT layer mechanism and functional utility validation

Date: 2026-09-02

## Scope and claim boundary

This note answers two concrete questions before full controller training:

1. Does the implemented sequence path preserve differentiability through an
   episode, including rollout boundaries and explicit resets?
2. Is the current controller-size fast-weight layer able to learn useful
   episode state while remaining responsive to dense current input?

The results below establish a differentiable and causally used synthetic
episode memory. They do not yet establish partial-prompt humanoid motion
completion or improved closed-loop motion tracking.

## Current layer

For `d_model=256` and eight memory heads:

- Each head is a `32 x 32` linear fast-weight map.
- Per-environment recurrent state contains 8,192 FP32 scalars, or 32 KiB.
- The layer has 271,112 trainable slow parameters.
- Every valid control token produces query, key, and value vectors. The layer
  writes the key-value association first and queries the updated state in the
  same step.
- The per-head inner learning rates and residual read scale are learned.
- State is kept per environment and is explicitly reset on episode boundaries.

The recurrent tensor can be carried for arbitrarily many steps, but this does
not imply lossless information for arbitrarily long time. With unrelated dense
keys and an inner learning rate of 0.1, a rough untrained retention factor for
an old direction is `1 - 0.1 / 32` per write, corresponding to a half-life near
222 writes. Learned projections can make irrelevant writes non-interfering;
the functional experiments below verify that they can do so in a controlled
task.

## Differentiability and reset semantics

The added executable checks cover the layer, replay assembly, and the full
MMGPT action path.

| Check | Result |
|---|---:|
| Exact controller-size layer, terminal objective after 800 steps | Nonzero gradient reaches step 0 |
| Slow parameter groups reached by the terminal objective | All groups receive finite nonzero gradients |
| Explicit reset halfway through the sequence | Pre-reset input gradient is exactly zero; post-reset gradient remains nonzero |
| Four 24-step rollouts assembled as one episode | One 96-step sequence; terminal gradient crosses all rollout boundaries |
| Full MMGPT, 96 steps, local-attention receptive field of 7 frames | Terminal action gradient reaches frames 1, 25, and 51 only through TTT |
| Controller-size 800-step forward, backward, and optimizer update, batch 16 | 1.194 s and 1.772 GiB peak allocated GPU memory |

In the full-MMGPT control, disabling the fast-weight read made gradients outside
the seven-frame local receptive field exactly zero. This attributes the long
path to TTT rather than to the short Transformer context.

## Functional tasks

Two tasks deliberately make a stateless solution impossible while retaining a
dense reactive subtask on every frame.

### Persistent intent

At frame 0 the model sees one of 16 intents. The intent is absent from all later
inputs. At every frame it also receives a new random reactive vector. It must
both report the original intent and reconstruct the current reactive vector.

### Associative episode state

At the beginning of an episode the model receives `K` independent slot-value
pairs. Later frames contain a random slot query plus a new reactive vector. The
model must retrieve the queried value and reconstruct the current vector. This
measures multiple independent facts rather than repeatedly reading one class.

All memory results use the production layer shape (`d_model=256`, eight heads),
train on 128-frame sequences, and include evaluation at 800 frames.

## Functional results

Chance accuracy is 6.25% for persistent intent and 12.5% for the eight-value
associative task.

| Training condition | Delayed-information result at 800 frames | Reactive result | Fast-state intervention |
|---|---:|---:|---:|
| Persistent intent and reactive objective jointly from initialization | 6.25%, chance | MSE 0.000635 | State changes have negligible effect |
| Persistent intent only | 60.94% final, 77.91% late-half | Not trained | Clearing state returns to chance |
| Persistent intent first, then add reactive objective | 98.05% final, 99.53% late-half | MSE 0.00625 | Permuted state follows donor at 98.05%; cleared state 5.47% |
| 16 associative facts, memory objective only | 100% final | Not trained | Permuted state follows donor at 100%; cleared state 14.06% |
| Eight associative facts first, then add reactive objective | 100% final, 99.999% late-half | MSE 0.00503 | Permuted state follows donor at 100%; cleared state 11.72% |

For one, two, four, eight, and sixteen stored facts, the memory-only models all
reached approximately 100% final retrieval at 800 frames. This is evidence that
the present layer has enough capacity for compressed episode variables such as
skill identity, phase mode, target height, and command state. It is not evidence
that the layer can store a raw pose trajectory without compression.

The intervention is causal: swapping fast state between batch elements makes
the prediction follow the donor episode, while clearing or periodically
resetting state returns retrieval to chance. The stateless comparison remains
at chance.

## Why joint learning initially ignores memory

At initialization, the delayed-information and reactive gradients on shared
parameters have norms 0.0846 and 0.0254 after weighting, with cosine 0.0042.
They are nearly orthogonal. More importantly, the delayed-information gradient
entering the memory module is only 0.00175.

Changing the reactive objective from every update to every fourth update did
not form memory, either with the same cumulative gradient budget or with one
quarter of that budget. In both cases retrieval stayed at chance while the
reactive error became small. Once the memory representation was learned first,
adding the same dense reactive objective preserved both capabilities.

Therefore the first integration issue is objective timing and task
identifiability, not fast-state width. A dense reference-tracking task offers a
strong reactive solution and does not require the actor to encode episode
intent. Full sequence backpropagation alone cannot make memory emerge when the
loss can be minimized without it.

## Three-seed objective-routing ablation

The initial single-seed result was followed by five matched conditions with
seeds 1, 2, and 3. Every model used the controller-size `d_model=256`, eight
heads and 8,192-scalar fast state. Training sequences were 128 steps, while the
reported evaluation used 1,600 steps (32 seconds at 50 Hz).

`Reactive head only 300` does not disable the reactive loss or freeze its
prediction head. For the first 300 updates, the head learns normally while its
gradient is detached from the shared encoder and TTT path. The memory objective
continues to train the shared path. Both objectives train the full model after
that point.

| Condition | Final recall at 1,600 steps, seeds 1/2/3 | Mean final recall | Mean reactive MSE | State intervention |
|---|---:|---:|---:|---|
| Joint from initialization | 5.08 / 7.42 / 10.16% | 7.55% | 0.000576 | Clear and permutation have negligible effect |
| Memory only | 43.36 / 96.88 / 93.75% | 77.99% | Not trained | Permuted prediction follows donor; clear returns to chance |
| Memory only for 300 updates, then joint | 59.38 / 89.84 / 100% | 83.07% | 0.008790 | Donor following is 62.11 / 90.62 / 99.61% |
| Reactive head only for 300 updates, then joint | 100 / 100 / 100% | 100% | 0.009026 | Donor following is 100%; clear gives 5.86--9.38% |
| Reactive head only for 600 updates, then joint | 65.23 / 100 / 72.27% | 79.17% | 0.026192 | Donor following tracks the same seed sensitivity |

The stable condition is therefore not “turn off the easy objective.” It keeps
the dense head learning while temporarily preventing that objective from
choosing the shared representation before episode state has formed. Extending
the separation to 600 updates hurts the later joint solution, so the timing is
not monotonic.

This is a layer-level training result, not a humanoid-control result. It
supports independent objective clocks and gradient routing for DAgger, aux and
Dreamer losses. The controller must choose the transition point from measured
shared/TTT gradient norms and downstream motion behavior rather than copying
the synthetic value 300.

## Layer decision

The current evidence does not justify widening the fast state or replacing the
KVB update before controller integration. It already supports at least sixteen
independent low-dimensional facts for 800 frames and retains sub-millisecond
single-environment layer latency (roughly 0.17-0.22 ms in the measured runs).

An explicit input-dependent write-strength mechanism remains a valid later
comparison if partial-prompt motion training still shows destructive writes
after memory-first training. It should not be introduced before that evidence,
because the learned projections already demonstrate implicit selective writing
in the associative task.

## Next controller functional validation

The next controller task should make episode memory necessary:

1. Sample a motion from the existing library and expose a short seed segment.
2. Remove the dense reference after the seed. Retain proprioception and a
   partial pelvis command containing XYZ position or velocity, yaw, and true
   height control; optionally provide sparse future keypoints.
3. Use the fixed SONIC expert to label actions through the already working
   DAgger sequence path.
4. First learn motion continuation from the partial prompt with full-episode
   sequence replay. Add action-conditioned and Dreamer-style objectives only
   after fast-state interventions show that the actor is using episode state.
5. Keep the prediction heads learning at their intended rate, but control when
   their gradients enter the shared actor and TTT path. Whole-actor gradient
   norm matching alone is insufficient because it does not measure the much
   smaller memory-specific gradient.

The defining functional comparison is normal state versus cleared and
cross-episode-permuted state on matched episodes. Required outputs are motion
completion quality, tracking error, survival/progress, action change, donor
following under state permutation, and behavior after reference removal.

## Reproducibility artifacts

- `dependencies/rsl_rl/tests/test_ttt_episode_memory.py`
- `dependencies/rsl_rl/tools/evaluate_ttt_episode_memory.py`
- `dependencies/rsl_rl/tools/run_ttt_episode_memory_ablations.py`
- `artifacts/ttt_episode_memory_ablations_20260902/seed{1,2,3}/`

The active experiment source worktree and `main` were not modified.
