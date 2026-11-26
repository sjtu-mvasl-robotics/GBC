# Morph Descriptor / Motion-Latent Cotrain Experiment Brief

**Date:** 2026-06-29

## Current Scope

本轮先收敛到 G1 + H1-2 的 motion-latent cotrain / morph descriptor ablation。
GR3 zero-shot render/eval 已暂停，不再作为当前需要继续推进的实验路径。

相关代码状态：

- `GBC`: pushed to `git@github.com:sjtu-mvasl-robotics/GBC-dev.git`, branch
  `jepa-gonogo-ablation`, HEAD `72f787d`.
- `GBC_MUJICA`: pushed to `origin/master`, HEAD `46c3b56`.
- 运行说明：`docs/superpowers/specs/2026-06-29-motion-latent-cotrain-runbook.md`.

验证状态：

- 目标 pytest：`40 passed, 2 warnings`.
- trainer entrypoints `py_compile`: passed.
- full `pytest -q tests` 不是当前 gate；工作区还有未整理的 legacy/script-style tests。

## Experiment Matrix

| cell | descriptor | latest status | best mean val | latest epoch readout |
|------|------------|---------------|---------------|----------------------|
| `b0` | none | **Running**: 0629 DLC job `dlc1jf6qyy9nf4gw` | 0.14131 @ epoch 3 | completed epoch 4: mean 0.14402, G1 0.08859, H1-2 0.19944; currently training epoch 5 / step 13640 |
| `add` | `bonelen`, add to `m_cls` + `m_per_dof` | DONE, 12 epochs | 0.14098 @ epoch 4 | epoch 12: mean 0.14421, G1 0.08938, H1-2 0.19903 |
| `addroot` | `bonelen`, add to `m_cls` only | DONE, 12 epochs | 0.14033 @ epoch 7 | epoch 12: mean 0.14328, G1 0.08892, H1-2 0.19764 |
| `nodeaug` | `bonelen`, pre-graph node bias | DONE, 12 epochs | **0.13791 @ epoch 2** | epoch 12: mean 0.14307, G1 0.08937, H1-2 0.19677 |

## b0 Control Status

`b0` 是当前最关键的 matched control。没有它，descriptor 的边际效果还不能下结论。

历史失败：

- 0625 `b0`：DLC exit 137，训练到 epoch 1 / step 280 后被杀，无 checkpoint。
- 0626 `b0`：DLC exit 137，只写了 zero-byte `metrics.jsonl`。
- 0629 local tiny smoke：完成 `done`，说明 `--morph-descriptor-kind none` 不是基本 Python/config 崩溃路径。

当前 0629 进展：

- DLC job `dlc1jf6qyy9nf4gw` status: `Running`.
- save dir: `/cpfs/user/yaoyifei/gbc_runs/cotrain_morph_b0_dlc_0629`.
- 已写入 `metrics.jsonl`、`cotrain_best.pt`、`cotrain_epoch_1.pt` 到 `cotrain_epoch_4.pt`。
- 当前证据显示 b0 已经越过之前失败点，正在正常训练；仍需等 12 epoch 完成。

## Current Interpretation

1. `nodeaug` 是目前已完成 descriptor cell 里最强的一个：best mean val 0.13791，明显优于 `add` 和 `addroot`。
2. `add/both` 没有显示出训练指标优势：best mean val 0.14098，epoch 12 回退到 0.14421。
3. `addroot` 接近 baseline 级别：best mean val 0.14033，epoch 12 为 0.14328。
4. 三个 descriptor cell 都存在 best epoch 早于 epoch 12 的现象；后半程训练指标下降但验证没有同步改善，需要以 best checkpoint 为主比较。
5. 因为 matched `b0` 仍在跑，当前不能 claim descriptor 有正收益。等 `b0` 完成后，才可以做 `b0` vs `nodeaug/addroot/add` 的干净比较。

## Render / GR3 Note

之前已经对 descriptor cells 做过 GR3 zero-shot eval/render，读数上 `nodeaug` best 最强，`add` 的动态 crouch/contact 仍明显不对。
但当前决策是暂停 zero-shot 路径，因此这部分只作为历史观察保留，不作为下一步实验主线。

## Next Actions

1. 继续监控 `b0` 0629 到 12 epoch 完成。
2. `b0` 完成后，用 best checkpoint 的 G1/H1-2 validation 与三个 descriptor cells 对齐比较。
3. 如果 `b0` best mean val 接近或优于 `nodeaug`，则 descriptor 当前没有训练侧收益；如果 `nodeaug` 仍明显优于 `b0`，再考虑保留 `node_aug` 作为主方案。
4. 若 `b0` 再次 exit 137，优先按 infra/resource 问题处理，考虑降低 batch/files-per-batch 或重试；当前本地 smoke 和 0629 running 状态不支持把它判断为代码 bug。
