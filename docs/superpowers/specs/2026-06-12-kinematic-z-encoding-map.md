# Kinematic Z Encoding — 完备 Map（kin_clearance 模式）

2026-06-12。用户批评：root z 现在是绕过 human body graph 的"绝对标量 slot"，
应编码为骨骼信息的运算结果。本文档是实现前的完整设计图。

---

## 0. 动机（实测证据链）

1. **饱和实锤**（`scripts_phaseA/probe_latent_linear_z.py`，rootkin ep9）：
   对冻结 latent 的 oracle 岭回归读 root z，分布内 corr 0.99，但 walk_leap
   顶点 1.42 只能读到 1.08 —— 上限精确钉在训练 z 分布上沿（1.108）。
   **腾空高度在 latent 里被截断，是 encoder 缺陷，不是 decoder 平滑。**
2. **分解干净度**（`/tmp/check_kin_z_decomp.py`，AMASS 实测）：
   - crouch：`corr(z_kin, pelvis_z) = 1.000`，clearance ≈ 恒 0.02
     —— 接地运动的 z 信息量为零（与 pose 完全冗余）
   - walk_leap：clearance 基线 P50=0.018 + 顶点处干净的 0.96 尖峰；
     z_kin 与 pelvis 负相关（腾空收腿）—— 两项正交互补
3. 哲学对偶：decoder 侧已完成 rootkin（z = z_stand·(1+h) + FK closure）；
   encoder 侧尚未运动学化 —— 本设计补齐。

## 1. 数学定义

世界系：AMASS 转换后 **Z-up**（实测验证 Jtr z 即高度）。
canonical 人体：**zero-beta** SMPL-H（与 `--encoder-beta-source zero` 一致，
无 fit 泄漏；bm 前向用 `beta=0`）。

```
J_t        = SMPLH(root_orient_t, pose_body_t, trans_t, beta=0).Jtr[:22]   # 世界系
z_kin_t    = J_t[pelvis].z − min_j J_t[j].z      # 姿态决定项（trans 不变量）
clearance_t= min_j J_t[j].z                       # 弹道项（最低关节离地）
恒等式:  pelvis_z_t ≡ z_kin_t + clearance_t      # 按构造精确成立
```

- `min` 取**全部 22 个关节**（不是只取脚）：爬行/俯卧撑时最低点是手腕，
  支撑假设仍正确。
- `z_kin` 由 pose+orient 完全决定 → 经 body graph 隐式编码在 pose slots，
  **不占 root_state slot 容量**。
- `clearance` 是唯一不可约信息：接地≈恒（关节-皮肉偏置 ~0.02），
  腾空=光滑 bump。这才是 root_state slot 该存的东西。

## 2. z 信息流全图（CURRENT → NEW）

```
                        CURRENT (abs_z)                NEW (kin_clearance)
输入 9 维:   [orient(3) | xy_rel(2) | ★abs_z(1) |   [orient(3) | xy_rel(2) | ★clearance(1) |
              vel_xyz(3)]                             vel_xyz(3)]   ← vel 仍为 d(trans)/dt，不变
                  │                                       │
encoder:     z 标量直入 root_state slot(idx6)         clearance 入 root_state slot；
             与 pose 冗余 → VAE 截尾                  高度大头随 pose 走 body graph
                  │                                       │
latent 84d:  z 表征 >1.1m 饱和                        root_state 只需编码 ~[0,1] 稀疏 bump
                  │                                       │
robot 解码:  RootDecoder z = z_stand·(1+h)            ── 完全不变 ──
             + closure(w100) + prior(w10)             （监督来自 GMR/FK，与输入特征定义无关）
             + gmr-z(w100)
                  │                                       │
human 解码:  human_root_head 重建 9 维                 自动重建新 9 维（目标=输入特征）
             ch5 = abs_z（截断）                       ch5 = clearance
                  │                                       │
人体 z 重组: 直接读 ch5                                z = z_kin(FK(decoded orient+pose)) + ch5
                                                       （decoded orient 在 ch0-2，自包含）
```

## 3. 触点清单（文件 × 函数 × 改动）

| # | 文件 | 改动 |
|---|---|---|
| 1 | `train_graph_latent.py: make_graph_root_features` | +mode `kin_clearance`；新增可选参 `body_model=None`；该模式下缺 bm **必须 raise**（响亮失败） |
| 2 | 同文件 3 个调用点（compute_losses L431 / evaluate L578 / manifold L1355） | 透传 `body_model=body_model`（三处签名内 bm 已在作用域） |
| 3 | 同文件 `--root-feature-mode` choices | + `kin_clearance`（默认仍 `scaled_abs_z`，老 ckpt 不动） |
| 4 | （可选 flag）`--clearance-ballistic-weight`（默认 0） | 腾空帧 `(h_{t+1}−2h_t+h_{t−1}+g·dt²)²`，mask=clearance>0.06；对 human_root_recon 的 clearance 通道 |
| 5 | （可选 flag）`--clearance-recon-emphasis`（默认 0） | recon MSE 的 clearance 通道按 `1+λ·h/0.3` 加权（稀有极值强调） |
| 6 | `train_cotrain_motion_latent.py` | flags 自动继承（克隆 parser）；其 step 调 T.compute_losses → bm 透传跟随，无独立改动；emit 已含 root keys |
| 7 | `render_compare_to_gmr.py: make_root_features` 镜像 | + `kin_clearance` 分支（render 内已有 bm 可用）；按 ckpt args 分派（机制已存在） |
| 8 | `render_gr3_zeroshot.py` / `zero_shot_gr3_validate.py` | 调 T.make_graph_root_features → 需在 kin 模式下加载 zero-beta bm 并传入（一次性，~2 行/脚本） |
| 9 | `probe_latent_amplitude.py` / `probe_latent_linear_z.py` | 同 #8；探针改为评 **clearance 通道 + 重组后绝对 z** 双指标 |
| 10 | `GBC/tests/test_root_feature_modes.py` | +4 测试（见 §6） |
| 11 | 不动 | `morphology_conditioned_retargeter.py`（模型结构零改动）、robot 侧全部损失、`train_motion_latent.py`/`train_sequence_retargeter.py`/`eval_retarget_baselines.py`（legacy 自带 builder，不在此谱系） |

## 4. 损失图（什么监督什么，谁变谁不变）

| 损失 | 监督对象 | 变化 |
|---|---|---|
| latent_root_z(w100) / closure(w100) / prior(w10) | **robot** z | 不变（目标来自 GMR/robot FK） |
| latent_human_recon root 部分(w100 内) | human 9 维特征 | 目标自动变为含 clearance 的新特征（同空间恒等） |
| ballistic（新，可选） | human clearance 通道 | 腾空抛物线一致性，纯运动学免数据 |
| body_plane / transform / 其余 | 关节侧 | 不变 |

注意：`root_height_prior` 的 `g_target = trans[...,2]/human_h` 仍直接用
数据集 trans —— 与输入特征定义解耦，不受影响。

## 5. 边界情形

| 情形 | 行为 | 判定 |
|---|---|---|
| 坐（椅子不可见） | 脚仍着地，min=脚，z_kin=骨盆−脚 经腿链成立 | ✓ |
| 躺/爬/俯卧撑 | 最低关节=躯干/腕，clearance≈0 | ✓（min 取全关节的原因） |
| mocap 地面噪声 | clearance 可微负（A14 实测 −0.09） | 不 clamp（保 vel 一致性），模型见小负值 |
| 台阶/高台支撑 | clearance 虚高 | 接受——与现状 abs_z 同等失真，无回退 |
| 关节 vs 网格皮肉偏置 ~0.02 | 进入恒定基线 | 常数易编码，无影响 |

## 6. 测试（先写后改，全部用真 AMASS 帧 —— 零位姿烟测教训）

1. **恒等式**：真 AMASS 帧上 `pelvis_z == z_kin + clearance`（atol 1e-5）
2. **trainer↔render/GR3 parity**：同输入三路 builder 输出逐位一致
3. **fit 无关性**：换 fit 不改变 kin_clearance 输出（fit-free 不被破坏）
4. **响亮失败**：kin 模式缺 body_model → raise（含 'body_model' 字样）
5. ballistic loss：合成抛物线上 loss=0，破坏后 >0，mask 正确

## 7. 验收标准（探针 before/after，同 40-clip 协议）

| 指标 | 现状（abs_z, rootkin ep9） | 目标 |
|---|---|---|
| 线性探针 walk_leap 重组 z 顶点误差 | 0.50 m | **< 0.10 m** |
| 线性探针 crouch corr | 0.975 | ≥ 0.97（不回退） |
| GR3 zero-shot z MAE | 0.043 | ≤ 0.045（不回退） |
| g1/h1_2 渲染关节 L2 | 0.52/0.63/0.72 | 不回退 >3% |
| val l2m (g1/h1_2) | 0.0857/0.1935 | 不回退 >3% |

## 8. 热启动与回退

- init = rootkin ep9，**全量热启动**（输入投影 ch5 语义变化由微调吸收；
  上次输入分布切换 57 步收复，预期类似）。若烟测显示 root_state slot
  错乱，备选 `--init-skip-prefixes` 加 encoder 输入投影层。
- 回退：纯 flag 门控，老模式/老 ckpt 完全不受影响；新 cell 失败即弃。

## 9. Rollout

1. 单测（§6）→ 本地烟测（80 files，1 ep，看 recon 有限、clearance 通道
   stats、val 不崩）→ 探针 before/after（§7 前两行）
2. DLC cell **K1** = rootkin 配方 + `kin_clearance`（ballistic/emphasis 先关，
   隔离表征变化本身）→ 标准评估（3 渲染 + GR3 zero/few-shot + 探针全套）
3. K1 通过但顶点仍欠 → cell **K2** += ballistic(w10)、emphasis(λ=2) 二选一加
4. 输出目录：`/cpfs/user/yaoyifei/codespace/gbc/gbc_runs/`（repo 内，新约定）

## 10. 风险

- clearance 尖峰本身仍是稀有信号 → 可能仍被轻度平滑；但误差上界从
  "绝对高度"缩到"腾空余量"，接地段（AMASS 绝大多数）由恒等式精确锚定；
  K2 的 ballistic 先验是结构性兜底
- bm 每 batch 前向开销：21 关节 × B×T，已有 compute_gt_joints 同量级先例，
  可接受；如显著可对 dataset 预计算缓存（后续优化，不进 K1）
