# Route A vs Route B 联合实验方案与三服务器分工计划

> **目标**：用严格受控的端到端指标，正面比较并择优（或融合）两条核心技术路线，解决「纯流式 $\operatorname{Sim}(3)$ 拼接创新度不足、平坦 GCR 在 3,961 帧室外长程崩溃」的根本问题。

---

## 1. 两条技术路线与核心对照矩阵

| 路线 / 配置 | 核心机制 | 需训练参数量 | 关键科学问题 |
| :--- | :--- | :---: | :--- |
| **Control (`row5g_no_gcr`)** | 冻结 $\pi^4$ + Clean $\operatorname{Sim}(3)$（逆深度 + 姿态三脚架 + 无偏尺度），**关闭 GCR** | `0` | 拆清 `Row 5 → Row 5g` 的 4×–5.7× 增益里，到底多少来自 Clean $\operatorname{Sim}(3)$、多少来自 GCR？ |
| **Control (`row5g_no_asym_kv`)** | `Row 5g` 关闭非对称 KV 路由与 PAGE-4D 动态偏置 | `0` | 在消除旧 $\operatorname{Sim}(3)$ 噪声后，验证 `Asym-KV` 在动态场景与 3D 追踪中的真实单变量增益 |
| **Route A1 (`row5i_submap_gcr_only`)** | 共视有界分层子图 GCR（`max_submap_span=1080`, DINO 余弦 `< 0.72` 拒低共视），无 PGO | `0` | 仅靠子图化能否阻止 3,961 帧平坦 GCR 崩塌？ |
| **Route A2 (`row5i_no_gcr_loop_pgo_only`)** | 关闭 GCR，仅启用冻结 $\pi^4$ 视觉闭环子窗（16+16 帧）+ 李群 $\operatorname{Sim}(3)$ PGO | `0` | 冻结基础模型“神经回环因子”能否独自在 Oxford 上打破纯 $\operatorname{Sim}(3)$ 的 `5.83 m`？ |
| **Route A Full (`row5i_long_horizon_loop_pgo`)** | **分层共视子图 GCR + 神经回环子窗 $\operatorname{Sim}(3)$ PGO + `point_head_batch_size=8` + 懒尺度** | `0` | 能否同时保住室内/动态 SOTA（`Bonn/TUM/PO`）并在 Oxford 上打败 `5.83 m` 且提速 `4×`？ |
| **Route A Tier-2 (`row6e / row6f`)** | `Row 5g/5i` + $O(1)$ 跨块流式双态 SSM 精修器（3D N2N + 传播 Z-Buffer） | `~5M` | 专攻跨块追踪接缝与长遮挡重现（`PointOdyssey` & `TAPVid-3D` 零样本迁移） |
| **Route B Standalone (`row7a_latent_adapter_no_gcr`)** | **冻结 $\pi^4$ 内部植入 $O(1)$ 隐状态跨块适配器 `LatentRecurrentCrossChunkAdapter`（$M=64$ 槽，`32 KB` 状态，零初始化，静态门控写回，loops `12..15`）+ Clean $\operatorname{Sim}(3)$（GCR OFF）** | **`~4.1M`** | 特征空间跨块隐状态记忆能否在**不靠 GCR** 的情况下直接超越 `row5g_no_gcr` / `row5g` 并零样本泛化到真实 RGB-D（`Bonn/TUM/Oxford`）？ |
| **Route A+B Fusion (`row7b_latent_adapter_plus_row5i`)** | **`LatentRecurrentCrossChunkAdapter`（特征级连续性）+ `Row 5i`（拓扑级子图 GCR 与回环 PGO）** | **`~4.1M`** | 两条路线是否互补叠加，拿到全基准最高指标？ |

---

## 2. 三台服务器严格不重叠分工（零冲突、零浪费）

| 服务器与算力 | 核心定位 | 当前在跑（严禁打断） | 紧接着自动/计划执行队列 | 存储策略 |
| :--- | :--- | :--- | :--- | :--- |
| **`weidian-5090` GPU 0** (RTX 5090 32 GB) | **Route A 拆解消融 + Route B 原型训练与评测** | 1) `row5g:pstudio (156)` (`~2h` 剩余)<br>2) `row5g_po_static_visibility:pstudio_minival (50)` (`~1h` 剩余) | **队列 1（`minival-50` 完立即起，~18 min）**：Route A 拆解消融 `row5g_no_gcr`、`row5g_no_asym_kv`、`row5i_no_gcr_loop_pgo_only` @ `tum_dynamics (4)`、`bonn (8)`、`pointodyssey (13)`<br>**队列 2（`pstudio-156` 完立即起，~60–75 min）**：用 5.2 TB NAS 上 24 段 `PointOdyssey train`（`7.0 GiB`）训练 Route B `LatentRecurrentCrossChunkAdapter` (`scripts/train_latent_adapter.py`)，随后自动评测 `row7a` 与 `row7b` @ `tum_dynamics`、`bonn`、`pointodyssey` | 本地 NVMe 严守 **`< 100 GiB`**（当前 `14.0 GiB`）；所有数据集、训练子集、权重与结果落 5.2 TB NAS `/media/f/zbf/` |
| **`weidian-5090` GPU 1** (RTX 5090 32 GB) | **`Row 5i` 全量回归 + Route B 二轮超参 / Tier-2 迁移** | 1) `row5g_focal_surface:pstudio (156)` (`~2h` 剩余)<br>2) `row5g_target_surface:pstudio_minival (50)`（即将完成） | **队列 1（已排入 `run_5090_row5i_followup.sh`，~15 min）**：`row5i_long_horizon_loop_pgo` @ `sintel (21)`、`tum_dynamics (4)`、`bonn (8)`、`pointodyssey (13)`<br>**队列 2（待 Route B v1 & 3090 Tier-2 落地后）**：Route B 消融扫参（如 `start_loop=10..15` / `num_chunks=4`）或 3090 最佳 Tier-2 权重在 `tapvid3d_pstudio_minival` / `adt_minival` 上的零样本评测 | 同上，本地 NVMe `< 100 GiB` |
| **`zbf-3090`** (RTX 3090 24 GB) | **Tier-2 $O(1)$ SSM 正式训练 + 16T NAS 数据同步 + 轻量补缺** | `tier2_paired_20261201`（`full_train_control` epoch 26/30 → `full_train_trusted` → `full_train_trusted_without_drift` → 留出测试 `PointOdyssey` + `PStudio`） | **纯 CPU 后台（立即执行，0 GPU 干扰）**：同步 24 段 `PointOdyssey train`（`7.0 GiB`）到 16T NAS 供 5090 训 Route B；持续 20 min 自动同步 GitHub<br>**Tier-2 完后（~12 min）**：`run_3090_light_tasks.sh`（Sintel `row3/4/5g_mkgauge` + Bonn `row4`），再跑 `Row 5i + 最佳 Tier-2` 联合评测 | 本地 `/mnt/data` + 16T NAS `/home/zbf/16t/f/zbf/` |
| **`B200`** (180 GB) | **超长室外 Oxford Spires + TUM Long + 外部基线终审** | 等待最新 `main` 指令 | **Stage 1（现在即可拉 `main` 开跑，~25 min）**：`TUM Long`（`row5g_no_gcr` & `row5i`）+ `Oxford christ-church-05` `Row 5i` 2×2 消融（`submap_gcr_only` / `no_gcr_loop_pgo_only` / `row5i_full`）<br>**Stage 2（等 5090 Route B `best.pt` 出炉）**：在 `TUM Long` 与 `Oxford christ-church-05` 上正面 PK `row5g_no_gcr` vs `row5i` vs `row7a` vs `row7b`<br>**Stage 3（决出胜者后）**：仅把最优方案扩展至 **Oxford 全 10 条路线（74,834 帧）** | B200 独立工作区 |

---

## 3. B200 立即执行的 Stage 1 命令（验证 Route A 拆解与 `Row 5i`）

```bash
git pull --ff-only origin main

# 1. TUM Long 拆解消融（约 6 分钟）：直接拆清 Clean Sim(3) vs Flat GCR vs Row 5i
python experiments_benchmark/run_full_benchmark.py \
  --method asymstream-row5g-no-gcr \
  --manifest "$ASSETS/manifests/tum_long.json" \
  --data-root "$DATA" --asset-root "$ASSETS" \
  --output "$OUTPUT/route_ab/tum_long_row5g_no_gcr"

python experiments_benchmark/run_full_benchmark.py \
  --method asymstream-row5i \
  --manifest "$ASSETS/manifests/tum_long.json" \
  --data-root "$DATA" --asset-root "$ASSETS" \
  --output "$OUTPUT/route_ab/tum_long_row5i"

# 2. Oxford christ-church-05 (3,961 帧) 2x2 因子实验（每组约 4-6 分钟，已启用 point_head_batch_size=8）
# 2a. Row 5i 完整版（Submap GCR + Loop-Subwindow Sim(3) PGO）
python experiments_benchmark/results/oxford_spires_b200_20261202/run_oxford.py \
  --assets "$ASSETS" --lingbot-source "$LINGBOT_V2" \
  --asym-source "$PWD" \
  --asym-config "$PWD/configs/ablations/row5i_long_horizon_loop_pgo.yaml" \
  --plan "$POSE_PLAN" --method row5i --scene christ-church-05 \
  --output "$OUTPUT/oxford_route_a/row5i_full_pose"

# 2b. 仅 Loop-Subwindow PGO（无 GCR）
python experiments_benchmark/results/oxford_spires_b200_20261202/run_oxford.py \
  --assets "$ASSETS" --lingbot-source "$LINGBOT_V2" \
  --asym-source "$PWD" \
  --asym-config "$PWD/configs/ablations/row5i_no_gcr_loop_pgo_only.yaml" \
  --plan "$POSE_PLAN" --method row5i --scene christ-church-05 \
  --output "$OUTPUT/oxford_route_a/row5i_loop_pgo_only_pose"

# 2c. 仅分层子图 GCR（无 Loop PGO）
python experiments_benchmark/results/oxford_spires_b200_20261202/run_oxford.py \
  --assets "$ASSETS" --lingbot-source "$LINGBOT_V2" \
  --asym-source "$PWD" \
  --asym-config "$PWD/configs/ablations/row5i_submap_gcr_only.yaml" \
  --plan "$POSE_PLAN" --method row5i --scene christ-church-05 \
  --output "$OUTPUT/oxford_route_a/row5i_submap_gcr_only_pose"

# 2d. Oxford Dense 384 帧（验证 CD 与 F1@4m）
python experiments_benchmark/results/oxford_spires_b200_20261202/run_oxford.py \
  --assets "$ASSETS" --lingbot-source "$LINGBOT_V2" \
  --asym-source "$PWD" \
  --asym-config "$PWD/configs/ablations/row5i_long_horizon_loop_pgo.yaml" \
  --plan "$DENSE_PLAN" --method row5i --scene christ-church-05 \
  --output "$OUTPUT/oxford_route_a/row5i_full_dense"
```

### B200 Stage 2 命令（等 5090 训练完 Route B `best.pt` 后执行）
```bash
# 将 5090 产出的 best.pt 拷至 $LATENT_CKPT 后，直接正面对比 Route B (row7a) 与 Route A+B (row7b)
python experiments_benchmark/run_full_benchmark.py \
  --method asymstream-row7a \
  --override "latent_adapter.checkpoint=$LATENT_CKPT" \
  --manifest "$ASSETS/manifests/tum_long.json" \
  --data-root "$DATA" --asset-root "$ASSETS" \
  --output "$OUTPUT/route_ab/tum_long_row7a"

python experiments_benchmark/run_full_benchmark.py \
  --method asymstream-row7b \
  --override "latent_adapter.checkpoint=$LATENT_CKPT" \
  --manifest "$ASSETS/manifests/tum_long.json" \
  --data-root "$DATA" --asset-root "$ASSETS" \
  --output "$OUTPUT/route_ab/tum_long_row7b"
```

---

## 4. 最终选型与论文定稿判据（完全指标驱动）

1. **先看 `row5g_no_gcr` vs `row5g` vs `row5i`（Bonn / TUM Dyn / TUM Long / PO / Oxford）**：
   - 若 `row5i` 在 `Oxford` 明显低于纯 $\operatorname{Sim}(3)$ 的 `5.83 m`（同时 `RPE-800 < 4.00 m`）且不损 `TUM Long / Bonn / PO` → **Route A（共视层级 GCR + 神经回环子窗 PGO）直接成立**。
2. **再看 `row7a`（Route B）与 `row7b`（Route A+B）的零样本泛化**：
   - 若 `row7a` 在未见过的真实场景（`Bonn`、`TUM Dynamics`、`TUM Long`、`Oxford`）稳定超越 `row5g_no_gcr`，说明**特征空间 $O(1)$ 跨块隐状态记忆本身就是高泛化的架构级核心创新**；
   - 若 `row7b` 同时超越 `row5i` 和 `row7a`，直接采用 **Route A+B 联合架构**（特征级隐状态记忆 + 拓扑级神经回环 PGO + Tier-2 $O(1)$ SSM 追踪精修）作为最终论文主方法！
