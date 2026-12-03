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

## 2. 三台服务器按显存硬阈值分工（严格零浪费、零重复）

> **核心分配铁律**：**`B200 (180 GB)` 只跑 5090/3090 显存装不下（`> 30 GiB`）的大显存基线与最终一次对齐发榜；所有 `≤ 28 GiB` 的我方消融、调参（含 `Oxford Christ Church-05` 仅 `7.6 GiB` 与 `TUM Long` 仅 `5.5 GiB`）以及 Route B 训练，全部下沉到 `weidian-5090 (2× 32 GB)`！**

| 服务器与硬件 | 显存定位 | **专属负责任务（严格不重叠）** | **明确不跑（防止浪费）** | 存储策略 |
| :--- | :---: | :--- | :--- | :--- |
| **`B200`** (180 GB) | **`> 30 GiB` 专属高显存终审机** | ① **所有会 OOM / 超 32 GB 的外部基线**：`pi4-joint`（`43–178 GiB`）、`Stable3R-full`（`174 GiB`）、`Stable3R-bounded` 长序列（`TUM Long 37.7 GiB`、`PointOdyssey 43.5 GiB`）、`StreamVGGT`（`113–173 GiB`）、`PAGE-4D / MonST3R`（`176 GiB`）、`CUT3R`（`51–67 GiB`）、`VGGT-Ω + TAPIP3D / CoTracker3 / SpatialTrackerV2` 长程（`35–177 GiB`）；<br>② **未来新增高显存外部 SOTA 基线**（`Point4D / HorizonStream / RetrieveVGGT` 等）；<br>③ **仅最终定稿一次发榜**：在 5090 决出最终主方法（Route A / B / A+B 胜者）后，如全 10 条 Oxford TLS 资产仅在 B200，则在 B200 跑**最终一次**全量正式发榜。 | ❌ **不再在 B200 反复跑 `< 24 GiB` 的我方调参/消融**（`Row 5i-v2`、`Row 7a/7b` 在 `Christ Church-05` / `TUM Long` / `Bonn` / `PointOdyssey` 等均改由 5090 跑！） | B200 独立工作区 |
| **`weidian-5090` GPU 0 & GPU 1** (2× RTX 5090 32 GB, 251 GiB RAM) | **`≤ 28 GiB` 主力高速消融 + Oxford/TUM-Long 调参 + Route B 训练机** | **GPU 0**：<br>① 当前：`row5g:pstudio (156)` 收尾 + **Route A 拆解消融**（`row5g_no_gcr` / `row5g_no_asym_kv` / `row5i_no_gcr_loop_pgo_only` @ `tum_dynamics / bonn / pointodyssey`）<br>② 随后自动：**Route B 训练**（`LatentRecurrentCrossChunkAdapter`, ~12–16 GiB, NAS 24 段 `PointOdyssey train`）+ **`row7a` & `row7b` 留出评测**<br>③ **承接 `Oxford Christ Church-05`（仅 `7.6 GiB`！）与 `TUM Long`（仅 `5.5 GiB`！）的 `Row 5i-v2` / `Row 7a` / `Row 7b` 全量消融与调参**（需先把两份数据同步至 5.2 TB NAS `/media/f/zbf/asymstream_pi4_data/`）<br>**GPU 1**：<br>① 当前：`row5g_focal_surface:pstudio (156)` + **`Row 5i` 回归**（已完成 `sintel / tum_dynamics / bonn`，正在 `pointodyssey`）<br>② 随后：双卡并行跑 `Oxford` / `TUM Long`（2 路线并行 2× 提速）、Route B 二轮扫参、3090 Tier-2 最佳权重在 `TAPVid-3D minival` 的零样本迁移 | ❌ 不跑 `> 28 GiB` 的离线/全历史外部基线<br>❌ 数据集与大缓存绝不放本地 NVMe | 本地 NVMe 严守 **`< 100 GiB`**（当前 `14.05 GiB`）；全部数据集（含未来 `oxford_spires` / `tum_long`）、Route B 权重、memmap 临时文件与结果全落 **5.2 TB NAS `/media/f/zbf/`** |
| **`zbf-3090`** (RTX 3090 24 GB, 125 GiB RAM) | **`≤ 20 GiB` Tier-2 专属训练 + 数据中转 + 轻量补缺机** | ① **Tier-2 $O(1)$ SSM 正式训练与留出评测**：当前 `tier2_paired_20261201`（`full_train_trusted` → `drift_ablation` → `PointOdyssey` & `PStudio` 留出测试 + 权重同步 NAS）<br>② **Tier-2 完后**：`run_3090_light_tasks.sh`（Sintel `row3/4/5g_mkgauge` + Bonn `row4`, ~12 min）+ `Row 5i-v2 / Row 7b + 最佳 Tier-2` 融合评测<br>③ **CPU 后台**：往 16T NAS 同步数据（已完成 24 段 `PointOdyssey train` `7.0 GiB`，后续拉取 `TUM Long` / 接收 `Oxford`）+ 20 分钟 GitHub 进度自动同步 | ❌ 不跑 5090 在跑的重耗时 `TAPVid-3D` 全量<br>❌ 不跑 `> 20 GiB` 任务 | 本地 `/mnt/data`（全量训练集）+ 16T NAS `/home/zbf/16t/f/zbf/` |

> **将 `Oxford Christ Church-05` 与 `TUM Long` 迁至 5090 的唯一前置步骤（零占本地盘）**：
> - **`TUM Long`**（~4 GB）：可直接从公开 TUM RGB-D 源下载至 NAS `/home/zbf/16t/f/zbf/asymstream_pi4_data/tum_long/`（5090 立即可见）。
> - **`Oxford Christ Church-05`**（单路线仅数 GB，显存实测仅 `7.59 GiB`，5090 251 GiB RAM + 5.2 TB NAS 绰绰有余）：把 B200 上已准备好的 `christ-church-05` rectified cam0 RGB + GT + `POSE_PLAN` / `DENSE_PLAN` 同步到 5.2 TB NAS `/media/f/zbf/asymstream_pi4_data/oxford_spires/`（或直接从 HuggingFace `ori-drs/oxford_spires_dataset` 下到 NAS），5090 双卡即可完全接管后续所有 `Row 5i-v2` / `Row 7a` / `Row 7b` 调参与复测！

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
