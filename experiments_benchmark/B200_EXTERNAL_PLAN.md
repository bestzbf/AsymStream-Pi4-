# B200 大显存对比方法执行清单与分工指引

本文件已固定 **B200（180 GB）最划算、不重跑、防卡死** 的完整对比方法运行顺序；所有配置已入库，直接在 B200 拉取最新 `main` 后按 **P0 → P1 → P2** 顺序开跑即可。

---

## 一、双机严格不重叠分工总表（严禁重复耗卡！）

B200 此前已完成并在 [`coverage.json`](results/b200_full_single_gpu_20261128/coverage.json) 归档了 **17 个任务**：
* **Sintel（21/21 全 8 方法）**：`asymstream-tier1`, `pi4-joint`, `lingbot-map-v2-causal`, `infinitevggt`, `streamvggt`, `cut3r`, `page4d`, `monst3r`。
* **AsymStream Tier-1**：`tum_dynamics (4/4)`, `bonn (8/8)`, `tum_long (2/2)`, `pointodyssey_sample (2/2)`, `pointodyssey_test (13/13)`, `tapvid3d_pstudio (156/156)`。
* **VGGT-Ω + TAPIP3D**：`tapvid3d_pstudio (156/156)`, `tapvid3d_adt (156/156)`, `tapvid3d_drivetrack (56/56)`。

| 数据集 | 本机 RTX 3090（24 GB）独占任务 | B200（180 GB）已完成 | B200 独占待跑队列（[`jobs_external_priority.json`](results/b200_full_single_gpu_20261128/jobs_external_priority.json)） |
| :--- | :--- | :--- | :--- |
| **`tum_dynamics (4)`** | `row0–5f` 全系列消融 | `asymstream-tier1` | **P0**：7 个外部 Pose+Depth（`pi4-joint`…`monst3r`） |
| **`bonn (8)`** | `row2–5f` 全系列消融 | `asymstream-tier1` | **P0**：7 个外部 Pose+Depth（`pi4-joint`…`monst3r`） |
| **`tum_long (2)`** | 不跑（已由 B200 完成） | `asymstream-tier1` | **P0**：7 个外部 Pose+Depth（`pi4-joint`…`monst3r`） |
| **`sintel (21)`** | 仅跑新方法 `row5d`（**已同步跳过 `row2`/`row5`**） | **全 8 方法（21/21）** | **0 项（已全部完成）** |
| **`pointodyssey_test (13)`** | 训练 Stage-2 + `row0–row6c` 我方消融 | `asymstream-tier1` | **P1**：6 个 Pose+Depth + 3 个 3D Tracker |
| **`tapvid3d_pstudio (156)`** | 仅跑 `row2`/`row5d`/`row6`/`row6b`/`row6c`（**已同步跳过 `row5`**） | `asymstream-tier1`, `omega-tapip3d` | **P2**：`omega-cotracker3`, `omega-spatialtrackerv2` |
| **`tapvid3d_drivetrack (56)`** | 不跑 | `omega-tapip3d` | **P2**：加速版 `asymstream-tier1`, `cotracker3`, `spatialtrackerv2` |
| **`tapvid3d_adt`** | 不跑 | 三个 `omega-*` 追踪器均已完成分包 156 段 | Row 5 使用固定 12 段开发集，从归档按场景读取 |

> **零重复同步命令（RTX 3090 侧已执行）**：运行 [`sync_b200_coverage_to_outputs.py`](sync_b200_coverage_to_outputs.py) 后，B200 已完成的 `row5_asymstream_tier1`（`tapvid3d_pstudio` 156/156 与 `sintel` 21/21）会自动写入 `outputs/`（不覆盖 3090 已跑出的 `tum_dynamics`/`bonn`/`pointodyssey`），让 `master_experiment_pipeline.sh` 自动 `[SKIP]`，直接省下 ~28 小时重复评测。

B200 按 P0 → P1 → P2 发布评估结果。早期 Row 5 使用 GPU 跟踪缓冲，最早 6 段平均每段 69.9 分钟。后续归档的 71 段中位数为 15.5 分钟。当前开发队列已移除该方法的 ADT 156 段全跑任务。[全量评估报告](results/b200_full_single_gpu_20261128/README.md) · [ADT 开发集与计时](results/adt_quick_20261202/README.md)

---

## 二、优先执行队列（[`jobs_external_priority.json`](results/b200_full_single_gpu_20261128/jobs_external_priority.json)）

### P0 · 真实动态与超长回环的位姿和深度

14 条视频按 7 个外部方法评估，共 98 次全长度运行。Sintel 每段为 20–50 帧，每层至多积累 29,850 个图像和特殊 token，低于 InfiniteVGGT 的初始层预算 50,000。长序列会逐段记录实际剪枝次数、删除 token 数和显存结果。
* **`tum_dynamics`（4 条）**：`pi4-joint`, `lingbot-map-v2-causal`, `infinitevggt`, `streamvggt`, `cut3r`, `page4d`, `monst3r`
* **`bonn`（8 条）**：同上 7 个外部 Pose+Depth 方法
* **`tum_long`（2 条实测 2,334 和 2,584 帧）**由 RGB 与 GT 时间戳配对后得到，使用同样的 7 个外部位姿和深度方法。

### P1（核心长程主表）：`pointodyssey_test`（13 条，1,149–4,325 帧）
本次已解锁 `run_full_benchmark.py` 与 `run_matched_baseline.py` 在 `pointodyssey` 上的外部 Pose+Depth 与 Tracker 评估：
* **Pose + Depth 组（6 个外部方法）**：`pi4-joint`, `lingbot-map-v2-causal`, `infinitevggt`, `streamvggt`, `cut3r`, `page4d`（直接拿到 180 GB B200 下原版 $\pi^4$ 精确断崖与长程漂移对比）
* **3D Tracking 组（3 个外部追踪器）**包括 `omega-tapip3d`、`omega-cotracker3` 和 `omega-spatialtrackerv2`。3D 轨迹使用预测首帧作为世界坐标基准，2D 轨迹投影使用预测内参。

### P2（三域追踪对比与 ADT 开发筛选）
* `tapvid3d_pstudio (156)`：`omega-cotracker3`, `omega-spatialtrackerv2`
* `tapvid3d_drivetrack (56)`：`asymstream-tier1`（必开加速）、`omega-cotracker3`, `omega-spatialtrackerv2`
* ADT 的三个外部方法已各完成 `adt_batch_9` 的 156 段。Row 5 从中复用已完成的 12 段。最终候选按上游 `minival` 50 段评估。[固定名单](results/adt_quick_20261202/panel.json)

---

## 三、B200 一键可续跑命令

下面的启动器适用于独立复现。当前 B200 生产队列负责完整矩阵和 GitHub 发布。

```bash
# 0. 拉取包含稀疏采样加速与 PointOdyssey 外部评估支持的最新 main
git pull --ff-only origin main

# 1. 先跑 P0（14 条真实视频跑齐 7 个外部方法，最快补齐 Pose+Depth 主表）
bash experiments_benchmark/run_b200_external_queue.sh \
  --tier p0 \
  --gpu 0 \
  --data-root "$DATA" \
  --asset-root "$ASSETS" \
  --output-root "$OUTPUT_B200"

# 2. 再跑 P1（PointOdyssey test 13 条超长序列，同时测 6 个 Pose+Depth + 3 个 3D Tracker）
bash experiments_benchmark/run_b200_external_queue.sh \
  --tier p1 \
  --gpu 0 \
  --data-root "$DATA" \
  --asset-root "$ASSETS" \
  --mvmc-root "$MVMC_LIB" \
  --output-root "$OUTPUT_B200"

# 3. 补齐其余 TAPVid-3D 追踪任务和 DriveTrack Tier-1
bash experiments_benchmark/run_b200_external_queue.sh \
  --tier p2 \
  --gpu 0 \
  --data-root "$DATA" \
  --asset-root "$ASSETS" \
  --mvmc-root "$MVMC_LIB" \
  --pi4-source "$PI4_SOURCE" \
  --output-root "$OUTPUT_B200"
```

* 说明：脚本会自动从 [`coverage.json`](results/b200_full_single_gpu_20261128/coverage.json) 导出冻结的 `<group>.json` 清单，按场景原子落盘并断点续跑，单项失败会记入 `failed_jobs.log` 并继续下一项。

---

## 四、RTX 3090 正式版 Tier-2 权重就绪后的 P3 收官（明日）

RTX 3090 产出的正式版 Stage-2 权重可拷到 B200 评估。ADT 先用固定开发集选择版本，最终候选再用官方 `minival`。其他数据集继续按各自的计划运行。[评估入口](../scripts/run_eval.py)

---

## 五、P0-Oxford 超长程闭环与 Route A vs Route B 终审计划

针对 `christ-church-05`（3,961 帧）暴露出的扁平 60 帧 GCR 共视断层（`ATE 38.97 m`）与 `point_head split(1)` 耗时黑洞（`1,341 s`），以及进一步提升创新深度的双路线并行验证需求：
- **Route A（训练无关拓扑流式 + Tier-2 追踪）**：`row5g_no_gcr`（纯 Clean $\operatorname{Sim}(3)$ 对照）、`row5i_submap_gcr_only`、`row5i_no_gcr_loop_pgo_only`、`row5i_long_horizon_loop_pgo`（分层共视子图 GCR + 冻结 $\pi^4$ 视觉回环子窗 $\operatorname{Sim}(3)$ PGO + `point_head_batch_size=8` + 懒尺度数组）。
- **Route B（冻结底座内部可训练 $O(1)$ 跨块隐状态适配器）**：`row7a_latent_adapter_no_gcr`（`LatentRecurrentCrossChunkAdapter`, ~4.1M 参数, 32 KB 状态）与 `row7b_latent_adapter_plus_row5i`（Route A+B 联合架构）。

完整三服务器分工与 B200 Stage 1（立即开跑）/ Stage 2 / Stage 3 一键命令详见：
- [`docs/ROUTE_AB_EXPERIMENT_SCHEDULE.md`](../docs/ROUTE_AB_EXPERIMENT_SCHEDULE.md)
- [`docs/OXFORD_LONG_HORIZON_FIX_PLAN.md`](../docs/OXFORD_LONG_HORIZON_FIX_PLAN.md)
