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
| **`tapvid3d_adt (156)`** | 不跑 | `omega-tapip3d` | **P2**：加速版 `asymstream-tier1`, `cotracker3`, `spatialtrackerv2` |

> **零重复同步命令（RTX 3090 侧已执行）**：运行 [`sync_b200_coverage_to_outputs.py`](sync_b200_coverage_to_outputs.py) 后，B200 已完成的 `row5_asymstream_tier1`（`tapvid3d_pstudio` 156/156 与 `sintel` 21/21）会自动写入 `outputs/`（不覆盖 3090 已跑出的 `tum_dynamics`/`bonn`/`pointodyssey`），让 `master_experiment_pipeline.sh` 自动 `[SKIP]`，直接省下 ~28 小时重复评测。

> ⚠️ **先查当前卡在 `tapvid3d_adt` (`asymstream-tier1`) 的旧进程**：  
> 旧进程跑一条 300 帧视频需要 `~71 分钟 (0.07 FPS)`，156 条会烧掉 4–7 天机时。请先停掉未加速的旧 `adt` 进程，`git pull origin main` 拉取含 **GPU 稀疏先采样 (`287b708`)** + **`--tracker-window-on-gpu`** 的最新代码，**优先跑下面的 P0 和 P1**，最后再续跑 `P2`。

---

## 二、优先执行队列（[`jobs_external_priority.json`](results/b200_full_single_gpu_20261128/jobs_external_priority.json)）

### P0（最优先 · 收益最高 · 总共仅 14 条视频）：真实动态 + 超长回环 Pose & Depth 对比
目前 `Sintel` 只有 20–50 帧，`StreamVGGT` 与 `InfiniteVGGT` 尚未触发内存剪枝分化，且 `TUM Dynamics / Bonn / TUM Long` 主表还缺 7 个外部对比方法：
* **`tum_dynamics`（4 条）**：`pi4-joint`, `lingbot-map-v2-causal`, `infinitevggt`, `streamvggt`, `cut3r`, `page4d`, `monst3r`
* **`bonn`（8 条）**：同上 7 个外部 Pose+Depth 方法
* **`tum_long`（2 条，2,585f & 2,965f）**：同上 7 个外部 Pose+Depth 方法（测 180 GB 下原版 `pi4-joint` OOM 边界与 `StreamVGGT` vs `InfiniteVGGT` 真机超长分水岭）

### P1（核心长程主表）：`pointodyssey_test`（13 条，1,149–4,325 帧）
本次已解锁 `run_full_benchmark.py` 与 `run_matched_baseline.py` 在 `pointodyssey` 上的外部 Pose+Depth 与 Tracker 评估：
* **Pose + Depth 组（6 个外部方法）**：`pi4-joint`, `lingbot-map-v2-causal`, `infinitevggt`, `streamvggt`, `cut3r`, `page4d`（直接拿到 180 GB B200 下原版 $\pi^4$ 精确断崖与长程漂移对比）
* **3D Tracking 组（3 个外部追踪器）**：`omega-tapip3d`, `omega-cotracker3`, `omega-spatialtrackerv2`（自动通过预测 `camera_poses` 将相机系 3D 轨迹转入 PointOdyssey 世界系评分）

### P2（补齐三域追踪 + 加速版 ADT/DriveTrack）
* `tapvid3d_pstudio (156)`：`omega-cotracker3`, `omega-spatialtrackerv2`
* `tapvid3d_drivetrack (56)`：`asymstream-tier1`（必开加速）、`omega-cotracker3`, `omega-spatialtrackerv2`
* `tapvid3d_adt (156)`：`asymstream-tier1`（必开加速继续断点续跑）、`omega-cotracker3`, `omega-spatialtrackerv2`

---

## 三、B200 一键可续跑命令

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

# 3. 最后补齐 P2（其余 TAPVid-3D 追踪器 + 开启双加速的 ADT/DriveTrack Tier-1）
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

本机 RTX 3090 训完正式版 Stage-2 权重（`checkpoints/tier2_ssm/best.pt` 与 `checkpoints/tier2_deltanet/best.pt`，各 ~5 MB）后，可把两个权重拷上 B200，用 [run_eval.py](../scripts/run_eval.py) 在高并发/快速单卡上直接补齐 `row5b`（GCR）与 `row6 / row6b / row6c` 在全量 `PStudio / ADT / DriveTrack / TUM Long / Sintel` 上的终稿结果。
