# AsymStream-Pi4

基于冻结 **$\pi^4$（`arXiv:2611.23144`）** 的 **$O(1)$ 恒定显存流式 4D 重建与长时 3D 点追踪研究框架**（面向单卡 RTX 3090 24 GB，并支持高显存 A100/H100/H200 上界与外部 SOTA 方法统一评测）。

## 多机高显存评测与外部基线整理包（重点）
所有用于**高显存服务器跑原始 $\pi^4$ 大显存上界**、**外部对比方法统一评测**以及**当前 RTX 3090 已完成实验快照**已统一归档在 [`experiments_benchmark/`](experiments_benchmark/README.md)：
* [`experiments_benchmark/README.md`](experiments_benchmark/README.md) — 高显存服务器 4 步开箱复现指南。
* [`experiments_benchmark/RESULTS_SUMMARY.md`](experiments_benchmark/RESULTS_SUMMARY.md) — RTX 3090 已完成全量实验结果汇总（`PointOdyssey test` 13 序列 29,499 帧、`TUM(4)`、`Bonn(8/8)`、`PointOdyssey sample` Wave 1–3）。
* [`experiments_benchmark/EXTERNAL_BASELINES.md`](experiments_benchmark/EXTERNAL_BASELINES.md) — 外部对比方法清单（`LingBot-Map 2.0`, `InfiniteVGGT`, `StreamVGGT`, `CUT3R`, `MonST3R`, `PAGE-4D`, `TAPIP3D`, `SpatialTrackerV2`, `CoTracker3`）与 `.npz` 导出规范。
* [外部基线权重、代码版本与复现命令](experiments_benchmark/BASELINE_ASSETS.md) · [B200 同口径基线结果](experiments_benchmark/results/b200_matched_20261127/README.md)。
* [`experiments_benchmark/DATASETS_AND_PROTOCOLS.md`](experiments_benchmark/DATASETS_AND_PROTOCOLS.md) — 统一评测数据集与指标对齐协议。
* [`experiments_benchmark/eval_external_predictions.py`](experiments_benchmark/eval_external_predictions.py) & [`merge_multi_server_tables.py`](experiments_benchmark/merge_multi_server_tables.py) — 外部基线统一评测与多机结果自动合并脚本。
* [`docs/SOTA_INNOVATION_LIBRARY.md`](docs/SOTA_INNOVATION_LIBRARY.md) — 2025–2026 前沿研究调研与 `M1`–`M12` 架构升级设计文档。

## 环境激活
```bash
conda activate pi4_stream
python scripts/check_datasets.py
```
> 若在新高显存机器复现，请先运行 `bash experiments_benchmark/setup_eval_server.sh` 和 `bash experiments_benchmark/download_eval_datasets_only.sh`。

## 核心目录结构
* `experiments_benchmark/` — 高显存上界配置、外部基线统一评测、只下评测集脚本、已出实验快照。
* `asymstream_pi4/` — 本研究框架全部核心实现：
  * `memory/`: `AnchorManager`（静态全局锚 + 自适应外观刷新锚 + Multi-Template Memory）、`HybridWindowScheduler`（$|V_k| \le 64$）、`QueryTokenBank`、`StaticTrajectoryBank` 与双分支非对称 KV 路由。
  * `geometry/`: `DynamicMaskedSim3Stitcher`（动态掩码双锚 Huber-IRLS $\operatorname{Sim}(3)$ 配准、SALAD 尺度锚定与双向 GCR 重巩固）。
  * `pi4_adapter.py`: 冻结 $\pi^4$ 适配器（共享 DINOv3 BF16 缓存、Geometry/Motion 双分支路由、跨块远距 Query Tracker 特征缓存、FastVGGT 分层合并）。
  * `models/ssm_refiner.py`: Tier 2 跨块双态 SSM / GatedDeltaNet + 3D N2N 空间耦合 + Z-Buffer 遮挡校准头。
  * `pipelines/`: 完整涵盖 **Row 0 – Row 6c** 消融与基线管线。
  * `datasets/` & `evaluation/`: 统一加载与评测 `PointOdyssey`、`TAPVid-3D`、`TUM`、`Bonn`、`MPI-Sintel`、`Dynamic Replica`、`Stereo4D`、`Long3D`。
* `configs/ablations/` — `row0_full_joint.yaml` ~ `row6c_asymstream_best_tier1_deltanet.yaml`。
* `scripts/` — 单机评测、多域特征缓存、Tier-2 训练与全自动实验流水线。

## 常用评测命令
```bash
# 1. 在高显存服务器 (80GB+) 一键跑原始 Pi4 全量上界与大窗对照 + 合并表格
bash experiments_benchmark/run_high_vram_pi4_baselines.sh

# 2. 单组实验评测 (例如 Row 5 在 PointOdyssey test 上)
python scripts/run_eval.py --config configs/ablations/row5_asymstream_tier1.yaml --dataset pointodyssey --split test

# 3. 评测外部方法导出的 .npz 并与本地表合并
python experiments_benchmark/eval_external_predictions.py --method lingbot_map2 --dataset bonn --pred-dir /path/to/preds
python experiments_benchmark/merge_multi_server_tables.py
```
