# AsymStream-Pi4

基于冻结 **$\pi^4$（`arXiv:2611.23144`）** 的 **$O(1)$ 恒定显存流式 4D 重建与长时 3D 点追踪研究框架**（在单卡 RTX 3090 24 GB 上仅占 `~4.5–5.5 GiB` 显存无限流式运行，并支持 180 GB B200 上界与外部 SOTA 方法统一评测）。

## 模型架构与创新文档（重点）
* **[`docs/MODEL_ARCHITECTURE_AND_INNOVATIONS.md`](docs/MODEL_ARCHITECTURE_AND_INNOVATIONS.md)** — **完整模型创新结构总览**（端到端架构图、数学公式、六大核心创新与代码精确映射、Row 0–Row 6d 消融矩阵、复杂度与显存分析）：
  1. **有界混合窗与非对称双分支路由**：$|V_k| \le 64$ 混合锚窗（含 $T \le 64$ 单块直通）、共享 BF16 DINOv3 LRU 缓存、Geometry 零均值 PAGE-4D 动态键软抑制 + `StaticTrajectoryBank`、Motion `QueryTokenBank`（Origin 保护 + TTT 门控刷新）。
  2. **逆深度加权与重叠姿态一致 $\operatorname{Sim}(3)$ 拼接**：$1/(d^2+1)$ 逆深度降噪、Huber-IRLS 尺度自适应相机三脚架姿态一致性、无偏尺度估计与重叠区 $\operatorname{SE}(3)$ SLERP 平滑融合。
  3. **位姿锚定双向几何重巩固（Pose-Anchored Bidirectional GCR，`row5g`）**：质量感知时间分桶 + 回环关键帧（$|R| \le 60$）、相机局部几何残差验收 + 低视差保尺度、精确位姿锚定轨迹形变（零原点杠杆下垂且严格满足相机射线重投影不变）并原地重写全局工作记忆。
  4. **持久化双锚 3D 追踪与稀疏优先 GPU 3D 提升**：Origin + Refresh 双锚融合、DINOv3 多模板外观记忆、Z-Buffer 候选重排与稀疏采样 GPU 提升。
  5. **Tier-2 $O(1)$ 显存流式双态精修（`row6 / row6b / row6d`）**：12 维物理 Z-Buffer / 外观 / 真实接缝特征、SelectiveDiagonalSSM（Kogge-Stone 并行扫描）与 Chunkwise Parallel WY GatedDeltaNet、3D $k$-NN + Virtual-Track N2N 空间耦合、严格 $O(1)$ 显存分块流式推理（`forward_streaming`）、清晰帧保护门控与 Z-Buffer/认知不确定度可见性融合。
  6. **双口径官方评测与严格可复现体系**：内置 DeepMind 官方焦距自适应 TAPVid-3D 评分器（全时段 + 在线查询后双口径）、Tier-2 缺失权重强制报错与 SHA-256 配置/权重指纹留痕。
* **[`docs/SOTA_INNOVATION_LIBRARY.md`](docs/SOTA_INNOVATION_LIBRARY.md)** — 2025–2026 前沿研究调研与 `M1`–`M12` 原始设计库。

## 多机高显存评测与外部基线整理包
所有用于**高显存服务器跑原始 $\pi^4$ 大显存上界**、**外部对比方法统一评测**以及**双机实测汇总**归档在 [`experiments_benchmark/`](experiments_benchmark/README.md)：
* [`experiments_benchmark/README.md`](experiments_benchmark/README.md) — 高显存服务器复现指南。
* [`experiments_benchmark/B200_EXTERNAL_PLAN.md`](experiments_benchmark/B200_EXTERNAL_PLAN.md) — 双机（RTX 3090 + B200）严格零重复分工与 P0/P1/P2 执行清单。
* [`experiments_benchmark/results/b200_full_single_gpu_20261128/README.md`](experiments_benchmark/results/b200_full_single_gpu_20261128/README.md) — B200 单卡全量评估与外部基线实时结果总表。
* [`experiments_benchmark/RESULTS_SUMMARY.md`](experiments_benchmark/RESULTS_SUMMARY.md) — RTX 3090 消融与基准汇总。
* [`experiments_benchmark/EXTERNAL_BASELINES.md`](experiments_benchmark/EXTERNAL_BASELINES.md) & [`BASELINE_ASSETS.md`](experiments_benchmark/BASELINE_ASSETS.md) — 外部对比方法（`LingBot-Map 2.0`, `InfiniteVGGT`, `StreamVGGT`, `CUT3R`, `MonST3R`, `PAGE-4D`, `VGGT-Ω + TAPIP3D / CoTracker3 / SpatialTrackerV2`）与资产说明。
* [`experiments_benchmark/DATASETS_AND_PROTOCOLS.md`](experiments_benchmark/DATASETS_AND_PROTOCOLS.md) — 8 项基准数据集与指标对齐协议。
* [`experiments_benchmark/eval_external_predictions.py`](experiments_benchmark/eval_external_predictions.py) & [`merge_multi_server_tables.py`](experiments_benchmark/merge_multi_server_tables.py) — 外部基线统一评测与多机结果合并。

## 环境与测试
```bash
conda activate pi4_stream
PYTHONNOUSERSITE=1 pytest -v tests --ignore=tests/test_pi4_gpu_e2e.py
```

## 核心目录结构
* `docs/` — 模型创新架构说明（`MODEL_ARCHITECTURE_AND_INNOVATIONS.md`）与前沿方法调研库（`SOTA_INNOVATION_LIBRARY.md`）。
* `asymstream_pi4/` — 框架全部核心代码：
  * `memory/`: `HybridWindowScheduler`（$|V_k| \le 64$ 与单块直通）、`AnchorManager`、`QueryTokenBank`、`StaticTrajectoryBank`、非对称 KV 路由。
  * `geometry/`: `DynamicMaskedSim3Stitcher`（逆深度与姿态三脚架 $\operatorname{Sim}(3)$）、`blend_se3_pose`、`warp_trajectory_to_keyframe_poses`、`Sim3PoseGraphOptimizer`。
  * `pi4_adapter.py`: 冻结 $\pi^4$ 适配器（共享 DINOv3 BF16 缓存、Geometry/Motion 非对称路由、FastVGGT 分层合并）。
  * `models/ssm_refiner.py`: Tier-2 跨块双态 SSM / Chunkwise WY GatedDeltaNet + 3D N2N 空间耦合 + $O(1)$ 分块流式推理 + 可见性融合。
  * `pipelines/`: 完整涵盖 **Row 0 – Row 6d** 消融与基线管线。
  * `datasets/` & `evaluation/`: `PointOdyssey`、`TAPVid-3D`、`TUM Dynamics`、`TUM Long`、`Bonn`、`MPI-Sintel`、`Dynamic Replica`、`Stereo4D`，含官方焦距自适应 TAPVid-3D 评分器。
* `configs/ablations/` — `row0_full_joint.yaml` ~ `row5g_asymstream_pose_gcr.yaml` ~ `row6d_asymstream_gcr_ssm.yaml`。
* `scripts/` — 单机评测（`run_eval.py`）、多域特征缓存（`cache_tier2_features.py`）、Tier-2 训练（`train_tier2_refiner.py`）与精简收官队列（`post_row2_final_pipeline.sh`）。

## 常用评测命令
```bash
# 1. 旗舰版 Pose-Anchored GCR (Row 5g) 单机评测
python scripts/run_eval.py --config configs/ablations/row5g_asymstream_pose_gcr.yaml --dataset bonn --split test

# 2. 旗舰全套 Row 6d (Pose-Anchored GCR + Tier-2 O(1) Streaming SSM) 评测
python scripts/run_eval.py --config configs/ablations/row6d_asymstream_gcr_ssm.yaml --dataset pointodyssey --split test

# 3. B200 统一清单入口直接运行 Row 5g / Row 6d
python experiments_benchmark/run_full_benchmark.py \
  --manifest "$SCOPE_JSON" --data-root "$DATA" --asset-root "$ASSETS" \
  --method asymstream-row5g --output "$OUTPUT"
```
