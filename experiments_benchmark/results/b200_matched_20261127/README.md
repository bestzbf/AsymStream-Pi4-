# B200 同口径基线评估

原项目代码基准为 `8f21c12`。通过同一份数据加载器输入 RGB 和查询，评分调用项目的外部预测评估器。逐视频对比了输入和 GT 的 SHA‑256，汇总按序列等权平均。运行设备为 NVIDIA B200，运行时为 PyTorch 2.11.0＋CUDA 12.8。

## Sintel 位姿与深度

覆盖本次具备完整 RGB、深度和位姿的 **14/21 个场景，共 624 帧**。所有方法都在每个入选场景使用完整时间序列。位姿采用逐序列 Sim(3) 对齐，深度采用逐序列的尺度对齐。

| 方法 | ATE RMSE ↓ | RPE-t ↓ | AbsRel ↓ | δ<1.25 ↑ |
| --- | ---: | ---: | ---: | ---: |
| 原版 Pi4 | 0.0125 | 0.0087 | 0.2385 | 68.21% |
| AsymStream-Pi4 Tier‑1 | 0.0609 | 0.0287 | 0.2409 | 67.32% |
| LingBot‑Map 2.0 Base Streaming | 0.0375 | 0.0130 | 0.5338 | 56.03% |
| StreamVGGT | 0.1389 | 0.0399 | 0.3190 | 54.00% |
| InfiniteVGGT | 0.1389 | 0.0399 | 0.3190 | 54.00% |
| CUT3R 512 DPT | 0.1347 | 0.0389 | 0.8584 | 37.77% |
| MonST3R | 0.0984 | 0.0249 | 0.3463 | 48.50% |
| PAGE‑4D NoMask | 0.0968 | 0.0427 | 0.2403 | 71.52% |

MonST3R 使用 SEA-RAFT、SAM2.1 Hiera Large 和 300 次迭代的全局对齐。SAM2 通过兼容路径生成掩码，跳过可选 CUDA 扩展提供的孔洞填补。

## TAPVid‑3D 稀疏跟踪

试跑面板共 **4 段、683 帧**。PStudio 选 basketball、boxes 各一段，ADT 和 DriveTrack 各选一段。三种对比跟踪器均用 VGGT‑Ω‑1B‑512 估计深度、内参和位姿。三维轨迹在逐帧相机坐标下评分，使用项目的 query-first 和 median 对齐配置。 Tier‑1 补跑了同一段 DriveTrack，使用自身预测的几何与轨迹。

| 数据集 | 序列数 | 方法 | AJ‑3D ↑ | APD‑3D ↑ | OA ↑ |
| --- | ---: | --- | ---: | ---: | ---: |
| PStudio | 2 | VGGT‑Ω＋CoTracker3 Offline | 70.21% | 86.36% | 84.25% |
| PStudio | 2 | VGGT‑Ω＋TAPIP3D | 73.00% | 86.80% | 85.82% |
| PStudio | 2 | VGGT‑Ω＋SpatialTrackerV2 Offline | 69.51% | 85.15% | 83.79% |
| PStudio | 2 | AsymStream-Pi4 Tier‑1 | 76.03% | 87.66% | 88.10% |
| ADT | 1 | VGGT‑Ω＋CoTracker3 Offline | 86.24% | 94.94% | 93.18% |
| ADT | 1 | VGGT‑Ω＋TAPIP3D | 74.36% | 80.36% | 94.61% |
| ADT | 1 | VGGT‑Ω＋SpatialTrackerV2 Offline | 70.67% | 81.39% | 90.87% |
| DriveTrack | 1 | VGGT‑Ω＋CoTracker3 Offline | 94.04% | 94.48% | 99.20% |
| DriveTrack | 1 | VGGT‑Ω＋TAPIP3D | 94.46% | 94.99% | 99.25% |
| DriveTrack | 1 | VGGT‑Ω＋SpatialTrackerV2 Offline | 83.79% | 84.00% | 99.74% |
| DriveTrack | 1 | AsymStream-Pi4 Tier‑1 | 77.02% | 77.21% | 99.74% |

Tier‑1 在这段 DriveTrack 的 10,929 个查询帧及之后的轨迹位置均有三维坐标。推理耗时 521 秒，逐视频耗时记录在结果 JSON 中。

DriveTrack 归档拆解显示，Tier‑1 在该段的主要差距与等效焦距偏低、起点射线偏差有关。 [详细诊断与复算](drivetrack_decomposition.md)

Tier‑1 已完成 PStudio 两段试跑。旧版 ADT 单段已停止，单卡队列接续指定数据包的全量评估。 [B200 全量结果](../b200_full_single_gpu_20261128/README.md)

[逐场景结果与输入指纹](results.json) · [权重与复现命令](../../BASELINE_ASSETS.md)
