# B200 单卡全量评估

全量按项目的八项评估协议执行。原始基线任务按单卡单进程运行。新增 Row 5g 评测可在获分配的 B200 上按场景并行，每次前向使用一张卡。输入使用长边 512 与完整时间序列。逐场景原子写入结果，后续运行从已完成的场景继续。 [项目评估协议](../../DATASETS_AND_PROTOCOLS.md)

| 数据集 | 本次范围 | 主要指标 |
| --- | --- | --- |
| TUM Dynamics | 4 个 walking 序列全长 | ATE、RPE、视频深度 |
| Bonn | 项目指定 8 段全长 | ATE、RPE、视频深度 |
| Sintel | 项目清单的 21 个动态场景，RGB、深度和位姿逐帧配对 | ATE、RPE、视频深度 |
| TUM Long | freiburg3 long office household 和 freiburg2 desk 全长 | ATE、RPE、视频深度 |
| PointOdyssey | test 13 段和 sample 2 段分别汇总，全长 | 位姿、深度、3D/2D 跟踪与长遮挡恢复 |
| TAPVid‑3D PStudio | `pstudio.tar.gz` 的 156 段 | AJ‑3D、APD‑3D、OA |
| TAPVid‑3D ADT | `adt_batch_9.tar.gz` 的全部场景 | AJ‑3D、APD‑3D、OA |
| TAPVid‑3D DriveTrack | `drivetrack_batch_12.tar.gz` 的全部场景 | AJ‑3D、APD‑3D、OA |

评估队列包含 Tier‑1 的全部八项、Sintel 的七种外部位姿与深度方法，以及 VGGT‑Ω＋TAPIP3D 的三项 TAPVid‑3D 对照。每个任务使用冻结的场景清单。ADT 和 DriveTrack 的范围按上表两份指定压缩包确定。 [TAPVid‑3D 发布目录](https://huggingface.co/datasets/ZhengGuangze/TAPVid-3D/tree/main) · [PointOdyssey 发布目录](https://huggingface.co/datasets/aharley/pointodyssey/tree/main)

之前的 RTX 3090 归档已覆盖 TUM Dynamics 4 段、Bonn 8 段、PointOdyssey test 13 段与 sample 2 段。B200 的早期匹配试跑覆盖 Sintel 14 段和少量 TAPVid‑3D 场景。新的全量报告使用逐场景输入和 GT 指纹校验复用项。 [RTX 3090 归档](../../RESULTS_SUMMARY.md) · [B200 匹配试跑](../b200_matched_20261127/README.md)

## 运行

冻结清单记录 `dataset`、`split`、`sequences`、`num_sequences` 和来源。单卡运行命令如下。对评估目录重复执行相同命令可续跑。

```bash
CUDA_VISIBLE_DEVICES="$GPU" python experiments_benchmark/run_full_benchmark.py \
  --manifest "$SCOPE_JSON" --data-root "$DATA" --asset-root "$ASSETS" \
  --method asymstream-tier1 --output "$OUTPUT"
```

用 `--verify-scope` 可在 CPU 上检查冻结清单和项目加载器是否一致。外部 TAPVid‑3D 对照还需要 `--mvmc-root`。结果记录完整覆盖、实际计分数与单卡 OOM 次数。

Tier‑1 的单卡跟踪任务可用显存常驻缓冲区。B200 实测和复现方法见 [跟踪性能诊断](tracking_performance.md)。

## 执行状态

<!-- single-gpu-status-start -->

| 全量清单 | 已核验场景数 |
| --- | ---: |
| sintel | 21 |
| tum_dynamics | 4 |
| bonn | 8 |
| tum_long | 2 |
| pointodyssey_sample | 2 |
| pointodyssey_test | 13 |
| tapvid3d_pstudio | 156 |
| tapvid3d_adt | 156 |
| tapvid3d_drivetrack | 56 |

按已归档的完整报告计，单卡补评进度为 P0 20/21 · P1 9/9 · P2 7/8。

旧版 ADT 归档 6 段，平均 69.9 分钟每段。同场景 AJ-3D 为 25.36% / 71.10%，APD-3D 为 63.06% / 83.30%，OA 为 52.92% / 93.50%（旧 Tier-1 / VGGT-Ω + TAPIP3D）。加速版独立计分。 加速版 Row 5 已归档 71 段，156 段任务已停。四种方法在固定 12 段上的 AJ、APD、OA 和 B200 耗时均已取齐。[查看同场景对照](../adt_quick_20261202/README.md)

| 数据 | 方法 | 已计分 / 场景数 | OOM | 峰值显存 GiB | 剪枝场景数 | ATE RMSE ↓ | AbsRel ↓ | AJ‑3D ↑ | APD‑3D ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sintel | stable3r-full | 21/21 | 0 | 11.1 | — | 0.0767 | 0.2718 | — | — |
| sintel | stable3r-bounded | 21/21 | 0 | 8.8 | — | 0.1051 | 0.2732 | — | — |
| sintel | asymstream-tier1 | 21/21 | 0 | 3.2 | — | 0.0867 | 0.2246 | — | — |
| tum_dynamics | stable3r-bounded | 4/4 | 0 | 22.4 | — | 0.0408 | 0.0667 | — | — |
| tum_dynamics | stable3r-full | 0/4 | 4 | 174.1 | — | — | — | — | — |
| tum_dynamics | asymstream-tier1 | 4/4 | 0 | 5.0 | — | 0.0599 | 0.0666 | — | — |
| bonn | asymstream-row5g | 8/8 | 0 | 5.5 | — | 0.0386 | 0.0342 | — | — |
| bonn | asymstream-row5h | 8/8 | 0 | 5.7 | — | 0.0400 | 0.0343 | — | — |
| bonn | stable3r-bounded | 8/8 | 0 | 21.4 | — | 0.1125 | 0.0323 | — | — |
| bonn | stable3r-full | 4/8 | 4 | 174.2 | — | 0.0525 | 0.0293 | — | — |
| bonn | asymstream-tier1 | 8/8 | 0 | 5.0 | — | 0.1662 | 0.0805 | — | — |
| tum_long | asymstream-row5h | 2/2 | 0 | 5.7 | — | 0.0148 | 0.0304 | — | — |
| tum_long | stable3r-bounded | 2/2 | 0 | 37.7 | — | 0.0816 | 0.0437 | — | — |
| tum_long | stable3r-full | 0/2 | 2 | 174.1 | — | — | — | — | — |
| tum_long | asymstream-tier1 | 2/2 | 0 | 5.0 | — | 0.0822 | 0.0448 | — | — |
| tum_long | [asymstream-row5g](../row5g_refinements_20261201/b200_formal/README.md) | 2/2 | 0 | 5.5 | — | 0.0144 | 0.0301 | — | — |
| pointodyssey_sample | asymstream-tier1 | 2/2 | 0 | 4.9 | — | 0.1534 | 0.0527 | 49.58% | 82.00% |
| sintel | pi4-joint | 21/21 | 0 | 3.2 | — | 0.0218 | 0.1995 | — | — |
| sintel | lingbot-map-v2-causal | 21/21 | 0 | 8.6 | — | 0.0518 | 0.4538 | — | — |
| sintel | infinitevggt | 21/21 | 0 | 11.0 | — | 0.1704 | 0.2904 | — | — |
| sintel | streamvggt | 21/21 | 0 | 10.0 | — | 0.1704 | 0.2904 | — | — |
| sintel | cut3r | 21/21 | 0 | 3.8 | — | 0.1528 | 0.6888 | — | — |
| sintel | page4d | 21/21 | 0 | 13.0 | — | 0.1014 | 0.2253 | — | — |
| sintel | monst3r | 21/21 | 0 | 18.5 | — | 0.1056 | 0.4161 | — | — |
| pointodyssey_test | stable3r-bounded | 13/13 | 0 | 43.5 | — | 0.1849 | 0.0771 | — | — |
| pointodyssey_test | stable3r-full | 0/13 | 13 | 172.9 | — | — | — | — | — |
| pointodyssey_test | asymstream-tier1 | 13/13 | 0 | 4.9 | — | 0.1489 | 0.0627 | 51.03% | 77.43% |
| pointodyssey_test | [row5g_target_surface](../row5g_refinements_20261201/b200_formal/README.md) | 13/13 | 0 | 5.1 | — | 0.0315 | 0.0413 | 51.83% | 78.67% |
| pointodyssey_test | [row5g_po_static_visibility](../row5g_refinements_20261201/b200_formal/README.md) | 13/13 | 0 | 5.1 | — | 0.0315 | 0.0413 | 53.05% | 78.45% |
| tapvid3d_pstudio | omega-tapip3d | 156/156 | 0 | 15.7 | — | — | — | 72.22% | 86.22% |
| tapvid3d_adt | omega-tapip3d | 156/156 | 0 | 26.9 | — | — | — | 72.67% | 82.59% |
| tapvid3d_drivetrack | asymstream-tier1 | 56/56 | 0 | 5.8 | — | — | — | 76.94% | 81.93% |
| tapvid3d_drivetrack | omega-tapip3d | 56/56 | 0 | 19.6 | — | — | — | 77.79% | 86.45% |
| tapvid3d_pstudio | asymstream-tier1 | 156/156 | 0 | 4.9 | — | — | — | 73.25% | 87.40% |
| tum_dynamics | pi4-joint | 4/4 | 0 | 49.7 | — | 0.0172 | 0.0592 | — | — |
| tum_dynamics | lingbot-map-v2-causal | 4/4 | 0 | 11.2 | — | 0.0250 | 0.2899 | — | — |
| tum_dynamics | infinitevggt | 4/4 | 0 | 17.3 | 4 | 0.0686 | 0.1280 | — | — |
| tum_dynamics | streamvggt | 4/4 | 0 | 128.5 | — | 0.0549 | 0.1234 | — | — |
| tum_dynamics | cut3r | 4/4 | 0 | 22.8 | — | 0.1965 | 0.1664 | — | — |
| tum_dynamics | page4d | 1/4 | 3 | 176.1 | — | 0.0165 | 0.0374 | — | — |
| bonn | pi4-joint | 8/8 | 0 | 43.5 | — | 0.0340 | 0.0287 | — | — |
| bonn | lingbot-map-v2-causal | 8/8 | 0 | 11.2 | — | 0.0353 | 0.0574 | — | — |
| bonn | infinitevggt | 8/8 | 0 | 17.0 | 8 | 0.1519 | 0.0584 | — | — |
| bonn | streamvggt | 8/8 | 0 | 112.8 | — | 0.0799 | 0.0575 | — | — |
| bonn | cut3r | 8/8 | 0 | 20.3 | — | 0.2465 | 0.0530 | — | — |
| bonn | page4d | 5/8 | 3 | 176.5 | — | 0.2265 | 0.0316 | — | — |
| bonn | monst3r | 0/8 | 8 | 175.9 | — | — | — | — | — |
| tum_long | pi4-joint | 2/2 | 0 | 117.9 | — | 0.0132 | 0.0247 | — | — |
| tum_long | lingbot-map-v2-causal | 2/2 | 0 | 11.2 | — | 0.0350 | 0.0460 | — | — |
| tum_long | infinitevggt | 2/2 | 0 | 21.0 | 2 | 0.4023 | 0.0879 | — | — |
| tum_long | streamvggt | 0/2 | 2 | 172.7 | — | — | — | — | — |
| tum_long | cut3r | 2/2 | 0 | 50.6 | — | 1.7422 | 0.0976 | — | — |
| tum_long | page4d | 0/2 | 2 | 172.8 | — | — | — | — | — |
| tum_long | monst3r | 0/2 | 2 | 177.1 | — | — | — | — | — |
| pointodyssey_test | pi4-joint | 13/13 | 0 | 147.8 | — | 0.0295 | 0.0370 | — | — |
| pointodyssey_test | lingbot-map-v2-causal | 13/13 | 0 | 9.6 | — | 0.1446 | 0.0715 | — | — |
| pointodyssey_test | infinitevggt | 13/13 | 0 | 23.1 | 13 | 0.9630 | 0.0970 | — | — |
| pointodyssey_test | streamvggt | 6/13 | 7 | 173.0 | — | 0.3315 | 0.0965 | — | — |
| pointodyssey_test | cut3r | 13/13 | 0 | 66.6 | — | 1.6969 | 0.1589 | — | — |
| pointodyssey_test | page4d | 0/13 | 13 | 177.4 | — | — | — | — | — |
| pointodyssey_test | omega-tapip3d | 6/13 | 7 | 177.1 | — | 0.0750 | — | 30.97% | 51.91% |
| pointodyssey_test | omega-cotracker3 | 6/13 | 7 | 177.1 | — | 0.0750 | — | 13.89% | 44.98% |
| pointodyssey_test | omega-spatialtrackerv2 | 6/13 | 7 | 177.4 | — | 0.0750 | — | 27.69% | 51.47% |
| tapvid3d_pstudio | omega-cotracker3 | 156/156 | 0 | 19.4 | — | — | — | 68.76% | 85.78% |
| tapvid3d_pstudio | omega-spatialtrackerv2 | 156/156 | 0 | 38.6 | — | — | — | 64.25% | 83.63% |
| tapvid3d_drivetrack | omega-cotracker3 | 56/56 | 0 | 24.4 | — | — | — | 81.05% | 87.47% |
| tapvid3d_drivetrack | omega-spatialtrackerv2 | 56/56 | 0 | 42.6 | — | — | — | 81.39% | 86.83% |
| tapvid3d_adt | omega-cotracker3 | 156/156 | 0 | 35.0 | — | — | — | 72.88% | 82.68% |
| tapvid3d_adt | omega-spatialtrackerv2 | 156/156 | 0 | 70.0 | — | — | — | 60.99% | 79.68% |

ADT 的 VGGT-Ω + CoTracker3 与已归档的 VGGT-Ω + TAPIP3D 使用相同的 156 条全长序列，逐条核对了输入、GT 指纹与分辨率。其 OA 为 93.57%。

| 运行采样 | 秒数 | 平均功耗 | 峰值功耗 | 平均 SM 利用率 |
| --- | ---: | ---: | ---: | ---: |
| tum_dynamics | 40 | 266 W | 576 W | 22.4% |
| pointodyssey_sample | 40 | 278 W | 435 W | 39.5% |

功耗和利用率来自对应任务运行期间的抽样。几何与跟踪使用不同的计算路径。

运行失败的任务为 tum_dynamics/monst3r。

[冻结清单与完整逐场景结果](coverage.json)

<!-- single-gpu-status-end -->

[Row 5h 配对结果及 Stable3R 两种记忆配置](../b200_row5h_stable3r_20261202/README.md)

The MonST3R TUM Dynamics retry uses disk-backed host intermediates. Native and file-backed paths produced identical poses and depths across five real frames with 300 optimization iterations. [Implementation and B200 equivalence check](monst3r_host_storage/README.md)

MonST3R 在 TUM Dynamics 的首次运行于 OpenCV SQPnP 初始化中退出。补评沿用相同的四段视频、权重、求解器和 300 轮全局优化。遇到原异常时采用上游的未拟合分支。补评计分 0/4 段，显存不足 4 段。[逐场景结果与异常次数](monst3r_tum_sqpnp_retry.json)
