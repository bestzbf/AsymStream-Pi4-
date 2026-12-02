# TAPVid-3D ADT 开发集（12 段）

AsymStream-Pi4 Row 5 的快速筛选复用已完成的 B200 逐段结果。12 段取自 12 个不同的原始录像，保留每段完整的 300 帧与文件内的全部查询，共 8,831 点。3 个外部方法的 RGB、GT 与查询指纹均已逐段对齐。[固定名单与选样规则](panel.json) · [逐段成绩和计时](archived_scores.json)

## 评估范围

Google DeepMind 的 ADT 共 1,956 段，官方开发集 `minival` 有 50 段，互斥的 `full_eval` 有 1,906 段。本项目使用的 `adt_batch_9.tar.gz` 收录 156 段，与两个集合分别重合 3 段、153 段。官方开发集有独立文件名单。GS-DiT 在表 2 使用每域 50 段的 `minival`，TAPIP3D 的主表报告 `full split`，其单目方案使用 MegaSaM 估计的几何。[官方划分](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapvid3d/splits/tapvid3d_splits.py) · [GS-DiT 表 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Bian_GS-DiT_Advancing_Video_Generation_with_Dynamic_3D_Gaussian_Fields_through_CVPR_2025_paper.pdf#page=6) · [TAPIP3D 主表](https://tapip3d.github.io/)

项目开发集从当时有完成记录的 71 段筛选。按原始录像、活动标签和查询起点所需计算量分层，选取 5 段 Apartment 常规活动、4 段 Apartment 多人或多骨架活动、3 段 Lite 物体识别。Lite 的候选只覆盖木叉和木勺。当前 12 段均属于官方 `full_eval`。三个外部方法在这 12 段上的旧版 AJ 比其在 156 段上的均值高 3.04–4.04 个百分点，适合在相同片段上比较候选版本，绝对分数不能外推至全域。

## 同场景归档对照

下表 AJ、APD、OA 均为旧版项目评分，单位为百分比，每段等权。旧版阈值按点到相机的距离缩放且从各点的查询帧起评分（含该帧）。官方按光轴深度与焦距把像素阈值折算到三维空间。论文对比需要统一名单、评分版本、时间掩码和几何输入。[归档评分器](https://github.com/bestzbf/AsymStream-Pi4-/blob/9eaf86e117e7e13bcf324382b7856ad3fba911ab/asymstream_pi4/evaluation/tracking_metrics.py) · [官方评分器](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapvid3d/evaluation/metrics.py)

| 方法 | ADT-12 AJ | ADT-12 APD | ADT-12 OA | 同一批 71 段的单段推理中位数 |
| --- | ---: | ---: | ---: | ---: |
| VGGT-Ω + CoTracker3 | 76.91 | 86.11 | 95.31 | 34.5 秒 |
| VGGT-Ω + TAPIP3D | 75.71 | 85.78 | 94.01 | 53.8 秒 |
| VGGT-Ω + SpatialTrackerV2 | 64.22 | 82.06 | 87.69 | 44.4 秒 |
| AsymStream-Pi4 Tier-1 Row 5 | 待取齐 | 待取齐 | 待取齐 | 928.7 秒 |

Row 5 选中的 12 段均有完成记录。汇总时只取到了其中 1 段的完整数值。可在有归档的机器上直接运行以下 CPU 命令。脚本逐项核对配置、片名、帧数及指纹，取齐后输出 12 段均值。

```bash
python3 experiments_benchmark/results/adt_quick_20261202/collect_cached.py \
  /workspace/AsymStream-Pi4/outputs_external/runai_b200_full_20261201/runs/asymstream-tier1/tapvid3d_adt
```

最终候选的官方开发评估按上游 `MINIVAL_FILES['adt']` 的 50 个文件取数，保留原始 `queries_xyt` 和全部帧。标注版本也应与所引用的方法一致。TAPIP3D 作者给出了重现实验所用的数据生成提交。[官方数据说明](https://github.com/google-deepmind/tapnet/tree/main/tapnet/tapvid3d) · [TAPIP3D 数据版本](https://github.com/zbw001/TAPIP3D/blob/main/DATASET.md)
