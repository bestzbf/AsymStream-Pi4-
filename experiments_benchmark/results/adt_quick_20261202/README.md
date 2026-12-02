# TAPVid-3D ADT 开发集（12 段）

AsymStream-Pi4 Row 5 的快速筛选复用已完成的 B200 逐段结果。12 段取自 12 个不同的原始录像，保留每段完整的 300 帧与文件内的全部查询，共 8,831 点。Row 5 与 3 个外部方法的 RGB、GT 与查询指纹均已逐段对齐。[固定名单与选样规则](panel.json) · [逐段成绩和计时](archived_scores.json)

## 评估范围

Google DeepMind 的 ADT 共 1,956 段，官方开发集 `minival` 有 50 段，互斥的 `full_eval` 有 1,906 段。本项目使用的 `adt_batch_9.tar.gz` 收录 156 段，与两个集合分别重合 3 段、153 段。官方开发集有独立文件名单。GS-DiT 在表 2 使用每域 50 段的 `minival`，TAPIP3D 的主表报告 `full split`，其单目方案使用 MegaSaM 估计的几何。[官方划分](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapvid3d/splits/tapvid3d_splits.py) · [GS-DiT 表 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Bian_GS-DiT_Advancing_Video_Generation_with_Dynamic_3D_Gaussian_Fields_through_CVPR_2025_paper.pdf#page=6) · [TAPIP3D 主表](https://tapip3d.github.io/)

项目开发集从当时有完成记录的 71 段筛选。按原始录像、活动标签和查询起点所需计算量分层，选取 5 段 Apartment 常规活动、4 段 Apartment 多人或多骨架活动、3 段 Lite 物体识别。Lite 的候选只覆盖木叉和木勺。当前 12 段均属于官方 `full_eval`。三个外部方法在这 12 段上的旧版 AJ 比其在 156 段上的均值高 3.04–4.04 个百分点，适合在相同片段上比较候选版本，绝对分数不能外推至全域。

## 同场景归档对照

下表 AJ、APD、OA 均为旧版项目评分，单位为百分比，每段等权。旧版阈值按点到相机的距离缩放且从各点的查询帧起评分（含该帧）。官方按光轴深度与焦距把像素阈值折算到三维空间。论文对比需要统一名单、评分版本、时间掩码和几何输入。[归档评分器](https://github.com/bestzbf/AsymStream-Pi4-/blob/9eaf86e117e7e13bcf324382b7856ad3fba911ab/asymstream_pi4/evaluation/tracking_metrics.py) · [官方评分器](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapvid3d/evaluation/metrics.py)

| 方法 | ADT-12 AJ | ADT-12 APD | ADT-12 OA | 同一批 12 段的单段推理中位数 |
| --- | ---: | ---: | ---: | ---: |
| VGGT-Ω + CoTracker3 | 76.91 | 86.11 | 95.31 | 34.3 秒 |
| VGGT-Ω + TAPIP3D | 75.71 | 85.78 | 94.01 | 53.4 秒 |
| VGGT-Ω + SpatialTrackerV2 | 64.22 | 82.06 | 87.69 | 44.1 秒 |
| AsymStream-Pi4 Tier-1 Row 5 | 50.07 | 75.93 | 68.91 | 935.3 秒 |

Row 5 的 12 份原始逐段 JSON 已从 Run:ai 持久盘取回。原始运行计划的 SHA-256 与 B200 整段验证记录完全一致。相对 VGGT-Ω + TAPIP3D，Row 5 的 AJ、APD 和 OA 分别低 25.64、9.85 和 25.10 个百分点。服务端已停用 Row 5 的 156 段续跑入口，全部 71 份已有逐段结果均已保留。以下 CPU 命令可在原始归档上复算表格。

```bash
python3 experiments_benchmark/results/adt_quick_20261202/collect_cached.py \
  /workspace/AsymStream-Pi4/outputs_external/runai_b200_full_20261201/runs/asymstream-tier1/tapvid3d_adt
```

最终候选的官方开发评估按上游 `MINIVAL_FILES['adt']` 的 50 个文件取数，保留原始 `queries_xyt` 和全部帧。标注版本也应与所引用的方法一致。TAPIP3D 作者给出了重现实验所用的数据生成提交。[官方数据说明](https://github.com/google-deepmind/tapnet/tree/main/tapnet/tapvid3d) · [TAPIP3D 数据版本](https://github.com/zbw001/TAPIP3D/blob/main/DATASET.md)

## Row 5 的跟踪头耗时

在 B200 的一段完整 ADT 视频中，777 个查询分布在 257 个起始帧，跨窗共产生 1,109 次跟踪头调用。已验证的缓存和时间批处理将整段推理从 1,098.26 秒降到 915.49 秒，耗时减少 16.64%，AJ、APD 的绝对变化均小于 0.006 个百分点。单独把两个参考帧拼成一批的探针耗时 1.81 秒，两次单独调用合计约 1.58 秒，预测也发生变化。[B200 实测](archived_scores.json)

另一个原型在第五轮细化结束后，只计算各查询的四个双线性插值邻点所需的凸上采样。原型保留对参考帧位移的扣除，并在插值前对各邻点的可见性和置信度取 sigmoid。四组合成 CPU 对照的坐标最大误差为 0.000031 像素，可见性二值判定完全一致。这个实验单独计时末端读出，五轮细化和权重预测的耗时都未计入。它的 B200 整段收益仍待验证。[原型代码](probe_sparse_readout.py) · [CPU 逐项对照](sparse_readout_cpu.json)

## B200 实测的稀疏读出

从固定 12 段中的 `Apartment_release_clean_seq141_4` 取前 64 帧，保留 8 个起始时刻的全部 23 个查询。三种配置共用已验证的 B200 跟踪运行时，各自在独立进程预热 8 帧，然后各计时两次。计时包含整个前向过程，GPU 峰值为 PyTorch 的已分配显存。运行顺序为对照、切片、稀疏、稀疏、切片、对照。[运行时源码](../../compat/b200_fast_tracker.py) · [六次运行记录](b200_prefix_timing.json)

| 配置 | 两次耗时（秒） | 中位数（秒） | 峰值显存（GiB） |
| --- | ---: | ---: | ---: |
| 现有加速配置 | 15.98 / 16.14 | 16.06 | 7.14 |
| 连续帧使用张量切片 | 16.63 / 16.17 | 16.40 | 6.64 |
| 张量切片和起点稀疏读出 | 16.54 / 15.98 | 16.26 | 6.39 |

三组的 AJ / APD / OA 都是 53.21% / 72.94% / 75.74%，二值可见性全部一致。相机系 3D 坐标对首轮对照的最大单分量差为 4.11 mm，对照自身复跑也有 2.08 mm 差异。可见的查询后帧也出现了这些峰值。三组均超过预设 1 mm 逐值容差。稀疏读出节省 0.75 GiB，时间中位数增加 1.24%。B200 正式评估继续使用现有加速配置，两个减少显存的选项默认关闭。[逐帧误差和阈值](b200_prefix_timing.json) · [Pi4 补丁说明](../b200_full_single_gpu_20261128/tracking_performance.md)

复现时，先在独立的 Pi4 源码副本应用对应补丁。下例运行一次稀疏配置。按上表顺序分别传入 `control`、`views`、`sparse` 并使用独立的输出文件。[评估脚本](benchmark_row5_prefix.py)

```bash
python experiments_benchmark/results/adt_quick_20261202/benchmark_row5_prefix.py \
  --mode sparse --data-root "$DATA" --asset-root "$ASSETS" \
  --pi4-source "$PI4_SOURCE" --output "$OUTPUT/adt-prefix-sparse-1.json"
```
