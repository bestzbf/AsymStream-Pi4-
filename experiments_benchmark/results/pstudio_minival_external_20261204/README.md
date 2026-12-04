# PStudio 外部对照 · 官方 minival 50 段

固定 DeepMind 的 PStudio minival 清单。50 段均保留完整的 150 帧视频，加起来是 7,500 帧、14,041 个原始查询。旧队列的 156 段合并了 50 段 minival 和 106 段 full_eval。固定 minival 后少跑 68% 的视频。50 个原始数据文件均已核验 SHA‑256。 [原始文件清单](minival_manifest.json) · [DeepMind 划分](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapvid3d/splits/tapvid3d_splits.py)

## 论文对照

TrackEverything 使用官方 minival 每域 50 个视频，分别报告 48 帧与整段。下表取表 6 的 **PStudio 整段、VGGT‑Ω 估计几何**。GS‑DiT 表 2 同样采用 minival。TAPIP3D 的论文主结果采用 full split。 [TrackEverything 表 6](https://arxiv.org/html/2609.30222v1#A1.SS7) · [GS‑DiT 表 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Bian_GS-DiT_Advancing_Video_Generation_with_Dynamic_3D_Gaussian_Fields_through_CVPR_2025_paper.pdf#page=6) · [TAPIP3D 主表](https://tapip3d.github.io/)

| 方法 | APD‑P ↑ | APD‑M ↑ | AJ ↑ | OA ↑ | EPE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| VGGT‑Ω + TAPIP3D | 27.6% | 88.2% | 17.2% | 83.1% | 0.12 m |
| VGGT‑Ω + CoTracker3 | 27.1% | 87.9% | 16.5% | 81.7% | 0.13 m |
| VGGT‑Ω + SpatialTrackerV2 | 23.7% | 84.6% | 15.0% | 80.9% | 0.17 m |
| VGGT‑Ω + TrackEverything | 27.2% | 88.5% | 17.7% | 87.1% | 0.12 m |

PointSt3R 也使用这 50 段，代码将它切成五组各十段推理后汇总。论文采用固定米制 APD。SparTrack3D 使用独立的 106 段 full_eval，作者项目页目前将代码标为待发布。 [PointSt3R 论文](https://openaccess.thecvf.com/content/WACV2026/papers/Guerrier_PointSt3R_Point_Tracking_through_3D_Ground_Correspondence_WACV_2026_paper.pdf#page=7) · [PointSt3R 官方脚本](https://github.com/rhodriguerrier/PointSt3R#pointst3r-point-tracking-through-3d-ground-correspondence) · [SparTrack3D §4.1](https://arxiv.org/html/2612.01257v1#S4.SS1) · [SparTrack3D 发布状态](https://mingqij.github.io/spartrack3d/)

## 归档的官方评分器结果

四个方法均有冻结的 50 段评分记录，使用官方焦距自适应阈值、逐视频中位尺度及逐视频等权汇总。推理使用 RGB 和估计几何，各方法沿用自己的推理配置。当前账户能核验评分文件、数据清单和权重指纹，部分历史原始预测受文件权限限制。上文的论文值保留为独立来源。 [TAPIP3D 与 CoTracker3 收据](official_archived.json) · [SpatialTrackerV2 收据](spatialtrackerv2_official_archived.json) · [TrackEverything 收据](trackeverything_official_archived.json) · [TrackEverything 归档核验](trackeverything_official_archived_audit.md)

| 方法 | 覆盖 | AJ ↑ | APD‑P ↑ | OA ↑ |
| --- | ---: | ---: | ---: | ---: |
| VGGT‑Ω + TAPIP3D | 50/50 | 5.53% | 8.41% | 85.47% |
| VGGT‑Ω + CoTracker3 | 50/50 | 5.32% | 8.18% | 83.77% |
| VGGT‑Ω + SpatialTrackerV2 | 50/50 | 4.94% | 7.92% | 79.57% |
| VGGT‑Ω + TrackEverything | 50/50 | 4.64% | 7.34% | 86.59% |

Point4D 的 50 段离线直接查询结果是诊断项，原归档标记为待正式采纳。 [Point4D 诊断收据](point4d_official.json)

## B200 历史配对评分

从既有 156 段逐片结果按官方名单取 50 段。三种方法的输入与 GT 指纹逐场景一致。另核对了这 50 段 B200 数据的原始 RGB、查询、轨迹、可见性和内参，均与 DeepMind 原包相同。这里的 AJ 和 APD 沿用项目旧协议，采用按 3D 点距离缩放的阈值并只计查询后帧。 [逐视频历史收据](archived_minival.json)

| 方法 | 覆盖 | 旧 AJ ↑ | 旧 APD ↑ | 旧 OA ↑ | 推理中位耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| VGGT‑Ω + TAPIP3D | 50/50 | 71.31% | 85.26% | 85.56% | 16.08 秒 |
| VGGT‑Ω + CoTracker3 | 50/50 | 68.05% | 84.59% | 83.99% | 9.37 秒 |
| VGGT‑Ω + SpatialTrackerV2 | 50/50 | 63.61% | 82.53% | 79.95% | 13.52 秒 |
