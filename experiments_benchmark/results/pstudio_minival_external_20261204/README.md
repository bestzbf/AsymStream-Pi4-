# PStudio 外部对照 · 官方 minival 50 段

固定 DeepMind 的 PStudio minival 清单。每段保留完整视频与原始查询。这一套包含 7,500 帧。50 个原始数据文件均已核验 SHA‑256，使用 Run:ai 工作区独立输入目录，无需复制原始数据。 [原始文件清单](minival_manifest.json) · [DeepMind 划分](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapvid3d/splits/tapvid3d_splits.py)

## 论文对照

TrackEverything 使用官方 minival 每域 50 个视频，分别报告 48 帧与整段。下表取表 6 的 **PStudio 整段、VGGT‑Ω 估计几何**。GS‑DiT 表 2 同样采用 minival。TAPIP3D 的论文主结果采用 full split。 [TrackEverything 表 6](https://arxiv.org/html/2609.30222v1#A1.SS7) · [GS‑DiT 表 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Bian_GS-DiT_Advancing_Video_Generation_with_Dynamic_3D_Gaussian_Fields_through_CVPR_2025_paper.pdf#page=6) · [TAPIP3D 主表](https://tapip3d.github.io/)

| 方法 | APD‑P ↑ | APD‑M ↑ | AJ ↑ | OA ↑ | EPE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| VGGT‑Ω + TAPIP3D | 27.6% | 88.2% | 17.2% | 83.1% | 0.12 m |
| VGGT‑Ω + CoTracker3 | 27.1% | 87.9% | 16.5% | 81.7% | 0.13 m |
| VGGT‑Ω + SpatialTrackerV2 | 23.7% | 84.6% | 15.0% | 80.9% | 0.17 m |
| VGGT‑Ω + TrackEverything | 27.2% | 88.5% | 17.7% | 87.1% | 0.12 m |

## 归档的官方评分器结果

以下两个组合各覆盖 50 段，源清单、VGGT‑Ω 权重和 RGB 输入条件一致，使用官方焦距自适应阈值、估计几何和逐视频等权汇总。它们是独立的历史复现，保留各自的模型和评分指纹。Point4D 另有 50 段的离线直接查询复现收据，原始归档标记为待正式采纳。 [两份正式范围的历史收据](official_archived.json) · [Point4D 诊断收据](point4d_official.json)

| 方法 | 覆盖 | AJ ↑ | APD‑P ↑ | OA ↑ |
| --- | ---: | ---: | ---: | ---: |
| VGGT‑Ω + TAPIP3D | 50/50 | 5.53% | 8.41% | 85.47% |
| VGGT‑Ω + CoTracker3 | 50/50 | 5.32% | 8.18% | 83.77% |
| Point4D 离线直接查询 | 50/50 | 6.93% | 11.15% | 81.57% |

## B200 历史配对评分

从既有 156 段逐片结果按官方名单取 50 段。三种方法的输入与 GT 指纹逐场景一致。另核对了这 50 段 B200 数据的原始 RGB、查询、轨迹、可见性和内参，均与 DeepMind 原包相同。这里的 AJ 和 APD 沿用项目旧协议，采用按 3D 点距离缩放的阈值并只计查询后帧。 [逐视频历史收据](archived_minival.json)

| 方法 | 覆盖 | 旧 AJ ↑ | 旧 APD ↑ | 旧 OA ↑ | 推理中位耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| VGGT‑Ω + TAPIP3D | 50/50 | 71.31% | 85.26% | 85.56% | 16.08 秒 |
| VGGT‑Ω + CoTracker3 | 50/50 | 68.05% | 84.59% | 83.99% | 9.37 秒 |
| VGGT‑Ω + SpatialTrackerV2 | 50/50 | 63.61% | 82.53% | 79.95% | 13.52 秒 |
