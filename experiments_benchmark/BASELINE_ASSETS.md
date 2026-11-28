# 外部基线资产与 B200 评估

权重清单记录代码提交、下载地址和 SHA‑256。StreamVGGT 与 InfiniteVGGT 共用作者指定的 StreamVGGT 检查点。InfiniteVGGT 使用作者实现的滚动记忆，预算为 1,200,000 token。

| 任务 | 方法 | 权重和运行配置 |
| --- | --- | --- |
| 位姿与深度 | 原版 Pi4、AsymStream-Pi4 Tier‑1 | Pi4 作者权重。Tier‑1 使用 `row5_asymstream_tier1.yaml` |
| 位姿与深度 | StreamVGGT、InfiniteVGGT | 同一份 `checkpoints.pth` |
| 位姿与深度 | LingBot‑Map 2.0 | 作者公开的 **Geometric Streaming Base Model** 因果权重和配套 JSON |
| 位姿与深度 | CUT3R | 512 DPT 主权重，另存 224 Linear |
| 位姿与深度 | PAGE‑4D | 作者推荐的 `checkpoint_nomask.pt`，另存推理遮罩变体 |
| 位姿与深度 | MonST3R | 作者发布的 PO‑TA‑S‑W 512 DPT，配套 SEA‑RAFT 和 SAM2.1 Hiera Large |
| 稀疏 3D 跟踪 | TAPIP3D、SpatialTrackerV2 Offline、CoTracker3 Offline | 三种跟踪器共用 **VGGT‑Ω‑1B‑512 预测几何**，包含深度、内参和位姿 |

[逐文件权重与代码版本](baseline_assets.json) · [B200 运行报告](results/b200_matched_20261127/README.md)

## 复现

按清单将 GitHub 项目放到 `ASSETS/sources/<模型名>`，同名权重放到 `ASSETS/weights/<模型名>`。跟踪级联使用 MVMC 评估库里的适配代码、权重和 CUDA 依赖。Pi4 需要清单中的 FlexGEMM 提交。LingBot 使用 FlashInfer 和 Ninja。MonST3R 的 SEA‑RAFT 与 SAM2.1 权重按作者安装脚本的目录布置。CUT3R 在 PyTorch 2.11 上需要先用 `git apply --unidiff-zero` 应用 [类型分派补丁](compat/cut3r_torch_dispatch.patch)，再按官方说明编译 CUDA RoPE。使用各模型的兼容环境，通过 `CUDA_VISIBLE_DEVICES` 暴露一张空闲卡。

Sintel 使用 `DATA/sintel/training/{final,depth,camdata_left}`。TAPVid‑3D 使用 `DATA/tapvid3d/{pstudio,adt,drivetrack}` 中含 RGB 的 NPZ 文件。重复传入 `--sequence` 指定精确场景。每次运行使用新输出目录。

```bash
python experiments_benchmark/run_matched_baseline.py \
  --method streamvggt --dataset sintel \
  --asset-root "$ASSETS" --data-root "$DATA" \
  --sequence alley_1 --output outputs_external/streamvggt_alley_1

python experiments_benchmark/run_matched_baseline.py \
  --method omega-tapip3d --dataset tapvid3d_pstudio \
  --asset-root "$ASSETS" --data-root "$DATA" --mvmc-root "$MVMC_LIB" \
  --sequence pstudio/basketball_1.npz --sequence pstudio/boxes_1.npz \
  --output outputs_external/tapip3d_pstudio
```

每个场景会输出预测 NPZ 和评分 JSON。`results.json` 记录场景、帧数、等权均值、输入和 GT 摘要。评分调用项目的 `evaluate_external_sequence`。跟踪器接收 RGB、查询像素和查询帧，深度、相机与轨迹真值供评分端使用。
