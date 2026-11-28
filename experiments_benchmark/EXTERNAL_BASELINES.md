# External Baselines & High-VRAM Original $\pi^4$ Evaluation Guide

This file organizes:
1. Which **original $\pi^4$ (`yyfz/Pi4`) upper bounds** should be run on a $\ge 80\text{ GB}$ GPU server (A100-80G / H100 / H200).
2. Which **external SOTA baselines** to run on the same benchmarks, and how to export `.npz` files for exact apples-to-apples evaluation via [`eval_external_predictions.py`](eval_external_predictions.py).

---

## Part A — High-VRAM Original $\pi^4$ Upper Bounds (`configs_high_vram/`)

| Config | Description | Expected Question Answered |
| :--- | :--- | :--- |
| `row0_full_joint_highvram.yaml` | Original $\pi^4$ full-sequence joint inference | Where is the exact $T_{\max}$ / VRAM ceiling of original $\pi^4$, and what is the unchunked oracle accuracy on TUM ($T \approx 900$) & Bonn ($T \approx 700$)? |
| `row1_stride_240f_highvram.yaml` | Offline stride subsample capped at `240` frames | Does doubling the subsample budget from `120 -> 240` frames close `AbsRel` / `AJ_3D`, or does streaming `AsymStream` still win? |
| `row2_naive_chunk_w128.yaml` | Original $\pi^4$ chunking with $W=128$, overlap `16` | Does simply buying an 80GB GPU to enlarge naive chunk size solve cross-chunk drift & occlusion? |
| `row2_naive_chunk_w256.yaml` | Original $\pi^4$ chunking with $W=256$, overlap `24` | Even at $4\times$ larger window ($256$ vs $64$), does naive stitching still degrade vs `AsymStream`'s $W=64$? |
| `row5_asymstream_w128_highvram.yaml` | `AsymStream-Pi4` scaled to $W=128$ | Shows `AsymStream` also scales positively when larger VRAM is available. |

Run all 5 with:
```bash
bash experiments_benchmark/run_high_vram_pi4_baselines.sh
```

---

## Part B — External SOTA Comparison Methods Matrix

| Method | Category | Benchmarks to Compare | Official Reference |
| :--- | :--- | :--- | :--- |
| **$\pi^4$ (orig.)** (`yyfz/Pi4`) | Feed-forward 4D (Offline Joint) | `TUM`, `TUM Long`, `Bonn`, `Sintel`, `PointOdyssey`, `TAPVid-3D` (`PStudio/ADT/DriveTrack`) | `arXiv:2611.23144`, `github.com/yyfz/Pi4` |
| **LingBot-Map 2.0** | Streaming 3D/4D Map + Bidirectional GCR | `TUM`, `TUM Long`, `Bonn`, `Sintel`, `PointOdyssey` (Pose & Depth) | Robbyant / LingBot-Map 2.0 release |
| **InfiniteVGGT** | Unbounded Streaming Visual Geometry | `TUM`, `TUM Long`, `Bonn`, `Sintel`, `PointOdyssey` (Pose & Depth) | `ICLR 2026` / GitHub `InfiniteVGGT` |
| **StreamVGGT** | Causal Streaming Spatiotemporal Geometry | `TUM`, `TUM Long`, `Bonn`, `Sintel` (Pose & Depth) | `arxiv:2507.11539`, `github.com/wzzheng/StreamVGGT` |
| **CUT3R** | Persistent State Streaming 3D Recon | `TUM`, `TUM Long`, `Bonn`, `Sintel` (Pose & Depth) | `CVPR 2025`, `github.com/CUT3R/CUT3R` |
| **MonST3R** | Dynamic Video 3D Reconstruction + Flow | `TUM`, `TUM Long`, `Bonn`, `Sintel` (Pose & Depth) | `ICLR 2025`, `github.com/Junyi42/monst3r` |
| **PAGE-4D** | Disentangled 4D Transformer (Dynamic Aware) | `TUM`, `TUM Long`, `Bonn`, `Sintel`, `PointOdyssey` | `arXiv:2510.17568` |
| **TAPIP3D** | 3D Point Tracking in World Coordinates | `PointOdyssey`, `TAPVid-3D` (`PStudio/ADT/DriveTrack`) | `github.com/zbw001/TAPIP3D` |
| **SpatialTrackerV2** | 3D Point Tracking + Monocular Depth Lifting | `PointOdyssey`, `TAPVid-3D` (`PStudio/ADT/DriveTrack`) | `github.com/henry123-boy/SpatialTrackerV2` |
| **CoTracker3** (+ GT/Pred Depth lifting) | Offline 2D -> 3D Point Tracking Upper Bound | `PointOdyssey`, `TAPVid-3D` (`PStudio/ADT/DriveTrack`) | `github.com/facebookresearch/co-tracker` |

---

## Part C — Exporting External Predictions for `eval_external_predictions.py`

For each sequence `sample` from `asymstream_pi4.datasets` (iterate using the exact `build_dataset(...)` loader so frame resolution, `query_points_2d`, and `query_frames` match 1-to-1!), save a compressed/uncompressed `.npz` named `<pred_dir>/<sample.seq_name>.npz` (or `<pred_dir>/<clean_seq_name>.npz`):

```python
import numpy as np

# Pass exact inputs from AsymStream-Pi4 dataset sample into your external baseline:
#   rgb_np = (sample.rgb_tensor.permute(0, 2, 3, 1).numpy() * 255.0).astype(np.uint8)  # [T, H, W, 3]
#   queries_xy = sample.query_points_2d   # [N, 2] (for tracking models)
#   query_t = sample.query_frames         # [N] int64

np.savez(
    out_npz_path,
    # --- Camera Pose (provide either c2w OR w2c; omit if tracking-only baseline) ---
    camera_poses=pred_c2w,        # [T, 4, 4] float32 camera-to-world
    # extrinsics_w2c=pred_w2c,    # alternative: [T, 4, 4] or [T, 3, 4] world-to-camera

    # --- Depth (omit if pose-only or tracking-only baseline) ---
    depths=pred_depths,           # [T, H_p, W_p] float32 (auto-resized to GT HxW)

    # --- 3D Point Tracking (omit if Pose+Depth-only baseline like CUT3R / LingBot-Map) ---
    tracks_3d=pred_tracks_3d,     # [N, T, 3] or [T, N, 3] float32 (world or per-frame camera)
    # tracks_coord_frame="world", # optional: "world" | "camera" (used when --tracks-frame auto)
    tracks_2d=pred_tracks_2d,     # [N, T, 2] or [T, N, 2] float32 (optional for TAPVid-3D)
    visibility=pred_visibility,   # [N, T] or [T, N] float32 in [0, 1] or bool
    pred_hw=np.array([H_p, W_p]), # optional: original prediction HW if different from GT tensor

    # --- Efficiency Stats ---
    peak_vram_gib=float(peak_vram_gib),
    fps=float(fps),
    num_chunks=int(num_chunks),
    oom=bool(oom_flag),
)
```

> **Coordinate Frame Note**: `TAPVid-3D` (`pstudio`, `adt`, `drivetrack`) evaluates GT in **per-frame camera coordinates**, whereas `PointOdyssey` evaluates in **Frame-0 world coordinates**. Pass `--tracks-frame auto` (default: converts `world -> camera` on `TAPVid-3D` when poses are present), `--tracks-frame world`, or `--tracks-frame camera`, or embed `tracks_coord_frame` directly in each `.npz`.

Then run evaluation + table merge:
```bash
python experiments_benchmark/eval_external_predictions.py \
  --method <baseline_name> \
  --dataset <pointodyssey|tapvid3d_pstudio|tapvid3d_adt|tapvid3d_drivetrack|tum_dynamics|tum_long|bonn|sintel> \
  --split test \
  --pred-dir <pred_dir> \
  --tracks-frame auto \
  --data-root ./data

python experiments_benchmark/merge_multi_server_tables.py
```
