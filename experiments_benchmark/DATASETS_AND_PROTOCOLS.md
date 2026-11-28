# Datasets & Unified Evaluation Protocols

This reference ensures every baseline (on RTX 3090 or on high-VRAM A100/H100/H200 servers) is evaluated on the exact same frames, coordinate frames, alignment rules, and train/eval split hygiene.

---

## 1. Held-Out Evaluation Benchmarks (Finalized 8-Benchmark Suite, ~64.5 GB Total; ~44 GB with `--core-only`)

| Benchmark | Dataset CLI (`--dataset`) | Split / Sequences | Frame Range | Task Evaluated | Download Source / Shard |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **TUM RGB-D Dynamics** | `tum_dynamics` | `test`: 4 (`walking_xyz/rpy/halfsphere/static`) | ~827–1,065f (mean `892.75f`) | Dynamic Pose + Video Depth | TUM CVG |
| **TUM RGB-D Long Loop-Closure** | `tum_long` | `test`: 2 (`freiburg3_long_office_household`, `freiburg2_desk`) | **2,585f & 2,965f** (~3.38 GB) | Ultra-Long Real Streaming + Loop Closure Pose/Depth | TUM CVG |
| **Bonn RGB-D Dynamic** | `bonn` | `test`: 8 (`balloon*`, `crowd*`, `person_tracking*`, `moving_nonobstructing_box`) | ~440–928f (mean `688.5f`) | Dynamic Pose + Video Depth | Uni Bonn IPB |
| **MPI-Sintel Dynamic** | `sintel` | `test` (`training/`): 21 dynamic scenes (`SINTEL_DYNAMIC_SEQUENCES`) | 20–50f | Non-Rigid Dynamic Pose + Video Depth | MPI-IS Sintel |
| **PointOdyssey** | `pointodyssey` | `sample`: 2 / `test`: 13 | **1,149–4,325f** (`test` mean `2,292.23f`, 29,499f) | Pose + Depth + 2D/3D Tracking + Long-Occl Recovery | `aharley/pointodyssey` |
| **TAPVid-3D PStudio** | `tapvid3d_pstudio` | `test`: 156 static-camera multi-view clips | 150f each (23,400f) | Zero-Shot Real 3D Tracking (Static Camera) | `ZhengGuangze/TAPVid-3D` (`pstudio.tar.gz`) |
| **TAPVid-3D ADT** | `tapvid3d_adt` | `test`: egocentric moving glasses subset | Multi-hundred frames (~13.39 GB shard) | Zero-Shot Real 3D Tracking (**Moving Egocentric**) | `ZhengGuangze/TAPVid-3D` (`adt_batch_9.tar.gz`) |
| **TAPVid-3D DriveTrack** | `tapvid3d_drivetrack` | `test`: fast outdoor driving subset | Multi-hundred frames (~6.99 GB shard) | Zero-Shot Real 3D Tracking (**Fast Moving Outdoor**) | `ZhengGuangze/TAPVid-3D` (`drivetrack_batch_12.tar.gz`) |

> **Strict Train/Eval Hygiene Rule**: `PointOdyssey test`, `PointOdyssey val` (held-out Tier-2 validation), `TUM Long`, and all `TAPVid-3D` splits (`pstudio` / `adt` / `drivetrack`) are **NEVER** used for training Tier-2 modules.

> **Note on `AutoLab-SJTU/Long3D`**: The upstream HF release provides raw `.7z` image archives and fused LiDAR `.pcd` point clouds (`dense_cloud_map.pcd`) without per-frame GT pose/depth files, so it is excluded from automated core Pose/Depth runs; `TUM Long` supplies real-world >2,500-frame GT pose + depth sequences directly under the unified TUM protocol.

---

## 2. Training Datasets (Only Needed When Re-Training Tier-2 Refiner)

* **PointOdyssey `train`**: 131 long synthetic dynamic scenes (`aharley/pointodyssey`)
* **Stereo4D (`VLBM`)**: 300 real-world dynamic 4D internet clips (`ZhengGuangze/Stereo4D_vlbm`, first 6 shards)
* **Dynamic Replica `train`**: 12+ indoor non-rigid multi-object 300-frame sequences (`geyongtao/dynamic_replica`)
* **Real Self-Supervised Pool**: `TUM` (4) + `Bonn` (8) + `Sintel` (21) via dual-anchor consistency + physical Z-buffer pseudo-labels (`lambda_selfsup=0.25`)

---

## 3. Exact Metric Protocols (`asymstream_pi4/evaluation/`)

1. **Camera Pose** ([`pose_metrics.py`](../asymstream_pi4/evaluation/pose_metrics.py)):
   - Full-sequence **Sim(3) Umeyama alignment** (`eval.pose_alignment: sim3_full_seq`) across all valid poses.
   - Reports `ate_rmse` (m), `rpe_trans` (m), `rpe_rot_deg` ($^\circ$), `sim3_scale`.
2. **Video Depth** ([`depth_metrics.py`](../asymstream_pi4/evaluation/depth_metrics.py)):
   - Global **scale-only sequence alignment** (`eval.depth_alignment: scale_only_seq`, single median depth ratio per sequence).
   - Reports `abs_rel` ↓, `delta_125` ↑, `delta_125_2` ↑, `delta_125_3` ↑, `depth_scale`.
3. **3D Point Tracking & Long-Occlusion Recovery** ([`tracking_metrics.py`](../asymstream_pi4/evaluation/tracking_metrics.py)):
   - Follows official `TAPVid-3D` protocol (`eval.tapvid_alignment: median` depth-adaptive thresholds `(0.05, 0.1, 0.2, 0.4, 0.8)`).
   - **Coordinate Frame Protocol**:
     - `TAPVid-3D` (`pstudio`, `adt`, `drivetrack`) ground-truth `tracks_XYZ` is in **per-frame camera coordinates** (`eval.tapvid_coord_frame: camera`, now enabled by default). Internal pipelines (`scripts/run_eval.py`) output Frame-0 world tracks and are automatically transformed via `world_to_camera_tracks(out.tracks_3d, out.camera_poses)`.
     - External baselines (`eval_external_predictions.py`) accept `--tracks-frame auto|world|camera` (default `auto`, also reading optional `tracks_coord_frame` inside `.npz`): `auto` transforms `world -> camera` on `TAPVid-3D` whenever camera poses are supplied, while keeping `camera -> world` conversion available for `PointOdyssey`.
     - `PointOdyssey` ground truth is canonicalized to **Frame-0 world coordinates** (`mte_3d` ↓, `mte_2d` ↓, `survival_2d` ↑, `survival_3d` ↑ with `survival_px_threshold: 50.0`).
   - `aj_3d` ↑, `apd_3d` ↑, `oa` ↑, and **Post-Long-Occlusion Reappearance** (`min_long_occlusion_frames: 64`, across chunk boundaries): `aj_3d_reapp` ↑, `apd_3d_reapp` ↑, `oa_reapp` ↑, `num_long_occl_tracks`.
4. **Memory & Speed Efficiency** ([`efficiency_metrics.py`](../asymstream_pi4/evaluation/efficiency_metrics.py)):
   - `oom_rate` ↓, `mean_peak_vram_gib` ↓, `max_peak_vram_gib` ↓, `mean_fps` ↑, `max_frames_succeeded` ↑.
