# Datasets & Unified Evaluation Protocols

This reference ensures every baseline (on RTX 3090 or on high-VRAM A100/H100/H200 servers) is evaluated on the exact same frames, coordinate frames, alignment rules, and train/eval split hygiene.

---

## 1. Held-Out Evaluation Benchmarks (~38 GB Total)

| Benchmark | Split | Sequences | Frame Range | Task Evaluated | Download Source |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **TUM RGB-D Dynamics** | `test` | 4 (`walking_xyz/rpy/halfsphere/static`) | ~827–1,065f (mean `892.75f`) | Pose + Video Depth | TUM CVG |
| **Bonn RGB-D Dynamic** | `test` | 8 (`balloon*`, `crowd*`, `person_tracking*`, `moving_nonobstructing_box`) | ~440–928f (mean `688.5f`) | Pose + Video Depth | Uni Bonn IPB |
| **MPI-Sintel Dynamic** | `test` (`training/` split) | 21 dynamic scenes (`SINTEL_DYNAMIC_SEQUENCES`) | 20–50f | Pose + Video Depth | MPI-IS Sintel |
| **PointOdyssey** | `sample` / `test` | 2 (`sample`) / 13 (`test`) | **1,149–4,325f** (`test` mean `2,292.23f`, 29,499f total) | Pose + Depth + 2D/3D Tracking + Long-Occl Recovery | `aharley/pointodyssey` |
| **TAPVid-3D PStudio** | `test` | 156 real multi-camera studio sequences | 150f each (23,400f total) | Zero-Shot 3D Point Tracking | `ZhengGuangze/TAPVid-3D` |

> **Strict Train/Eval Hygiene Rule**: `PointOdyssey test`, `PointOdyssey val` (held-out Tier-2 validation), and `TAPVid-3D` (`pstudio` / `adt` / `drivetrack`) are **NEVER** used for training Tier-2 modules.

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
   - `aj_3d` ↑, `apd_3d` ↑, `oa` ↑, plus `PointOdyssey` `mte_3d` ↓, `mte_2d` ↓, `survival_2d` ↑, `survival_3d` ↑ (`survival_px_threshold: 50.0`).
   - **Post-Long-Occlusion Reappearance** (`min_long_occlusion_frames: 64`, across chunk boundaries): `aj_3d_reapp` ↑, `apd_3d_reapp` ↑, `oa_reapp` ↑, `num_long_occl_tracks`.
4. **Memory & Speed Efficiency** ([`efficiency_metrics.py`](../asymstream_pi4/evaluation/efficiency_metrics.py)):
   - `oom_rate` ↓, `mean_peak_vram_gib` ↓, `max_peak_vram_gib` ↓, `mean_fps` ↑, `max_frames_succeeded` ↑.
