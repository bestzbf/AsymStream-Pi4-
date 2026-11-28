"""Unit tests for TAPVid-3D, PointOdyssey, Post-Long-Occlusion, Pose, and Depth metrics."""

import numpy as np

from asymstream_pi4.evaluation import (
    compute_pointodyssey_metrics,
    compute_post_long_occlusion_metrics,
    compute_tapvid3d_metrics,
    evaluate_camera_pose,
    evaluate_video_depth,
    camera_to_world_tracks,
    world_to_camera_tracks,
)
from asymstream_pi4.geometry import Sim3Transform


def test_tapvid3d_perfect_and_occluded_cases():
    n, t = 4, 20
    gt_3d = np.ones((n, t, 3), dtype=np.float32) * 2.0
    gt_vis = np.ones((n, t), dtype=bool)
    gt_vis[0, 5:12] = False  # occluded segment

    m_perf = compute_tapvid3d_metrics(gt_3d * 1.5, gt_vis.astype(np.float32), gt_3d, gt_vis, alignment="median")
    assert abs(m_perf["aj_3d"] - 1.0) < 1e-6
    assert abs(m_perf["apd_3d"] - 1.0) < 1e-6
    assert abs(m_perf["oa"] - 1.0) < 1e-6

    # Unaligned metric test catches global scale mismatch
    m_unaligned = compute_tapvid3d_metrics(
        gt_3d * 3.0, gt_vis.astype(np.float32), gt_3d, gt_vis, alignment="unaligned"
    )
    assert m_unaligned["aj_3d"] < 0.05


def test_post_long_occlusion_recovery_diagnostic():
    n, t = 2, 160
    gt_3d = np.ones((n, t, 3), dtype=np.float32)
    gt_vis = np.ones((n, t), dtype=bool)
    # Track 0 undergoes 70-frame contiguous occlusion (>= 64 frames), then reappears at t=90
    gt_vis[0, 20:90] = False

    # Naive baseline loses track 0 after occlusion; AsymStream recovers it
    pred_naive = gt_3d.copy()
    pred_naive[0, 90:] += 5.0
    pred_asym = gt_3d.copy()

    m_naive = compute_post_long_occlusion_metrics(
        pred_naive, gt_vis.astype(np.float32), gt_3d, gt_vis, min_occl_frames=64
    )
    m_asym = compute_post_long_occlusion_metrics(
        pred_asym, gt_vis.astype(np.float32), gt_3d, gt_vis, min_occl_frames=64
    )
    assert m_naive["num_long_occl_tracks"] == 1
    assert m_asym["aj_3d_reapp"] == 1.0
    assert m_naive["aj_3d_reapp"] == 0.0


def test_pointodyssey_survival_and_mte():
    n, t = 2, 100
    gt_3d = np.ones((n, t, 3), dtype=np.float32) * 2.0
    gt_2d = np.ones((n, t, 2), dtype=np.float32) * 100.0
    gt_vis = np.ones((n, t), dtype=bool)

    pred_2d = gt_2d.copy()
    pred_2d[0, 50:] += 80.0  # fails 50px threshold at frame 50 -> survival=0.5 for track 0
    m = compute_pointodyssey_metrics(
        pred_2d, gt_3d, gt_vis.astype(np.float32), gt_2d, gt_3d, gt_vis
    )
    assert abs(m["survival_2d"] - 0.75) < 1e-4
    assert m["mte_2d"] < 1e-4


def test_pointodyssey_nan_outlier_preserves_mte_3d():
    n, t = 4, 100
    gt_2d = np.zeros((n, t, 2), dtype=np.float32)
    gt_3d = np.ones((n, t, 3), dtype=np.float32) * 3.0
    gt_vis = np.ones((n, t), dtype=bool)
    pred_2d = gt_2d.copy()
    # Single out-of-frame NaN should reduce survival_3d / apd_3d, not collapse mte_3d to NaN
    pred_3d_nan = gt_3d.copy()
    pred_3d_nan[0, 50, :] = np.nan
    m_nan = compute_pointodyssey_metrics(
        pred_2d, pred_3d_nan, gt_vis.astype(np.float32), gt_2d, gt_3d, gt_vis
    )
    assert np.isfinite(m_nan["mte_3d"]) and m_nan["mte_3d"] < 1e-4
    assert m_nan["survival_3d"] < 1.0 and m_nan["apd_3d"] < 1.0


def test_pose_and_depth_evaluation():
    t = 20
    gt_poses = np.repeat(np.eye(4, dtype=np.float32)[None], t, axis=0)
    gt_poses[:, 0, 3] = np.linspace(0, 5, t)
    sim3 = Sim3Transform(scale=2.2, rotation=np.eye(3), translation=np.array([1.0, -1.0, 0.5]))
    pred_poses = sim3.apply_camera_poses(gt_poses)

    pose_m = evaluate_camera_pose(pred_poses, gt_poses, align_sim3=True)
    assert pose_m["ate_rmse"] < 1e-5
    assert pose_m["rpe_trans"] < 1e-5
    assert pose_m["rpe_rot_deg"] < 1e-4

    gt_d = np.ones((t, 16, 16), dtype=np.float32) * 3.5
    depth_m = evaluate_video_depth(gt_d * 0.5, gt_d, alignment="scale_only_seq")
    assert depth_m["abs_rel"] < 1e-6
    assert abs(depth_m["delta_125"] - 1.0) < 1e-6


def test_world_camera_track_roundtrip():
    n, t = 5, 10
    rng = np.random.default_rng(7)
    angles = np.linspace(0.0, 0.8, t)
    c2w = np.repeat(np.eye(4, dtype=np.float64)[None], t, axis=0)
    c2w[:, 0, 0] = np.cos(angles)
    c2w[:, 0, 2] = np.sin(angles)
    c2w[:, 2, 0] = -np.sin(angles)
    c2w[:, 2, 2] = np.cos(angles)
    c2w[:, :3, 3] = np.stack([angles, -0.5 * angles, 0.25 * np.sin(angles)], axis=-1)

    pts_world = rng.normal(size=(n, t, 3)) + np.array([0.0, 0.0, 4.0])
    pts_cam = world_to_camera_tracks(pts_world, c2w)
    pts_world_rt = camera_to_world_tracks(pts_cam, c2w)
    assert np.allclose(pts_world_rt, pts_world, atol=1e-6)
    assert not np.allclose(pts_cam, pts_world, atol=1e-2)
