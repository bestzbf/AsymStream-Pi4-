"""Unit tests for Dynamic-Masked Dual-Anchor Sim(3) Stitcher, Lie maps, and LM pose-graph optimizer."""

import numpy as np
from scipy.spatial.transform import Rotation

from asymstream_pi4.config import Sim3Config
from asymstream_pi4.geometry import (
    DynamicMaskedSim3Stitcher,
    Sim3Edge,
    Sim3PoseGraphOptimizer,
    Sim3Transform,
    interpolate_poses_se3,
    sim3_exp,
    sim3_log,
    solve_weighted_sim3,
)


def test_weighted_sim3_exact_recovery():
    rng = np.random.default_rng(42)
    src = rng.normal(size=(500, 3))
    angle = 0.35
    rot_gt = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    gt = Sim3Transform(scale=1.75, rotation=rot_gt, translation=np.array([0.5, -1.2, 2.0]))
    dst = gt.apply_points(src)

    est = solve_weighted_sim3(src, dst)
    assert abs(est.scale - gt.scale) < 1e-6
    assert np.allclose(est.rotation, gt.rotation, atol=1e-6)
    assert np.allclose(est.translation, gt.translation, atol=1e-6)


def test_sim3_exp_log_roundtrip_and_group_ops():
    rng = np.random.default_rng(11)
    for scale in (1.0, 0.72, 1.65):
        rot = Rotation.from_euler("xyz", rng.uniform(-0.8, 0.8, size=3)).as_matrix()
        trans = rng.uniform(-3.0, 3.0, size=3)
        tf = Sim3Transform(scale=scale, rotation=rot, translation=trans)
        xi = sim3_log(tf)
        tf_rec = sim3_exp(xi)
        assert abs(tf_rec.scale - tf.scale) < 1e-9
        assert np.allclose(tf_rec.rotation, tf.rotation, atol=1e-9)
        assert np.allclose(tf_rec.translation, tf.translation, atol=1e-9)

        ident = tf.compose(tf.inverse())
        assert abs(ident.scale - 1.0) < 1e-9
        assert np.allclose(ident.rotation, np.eye(3), atol=1e-9)
        assert np.allclose(ident.translation, np.zeros(3), atol=1e-9)


def test_sim3_pose_graph_optimizer_closes_drifted_ring():
    # Build an exact 16-node closed circular loop, inject cumulative drift, and verify LM closure
    n_nodes = 16
    gt_nodes = []
    radius = 4.0
    for k in range(n_nodes):
        ang = 2.0 * np.pi * k / n_nodes
        rot = Rotation.from_euler("z", ang).as_matrix()
        trans = np.array([radius * np.cos(ang) - radius, radius * np.sin(ang), 0.0], dtype=np.float64)
        gt_nodes.append(Sim3Transform(scale=1.0, rotation=rot, translation=trans))

    edges = []
    for k in range(n_nodes - 1):
        rel = gt_nodes[k].inverse().compose(gt_nodes[k + 1])
        edges.append(Sim3Edge(src=k, dst=k + 1, rel_sim3=rel, weight=1.0))
    # True loop edge from node N-1 back to node 0
    rel_loop = gt_nodes[n_nodes - 1].inverse().compose(gt_nodes[0])
    edges.append(Sim3Edge(src=n_nodes - 1, dst=0, rel_sim3=rel_loop, weight=1.0))

    # Corrupt initial nodes with accumulating drift along the trajectory
    drifted_nodes = []
    for k, node in enumerate(gt_nodes):
        drift_xi = np.array([0.04 * k, -0.03 * k, 0.01 * k, 0.0, 0.0, 0.012 * k, 0.008 * k])
        drifted_nodes.append(node.compose(sim3_exp(drift_xi)))
    drifted_nodes[0] = gt_nodes[0]

    opt = Sim3PoseGraphOptimizer(max_iters=20, huber_delta=1.0)
    opt_nodes, stats = opt.optimize(drifted_nodes, edges)
    assert stats["final_cost"] < stats["init_cost"] * 1e-3

    err_before = float(np.linalg.norm(drifted_nodes[-1].translation - gt_nodes[-1].translation))
    err_after = float(np.linalg.norm(opt_nodes[-1].translation - gt_nodes[-1].translation))
    assert err_after < err_before * 0.05


def test_masked_sim3_beats_naive_with_40pct_dynamic_outliers():
    rng = np.random.default_rng(7)
    m, h, w = 4, 32, 32
    src_pts = rng.uniform(-2.0, 2.0, size=(m, h, w, 3)).astype(np.float32)
    angle = 0.25
    rot_gt = np.array(
        [
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ],
        dtype=np.float64,
    )
    gt = Sim3Transform(scale=1.35, rotation=rot_gt, translation=np.array([0.8, -0.4, 1.1]))
    dst_pts = gt.apply_points(src_pts.reshape(-1, 3)).reshape(m, h, w, 3).astype(np.float32)

    dyn_mask = np.zeros((m, h, w), dtype=np.float32)
    dyn_mask[:, :13, :] = 0.95
    dst_pts[:, :13, :, :] += np.array([4.5, -3.2, 2.8], dtype=np.float32)

    conf = np.ones((m, h, w), dtype=np.float32)
    naive_stitcher = DynamicMaskedSim3Stitcher(Sim3Config(mode="naive_full_pixel"))
    masked_stitcher = DynamicMaskedSim3Stitcher(
        Sim3Config(mode="masked_dual_anchor", lambda_scale_prior=0.0)
    )

    sim3_naive, _ = naive_stitcher.align_chunk(src_pts, dst_pts, conf, conf)
    sim3_masked, stats = masked_stitcher.align_chunk(
        src_pts, dst_pts, conf, conf, chunk_dyn_mask=dyn_mask, global_dyn_mask=dyn_mask
    )

    assert abs(sim3_masked.scale - gt.scale) < 1e-3
    assert np.linalg.norm(sim3_masked.translation - gt.translation) < 1e-3
    assert np.linalg.norm(sim3_naive.translation - gt.translation) > 0.5
    assert 0.55 < stats["static_ratio"] < 0.65


def test_se3_pose_interpolation():
    k_idx = np.array([0, 10])
    p0 = np.eye(4, dtype=np.float32)
    p1 = np.eye(4, dtype=np.float32)
    p1[:3, 3] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    interp = interpolate_poses_se3(k_idx, np.stack([p0, p1]), total_frames=11)
    assert interp.shape == (11, 4, 4)
    assert np.allclose(interp[5, :3, 3], [0.5, 1.0, 1.5], atol=1e-5)


def test_canonicalize_world_to_frame0():
    from asymstream_pi4.evaluation import evaluate_camera_pose
    from asymstream_pi4.pipelines.base import canonicalize_world_to_frame0

    rng = np.random.default_rng(19)
    rot0 = Rotation.from_euler("xyz", [0.4, -0.7, 1.1]).as_matrix()
    p0 = np.eye(4, dtype=np.float32)
    p0[:3, :3] = rot0
    p0[:3, 3] = np.array([2.5, -1.8, 3.2], dtype=np.float32)
    poses = np.repeat(p0[None], 10, axis=0)
    poses[:, 0, 3] += np.linspace(0.0, 1.0, 10, dtype=np.float32)

    tracks_3d = rng.normal(size=(4, 10, 3)).astype(np.float32)
    tracks_3d[1, 3, :] = np.nan

    poses_c, tr_c, _, _ = canonicalize_world_to_frame0(poses, tracks_3d=tracks_3d)
    assert np.allclose(poses_c[0], np.eye(4), atol=1e-5)
    assert tr_c is not None and np.isnan(tr_c[1, 3]).all()
    assert evaluate_camera_pose(poses_c, poses, align_sim3=True)["ate_rmse"] < 1e-5
