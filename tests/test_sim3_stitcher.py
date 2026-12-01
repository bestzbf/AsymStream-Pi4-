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


def test_inverse_depth_and_pose_consistency_sim3_rejects_far_noise():
    from asymstream_pi4.geometry import blend_se3_pose

    rng = np.random.default_rng(123)
    m, h, w = 6, 24, 24
    rot_gt = Rotation.from_euler("xyz", [0.18, -0.32, 0.25]).as_matrix()
    gt = Sim3Transform(scale=1.65, rotation=rot_gt, translation=np.array([1.2, -0.7, 0.9]))

    # Build overlap camera poses + near static points + noisy far background
    c_poses = np.repeat(np.eye(4, dtype=np.float64)[None], m, axis=0)
    for i in range(m):
        c_poses[i, :3, :3] = Rotation.from_euler("y", 0.05 * i).as_matrix()
        c_poses[i, :3, 3] = np.array([0.12 * i, 0.02 * i, 0.05 * i])
    g_poses = gt.apply_camera_poses(c_poses)

    # Local points: top half near (1.5m), bottom half far (25m)
    local_pts = np.zeros((m, h, w, 3), dtype=np.float64)
    local_pts[:, :12, :, 0] = rng.uniform(-1.0, 1.0, size=(m, 12, w))
    local_pts[:, :12, :, 1] = rng.uniform(-1.0, 1.0, size=(m, 12, w))
    local_pts[:, :12, :, 2] = rng.uniform(1.0, 2.2, size=(m, 12, w))
    local_pts[:, 12:, :, 0] = rng.uniform(-8.0, 8.0, size=(m, 12, w))
    local_pts[:, 12:, :, 1] = rng.uniform(-8.0, 8.0, size=(m, 12, w))
    local_pts[:, 12:, :, 2] = rng.uniform(22.0, 30.0, size=(m, 12, w))

    src_pts = np.einsum("mij,mhwj->mhwi", c_poses[:, :3, :3], local_pts) + c_poses[:, None, None, :3, 3]
    dst_clean = gt.apply_points(src_pts.reshape(-1, 3)).reshape(m, h, w, 3)
    conf = np.ones((m, h, w), dtype=np.float32)
    dyn = np.zeros((m, h, w), dtype=np.float32)

    # 1. Exact recovery with non-unit scale 1.65 when noiseless
    upgraded = DynamicMaskedSim3Stitcher(
        Sim3Config(
            mode="masked_dual_anchor",
            lambda_scale_prior=0.0,
            inverse_depth_weighting=True,
            pose_consistency_weight=0.35,
        )
    )
    est_exact, _ = upgraded.align_chunk(
        src_pts.astype(np.float32),
        dst_clean.astype(np.float32),
        conf,
        conf,
        chunk_dyn_mask=dyn,
        global_dyn_mask=dyn,
        chunk_poses=c_poses.astype(np.float32),
        global_poses=g_poses.astype(np.float32),
    )
    assert abs(est_exact.scale - gt.scale) < 1e-4
    assert np.linalg.norm(est_exact.translation - gt.translation) < 1e-4

    # 2. Inject heavy far-background depth noise (mimicking Sintel cave_2 / sky walls) + dynamic mask
    dst_noisy = dst_clean.copy()
    dst_noisy[:, 12:, :, :] += rng.normal(0.0, 2.5, size=(m, 12, w, 3))
    dyn[:, :4, :] = 0.90  # dynamic foreground lowers static_ratio -> triggers legacy lambda_scale_prior drift

    legacy = DynamicMaskedSim3Stitcher(Sim3Config(mode="masked_dual_anchor", lambda_scale_prior=0.25))
    est_leg, _ = legacy.align_chunk(
        src_pts.astype(np.float32), dst_noisy.astype(np.float32), conf, conf, dyn, dyn
    )
    est_upg, _ = upgraded.align_chunk(
        src_pts.astype(np.float32),
        dst_noisy.astype(np.float32),
        conf,
        conf,
        dyn,
        dyn,
        chunk_poses=c_poses.astype(np.float32),
        global_poses=g_poses.astype(np.float32),
    )
    err_leg = float(np.linalg.norm(est_leg.apply_camera_poses(c_poses)[:, :3, 3] - g_poses[:, :3, 3]))
    err_upg = float(np.linalg.norm(est_upg.apply_camera_poses(c_poses)[:, :3, 3] - g_poses[:, :3, 3]))
    assert err_upg < 0.05
    assert err_upg < err_leg * 0.20

    # 3. Verify SE(3) pose midpoint blend
    mid = blend_se3_pose(c_poses[0], c_poses[-1], 0.5)
    assert np.allclose(mid[:3, 3], 0.5 * (c_poses[0, :3, 3] + c_poses[-1, :3, 3]), atol=1e-6)
    assert abs(np.linalg.det(mid[:3, :3]) - 1.0) < 1e-6


def test_warp_trajectory_to_keyframe_poses_exactness_and_reprojection_invariance():
    from asymstream_pi4.evaluation import evaluate_camera_pose
    from asymstream_pi4.geometry import warp_trajectory_to_keyframe_poses

    t_len = 200
    t_arr = np.linspace(0.0, 2.0 * np.pi, t_len)
    gt_poses = np.repeat(np.eye(4, dtype=np.float64)[None], t_len, axis=0)
    for t in range(t_len):
        gt_poses[t, :3, :3] = Rotation.from_euler("xyz", [0.1 * np.sin(t_arr[t]), t_arr[t], 0.05 * t_arr[t]]).as_matrix()
        gt_poses[t, :3, 3] = np.array([3.0 * np.cos(t_arr[t]) + 20.0, 3.0 * np.sin(t_arr[t]) - 15.0, 0.4 * np.sin(2 * t_arr[t])])

    # 1. Exact global Sim(3) recovery far from origin (20m offset!)
    global_tf = Sim3Transform(scale=1.42, rotation=Rotation.from_euler("xyz", [0.3, -0.4, 0.5]).as_matrix(), translation=np.array([5.0, -3.0, 2.0]))
    shifted = global_tf.inverse().apply_camera_poses(gt_poses)
    kf_idx = list(np.linspace(0, t_len - 1, 25, dtype=np.int64))
    warped_exact, scales_exact, deltas_exact = warp_trajectory_to_keyframe_poses(
        shifted, kf_idx, gt_poses[kf_idx], [global_tf.scale] * len(kf_idx)
    )
    assert np.allclose(warped_exact, gt_poses, atol=1e-6)
    assert np.allclose(scales_exact, global_tf.scale, atol=1e-6)

    # 2. Smooth cumulative drift elimination + exact keyframe pose anchoring + exact camera-ray invariance
    drifted = gt_poses.copy()
    for t in range(t_len):
        frac = t / float(t_len - 1)
        d_rot = Rotation.from_euler("z", 0.45 * frac).as_matrix()
        d_s = 1.0 + 0.35 * frac
        drifted[t, :3, :3] = d_rot @ gt_poses[t, :3, :3]
        drifted[t, :3, 3] = d_s * (d_rot @ (gt_poses[t, :3, 3] - gt_poses[0, :3, 3])) + gt_poses[0, :3, 3] + np.array([0.8 * frac, -0.5 * frac, 0.2 * frac])

    kf_scales = [1.0 / (1.0 + 0.35 * (f / float(t_len - 1))) for f in kf_idx]
    warped, scales_w, deltas_w = warp_trajectory_to_keyframe_poses(drifted, kf_idx, gt_poses[kf_idx], kf_scales)

    # Keyframes match target poses to machine precision
    for j, f in enumerate(kf_idx):
        assert np.allclose(warped[f], gt_poses[f], atol=1e-10)

    ate_before = evaluate_camera_pose(drifted, gt_poses, align_sim3=True)["ate_rmse"]
    ate_after = evaluate_camera_pose(warped, gt_poses, align_sim3=True)["ate_rmse"]
    assert ate_after < 0.01
    assert ate_after < ate_before * 0.05

    # Exact camera-ray reprojection invariance for any 3D local point under delta_t
    p_local = np.array([[0.4, -0.3, 2.5], [-0.8, 0.6, 4.0]], dtype=np.float64)
    for t in (0, 37, 113, t_len - 1):
        p_world_old = (p_local @ drifted[t, :3, :3].T) + drifted[t, :3, 3]
        p_world_new = deltas_w[t].apply_points(p_world_old)
        p_cam_new = (p_world_new - warped[t, :3, 3]) @ warped[t, :3, :3]
        assert np.allclose(p_cam_new / scales_w[t], p_local, atol=1e-9)
