"""Unit tests for Row 5i long-horizon hierarchical submap GCR, loop-subwindow Sim(3) PGO, and fast-path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from asymstream_pi4.config import Sim3Config, TrackerConfig, WindowConfig, load_config
from asymstream_pi4.geometry.sim3_stitcher import (
    DynamicMaskedSim3Stitcher,
    Sim3Edge,
    Sim3PoseGraphOptimizer,
    Sim3Transform,
    sim3_exp,
    warp_trajectory_to_keyframe_poses,
)
from asymstream_pi4.memory.anchor_manager import AnchorManager
from asymstream_pi4.pipelines.streaming_pipeline import AsymStreamPi4Pipeline

ROOT = Path(__file__).resolve().parents[1]


def test_scale_normalized_inverse_depth_preserves_outdoor_far_facade_weight():
    rng = np.random.default_rng(7)
    # Outdoor scene: ground at 1.5m (noisy) + building facade at 20m (clean)
    n_ground, n_facade = 200, 800
    pts_ground = np.column_stack((rng.uniform(-2, 2, n_ground), rng.uniform(-1, 1, n_ground), rng.uniform(1.2, 2.0, n_ground)))
    pts_facade = np.column_stack((rng.uniform(-10, 10, n_facade), rng.uniform(-5, 5, n_facade), rng.uniform(18.0, 22.0, n_facade)))
    src = np.vstack((pts_ground, pts_facade)).reshape(1, 20, 50, 3).astype(np.float32)

    true_tf = Sim3Transform(
        scale=1.15,
        rotation=sim3_exp(np.array([0.0, 0.0, 0.0, 0.0, 0.12, 0.0, 0.0])).rotation,
        translation=np.array([0.5, -0.2, 0.8]),
    )
    dst = true_tf.apply_points(src.reshape(-1, 3)).reshape(1, 20, 50, 3).astype(np.float32)
    # Add systematic corruption to near-field ground only
    dst_flat = dst.reshape(-1, 3)
    dst_flat[:n_ground] += rng.normal(0.0, 0.8, size=(n_ground, 3))
    dst = dst_flat.reshape(1, 20, 50, 3)

    conf = np.ones((1, 20, 50), dtype=np.float32)
    dyn = np.zeros((1, 20, 50), dtype=np.float32)
    cam_pose = np.eye(4, dtype=np.float32)[None]

    cfg_raw = Sim3Config(inverse_depth_weighting=True, scale_normalized_inv_depth=False)
    cfg_norm = Sim3Config(inverse_depth_weighting=True, scale_normalized_inv_depth=True)

    tf_raw, _ = DynamicMaskedSim3Stitcher(cfg_raw).align_chunk(src, dst, conf, conf, dyn, dyn, chunk_poses=cam_pose)
    tf_norm, _ = DynamicMaskedSim3Stitcher(cfg_norm).align_chunk(src, dst, conf, conf, dyn, dyn, chunk_poses=cam_pose)

    err_raw = abs(tf_raw.scale - true_tf.scale)
    err_norm = abs(tf_norm.scale - true_tf.scale)
    assert err_norm < 0.02
    assert err_norm < err_raw


def test_place_archive_retrieval_and_covis_anchor_gating():
    mgr = AnchorManager(WindowConfig(k_static=4), TrackerConfig())
    rng = np.random.default_rng(12)
    # Simulate 25 chunks with distinct random 1024-d DINO prototypes; chunk 20 revisits chunk 3
    protos = [rng.normal(size=1024).astype(np.float32) for _ in range(25)]
    protos = [p / np.linalg.norm(p) for p in protos]

    for c in range(20):
        # 3 slightly perturbed unit-scale prototypes per chunk (0.005*sqrt(1024) ~= 0.16 noise norm)
        trip = [protos[c] + 0.005 * rng.normal(size=1024).astype(np.float32) for _ in range(3)]
        mgr.record_chunk_place(c, [c * 48, c * 48 + 24, c * 48 + 47], trip)

    # Chunk 20 revisits chunk 3 -> should retrieve chunk 3 cleanly across ALL 20 chunks (not just k_static=4!)
    query_trip = [protos[3] + 0.005 * rng.normal(size=1024).astype(np.float32) for _ in range(3)]
    hits = mgr.retrieve_loop_chunks(query_trip, current_chunk_idx=20, min_chunk_gap=6, cos_thresh=0.78, max_hits=1)
    assert len(hits) == 1
    assert hits[0][0] == 3
    assert hits[0][1] > 0.85

    # Unrelated chunk 21 -> zero false positives
    hits_none = mgr.retrieve_loop_chunks([protos[21]] * 3, current_chunk_idx=21, min_chunk_gap=6, cos_thresh=0.78)
    assert hits_none == []

    # Co-visibility gating keeps only matching static anchors and blocks far-away unrelated anchors
    mgr.static_anchors = [0, 100, 500, 900]
    mgr.static_prototypes = {0: protos[0], 100: protos[1], 500: protos[3], 900: protos[9]}
    kept = mgr.select_covisible_static_anchors(
        cur_proto=protos[3], cur_pose=None, cur_local_pts=None, cos_thresh=0.65
    )
    assert kept == [500]


def test_submap_gcr_keyframe_span_and_loop_pgo_closure():
    cfg = load_config(ROOT / "configs" / "ablations" / "row5i_long_horizon_loop_pgo.yaml")
    assert cfg.gcr.max_submap_span_frames == 1080
    assert cfg.gcr.lazy_local_point_scaling is True
    assert cfg.sim3.enable_loop_subwindow_pgo is True
    assert cfg.sim3.loop_subwindow_min_chunk_gap == 12
    assert cfg.sim3.loop_subwindow_cooldown_chunks == 3
    assert cfg.asym_kv.point_head_batch_size == 8

    # Verify submap keyframe selection stays strictly inside [sub_start, committed_end)
    class _DummyAdapter:
        pass

    pipe = AsymStreamPi4Pipeline(_DummyAdapter(), cfg)  # type: ignore[arg-type]
    kfs = pipe._select_gcr_keyframes(
        chunk_keyframes={k: k * 48 for k in range(40)},
        max_k=60,
        committed_end=1920,
        start_frame=1320,
    )
    assert kfs[0] == 1320
    assert kfs[-1] == 1919
    assert all(1320 <= f < 1920 for f in kfs)
    diffs = np.diff(kfs)
    assert float(np.median(diffs)) <= 10.5
    assert int(diffs.max()) <= 20  # dense co-visibility preserved (vs 66-frame gap in flat 3961-frame GCR)

    # Verify exact Lie-group loop edge formula + Sim3PoseGraphOptimizer closes a drifted 12-chunk loop
    n_chunks = 12
    # Ground-truth circular loop of radius 10m
    angles = np.linspace(0.0, 2.0 * np.pi, n_chunks, endpoint=False)
    gt_nodes = [
        Sim3Transform(
            scale=1.0,
            rotation=sim3_exp(np.array([0.0, 0.0, 0.0, 0.0, a, 0.0, 0.0])).rotation,
            translation=np.array([10.0 * np.sin(a), 0.0, 10.0 * (1.0 - np.cos(a))]),
        )
        for a in angles
    ]
    # Inject systematic drift per sequential step (+2% scale, +3 deg yaw)
    drift_step = sim3_exp(np.array([0.05, 0.0, 0.0, 0.0, np.deg2rad(3.0), 0.0, np.log(1.02)]))
    init_nodes = [gt_nodes[0]]
    edges = []
    for k in range(1, n_chunks):
        rel_gt = gt_nodes[k - 1].inverse().compose(gt_nodes[k])
        rel_noisy = rel_gt.compose(drift_step)
        init_nodes.append(init_nodes[-1].compose(rel_noisy))
        edges.append(Sim3Edge(src=k - 1, dst=k, rel_sim3=rel_noisy, weight=1.0))

    # Add exact loop-closure edge (0 -> n_chunks - 1) computed via our (S_a o S_b^{-1}) formula
    s_a = Sim3Transform.identity()
    # S_b maps GT world -> drifted node (n_chunks - 1)
    s_b = init_nodes[-1].compose(gt_nodes[-1].inverse())
    corr_dst = s_a.compose(s_b.inverse())
    rel_loop = init_nodes[0].inverse().compose(corr_dst.compose(init_nodes[-1]))
    edges.append(Sim3Edge(src=0, dst=n_chunks - 1, rel_sim3=rel_loop, weight=4.0))

    opt_nodes, stats = Sim3PoseGraphOptimizer(max_iters=25, huber_delta=0.2).optimize(init_nodes, edges)
    init_err = np.linalg.norm(init_nodes[-1].translation - gt_nodes[-1].translation)
    opt_err = np.linalg.norm(opt_nodes[-1].translation - gt_nodes[-1].translation)
    assert opt_err < 0.15 * init_err
    assert stats["final_cost"] < stats["init_cost"]


def test_row5i_submap_gcr_only_config_loads_cleanly():
    cfg = load_config(ROOT / "configs" / "ablations" / "row5i_submap_gcr_only.yaml")
    assert cfg.name == "row5i_submap_gcr_only"
    assert cfg.sim3.enable_loop_subwindow_pgo is False
    assert cfg.gcr.max_submap_span_frames == 1080
    assert cfg.asym_kv.point_head_batch_size == 8
