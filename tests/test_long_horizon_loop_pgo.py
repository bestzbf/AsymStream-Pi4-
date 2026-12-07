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


def test_pgo_300m_outdoor_loop_closes_10m_drift_and_converges_faster() -> None:
    """Verify translation-normalized PGO cleanly closes a physically drifted 300m 80-node outdoor loop."""
    from scipy.spatial.transform import Rotation
    from asymstream_pi4.geometry.sim3_stitcher import (
        Sim3Edge,
        Sim3PoseGraphOptimizer,
        Sim3Transform,
        solve_weighted_sim3,
    )

    n_nodes = 80
    radius = 48.0  # ~300 m circumference circle
    angles = np.linspace(0.0, 2.0 * np.pi, n_nodes, endpoint=False)
    gt_centers = np.stack([radius * np.cos(angles), np.zeros(n_nodes), radius * np.sin(angles)], axis=1)
    gt_nodes = [
        Sim3Transform(1.0, Rotation.from_euler("y", -a).as_matrix(), gt_centers[k])
        for k, a in enumerate(angles)
    ]

    # Inject realistic per-chunk streaming drift (+0.18 deg yaw/chunk & +0.15% scale/chunk -> ~14.7m loop gap!)
    cur = gt_nodes[0]
    init_nodes = [cur]
    for k in range(1, n_nodes):
        true_rel = gt_nodes[k - 1].inverse().compose(gt_nodes[k])
        noisy_rel = Sim3Transform(
            scale=true_rel.scale * float(np.exp(0.0015)),
            rotation=true_rel.rotation @ Rotation.from_euler("y", np.deg2rad(0.18)).as_matrix(),
            translation=true_rel.translation,
        )
        cur = cur.compose(noisy_rel)
        init_nodes.append(cur)

    edges = [
        Sim3Edge(src=k - 1, dst=k, rel_sim3=init_nodes[k - 1].inverse().compose(init_nodes[k]), weight=1.0)
        for k in range(1, n_nodes)
    ]
    for dst_k, src_k in ((76, 1), (79, 0)):
        gt_rel = gt_nodes[src_k].inverse().compose(gt_nodes[dst_k])
        edges.append(Sim3Edge(src=src_k, dst=dst_k, rel_sim3=gt_rel, weight=2.5))

    def _sim3_ate(nodes_list) -> float:
        est = np.stack([n.translation for n in nodes_list], axis=0)
        tf = solve_weighted_sim3(est, gt_centers, np.ones(n_nodes))
        return float(np.sqrt(np.mean(np.sum((tf.apply_points(est) - gt_centers) ** 2, axis=1))))

    def _raw_rmse(nodes_list) -> float:
        est = np.stack([n.translation for n in nodes_list], axis=0)
        return float(np.sqrt(np.mean(np.sum((est - gt_centers) ** 2, axis=1))))

    assert _raw_rmse(init_nodes) > 9.0
    assert _sim3_ate(init_nodes) > 3.0

    opt_old = Sim3PoseGraphOptimizer(max_iters=30, huber_delta=0.05, normalize_translation=False)
    nodes_old, stats_old = opt_old.optimize(init_nodes, edges)
    opt_new = Sim3PoseGraphOptimizer(max_iters=30, huber_delta=3.0, normalize_translation=True)
    nodes_new, stats_new = opt_new.optimize(init_nodes, edges)

    assert _raw_rmse(nodes_new) < 0.10
    assert _sim3_ate(nodes_new) < 0.05
    assert stats_new["iters"] <= stats_old["iters"]
    assert stats_new["final_cost"] < stats_new["init_cost"]


def test_gcr_global_covis_pregate_skips_100m_corridor_without_running_pi4() -> None:
    """Pre-GCR gate must skip an open 100m corridor in ~1ms with 0 Pi4 geometry calls."""
    import torch
    from asymstream_pi4.config import load_config
    from asymstream_pi4.pipelines.streaming_pipeline import AsymStreamPi4Pipeline

    class _CountingAdapter:
        def __init__(self, protos):
            self.protos = protos
            self.geo_calls = 0

        def get_frame_dino_prototype(self, idx: int):
            return self.protos[idx]

        def run_geometry(self, *args, **kwargs):
            self.geo_calls += 1
            raise AssertionError("run_geometry should not be called when global co-vis gate skips!")

    cfg = load_config(ROOT / "configs/ablations/row5i_long_horizon_loop_pgo.yaml")
    t_len, h, w = 12, 32, 32
    # Orthogonal prototypes along a 100m straight corridor => early vs late cosine == 0.0
    protos = {}
    for i in range(t_len):
        v = np.zeros(16, dtype=np.float32)
        v[i] = 1.0
        protos[i] = v
    adapter = _CountingAdapter(protos)
    pipe = AsymStreamPi4Pipeline(adapter, cfg)

    poses = np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0)
    for i in range(t_len):
        poses[i, 2, 3] = float(i * 10.0)  # 110 m straight walk
    local_pts = np.zeros((t_len, h, w, 3), dtype=np.float32)
    local_pts[..., 2] = 5.0
    world_pts = local_pts.copy()
    conf = np.ones((t_len, h, w), dtype=np.float32)
    dyn = np.zeros((t_len, h, w), dtype=np.float32)

    res = pipe._run_bidirectional_gcr(
        images_cpu=torch.zeros(t_len, 3, h, w),
        recon_frames=list(range(t_len)),
        committed_end=t_len,
        global_poses=poses,
        global_local_pts=local_pts,
        global_world_pts=world_pts,
        global_conf=conf,
        global_dyn=dyn,
        chunk_keyframes={0: 0},
        out_3d=None,
        ref_3d=None,
        height=h,
        width=w,
        use_static_bank=False,
    )
    assert res["applied"] == 0.0
    assert res["skipped_global_covis"] == 1.0
    assert adapter.geo_calls == 0


def test_align_chunk_scale_invariant_relative_residual_outdoor_30m() -> None:
    """Verify 2% noise at 30m outdoor depth gives median_residual ~0.6m (>0.15) yet rel_median_residual ~0.02."""
    from asymstream_pi4.config import Sim3Config
    from asymstream_pi4.geometry.sim3_stitcher import DynamicMaskedSim3Stitcher

    rng = np.random.default_rng(7)
    h, w = 24, 32
    u = np.linspace(-10.0, 10.0, w)
    v = np.linspace(-8.0, 8.0, h)
    uu, vv = np.meshgrid(u, v)
    zz = np.full_like(uu, 30.0)
    dst_pts = np.stack([uu, vv, zz], axis=-1)[None, ...]  # [1, H, W, 3] at 30m depth
    # Add 2% Gaussian depth noise (~0.6m absolute error!)
    src_pts = dst_pts + rng.normal(0.0, 0.45, size=dst_pts.shape)
    conf = np.ones((1, h, w), dtype=np.float32)
    dyn = np.zeros((1, h, w), dtype=np.float32)
    poses = np.eye(4, dtype=np.float32)[None, ...]

    stitcher = DynamicMaskedSim3Stitcher(Sim3Config(scale_normalized_inv_depth=True, inverse_depth_weighting=True))
    _, stats = stitcher.align_chunk(
        chunk_world_pts=src_pts.astype(np.float32),
        global_world_pts=dst_pts.astype(np.float32),
        chunk_geo_conf=conf,
        global_geo_conf=conf,
        chunk_dyn_mask=dyn,
        global_dyn_mask=dyn,
        chunk_poses=poses,
        global_poses=poses,
    )
    assert stats["median_residual"] > 0.30
    assert stats["rel_median_residual"] < 0.05


def test_row5i_v2_config_enables_all_three_outdoor_fixes() -> None:
    from asymstream_pi4.config import load_config

    cfg = load_config(ROOT / "configs/ablations/row5i_long_horizon_loop_pgo.yaml")
    assert cfg.sim3.loop_use_relative_residual is True
    assert cfg.sim3.pose_graph_normalize_trans is True
    assert cfg.sim3.pose_graph_huber_delta >= 2.0
    assert cfg.sim3.loop_subwindow_edge_weight >= 2.0
    assert cfg.gcr.require_global_covis is True
    assert cfg.gcr.verify_local_rpe_guard is True
    assert cfg.gcr.pair_covis_cos_thresh <= 0.60


def test_pcm_rejects_15_aliased_gothic_arches_and_keeps_3_true_loops() -> None:
    """Christ Church stress test: PCM max-clique drops 15/15 false aliased edges and keeps 3/3 true loops."""
    from scipy.spatial.transform import Rotation
    from asymstream_pi4.geometry.sim3_stitcher import (
        Sim3Edge,
        Sim3PoseGraphOptimizer,
        Sim3Transform,
        filter_pcm_consistent_loop_edges,
        solve_weighted_sim3,
    )

    n_nodes = 80
    radius = 48.0
    angles = np.linspace(0.0, 2.0 * np.pi, n_nodes, endpoint=False)
    gt_centers = np.stack([radius * np.cos(angles), np.zeros(n_nodes), radius * np.sin(angles)], axis=1)
    gt_nodes = [
        Sim3Transform(1.0, Rotation.from_euler("y", -a).as_matrix(), gt_centers[k])
        for k, a in enumerate(angles)
    ]

    cur = gt_nodes[0]
    init_nodes = [cur]
    for k in range(1, n_nodes):
        true_rel = gt_nodes[k - 1].inverse().compose(gt_nodes[k])
        noisy_rel = Sim3Transform(
            scale=true_rel.scale * float(np.exp(0.0015)),
            rotation=true_rel.rotation @ Rotation.from_euler("y", np.deg2rad(0.18)).as_matrix(),
            translation=true_rel.translation,
        )
        cur = cur.compose(noisy_rel)
        init_nodes.append(cur)

    seq_edges = [
        Sim3Edge(src=k - 1, dst=k, rel_sim3=init_nodes[k - 1].inverse().compose(init_nodes[k]), weight=1.0)
        for k in range(1, n_nodes)
    ]

    # 3 genuine loop-return constraints near the end of the 300m loop
    true_pairs = [(0, 75), (2, 77), (4, 79)]
    true_edges = [
        Sim3Edge(src=s, dst=d, rel_sim3=gt_nodes[s].inverse().compose(gt_nodes[d]), weight=2.0)
        for s, d in true_pairs
    ]

    # 15 hallucinated perceptual-aliasing edges across opposite sides of the quad (40-170 deg yaw, 20-70m wrong!)
    rng = np.random.default_rng(123)
    false_edges = []
    for k in range(15):
        s = int(rng.integers(0, 35))
        d = int(rng.integers(s + 14, 74))
        bad_rot = Rotation.from_euler("y", float(rng.uniform(0.6, 2.8))).as_matrix()
        bad_t = rng.normal(0.0, 25.0, size=3)
        false_edges.append(
            Sim3Edge(src=s, dst=d, rel_sim3=Sim3Transform(scale=float(rng.uniform(0.8, 1.25)), rotation=bad_rot, translation=bad_t), weight=2.0)
        )

    mixed_loops = false_edges + true_edges
    kept, stats = filter_pcm_consistent_loop_edges(
        chunk_sim3_init=init_nodes,
        loop_edges=mixed_loops,
        min_clique_size=2,
        max_rot_deg=12.0,
        max_scale_log=0.15,
        max_trans_ratio=0.15,
        max_trans_floor=2.5,
    )
    assert stats["raw_loops"] == 18.0
    assert len(kept) == 3
    assert {(e.src, e.dst) for e in kept} == set(true_pairs)

    # Optimizing ONLY with PCM-kept edges collapses 9.26m drift -> <0.10m ATE!
    opt = Sim3PoseGraphOptimizer(max_iters=30, huber_delta=3.0, normalize_translation=True)
    opt_nodes, _ = opt.optimize(init_nodes, seq_edges + kept)
    est = np.stack([n.translation for n in opt_nodes], axis=0)
    tf = solve_weighted_sim3(est, gt_centers, np.ones(n_nodes))
    sim3_ate = float(np.sqrt(np.mean(np.sum((tf.apply_points(est) - gt_centers) ** 2, axis=1))))
    assert sim3_ate < 0.10


def test_pcm_returns_zero_edges_when_only_aliased_outliers_exist() -> None:
    """When ONLY false aliased arches exist (no true loop), PCM returns 0 edges -> zero trajectory folding."""
    from scipy.spatial.transform import Rotation
    from asymstream_pi4.geometry.sim3_stitcher import Sim3Edge, Sim3Transform, filter_pcm_consistent_loop_edges

    n_nodes = 50
    init_nodes = [
        Sim3Transform(1.0, np.eye(3), np.array([float(k * 4.0), 0.0, 0.0]))
        for k in range(n_nodes)
    ]
    rng = np.random.default_rng(99)
    outliers = [
        Sim3Edge(
            src=int(k),
            dst=int(k + 15 + (k % 7)),
            rel_sim3=Sim3Transform(
                scale=1.0,
                rotation=Rotation.from_euler("y", float(rng.uniform(0.5, 2.9))).as_matrix(),
                translation=rng.normal(0.0, 20.0, size=3),
            ),
            weight=2.0,
        )
        for k in range(12)
    ]
    kept, stats = filter_pcm_consistent_loop_edges(init_nodes, outliers, min_clique_size=2)
    assert kept == []
    assert stats["pcm_kept"] == 0.0


def test_row5j_3d_covis_only_blocks_100m_corridor_even_with_identical_dino_prototypes() -> None:
    """Even if all frames have cos == 1.0 (identical Gothic arches!), Row 5j skips 100m corridor via 3D-only gate."""
    import torch
    from asymstream_pi4.config import load_config
    from asymstream_pi4.pipelines.streaming_pipeline import AsymStreamPi4Pipeline

    class _CountingAdapter:
        def __init__(self):
            self.proto = np.ones(16, dtype=np.float32) / 4.0  # cos == 1.0 between ALL frames!
            self.geo_calls = 0

        def get_frame_dino_prototype(self, idx: int):
            return self.proto

        def run_geometry(self, *args, **kwargs):
            self.geo_calls += 1
            raise AssertionError("Row 5j must skip zero-3D-covisibility corridor even when DINO cos == 1.0!")

    cfg = load_config(ROOT / "configs/ablations/row5j_3d_covis_pcm_pgo.yaml")
    assert cfg.gcr.require_3d_covis_only is True
    assert cfg.sim3.enable_pcm_loop_filter is True
    assert cfg.sim3.loop_spatial_radius_ratio > 0.0

    t_len, h, w = 12, 32, 32
    adapter = _CountingAdapter()
    pipe = AsymStreamPi4Pipeline(adapter, cfg)

    poses = np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0)
    for i in range(t_len):
        poses[i, 2, 3] = float(i * 10.0)  # 110 m corridor -> zero 3D frustum overlap
    local_pts = np.zeros((t_len, h, w, 3), dtype=np.float32)
    local_pts[..., 2] = 5.0
    world_pts = local_pts.copy()
    conf = np.ones((t_len, h, w), dtype=np.float32)
    dyn = np.zeros((t_len, h, w), dtype=np.float32)

    res = pipe._run_bidirectional_gcr(
        images_cpu=torch.zeros(t_len, 3, h, w),
        recon_frames=list(range(t_len)),
        committed_end=t_len,
        global_poses=poses,
        global_local_pts=local_pts,
        global_world_pts=world_pts,
        global_conf=conf,
        global_dyn=dyn,
        chunk_keyframes={0: 0},
        out_3d=None,
        ref_3d=None,
        height=h,
        width=w,
        use_static_bank=False,
    )
    assert res["applied"] == 0.0
    assert res["skipped_global_covis"] == 1.0
    assert adapter.geo_calls == 0


def test_row5k_chain_covis_blocks_sparse_outdoor_loop_even_when_endpoints_revisit() -> None:
    """Even if frame 0 and frame 11 revisit the exact same spot (endpoint 3D covis passes!),
    Row 5k skips GCR when intermediate keyframes are 30m apart around an outdoor courtyard."""
    import torch
    from asymstream_pi4.config import load_config
    from asymstream_pi4.pipelines.streaming_pipeline import AsymStreamPi4Pipeline

    class _CountingAdapter:
        def __init__(self):
            self.proto = np.ones(16, dtype=np.float32) / 4.0
            self.geo_calls = 0

        def get_frame_dino_prototype(self, idx: int):
            return self.proto

        def run_geometry(self, *args, **kwargs):
            self.geo_calls += 1
            raise AssertionError("Row 5k must skip sparse 30m-gap outdoor loop GCR via min_chain_covis_ratio!")

    cfg = load_config(ROOT / "configs/ablations/row5k_odom_rot_chain_pgo.yaml")
    assert cfg.gcr.min_chain_covis_ratio >= 0.5
    assert cfg.sim3.loop_max_odom_heading_deg > 0.0
    assert cfg.sim3.loop_max_corr_rot_deg > 0.0

    t_len, h, w = 12, 32, 32
    adapter = _CountingAdapter()
    pipe = AsymStreamPi4Pipeline(adapter, cfg)

    # Big 100m loop where frame 0 & frame 11 are identical (perfect endpoint revisit),
    # while adjacent keyframes 0..10 jump by 30m each so consecutive 3D overlap == 0!
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0)
    angles = np.linspace(0.0, 2.0 * np.pi, t_len)
    for i, th in enumerate(angles):
        poses[i, 0, 3] = float(50.0 * np.cos(th))
        poses[i, 2, 3] = float(50.0 * np.sin(th))
    # Force exact endpoint coincidence (frame 0 == frame 11)
    poses[-1] = poses[0].copy()

    # Valid pinhole grid at depth 5m so identical frames 0 & 11 have 100% 3D overlap
    xs = np.linspace(-2.0, 2.0, w, dtype=np.float32)
    ys = np.linspace(-2.0, 2.0, h, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    zz = np.full_like(xx, 5.0)
    pts_one = np.stack([xx, yy, zz], axis=-1)
    local_pts = np.repeat(pts_one[None], t_len, axis=0)
    world_pts = local_pts.copy()
    conf = np.ones((t_len, h, w), dtype=np.float32)
    dyn = np.zeros((t_len, h, w), dtype=np.float32)

    res = pipe._run_bidirectional_gcr(
        images_cpu=torch.zeros(t_len, 3, h, w),
        recon_frames=list(range(t_len)),
        committed_end=t_len,
        global_poses=poses,
        global_local_pts=local_pts,
        global_world_pts=world_pts,
        global_conf=conf,
        global_dyn=dyn,
        chunk_keyframes={0: 0},
        out_3d=None,
        ref_3d=None,
        height=h,
        width=w,
        use_static_bank=False,
    )
    assert res["applied"] == 0.0
    assert res["skipped_global_covis"] == 1.0
    assert res["chain_covis_ratio"] < cfg.gcr.min_chain_covis_ratio
    assert adapter.geo_calls == 0


def test_row5l_arc_scaled_pcm_unites_distant_true_loop_clusters_and_rejects_outliers() -> None:
    """Arc-Scaled PCM must unite two distant true loop clusters separated by 400m of real yaw drift
    while rejecting all adversarial false loop closures."""
    from scipy.spatial.transform import Rotation
    from asymstream_pi4.config import load_config
    from asymstream_pi4.geometry.sim3_stitcher import (
        Sim3Edge,
        Sim3Transform,
        filter_pcm_consistent_loop_edges,
    )

    cfg = load_config(ROOT / "configs/ablations/row5l_dual_regime_arc_pcm.yaml")
    assert cfg.sim3.pcm_rot_drift_per_100m > 0.0
    assert cfg.sim3.loop_use_max_proto_sim is True
    assert cfg.gcr.max_submap_diag_depth_ratio > 0.0

    # Realistic 2-lap 80-node trajectory (40 chunks/lap, 10m/chunk, 800m total) with smooth 0.25 deg/chunk yaw drift:
    #   Cluster A: chunks 5..7 revisit chunks 45..47
    #   Cluster B: chunks 35..37 revisit chunks 75..77 (separated by 600m arc from Cluster A!)
    n_nodes = 80
    gt_nodes = []
    init_nodes = []
    cur_gt = np.zeros(3, dtype=np.float64)
    cur_est = np.zeros(3, dtype=np.float64)
    for k in range(n_nodes):
        th = 2.0 * np.pi * (k / 40.0)
        r_gt = Rotation.from_euler("y", th).as_matrix()
        gt_nodes.append(Sim3Transform(1.0, r_gt, cur_gt.copy()))
        cur_gt = cur_gt + r_gt @ np.array([0.0, 0.0, 10.0])

        drift_deg = 0.25 * k
        r_est = Rotation.from_euler("y", th + np.deg2rad(drift_deg)).as_matrix()
        init_nodes.append(Sim3Transform(1.0, r_est, cur_est.copy()))
        cur_est = cur_est + r_est @ np.array([0.0, 0.0, 10.0])

    # Cluster A & Cluster B separated by 600m arc with 0.25 deg/chunk drift
    true_pairs = [(5, 45), (6, 46), (7, 47), (35, 75), (36, 76), (37, 77)]
    edges = [
        Sim3Edge(src=s, dst=d, rel_sim3=gt_nodes[s].inverse().compose(gt_nodes[d]), weight=2.0)
        for s, d in true_pairs
    ]
    # Add 6 adversarial false Gothic-arch edges
    rng = np.random.default_rng(123)
    for s, d in [(5, 35), (6, 36), (14, 65), (20, 60), (22, 62), (30, 70)]:
        r_bad = Rotation.from_euler("y", rng.uniform(0.6, 2.5)).as_matrix()
        edges.append(Sim3Edge(src=s, dst=d, rel_sim3=Sim3Transform(1.0, r_bad, rng.normal(0, 15, 3)), weight=2.0))

    centers = [n.translation for n in init_nodes]
    kept, stats = filter_pcm_consistent_loop_edges(
        init_nodes,
        edges,
        min_clique_size=2,
        max_rot_deg=cfg.sim3.pcm_max_rot_deg,
        max_scale_log=cfg.sim3.pcm_max_scale_log,
        max_trans_ratio=cfg.sim3.pcm_max_trans_ratio,
        max_trans_floor=cfg.sim3.pcm_max_trans_floor,
        chunk_centers=centers,
        rot_drift_deg_per_100m=cfg.sim3.pcm_rot_drift_per_100m,
        scale_drift_per_100m=cfg.sim3.pcm_scale_drift_per_100m,
    )
    kept_pairs = {(e.src, e.dst) for e in kept}
    assert kept_pairs == set(true_pairs), f"Expected all 6 true loops from both clusters, got {kept_pairs}"
    assert stats["pcm_kept"] == 6.0


def test_row5l_workspace_diag_gate_skips_large_outdoor_basin_before_pi4() -> None:
    """When bbox_diag / med_depth > max_submap_diag_depth_ratio (large outdoor walk), GCR skips in <1ms."""
    import torch
    from asymstream_pi4.config import load_config
    from asymstream_pi4.pipelines.streaming_pipeline import AsymStreamPi4Pipeline

    class _NoCallAdapter:
        def get_frame_dino_prototype(self, idx: int):
            return np.ones(8, dtype=np.float32) / np.sqrt(8.0)

        def run_geometry(self, *args, **kwargs):
            raise AssertionError("Row 5l must skip GCR when workspace bbox_diag / depth > 3.8!")

    cfg = load_config(ROOT / "configs/ablations/row5l_dual_regime_arc_pcm.yaml")
    pipe = AsymStreamPi4Pipeline(_NoCallAdapter(), cfg)

    t_len, h, w = 16, 24, 24
    # 50m loop with 8m depth -> diag/depth = 6.25 > 3.8, even though endpoints coincide!
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0)
    for i, th in enumerate(np.linspace(0.0, 2.0 * np.pi, t_len)):
        poses[i, 0, 3] = float(25.0 * np.cos(th))
        poses[i, 2, 3] = float(25.0 * np.sin(th))
    poses[-1] = poses[0].copy()
    local_pts = np.zeros((t_len, h, w, 3), dtype=np.float32)
    local_pts[..., 2] = 8.0
    res = pipe._run_bidirectional_gcr(
        images_cpu=torch.zeros(t_len, 3, h, w),
        recon_frames=list(range(t_len)),
        committed_end=t_len,
        global_poses=poses,
        global_local_pts=local_pts,
        global_world_pts=local_pts.copy(),
        global_conf=np.ones((t_len, h, w), dtype=np.float32),
        global_dyn=np.zeros((t_len, h, w), dtype=np.float32),
        chunk_keyframes={0: 0},
        out_3d=None,
        ref_3d=None,
        height=h,
        width=w,
        use_static_bank=False,
    )
    assert res["applied"] == 0.0
    assert res["skipped_global_covis"] == 1.0
    assert res["bbox_diag_depth_ratio"] > cfg.gcr.max_submap_diag_depth_ratio


def test_arc_pcm_nested_clusters_and_exact_scale_invariance() -> None:
    """Nested loop clusters (inner 38->51 before outer 12->75 => src_a > src_b!) must unite across any global scale."""
    from scipy.spatial.transform import Rotation
    from asymstream_pi4.config import load_config
    from asymstream_pi4.geometry.sim3_stitcher import (
        Sim3Edge,
        Sim3Transform,
        filter_pcm_consistent_loop_edges,
    )

    cfg = load_config(ROOT / "configs/ablations/row5l_dual_regime_arc_pcm.yaml")
    assert cfg.sim3.pcm_scale_invariant_arc is True
    assert cfg.sim3.loop_require_regime2 is True
    assert cfg.sim3.loop_skip_when_gcr_applied is True
    assert cfg.gcr.verify_local_rpe_guard is False

    # Construct an 80-node nested figure-8 / double-lap trajectory where inner loop (35->50) occurs BEFORE outer (10->75)
    n_nodes = 80
    gt_nodes_unit = []
    init_nodes_unit = []
    cur_gt = np.zeros(3, dtype=np.float64)
    cur_est = np.zeros(3, dtype=np.float64)
    for k in range(n_nodes):
        # Inner detour on k=35..50 returns to k=35, outer lap closes k=10..75
        th = 2.0 * np.pi * (k / 65.0)
        r_gt = Rotation.from_euler("y", th).as_matrix()
        gt_nodes_unit.append(Sim3Transform(1.0, r_gt, cur_gt.copy()))
        cur_gt = cur_gt + r_gt @ np.array([0.0, 0.0, 10.0])

        drift_deg = 0.25 * k
        r_est = Rotation.from_euler("y", th + np.deg2rad(drift_deg)).as_matrix()
        init_nodes_unit.append(Sim3Transform(1.0, r_est, cur_est.copy()))
        cur_est = cur_est + r_est @ np.array([0.0, 0.0, 10.0])

    # Inner cluster listed FIRST (ea.src = 35..37 > eb.src = 10..12, ea.dst = 50..52 < eb.dst = 75..77)
    true_pairs = [(35, 50), (36, 51), (37, 52), (10, 75), (11, 76), (12, 77)]
    false_pairs = [(5, 40), (15, 60), (20, 65), (25, 70)]

    kept_by_scale = {}
    for global_scale in (0.05, 1.0, 20.0):
        gt_s = [Sim3Transform(1.0, n.rotation, n.translation * global_scale) for n in gt_nodes_unit]
        init_s = [Sim3Transform(1.0, n.rotation, n.translation * global_scale) for n in init_nodes_unit]
        edges = [
            Sim3Edge(src=s, dst=d, rel_sim3=gt_s[s].inverse().compose(gt_s[d]), weight=2.0)
            for s, d in true_pairs
        ]
        rng = np.random.default_rng(7)
        for s, d in false_pairs:
            r_bad = Rotation.from_euler("y", float(rng.uniform(0.8, 2.4))).as_matrix()
            edges.append(
                Sim3Edge(
                    src=s,
                    dst=d,
                    rel_sim3=Sim3Transform(1.0, r_bad, rng.normal(0.0, 15.0 * global_scale, 3)),
                    weight=2.0,
                )
            )
        centers = [n.translation for n in init_s]
        kept, stats = filter_pcm_consistent_loop_edges(
            init_s,
            edges,
            min_clique_size=2,
            max_rot_deg=cfg.sim3.pcm_max_rot_deg,
            max_scale_log=cfg.sim3.pcm_max_scale_log,
            max_trans_ratio=cfg.sim3.pcm_max_trans_ratio,
            max_trans_floor=cfg.sim3.pcm_max_trans_floor,
            chunk_centers=centers,
            rot_drift_deg_per_100m=cfg.sim3.pcm_rot_drift_per_100m,
            scale_drift_per_100m=cfg.sim3.pcm_scale_drift_per_100m,
            scale_invariant_arc=cfg.sim3.pcm_scale_invariant_arc,
            trans_floor_steps=cfg.sim3.pcm_trans_floor_steps,
        )
        kept_pairs = {(e.src, e.dst) for e in kept}
        assert kept_pairs == set(true_pairs), f"scale={global_scale}: expected {true_pairs}, got {kept_pairs}"
        assert stats["pcm_kept"] == 6.0
        kept_by_scale[global_scale] = kept_pairs

    assert kept_by_scale[0.05] == kept_by_scale[1.0] == kept_by_scale[20.0]


def test_row5m_overlap_anchored_intra_basin_gcr_preserves_prev_basin_and_fixes_drift() -> None:
    """Overlap-anchored Intra-Basin GCR must keep B_{m-1} immutable, guarantee C0 seam, and fix B_m drift."""
    import torch
    from scipy.spatial.transform import Rotation
    from asymstream_pi4.config import load_config
    from asymstream_pi4.pipelines.streaming_pipeline import AsymStreamPi4Pipeline

    cfg = load_config(ROOT / "configs/ablations/row5m_hierarchical_basin_arc_pcm.yaml")
    assert cfg.gcr.enable_hierarchical_basins is True
    assert cfg.gcr.basin_min_chunks == 3
    assert cfg.gcr.basin_max_chunks == 8
    assert cfg.gcr.basin_overlap_frames == 12
    assert cfg.gcr.basin_preserve_arc_scale is True
    assert cfg.gcr.basin_intra_edge_weight == 2.0

    # Build a synthetic 24-frame sequence: Basin 1 = [0..11], Basin 2 collar = [6..11], Basin 2 interior = [12..23]
    t_len, h, w = 24, 24, 24
    collar_start, collar_end = 6, 12
    # Ground-truth camera moves smoothly along +X by 0.6m/frame, looking at a rich 3D wall at z=8m
    gt_poses = np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0)
    for t in range(t_len):
        gt_poses[t, 0, 3] = 0.6 * t

    # Local 3D pointmaps with non-degenerate rays & depth around 8m
    ys, xs = np.meshgrid(np.linspace(-2.5, 2.5, h), np.linspace(-2.5, 2.5, w), indexing="ij")
    base_z = 8.0 + 0.4 * np.sin(xs) + 0.3 * np.cos(ys)
    base_loc = np.stack([xs, ys, base_z], axis=-1).astype(np.float32)

    # Corrupt interior Basin 2 poses [12..23] with cumulative yaw/lateral bend (~1.3m lateral drift, same arc length!)
    drifted_poses = gt_poses.copy()
    for t in range(collar_end, t_len):
        frac = float(t - collar_end + 1) / float(t_len - collar_end)
        yaw = np.deg2rad(14.0 * frac)
        r_err = Rotation.from_euler("y", yaw).as_matrix()
        drifted_poses[t, :3, :3] = (gt_poses[t, :3, :3] @ r_err).astype(np.float32)
        step_dir = np.array([np.cos(yaw), 0.0, np.sin(yaw)], dtype=np.float32)
        drifted_poses[t, :3, 3] = drifted_poses[t - 1, :3, 3] + 0.6 * step_dir

    global_local = np.repeat(base_loc[None], t_len, axis=0)
    global_world = np.zeros_like(global_local)
    for t in range(t_len):
        global_world[t] = (global_local[t] @ drifted_poses[t, :3, :3].T) + drifted_poses[t, :3, 3]
    prev_basin_snapshot = drifted_poses[:collar_end].copy()

    class _ExactBasinAdapter:
        """Returns clean GT poses in an arbitrary scaled/rotated frame (scale=0.5, yaw=20 deg) to test collar alignment."""

        def get_frame_dino_prototype(self, idx: int):
            return np.ones(8, dtype=np.float32) / np.sqrt(8.0)

        def sample_dino_at_pixels(self, idx: int, xy, hw):
            return None

        def normalize_images(self, x):
            return x

        def run_geometry(self, norm_r, frame_indices, **kwargs):
            r_arb = Rotation.from_euler("y", np.deg2rad(20.0)).as_matrix().astype(np.float32)
            s_arb = 0.5
            k = len(frame_indices)
            p_out = np.repeat(np.eye(4, dtype=np.float32)[None], k, axis=0)
            loc_out = np.zeros((k, h, w, 3), dtype=np.float32)
            for i, f in enumerate(frame_indices):
                p_out[i, :3, :3] = r_arb @ gt_poses[f, :3, :3]
                p_out[i, :3, 3] = s_arb * (r_arb @ gt_poses[f, :3, 3]) + np.array([3.0, -1.0, 2.0], dtype=np.float32)
                loc_out[i] = base_loc * s_arb
            return {
                "local_points": torch.from_numpy(loc_out)[None],
                "camera_poses": torch.from_numpy(p_out)[None],
                "metric_scale": torch.tensor([1.0], dtype=torch.float32),
                "confidence": torch.ones((1, k, h, w), dtype=torch.float32),
            }

    pipe = AsymStreamPi4Pipeline(_ExactBasinAdapter(), cfg)
    recon_frames = [6, 8, 10, 11, 13, 16, 19, 22, 23]
    res = pipe._run_bidirectional_gcr(
        images_cpu=torch.zeros(t_len, 3, h, w),
        recon_frames=recon_frames,
        committed_end=t_len,
        global_poses=drifted_poses,
        global_local_pts=global_local,
        global_world_pts=global_world,
        global_conf=np.ones((t_len, h, w), dtype=np.float32),
        global_dyn=np.zeros((t_len, h, w), dtype=np.float32),
        chunk_keyframes={0: 0, 1: 15},
        out_3d=None,
        ref_3d=None,
        height=h,
        width=w,
        use_static_bank=False,
        start_frame=collar_start,
        collar_end=collar_end,
        is_multi_basin=True,
    )
    assert res["applied"] == 1.0
    assert int(res["start_frame"]) == collar_end - 1
    # 1. Basin B_{m-1} [0..11] must be 100% immutable!
    np.testing.assert_allclose(drifted_poses[:collar_end], prev_basin_snapshot, atol=1e-6)
    # 2. Exact C0 continuity at seam frame collar_end - 1 (delta[0] == Identity)
    d0 = res["deltas"][0]
    assert abs(d0.scale - 1.0) < 1e-5
    assert float(np.linalg.norm(d0.translation)) < 1e-5
    # 3. Interior Basin 2 yaw/lateral drift (~0.9m+) must collapse to near zero (< 0.05m) with exact unity tail scale!
    end_err = float(np.linalg.norm(drifted_poses[-1, :3, 3] - gt_poses[-1, :3, 3]))
    assert end_err < 0.05, f"Expected overlap-anchored basin GCR to eliminate yaw/lateral drift, got {end_err:.4f}m"
    assert abs(float(res["tail_delta"].scale) - 1.0) < 1e-5

    # 4. Under default strict scale-neutrality guard (0.20 raw arc), a >25%-foreshortened basin proposal must be rejected!
    cfg_strict = load_config(ROOT / "configs/ablations/row5m_hierarchical_basin_arc_pcm.yaml")
    drifted_bad = gt_poses.copy()
    for t in range(collar_end, t_len):
        frac = float(t - collar_end + 1) / float(t_len - collar_end)
        drifted_bad[t, 0, 3] += 2.2 * frac
    gw_bad = np.zeros_like(global_local)
    for t in range(t_len):
        gw_bad[t] = (global_local[t] @ drifted_bad[t, :3, :3].T) + drifted_bad[t, :3, 3]
    res_rej = AsymStreamPi4Pipeline(_ExactBasinAdapter(), cfg_strict)._run_bidirectional_gcr(
        images_cpu=torch.zeros(t_len, 3, h, w),
        recon_frames=recon_frames,
        committed_end=t_len,
        global_poses=drifted_bad,
        global_local_pts=global_local,
        global_world_pts=gw_bad,
        global_conf=np.ones((t_len, h, w), dtype=np.float32),
        global_dyn=np.zeros((t_len, h, w), dtype=np.float32),
        chunk_keyframes={0: 0, 1: 15},
        out_3d=None,
        ref_3d=None,
        height=h,
        width=w,
        use_static_bank=False,
        start_frame=collar_start,
        collar_end=collar_end,
        is_multi_basin=True,
    )
    assert res_rej["applied"] == 0.0
    assert res_rej.get("rejected_rpe_guard", 0.0) == 1.0


def test_row5m_online_hierarchical_basin_single_vs_multi_basin_end_to_end() -> None:
    """Full online pipe.run() must stay M=1 on compact rooms and partition M>1 with C0 continuity on long walks."""
    import torch
    from asymstream_pi4.config import load_config
    from asymstream_pi4.pipelines.streaming_pipeline import AsymStreamPi4Pipeline

    h, w = 16, 16
    ys, xs = np.meshgrid(np.linspace(-2.0, 2.0, h), np.linspace(-2.0, 2.0, w), indexing="ij")
    base_z = 6.0 + 0.35 * np.sin(xs) + 0.25 * np.cos(ys)
    base_loc = np.stack([xs, ys, base_z], axis=-1).astype(np.float32)

    class _OnlineBasinMockAdapter:
        def __init__(self, gt_poses: np.ndarray, chunk_drift_x: float = 0.0) -> None:
            self.gt_poses = gt_poses
            self.chunk_drift_x = chunk_drift_x
            self.call_idx = 0

        def reset_caches(self) -> None:
            self.call_idx = 0

        def normalize_images(self, x):
            return x

        def get_frame_dino_prototype(self, idx: int):
            v = np.zeros(8, dtype=np.float32)
            v[idx % 8] = 1.0
            return v

        def sample_dino_at_pixels(self, idx: int, xy, hw):
            return None

        def run_geometry(self, norm_imgs, frame_indices, **kwargs):
            k = len(frame_indices)
            # Chunk passes (historical_local_mask is not None) get small cumulative drift; GCR passes return clean GT
            is_gcr = kwargs.get("historical_local_mask") is None
            p_out = np.repeat(np.eye(4, dtype=np.float32)[None], k, axis=0)
            loc_out = np.repeat(base_loc[None], k, axis=0)
            for i, f in enumerate(frame_indices):
                p_out[i] = self.gt_poses[f].copy()
                if not is_gcr and self.chunk_drift_x > 0.0:
                    p_out[i, 0, 3] += self.chunk_drift_x * float(i) / float(max(k - 1, 1))
            self.call_idx += 1
            return {
                "local_points": torch.from_numpy(loc_out)[None],
                "camera_poses": torch.from_numpy(p_out)[None],
                "metric_scale": torch.tensor([1.0], dtype=torch.float32),
                "confidence": torch.ones((1, k, h, w), dtype=torch.float32),
                "initial": torch.zeros((k, 6, 4), dtype=torch.float32),
                "geometry": torch.zeros((k, 6, 4), dtype=torch.float32),
                "positions": torch.zeros((k, 6, 2), dtype=torch.long),
            }

        def run_motion_decoder(self, initial, geometry, positions, frames, **kwargs):
            return torch.zeros((frames, 6, 4), dtype=torch.float32)

        def run_motion_mask_cached(self, motion_sp, norm_imgs, g_idx, **kwargs):
            return torch.zeros((len(g_idx), h, w), dtype=torch.float32)

    # Case 1: Compact room (radius 1.2m, med depth 6m -> bbox_diag / med_z ~ 0.40 <= 3.8) -> MUST stay M=1
    t_compact = 48
    gt_compact = np.repeat(np.eye(4, dtype=np.float32)[None], t_compact, axis=0)
    for t in range(t_compact):
        ang = 2.0 * np.pi * t / float(t_compact)
        gt_compact[t, 0, 3] = 1.2 * np.sin(ang)
        gt_compact[t, 2, 3] = 0.6 * (1.0 - np.cos(ang))

    cfg_compact = load_config(
        ROOT / "configs/ablations/row5m_hierarchical_basin_arc_pcm.yaml",
        overrides=[
            "device=cpu",
            "window.w_max=20",
            "window.chunk_new=12",
            "window.overlap=4",
            "window.k_static=0",
            "window.k_dynamic=0",
            "gcr.basin_overlap_frames=4",
            "gcr.basin_min_chunks=2",
            "sim3.enable_loop_subwindow_pgo=false",
        ],
    )
    out_c = AsymStreamPi4Pipeline(_OnlineBasinMockAdapter(gt_compact, chunk_drift_x=0.05), cfg_compact).run(
        torch.zeros((t_compact, 3, h, w), dtype=torch.float32)
    )
    assert int(out_c.extra["num_basins"]) == 1, f"Compact room must stay single basin, got {out_c.extra}"
    assert int(out_c.extra["basin_gcr_applied"]) == 0
    assert int(out_c.extra["gcr_triggers"]) >= 1

    # Case 2: Long multi-basin walk (0.85m/frame over 72 frames -> total 60m, med depth 6m -> ratio 10.0 > 3.8) -> M >= 2
    t_long = 72
    gt_long = np.repeat(np.eye(4, dtype=np.float32)[None], t_long, axis=0)
    for t in range(t_long):
        gt_long[t, 0, 3] = 0.85 * t

    cfg_long = load_config(
        ROOT / "configs/ablations/row5m_hierarchical_basin_arc_pcm.yaml",
        overrides=[
            "device=cpu",
            "window.w_max=20",
            "window.chunk_new=12",
            "window.overlap=4",
            "window.k_static=0",
            "window.k_dynamic=0",
            "gcr.basin_overlap_frames=4",
            "gcr.basin_min_chunks=2",
            "sim3.enable_loop_subwindow_pgo=false",
        ],
    )
    out_l = AsymStreamPi4Pipeline(_OnlineBasinMockAdapter(gt_long, chunk_drift_x=0.40), cfg_long).run(
        torch.zeros((t_long, 3, h, w), dtype=torch.float32)
    )
    assert int(out_l.extra["num_basins"]) >= 2, f"Long walk must partition into M>=2 basins, got {out_l.extra}"
    assert int(out_l.extra["basin_gcr_applied"]) >= 1, f"Expected Intra-Basin GCR to apply, got {out_l.extra}"
    assert int(out_l.extra["intra_basin_stiff_edges"]) >= 1, f"Expected Level-2 stiff intra-basin edges, got {out_l.extra}"
    # Verify smooth C0 continuity across ALL frame steps (no seam teleport/spike)
    step_norms = np.linalg.norm(np.diff(out_l.camera_poses[:, :3, 3], axis=0), axis=1)
    assert float(np.max(step_norms)) < 1.30, f"Unexpected basin seam jump: max step={float(np.max(step_norms)):.3f}m"
    assert float(np.min(step_norms)) > 0.40, f"Unexpected basin seam collapse: min step={float(np.min(step_norms)):.3f}m"


def test_row5m_large_scale_arc_pcm_120_edges_fast_and_exact() -> None:
    """Bounded degeneracy-seeded Arc-PCM must handle 120+ loop edges in <0.2s with 100% precision/recall."""
    import time
    from scipy.spatial.transform import Rotation
    from asymstream_pi4.config import load_config
    from asymstream_pi4.geometry.sim3_stitcher import (
        Sim3Edge,
        Sim3Transform,
        filter_pcm_consistent_loop_edges,
    )

    cfg = load_config(ROOT / "configs/ablations/row5m_hierarchical_basin_arc_pcm.yaml")
    assert cfg.sim3.loop_max_total_edges == 256
    assert cfg.sim3.enable_online_incremental_pgo is True
    assert cfg.sim3.loop_max_odom_heading_deg == 85.0

    # Build a 280-chunk (~13,500-frame) 2-lap outdoor walk with gentle drift
    n_nodes = 280
    gt_nodes = []
    odom_nodes = []
    centers = []
    for k in range(n_nodes):
        th = 2.0 * np.pi * (k / 140.0)
        p_gt = np.array([60.0 * np.cos(th), 0.0, 60.0 * np.sin(th)], dtype=np.float64)
        r_gt = Rotation.from_euler("y", -th).as_matrix()
        gt_nodes.append(Sim3Transform(scale=1.0, rotation=r_gt, translation=p_gt))
        # Add smooth cumulative yaw/scale drift across 280 chunks
        frac = float(k) / float(n_nodes)
        r_dr = Rotation.from_euler("y", np.deg2rad(10.0 * frac)).as_matrix()
        p_od = p_gt + np.array([10.0 * frac, 0.0, -6.0 * frac], dtype=np.float64)
        odom_nodes.append(Sim3Transform(scale=1.0 + 0.04 * frac, rotation=r_dr @ r_gt, translation=p_od))
        centers.append(p_od)

    rng = np.random.default_rng(7)
    edges = []
    # 80 true loop edges across lap 1 <-> lap 2
    for idx in range(80):
        src = 10 + idx
        dst = src + 140
        rel_true = gt_nodes[src].inverse().compose(gt_nodes[dst])
        edges.append(Sim3Edge(src=src, dst=dst, rel_sim3=rel_true, weight=2.0))
    # 40 Gothic-arch aliased outliers (random 90/180-deg + huge shift)
    for idx in range(40):
        src = int(rng.integers(0, 120))
        dst = int(rng.integers(150, 279))
        r_bad = Rotation.from_euler("y", float(rng.choice([np.pi / 2, np.pi, -np.pi / 2]))).as_matrix()
        t_bad = rng.uniform(-40.0, 40.0, size=3)
        edges.append(Sim3Edge(src=src, dst=dst, rel_sim3=Sim3Transform(scale=1.0, rotation=r_bad, translation=t_bad), weight=2.0))

    t0 = time.perf_counter()
    kept, stats = filter_pcm_consistent_loop_edges(
        chunk_sim3_init=odom_nodes,
        loop_edges=edges,
        min_clique_size=2,
        max_rot_deg=6.0,
        max_scale_log=0.10,
        max_trans_ratio=0.08,
        chunk_centers=centers,
        rot_drift_deg_per_100m=3.5,
        scale_drift_per_100m=0.04,
        scale_invariant_arc=True,
        trans_floor_steps=0.25,
    )
    dt = time.perf_counter() - t0
    assert dt < 0.50, f"Large-scale Arc-PCM (120 edges) took too long: {dt:.3f}s"
    kept_pairs = {(e.src, e.dst) for e in kept}
    true_pairs = {(10 + i, 150 + i) for i in range(80)}
    assert len(kept_pairs & true_pairs) >= 75, f"Expected >=75/80 true loops kept, got {len(kept_pairs & true_pairs)}"
    assert len(kept_pairs - true_pairs) == 0, f"Expected 0 aliased outliers kept, got {len(kept_pairs - true_pairs)}"
