"""Unit tests for generalizable Track 1 backend upgrades and Track 2 NeuralLoopFactorNet."""

from __future__ import annotations

import numpy as np
import torch

from asymstream_pi4.config import load_config
from asymstream_pi4.geometry.sim3_stitcher import (
    Sim3Edge,
    Sim3PoseGraphOptimizer,
    Sim3Transform,
    check_pgo_solution_safety,
    filter_pcm_consistent_loop_edges,
)
from asymstream_pi4.models.neural_factor_net import (
    LOOP_GLOBAL_DIM,
    LOOP_SPATIAL_CHANNELS,
    LOOP_SPATIAL_HW,
    ODOM_FEAT_DIM,
    NeuralLoopFactorNet,
    load_neural_factor_net_strict,
)
from asymstream_pi4.pipelines.streaming_pipeline import AsymStreamPi4Pipeline


def _rot_z(deg: float) -> np.ndarray:
    rad = np.radians(deg)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _build_loop_traj(n_nodes: int = 24, total_drift_deg: float = 60.0):
    """Circular GT loop + linearly drifting open-loop odometry trajectory."""
    gt_nodes = []
    init_nodes = []
    angles = np.linspace(0.0, 2.0 * np.pi * (n_nodes - 1) / n_nodes, n_nodes)
    for k in range(n_nodes):
        r_gt = _rot_z(np.degrees(angles[k]))
        t_gt = np.array([10.0 * np.cos(angles[k]), 10.0 * np.sin(angles[k]), 0.0], dtype=np.float64)
        gt_nodes.append(Sim3Transform(scale=1.0, rotation=r_gt, translation=t_gt))

        drift_k = total_drift_deg * (k / max(1, n_nodes - 1))
        r_drift = _rot_z(drift_k)
        s_drift = 1.0 + 0.15 * (k / max(1, n_nodes - 1))
        t_drifted = s_drift * (r_drift @ t_gt)
        init_nodes.append(
            Sim3Transform(scale=s_drift, rotation=r_drift @ r_gt, translation=t_drifted)
        )
    seq_edges = [
        Sim3Edge(
            src=k,
            dst=k + 1,
            rel_sim3=init_nodes[k].inverse().compose(init_nodes[k + 1]),
            weight=1.0,
            is_loop=False,
        )
        for k in range(n_nodes - 1)
    ]
    return gt_nodes, init_nodes, seq_edges


def test_legacy_row5m_config_defaults_unchanged():
    cfg5m = load_config("configs/ablations/row5m_hierarchical_basin_arc_pcm.yaml")
    assert cfg5m.sim3.loop_enable_patch_reproj_verify is False
    assert cfg5m.sim3.pcm_span_weighted is False
    assert cfg5m.sim3.enable_cascaded_pcm_pgo is False
    assert cfg5m.sim3.pose_graph_robust_kernel == "huber"
    assert cfg5m.sim3.pgo_seq_distortion_guard is False
    assert cfg5m.sim3.neural_factor_enabled is False

    cfg5n = load_config("configs/ablations/row5n_patch_gnc_pgo.yaml")
    assert cfg5n.sim3.loop_enable_patch_reproj_verify is True
    assert cfg5n.sim3.pcm_span_weighted is True
    assert cfg5n.sim3.enable_cascaded_pcm_pgo is True
    assert cfg5n.sim3.pose_graph_robust_kernel == "gnc_tls"
    assert cfg5n.sim3.pgo_seq_distortion_guard is True


def test_gnc_tls_optimizer_recovers_60deg_drift_with_40pct_outliers():
    gt_nodes, init_nodes, seq_edges = _build_loop_traj(n_nodes=24, total_drift_deg=60.0)
    # 6 true outer-loop closures across the ends
    true_loops = []
    for src, dst in [(0, 23), (1, 22), (2, 21), (0, 22), (1, 23), (3, 20)]:
        true_loops.append(
            Sim3Edge(
                src=src,
                dst=dst,
                rel_sim3=gt_nodes[src].inverse().compose(gt_nodes[dst]),
                weight=3.0,
                is_loop=True,
            )
        )
    # 4 severely corrupted aliased outliers (40% outliers)
    rng = np.random.default_rng(7)
    outlier_loops = []
    for src, dst in [(4, 15), (5, 16), (6, 17), (7, 18)]:
        bad_rel = Sim3Transform(
            scale=float(rng.uniform(0.6, 1.5)),
            rotation=_rot_z(float(rng.uniform(80.0, 170.0))),
            translation=rng.normal(0.0, 18.0, size=3),
        )
        outlier_loops.append(Sim3Edge(src=src, dst=dst, rel_sim3=bad_rel, weight=3.0, is_loop=True))

    opt_clean = Sim3PoseGraphOptimizer(
        max_iters=20,
        huber_delta=0.05,
        normalize_translation=True,
        robust_kernel="huber",
    )
    solved_clean, _ = opt_clean.optimize(init_nodes, seq_edges + true_loops)
    err_clean = float(
        np.mean([np.linalg.norm(solved_clean[k].translation - gt_nodes[k].translation) for k in range(24)])
    )

    opt = Sim3PoseGraphOptimizer(
        max_iters=20,
        huber_delta=0.05,
        normalize_translation=True,
        robust_kernel="gnc_tls",
        gnc_cbar=0.25,
        gnc_stages=6,
    )
    solved, stats = opt.optimize(init_nodes, seq_edges + true_loops + outlier_loops)
    assert stats["final_cost"] < stats["init_cost"]

    err_init = float(
        np.mean([np.linalg.norm(init_nodes[k].translation - gt_nodes[k].translation) for k in range(24)])
    )
    err_solved = float(
        np.mean([np.linalg.norm(solved[k].translation - gt_nodes[k].translation) for k in range(24)])
    )
    assert err_solved < 0.60 * err_init
    assert err_solved <= 1.25 * max(err_clean, 1e-6)
    assert stats["gnc_inlier_loops"] <= 6.0  # Rejects all 4 severe outliers


def test_span_weighted_pcm_prefers_long_span_over_redundant_short_loops():
    gt_nodes, init_nodes, _ = _build_loop_traj(n_nodes=40, total_drift_deg=15.0)
    # Clique A: 4 short-span loops mutually inconsistent with Clique B
    short_loops = [
        Sim3Edge(src=s, dst=s + 4, rel_sim3=gt_nodes[s].inverse().compose(gt_nodes[s + 4]), quality=0.8)
        for s in (10, 11, 12, 13)
    ]
    # Clique B: 3 long-span outer loops (spanning ~30 chunks) shifted by small gauge offset so incompatible with short_loops
    bias = Sim3Transform(scale=1.0, rotation=_rot_z(18.0), translation=np.array([4.0, 0.0, 0.0]))
    long_loops = [
        Sim3Edge(
            src=s,
            dst=d,
            rel_sim3=gt_nodes[s].inverse().compose(gt_nodes[d]).compose(bias),
            quality=0.9,
        )
        for s, d in [(0, 38), (1, 37), (2, 36)]
    ]
    all_loops = short_loops + long_loops

    kept_unw, _ = filter_pcm_consistent_loop_edges(
        init_nodes, all_loops, min_clique_size=2, max_rot_deg=8.0, max_trans_ratio=0.1, span_weighted=False
    )
    assert len(kept_unw) == 4  # Unweighted picks larger cardinality short cluster

    kept_sw, st_sw = filter_pcm_consistent_loop_edges(
        init_nodes,
        all_loops,
        min_clique_size=2,
        max_rot_deg=8.0,
        max_trans_ratio=0.1,
        span_weighted=True,
        span_weight_beta=1.0,
    )
    assert len(kept_sw) == 3
    assert st_sw["max_span_kept"] >= 34


def test_pgo_safety_guard_length_scaled_and_local_distortion():
    gt_nodes, init_nodes, _ = _build_loop_traj(n_nodes=250, total_drift_deg=55.0)
    # Smooth global 55-deg correction across 250 chunks has <0.25 deg distortion per sequential edge
    safe, reason, st = check_pgo_solution_safety(
        init_nodes, gt_nodes, max_seq_rot_deg=6.0, max_seq_log_scale=0.12, use_length_scaled_caps=True
    )
    assert safe is True, f"Expected safe=True, got {reason} with {st}"
    assert st["max_pgo_rot_deg"] > 45.0
    assert st["max_seq_rot_deg"] < 2.0

    # Inject a single-edge 15-degree kink -> must be rejected by local distortion guard
    kinked = list(gt_nodes)
    kinked[100] = Sim3Transform(
        scale=gt_nodes[100].scale,
        rotation=_rot_z(15.0) @ gt_nodes[100].rotation,
        translation=gt_nodes[100].translation,
    )
    safe_k, reason_k, _ = check_pgo_solution_safety(
        init_nodes, kinked, max_seq_rot_deg=6.0, max_seq_log_scale=0.12, use_length_scaled_caps=True
    )
    assert safe_k is False
    assert reason_k == "seq_rot_distortion"


def test_patch_reproj_features_distinguish_true_vs_repetitive_alias():
    h, w = 64, 64  # 4x4 patch grid -> 16 patches
    hp, wp = h // 16, w // 16
    n_p = hp * wp
    # Make unique orthonormal-ish spatial texture per patch
    torch.manual_seed(0)
    tok_unique_a = torch.nn.functional.normalize(torch.randn(n_p, 64), dim=-1)
    # Repetitive identical patches everywhere (Gothic arch lookalike): low Lowe margin!
    proto = torch.nn.functional.normalize(torch.randn(1, 64), dim=-1)
    tok_rep = (proto.expand(n_p, 64) + 0.01 * torch.randn(n_p, 64))
    tok_rep = torch.nn.functional.normalize(tok_rep, dim=-1)

    # Identical planar frustum geometry looking at z = 5.0
    xs = np.linspace(-1.5, 1.5, w)
    ys = np.linspace(-1.5, 1.5, h)
    xx, yy = np.meshgrid(xs, ys)
    loc_pts = np.stack((xx, yy, np.full((h, w), 5.0)), axis=-1).astype(np.float32)
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 4, axis=0)
    loc_batch = np.repeat(loc_pts[None], 4, axis=0)
    conf = np.ones((4, h, w), dtype=np.float32)
    dyn = np.zeros((10, h, w), dtype=np.float32)
    fa, fb = [0, 1], [5, 6]
    id_sim = Sim3Transform.identity()

    # 1) Unique matching loop
    sp_u, gl_u, st_u = AsymStreamPi4Pipeline.compute_loop_patch_geo_features(
        loop_poses_scaled=poses,
        loop_local_scaled=loc_batch,
        loop_conf=conf,
        fa=fa,
        fb=fb,
        global_dyn=dyn,
        get_dino_tokens_fn=lambda _f: tok_unique_a,
        sim3_a=id_sim,
        sim3_b=id_sim,
        stats_a={"static_ratio": 1.0, "rel_median_residual": 0.01},
        stats_b={"static_ratio": 1.0, "rel_median_residual": 0.01},
        proto_max_cos=0.95,
        proto_mean_cos=0.95,
        image_hw=(h, w),
        odom_heading_deg=5.0,
        chunk_gap=10,
        rel_path_shift=0.05,
        corr_rot_deg=2.0,
    )
    # 2) Repetitive-texture lookalike (high raw cosine, zero Lowe distinctiveness margin)
    sp_r, gl_r, st_r = AsymStreamPi4Pipeline.compute_loop_patch_geo_features(
        loop_poses_scaled=poses,
        loop_local_scaled=loc_batch,
        loop_conf=conf,
        fa=fa,
        fb=fb,
        global_dyn=dyn,
        get_dino_tokens_fn=lambda _f: tok_rep,
        sim3_a=id_sim,
        sim3_b=id_sim,
        stats_a={"static_ratio": 1.0, "rel_median_residual": 0.01},
        stats_b={"static_ratio": 1.0, "rel_median_residual": 0.01},
        proto_max_cos=0.99,
        proto_mean_cos=0.99,
        image_hw=(h, w),
        odom_heading_deg=5.0,
        chunk_gap=10,
        rel_path_shift=0.05,
        corr_rot_deg=2.0,
    )
    assert sp_u.shape == (LOOP_SPATIAL_CHANNELS, LOOP_SPATIAL_HW[0], LOOP_SPATIAL_HW[1])
    assert gl_u.shape == (LOOP_GLOBAL_DIM,)
    assert np.isfinite(sp_u).all() and np.isfinite(gl_u).all()
    assert st_u["reproj_cos_med"] > 0.90
    assert st_u["lowe_margin_med"] > 0.30
    assert st_r["lowe_margin_med"] < 0.05


def test_neural_factor_net_step0_identity_and_roundtrip(tmp_path):
    net = NeuralLoopFactorNet().eval()
    sp = np.random.randn(LOOP_SPATIAL_CHANNELS, *LOOP_SPATIAL_HW).astype(np.float32)
    gl = np.random.randn(LOOP_GLOBAL_DIM).astype(np.float32)
    od = np.random.randn(ODOM_FEAT_DIM).astype(np.float32)

    p, info_loop = net.score_loop(sp, gl, clamp=1.2)
    info_odom = net.score_odom(od, clamp=1.0)
    assert 0.0 <= p <= 1.0
    assert info_loop.shape == (7,) and np.allclose(info_loop, np.ones(7), atol=1e-5)
    assert info_odom.shape == (7,) and np.allclose(info_odom, np.ones(7), atol=1e-5)

    # Verify gradient flow
    net.train()
    sp_t = torch.randn(4, LOOP_SPATIAL_CHANNELS, *LOOP_SPATIAL_HW)
    gl_t = torch.randn(4, LOOP_GLOBAL_DIM)
    od_t = torch.randn(4, ODOM_FEAT_DIM)
    logit, d_prec_l = net.forward_loop(sp_t, gl_t)
    d_prec_o = net.forward_odom(od_t)
    loss = logit.pow(2).mean() + d_prec_l.pow(2).mean() + d_prec_o.pow(2).mean()
    loss.backward()

    ckpt_p = tmp_path / "factor.pt"
    torch.save(
        {
            "model": net.state_dict(),
            "net_cfg": {
                "spatial_channels": LOOP_SPATIAL_CHANNELS,
                "global_dim": LOOP_GLOBAL_DIM,
                "odom_dim": ODOM_FEAT_DIM,
            },
        },
        ckpt_p,
    )
    loaded = load_neural_factor_net_strict(str(ckpt_p), device="cpu")
    p2, il2 = loaded.score_loop(sp, gl, clamp=1.2)
    assert abs(p - p2) < 1e-6
    assert np.allclose(info_loop, il2, atol=1e-6)


def test_pgo_safety_guard_span_adaptive_log_scale():
    n_nodes = 240
    gt_nodes, init_nodes, _ = _build_loop_traj(n_nodes=n_nodes, total_drift_deg=20.0)
    # Smooth global log-scale correction reaching ~1.18 over 240 chunks (<0.01 per sequential edge)
    scaled_init = [
        Sim3Transform(
            scale=float(np.exp(-1.18 * (k / float(n_nodes - 1)))),
            rotation=init_nodes[k].rotation,
            translation=init_nodes[k].translation,
        )
        for k in range(n_nodes)
    ]
    safe, reason, st = check_pgo_solution_safety(
        scaled_init, gt_nodes, max_seq_rot_deg=3.0, max_seq_log_scale=0.12, use_length_scaled_caps=True
    )
    assert safe is True, f"Expected safe=True, got {reason} with {st}"
    assert st["max_pgo_log_scale"] > 1.15
    assert st["max_seq_log_scale"] < 0.02

    # Inject a single-edge scale jump (>0.12 log scale) -> must be rejected
    bad_scaled = list(gt_nodes)
    bad_scaled[120] = Sim3Transform(
        scale=float(gt_nodes[120].scale * np.exp(0.25)),
        rotation=gt_nodes[120].rotation,
        translation=gt_nodes[120].translation,
    )
    safe_b, reason_b, _ = check_pgo_solution_safety(
        scaled_init, bad_scaled, max_seq_rot_deg=3.0, max_seq_log_scale=0.12, use_length_scaled_caps=True
    )
    assert safe_b is False
    assert reason_b == "seq_scale_distortion"


def test_soft_fusion_retains_analytical_loops_and_bounds_covariances():
    cfg = load_config("configs/ablations/row9b_soft_neural_factor_pgo.yaml")
    # Force an extreme negative bias so a hard gate would reject (p_loop << 0.5),
    # verifying soft fusion with prob_thresh=0.0 still keeps analytical passes.
    net = NeuralLoopFactorNet().eval()
    with torch.no_grad():
        net.loop_net.loop_head.bias.fill_(-4.0)
        net.loop_net.prec_head[-1].bias.fill_(5.0)
        net.odom_net.head[-1].bias.fill_(5.0)

    pipe = AsymStreamPi4Pipeline.__new__(AsymStreamPi4Pipeline)
    pipe.cfg = cfg
    pipe.neural_factor_net = net

    sp = np.zeros((LOOP_SPATIAL_CHANNELS, *LOOP_SPATIAL_HW), dtype=np.float32)
    gl = np.zeros((LOOP_GLOBAL_DIM,), dtype=np.float32)
    p_stats_good = {
        "reproj_cos_med": 0.72,
        "reproj_cos_p75": 0.80,
        "mnn_geo_inlier_frac": 0.22,
        "lowe_margin_med": 0.08,
        "lowe_margin_p75": 0.12,
        "spatial_spread": 0.40,
    }
    rej: dict[str, int] = {}
    out = pipe.evaluate_analytical_and_soft_neural_loop(
        p_stats=p_stats_good,
        sp_grid=sp,
        gl_vec=gl,
        is_wide_heading=False,
        best_corr_rot_deg=5.0,
        rel_path_shift=0.02,
        scale_log_diff=0.05,
        base_max_log_s=0.35,
        reject_stats=rej,
    )
    assert out is not None and rej.get("neural", 0) == 0 and rej.get("patch_geo", 0) == 0
    edge_weight, edge_quality, info7 = out
    assert edge_weight > 0.0
    # Blended quality with p_loop ~= sigmoid(-4.0) < 0.02 must lie strictly below pure q_geo
    assert 0.10 <= edge_quality < 0.55
    assert info7 is not None and info7.shape == (7,)
    cap_loop = float(np.exp(cfg.sim3.neural_factor_weight_clamp))
    assert np.allclose(info7, np.full(7, cap_loop), atol=1e-4)

    # Analytical failure must still reject cleanly even under soft fusion
    p_stats_bad = dict(p_stats_good, reproj_cos_med=0.10)
    out_bad = pipe.evaluate_analytical_and_soft_neural_loop(
        p_stats=p_stats_bad,
        sp_grid=sp,
        gl_vec=gl,
        is_wide_heading=False,
        best_corr_rot_deg=5.0,
        rel_path_shift=0.02,
        scale_log_diff=0.05,
        base_max_log_s=0.35,
        reject_stats=rej,
    )
    assert out_bad is None and rej["patch_geo"] == 1

    # Verify odom_clamp bounds score_odom separately from loop weight_clamp
    assert cfg.sim3.neural_factor_odom_clamp < cfg.sim3.neural_factor_weight_clamp
    od_feat = np.zeros((ODOM_FEAT_DIM,), dtype=np.float32)
    odom_info = net.score_odom(od_feat, clamp=cfg.sim3.neural_factor_odom_clamp)
    cap_odom = float(np.exp(cfg.sim3.neural_factor_odom_clamp))
    assert np.allclose(odom_info, np.full(7, cap_odom), atol=1e-4)


def test_long_horizon_drift_aug_only_perturbs_drift_columns():
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from train_neural_factor_net import apply_long_horizon_drift_aug

    torch.manual_seed(0)
    gl = torch.full((32, LOOP_GLOBAL_DIM), 0.15, dtype=torch.float32)
    gl_aug = apply_long_horizon_drift_aug(gl, prob=1.0)
    assert gl_aug.shape == gl.shape
    assert torch.allclose(gl_aug[:, :18], gl[:, :18])
    assert torch.allclose(gl_aug[:, 23:], gl[:, 23:])
    assert (gl_aug[:, 18] >= 0.15).all() and (gl_aug[:, 18] <= 2.0).all()
    assert (gl_aug[:, 19] >= 0.15).all() and (gl_aug[:, 19] <= 1.0).all()
    assert (gl_aug[:, 20] >= 0.15).all() and (gl_aug[:, 20] <= 2.0).all()
    assert (gl_aug[:, 21] >= 0.0).all() and (gl_aug[:, 21] <= 1.0).all()
    assert (gl_aug[:, 22] >= 0.35).all() and (gl_aug[:, 22] <= 1.0).all()
    # At least one drift column strictly changed across batch
    assert not torch.allclose(gl_aug[:, 18:23], gl[:, 18:23])


def test_extract_mugen_mega_preset_disjoint_domains():
    """Verify mega preset exposes 9 train / 5 val domains with zero split or slice overlap."""
    from pathlib import Path
    from scripts.extract_mugen_factor_cache import _is_unordered_domain, build_domain_specs

    mroot = Path("/data7/mugen")
    tr_def, va_def = build_domain_specs("default", mroot, None, None)
    assert len(tr_def) == 4 and len(va_def) == 3

    tr_mega, va_mega = build_domain_specs("mega", mroot, None, None)
    assert len(tr_mega) == 9 and len(va_mega) == 5

    tr_map = {row[0]: row for row in tr_mega}
    va_map = {row[0]: row for row in va_mega}
    for base in ("megadepth", "dl3dv", "mapillary"):
        t_row = tr_map[base]
        v_row = va_map[f"{base}_val"]
        assert t_row[1] == v_row[1] and t_row[2] == v_row[2] == "train"
        assert t_row[3][1] <= v_row[3][0]

    for base in ("scannetpp", "waymo"):
        assert tr_map[base][2] == "train"
        assert va_map[f"{base}_val"][2] == "test"

    for name in ("megadepth", "blended_mvg", "mapillary"):
        assert _is_unordered_domain(name) is True
    for name in ("dl3dv", "scannet", "waymo", "vkitti", "wildrgbd"):
        assert _is_unordered_domain(name) is False


def test_row9c_mega_config_loads_soft_fusion_defaults():
    """Verify Row 9c inherits Track 2 v2 soft-fusion invariants and points to v3 Mega weights."""
    from pathlib import Path
    from asymstream_pi4.config import load_config

    cfg_path = Path(__file__).resolve().parents[1] / "configs/ablations/row9c_mega_neural_factor_pgo.yaml"
    cfg = load_config(cfg_path)
    assert cfg.name == "row9c_mega_neural_factor_pgo"
    assert cfg.sim3.neural_factor_enabled is True
    assert cfg.sim3.neural_factor_soft_fusion is True
    assert cfg.sim3.neural_factor_prob_thresh == 0.0
    assert cfg.sim3.neural_factor_use_odom_cov is False
    assert cfg.sim3.neural_factor_weight_clamp == 0.5
    assert cfg.sim3.neural_factor_checkpoint.endswith("track2_factor_net_v3_mega/best_ema_factor.pt")
