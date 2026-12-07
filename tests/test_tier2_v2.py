"""Unit tests for Phase 3: Scale-Invariant Bidirectional Tier-2 v2 Refiner."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from asymstream_pi4.config import SSMRefinerConfig, load_config
from asymstream_pi4.models.ssm_refiner import (
    CrossChunkDualStateSSMRefiner,
    Tier2RefinerLoss,
    build_scale_invariant_tier2_features,
)
from scripts.cache_tier2_v2_multidomain import align_gt_tracks_sim3_to_raw


def _make_synthetic_scene(n_q: int = 12, t_len: int = 40, scale: float = 1.0, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    h, w = 32, 48
    poses = torch.eye(4).unsqueeze(0).repeat(t_len, 1, 1)
    poses[:, 0, 3] = torch.linspace(0.0, 0.5 * scale, t_len)
    # Construct valid pinhole local points [T, H, W, 3] with z = 2.0 * scale
    ys = torch.linspace(-0.5, 0.5, h)
    xs = torch.linspace(-0.75, 0.75, w)
    vv, uu = torch.meshgrid(ys, xs, indexing="ij")
    z = torch.full((t_len, h, w), 2.0 * scale)
    local_pts = torch.stack((uu[None] * z, vv[None] * z, z), dim=-1)

    t2d = torch.rand((n_q, t_len, 2), generator=g) * torch.tensor([w - 1.0, h - 1.0])
    base_p = torch.randn((n_q, 1, 3), generator=g) * 0.4 * scale + torch.tensor([0.0, 0.0, 2.0 * scale])
    vel = torch.randn((n_q, t_len, 3), generator=g) * 0.02 * scale
    t3d = base_p + torch.cumsum(vel, dim=1)
    ref3d = t3d + torch.randn((n_q, t_len, 3), generator=g) * 0.05 * scale

    mot_conf = torch.rand((n_q, t_len), generator=g).clamp(0.1, 0.99)
    geo_conf = torch.rand((t_len, h, w), generator=g).clamp(0.2, 0.99)
    vis_prior = torch.rand((n_q, t_len), generator=g).clamp(0.05, 0.98)
    seam = torch.zeros(t_len)
    seam[16::16] = 1.0
    dino_o = torch.rand((n_q, t_len), generator=g).clamp(0.2, 0.99)
    dino_r = torch.rand((n_q, t_len), generator=g).clamp(0.2, 0.99)
    q_frames = torch.zeros(n_q, dtype=torch.long)
    return t2d, t3d, ref3d, poses, local_pts, mot_conf, geo_conf, vis_prior, seam, dino_o, dino_r, q_frames


def test_tier2_v2_features_strict_scale_invariance_100x():
    s1 = _make_synthetic_scene(scale=1.0, seed=7)
    s100 = _make_synthetic_scene(scale=100.0, seed=7)

    f1 = build_scale_invariant_tier2_features(
        tracks_2d=s1[0], tracks_3d=s1[1], camera_poses=s1[3], local_points=s1[4],
        mot_conf=s1[5], geo_conf_map=s1[6], vis_prior=s1[7], seam_flags=s1[8],
        query_frames=s1[11], refresh_tracks_3d=s1[2], dino_cos_origin=s1[9], dino_cos_refresh=s1[10],
    )
    f100 = build_scale_invariant_tier2_features(
        tracks_2d=s100[0], tracks_3d=s100[1], camera_poses=s100[3], local_points=s100[4],
        mot_conf=s100[5], geo_conf_map=s100[6], vis_prior=s100[7], seam_flags=s100[8],
        query_frames=s100[11], refresh_tracks_3d=s100[2], dino_cos_origin=s100[9], dino_cos_refresh=s100[10],
    )
    assert f1.shape == (12, 40, 16)
    max_diff = float((f1 - f100).abs().max().item())
    assert max_diff < 1e-4, f"16-dim features not scale-invariant under 100x scaling: max_diff={max_diff}"


def test_tier2_v2_zero_init_identity_equivariance_and_gradients():
    cfg = SSMRefinerConfig(
        enabled=True,
        hidden_dim=64,
        num_layers=2,
        state_dim=16,
        dropout=0.0,
        use_mamba_if_available=False,
        use_spatial_n2n=True,
        n2n_k_neighbors=4,
        num_virtual_tracks=8,
        causal=False,
        use_propagated_zbuf=True,
        scale_invariant_v2=True,
        bidirectional=True,
    )
    model = CrossChunkDualStateSSMRefiner(cfg).eval()
    s1 = _make_synthetic_scene(scale=1.0, seed=11)
    f1 = build_scale_invariant_tier2_features(
        tracks_2d=s1[0], tracks_3d=s1[1], camera_poses=s1[3], local_points=s1[4],
        mot_conf=s1[5], geo_conf_map=s1[6], vis_prior=s1[7], seam_flags=s1[8],
        query_frames=s1[11], refresh_tracks_3d=s1[2], dino_cos_origin=s1[9], dino_cos_refresh=s1[10],
    )

    # 1. Exact zero-init identity: refined_3d == raw_3d AND visibility == vis_prior!
    out0 = model(f1, s1[1], refresh_tracks_3d=s1[2], vis_prior=s1[7])
    assert float((out0["refined_tracks_3d"] - s1[1]).abs().max().item()) == 0.0
    assert float((out0["visibility"] - s1[7]).abs().max().item()) < 1e-5

    # 2. Step-1 non-zero gradients straight into all 3 zero-init scalar gates!
    model.train()
    crit = Tier2RefinerLoss(cfg)
    gt_3d = s1[1] + 0.05
    gt_vis = (s1[7] > 0.4).float()
    valid = torch.ones_like(gt_vis)
    out_tr = model(f1, s1[1], refresh_tracks_3d=s1[2], vis_prior=s1[7])
    loss, _ = crit(out_tr, gt_3d, gt_vis, valid, seam_mask=s1[8], zbuf_diff=f1[..., 3])
    loss.backward()
    assert model.vis_res_gate is not None and float(model.vis_res_gate.grad.abs().item()) > 0.0
    assert model.delta_res_gate is not None and float(model.delta_res_gate.grad.abs().item()) > 0.0
    assert model.anchor_res_gate is not None and float(model.anchor_res_gate.grad.abs().item()) > 0.0

    # 3. Scale equivariance AFTER gates are open (100x scene => 100x refined_3d & IDENTICAL visibility!)
    model.eval()
    with torch.no_grad():
        model.vis_res_gate.fill_(0.4)
        model.delta_res_gate.fill_(0.4)
        model.anchor_res_gate.fill_(0.4)
        for sc in model.spatial_couplers:
            sc.gamma_knn.fill_(0.3)
            sc.gamma_virt.fill_(0.3)
    s100 = _make_synthetic_scene(scale=100.0, seed=11)
    f100 = build_scale_invariant_tier2_features(
        tracks_2d=s100[0], tracks_3d=s100[1], camera_poses=s100[3], local_points=s100[4],
        mot_conf=s100[5], geo_conf_map=s100[6], vis_prior=s100[7], seam_flags=s100[8],
        query_frames=s100[11], refresh_tracks_3d=s100[2], dino_cos_origin=s100[9], dino_cos_refresh=s100[10],
    )
    out_a = model(f1, s1[1], refresh_tracks_3d=s1[2], vis_prior=s1[7])
    out_b = model(f100, s100[1], refresh_tracks_3d=s100[2], vis_prior=s100[7])
    vis_diff = float((out_a["visibility"] - out_b["visibility"]).abs().max().item())
    xyz_rel_diff = float(((out_a["refined_tracks_3d"] * 100.0) - out_b["refined_tracks_3d"]).abs().max().item()) / 100.0
    assert vis_diff < 1e-4, f"Visibility not scale-invariant: {vis_diff}"
    assert xyz_rel_diff < 1e-3, f"3D output not scale-equivariant: {xyz_rel_diff}"

    # 4. EXACT full Sim(3) equivariance: arbitrary 3D rotation R in SO(3) + large shift t + 100x scale s!
    g_rot = torch.Generator().manual_seed(99)
    q_mat, _ = torch.linalg.qr(torch.randn(3, 3, generator=g_rot))
    if float(torch.linalg.det(q_mat).item()) < 0:
        q_mat[:, 0] = -q_mat[:, 0]
    shift = torch.tensor([42.5, -18.3, 91.7], dtype=torch.float32)
    sc = 100.0
    raw_sim3 = sc * (s1[1] @ q_mat.T) + shift
    ref_sim3 = sc * (s1[2] @ q_mat.T) + shift
    out_sim3 = model(f1, raw_sim3, refresh_tracks_3d=ref_sim3, vis_prior=s1[7])
    expected_3d = sc * (out_a["refined_tracks_3d"] @ q_mat.T) + shift
    sim3_vis_diff = float((out_a["visibility"] - out_sim3["visibility"]).abs().max().item())
    sim3_xyz_diff = float((expected_3d - out_sim3["refined_tracks_3d"]).abs().max().item()) / sc
    assert sim3_vis_diff < 1e-4, f"Visibility not Sim(3)-invariant: {sim3_vis_diff}"
    assert sim3_xyz_diff < 1e-3, f"3D output not Sim(3)-equivariant: {sim3_xyz_diff}"


def test_tier2_v2_bidirectional_streaming_windowed_long_horizon():
    cfg = SSMRefinerConfig(
        enabled=True,
        hidden_dim=32,
        num_layers=2,
        state_dim=16,
        dropout=0.0,
        use_mamba_if_available=False,
        use_spatial_n2n=True,
        n2n_k_neighbors=4,
        num_virtual_tracks=4,
        causal=False,
        scale_invariant_v2=True,
        bidirectional=True,
        stream_overlap=32,
    )
    model = CrossChunkDualStateSSMRefiner(cfg).eval()
    n_q, t_len = 10, 600
    feats = torch.randn(n_q, t_len, 16)
    feats[..., 12] = feats[..., 12].sigmoid()
    raw_3d = torch.randn(n_q, t_len, 3) + 3.0
    ref_3d = raw_3d + 0.05 * torch.randn_like(raw_3d)
    vis_prior = torch.rand(n_q, t_len).clamp(0.05, 0.95)

    # Zero-init streaming exact identity across 600 frames with chunk_size=128
    out0 = model.forward_streaming(feats, raw_3d, refresh_tracks_3d=ref_3d, vis_prior=vis_prior, chunk_size=128)
    assert out0["refined_tracks_3d"].shape == (n_q, t_len, 3)
    assert float((out0["refined_tracks_3d"] - raw_3d).abs().max().item()) < 1e-5
    assert float((out0["visibility"] - vis_prior).abs().max().item()) < 1e-5

    # Active gates produce finite, smooth windowed predictions
    with torch.no_grad():
        model.vis_res_gate.fill_(0.5)
        model.delta_res_gate.fill_(0.5)
    out1 = model.forward_streaming(feats, raw_3d, refresh_tracks_3d=ref_3d, vis_prior=vis_prior, chunk_size=128)
    assert torch.isfinite(out1["refined_tracks_3d"]).all()
    assert torch.isfinite(out1["visibility"]).all()


def test_sim3_gt_track_alignment_exact_recovery_and_2d_reprojection():
    rng = np.random.default_rng(123)
    n_q, t_len = 20, 30
    gt_3d = rng.normal(0.0, 1.5, size=(n_q, t_len, 3)).astype(np.float32)
    gt_3d[..., 2] = rng.uniform(2.5, 8.0, size=(n_q, t_len)).astype(np.float32)
    gt_vis = np.ones((n_q, t_len), dtype=np.float32)
    valid = np.ones((n_q, t_len), dtype=np.float32)

    # Apply known Sim(3): scale=1.7, 15 deg yaw, shift=[0.5, -0.3, 0.8]
    th = np.radians(15.0)
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]], dtype=np.float64)
    t = np.array([0.5, -0.3, 0.8], dtype=np.float64)
    raw_3d = (1.7 * (gt_3d.astype(np.float64) @ R.T) + t).astype(np.float32)

    w2c_gt = np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0)
    w2c_gt[:, 0, 3] = np.linspace(0.0, 0.5, t_len)
    K = np.array([[400.0, 0.0, 256.0], [0.0, 400.0, 192.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    aligned_gt, aligned_w2c, info = align_gt_tracks_sim3_to_raw(raw_3d, gt_3d, gt_vis, valid, w2c_gt=w2c_gt)
    assert info["sim3_aligned"] == 1.0
    assert abs(info["scale"] - 1.7) < 1e-3
    assert float(np.max(np.abs(aligned_gt - raw_3d))) < 1e-3
    assert aligned_w2c is not None

    # Verify 2D reprojection stays EXACT after Sim(3) alignment!
    p_orig = (gt_3d[:, 5] @ w2c_gt[5, :3, :3].T) + w2c_gt[5, :3, 3]
    uv_orig = (K @ p_orig.T).T
    uv_orig = uv_orig[:, :2] / uv_orig[:, 2:3]

    p_new = (aligned_gt[:, 5] @ aligned_w2c[5, :3, :3].T) + aligned_w2c[5, :3, 3]
    uv_new = (K @ p_new.T).T
    uv_new = uv_new[:, :2] / uv_new[:, 2:3]
    assert float(np.max(np.abs(uv_orig - uv_new))) < 1e-2


def test_row6f_config_loads_cleanly():
    cfg = load_config(ROOT / "configs/ablations/row6f_row5m_tier2_v2.yaml")
    assert cfg.name == "row6f_row5m_tier2_v2"
    assert cfg.ssm_refiner.enabled is True
    assert cfg.ssm_refiner.scale_invariant_v2 is True
    assert cfg.ssm_refiner.bidirectional is True
    assert cfg.ssm_refiner.use_propagated_zbuf is True
    assert cfg.gcr.enable_hierarchical_basins is True


def test_row8_unified_config_loads_cleanly():
    cfg = load_config(ROOT / "configs/ablations/row8_asymstream_unified_full.yaml")
    assert cfg.name == "row8_asymstream_unified_full"
    assert cfg.gcr.enable_hierarchical_basins is True
    assert cfg.latent_adapter.enabled is True
    assert cfg.latent_adapter.skip_first_chunk is True
    assert cfg.ssm_refiner.enabled is True
    assert cfg.ssm_refiner.scale_invariant_v2 is True
    assert cfg.ssm_refiner.bidirectional is True
    assert cfg.ssm_refiner.vis_res_max == 3.0
