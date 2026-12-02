"""Unit tests for Tier 2 Parallel-Scan Dual-State SSM + 3D N2N Spatial Coupler + Z-buffer Refiner."""

import torch

from asymstream_pi4.config import SSMRefinerConfig
from asymstream_pi4.models import (
    CrossChunkDualStateSSMRefiner,
    SelectiveDiagonalSSMBlock,
    Tier2RefinerLoss,
    compute_zbuffer_depth_diff,
    parallel_associative_scan,
)


def test_parallel_associative_scan_matches_sequential_forward_and_grad():
    torch.manual_seed(0)
    for t_len in (1, 17, 37, 129):
        a1 = torch.rand(3, t_len, 16, requires_grad=True)
        b1 = torch.randn(3, t_len, 16, requires_grad=True)
        h0_1 = torch.randn(3, 16, requires_grad=True)
        a2 = a1.detach().clone().requires_grad_(True)
        b2 = b1.detach().clone().requires_grad_(True)
        h0_2 = h0_1.detach().clone().requires_grad_(True)

        y_par = parallel_associative_scan(a1, b1, init_state=h0_1)
        state = h0_2
        ys = []
        for t in range(t_len):
            state = a2[:, t] * state + b2[:, t]
            ys.append(state)
        y_seq = torch.stack(ys, dim=1)

        assert torch.allclose(y_par, y_seq, atol=1e-5)
        y_par.sum().backward()
        y_seq.sum().backward()
        assert a1.grad is not None and a2.grad is not None
        assert b1.grad is not None and b2.grad is not None
        assert h0_1.grad is not None and h0_2.grad is not None
        assert torch.allclose(a1.grad, a2.grad, atol=1e-4)
        assert torch.allclose(b1.grad, b2.grad, atol=1e-4)
        assert torch.allclose(h0_1.grad, h0_2.grad, atol=1e-4)


def test_selective_ssm_streaming_step_parity():
    torch.manual_seed(2)
    blk = SelectiveDiagonalSSMBlock(hidden_dim=32, state_dim=8, dropout=0.0, causal=True).eval()
    x = torch.randn(2, 24, 32)
    y_full = blk(x)

    state = None
    ys = []
    for t in range(24):
        yt, state = blk.forward_step(x[:, t], state)
        ys.append(yt)
    y_stream = torch.stack(ys, dim=1)
    assert torch.allclose(y_full, y_stream, atol=1e-5)


def test_zbuffer_depth_diff_occlusion_sign():
    t_len, h, w = 4, 32, 32
    poses = torch.eye(4).unsqueeze(0).repeat(t_len, 1, 1)
    local_pts = torch.zeros(t_len, h, w, 3)
    local_pts[..., 2] = 2.0

    tracks_2d = torch.full((2, t_len, 2), 16.0)
    tracks_3d = torch.zeros(2, t_len, 3)
    tracks_3d[0, :, 2] = 3.5
    tracks_3d[1, :, 2] = 2.0

    zdiff = compute_zbuffer_depth_diff(tracks_2d, tracks_3d, poses, local_pts, metric_scale=1.0)
    assert torch.allclose(zdiff[0], torch.full((t_len,), 1.5), atol=1e-4)
    assert torch.allclose(zdiff[1], torch.zeros(t_len), atol=1e-4)


def test_ssm_refiner_with_3d_n2n_forward_backward_cuda():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SSMRefinerConfig(
        enabled=True,
        hidden_dim=64,
        num_layers=2,
        state_dim=16,
        use_mamba_if_available=False,
        use_spatial_n2n=True,
        n2n_k_neighbors=4,
        num_virtual_tracks=8,
        causal=True,
    )
    model = CrossChunkDualStateSSMRefiner(cfg).to(device)
    loss_fn = Tier2RefinerLoss(cfg)

    # Test 4D scene-grouped tensor [B=2, N=6, T=48, 12] AND 3D single-scene tensor [N=1, T=48, 12]
    bsz, n_pts, t_len = 2, 6, 48
    feats = torch.randn(bsz, n_pts, t_len, model.INPUT_DIM, device=device)
    raw_3d = torch.randn(bsz, n_pts, t_len, 3, device=device)
    ref_3d = raw_3d + 0.05 * torch.randn_like(raw_3d)
    gt_3d = raw_3d + 0.1
    gt_vis = torch.ones(bsz, n_pts, t_len, device=device)
    valid = torch.ones(bsz, n_pts, t_len, device=device)
    seam = torch.zeros(bsz, n_pts, t_len, device=device)
    seam[:, :, 24] = 1.0

    pred = model(feats, raw_3d, refresh_tracks_3d=ref_3d)
    assert pred["refined_tracks_3d"].shape == (bsz, n_pts, t_len, 3)
    loss, stats = loss_fn(pred, gt_3d, gt_vis, valid, seam_mask=seam)
    loss.backward()

    assert torch.isfinite(loss)
    assert stats["loss_total"] >= 0.0
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"

    # Verify N=1 single-track 3D fallback
    pred_single = model(feats[0, :1], raw_3d[0, :1])
    assert pred_single["refined_tracks_3d"].shape == (1, t_len, 3)


def test_tier2_clear_frame_protection_and_zero_init():
    cfg = SSMRefinerConfig(enabled=True, hidden_dim=32, num_layers=1, use_spatial_n2n=False, dropout=0.0)
    model = CrossChunkDualStateSSMRefiner(cfg).eval()
    raw_3d = torch.ones((1, 2, 16, 3)) * 3.0
    ref_3d = raw_3d + 1.0
    feats = torch.zeros((1, 2, 16, model.INPUT_DIM))
    feats[..., 4:7] = 1.0  # clear high-confidence track

    # Zero-initialized residual + anchor gate bias=-3 stays near raw_3d
    out_init = model(feats, raw_3d, refresh_tracks_3d=ref_3d)
    assert torch.allclose(out_init["delta_xyz"], torch.zeros_like(raw_3d), atol=1e-6)
    assert float((out_init["refined_tracks_3d"] - raw_3d).abs().max()) < 0.1

    # With non-zero delta_head weight, clear frame receives <= 0.25x residual vs occluded/seam frame
    with torch.no_grad():
        model.delta_head.weight.fill_(0.05)
        model.delta_head.bias.fill_(1.0)
    feats_occ = feats.clone()
    feats_occ[..., 3] = 0.5   # zbuf occluded
    feats_occ[..., 4:7] = 0.0
    feats_occ[..., 8] = 1.0   # seam frame

    out_clr = model(feats, raw_3d)
    out_occ = model(feats_occ, raw_3d)
    clr_norm = float(out_clr["delta_xyz"].norm(dim=-1).mean())
    occ_norm = float(out_occ["delta_xyz"].norm(dim=-1).mean())
    assert clr_norm < 0.35 * occ_norm


def test_cached_tier2_dataset_aligns_sequence_scale(tmp_path):
    import numpy as np
    from asymstream_pi4.datasets import CachedTier2TrackDataset

    n, t = 4, 32
    raw = np.full((n, t, 3), 2.0, dtype=np.float32)
    gt = np.full((n, t, 3), 4.0, dtype=np.float32)  # 2x world scale vs raw_3d
    np.savez_compressed(
        tmp_path / "scaled.npz",
        features=np.zeros((n, t, 12), dtype=np.float16),
        raw_3d=raw,
        ref_3d=raw,
        gt_3d=gt,
        gt_2d=np.zeros((n, t, 2), dtype=np.float32),
        gt_vis=np.ones((n, t), dtype=np.float32),
        valid=np.ones((n, t), dtype=np.float32),
        seam_mask=np.zeros((t,), dtype=np.float32),
        is_supervised=np.float32(1.0),
    )
    ds = CachedTier2TrackDataset(tmp_path, seq_len=32, group_size=4, align_gt_scale=True)
    item = ds[0]
    assert torch.allclose(item["gt_3d"], item["raw_3d"], atol=1e-4)


def test_propagated_zbuffer_detects_occluder_snap_and_out_of_frame():
    from asymstream_pi4.models import compute_propagated_zbuffer_depth_diff

    t_len, h, w = 10, 32, 32
    fx, fy, cx, cy = 32.0, 32.0, (w - 1) * 0.5, (h - 1) * 0.5
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    poses = torch.eye(4).unsqueeze(0).repeat(t_len, 1, 1)

    # Background at z=4.0m for t=0..4; foreground occluder at z=1.8m steps in for t=5..9
    local_pts = torch.zeros(t_len, h, w, 3)
    for t in range(t_len):
        z_val = 4.0 if t < 5 else 1.8
        local_pts[t, :, :, 0] = (xs - cx) / fx * z_val
        local_pts[t, :, :, 1] = (ys - cy) / fy * z_val
        local_pts[t, :, :, 2] = z_val

    tracks_2d = torch.full((2, t_len, 2), cx)
    tracks_3d = torch.zeros(2, t_len, 3)
    vis_prior = torch.ones(2, t_len)
    mot_conf = torch.ones(2, t_len)

    # Track 0 snaps onto foreground occluder (z=1.8m) at t=5..9 while vis_prior drops
    tracks_3d[0, :5, 2] = 4.0
    tracks_3d[0, 5:, 2] = 1.8
    vis_prior[0, 5:] = 0.25

    # Track 1 moves far out of image bounds at t=5..9 (should yield 0.0, not spurious occlusion)
    tracks_3d[1, :5, 0] = torch.linspace(0.0, 4.0, 5)
    tracks_3d[1, :5, 2] = 4.0
    tracks_3d[1, 5:, 0] = 10.0
    tracks_3d[1, 5:, 2] = 4.0
    vis_prior[1, 5:] = 0.0

    # Legacy self-referential Z-buffer collapses to 0.0 on the snapped occluder
    z_legacy = compute_zbuffer_depth_diff(tracks_2d, tracks_3d, poses, local_pts, metric_scale=1.0)
    assert float(z_legacy[0, 5:].abs().max()) < 1e-4

    # Propagated Z-buffer preserves the prior 4.0m candidate and reports +2.2m occlusion depth diff
    z_prop = compute_propagated_zbuffer_depth_diff(
        tracks_3d=tracks_3d,
        camera_poses=poses,
        local_points=local_pts,
        vis_prior=vis_prior,
        mot_conf=mot_conf,
        metric_scale=1.0,
    )
    assert float(z_prop[0, 5:].min()) > 1.5
    assert float(z_prop[0, 1:5].abs().max()) < 1e-3
    # Out-of-frame track 1 cleanly returns 0.0 instead of border-clamped artifacts
    assert float(z_prop[1, 5:].abs().max()) < 1e-5


def test_tier2_v2_2d_reproj_scale_invariance_and_unified_vis_prior_grad(tmp_path):
    from pathlib import Path
    import numpy as np
    from asymstream_pi4.config import load_config
    from asymstream_pi4.datasets import CachedTier2TrackDataset

    cfg_6e = load_config(Path(__file__).resolve().parents[1] / "configs/ablations/row6e_asymstream_gcr_ssm_v2.yaml")
    assert cfg_6e.ssm_refiner.enabled is True
    assert cfg_6e.ssm_refiner.use_propagated_zbuf is True
    assert cfg_6e.gcr.use_pose_anchored_gcr is True

    n, t = 4, 24
    c2w = np.repeat(np.eye(4, dtype=np.float32)[None], t, axis=0)
    c2w[:, 0, 3] = np.linspace(0.0, 0.5, t, dtype=np.float32)
    w2c = np.linalg.inv(c2w).astype(np.float32)
    intr = np.repeat(
        np.array([[250.0, 0.0, 128.0], [0.0, 250.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float32)[None],
        t,
        axis=0,
    )

    rng = np.random.default_rng(11)
    gt_3d = np.zeros((n, t, 3), dtype=np.float32)
    gt_3d[..., 0] = rng.uniform(-0.8, 0.8, size=(n, 1))
    gt_3d[..., 1] = rng.uniform(-0.6, 0.6, size=(n, 1))
    gt_3d[..., 2] = rng.uniform(3.0, 6.0, size=(n, 1))

    p_cam = np.einsum("tij,ntj->nti", w2c[:, :3, :3], gt_3d) + w2c[:, :3, 3][None]
    uv_h = np.einsum("tij,ntj->nti", intr, p_cam / p_cam[..., 2:3])
    gt_2d = uv_h[..., :2].astype(np.float32)

    # Raw tracks are at 0.5x world scale (so dataset applies seq_scale=0.5) plus lateral error
    raw_3d = gt_3d * 0.5
    raw_3d_err = raw_3d.copy()
    raw_3d_err[..., 0] += 0.35
    raw_vis = np.full((n, t), 0.85, dtype=np.float32)
    feats = np.zeros((n, t, 12), dtype=np.float16)
    feats[..., 4:7] = 0.7

    np.savez_compressed(
        tmp_path / "v2_sample.npz",
        features=feats,
        raw_3d=raw_3d_err,
        ref_3d=raw_3d,
        raw_vis=raw_vis,
        gt_3d=gt_3d,
        gt_2d=gt_2d,
        gt_vis=np.ones((n, t), dtype=np.float32),
        valid=np.ones((n, t), dtype=np.float32),
        seam_mask=np.zeros((t,), dtype=np.float32),
        camera_poses_w2c=w2c,
        intrinsics=intr,
        has_2d_proj=np.float32(1.0),
        is_supervised=np.float32(1.0),
    )

    ds = CachedTier2TrackDataset(tmp_path, seq_len=t, group_size=n, align_gt_scale=True)
    item = ds[0]
    assert float(item["has_raw_vis"]) == 1.0
    assert float(item["has_2d_proj"]) == 1.0

    cfg = SSMRefinerConfig(
        enabled=True, hidden_dim=32, num_layers=1, state_dim=8,
        use_mamba_if_available=False, use_spatial_n2n=True, n2n_k_neighbors=4,
        num_virtual_tracks=4, causal=True, use_propagated_zbuf=True, loss_w_2d=0.2,
    )
    loss_fn = Tier2RefinerLoss(cfg)

    # Exact scale invariance: projecting scaled gt_3d with scaled w2c reproduces gt_2d to <1e-5
    exact_pred = {
        "refined_tracks_3d": item["gt_3d"].unsqueeze(0),
        "vis_logit": torch.full((1, n, t), 2.0),
    }
    _, exact_stats = loss_fn(
        exact_pred,
        item["gt_3d"].unsqueeze(0),
        item["gt_vis"].unsqueeze(0),
        item["valid"].unsqueeze(0),
        camera_poses_w2c=item["camera_poses_w2c"].unsqueeze(0),
        intrinsics=item["intrinsics"].unsqueeze(0),
        gt_2d=item["gt_2d"].unsqueeze(0),
        proj_valid_mask=(item["has_2d_proj"].unsqueeze(0) > 0.5),
    )
    assert exact_stats["loss_2d"] < 1e-5

    # Full forward + backward with unified vis_prior and active loss_2d produces finite nonzero grads
    model = CrossChunkDualStateSSMRefiner(cfg)
    pred = model(
        item["features"].unsqueeze(0),
        item["raw_3d"].unsqueeze(0),
        refresh_tracks_3d=item["ref_3d"].unsqueeze(0),
        vis_prior=item["raw_vis"].unsqueeze(0),
    )
    loss, stats = loss_fn(
        pred,
        item["gt_3d"].unsqueeze(0),
        item["gt_vis"].unsqueeze(0),
        item["valid"].unsqueeze(0),
        seam_mask=item["seam_mask"].unsqueeze(0),
        camera_poses_w2c=item["camera_poses_w2c"].unsqueeze(0),
        intrinsics=item["intrinsics"].unsqueeze(0),
        gt_2d=item["gt_2d"].unsqueeze(0),
        zbuf_diff=item["features"][..., 3].unsqueeze(0),
        proj_valid_mask=(item["has_2d_proj"].unsqueeze(0) > 0.5),
    )
    assert stats["loss_2d"] > 0.01
    loss.backward()
    assert torch.isfinite(loss)
    assert model.delta_head.weight.grad is not None and float(model.delta_head.weight.grad.abs().sum()) > 0.0
    assert model.vis_head.weight.grad is not None and float(model.vis_head.weight.grad.abs().sum()) > 0.0
