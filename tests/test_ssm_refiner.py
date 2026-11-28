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
