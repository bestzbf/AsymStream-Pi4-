"""Unit tests for HybridWindowScheduler, AnchorManager (FrameVGGT+OVGGT), and Dual-Branch KV routing."""

import numpy as np
import torch
import torch.nn.functional as F

from asymstream_pi4.config import AsymKVConfig, TrackerConfig, WindowConfig
from asymstream_pi4.pi4_adapter import FrozenPi4Adapter
from asymstream_pi4.memory import (
    AnchorManager,
    HybridWindowScheduler,
    QueryTokenBank,
    compute_dynamic_keep_mask,
    compute_per_head_key_diversity,
    compute_reprojection_coverage,
    compute_static_saliency,
    estimate_zeroshot_qk_dynamic_prior,
    flash_sdpa_with_rank1_key_bias,
    is_frame_geometrically_degenerate,
    select_per_head_static_kv_indices,
)


def test_hybrid_window_scheduler_strict_budget_over_2000_frames():
    w_cfg = WindowConfig(w_max=64, k_static=4, k_dynamic=6, overlap=8, chunk_new=40)
    t_cfg = TrackerConfig()
    sched = HybridWindowScheduler(w_cfg)
    mgr = AnchorManager(w_cfg, t_cfg)
    mgr.register_queries([0, 35, 180, 720, 1450])

    total_frames = 2000
    cursor = 0
    chunk_idx = 0
    prev_end = 0
    covered = set()

    while cursor < total_frames:
        m_stat = mgr.static_anchors if chunk_idx > 0 else []
        m_dyn = mgr.get_dynamic_anchor_frames(cursor + w_cfg.chunk_new) if chunk_idx > 0 else []
        step = sched.build_step(
            chunk_idx=chunk_idx,
            new_start=cursor,
            total_frames=total_frames,
            static_anchors=m_stat,
            dynamic_anchors=m_dyn,
            prev_end=prev_end,
        )
        assert step.size <= 64, f"Exceeded Pi4 context cap: {step.size}"
        assert len(set(step.global_indices)) == step.size
        covered.update(step.new_indices)

        n_new = len(step.new_indices)
        poses = np.repeat(np.eye(4)[None], n_new, axis=0)
        poses[:, 0, 3] = np.array(step.new_indices, dtype=np.float64) * 0.25
        mgr.update_static_anchors(step.new_indices, poses)

        prev_end = step.new_indices[-1] + 1
        cursor = prev_end
        chunk_idx += 1

    assert covered == set(range(total_frames))
    assert len(mgr.static_anchors) <= w_cfg.k_static
    assert 0 in mgr.static_anchors


def test_asym_kv_saliency_diversity_and_per_head_selection():
    bsz, t_len, hp, wp, c = 1, 3, 8, 8, 16
    n_patch = hp * wp
    tok_per_frame = 5 + n_patch
    ffn = torch.ones(bsz, t_len, n_patch, c)
    dyn = torch.zeros(bsz, t_len, hp, wp)
    dyn[:, :, :4, :] = 0.95  # top half moving
    conf = torch.ones(bsz, t_len, hp, wp)

    sal = compute_static_saliency(ffn, dyn, conf, grid_hw=(hp, wp), gamma=2.0, sigma=1.0, spatial_alpha=0.3)
    sal_2d = sal.view(t_len, hp, wp)
    assert sal_2d[0, 6, 4] > sal_2d[0, 1, 4] * 10.0

    # Motion branch keeps dynamic top half + query patch
    q_mask = torch.zeros(bsz, t_len, hp, wp, dtype=torch.bool)
    q_mask[0, 0, 7, 7] = True
    mot_keep = compute_dynamic_keep_mask(dyn, q_mask, keep_ratio=0.25, dyn_threshold=0.25)
    mot_2d = mot_keep.view(t_len, hp, wp)
    assert bool(mot_2d[0, 1, 2])
    assert bool(mot_2d[0, 7, 7])

    # Per-head diversity & selection protect registers and non-historical frames (t=1, 2)
    key = torch.randn(bsz, 4, t_len * tok_per_frame, 32)
    div = compute_per_head_key_diversity(key)
    assert div.shape == (bsz, 4, t_len * tok_per_frame)
    assert (div >= 0).all()

    hist_mask = torch.tensor([True, False, False])
    keep_idx = select_per_head_static_kv_indices(
        key, sal, dyn, hist_mask, keep_ratio=0.25, saliency_weight=0.55, per_head=True
    )
    assert keep_idx is not None
    expected_len = (5 + int(round(n_patch * 0.25))) + 2 * tok_per_frame
    assert keep_idx.shape == (bsz, 4, expected_len)
    # Register tokens of frame 0 (0..4) + all tokens of frames 1..2 protected on every head
    for r in range(5):
        assert bool((keep_idx[0, 0] == r).any())
    assert bool((keep_idx[0, 0] == tok_per_frame + 10).any())


def test_flash_rank1_soft_bias_matches_explicit_attention():
    torch.manual_seed(0)
    bsz, heads, n_tok, hdim = 1, 4, 48, 64
    q = torch.randn(bsz, heads, n_tok, hdim)
    k = torch.randn(bsz, heads, n_tok, hdim)
    v = torch.randn(bsz, heads, n_tok, hdim)
    key_bias = -2.5 * torch.rand(bsz, 1, n_tok)

    out_trick = flash_sdpa_with_rank1_key_bias(q, k, v, key_bias=key_bias)
    logits_ref = (q @ k.transpose(-2, -1)) / (hdim ** 0.5) + key_bias.unsqueeze(2)
    out_ref = logits_ref.softmax(dim=-1) @ v
    assert torch.allclose(out_trick, out_ref, atol=1e-4)

    if torch.cuda.is_available():
        qc, kc, vc, bc = q.cuda().bfloat16(), k.cuda().bfloat16(), v.cuda().bfloat16(), key_bias.cuda().bfloat16()
        out_cuda = flash_sdpa_with_rank1_key_bias(qc, kc, vc, key_bias=bc)
        out_ref_c = (
            ((qc.float() @ kc.float().transpose(-2, -1)) / (hdim ** 0.5) + bc.float().unsqueeze(2)).softmax(dim=-1)
            @ vc.float()
        ).bfloat16()
        assert torch.allclose(out_cuda, out_ref_c, atol=2e-2)


def test_zeroshot_qk_dynamic_prior_detects_moving_patch():
    torch.manual_seed(1)
    t_len, hp, wp, heads, hdim = 6, 8, 8, 4, 32
    tok_per_frame = 5 + hp * wp
    q = torch.randn(1, heads, t_len, tok_per_frame, hdim)
    k = torch.randn(1, heads, t_len, tok_per_frame, hdim)
    # Force static background patches to be identical across time; inject erratic Q/K in bottom-right corner
    q_base = torch.randn(1, heads, 1, tok_per_frame, hdim)
    k_base = q_base.clone()
    q = q_base.expand(1, heads, t_len, tok_per_frame, hdim).clone()
    k = k_base.expand(1, heads, t_len, tok_per_frame, hdim).clone()
    dyn_idx = 5 + torch.tensor([6 * wp + 6, 6 * wp + 7, 7 * wp + 6, 7 * wp + 7])
    q[:, :, :, dyn_idx, :] = torch.randn(1, heads, t_len, 4, hdim) * 3.0
    k[:, :, :, dyn_idx, :] = torch.randn(1, heads, t_len, 4, hdim) * 3.0

    q_flat = q.permute(0, 1, 2, 3, 4).reshape(1, heads, t_len * tok_per_frame, hdim)
    k_flat = k.permute(0, 1, 2, 3, 4).reshape(1, heads, t_len * tok_per_frame, hdim)
    dyn_prior = estimate_zeroshot_qk_dynamic_prior(q_flat, k_flat, frames=t_len, grid_hw=(hp, wp))
    assert dyn_prior.shape == (t_len, hp, wp)
    assert float(dyn_prior.min()) >= 0.0 and float(dyn_prior.max()) <= 1.0
    assert float(dyn_prior[:, 6:, 6:].mean()) > float(dyn_prior[:, :4, :4].mean()) + 0.15


def test_query_token_bank_ttt_gate_and_origin_priority():
    bank = QueryTokenBank(patch_radius=1, max_tokens=20)
    pts = torch.tensor([[32.0, 48.0]])
    idx = bank.build_neighborhood_indices(pts, (128, 128), patch_size=16, radius=1)
    assert idx.numel() == 9  # 5 + 9 = 14 tokens per entry

    torch.manual_seed(3)
    mot0 = torch.randn(5 + 64, 64)
    geo0 = torch.randn(5 + 64, 64)
    bank.store_entry(query_frame=0, role="origin", patch_indices=idx, frame_motion_tokens=mot0, frame_geometry_tokens=geo0)

    # Refresh with correlated candidate yields higher TTT beta
    mot_cand = 0.8 * mot0 + 0.2 * torch.randn_like(mot0)
    beta = bank.update_ttt_gated_refresh(0, idx, mot_cand, geo0, temperature=4.0)
    assert 0.25 <= beta <= 1.0
    assert (0, "refresh") in bank.entries

    # With max_tokens=20, origin (14 tokens) MUST be kept over refresh (14 tokens)
    gathered_m, gathered_g = bank.gather_context(active_frames_in_window={10}, device=torch.device("cpu"), dtype=torch.float32)
    assert gathered_m is not None and gathered_g is not None
    assert gathered_m.shape == (1, 14, 64)


def test_framevggt_degeneracy_and_ovggt_coverage():
    w_cfg = WindowConfig(anchor_min_planarity=0.02, anchor_min_depth_span=0.10, anchor_coverage_threshold=0.40)
    # Flat Z=2.0 planar wall is degenerate
    planar_pts = np.zeros((32, 32, 3), dtype=np.float32)
    planar_pts[..., 0] = np.linspace(-1, 1, 32)[None, :]
    planar_pts[..., 1] = np.linspace(-1, 1, 32)[:, None]
    planar_pts[..., 2] = 2.0
    assert is_frame_geometrically_degenerate(planar_pts, None, None, w_cfg)

    # Rich 3D scene passes degeneracy check
    rng = np.random.default_rng(5)
    rich_pts = rng.uniform(-2.0, 2.0, size=(32, 32, 3)).astype(np.float32)
    rich_pts[..., 2] += 4.0
    assert not is_frame_geometrically_degenerate(rich_pts, None, None, w_cfg)

    # OVGGT reprojection coverage drops to 0 when camera pans 10m sideways out of view
    lpts = np.zeros((16, 16, 3), dtype=np.float32)
    lpts[..., 0] = np.linspace(-0.5, 0.5, 16)[None, :]
    lpts[..., 1] = np.linspace(-0.5, 0.5, 16)[:, None]
    lpts[..., 2] = 2.0
    pose_far = np.eye(4, dtype=np.float64)
    pose_far[0, 3] = 50.0
    cov = compute_reprojection_coverage(lpts.reshape(-1, 3), pose_far, lpts)
    assert cov < 0.05


def test_zero_mean_geometry_soft_key_bias():
    class _DummyAdapter(FrozenPi4Adapter):
        def __init__(self, asym_cfg):
            self.asym_cfg = asym_cfg

    cfg = AsymKVConfig(geo_soft_bias_enabled=True, geo_dyn_bias_lambda=1.5, geo_soft_bias_zero_mean=True)
    adapter = _DummyAdapter(cfg)
    hp, wp = 4, 4
    n_patch = hp * wp
    # Frame 0: cached dynamic patch map; Frame 1: uncached all-zero frame
    dyn_t = torch.zeros((1, 2, hp, wp), dtype=torch.float32)
    dyn_t[0, 0, :2, :2] = 0.8
    bias = adapter._build_geometry_soft_key_bias(dyn_t, (hp, wp), torch.device("cpu"))
    assert bias is not None
    bias_frames = bias.view(2, 5 + n_patch)
    # Registers always 0
    assert torch.allclose(bias_frames[:, :5], torch.zeros(2, 5), atol=1e-6)
    # Cached frame patches sum/mean to 0 across spatial tokens; dynamic patches stay negative
    assert abs(float(bias_frames[0, 5:].mean().item())) < 1e-6
    assert float(bias_frames[0, 5]) < 0.0 < float(bias_frames[0, -1])
    # Uncached frame stays strictly zero everywhere
    assert torch.allclose(bias_frames[1, 5:], torch.zeros(n_patch), atol=1e-6)
