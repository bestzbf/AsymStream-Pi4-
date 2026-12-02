"""Comprehensive unit & mock E2E verification for modular SOTA innovations M2-M11."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from asymstream_pi4.config import SSMRefinerConfig, Sim3Config, TrackerConfig, WindowConfig, load_config
from asymstream_pi4.datasets import CachedTier2TrackDataset
from asymstream_pi4.evaluation import compute_ajrd_metrics
from asymstream_pi4.geometry.sim3_stitcher import (
    DynamicMaskedSim3Stitcher,
    compute_salad_root_scale,
)
from asymstream_pi4.memory.anchor_manager import (
    AnchorManager,
    QueryAnchorState,
    compute_geometric_surprise,
)
from asymstream_pi4.memory.asym_kv_routing import (
    StaticTrajectoryBank,
    fastvggt_merge_tokens,
    fastvggt_unmerge_tokens,
)
from asymstream_pi4.models import CrossChunkDualStateSSMRefiner, GatedDeltaNetBlock, Tier2RefinerLoss
from asymstream_pi4.pi4_adapter import _routed_global_block_forward
from asymstream_pi4.pipelines import AsymStreamPi4Pipeline

ROOT = Path(__file__).resolve().parents[1]


class _TinyAttn(nn.Module):
    def __init__(self, dim: int = 32, heads: int = 2):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.q_norm = nn.LayerNorm(dim // heads)
        self.k_norm = nn.LayerNorm(dim // heads)
        self.proj = nn.Linear(dim, dim)


class _TinyGlobalBlock(nn.Module):
    def __init__(self, dim: int = 32, heads: int = 2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _TinyAttn(dim=dim, heads=heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.residual_scales = None


class _MockPi4Model(nn.Module):
    def lift_tracks(self, tracks_2d: torch.Tensor, local_points: torch.Tensor, camera_poses: torch.Tensor, metric_scale: torch.Tensor) -> torch.Tensor:
        # [1, T, Ht, Wt, 2] -> [1, T, Ht, Wt, 3]
        bsz, t_len, ht, wt, _ = tracks_2d.shape
        device = tracks_2d.device
        out = torch.zeros((bsz, t_len, ht, wt, 3), device=device, dtype=torch.float32)
        out[..., 0] = (tracks_2d[..., 0] - 16.0) * 0.02
        out[..., 1] = (tracks_2d[..., 1] - 16.0) * 0.02
        out[..., 2] = 2.0 * metric_scale.view(bsz, 1, 1, 1)
        return out


class _MockAdapter:
    """Lightweight duck-typed FrozenPi4Adapter running full AsymStreamPi4Pipeline with < 5MB VRAM."""

    def __init__(self):
        self.model = _MockPi4Model()
        self.tracker_feat_cache: Dict[int, torch.Tensor] = {}
        self.motion_mask_cache: Dict[int, torch.Tensor] = {}

    def reset_caches(self) -> None:
        self.tracker_feat_cache.clear()
        self.motion_mask_cache.clear()

    @staticmethod
    def normalize_images(imgs: torch.Tensor) -> torch.Tensor:
        return imgs.float() - 0.5

    def get_frame_dino_prototype(self, g_idx: int) -> Optional[np.ndarray]:
        rng = np.random.default_rng(int(g_idx) % 5)  # periodic visual loops every 5 frames
        v = rng.normal(size=(32,)).astype(np.float32)
        return v / max(float(np.linalg.norm(v)), 1e-8)

    def sample_dino_at_pixels(self, g_idx: int, pts_xy: np.ndarray, hw: Tuple[int, int]) -> torch.Tensor:
        n = len(pts_xy)
        v = torch.ones((n, 32), dtype=torch.float32)
        v[:, 0] = 1.0 + 0.01 * float(g_idx % 3)
        return torch.nn.functional.normalize(v, dim=-1)

    def run_geometry(
        self,
        normalized_images: torch.Tensor,
        frame_indices: Optional[Sequence[int]] = None,
        historical_local_mask: Optional[torch.Tensor] = None,
        static_bank: Optional[StaticTrajectoryBank] = None,
        return_bank_hidden: bool = False,
    ) -> Dict[str, torch.Tensor]:
        bsz, frames, _, h, w = normalized_images.shape
        device = normalized_images.device
        if static_bank is not None and frame_indices is not None:
            _ = static_bank.gather_tokens(set(int(i) for i in frame_indices), device=device, dtype=torch.float32)

        n_patch = (h // 16) * (w // 16)
        yy, xx = torch.meshgrid(
            torch.linspace(-0.5, 0.5, h, device=device),
            torch.linspace(-0.5, 0.5, w, device=device),
            indexing="ij",
        )
        local_pts = torch.zeros((bsz, frames, h, w, 3), device=device, dtype=torch.float32)
        local_pts[..., 0] = xx * 2.0
        local_pts[..., 1] = yy * 2.0
        local_pts[..., 2] = 2.0

        poses = torch.eye(4, device=device, dtype=torch.float32).view(1, 1, 4, 4).expand(bsz, frames, -1, -1).clone()
        if frame_indices is not None:
            for li, gi in enumerate(frame_indices):
                poses[0, li, 0, 3] = 0.02 * float(gi)

        out: Dict[str, torch.Tensor] = {
            "initial": torch.zeros((frames, 5 + n_patch, 64), device=device),
            "geometry": torch.ones((frames, 5 + n_patch, 64), device=device) * 0.5,
            "positions": torch.zeros((bsz * frames, 5 + n_patch, 2), device=device),
            "local_points": local_pts,
            "camera_poses": poses,
            "metric_scale": torch.ones((bsz,), device=device),
            "confidence": torch.ones((bsz, frames, h, w), device=device) * 0.9,
        }
        if return_bank_hidden:
            out["bank_hidden"] = torch.randn((frames, 5 + n_patch, 64), device=device)
        return out

    def run_motion_decoder(
        self,
        initial: torch.Tensor,
        geometry: torch.Tensor,
        positions: torch.Tensor,
        frames: int,
        frame_indices: Optional[Sequence[int]] = None,
        historical_local_mask: Optional[torch.Tensor] = None,
        query_bank: Optional[object] = None,
        height: int = 32,
        width: int = 32,
    ) -> torch.Tensor:
        return torch.zeros((frames, initial.shape[1], 64), device=initial.device)

    def run_motion_mask_cached(
        self,
        motion_sp: torch.Tensor,
        normalized_images: torch.Tensor,
        frame_indices: Sequence[int],
        new_only_indices: Optional[set[int]] = None,
    ) -> torch.Tensor:
        frames, _, _, h, w = (
            normalized_images.shape[1],
            normalized_images.shape[2],
            0,
            normalized_images.shape[3],
            normalized_images.shape[4],
        )
        # Keep top half moving (0.8) so high_dyn_twopass triggers while keeping >50% static for Sim3
        mask = torch.zeros((frames, h, w), device=normalized_images.device, dtype=torch.float32)
        mask[:, : h // 3, :] = 0.85
        return mask

    def extract_tracker_features_cached(
        self,
        motion_sp: torch.Tensor,
        norm_imgs: torch.Tensor,
        frame_indices: Sequence[int],
        refresh_indices: Optional[set[int]] = None,
    ) -> torch.Tensor:
        frames, h, w = len(frame_indices), norm_imgs.shape[3], norm_imgs.shape[4]
        for gi in frame_indices:
            self.tracker_feat_cache[int(gi)] = torch.zeros((8, h // 2, w // 2))
        return torch.zeros((frames, 8, h // 2, w // 2), dtype=torch.float32)

    def track_from_query_frame(
        self,
        qf: int,
        t_feats: torch.Tensor,
        g_idx: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        frames = len(g_idx)
        ht, wt = t_feats.shape[-2:]
        device = t_feats.device
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, float(wt * 2 - 1), wt, device=device),
            torch.linspace(0.0, float(ht * 2 - 1), ht, device=device),
            indexing="xy",
        )
        tr2d = torch.stack((xx, yy), dim=-1).unsqueeze(0).expand(frames, -1, -1, -1).clone()
        vis = torch.ones((frames, ht, wt), device=device) * 0.9
        conf = torch.ones((frames, ht, wt), device=device) * 0.9
        return tr2d, vis, conf


def test_m2_salad_scale_anchoring_and_triplet_loop():
    rng = np.random.default_rng(7)
    pts_sub = rng.normal(size=(256, 3))
    pts_ref = pts_sub * 1.5  # true root scale ratio = 1.5
    c = np.ones((256,), dtype=np.float32) * 0.9
    dyn = np.zeros((256,), dtype=np.float32)

    root_s, sr = compute_salad_root_scale(pts_sub, pts_ref, c, c, dyn, dyn)
    assert root_s is not None and abs(root_s - 1.5) < 1e-4 and sr == 1.0

    # Noisy local overlap tries scale=1.2; SALAD root scale target=1.5 pulls estimate toward 1.5
    cfg = Sim3Config(mode="masked_dual_anchor", enable_salad_scale_anchor=True, salad_scale_weight=0.5)
    stitcher = DynamicMaskedSim3Stitcher(cfg)
    tf_no_anchor, _ = stitcher.align_chunk(pts_sub, pts_sub * 1.2, c, c, dyn, dyn)
    tf_anchored, _ = stitcher.align_chunk(
        pts_sub, pts_sub * 1.2, c, c, dyn, dyn, scale_anchor_target=root_s, scale_anchor_weight=0.5
    )
    assert tf_anchored.scale > tf_no_anchor.scale
    assert abs(tf_anchored.scale - np.sqrt(tf_no_anchor.scale * 1.5)) < 0.08

    # Triplet loop check rejects single-frame outlier
    mgr = AnchorManager(WindowConfig(), TrackerConfig())
    p_ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    p_orth = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    mgr.static_anchors = [0]
    mgr.static_chunk_idx[0] = 0
    mgr.static_prototypes[0] = p_ref

    assert len(mgr.detect_loop_anchors_triplet([p_ref, p_ref, p_ref], current_chunk_idx=5, cos_thresh=0.82)) == 1
    assert len(mgr.detect_loop_anchors_triplet([p_ref, p_orth, p_ref], current_chunk_idx=5, cos_thresh=0.82)) == 0


def test_m3b_wint3r_camera_register_pool_and_m4_surprise():
    # M3b: Pure register pool (tokens_per_frame=0, include_registers=True -> 5 tokens/frame)
    bank = StaticTrajectoryBank(tokens_per_frame=0, max_tokens=20, include_registers=True)
    hidden = torch.arange(5 + 16, dtype=torch.float32).unsqueeze(-1).expand(-1, 8)
    bank.store_frame(0, hidden, torch.zeros(4, 4), torch.ones(4, 4), (4, 4))
    bank.store_frame(44, hidden + 10.0, torch.zeros(4, 4), torch.ones(4, 4), (4, 4))
    toks = bank.gather_tokens(active_frames_in_window={44}, device=torch.device("cpu"), dtype=torch.float32)
    assert toks is not None and toks.shape == (1, 5, 8)
    assert torch.allclose(toks[0, :5, 0], torch.arange(5, dtype=torch.float32), atol=1e-2)

    # M4: Surprise monotonically responds to drift and smooths with EMA
    s_calm = compute_geometric_surprise(0.0, 1.0, 1.0, prev_surprise=0.0, momentum=0.6)
    s_jump = compute_geometric_surprise(0.15, 1.3, 0.5, prev_surprise=s_calm, momentum=0.6)
    assert s_calm == 0.0 and s_jump > 0.30


def test_m5_fastvggt_merge_and_unmerge_preserves_protected_tokens():
    torch.manual_seed(3)
    frames, token_count, dim = 4, 5 + 16, 32
    feats = torch.randn(1, frames * token_count, dim)
    prot_frames = torch.tensor([True, False, False, True])  # protect frame 0 & chunk_new frame 3
    sal = torch.ones(1, frames, 16)

    merged, key_bias, ctx = fastvggt_merge_tokens(
        feats,
        frames=frames,
        token_count=token_count,
        protected_frame_mask=prot_frames,
        static_saliency=sal,
        merge_ratio=0.50,
        salient_keep_ratio=0.25,
    )
    assert ctx["merged"] is True
    assert merged.shape[1] < frames * token_count
    assert key_bias is not None and key_bias.shape == (1, 1, merged.shape[1])
    assert bool((key_bias >= 0).all()) and torch.isfinite(key_bias).all()

    blk = _TinyGlobalBlock(dim=dim, heads=2)
    out_m, _, _, _ = _routed_global_block_forward(blk, merged, key_bias=key_bias)
    restored = fastvggt_unmerge_tokens(out_m, ctx)
    assert restored.shape == feats.shape
    assert torch.isfinite(restored).all()


def test_m8_multi_template_memory():
    st = QueryAnchorState(query_frame=0, origin_frame=0, refresh_frame=0)
    t_orig = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    t_rot = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    assert st.push_template(t_orig, max_size=4, max_sim_thresh=0.92)
    assert not st.push_template(t_orig.clone(), max_size=4, max_sim_thresh=0.92)  # duplicate rejected
    assert st.push_template(t_rot, max_size=4, max_sim_thresh=0.92)
    cos = st.max_template_cosine(t_rot)
    assert cos is not None and abs(float(cos[0]) - 1.0) < 1e-5


def test_m9_gated_deltanet_parity_and_m10_ego_allo_refiner():
    torch.manual_seed(11)
    blk = GatedDeltaNetBlock(hidden_dim=32, num_heads=4, head_dim=8, dropout=0.0, causal=True).eval()
    x = torch.randn(2, 18, 32)
    y_full = blk(x)

    state = None
    steps = []
    for t in range(18):
        yt, state = blk.forward_step(x[:, t], state)
        steps.append(yt)
    y_stream = torch.stack(steps, dim=1)
    assert torch.allclose(y_full, y_stream, atol=1e-4)

    # Multi-chunk non-divisible length (T=85, chunk_size=32 -> 2 full chunks + padded tail)
    x_long = torch.randn(2, 85, 32)
    y_long_fast = blk(x_long)
    state_l = None
    steps_l = []
    for t in range(85):
        yt, state_l = blk.forward_step(x_long[:, t], state_l)
        steps_l.append(yt)
    y_long_stream = torch.stack(steps_l, dim=1)
    assert torch.allclose(y_long_fast, y_long_stream, atol=1e-4)

    # Exact backward gradient parity against explicit sequential _delta_step loop
    x_fast = x_long.detach().clone().requires_grad_(True)
    loss_fast = (blk(x_fast) ** 2).sum()
    grads_fast = torch.autograd.grad(loss_fast, [x_fast] + list(blk.parameters()))

    x_seq = x_long.detach().clone().requires_grad_(True)
    h_in = blk.norm(x_seq)
    u_seq = F.silu(blk.conv1d(F.pad(h_in.transpose(1, 2), (blk.kernel_size - 1, 0))).transpose(1, 2))
    s_seq = x_seq.new_zeros(2, blk.num_heads, blk.head_dim, blk.head_dim)
    ys_seq = []
    for t in range(85):
        yt, s_seq = blk._delta_step(u_seq[:, t], s_seq)
        ys_seq.append(yt)
    y_seq = x_seq + blk.drop(blk.o_proj(torch.stack(ys_seq, dim=1)))
    loss_seq = (y_seq ** 2).sum()
    grads_seq = torch.autograd.grad(loss_seq, [x_seq] + list(blk.parameters()))

    for gf, gs in zip(grads_fast, grads_seq):
        assert torch.allclose(gf, gs, atol=1e-4)

    # Full CrossChunkDualStateSSMRefiner with GatedDeltaNet (M9) + Ego/Allo Decoupling (M10)
    cfg = SSMRefinerConfig(
        enabled=True,
        hidden_dim=64,
        num_layers=2,
        use_gated_deltanet=True,
        deltanet_num_heads=4,
        deltanet_head_dim=16,
        use_spatial_n2n=True,
        n2n_k_neighbors=4,
        num_virtual_tracks=4,
        enable_ego_allo_decoupling=True,
    )
    model = CrossChunkDualStateSSMRefiner(cfg)
    loss_fn = Tier2RefinerLoss(cfg)
    feats = torch.randn(1, 6, 20, 12)
    raw = torch.randn(1, 6, 20, 3)
    gt = raw + 0.1
    vis = torch.ones(1, 6, 20)
    pred = model(feats, raw, refresh_tracks_3d=raw)
    loss, _ = loss_fn(pred, gt, vis, vis, zbuf_diff=feats[..., 3])
    loss.backward()
    assert torch.isfinite(loss)
    assert model.ego_logz_head is not None and model.ego_logz_head.weight.grad is not None


def test_m11_periodic_roll_aug_and_ajrd_metric(tmp_path: Path):
    np.random.seed(0)
    n, t = 8, 64
    raw = np.zeros((n, t, 3), dtype=np.float32)
    gt = np.zeros((n, t, 3), dtype=np.float32)
    np.savez_compressed(
        tmp_path / "seq.npz",
        features=np.ones((n, t, 12), dtype=np.float16),
        raw_3d=raw,
        ref_3d=raw,
        gt_3d=gt,
        gt_2d=np.zeros((n, t, 2), dtype=np.float32),
        gt_vis=np.ones((n, t), dtype=np.float32),
        valid=np.ones((n, t), dtype=np.float32),
        seam_mask=np.zeros((t,), dtype=np.float32),
    )
    ds = CachedTier2TrackDataset(
        tmp_path, seq_len=64, group_size=4, augment_periodic_roll=True, aug_occl_prob=1.0, aug_min_occl=16, aug_max_occl=24
    )
    sample = ds[0]
    assert torch.isfinite(sample["raw_3d"]).all()
    assert float(sample["raw_3d"].abs().sum().item()) > 0.0  # drifted inputs
    assert float(sample["gt_3d"].abs().sum().item()) == 0.0  # untouched clean GT

    # AJRD metric test: track occluded at frames [2..4], reappearing [5..9]
    gt_3d = np.ones((2, 10, 3), dtype=np.float32)
    gt_vis = np.ones((2, 10), dtype=bool)
    gt_vis[:, 2:5] = False
    res_perf = compute_ajrd_metrics(gt_3d, gt_vis.astype(np.float32), gt_3d, gt_vis, min_occl_gap=1)
    assert res_perf["ajrd_3d"] == 1.0 and res_perf["num_redetect_tracks"] == 2
    bad_vis = np.zeros((2, 10), dtype=np.float32)
    res_miss = compute_ajrd_metrics(gt_3d, bad_vis, gt_3d, gt_vis, min_occl_gap=1)
    assert res_miss["ajrd_3d"] == 0.0


def test_target_surface_row_routes_through_streaming_inference():
    from contextlib import ExitStack
    from unittest.mock import patch

    images = torch.zeros(8, 3, 32, 32)
    queries = np.array([[12., 11.], [18., 20.]], dtype=np.float32)
    frames = np.array([0, 3])
    cfg = load_config(ROOT / "configs/ablations/row5g_target_surface.yaml")
    baseline_cfg = load_config(ROOT / "configs/ablations/row5g_asymstream_pose_gcr.yaml")
    results = []
    with ExitStack() as device:
        if not torch.cuda.is_available():
            # Only redirect the production pipeline's CUDA placement for this CPU mock.
            make_tensor = torch.tensor
            def tensor_on_cpu(*args, **kwargs):
                if kwargs.get("device") == "cuda":
                    kwargs["device"] = "cpu"
                return make_tensor(*args, **kwargs)
            device.enter_context(patch.object(torch, "tensor", tensor_on_cpu))
            device.enter_context(patch.object(torch.Tensor, "cuda", lambda tensor, *args, **kwargs: tensor))
        for settings in (baseline_cfg, cfg):
            torch.manual_seed(1201)
            results.append(AsymStreamPi4Pipeline(_MockAdapter(), settings).run(images, queries, frames))
        static = load_config(ROOT / "configs/ablations/row5g_po_static_visibility.yaml")
        torch.manual_seed(1201)
        static_output = AsymStreamPi4Pipeline(_MockAdapter(), static).run(images, queries, frames)
        static.tracker.use_target_surface_anchor = True
        # Force a measurable coordinate change to detect leakage into the frozen readout.
        def change_depth(tracks, *args):
            changed = tracks.copy()
            changed[..., 2] += 0.75
            return changed, {"supported": 1, "switched": 1}
        with patch("asymstream_pi4.pipelines.streaming_pipeline.select_surface_tracks", change_depth):
            torch.manual_seed(1201)
            both = AsymStreamPi4Pipeline(_MockAdapter(), static).run(images, queries, frames)
        np.testing.assert_array_equal(static_output.visibility, both.visibility)
        np.testing.assert_array_equal(static_output.tracks_3d[..., 2] + .75, both.tracks_3d[..., 2])
    baseline, surface = results
    assert "target_surface_anchor" not in baseline.extra
    assert "target_surface_anchor" in surface.extra
    np.testing.assert_array_equal(surface.tracks_2d, baseline.tracks_2d)
    np.testing.assert_array_equal(surface.visibility, baseline.visibility)
    np.testing.assert_array_equal(surface.tracks_3d[np.arange(2), frames], baseline.tracks_3d[np.arange(2), frames])


def test_legacy_configs_keep_new_switches_off_and_mock_full_pipeline_e2e():
    # Guarantee active evaluation & published row3-row6 configs remain untouched
    for rel in (
        "configs/ablations/row3_masked_sim3.yaml",
        "configs/ablations/row4_hybrid_window.yaml",
        "configs/ablations/row5_asymstream_tier1.yaml",
        "configs/ablations/row6_asymstream_tier2.yaml",
    ):
        cfg = load_config(ROOT / rel)
        assert cfg.gcr.enabled is False
        assert cfg.gcr.use_surprise_trigger is False
        assert cfg.asym_kv.inject_static_trajectory_bank is False
        assert cfg.asym_kv.enable_fastvggt_token_merge is False
        assert cfg.asym_kv.enable_high_dyn_twopass is False
        assert cfg.sim3.enable_salad_scale_anchor is False
        assert cfg.sim3.enable_triplet_loop_check is False
        assert cfg.tracker.enable_multi_template_memory is False
        assert cfg.tracker.enable_zbuf_candidate_rerank is False
        assert cfg.ssm_refiner.use_gated_deltanet is False
        assert cfg.ssm_refiner.enable_ego_allo_decoupling is False

    # Load all modular wave configs cleanly and verify all flags together in mock E2E run
    cfg_all = load_config(
        ROOT / "configs/ablations/row5f_asymstream_wave3_trackon2.yaml",
        overrides=[
            "window.w_max=16",
            "window.k_static=2",
            "window.k_dynamic=2",
            "window.overlap=2",
            "window.chunk_new=6",
            "gcr.interval_chunks=2",
            "gcr.min_chunks_to_trigger=2",
            "gcr.min_gap_chunks=1",
            "gcr.surprise_thresh=0.01",
            "ssm_refiner.enabled=true",
            "ssm_refiner.hidden_dim=32",
            "ssm_refiner.num_layers=1",
            "ssm_refiner.use_gated_deltanet=true",
            "ssm_refiner.deltanet_num_heads=4",
            "ssm_refiner.deltanet_head_dim=8",
            "ssm_refiner.enable_ego_allo_decoupling=true",
            "ssm_refiner.n2n_k_neighbors=2",
            "ssm_refiner.num_virtual_tracks=2",
        ],
    )
    assert load_config(ROOT / "configs/ablations/row6b_asymstream_tier2_deltanet.yaml").ssm_refiner.use_gated_deltanet

    ssm = CrossChunkDualStateSSMRefiner(cfg_all.ssm_refiner).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    pipe = AsymStreamPi4Pipeline(_MockAdapter(), cfg_all, ssm_refiner=ssm)  # type: ignore[arg-type]
    imgs = torch.rand((24, 3, 32, 32))
    q_pts = np.array([[8.0, 8.0], [20.0, 20.0], [16.0, 24.0]], dtype=np.float32)
    q_frames = np.array([0, 0, 10], dtype=np.int64)

    out = pipe.run(imgs, query_points_2d=q_pts, query_frames=q_frames)
    assert out.camera_poses.shape == (24, 4, 4) and np.isfinite(out.camera_poses).all()
    assert out.depths.shape == (24, 32, 32) and np.isfinite(out.depths).all()
    assert out.tracks_3d is not None and out.tracks_3d.shape == (3, 24, 3)
    for qi, qf in enumerate(q_frames):
        assert np.isfinite(out.tracks_3d[qi, int(qf) :]).all()
    assert out.extra is not None
    assert int(out.extra["gcr_triggers"]) >= 1
    assert int(out.extra["twopass_triggers"]) >= 1


def test_sparse_first_gpu_track_lifting_matches_dense_pi4():
    from asymstream_pi4.geometry.sim3_stitcher import Sim3Transform
    from asymstream_pi4.pipelines.baselines import _sample_and_lift_sparse_tracks_gpu, _sample_dense_tracks

    torch.manual_seed(21)
    t_len, h, w = 6, 32, 48
    dense_2d = torch.stack(
        (
            torch.linspace(2.0, w - 3.0, w).view(1, 1, w).expand(t_len, h, w),
            torch.linspace(2.0, h - 3.0, h).view(1, h, 1).expand(t_len, h, w),
        ),
        dim=-1,
    ) + 0.15 * torch.randn(t_len, h, w, 2)
    dense_2d[:, 10, 10, 0] = w + 5.0  # force track at (10, 10) out-of-bounds -> NaN after lift
    dense_2d[:, 10, 10, 1] = h + 5.0
    dense_vis = torch.rand(t_len, h, w)
    dense_conf = torch.rand(t_len, h, w)
    local_pts = torch.randn(1, t_len, h, w, 3)
    local_pts[..., 2] = local_pts[..., 2].abs() + 1.0
    c2w = torch.eye(4).view(1, 1, 4, 4).repeat(1, t_len, 1, 1)
    c2w[0, :, :3, 3] = torch.linspace(0.0, 0.5, t_len).unsqueeze(-1)
    mscale = torch.tensor([1.75], dtype=torch.float32)

    q_pts = np.array([[5.4, 8.2], [22.1, 17.6], [40.3, 25.0], [10.0, 10.0]], dtype=np.float32)
    sim3 = Sim3Transform(scale=1.2, rotation=np.eye(3), translation=np.array([0.3, -0.2, 0.1]))

    # Dense reference (mirroring Pi4.lift_tracks + _sample_dense_tracks)
    c2w_d = c2w[0]
    world_dense = (
        torch.einsum("tij,thwj->thwi", c2w_d[:, :3, :3], local_pts[0])
        + c2w_d[:, None, None, :3, 3]
    ) * mscale.view(1, 1, 1, 1)
    # Use sampled coords for exact grid_sample comparability inside reference
    s2d_d, _, _, _ = _sample_dense_tracks(
        dense_2d.numpy(), world_dense.numpy(), dense_vis.numpy(), dense_conf.numpy(), q_pts
    )
    ref_world = []
    for n in range(len(q_pts)):
        # Sample world_dense indirectly via local_pts at s2d_d (same bilinear steps)
        u, v = torch.from_numpy(s2d_d[n, :, 0]), torch.from_numpy(s2d_d[n, :, 1])
        gx = (u + 0.5) * (2.0 / w) - 1.0
        gy = (v + 0.5) * (2.0 / h) - 1.0
        g = torch.stack((gx, gy), dim=-1).view(t_len, 1, 1, 2)
        lp = torch.nn.functional.grid_sample(local_pts[0].permute(0, 3, 1, 2), g, align_corners=False)[
            :, :, 0, 0
        ]
        w_n = (torch.einsum("tij,tj->ti", c2w_d[:, :3, :3], lp) + c2w_d[:, :3, 3]) * mscale
        inside = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
        w_n[~inside] = float("nan")
        ref_world.append(sim3.apply_points(w_n.numpy()))
    ref_s3d = np.stack(ref_world, axis=0)

    s2d_fast, s3d_fast, svis_fast, sconf_fast = _sample_and_lift_sparse_tracks_gpu(
        dense_2d, dense_vis, dense_conf, local_pts, c2w, mscale, q_pts, sim3=sim3
    )
    assert np.allclose(s2d_fast, s2d_d, atol=1e-4)
    assert np.isnan(s3d_fast[3]).all()
    assert np.allclose(s3d_fast[:3], ref_s3d[:3], atol=1e-4)
    assert np.isfinite(svis_fast).all() and np.isfinite(sconf_fast).all()


def test_tier2_streaming_chunk_parity_ssm_and_deltanet():
    """O(1)-VRAM chunked forward_streaming must exactly match full-sequence forward for SSM & GatedDeltaNet."""
    for use_deltanet in (False, True):
        torch.manual_seed(101 + int(use_deltanet))
        cfg = SSMRefinerConfig(
            enabled=True,
            hidden_dim=32,
            state_dim=16,
            num_layers=2,
            dropout=0.0,
            use_mamba_if_available=False,
            use_spatial_n2n=True,
            n2n_k_neighbors=4,
            num_virtual_tracks=4,
            causal=True,
            use_gated_deltanet=use_deltanet,
            deltanet_num_heads=4,
            deltanet_head_dim=8,
            enable_ego_allo_decoupling=use_deltanet,
        )
        refiner = CrossChunkDualStateSSMRefiner(cfg).eval()
        # Non-zero head weights so delta, alpha, vis_head all actively exercise streaming parity
        for p in refiner.parameters():
            if p.ndim >= 2 and float(p.abs().max()) == 0.0:
                torch.nn.init.normal_(p, std=0.05)

        n_pts, t_len = 12, 115  # 115 is not a multiple of chunk_size=37 or deltanet chunk=32
        feats = torch.randn(n_pts, t_len, 12)
        feats[..., 4:8] = feats[..., 4:8].sigmoid()
        feats[..., 8] = (torch.arange(t_len) % 30 == 0).float().view(1, t_len).expand(n_pts, -1)
        raw_3d = torch.randn(n_pts, t_len, 3)
        ref_3d = raw_3d + 0.1 * torch.randn_like(raw_3d)
        vis_prior = torch.rand(n_pts, t_len).clamp(0.05, 0.95)

        with torch.no_grad():
            full = refiner(feats, raw_3d, refresh_tracks_3d=ref_3d, vis_prior=vis_prior)
            stream = refiner.forward_streaming(
                feats,
                raw_3d,
                refresh_tracks_3d=ref_3d,
                vis_prior=vis_prior,
                chunk_size=37,
                device=torch.device("cpu"),
            )

        assert torch.allclose(full["refined_tracks_3d"], stream["refined_tracks_3d"], atol=1e-4)
        assert torch.allclose(full["vis_logit"], stream["vis_logit"], atol=1e-4)
        assert torch.allclose(full["visibility"], stream["visibility"], atol=1e-4)


def test_tier2_vis_prior_fusion_protects_reappearance_and_zbuf():
    """Passing Tier-1 vis_prior must preserve confident reappearance even under low dino_cos, while reacting to Z-buffer occlusion."""
    cfg = SSMRefinerConfig(
        enabled=True,
        hidden_dim=16,
        state_dim=8,
        num_layers=1,
        dropout=0.0,
        use_mamba_if_available=False,
        use_spatial_n2n=False,
        causal=True,
        zbuffer_tau=0.10,
    )
    refiner = CrossChunkDualStateSSMRefiner(cfg).eval()
    # Force Tier-2 vis_head to emit strong occlusion signal (-3.0) to test gating response
    torch.nn.init.constant_(refiner.vis_head.bias, -3.0)

    n_pts, t_len = 2, 16
    feats_clear = torch.zeros(n_pts, t_len, 12)
    feats_clear[..., 3] = 0.0    # on surface (zbuf_diff = 0)
    feats_clear[..., 6] = 0.35   # low dino_cos after viewpoint/appearance change
    raw_3d = torch.ones(n_pts, t_len, 3)
    vis_prior = torch.full((n_pts, t_len), 0.92)  # confident Tier-1 reappearance

    feats_occl = feats_clear.clone()
    feats_occl[..., 3] = 0.60    # 0.60m behind reconstructed foreground surface

    with torch.no_grad():
        out_clear = refiner(feats_clear, raw_3d, vis_prior=vis_prior)
        out_occl = refiner(feats_occl, raw_3d, vis_prior=vis_prior)
        out_no_prior = refiner(feats_clear, raw_3d, vis_prior=None)

    # Clear surface reappearance stays confidently visible (> 0.65) instead of collapsing like out_no_prior
    assert float(out_clear["visibility"].mean()) > 0.65
    assert float(out_no_prior["visibility"].mean()) < 0.15
    # Physical Z-buffer occlusion significantly reduces fused visibility
    assert float(out_occl["visibility"].mean()) < float(out_clear["visibility"].mean()) - 0.35


def test_row5g_pose_anchored_gcr_mock_e2e():
    """End-to-end mock pipeline run for row5g (Pose-Anchored GCR + Clean Sim3) & row6d (+ O(1) Tier-2 SSM)."""
    cfg_6d = load_config(
        ROOT / "configs/ablations/row6d_asymstream_gcr_ssm.yaml",
        overrides=[
            "window.w_max=16",
            "window.k_static=2",
            "window.k_dynamic=2",
            "window.overlap=2",
            "window.chunk_new=6",
            "gcr.max_keyframes=12",
            "gcr.interval_chunks=2",
            "gcr.min_chunks_to_trigger=2",
            "gcr.min_gap_chunks=1",
            "ssm_refiner.hidden_dim=32",
            "ssm_refiner.num_layers=1",
            "ssm_refiner.n2n_k_neighbors=2",
            "ssm_refiner.num_virtual_tracks=2",
            "ssm_refiner.checkpoint=null",
        ],
    )
    assert cfg_6d.gcr.use_pose_anchored_gcr is True
    assert cfg_6d.sim3.inverse_depth_weighting is True
    assert cfg_6d.sim3.pose_consistency_weight > 0.0
    assert cfg_6d.sim3.blend_overlap_poses is True

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ssm = CrossChunkDualStateSSMRefiner(cfg_6d.ssm_refiner).to(dev).eval()
    pipe = AsymStreamPi4Pipeline(_MockAdapter(), cfg_6d, ssm_refiner=ssm)  # type: ignore[arg-type]
    imgs = torch.rand((24, 3, 32, 32))
    q_pts = np.array([[8.0, 8.0], [20.0, 20.0], [16.0, 24.0]], dtype=np.float32)
    q_frames = np.array([0, 0, 10], dtype=np.int64)

    out = pipe.run(imgs, query_points_2d=q_pts, query_frames=q_frames)
    assert out.camera_poses.shape == (24, 4, 4) and np.isfinite(out.camera_poses).all()
    assert out.depths.shape == (24, 32, 32) and np.isfinite(out.depths).all()
    assert out.tracks_3d is not None and out.tracks_3d.shape == (3, 24, 3)
    for qi, qf in enumerate(q_frames):
        assert np.isfinite(out.tracks_3d[qi, int(qf) :]).all()
    assert out.visibility is not None and out.visibility.shape == (3, 24) and np.isfinite(out.visibility).all()
    assert out.extra is not None and int(out.extra["gcr_triggers"]) >= 1
    assert "seam_flags" in out.extra
    sf = np.asarray(out.extra["seam_flags"])
    assert sf.shape == (24,) and float(sf.sum()) >= 1.0


def test_row5h_multi_kf_gauge_motion_kcenter_and_focal_mock_e2e():
    """End-to-end mock pipeline run for row5h (multi-kf gauge + motion/k-center GCR + focal stabilizer)."""
    cfg_5h = load_config(
        ROOT / "configs/ablations/row5h_focal_surface.yaml",
        overrides=[
            "window.w_max=16",
            "window.k_static=2",
            "window.k_dynamic=2",
            "window.overlap=2",
            "window.chunk_new=6",
            "gcr.max_keyframes=12",
            "gcr.interval_chunks=2",
            "gcr.min_chunks_to_trigger=2",
            "gcr.min_gap_chunks=1",
        ],
    )
    assert cfg_5h.gcr.multi_keyframe_gauge is True
    assert cfg_5h.gcr.use_motion_kcenter_keyframes is True
    assert cfg_5h.tracker.stabilize_shared_focal is True
    assert cfg_5h.tracker.use_target_surface_anchor is True

    pipe = AsymStreamPi4Pipeline(_MockAdapter(), cfg_5h)  # type: ignore[arg-type]
    imgs = torch.rand((24, 3, 32, 32))
    q_pts = np.array([[8.0, 8.0], [20.0, 20.0], [16.0, 24.0]], dtype=np.float32)
    q_frames = np.array([0, 0, 10], dtype=np.int64)

    out = pipe.run(imgs, query_points_2d=q_pts, query_frames=q_frames)
    assert out.camera_poses.shape == (24, 4, 4) and np.isfinite(out.camera_poses).all()
    assert out.depths.shape == (24, 32, 32) and np.isfinite(out.depths).all()
    assert out.tracks_3d is not None and out.tracks_3d.shape == (3, 24, 3)
    for qi, qf in enumerate(q_frames):
        assert np.isfinite(out.tracks_3d[qi, int(qf) :]).all()
    assert out.extra is not None and int(out.extra["gcr_triggers"]) >= 1
    assert "focal_stabilizer" in out.extra and out.extra["focal_stabilizer"]["fx"] > 0.0
    assert "target_surface_anchor" in out.extra
