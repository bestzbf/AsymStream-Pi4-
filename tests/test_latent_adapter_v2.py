"""Unit tests for Phase 2: Multi-Domain Basin-Conditioned LatentAdapter v2."""

from __future__ import annotations

from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
import pytest
import torch

from asymstream_pi4.config import LatentAdapterConfig, load_config
from asymstream_pi4.datasets.mugen_h5 import (
    DomainSpec,
    MugenH5MultiDomainSampler,
    crop_and_resize_rgbd,
    invert_w2c_to_canonical_c2w,
)
from asymstream_pi4.models.latent_adapter import LatentRecurrentCrossChunkAdapter
from scripts.train_latent_adapter_v2 import compute_streaming_adapter_v2_loss


def test_latent_adapter_v2_zero_init_exact_identity_and_spatial_pool():
    cfg = LatentAdapterConfig(
        enabled=True,
        num_slots=32,
        mem_dim=128,
        num_heads=4,
        start_loop=10,
        end_loop=15,
        residual_scale_max=0.25,
        spatial_grid_pool=2,
        skip_first_chunk=True,
        reset_on_basin_close=True,
        basin_reset_blend=1.0,
    )
    adapter = LatentRecurrentCrossChunkAdapter(cfg, hidden_dim=64)
    state = adapter.init_scene_state(batch_size=1)
    assert state.shape == (1, 32, 128)

    # 2 frames, 5 register + 4x6 = 24 patches = 29 tokens
    frames, gh, gw = 2, 4, 6
    tok_cnt = 5 + gh * gw
    feats = torch.randn(1, frames * tok_cnt, 64)

    # Zero-init exact identity across all injected loops
    for loop_i in range(10, 16):
        out, d_loss = adapter.read_at_loop(loop_i, feats, state, frames=frames, token_count=tok_cnt)
        assert float((out - feats).abs().max().item()) == 0.0
        assert float(d_loss.item()) == 0.0

    # Spatial 2x2 static-weighted state update works and updates state cleanly
    geom = torch.randn(1, frames, tok_cnt, 64)
    static_w = torch.rand(1, frames, gh * gw)
    next_state = adapter.update_state(state, geom, static_patch_weights=static_w, grid_hw=(gh, gw))
    assert next_state.shape == state.shape
    assert torch.isfinite(next_state).all()
    assert float((next_state - state).abs().max().item()) > 1e-4

    # Basin reset (full and partial blend)
    reset_full = adapter.reset_state(next_state, blend=1.0)
    assert float((reset_full - state).abs().max().item()) == 0.0
    reset_half = adapter.reset_state(next_state, blend=0.5)
    assert float((reset_half - 0.5 * (next_state + state)).abs().max().item()) < 1e-6


def test_latent_adapter_v2_gradient_flows_from_chunk_read_to_writer_and_init_state():
    cfg = LatentAdapterConfig(
        enabled=True,
        num_slots=16,
        mem_dim=64,
        num_heads=4,
        start_loop=14,
        end_loop=15,
        residual_scale_max=0.25,
        spatial_grid_pool=2,
        skip_first_chunk=True,
    )
    adapter = LatentRecurrentCrossChunkAdapter(cfg, hidden_dim=32)

    # Chunk 0 frozen geom -> update_state -> S1 -> read at chunk 1 -> non-zero gate grad at step 1
    s0 = adapter.init_scene_state(batch_size=1)
    geom0 = torch.randn(1, 3, 5 + 16, 32)  # detached frozen chunk 0
    s1 = adapter.update_state(s0, geom0, grid_hw=(4, 4))

    feats1 = torch.randn(1, 3 * (5 + 16), 32)
    out1, _ = adapter.read_at_loop(14, feats1, s1, frames=3, token_count=21)
    # Perturb gates slightly off 0 for step 2 check of writer grads, first check gate grad at exact 0
    loss0 = (out1 * torch.randn_like(out1)).sum()
    loss0.backward()
    assert adapter.read_blocks["14"].gate_reg.grad is not None
    assert float(adapter.read_blocks["14"].gate_reg.grad.abs().item()) > 0.0
    assert float(adapter.read_blocks["14"].gate_patch.grad.abs().item()) > 0.0

    # Once gate moves off 0, gradients flow all the way through S1 into writer & init_state!
    adapter.zero_grad()
    with torch.no_grad():
        adapter.read_blocks["14"].gate_reg.fill_(0.1)
        adapter.read_blocks["14"].gate_patch.fill_(0.1)
    s0_b = adapter.init_scene_state(batch_size=1)
    s1_b = adapter.update_state(s0_b, geom0, grid_hw=(4, 4))
    out1_b, _ = adapter.read_at_loop(14, feats1, s1_b, frames=3, token_count=21)
    loss1 = out1_b.pow(2).mean()
    loss1.backward()
    assert adapter.init_state.grad is not None and float(adapter.init_state.grad.abs().max().item()) > 0.0
    assert adapter.quad_proj is not None and adapter.quad_proj.weight.grad is not None
    assert float(adapter.quad_proj.weight.grad.abs().max().item()) > 0.0


def test_v2_loss_exact_scale_invariance():
    """Multiplying ALL GT poses & GT depths by 100.0 must leave v2 loss strictly invariant."""
    torch.manual_seed(0)

    def make_traj(n: int, scale: float, noise: float = 0.0) -> torch.Tensor:
        poses = torch.eye(4).unsqueeze(0).repeat(n, 1, 1)
        t = torch.linspace(0, 1, n)
        poses[:, 0, 3] = t * scale + noise * torch.randn(n) * scale
        poses[:, 1, 3] = 0.2 * torch.sin(3.0 * t) * scale
        poses[:, 2, 3] = 0.1 * t * scale
        return poses

    gt_full = make_traj(60, scale=2.0)
    pred_full = make_traj(60, scale=1.3, noise=0.02)
    chunks = [list(range(0, 24)), list(range(16, 40)), list(range(32, 56))]

    gt_chunks = [gt_full[c] for c in chunks]
    pred_chunks = [pred_full[c].clone().requires_grad_(True) for c in chunks]
    # Add deliberate scale drift on chunk 2
    pred_chunks[2] = pred_chunks[2].detach().clone()
    pred_chunks[2][:, :3, 3] *= 1.15
    pred_chunks[2].requires_grad_(True)

    gt_d = [torch.full((4, 16, 16), 3.0 + 0.5 * k) for k in range(3)]
    pred_d = [torch.full((4, 16, 16), 1.5 + 0.3 * k, requires_grad=True) for k in range(3)]
    ov_prev = [None, pred_d[0][-1], pred_d[1][-1]]
    ov_cur = [None, pred_d[1][0], pred_d[2][0]]
    regs = [torch.tensor(0.01) for _ in range(3)]

    loss_a, m_a = compute_streaming_adapter_v2_loss(
        pred_chunks,
        gt_chunks,
        chunk_overlap_len=8,
        chunk_pred_depths=pred_d,
        chunk_gt_depths=gt_d,
        chunk_ov_pred_depths_prev=ov_prev,
        chunk_ov_pred_depths_cur=ov_cur,
        delta_reg_losses=regs,
        active_chunk_mask=[False, True, True],
    )

    # Scale ALL GT poses & GT depths by 100x!
    gt_chunks_100 = []
    for g in gt_chunks:
        g2 = g.clone()
        g2[:, :3, 3] *= 100.0
        gt_chunks_100.append(g2)
    gt_d_100 = [d * 100.0 for d in gt_d]

    loss_b, m_b = compute_streaming_adapter_v2_loss(
        pred_chunks,
        gt_chunks_100,
        chunk_overlap_len=8,
        chunk_pred_depths=pred_d,
        chunk_gt_depths=gt_d_100,
        chunk_ov_pred_depths_prev=ov_prev,
        chunk_ov_pred_depths_cur=ov_cur,
        delta_reg_losses=regs,
        active_chunk_mask=[False, True, True],
    )

    for key in ("loss", "intra_rot", "intra_trans", "cross_scale", "cross_pose", "depth", "ov_depth"):
        assert abs(m_a[key] - m_b[key]) < 1e-4, f"{key} not scale-invariant: {m_a[key]} vs {m_b[key]}"
    loss_a.backward()
    assert pred_chunks[1].grad is not None and pred_chunks[2].grad is not None


def test_mugen_h5_waymo_stride5_w2c_inversion_and_rot_filter(tmp_path: Path):
    h5_path = tmp_path / "waymo_synth.h5"
    t_cam = 80
    n_cams = 5
    total = t_cam * n_cams

    # Build 5 smooth interleaved cameras (each rotated 72 deg apart!) stored as w2c
    w2c = np.zeros((total, 4, 4), dtype=np.float32)
    for t in range(t_cam):
        for c in range(n_cams):
            yaw = np.radians(c * 72.0 + t * 0.5)
            R_c2w = np.array(
                [[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]],
                dtype=np.float64,
            )
            pos = np.array([0.5 * t, 0.0, 0.0], dtype=np.float64)
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :3] = R_c2w
            c2w[:3, 3] = pos
            w2c[t * n_cams + c] = np.linalg.inv(c2w).astype(np.float32)

    # Naive stride=1 MUST be rejected (72 deg jump!)
    assert invert_w2c_to_canonical_c2w(w2c[:40], max_rot_deg=25.0) is None
    # De-interleaved stride=5 MUST pass and canonicalize to frame 0 = I
    c2w_cam0 = invert_w2c_to_canonical_c2w(w2c[0::5], max_rot_deg=25.0)
    assert c2w_cam0 is not None
    assert np.allclose(c2w_cam0[0], np.eye(4), atol=1e-5)
    assert abs(float(np.linalg.norm(c2w_cam0[-1, :3, 3])) - 0.5 * (t_cam - 1)) < 1e-3

    # Write synthetic HDF5 and sample with MugenH5MultiDomainSampler
    with h5py.File(h5_path, "w") as f:
        sc = f.create_group("train/scene_000")
        sc.create_dataset("images", data=np.zeros((total, 64, 64, 3), dtype=np.uint8))
        sc.create_dataset("depths", data=np.full((total, 64, 64), 5.0, dtype=np.float32))
        sc.create_dataset("extrinsics", data=w2c)

    spec = DomainSpec(name="waymo", kind="mugen_h5", path=str(h5_path), split="train", cam_stride=5, temp_strides=(1,))
    sampler = MugenH5MultiDomainSampler(
        [spec], num_chunks=3, chunk_new=16, overlap=4, target_hw_choices=((48, 64),), depth_samples_per_chunk=4
    )
    clip = sampler.sample_train_clip()
    assert clip.rgb_tensor.shape == (52, 3, 48, 64)
    assert clip.gt_depths is not None and clip.gt_depths.shape == (52, 48, 64)
    # Selective depth read populates every supervised frame (chunk endpoints + interior + overlap midpoints)
    nz_frames = (clip.gt_depths.mean(axis=(1, 2)) > 0.0).sum()
    assert nz_frames >= 8
    assert np.allclose(clip.gt_depths[clip.gt_depths > 0.0], 5.0)
    assert len(clip.chunks) == 3
    sampler.close()


def test_row7c_config_loads_cleanly():
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/ablations/row7c_row5m_latent_v2.yaml")
    assert cfg.name == "row7c_row5m_latent_v2"
    assert cfg.gcr.enable_hierarchical_basins is True
    assert cfg.sim3.enable_online_incremental_pgo is True
    assert cfg.latent_adapter.enabled is True
    assert cfg.latent_adapter.spatial_grid_pool == 2
    assert cfg.latent_adapter.skip_first_chunk is True
    assert cfg.latent_adapter.reset_on_basin_close is True
    assert cfg.latent_adapter.start_loop == 10
    assert cfg.latent_adapter.end_loop == 15
