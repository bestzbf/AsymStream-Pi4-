"""CPU unit tests for Route B O(1) LatentRecurrentCrossChunkAdapter & Route A diagnostic configs."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.config import AsymKVConfig, LatentAdapterConfig, load_config
from asymstream_pi4.models.latent_adapter import LatentRecurrentCrossChunkAdapter
from asymstream_pi4.pi4_adapter import FrozenPi4Adapter
from scripts.train_latent_adapter import compute_streaming_adapter_loss


class _TinyBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc = nn.Linear(dim, dim)

    def forward(self, x, positions=None, gates=None):
        return x + 0.05 * torch.tanh(self.fc(x))


class _TinyGates(nn.Module):
    def __init__(self, steps: int):
        super().__init__()
        self.register_buffer("encoding", torch.zeros(steps, 4))

    def forward(self, step: int, batch_size: int):
        return None


class _TinyGeoDecoder(nn.Module):
    def __init__(self, dim: int = 32, steps: int = 6):
        super().__init__()
        self.register_tokens = nn.Parameter(torch.randn(1, 1, 5, dim) * 0.1)
        self.frame_block = _TinyBlock(dim)
        self.global_block = _TinyBlock(dim)
        self.readout = _TinyBlock(dim)
        self.frame_gates = _TinyGates(steps)
        self.global_gates = _TinyGates(steps)


class _TinyCameraHead(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.proj = nn.Linear(dim, 3)

    def forward(self, geometry: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        t_len = geometry.shape[0]
        trans = self.proj(geometry.mean(dim=1))
        eye = torch.eye(4, device=geometry.device, dtype=geometry.dtype).unsqueeze(0).repeat(t_len, 1, 1)
        eye[:, :3, 3] = trans
        return eye


class _TinyPi4(nn.Module):
    def __init__(self, dim: int = 32, steps: int = 6):
        super().__init__()
        self.dim = dim
        self.enc_proj = nn.Linear(3, dim)
        self.geometry_decoder = _TinyGeoDecoder(dim=dim, steps=steps)
        self.camera_head = _TinyCameraHead(dim=dim)
        self.tracker = nn.Module()
        self.tracker.head = nn.Module()
        self.tracker.head.supports_device_buffers = False
        self.tracker.head.supports_sparse_readout = False

    def encoder(self, imgs: torch.Tensor) -> torch.Tensor:
        # imgs: [T, 3, H, W] -> [T, (H/16)*(W/16), dim]
        t_len, _, h, w = imgs.shape
        hp, wp = h // 16, w // 16
        pooled = torch.nn.functional.avg_pool2d(imgs, 16, stride=16)  # [T, 3, hp, wp]
        flat = pooled.permute(0, 2, 3, 1).reshape(t_len, hp * wp, 3)
        return self.enc_proj(flat)


def _dummy_positions(n_frames: int, hp: int, wp: int, device: torch.device) -> torch.Tensor:
    return torch.zeros(n_frames, 5 + hp * wp, 2, device=device)


def test_latent_adapter_exact_zero_init_identity() -> None:
    torch.manual_seed(0)
    cfg = LatentAdapterConfig(enabled=True, num_slots=8, mem_dim=16, num_heads=4, start_loop=4, end_loop=5)
    adapter = LatentRecurrentCrossChunkAdapter(cfg, hidden_dim=32)
    state = adapter.init_scene_state(batch_size=1)
    feats = torch.randn(1, 3 * 9, 32)
    out, reg = adapter.read_at_loop(4, feats, state, frames=3, token_count=9)
    assert float((out - feats).abs().max().item()) == 0.0
    assert float(reg.item()) == 0.0


def test_latent_adapter_static_gated_state_update_and_o1_shape() -> None:
    torch.manual_seed(1)
    cfg = LatentAdapterConfig(enabled=True, num_slots=12, mem_dim=24, num_heads=4, start_loop=4, end_loop=5)
    adapter = LatentRecurrentCrossChunkAdapter(cfg, hidden_dim=32)
    s0 = adapter.init_scene_state(batch_size=1)
    assert tuple(s0.shape) == (1, 12, 24)

    geom_chunk = torch.randn(1, 6, 5 + 16, 32)
    # Zero out patches 8..15 as dynamic foreground, confirm static weighting changes state differently
    w_static_a = torch.cat((torch.ones(1, 6, 8), torch.zeros(1, 6, 8)), dim=-1)
    w_static_b = torch.cat((torch.zeros(1, 6, 8), torch.ones(1, 6, 8)), dim=-1)
    s1_a = adapter.update_state(s0, geom_chunk, static_patch_weights=w_static_a)
    s1_b = adapter.update_state(s0, geom_chunk, static_patch_weights=w_static_b)
    assert tuple(s1_a.shape) == (1, 12, 24)
    assert float((s1_a - s1_b).abs().max().item()) > 1e-4

    # Repeated chunks keep strictly constant O(1) state shape
    s_cur = s1_a
    for _ in range(10):
        s_cur = adapter.update_state(s_cur, torch.randn(1, 4, 5 + 16, 32))
    assert tuple(s_cur.shape) == (1, 12, 24)
    assert torch.isfinite(s_cur).all()


def test_latent_adapter_tbptt_gradients_only_update_adapter_not_frozen_pi4() -> None:
    torch.manual_seed(7)
    tiny_pi4 = _TinyPi4(dim=32, steps=6)
    frozen_snap = {k: v.detach().clone() for k, v in tiny_pi4.named_parameters()}
    pi4_adapter = FrozenPi4Adapter(tiny_pi4, AsymKVConfig(cache_dino_tokens=False))

    la_cfg = LatentAdapterConfig(enabled=True, num_slots=8, mem_dim=16, num_heads=4, start_loop=4, end_loop=5)
    la = LatentRecurrentCrossChunkAdapter(la_cfg, hidden_dim=32)
    opt = torch.optim.Adam(la.parameters(), lr=1e-2)

    # Synthetic 2-chunk sequence (8 frames total, overlap=2)
    imgs_all = torch.randn(8, 3, 32, 32)
    gt_poses = torch.eye(4).unsqueeze(0).repeat(8, 1, 1)
    for t in range(8):
        gt_poses[t, 0, 3] = 0.25 * t

    # Run 2 steps: step 1 wakes up zero-init gates; step 2 propagates full gradient into state writer!
    for step_i in range(2):
        opt.zero_grad()
        state = la.init_scene_state(batch_size=1)
        poses_list = []
        gt_list = []
        regs = []
        for k, idxs in enumerate(([0, 1, 2, 3, 4], [3, 4, 5, 6, 7])):
            out = pi4_adapter.run_geometry_trainable_chunk(
                imgs_all[idxs].unsqueeze(0),
                latent_adapter=la,
                latent_state=state,
                use_checkpointing=False,
                patch_positions_fn=_dummy_positions,
            )
            poses_list.append(out["camera_poses"][0])
            gt_list.append(gt_poses[idxs])
            regs.append(out["delta_reg_loss"])
            state = la.update_state(state, out["geometry"])
        loss, metrics = compute_streaming_adapter_loss(
            chunk_poses=poses_list,
            chunk_gt_poses=gt_list,
            chunk_overlap_len=2,
            chunk_pred_depths=[None, None],
            chunk_gt_depths=[None, None],
            delta_reg_losses=regs,
        )
        assert torch.isfinite(loss)
        loss.backward()
        if step_i == 1:
            assert la.write_q.weight.grad is not None and float(la.write_q.weight.grad.abs().max()) > 0.0
            assert la.init_state.grad is not None and float(la.init_state.grad.abs().max()) > 0.0
            assert la.read_blocks["4"].gate_reg.grad is not None
        opt.step()

    # Frozen Pi4 weights must remain 100% untouched
    for k, v in tiny_pi4.named_parameters():
        assert v.grad is None
        assert torch.equal(v.detach(), frozen_snap[k])


def test_route_a_and_route_b_ablation_configs_load_cleanly() -> None:
    cfg_no_gcr = load_config(ROOT / "configs/ablations/row5g_no_gcr.yaml")
    assert cfg_no_gcr.gcr.enabled is False
    assert cfg_no_gcr.sim3.inverse_depth_weighting is True
    assert cfg_no_gcr.asym_kv.point_head_batch_size == 8

    cfg_no_asym = load_config(ROOT / "configs/ablations/row5g_no_asym_kv.yaml")
    assert cfg_no_asym.asym_kv.enabled is False
    assert cfg_no_asym.asym_kv.geo_soft_bias_enabled is False
    assert cfg_no_asym.gcr.enabled is True

    cfg_loop_only = load_config(ROOT / "configs/ablations/row5i_no_gcr_loop_pgo_only.yaml")
    assert cfg_loop_only.gcr.enabled is False
    assert cfg_loop_only.sim3.enable_loop_subwindow_pgo is True

    cfg_7a = load_config(ROOT / "configs/ablations/row7a_latent_adapter_no_gcr.yaml")
    assert cfg_7a.latent_adapter.enabled is True
    assert cfg_7a.gcr.enabled is False
    assert cfg_7a.latent_adapter.num_slots == 64

    cfg_7b = load_config(ROOT / "configs/ablations/row7b_latent_adapter_plus_row5i.yaml")
    assert cfg_7b.latent_adapter.enabled is True
    assert cfg_7b.gcr.enabled is True
    assert cfg_7b.sim3.enable_loop_subwindow_pgo is True
