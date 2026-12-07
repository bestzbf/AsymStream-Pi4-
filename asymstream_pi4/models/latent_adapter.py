"""Route B: O(1)-Memory Latent Recurrent Cross-Chunk Adapter for Frozen Pi4 GeometryDecoder.

Injects a fixed-size persistent latent scene state S_k in R^{1 x M x d_mem} (default M=64, d_mem=256,
32 KB in BF16 — strictly O(1) across arbitrarily long streams) into the upper loops of frozen Pi4's
16-loop GeometryDecoder, and updates S_k after each committed chunk via static-gated cross-attention.

Key properties:
  1. Exact zero-init identity: gate_reg = gate_patch = 0 at init => max_abs_diff == 0.0 vs frozen Pi4.
  2. Asymmetric static-gated state update: down-weights moving foreground patches via (1 - dyn)^gamma * conf
     so dynamic foreground objects never corrupt the persistent global scene memory.
  3. Non-invasive: 0% of frozen Pi4 parameters are modified; gradients flow strictly into ~4.1M adapter params.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import LatentAdapterConfig


class LatentStateReadBlock(nn.Module):
    """Cross-attend chunk tokens (queries) to persistent O(1) global scene state S_{k-1} (keys/values)."""

    def __init__(
        self,
        hidden_dim: int = 1024,
        mem_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.0,
        residual_scale_max: float = 0.5,
    ):
        super().__init__()
        if mem_dim % num_heads != 0:
            raise ValueError(f"mem_dim ({mem_dim}) must be divisible by num_heads ({num_heads})")
        self.hidden_dim = int(hidden_dim)
        self.mem_dim = int(mem_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.mem_dim // self.num_heads
        self.dropout = float(dropout)
        self.residual_scale_max = float(residual_scale_max)

        self.in_norm = nn.LayerNorm(self.hidden_dim)
        self.q_proj = nn.Linear(self.hidden_dim, self.mem_dim)
        self.mem_norm = nn.LayerNorm(self.mem_dim)
        self.kv_proj = nn.Linear(self.mem_dim, 2 * self.mem_dim)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.out_proj = nn.Linear(self.mem_dim, self.hidden_dim)

        # Small non-zero out_proj + strictly zero gates => exact 0 residual at step 0,
        # while dL/d(gate) is immediately non-zero on step 1 (no dead-saddle init).
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.bias)
        self.gate_reg = nn.Parameter(torch.zeros(1))
        self.gate_patch = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        features: torch.Tensor,
        state: torch.Tensor,
        frames: int,
        token_count: int,
        num_registers: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply state-conditioned residual update to [B, T * token_count, 1024].

        Returns:
            updated_features: [B, T * token_count, 1024]
            delta_norm: scalar mean squared residual delta (for mild zero-drift regularization)
        """
        bsz, n_tok, dim = features.shape
        if n_tok != frames * token_count or dim != self.hidden_dim:
            raise ValueError(
                f"Expected features shape [B, {frames * token_count}, {self.hidden_dim}], got {tuple(features.shape)}"
            )

        q_in = self.in_norm(features)
        q = self.q_proj(q_in).view(bsz, n_tok, self.num_heads, self.head_dim).transpose(1, 2)
        kv_in = self.mem_norm(state.to(dtype=q_in.dtype, device=features.device))
        kv = self.kv_proj(kv_in).view(bsz, state.shape[1], 2, self.num_heads, self.head_dim)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)

        q = self.q_norm(q).to(v.dtype)
        k = self.k_norm(k).to(v.dtype)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=(self.dropout if self.training else 0.0),
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, n_tok, self.mem_dim)
        raw_delta = self.out_proj(attn_out).view(bsz, frames, token_count, self.hidden_dim)

        scale_reg = self.residual_scale_max * torch.tanh(self.gate_reg).to(raw_delta.dtype)
        scale_patch = self.residual_scale_max * torch.tanh(self.gate_patch).to(raw_delta.dtype)

        if num_registers > 0 and num_registers < token_count:
            delta = torch.cat(
                (
                    raw_delta[:, :, :num_registers, :] * scale_reg,
                    raw_delta[:, :, num_registers:, :] * scale_patch,
                ),
                dim=2,
            ).reshape(bsz, n_tok, self.hidden_dim)
        else:
            delta = (raw_delta * scale_patch).reshape(bsz, n_tok, self.hidden_dim)

        delta_reg_loss = delta.float().pow(2).mean()
        return features + delta.to(features.dtype), delta_reg_loss


class LatentRecurrentCrossChunkAdapter(nn.Module):
    """O(1)-VRAM Latent Recurrent Global Scene State Adapter for Frozen Pi4 GeometryDecoder."""

    def __init__(self, cfg: LatentAdapterConfig, hidden_dim: int = 1024):
        super().__init__()
        self.cfg = cfg
        self.hidden_dim = int(hidden_dim)
        self.num_slots = int(cfg.num_slots)
        self.mem_dim = int(cfg.mem_dim)
        self.num_heads = int(cfg.num_heads)
        self.head_dim = self.mem_dim // self.num_heads
        self.start_loop = int(cfg.start_loop)
        self.end_loop = int(cfg.end_loop)
        self.update_static_gamma = float(cfg.update_static_gamma)
        self.spatial_grid_pool = max(1, int(getattr(cfg, "spatial_grid_pool", 1)))
        self.skip_first_chunk = bool(getattr(cfg, "skip_first_chunk", False))
        self.reset_on_basin_close = bool(getattr(cfg, "reset_on_basin_close", False))
        self.basin_reset_blend = float(getattr(cfg, "basin_reset_blend", 1.0))

        if self.end_loop < self.start_loop:
            raise ValueError(f"end_loop ({self.end_loop}) must be >= start_loop ({self.start_loop})")
        if self.mem_dim % self.num_heads != 0:
            raise ValueError(f"mem_dim ({self.mem_dim}) must be divisible by num_heads ({self.num_heads})")

        self.init_state = nn.Parameter(torch.randn(1, self.num_slots, self.mem_dim) * 0.02)

        self.read_blocks = nn.ModuleDict(
            {
                str(loop_idx): LatentStateReadBlock(
                    hidden_dim=self.hidden_dim,
                    mem_dim=self.mem_dim,
                    num_heads=self.num_heads,
                    dropout=cfg.dropout,
                    residual_scale_max=cfg.residual_scale_max,
                )
                for loop_idx in range(self.start_loop, self.end_loop + 1)
            }
        )

        # Static-gated per-frame summary writer:
        # spatial_grid_pool == 1 (v1): [reg_mean, static_patch_mean] -> U_k in R^{B x T x mem_dim}
        # spatial_grid_pool >= 2 (v2): register + GxG static-weighted spatial quadrant tokens -> R^{B x T*(1+G^2) x mem_dim}
        self.reg_norm = nn.LayerNorm(self.hidden_dim)
        self.patch_norm = nn.LayerNorm(self.hidden_dim)
        if self.spatial_grid_pool <= 1:
            self.frame_summarizer = nn.Sequential(
                nn.Linear(2 * self.hidden_dim, self.mem_dim),
                nn.SiLU(),
                nn.Linear(self.mem_dim, self.mem_dim),
            )
            self.reg_proj = None
            self.quad_proj = None
            self.quad_pos_embed = None
            self.write_summary_mlp = None
        else:
            self.frame_summarizer = None
            self.reg_proj = nn.Linear(self.hidden_dim, self.mem_dim)
            self.quad_proj = nn.Linear(self.hidden_dim, self.mem_dim)
            n_cells = self.spatial_grid_pool * self.spatial_grid_pool
            self.quad_pos_embed = nn.Parameter(torch.randn(1, 1, n_cells, self.mem_dim) * 0.02)
            self.write_summary_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(self.mem_dim, self.mem_dim),
            )

        # Gated Cross-Attention Delta State Update: S_{k-1} + U_k -> S_k
        self.write_s_norm = nn.LayerNorm(self.mem_dim)
        self.write_u_norm = nn.LayerNorm(self.mem_dim)
        self.write_q = nn.Linear(self.mem_dim, self.mem_dim)
        self.write_kv = nn.Linear(self.mem_dim, 2 * self.mem_dim)
        self.write_q_norm = nn.LayerNorm(self.head_dim)
        self.write_k_norm = nn.LayerNorm(self.head_dim)
        self.write_out = nn.Linear(self.mem_dim, self.mem_dim)
        self.write_gate = nn.Linear(2 * self.mem_dim, self.mem_dim)
        # Gentle retention bias at init: sigmoid(-2.0) ~ 0.12 update fraction
        nn.init.constant_(self.write_gate.bias, -2.0)

        self.write_ffn = nn.Sequential(
            nn.LayerNorm(self.mem_dim),
            nn.Linear(self.mem_dim, 2 * self.mem_dim),
            nn.GELU(),
            nn.Linear(2 * self.mem_dim, self.mem_dim),
        )
        self.post_norm = nn.LayerNorm(self.mem_dim)

    def init_scene_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Create a fresh O(1) scene memory state S_0 of shape [B, M, mem_dim]."""
        state = self.init_state.expand(batch_size, -1, -1).contiguous()
        if device is not None or dtype is not None:
            state = state.to(device=device or state.device, dtype=dtype or state.dtype)
        return state

    def reset_state(
        self,
        cur_state: torch.Tensor,
        blend: float = 1.0,
    ) -> torch.Tensor:
        """Reset or smoothly decay scene state S_k toward learned init_state at basin boundaries."""
        b = float(max(0.0, min(1.0, blend)))
        fresh = self.init_scene_state(
            batch_size=cur_state.shape[0],
            device=cur_state.device,
            dtype=cur_state.dtype,
        )
        if b >= 0.999:
            return fresh
        if b <= 1e-6:
            return cur_state
        return ((1.0 - b) * cur_state + b * fresh).to(dtype=cur_state.dtype)

    def gate_summary(self) -> dict[str, tuple[float, float]]:
        """Return effective (scale_reg, scale_patch) per injected GeometryDecoder loop."""
        summary: dict[str, tuple[float, float]] = {}
        for k, blk in self.read_blocks.items():
            s_reg = float(blk.residual_scale_max * torch.tanh(blk.gate_reg.detach()).item())
            s_patch = float(blk.residual_scale_max * torch.tanh(blk.gate_patch.detach()).item())
            summary[k] = (s_reg, s_patch)
        return summary

    def should_inject(self, loop_index: int) -> bool:
        return str(int(loop_index)) in self.read_blocks

    def read_at_loop(
        self,
        loop_index: int,
        features: torch.Tensor,
        state: Optional[torch.Tensor],
        frames: int,
        token_count: int,
        num_registers: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Inject persistent global scene state into GeometryDecoder features at `loop_index`."""
        key = str(int(loop_index))
        if state is None or key not in self.read_blocks:
            return features, features.new_zeros((), dtype=torch.float32)
        return self.read_blocks[key](
            features=features,
            state=state,
            frames=frames,
            token_count=token_count,
            num_registers=num_registers,
        )

    def update_state(
        self,
        prev_state: torch.Tensor,
        chunk_geometry: torch.Tensor,
        static_patch_weights: Optional[torch.Tensor] = None,
        num_registers: int = 5,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Asymmetric static-gated update of persistent global state S_{k-1} -> S_k.

        Args:
            prev_state: [B, M, mem_dim]
            chunk_geometry: [B, T, token_count, 1024] (or [T, token_count, 1024] for B=1)
            static_patch_weights: optional [B, T, N_patch] non-negative static confidence weights
                computed from (1 - dyn_prob)^gamma * geo_conf.
            grid_hw: optional (grid_h, grid_w) patch grid dimensions for spatial_grid_pool >= 2.
        Returns:
            next_state: [B, M, mem_dim]
        """
        if chunk_geometry.ndim == 3:
            chunk_geometry = chunk_geometry.unsqueeze(0)
        bsz, t_len, tok_cnt, dim = chunk_geometry.shape
        if t_len == 0:
            return prev_state
        if dim != self.hidden_dim:
            raise ValueError(f"Expected chunk_geometry dim={self.hidden_dim}, got {dim}")

        target_dtype = self.write_q.weight.dtype
        geom = chunk_geometry.to(device=prev_state.device, dtype=target_dtype)
        state = prev_state.to(dtype=target_dtype)

        if num_registers > 0 and num_registers < tok_cnt:
            reg_mean = geom[:, :, :num_registers, :].mean(dim=2)  # [B, T, 1024]
            patches = geom[:, :, num_registers:, :]  # [B, T, N_p, 1024]
        else:
            reg_mean = geom.mean(dim=2)
            patches = geom

        n_patch = patches.shape[2]
        if static_patch_weights is not None:
            w = static_patch_weights.to(device=geom.device, dtype=torch.float32)
            if w.ndim == 2:
                w = w.unsqueeze(0)
            w = w.clamp_min(0.0)
        else:
            w = None

        if self.spatial_grid_pool <= 1:
            assert self.frame_summarizer is not None
            if w is not None:
                w_sum = w.sum(dim=-1, keepdim=True)
                uniform = torch.full_like(w, 1.0 / max(1, n_patch))
                w_norm = torch.where(w_sum > 1e-4, w / w_sum.clamp_min(1e-6), uniform).to(patches.dtype)
                patch_mean = (patches * w_norm.unsqueeze(-1)).sum(dim=2)
            else:
                patch_mean = patches.mean(dim=2)
            frame_cat = torch.cat((self.reg_norm(reg_mean), self.patch_norm(patch_mean)), dim=-1)
            u_tokens = self.frame_summarizer(frame_cat)  # [B, T, mem_dim]
        else:
            assert self.reg_proj is not None and self.quad_proj is not None
            assert self.quad_pos_embed is not None and self.write_summary_mlp is not None
            g = self.spatial_grid_pool
            n_cells = g * g
            cell_means = []
            use_2d = (
                grid_hw is not None
                and int(grid_hw[0]) * int(grid_hw[1]) == n_patch
                and int(grid_hw[0]) >= g
                and int(grid_hw[1]) >= g
            )
            if not use_2d:
                side = int(round(n_patch ** 0.5))
                if side * side == n_patch and side >= g:
                    grid_hw = (side, side)
                    use_2d = True
            if use_2d and grid_hw is not None:
                gh, gw = int(grid_hw[0]), int(grid_hw[1])
                p2d = patches.view(bsz, t_len, gh, gw, dim)
                w2d = w.view(bsz, t_len, gh, gw) if w is not None else None
                h_edges = [int(round(i * gh / g)) for i in range(g + 1)]
                w_edges = [int(round(j * gw / g)) for j in range(g + 1)]
                for ri in range(g):
                    for cj in range(g):
                        sub_p = p2d[:, :, h_edges[ri] : h_edges[ri + 1], w_edges[cj] : w_edges[cj + 1], :].reshape(
                            bsz, t_len, -1, dim
                        )
                        if w2d is not None:
                            sub_w = w2d[:, :, h_edges[ri] : h_edges[ri + 1], w_edges[cj] : w_edges[cj + 1]].reshape(
                                bsz, t_len, -1
                            )
                            sw_sum = sub_w.sum(dim=-1, keepdim=True)
                            uni = torch.full_like(sub_w, 1.0 / max(1, sub_p.shape[2]))
                            sw_norm = torch.where(sw_sum > 1e-4, sub_w / sw_sum.clamp_min(1e-6), uni).to(patches.dtype)
                            cell_means.append((sub_p * sw_norm.unsqueeze(-1)).sum(dim=2))
                        else:
                            cell_means.append(sub_p.mean(dim=2))
            else:
                edges = [int(round(i * n_patch / n_cells)) for i in range(n_cells + 1)]
                for ci in range(n_cells):
                    lo, hi = edges[ci], max(edges[ci] + 1, edges[ci + 1])
                    sub_p = patches[:, :, lo:hi, :]
                    if w is not None:
                        sub_w = w[:, :, lo:hi]
                        sw_sum = sub_w.sum(dim=-1, keepdim=True)
                        uni = torch.full_like(sub_w, 1.0 / max(1, sub_p.shape[2]))
                        sw_norm = torch.where(sw_sum > 1e-4, sub_w / sw_sum.clamp_min(1e-6), uni).to(patches.dtype)
                        cell_means.append((sub_p * sw_norm.unsqueeze(-1)).sum(dim=2))
                    else:
                        cell_means.append(sub_p.mean(dim=2))

            quad_feats = torch.stack(cell_means, dim=2)  # [B, T, G*G, 1024]
            reg_tok = self.reg_proj(self.reg_norm(reg_mean)).unsqueeze(2)  # [B, T, 1, mem_dim]
            quad_tok = self.quad_proj(self.patch_norm(quad_feats)) + self.quad_pos_embed.to(
                device=geom.device, dtype=target_dtype
            )
            u_all = torch.cat((reg_tok, quad_tok), dim=2)  # [B, T, 1+G*G, mem_dim]
            u_tokens = (u_all + self.write_summary_mlp(u_all)).reshape(bsz, t_len * (1 + n_cells), self.mem_dim)

        n_write_tok = u_tokens.shape[1]
        s_norm = self.write_s_norm(state)
        u_norm = self.write_u_norm(u_tokens)
        q = self.write_q(s_norm).view(bsz, self.num_slots, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.write_kv(u_norm).view(bsz, n_write_tok, 2, self.num_heads, self.head_dim)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        q = self.write_q_norm(q).to(v.dtype)
        k = self.write_k_norm(k).to(v.dtype)

        attn_delta = F.scaled_dot_product_attention(q, k, v)
        attn_delta = self.write_out(attn_delta.transpose(1, 2).reshape(bsz, self.num_slots, self.mem_dim))

        gate = torch.sigmoid(self.write_gate(torch.cat((state, attn_delta), dim=-1)))
        cand = attn_delta + self.write_ffn(attn_delta)
        next_state = self.post_norm((1.0 - gate) * state + gate * cand)
        return next_state.to(dtype=prev_state.dtype)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
