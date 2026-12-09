"""Frozen-Pi4-preserving Sim(3)-invariant neural loop verifier & 7-DoF factor-graph precision net.

Operates 100% outside frozen Pi4 on dimensionless cross-half DINOv3 patch-reprojection maps
and Sim(3)-invariant geometric summaries, guaranteeing exact Step-0 analytical identity and
0% perturbation to local single-chunk depth, pointmaps, or tracking.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOOP_SPATIAL_CHANNELS = 8
LOOP_SPATIAL_HW = (12, 16)
LOOP_GLOBAL_DIM = 24
ODOM_FEAT_DIM = 11


class _ResConvBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        groups = min(8, channels)
        self.net = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class LoopPatchCrossVerifier(nn.Module):
    """Fuses cross-half [8, 12, 16] DINOv3 patch-reprojection maps with [24] Sim(3)-invariant scalars."""

    def __init__(
        self,
        in_channels: int = LOOP_SPATIAL_CHANNELS,
        global_dim: int = LOOP_GLOBAL_DIM,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 48, kernel_size=3, padding=1, bias=False),
            _ResConvBlock(48),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            _ResConvBlock(96),
            nn.Conv2d(96, 128, kernel_size=3, padding=1, bias=False),
            _ResConvBlock(128),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        self.attn_pool = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.global_enc = nn.Sequential(
            nn.Linear(global_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 128, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.loop_head = nn.Linear(128, 1)
        self.prec_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 3),  # [delta_log_w_trans, delta_log_w_rot, delta_log_w_scale]
        )
        # Zero-init residual precision output -> exact [0, 0, 0] (exp=1.0) at Step 0
        nn.init.zeros_(self.prec_head[-1].weight)
        nn.init.zeros_(self.prec_head[-1].bias)

    def forward(
        self, spatial_grid: torch.Tensor, global_vec: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.stem(spatial_grid)
        b, c, _, _ = feat.shape
        attn_logits = self.attn_pool(feat).reshape(b, 1, -1)
        attn_w = torch.softmax(attn_logits, dim=-1)
        flat = feat.reshape(b, c, -1)
        pooled_attn = torch.bmm(flat, attn_w.transpose(1, 2)).squeeze(-1)
        pooled_max = flat.max(dim=-1).values
        sp_emb = torch.cat((pooled_attn, pooled_max), dim=-1)
        gl_emb = self.global_enc(global_vec)
        h = self.fusion(torch.cat((sp_emb, gl_emb), dim=-1))
        logit = self.loop_head(h).squeeze(-1)
        delta_log_prec = self.prec_head(h)
        return logit, delta_log_prec


class OdomUncertaintyNet(nn.Module):
    """Predicts anisotropic [trans, rot, scale] log-precision residuals from 11 Sim(3)-invariant features."""

    def __init__(self, in_dim: int = ODOM_FEAT_DIM, hidden_dim: int = 128, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        # Zero-init last linear layer -> exact identity precision [1, 1, 1] at Step 0
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, odom_vec: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(odom_vec)
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.head(h)


class NeuralLoopFactorNet(nn.Module):
    """Joint Sim(3)-invariant loop verifier + heteroscedastic 7-DoF PGO precision estimator."""

    def __init__(
        self,
        spatial_channels: int = LOOP_SPATIAL_CHANNELS,
        global_dim: int = LOOP_GLOBAL_DIM,
        odom_dim: int = ODOM_FEAT_DIM,
    ):
        super().__init__()
        self.loop_net = LoopPatchCrossVerifier(
            in_channels=spatial_channels, global_dim=global_dim
        )
        self.odom_net = OdomUncertaintyNet(in_dim=odom_dim)
        self.register_buffer("spatial_mean", torch.zeros(1, spatial_channels, 1, 1))
        self.register_buffer("spatial_std", torch.ones(1, spatial_channels, 1, 1))
        self.register_buffer("global_mean", torch.zeros(1, global_dim))
        self.register_buffer("global_std", torch.ones(1, global_dim))
        self.register_buffer("odom_mean", torch.zeros(1, odom_dim))
        self.register_buffer("odom_std", torch.ones(1, odom_dim))
        self.register_buffer("log_temp_loop", torch.zeros(1))

    def set_normalization(
        self,
        spatial_mean: torch.Tensor,
        spatial_std: torch.Tensor,
        global_mean: torch.Tensor,
        global_std: torch.Tensor,
        odom_mean: torch.Tensor,
        odom_std: torch.Tensor,
    ) -> None:
        self.spatial_mean.copy_(spatial_mean.reshape(1, -1, 1, 1))
        self.spatial_std.copy_(spatial_std.reshape(1, -1, 1, 1).clamp(min=1e-4))
        self.global_mean.copy_(global_mean.reshape(1, -1))
        self.global_std.copy_(global_std.reshape(1, -1).clamp(min=1e-4))
        self.odom_mean.copy_(odom_mean.reshape(1, -1))
        self.odom_std.copy_(odom_std.reshape(1, -1).clamp(min=1e-4))

    def forward_loop(
        self, spatial_grid: torch.Tensor, global_vec: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sp_n = ((spatial_grid.float() - self.spatial_mean) / self.spatial_std).clamp(-8.0, 8.0)
        gl_n = ((global_vec.float() - self.global_mean) / self.global_std).clamp(-8.0, 8.0)
        logit, delta_prec = self.loop_net(sp_n, gl_n)
        temp = torch.exp(self.log_temp_loop).clamp(0.1, 10.0)
        return logit / temp, delta_prec

    def forward_odom(self, odom_vec: torch.Tensor) -> torch.Tensor:
        od_n = ((odom_vec.float() - self.odom_mean) / self.odom_std).clamp(-8.0, 8.0)
        return self.odom_net(od_n)

    @staticmethod
    def _expand_3_to_7(log_prec3: np.ndarray, clamp: float) -> np.ndarray:
        c = float(max(clamp, 0.0))
        v = np.exp(np.clip(np.asarray(log_prec3, dtype=np.float64).reshape(3), -c, c))
        return np.array([v[0], v[0], v[0], v[1], v[1], v[1], v[2]], dtype=np.float64)

    @torch.inference_mode()
    def score_loop(
        self,
        spatial_grid: np.ndarray,
        global_vec: np.ndarray,
        clamp: float = 1.2,
    ) -> Tuple[float, np.ndarray]:
        """Score a candidate loop edge: returns (p_true_loop, info_diag_7)."""
        dev = self.log_temp_loop.device
        sp_t = torch.from_numpy(np.asarray(spatial_grid, dtype=np.float32))[None].to(dev)
        gl_t = torch.from_numpy(np.asarray(global_vec, dtype=np.float32))[None].to(dev)
        logit, d_prec = self.forward_loop(sp_t, gl_t)
        prob = float(torch.sigmoid(logit[0]).item())
        info7 = self._expand_3_to_7(d_prec[0].cpu().numpy(), clamp=clamp)
        return prob, info7

    @torch.inference_mode()
    def score_odom(self, odom_vec: np.ndarray, clamp: float = 1.0) -> np.ndarray:
        """Predict 7-DoF diagonal precision [w_tx..w_s] for a sequential odometry edge."""
        dev = self.log_temp_loop.device
        od_t = torch.from_numpy(np.asarray(odom_vec, dtype=np.float32))[None].to(dev)
        d_prec = self.forward_odom(od_t)
        return self._expand_3_to_7(d_prec[0].cpu().numpy(), clamp=clamp)


def load_neural_factor_net_strict(
    checkpoint_path: Optional[str], device: str = "cpu"
) -> NeuralLoopFactorNet:
    """Strictly load trained NeuralLoopFactorNet weights; fail loud if checkpoint missing."""
    if not checkpoint_path:
        raise ValueError(
            "sim3.neural_factor_enabled=True requires an explicit sim3.neural_factor_checkpoint path."
        )
    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"NeuralLoopFactorNet checkpoint not found: {ckpt}")
    state = torch.load(ckpt, map_location=device, weights_only=False)
    meta: Dict[str, int] = state.get("net_cfg", {}) if isinstance(state, dict) else {}
    net = NeuralLoopFactorNet(
        spatial_channels=int(meta.get("spatial_channels", LOOP_SPATIAL_CHANNELS)),
        global_dim=int(meta.get("global_dim", LOOP_GLOBAL_DIM)),
        odom_dim=int(meta.get("odom_dim", ODOM_FEAT_DIM)),
    ).to(device).eval()
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    net.load_state_dict(sd, strict=True)
    return net
