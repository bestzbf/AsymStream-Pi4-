"""Dual-branch asymmetric KV/token routing (Geometry static-preserving, Motion dynamic-preserving)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def _gaussian_kernel_2d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if sigma <= 0:
        return torch.ones((1, 1, 1, 1), device=device, dtype=dtype)
    if abs(sigma - 1.0) < 1e-6:
        k = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], device=device, dtype=dtype) / 16.0
        return k.view(1, 1, 3, 3)
    radius = max(1, int(round(2.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, 2 * radius + 1, 2 * radius + 1)


def compute_static_saliency(
    ffn_residual: torch.Tensor,
    dynamic_mask_patch: torch.Tensor,
    geo_conf_patch: torch.Tensor,
    grid_hw: Tuple[int, int],
    gamma: float = 2.0,
    sigma: float = 1.0,
    conf_floor: float = 0.05,
    spatial_alpha: float = 0.30,
) -> torch.Tensor:
    """Compute OVGGT-style spatially smoothed FFN static saliency s^geo_{t,p}.

    Args:
        ffn_residual: [B, T, N_patch, C] FFN residual updates from GeometryDecoder.
        dynamic_mask_patch: [B, T, H_p, W_p] moving probability in [0, 1].
        geo_conf_patch: [B, T, H_p, W_p] geometry confidence in [0, 1].
        grid_hw: (H_p, W_p) patch grid spatial size.
        spatial_alpha: OVGGT blend weight (1 - alpha) * raw + alpha * smoothed.
    Returns:
        saliency: [B, T, N_patch] non-negative static structural saliency scores.
    """
    bsz, t_len, n_patch, _ = ffn_residual.shape
    hp, wp = grid_hw
    if hp * wp != n_patch:
        raise ValueError(f"grid_hw {grid_hw} does not match N_patch={n_patch}")

    raw_mag = ffn_residual.float().norm(dim=-1).view(bsz * t_len, 1, hp, wp)
    if sigma > 0 and spatial_alpha > 0:
        kernel = _gaussian_kernel_2d(sigma, raw_mag.device, raw_mag.dtype)
        pad = kernel.shape[-1] // 2
        smooth_mag = F.conv2d(raw_mag, kernel, padding=pad)
        alpha = float(min(max(spatial_alpha, 0.0), 1.0))
        mag = (1.0 - alpha) * raw_mag + alpha * smooth_mag
    else:
        mag = raw_mag
    mag = mag.view(bsz, t_len, hp, wp)

    static_weight = (1.0 - dynamic_mask_patch.float().clamp(0.0, 1.0)).pow(gamma)
    conf_weight = geo_conf_patch.float().clamp(min=conf_floor, max=1.0)
    saliency = (mag * static_weight * conf_weight).reshape(bsz, t_len, n_patch)
    return saliency


def compute_per_head_key_diversity(key: torch.Tensor) -> torch.Tensor:
    """InfiniteVGGT per-head key-space diversity score s_div = 1 - cos(k_i, mean(k)).

    Args:
        key: [B, H, N, D] key tensor (already norm-projected).
    Returns:
        diversity: [B, H, N] non-negative diversity scores per head.
    """
    k_norm = F.normalize(key.float(), p=2, dim=-1, eps=1e-8)
    mean_k = k_norm.mean(dim=2, keepdim=True)
    sim = (k_norm * mean_k).sum(dim=-1)
    return (1.0 - sim).clamp_min(0.0)


def _minmax_norm(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    x_min = x.min(dim=dim, keepdim=True).values
    x_max = x.max(dim=dim, keepdim=True).values
    return (x - x_min) / (x_max - x_min + 1e-8)


def select_per_head_static_kv_indices(
    key: torch.Tensor,
    static_saliency: torch.Tensor,
    dynamic_mask_patch: torch.Tensor,
    historical_local_mask: torch.Tensor,
    keep_ratio: float,
    saliency_weight: float = 0.55,
    per_head: bool = True,
    gamma_div: float = 1.5,
) -> Optional[torch.Tensor]:
    """Build [B, H, K_total] keep indices combining OVGGT FFN saliency + InfiniteVGGT per-head diversity.

    Unconditionally protects all 5 register tokens of every frame and all tokens of
    non-historical (overlap + new) frames.
    """
    bsz, n_heads, n_tok, _ = key.shape
    t_len = int(historical_local_mask.shape[0])
    if t_len == 0 or not bool(historical_local_mask.any()):
        return None
    token_count = n_tok // t_len
    n_patch = token_count - 5
    if n_patch <= 0 or static_saliency.shape[-1] != n_patch:
        return None

    device = key.device
    k_keep = max(1, min(n_patch, int(round(n_patch * keep_ratio))))
    if k_keep >= n_patch:
        return None

    div_all = compute_per_head_key_diversity(key)  # [B, H, T * token_count]
    div_patch = div_all.view(bsz, n_heads, t_len, token_count)[:, :, :, 5:]  # [B, H, T, N_p]
    dyn_flat = dynamic_mask_patch.float().clamp(0.0, 1.0).reshape(bsz, 1, t_len, n_patch)
    div_masked = div_patch * (1.0 - dyn_flat).pow(gamma_div)

    sal_norm = _minmax_norm(static_saliency.float().unsqueeze(1), dim=-1)  # [B, 1, T, N_p]
    div_norm = _minmax_norm(div_masked, dim=-1)  # [B, H, T, N_p]
    w_sal = float(min(max(saliency_weight, 0.0), 1.0))
    combined = w_sal * sal_norm + (1.0 - w_sal) * div_norm  # [B, H, T, N_p]
    if not per_head:
        combined = combined.mean(dim=1, keepdim=True).expand(-1, n_heads, -1, -1)

    protected_chunks: List[torch.Tensor] = []
    hist_frames: List[int] = []
    for t in range(t_len):
        base = t * token_count
        if bool(historical_local_mask[t]):
            protected_chunks.append(torch.arange(base, base + 5, device=device, dtype=torch.long))
            hist_frames.append(t)
        else:
            protected_chunks.append(torch.arange(base, base + token_count, device=device, dtype=torch.long))

    prot = torch.cat(protected_chunks, dim=0).view(1, 1, -1).expand(bsz, n_heads, -1)
    if not hist_frames:
        return None

    hist_idx_t = torch.tensor(hist_frames, device=device, dtype=torch.long)
    hist_scores = combined[:, :, hist_idx_t, :]  # [B, H, T_hist, N_p]
    top_local = hist_scores.topk(k=k_keep, dim=-1).indices  # [B, H, T_hist, k_keep]
    offsets = (hist_idx_t * token_count + 5).view(1, 1, len(hist_frames), 1)
    kept_hist = (top_local + offsets).reshape(bsz, n_heads, len(hist_frames) * k_keep)
    all_kept = torch.cat((prot, kept_hist), dim=-1).sort(dim=-1).values
    return all_kept


def batched_otsu_threshold(scores: torch.Tensor, sharpness: float = 6.0) -> torch.Tensor:
    """Vectorized GPU Otsu thresholding adapted from PAGE-4D, returning soft dynamic probs [B, N]."""
    bsz, n_elem = scores.shape
    s = scores.detach().float()
    s_min = s.min(dim=-1, keepdim=True).values
    s_max = s.max(dim=-1, keepdim=True).values
    span = s_max - s_min
    s_norm = (s - s_min) / (span + 1e-8)
    flat_degenerate = (span.squeeze(-1) < 1e-7)

    img_u8 = (s_norm * 255.0).clamp(0, 255).to(torch.long)
    offsets = torch.arange(bsz, device=s.device, dtype=torch.long) * 256
    hist = torch.bincount((img_u8 + offsets[:, None]).reshape(-1), minlength=bsz * 256)
    hist = hist.view(bsz, 256).float()

    prob = hist / max(1, n_elem)
    omega = torch.cumsum(prob, dim=1)
    bins = torch.arange(256, device=s.device, dtype=torch.float32)
    mu = torch.cumsum(prob * bins[None, :], dim=1)
    mu_t = mu[:, -1:].clone()

    denom = omega * (1.0 - omega)
    num = (mu_t * omega - mu) ** 2
    variance = torch.where(denom > 1e-8, num / denom.clamp_min(1e-8), torch.zeros_like(denom))
    best_thresh = variance.argmax(dim=1).float().unsqueeze(-1) / 255.0

    probs = torch.sigmoid(sharpness * (s_norm - best_thresh))
    if flat_degenerate.any():
        probs = torch.where(flat_degenerate[:, None], torch.zeros_like(probs), probs)
    return probs


@torch.no_grad()
def estimate_zeroshot_qk_dynamic_prior(
    query: torch.Tensor,
    key: torch.Tensor,
    frames: int,
    grid_hw: Tuple[int, int],
) -> torch.Tensor:
    """VGGT4D-inspired zero-shot QK Gram-similarity + Multi-Otsu dynamic cue extractor.

    Args:
        query: [1, H, T * (5 + N_patch), D]
        key: [1, H, T * (5 + N_patch), D]
        frames: number of frames T in window.
        grid_hw: (H_p, W_p) spatial patch grid.
    Returns:
        dyn_prior: [T, H_p, W_p] in [0, 1].
    """
    hp, wp = grid_hw
    n_patch = hp * wp
    device = query.device
    if frames < 2:
        return torch.zeros((frames, hp, wp), device=device, dtype=torch.float32)

    _, n_heads, n_tok, hdim = query.shape
    token_count = n_tok // frames
    if token_count != 5 + n_patch:
        return torch.zeros((frames, hp, wp), device=device, dtype=torch.float32)

    q_sp = query[0].view(n_heads, frames, token_count, hdim)[:, :, 5:, :].permute(1, 0, 2, 3)
    k_sp = key[0].view(n_heads, frames, token_count, hdim)[:, :, 5:, :].permute(1, 0, 2, 3)

    # Flatten heads with L2 normalization per head so dot product = sum_h <q_h, k_h>.
    q_flat = F.normalize(q_sp.float(), dim=-1, eps=1e-8).permute(0, 2, 1, 3).reshape(frames, n_patch, n_heads * hdim)
    k_flat = F.normalize(k_sp.float(), dim=-1, eps=1e-8).permute(0, 2, 1, 3).reshape(frames, n_patch, n_heads * hdim)
    q_mean_patch = q_flat.mean(dim=1)  # [T, H*D]

    k_mean_patch = k_flat.mean(dim=1)  # [T, H*D]

    offsets = torch.tensor([-4, -2, -1, 1, 2, 4], device=device, dtype=torch.long)
    raw_dyn = torch.zeros((frames, n_patch), device=device, dtype=torch.float32)

    for t in range(frames):
        nbrs = t + offsets
        nbrs = nbrs[(nbrs >= 0) & (nbrs < frames) & (nbrs != t)]
        if nbrs.numel() == 0:
            continue
        # VGGT4D early-layer Q-Q and K-K cross-frame global similarity cues
        qq_mean = (q_flat[t] @ q_mean_patch[nbrs].T).mean(dim=-1) / n_heads  # [N_p]
        kk_mean = (k_flat[t] @ k_mean_patch[nbrs].T).mean(dim=-1) / n_heads  # [N_p]
        # Cross-frame Q-K peak correspondence deficit (high when occluded/transient/deforming)
        qk_sim = torch.bmm(
            q_flat[t].unsqueeze(0).expand(nbrs.numel(), -1, -1),
            k_flat[nbrs].transpose(-1, -2),
        ) / n_heads  # [N_nbrs, N_p, N_p]
        qk_peak = qk_sim.max(dim=-1).values.mean(dim=0)  # [N_p]

        m1_norm = _minmax_norm(qq_mean, dim=0)
        m3_norm = _minmax_norm(kk_mean, dim=0)
        pk_norm = _minmax_norm(qk_peak, dim=0)
        raw_dyn[t] = 0.5 * (1.0 - m1_norm) * (1.0 - m3_norm) + 0.5 * (1.0 - pk_norm)

    probs = batched_otsu_threshold(raw_dyn).view(frames, hp, wp)
    return probs


def flash_sdpa_with_rank1_key_bias(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_bias: Optional[torch.Tensor] = None,
    query_gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """PAGE-4D rank-1 augmented FlashAttention-2 SDPA with exact additive key logit bias.

    Implements softmax(Q K^T / sqrt(D) + r c^T) V without materializing an N x N mask,
    padding Q/K/V to a multiple of 8 (e.g. D=64 -> D_aug=72) so FlashAttention-2 stays active.

    Args:
        query: [B, H, N_q, D]
        key: [B, H, N_k, D]
        value: [B, H, N_k, D]
        key_bias: Optional [B, H, N_k] or [B, 1, N_k] additive logit bias (non-positive for suppression).
        query_gate: Optional [B, H, N_q] or [B, 1, N_q] multiplier r (defaults to 1.0).
    """
    if key_bias is None or not bool((key_bias != 0).any()):
        return F.scaled_dot_product_attention(query, key, value)

    bsz, n_heads, n_q, dim = query.shape
    n_k = key.shape[2]
    dtype = query.dtype
    device = query.device

    d_aug = ((dim + 1 + 7) // 8) * 8
    pad_qk = d_aug - dim - 1
    pad_v = d_aug - dim

    if query_gate is None:
        r = torch.ones((bsz, n_heads, n_q, 1), device=device, dtype=dtype)
    else:
        r = query_gate.to(device=device, dtype=dtype).unsqueeze(-1).expand(bsz, n_heads, n_q, 1)

    c = key_bias.to(device=device, dtype=dtype).unsqueeze(-1).expand(bsz, n_heads, n_k, 1)

    q_scaled = query * ((d_aug / float(dim)) ** 0.5)
    q_parts = [q_scaled, r * (float(d_aug) ** 0.5)]
    k_parts = [key, c]
    if pad_qk > 0:
        q_parts.append(torch.zeros((bsz, n_heads, n_q, pad_qk), device=device, dtype=dtype))
        k_parts.append(torch.zeros((bsz, n_heads, n_k, pad_qk), device=device, dtype=dtype))

    q_aug = torch.cat(q_parts, dim=-1).contiguous()
    del q_scaled, q_parts, r
    k_aug = torch.cat(k_parts, dim=-1).contiguous()
    del k_parts, c
    v_aug = torch.cat(
        (value, torch.zeros((bsz, n_heads, n_k, pad_v), device=device, dtype=dtype)),
        dim=-1,
    ).contiguous()

    out = F.scaled_dot_product_attention(q_aug, k_aug, v_aug)
    return out[:, :, :, :dim]


def compute_dynamic_keep_mask(
    dynamic_mask_patch: torch.Tensor,
    query_patch_mask: Optional[torch.Tensor],
    keep_ratio: float = 0.45,
    dyn_threshold: float = 0.25,
) -> torch.Tensor:
    """Selects Motion-Branch historical patch tokens protecting dynamic & query regions.

    Returns:
        keep_mask: [B, T, N_patch] bool tensor.
    """
    bsz, t_len, hp, wp = dynamic_mask_patch.shape
    n_patch = hp * wp
    dyn_flat = dynamic_mask_patch.reshape(bsz, t_len, n_patch)
    keep = dyn_flat > dyn_threshold

    if query_patch_mask is not None:
        keep = keep | query_patch_mask.reshape(bsz, t_len, n_patch).bool()

    k_budget = max(1, int(round(n_patch * keep_ratio)))
    topk_idx = dyn_flat.topk(k=min(k_budget, n_patch), dim=-1).indices
    topk_mask = torch.zeros_like(keep)
    topk_mask.scatter_(-1, topk_idx, True)
    return keep | topk_mask


@dataclass
class QueryTokenEntry:
    """Compact token entry for one query frame (origin + TTT-gated adaptive refresh anchors)."""

    query_frame: int
    patch_indices: torch.Tensor  # [M_sel] flat patch indices in [0, H_p*W_p)
    motion_tokens: torch.Tensor  # [1, M_sel, C] stored in CPU bf16/fp16
    geometry_tokens: torch.Tensor  # [1, M_sel, C] for SpatialCondition modulation
    register_tokens: torch.Tensor  # [1, 5, C] frame register context
    register_geo: torch.Tensor  # [1, 5, C]
    align_confidence: float = 1.0


class QueryTokenBank:
    """Stores compact r x r query neighborhood tokens with TTT3R confidence-gated refresh updates."""

    def __init__(self, patch_radius: int = 1, max_tokens: int = 1024):
        self.patch_radius = patch_radius
        self.max_tokens = max_tokens
        self.entries: Dict[Tuple[int, str], QueryTokenEntry] = {}

    def clear(self) -> None:
        self.entries.clear()

    @staticmethod
    def build_neighborhood_indices(
        query_points_2d: torch.Tensor,
        image_hw: Tuple[int, int],
        patch_size: int = 16,
        radius: int = 1,
    ) -> torch.Tensor:
        """Convert 2D query pixels [N_pts, 2] (x, y) into unique flat patch indices."""
        h, w = image_hw
        hp, wp = h // patch_size, w // patch_size
        if query_points_2d.numel() == 0:
            return torch.empty(0, dtype=torch.long)

        px = (query_points_2d[:, 0] / patch_size).long().clamp(0, wp - 1)
        py = (query_points_2d[:, 1] / patch_size).long().clamp(0, hp - 1)
        offs = torch.arange(-radius, radius + 1, device=px.device)
        dy, dx = torch.meshgrid(offs, offs, indexing="ij")
        all_y = (py[:, None] + dy.reshape(1, -1)).clamp(0, hp - 1)
        all_x = (px[:, None] + dx.reshape(1, -1)).clamp(0, wp - 1)
        flat = (all_y * wp + all_x).reshape(-1)
        return torch.unique(flat).cpu()

    def store_entry(
        self,
        query_frame: int,
        role: str,  # "origin" | "refresh"
        patch_indices: torch.Tensor,
        frame_motion_tokens: torch.Tensor,  # [5 + N_patch, C]
        frame_geometry_tokens: torch.Tensor,  # [5 + N_patch, C]
        align_confidence: float = 1.0,
    ) -> None:
        """Extract and store compact query-neighborhood + register tokens in CPU memory."""
        if patch_indices.numel() == 0:
            return
        idx = patch_indices.long().cpu()
        reg_m = frame_motion_tokens[:5].detach().cpu().to(torch.bfloat16).unsqueeze(0)
        reg_g = frame_geometry_tokens[:5].detach().cpu().to(torch.bfloat16).unsqueeze(0)
        pat_m = frame_motion_tokens[5:][idx].detach().cpu().to(torch.bfloat16).unsqueeze(0)
        pat_g = frame_geometry_tokens[5:][idx].detach().cpu().to(torch.bfloat16).unsqueeze(0)
        self.entries[(int(query_frame), role)] = QueryTokenEntry(
            query_frame=int(query_frame),
            patch_indices=idx,
            motion_tokens=pat_m,
            geometry_tokens=pat_g,
            register_tokens=reg_m,
            register_geo=reg_g,
            align_confidence=float(align_confidence),
        )

    def update_ttt_gated_refresh(
        self,
        query_frame: int,
        patch_indices: torch.Tensor,
        frame_motion_tokens: torch.Tensor,
        frame_geometry_tokens: torch.Tensor,
        temperature: float = 4.0,
        min_accept_beta: float = 0.25,
    ) -> float:
        """TTT3R-inspired closed-form alignment confidence beta_t gating for refresh memory."""
        if patch_indices.numel() == 0:
            return 0.0
        qf = int(query_frame)
        idx = patch_indices.long().cpu()
        new_reg_m = frame_motion_tokens[:5].detach().cpu().float().unsqueeze(0)
        new_reg_g = frame_geometry_tokens[:5].detach().cpu().float().unsqueeze(0)
        new_pat_m = frame_motion_tokens[5:][idx].detach().cpu().float().unsqueeze(0)
        new_pat_g = frame_geometry_tokens[5:][idx].detach().cpu().float().unsqueeze(0)

        origin = self.entries.get((qf, "origin"))
        if origin is None:
            self.store_entry(
                qf, "refresh", idx, frame_motion_tokens, frame_geometry_tokens, align_confidence=1.0
            )
            return 1.0

        # Closed-form QK-style alignment confidence between immutable origin & candidate tokens
        q_orig = F.normalize(
            torch.cat((origin.register_tokens.float(), origin.motion_tokens.float()), dim=1)[0],
            dim=-1,
        )
        k_cand = F.normalize(
            torch.cat((new_reg_m, new_pat_m), dim=1)[0],
            dim=-1,
        )
        align_mean = float((q_orig @ k_cand.T).mean().item())
        beta = float(torch.sigmoid(torch.tensor(temperature * align_mean)).item())
        if beta < min_accept_beta:
            return beta

        prev = self.entries.get((qf, "refresh"))
        if prev is not None:
            reg_m_blend = (1.0 - beta) * prev.register_tokens.float() + beta * new_reg_m
            reg_g_blend = (1.0 - beta) * prev.register_geo.float() + beta * new_reg_g
            if prev.motion_tokens.shape[1] == new_pat_m.shape[1]:
                pat_m_blend = (1.0 - beta) * prev.motion_tokens.float() + beta * new_pat_m
                pat_g_blend = (1.0 - beta) * prev.geometry_tokens.float() + beta * new_pat_g
            else:
                pat_m_blend = new_pat_m
                pat_g_blend = new_pat_g
        else:
            reg_m_blend = (1.0 - beta) * origin.register_tokens.float() + beta * new_reg_m
            reg_g_blend = (1.0 - beta) * origin.register_geo.float() + beta * new_reg_g
            pat_m_blend = new_pat_m
            pat_g_blend = new_pat_g

        self.entries[(qf, "refresh")] = QueryTokenEntry(
            query_frame=qf,
            patch_indices=idx,
            motion_tokens=pat_m_blend.to(torch.bfloat16),
            geometry_tokens=pat_g_blend.to(torch.bfloat16),
            register_tokens=reg_m_blend.to(torch.bfloat16),
            register_geo=reg_g_blend.to(torch.bfloat16),
            align_confidence=beta,
        )
        return beta

    def gather_context(
        self,
        active_frames_in_window: set[int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Gather compact bank tokens, prioritizing immutable origin entries before refresh entries."""
        mot_list: List[torch.Tensor] = []
        geo_list: List[torch.Tensor] = []
        total = 0
        # Sort so role == "origin" (0) always precedes "refresh" (1), then chronological order
        ordered = sorted(
            self.entries.items(),
            key=lambda kv: (0 if kv[0][1] == "origin" else 1, kv[0][0]),
        )
        for (q_frame, _role), entry in ordered:
            if q_frame in active_frames_in_window:
                continue
            m_tok = torch.cat((entry.register_tokens, entry.motion_tokens), dim=1)
            g_tok = torch.cat((entry.register_geo, entry.geometry_tokens), dim=1)
            if total + m_tok.shape[1] > self.max_tokens:
                break
            mot_list.append(m_tok)
            geo_list.append(g_tok)
            total += m_tok.shape[1]

        if not mot_list:
            return None, None
        return (
            torch.cat(mot_list, dim=1).to(device=device, dtype=dtype),
            torch.cat(geo_list, dim=1).to(device=device, dtype=dtype),
        )


@dataclass
class StaticTrajectoryEntry:
    """Compact static landmark tokens representing one past keyframe (LingBot-Map Trajectory Memory)."""

    frame_idx: int
    landmark_tokens: torch.Tensor  # [1, K, C] stored on CPU in bfloat16
    static_score: float


class StaticTrajectoryBank:
    """Maintains compressed per-frame static landmark & camera register tokens beyond W_max."""

    def __init__(
        self,
        tokens_per_frame: int = 16,
        max_tokens: int = 512,
        include_registers: bool = False,
    ):
        self.tokens_per_frame = max(0, int(tokens_per_frame))
        self.include_registers = bool(include_registers)
        min_budget = (5 if self.include_registers else 0) + max(1, self.tokens_per_frame)
        self.max_tokens = max(min_budget, int(max_tokens))
        self.entries: Dict[int, StaticTrajectoryEntry] = {}

    def clear(self) -> None:
        self.entries.clear()

    def _prune_if_needed(self) -> None:
        total = sum(int(e.landmark_tokens.shape[1]) for e in self.entries.values())
        if total <= self.max_tokens:
            return
        # Keep frame 0 immutable when pruning oldest intermediate frames
        removable = [f for f in sorted(self.entries.keys()) if f != 0]
        while total > self.max_tokens and removable:
            drop_f = removable.pop(0)
            ent = self.entries.pop(drop_f, None)
            if ent is not None:
                total -= int(ent.landmark_tokens.shape[1])

    def store_frame(
        self,
        frame_idx: int,
        frame_hidden: torch.Tensor,  # [5 + N_patch, C]
        dynamic_mask_patch: torch.Tensor,  # [H_p, W_p] or [N_patch]
        geo_conf_patch: torch.Tensor,  # [H_p, W_p] or [N_patch]
        grid_hw: Tuple[int, int],
    ) -> None:
        """Select spatially stratified static landmarks (+ optional 5 registers) and store."""
        hp, wp = grid_hw
        n_patch = hp * wp
        if frame_hidden.shape[0] < 5 + n_patch:
            return

        dyn_2d = dynamic_mask_patch.detach().float().reshape(hp, wp).clamp(0.0, 1.0)
        conf_2d = geo_conf_patch.detach().float().reshape(hp, wp).clamp(0.05, 1.0)
        score_2d = ((1.0 - dyn_2d) ** 2) * conf_2d

        token_chunks: List[torch.Tensor] = []
        if self.include_registers:
            token_chunks.append(frame_hidden[:5])

        k_target = min(self.tokens_per_frame, n_patch)
        if k_target > 0:
            g = max(1, int(round(k_target ** 0.5)))
            selected: List[int] = []
            used: set[int] = set()

            for gy in range(g):
                y0 = (gy * hp) // g
                y1 = max(y0 + 1, ((gy + 1) * hp) // g)
                for gx in range(g):
                    x0 = (gx * wp) // g
                    x1 = max(x0 + 1, ((gx + 1) * wp) // g)
                    cell = score_2d[y0:y1, x0:x1]
                    flat_pos = int(cell.argmax().item())
                    cy = y0 + flat_pos // (x1 - x0)
                    cx = x0 + flat_pos % (x1 - x0)
                    idx = cy * wp + cx
                    if idx not in used:
                        used.add(idx)
                        selected.append(idx)

            if len(selected) < k_target:
                order = score_2d.reshape(-1).argsort(descending=True).tolist()
                for idx in order:
                    if idx not in used:
                        used.add(idx)
                        selected.append(idx)
                    if len(selected) >= k_target:
                        break
            selected = selected[:k_target]
            idx_t = torch.tensor(selected, device=frame_hidden.device, dtype=torch.long)
            token_chunks.append(frame_hidden[5:][idx_t])

        if not token_chunks:
            return
        lm_tok = torch.cat(token_chunks, dim=0).detach().cpu().to(torch.bfloat16).unsqueeze(0)
        self.entries[int(frame_idx)] = StaticTrajectoryEntry(
            frame_idx=int(frame_idx),
            landmark_tokens=lm_tok,
            static_score=float(score_2d.mean().item()),
        )
        self._prune_if_needed()

    def gather_tokens(
        self,
        active_frames_in_window: set[int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        """Gather chronological landmark tokens for frames outside the active window."""
        chunks: List[torch.Tensor] = []
        total = 0
        for f_idx in sorted(self.entries.keys()):
            if f_idx in active_frames_in_window:
                continue
            tok = self.entries[f_idx].landmark_tokens
            if total + int(tok.shape[1]) > self.max_tokens:
                break
            chunks.append(tok)
            total += int(tok.shape[1])
        if not chunks:
            return None
        return torch.cat(chunks, dim=1).to(device=device, dtype=dtype)


def fastvggt_merge_tokens(
    features: torch.Tensor,  # [B=1, T * token_count, C]
    frames: int,
    token_count: int,
    protected_frame_mask: torch.Tensor,  # [T] bool (frames kept unmerged)
    static_saliency: Optional[torch.Tensor] = None,  # [B, T, N_patch]
    merge_ratio: float = 0.40,
    salient_keep_ratio: float = 0.35,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, object]]:
    """FastVGGT-inspired 3-part partitioning + bipartite soft merging for intermediate global loops.

    Always protects frame 0, all 5 register tokens per frame, all tokens of protected frames
    (e.g. chunk_new), and top `salient_keep_ratio` spatial tokens in non-protected frames.
    """
    bsz, total_tok, dim = features.shape
    n_patch = token_count - 5
    device = features.device
    if bsz != 1 or n_patch <= 4 or merge_ratio <= 0.0:
        return features, None, {"merged": False}

    prot_mask = torch.zeros(total_tok, dtype=torch.bool, device=device)
    for t in range(frames):
        base = t * token_count
        if t == 0 or bool(protected_frame_mask[t]):
            prot_mask[base : base + token_count] = True
        else:
            prot_mask[base : base + 5] = True
            k_sal = max(1, min(n_patch, int(round(n_patch * salient_keep_ratio))))
            if static_saliency is not None and static_saliency.shape[1] == frames:
                sal_idx = static_saliency[0, t].topk(k=k_sal, dim=-1).indices
                prot_mask[base + 5 + sal_idx] = True

    cand_idx = torch.nonzero(~prot_mask, as_tuple=False).squeeze(-1)
    if cand_idx.numel() < 4:
        return features, None, {"merged": False}

    src_cand = cand_idx[0::2]
    dst_cand = cand_idx[1::2]
    r_merge = min(int(src_cand.numel()), int(dst_cand.numel()), max(1, int(round(cand_idx.numel() * merge_ratio))))
    if r_merge <= 0:
        return features, None, {"merged": False}

    with torch.no_grad():
        x_src = F.normalize(features[0, src_cand].float(), dim=-1)
        x_dst = F.normalize(features[0, dst_cand].float(), dim=-1)
        sim = x_src @ x_dst.T
        best_sim, best_dst_pos = sim.max(dim=-1)
        top_src_sel = best_sim.topk(k=r_merge, dim=0).indices

    merged_src_global = src_cand[top_src_sel]
    target_dst_global = dst_cand[best_dst_pos[top_src_sel]]

    merged_flag = torch.zeros(total_tok, dtype=torch.bool, device=device)
    merged_flag[merged_src_global] = True
    kept_global = torch.nonzero(~merged_flag, as_tuple=False).squeeze(-1)

    global_to_kept = torch.full((total_tok,), -1, dtype=torch.long, device=device)
    global_to_kept[kept_global] = torch.arange(kept_global.numel(), device=device, dtype=torch.long)
    dst_kept_pos = global_to_kept[target_dst_global]

    # Build merged hidden tensor via mean pooling onto destination slots + log-size attention bias
    merged_seq = features[0, kept_global].clone()
    counts = torch.ones((kept_global.numel(),), device=device, dtype=features.dtype)
    merged_seq.index_add_(0, dst_kept_pos, features[0, merged_src_global].to(merged_seq.dtype))
    counts.index_add_(0, dst_kept_pos, torch.ones((r_merge,), device=device, dtype=features.dtype))
    merged_seq = merged_seq / counts.unsqueeze(-1)
    merge_key_bias = torch.log(counts.float()).view(1, 1, kept_global.numel())

    ctx: Dict[str, object] = {
        "merged": True,
        "total_tok": total_tok,
        "kept_global": kept_global,
        "merged_src_global": merged_src_global,
        "dst_kept_pos": dst_kept_pos,
    }
    return merged_seq.unsqueeze(0), merge_key_bias, ctx


def fastvggt_unmerge_tokens(
    merged_features: torch.Tensor,  # [1, N_kept, C]
    ctx: Dict[str, object],
) -> torch.Tensor:
    """Restore full [1, T * token_count, C] sequence from FastVGGT merged representation."""
    if not ctx.get("merged", False):
        return merged_features
    total_tok = int(ctx["total_tok"])  # type: ignore[arg-type]
    kept_global = ctx["kept_global"]  # type: ignore[assignment]
    merged_src_global = ctx["merged_src_global"]  # type: ignore[assignment]
    dst_kept_pos = ctx["dst_kept_pos"]  # type: ignore[assignment]

    out = torch.empty(
        (1, total_tok, merged_features.shape[-1]),
        device=merged_features.device,
        dtype=merged_features.dtype,
    )
    out[0, kept_global] = merged_features[0]
    out[0, merged_src_global] = merged_features[0, dst_kept_pos]
    return out
