"""Non-invasive frozen Pi4 adapter with DINOv3/Tracker/Mask caching and Dual-Branch Asymmetric KV Routing."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import AsymKVConfig
from .models.sparse_track_readout import SparseTrackReadout
from .memory.asym_kv_routing import (
    QueryTokenBank,
    StaticTrajectoryBank,
    compute_dynamic_keep_mask,
    compute_static_saliency,
    estimate_zeroshot_qk_dynamic_prior,
    fastvggt_merge_tokens,
    fastvggt_unmerge_tokens,
    flash_sdpa_with_rank1_key_bias,
    select_per_head_static_kv_indices,
)


class _LRUTensorCache:
    """Bounded CPU/GPU tensor cache to keep memory O(1) over infinite streams."""

    def __init__(self, max_items: int = 512):
        self.max_items = max_items
        self._store: OrderedDict[int, torch.Tensor] = OrderedDict()

    def get(self, key: int) -> Optional[torch.Tensor]:
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val

    def put(self, key: int, value: torch.Tensor) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self.max_items:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()


def _routed_global_block_forward(
    block: torch.nn.Module,
    features: torch.Tensor,
    keep_kv_mask: Optional[torch.Tensor] = None,
    gates: Optional[torch.Tensor] = None,
    modulation: Optional[Tuple[torch.Tensor, ...]] = None,
    bank_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    bank_logit_bias: float = 0.0,
    key_bias: Optional[torch.Tensor] = None,
    static_saliency: Optional[torch.Tensor] = None,
    dynamic_mask_patch: Optional[torch.Tensor] = None,
    historical_local_mask: Optional[torch.Tensor] = None,
    asym_cfg: Optional[AsymKVConfig] = None,
    return_qk: bool = False,
    return_ffn: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Mirror pi4.models.layers.Block.forward with FlashAttention-2 per-head KV routing + PAGE4D soft bias."""
    attention_scale = feedforward_scale = output_scale = 1
    if gates is not None:
        attention_scale, feedforward_scale, output_scale = gates.to(features.dtype).unbind(0)

    attention_input = block.norm1(features)
    if modulation is not None:
        attention_input = (1 + modulation[0]) * attention_input + modulation[1]

    attn = block.attn
    bsz, n_tok, dim = attention_input.shape
    head_dim = dim // attn.heads
    projected = attn.qkv(attention_input).reshape(bsz, n_tok, 3, attn.heads, head_dim)
    del attention_input
    query, key, value = projected.permute(2, 0, 3, 1, 4).unbind(0)
    del projected
    query = attn.q_norm(query).to(value.dtype)
    key = attn.k_norm(key).to(value.dtype)

    q_ret = query.detach() if return_qk else None
    k_ret = key.detach() if return_qk else None

    k_bias_sel = key_bias

    # Per-head hybrid selection (OVGGT FFN saliency + InfiniteVGGT key diversity) when available
    keep_kv_indices: Optional[torch.Tensor] = None
    if (
        static_saliency is not None
        and dynamic_mask_patch is not None
        and historical_local_mask is not None
        and asym_cfg is not None
        and asym_cfg.geo_keep_ratio < 1.0
    ):
        keep_kv_indices = select_per_head_static_kv_indices(
            key=key,
            static_saliency=static_saliency,
            dynamic_mask_patch=dynamic_mask_patch,
            historical_local_mask=historical_local_mask,
            keep_ratio=asym_cfg.geo_keep_ratio,
            saliency_weight=asym_cfg.geo_saliency_weight,
            per_head=asym_cfg.geo_per_head_selection,
        )

    if keep_kv_indices is not None:
        gather_idx = keep_kv_indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        key = torch.gather(key, 2, gather_idx)
        value = torch.gather(value, 2, gather_idx)
        if k_bias_sel is not None:
            k_bias_full = k_bias_sel.expand(bsz, attn.heads, n_tok)
            k_bias_sel = torch.gather(k_bias_full, 2, keep_kv_indices)
    elif keep_kv_mask is not None and not bool(keep_kv_mask.all()):
        key = key[:, :, keep_kv_mask, :]
        value = value[:, :, keep_kv_mask, :]
        if k_bias_sel is not None:
            k_bias_sel = k_bias_sel[:, :, keep_kv_mask]

    if bank_kv is not None:
        k_bank, v_bank = bank_kv
        n_main_k = key.shape[2]
        key = torch.cat((key, k_bank.to(key.dtype)), dim=2)
        value = torch.cat((value, v_bank.to(value.dtype)), dim=2)
        bias_val = float(bank_logit_bias)
        if k_bias_sel is not None:
            bank_bias_t = torch.full(
                (bsz, k_bias_sel.shape[1], k_bank.shape[2]),
                bias_val,
                device=k_bias_sel.device,
                dtype=k_bias_sel.dtype,
            )
            k_bias_sel = torch.cat((k_bias_sel, bank_bias_t), dim=2)
        elif abs(bias_val) > 1e-6:
            main_zeros = torch.zeros(
                (bsz, 1, n_main_k),
                device=key.device,
                dtype=key.dtype,
            )
            bank_bias_t = torch.full(
                (bsz, 1, k_bank.shape[2]),
                bias_val,
                device=key.device,
                dtype=key.dtype,
            )
            k_bias_sel = torch.cat((main_zeros, bank_bias_t), dim=2)

    attended = flash_sdpa_with_rank1_key_bias(query, key, value, key_bias=k_bias_sel)
    del query, key, value
    attention_output = attn.proj(attended.transpose(1, 2).reshape(bsz, n_tok, dim))
    del attended
    if block.residual_scales is not None:
        attention_output = attention_output * block.residual_scales[0]

    features = features + attention_scale * attention_output
    del attention_output
    feedforward_input = block.norm2(features)
    if modulation is not None:
        feedforward_input = (1 + modulation[2]) * feedforward_input + modulation[3]
    feedforward_output = block.mlp(feedforward_input)
    del feedforward_input
    if block.residual_scales is not None:
        feedforward_output = feedforward_output * block.residual_scales[1]

    out = output_scale * (features + feedforward_scale * feedforward_output)
    ffn_ret = feedforward_output if return_ffn else None
    return out, ffn_ret, q_ret, k_ret


def _project_bank_kv(
    block: torch.nn.Module,
    bank_features: torch.Tensor,
    bank_modulation: Optional[Tuple[torch.Tensor, ...]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project compact QueryTokenBank tokens into (K_bank, V_bank) for MotionDecoder.global_block."""
    attn_in = block.norm1(bank_features)
    if bank_modulation is not None:
        attn_in = (1 + bank_modulation[0]) * attn_in + bank_modulation[1]
    attn = block.attn
    bsz, n_tok, dim = attn_in.shape
    head_dim = dim // attn.heads
    projected = attn.qkv(attn_in).reshape(bsz, n_tok, 3, attn.heads, head_dim)
    _, key, value = projected.permute(2, 0, 3, 1, 4).unbind(0)
    key = attn.k_norm(key).to(value.dtype)
    return key, value


class FrozenPi4Adapter:
    """Wraps a frozen Pi4 model with per-frame caches and Asymmetric Dual-Branch Routing."""

    def __init__(
        self,
        model: torch.nn.Module,
        asym_cfg: Optional[AsymKVConfig] = None,
        max_cache_frames: int = 512,
    ):
        self.model = model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.asym_cfg = asym_cfg or AsymKVConfig()
        if self.asym_cfg.tracker_window_on_gpu and not getattr(
            self.model.tracker.head, "supports_device_buffers", False
        ):
            raise ValueError("GPU tracker windows require the Pi4 tracking device-buffer patch")
        if self.asym_cfg.sparse_origin_readout and (
            not self.asym_cfg.tracker_window_on_gpu
            or not getattr(self.model.tracker.head, "supports_sparse_readout", False)
        ):
            raise ValueError("Sparse origin readout requires GPU windows and the Pi4 sparse readout patch")

        self.dino_cache = _LRUTensorCache(max_items=max_cache_frames)
        self.dino_proto_cache: Dict[int, np.ndarray] = {}
        self.dino_pyramid_cache: Dict[int, np.ndarray] = {}
        self.tracker_feat_cache = _LRUTensorCache(max_items=max_cache_frames)
        self.motion_mask_cache = _LRUTensorCache(max_items=max_cache_frames)
        self.geo_conf_cache = _LRUTensorCache(max_items=max_cache_frames)

    def reset_caches(self) -> None:
        self.dino_cache.clear()
        self.dino_proto_cache.clear()
        self.dino_pyramid_cache.clear()
        self.tracker_feat_cache.clear()
        self.motion_mask_cache.clear()
        self.geo_conf_cache.clear()

    @staticmethod
    def normalize_images(images: torch.Tensor) -> torch.Tensor:
        images = images.float()
        mean = images.new_tensor((0.485, 0.456, 0.406)).reshape(1, 1, 3, 1, 1)
        std = images.new_tensor((0.229, 0.224, 0.225)).reshape(1, 1, 3, 1, 1)
        return (images - mean) / std

    def sample_dino_at_pixels(
        self,
        frame_idx: int,
        points_2d: np.ndarray,
        image_hw: Tuple[int, int],
    ) -> Optional[torch.Tensor]:
        """Bilinearly sample cached L2-normalized DINOv3 patch tokens [N_pts, 1024] on CPU."""
        cached = self.dino_cache.get(int(frame_idx))
        if cached is None or len(points_2d) == 0:
            return None
        h, w = image_hw
        hp, wp = h // 16, w // 16
        if cached.shape[0] != hp * wp:
            return None
        fmap = cached.float().transpose(0, 1).reshape(1, cached.shape[1], hp, wp)
        pts = np.asarray(points_2d, dtype=np.float32)
        gx = torch.from_numpy((pts[:, 0] + 0.5) * (2.0 / w) - 1.0)
        gy = torch.from_numpy((pts[:, 1] + 0.5) * (2.0 / h) - 1.0)
        grid = torch.stack((gx, gy), dim=-1).view(1, 1, -1, 2).clamp(-1.0, 1.0)
        sampled = F.grid_sample(fmap, grid, mode="bilinear", padding_mode="border", align_corners=False)
        feats = sampled[0, :, 0, :].transpose(0, 1)
        return F.normalize(feats, dim=-1, eps=1e-8)

    def get_frame_dino_tokens(self, frame_idx: int) -> Optional[torch.Tensor]:
        """Return cached CPU DINOv3 patch tokens [H_p*W_p, C] if still resident in LRU."""
        return self.dino_cache.get(int(frame_idx))

    def get_frame_dino_pyramid_prototype(
        self, frame_idx: int, image_hw: Tuple[int, int]
    ) -> Optional[np.ndarray]:
        """Return [4, C] float16 2x2 spatial-quadrant L2-normalized DINOv3 descriptors (~8 KB/kf CPU)."""
        idx = int(frame_idx)
        cached_pyr = self.dino_pyramid_cache.get(idx)
        if cached_pyr is not None:
            return cached_pyr
        cached = self.dino_cache.get(idx)
        if cached is None:
            return None
        hp, wp = int(image_hw[0]) // 16, int(image_hw[1]) // 16
        if hp < 2 or wp < 2 or cached.shape[0] != hp * wp:
            return None
        fmap = cached.float().reshape(hp, wp, -1)
        hm, wm = hp // 2, wp // 2
        quads = torch.stack(
            (
                fmap[:hm, :wm].mean(dim=(0, 1)),
                fmap[:hm, wm:].mean(dim=(0, 1)),
                fmap[hm:, :wm].mean(dim=(0, 1)),
                fmap[hm:, wm:].mean(dim=(0, 1)),
            ),
            dim=0,
        )
        quads = F.normalize(quads, dim=-1, eps=1e-8)
        arr = quads.numpy().astype(np.float16)
        self.dino_pyramid_cache[idx] = arr
        return arr

    def get_frame_dino_prototype(self, frame_idx: int) -> Optional[np.ndarray]:
        """Return L2-normalized [1024] DINOv3 global prototype vector (retained permanently on CPU)."""
        idx = int(frame_idx)
        cached_p = self.dino_proto_cache.get(idx)
        if cached_p is not None:
            return cached_p
        cached = self.dino_cache.get(idx)
        if cached is None:
            return None
        proto = cached.float().mean(dim=0)
        proto = F.normalize(proto, dim=-1, eps=1e-8)
        arr = proto.numpy().astype(np.float32)
        self.dino_proto_cache[idx] = arr
        return arr

    @torch.inference_mode()
    def encode_frames_cached(
        self,
        normalized_images: torch.Tensor,
        frame_indices: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """Run frozen DINOv3 Encoder once per frame index and reuse cached bf16 tokens."""
        bsz, t_len, _, _, _ = normalized_images.shape
        device = normalized_images.device
        if frame_indices is None or not self.asym_cfg.cache_dino_tokens or bsz != 1:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.model.encoder(normalized_images.flatten(0, 1))

        tokens_out: List[Optional[torch.Tensor]] = [None] * t_len
        missing_pos: List[int] = []
        missing_imgs: List[torch.Tensor] = []

        for local_i, g_idx in enumerate(frame_indices):
            cached = self.dino_cache.get(int(g_idx))
            if cached is not None:
                tokens_out[local_i] = cached.to(device=device, dtype=torch.bfloat16)
            else:
                missing_pos.append(local_i)
                missing_imgs.append(normalized_images[0, local_i])

        if missing_imgs:
            batch_miss = torch.stack(missing_imgs, dim=0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                enc_miss = self.model.encoder(batch_miss)
            for pos, g_pos in enumerate(missing_pos):
                g_idx = int(frame_indices[g_pos])
                tok = enc_miss[pos].detach()
                tok_cpu = tok.cpu().to(torch.bfloat16)
                self.dino_cache.put(g_idx, tok_cpu)
                proto = F.normalize(tok.float().mean(dim=0), dim=-1, eps=1e-8).cpu().numpy().astype(np.float32)
                self.dino_proto_cache[g_idx] = proto
                tokens_out[g_pos] = tok

        return torch.stack([t for t in tokens_out if t is not None], dim=0)

    def _gather_dyn_and_conf_patches(
        self,
        frame_indices: Sequence[int],
        grid_hw: Tuple[int, int],
        device: torch.device,
        zeroshot_dyn_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather [1, T, H_p, W_p] dynamic prob and geo confidence patches, filling missing frames via QK prior."""
        hp, wp = grid_hw
        dyn_patches = []
        conf_patches = []
        for t, g_idx in enumerate(frame_indices):
            m = self.motion_mask_cache.get(int(g_idx))
            c = self.geo_conf_cache.get(int(g_idx))
            if m is None:
                if zeroshot_dyn_prior is not None and t < zeroshot_dyn_prior.shape[0]:
                    dyn_patches.append(zeroshot_dyn_prior[t].to(device=device, dtype=torch.float32))
                else:
                    dyn_patches.append(torch.zeros(hp, wp, device=device, dtype=torch.float32))
            else:
                m_p = F.avg_pool2d(m.to(device).float()[None, None], 16, stride=16)[0, 0]
                dyn_patches.append(m_p)
            if c is None:
                conf_patches.append(torch.ones(hp, wp, device=device, dtype=torch.float32))
            else:
                c_p = F.avg_pool2d(c.to(device).float()[None, None], 16, stride=16)[0, 0]
                conf_patches.append(c_p)

        dyn_t = torch.stack(dyn_patches, dim=0).unsqueeze(0)
        conf_t = torch.stack(conf_patches, dim=0).unsqueeze(0)
        return dyn_t, conf_t

    def _build_geometry_soft_key_bias(
        self,
        dyn_t: torch.Tensor,
        grid_hw: Tuple[int, int],
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Build PAGE-4D [1, 1, T * (5 + N_patch)] zero-mean dynamic key logit bias (0 on registers)."""
        if not self.asym_cfg.geo_soft_bias_enabled or self.asym_cfg.geo_dyn_bias_lambda <= 0:
            return None
        _, t_len, hp, wp = dyn_t.shape
        n_patch = hp * wp
        dyn_flat = dyn_t.reshape(1, t_len, n_patch)
        if self.asym_cfg.geo_soft_bias_zero_mean:
            # Preserve per-frame softmax partition mass on cached frames while leaving uncached (0) untouched.
            effective_dyn = dyn_flat - dyn_flat.mean(dim=-1, keepdim=True)
        else:
            effective_dyn = dyn_flat
        bias_patch = -float(self.asym_cfg.geo_dyn_bias_lambda) * effective_dyn
        reg_zeros = torch.zeros((1, t_len, 5), device=device, dtype=torch.float32)
        return torch.cat((reg_zeros, bias_patch), dim=-1).reshape(1, 1, t_len * (5 + n_patch))

    def _build_motion_kv_mask(
        self,
        frame_indices: Sequence[int],
        historical_local_mask: torch.Tensor,
        query_bank: Optional[QueryTokenBank],
        grid_hw: Tuple[int, int],
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Build [T * (5 + N_patch)] bool keep-mask protecting dynamic & query regions."""
        t_len = len(frame_indices)
        hp, wp = grid_hw
        n_patch = hp * wp
        token_count = 5 + n_patch

        if not bool(historical_local_mask.any()):
            return None

        dyn_patches = []
        q_patches = torch.zeros((1, t_len, n_patch), dtype=torch.bool, device=device)
        for t, g_idx in enumerate(frame_indices):
            m = self.motion_mask_cache.get(int(g_idx))
            if m is None:
                dyn_patches.append(torch.ones(hp, wp, device=device))
            else:
                m_p = F.max_pool2d(m.to(device).float()[None, None], 16, stride=16)[0, 0]
                dyn_patches.append(m_p)
            if query_bank is not None:
                for role in ("origin", "refresh"):
                    entry = query_bank.entries.get((int(g_idx), role))
                    if entry is not None:
                        q_patches[0, t, entry.patch_indices.to(device)] = True

        dyn_t = torch.stack(dyn_patches, dim=0).unsqueeze(0)
        mot_keep = compute_dynamic_keep_mask(
            dyn_t,
            q_patches,
            keep_ratio=self.asym_cfg.mot_keep_ratio,
            dyn_threshold=self.asym_cfg.mot_dyn_threshold,
        )[0]

        keep = torch.ones((t_len, token_count), dtype=torch.bool, device=device)
        for t in range(t_len):
            if bool(historical_local_mask[t]):
                keep[t, 5:] = mot_keep[t]
        return keep.reshape(-1)

    @torch.inference_mode()
    def run_geometry(
        self,
        normalized_images: torch.Tensor,
        frame_indices: Optional[Sequence[int]] = None,
        historical_local_mask: Optional[torch.Tensor] = None,
        static_bank: Optional[StaticTrajectoryBank] = None,
        return_bank_hidden: bool = False,
        latent_adapter: Optional[torch.nn.Module] = None,
        latent_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run frozen Encoder + GeometryDecoder (with Asymmetric KV Routing, PAGE4D Bias, & StaticTrajectoryBank) + Heads."""
        from pi4.models.layers import patch_positions

        bsz, frames, _, height, width = normalized_images.shape
        device = normalized_images.device
        grid_hw = (height // 16, width // 16)
        positions = patch_positions(bsz * frames, grid_hw[0], grid_hw[1], device)

        bank_hidden: Optional[torch.Tensor] = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = self.encode_frames_cached(normalized_images, frame_indices)
            dec = self.model.geometry_decoder
            initial = torch.cat(
                (
                    dec.register_tokens.expand(bsz, frames, -1, -1).reshape(
                        bsz * frames, 5, 1024
                    ),
                    tokens,
                ),
                dim=1,
            )
            del tokens
            features = initial
            token_count = features.shape[1]

            asym_active = (
                self.asym_cfg.enabled
                and bsz == 1
                and frame_indices is not None
            )
            has_hist = (
                asym_active
                and historical_local_mask is not None
                and bool(historical_local_mask.any())
            )
            want_soft_bias = asym_active and self.asym_cfg.geo_soft_bias_enabled
            want_kv_prune = has_hist and self.asym_cfg.geo_keep_ratio < 1.0

            geo_bank_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
            if (
                static_bank is not None
                and self.asym_cfg.inject_static_trajectory_bank
                and bsz == 1
                and frame_indices is not None
            ):
                bank_tokens = static_bank.gather_tokens(
                    set(int(i) for i in frame_indices),
                    device=device,
                    dtype=features.dtype,
                )
                if bank_tokens is not None and bank_tokens.shape[1] > 0:
                    geo_bank_kv = _project_bank_kv(dec.global_block, bank_tokens)

            want_capture_bank = (
                bsz == 1
                and (
                    return_bank_hidden
                    or (static_bank is not None and self.asym_cfg.inject_static_trajectory_bank)
                )
            )
            capture_loop = min(15, max(0, int(self.asym_cfg.static_bank_end_loop)))

            last_ffn: Optional[torch.Tensor] = None
            zeroshot_dyn: Optional[torch.Tensor] = None
            cached_dyn_t: Optional[torch.Tensor] = None
            cached_conf_t: Optional[torch.Tensor] = None
            cached_key_bias: Optional[torch.Tensor] = None

            for index in range(16):
                features = dec.frame_block(
                    features.reshape(bsz * frames, token_count, 1024),
                    positions,
                    gates=dec.frame_gates(index, bsz * frames),
                )
                loop_bank_kv = (
                    geo_bank_kv
                    if (
                        geo_bank_kv is not None
                        and self.asym_cfg.static_bank_start_loop
                        <= index
                        <= self.asym_cfg.static_bank_end_loop
                    )
                    else None
                )
                if not asym_active and loop_bank_kv is None:
                    features = dec.global_block(
                        features.reshape(bsz, frames * token_count, 1024),
                        gates=dec.global_gates(index, bsz),
                    )
                elif index < 2 and loop_bank_kv is None:
                    capture_qk = (
                        index == 1
                        and self.asym_cfg.enable_zeroshot_qk_prior
                        and frames >= 2
                        and want_soft_bias
                    )
                    if capture_qk or want_kv_prune:
                        features, last_ffn, q1, k1 = _routed_global_block_forward(
                            dec.global_block,
                            features.reshape(bsz, frames * token_count, 1024),
                            gates=dec.global_gates(index, bsz),
                            return_qk=capture_qk,
                            return_ffn=want_kv_prune,
                        )
                        if capture_qk and q1 is not None and k1 is not None:
                            zeroshot_dyn = estimate_zeroshot_qk_dynamic_prior(
                                q1, k1, frames=frames, grid_hw=grid_hw
                            )
                            del q1, k1
                    else:
                        features = dec.global_block(
                            features.reshape(bsz, frames * token_count, 1024),
                            gates=dec.global_gates(index, bsz),
                        )
                else:
                    loop_key_bias = None
                    loop_saliency: Optional[torch.Tensor] = None
                    if asym_active and index >= 2:
                        assert frame_indices is not None
                        if cached_dyn_t is None or cached_conf_t is None:
                            cached_dyn_t, cached_conf_t = self._gather_dyn_and_conf_patches(
                                frame_indices, grid_hw, device, zeroshot_dyn_prior=zeroshot_dyn
                            )
                        has_dyn_signal = bool((cached_dyn_t > 1e-4).any())
                        if (
                            want_soft_bias
                            and has_dyn_signal
                            and self.asym_cfg.geo_soft_bias_start_loop
                            <= index
                            <= self.asym_cfg.geo_soft_bias_end_loop
                        ):
                            if cached_key_bias is None:
                                cached_key_bias = self._build_geometry_soft_key_bias(
                                    cached_dyn_t, grid_hw, device
                                )
                            loop_key_bias = cached_key_bias

                        if want_kv_prune and last_ffn is not None:
                            spatial_ffn = last_ffn.view(1, frames, token_count, -1)[:, :, 5:, :]
                            loop_saliency = compute_static_saliency(
                                spatial_ffn,
                                cached_dyn_t,
                                cached_conf_t,
                                grid_hw=grid_hw,
                                gamma=self.asym_cfg.geo_gamma,
                                sigma=self.asym_cfg.geo_sigma,
                                conf_floor=self.asym_cfg.geo_conf_floor,
                                spatial_alpha=self.asym_cfg.geo_spatial_alpha,
                            )

                    want_merge_loop = (
                        asym_active
                        and self.asym_cfg.enable_fastvggt_token_merge
                        and has_hist
                        and historical_local_mask is not None
                        and self.asym_cfg.fastvggt_start_loop <= index <= self.asym_cfg.fastvggt_end_loop
                    )
                    if want_merge_loop and historical_local_mask is not None:
                        assert cached_dyn_t is not None and cached_conf_t is not None
                        prot_frames = ~historical_local_mask
                        prot_frames[0] = True
                        sal_merge = (
                            (1.0 - cached_dyn_t.float().clamp(0.0, 1.0)).pow(2)
                            * cached_conf_t.float().clamp(0.05, 1.0)
                        ).reshape(1, frames, -1)
                        merged_feats, merge_bias, merge_ctx = fastvggt_merge_tokens(
                            features.reshape(bsz, frames * token_count, 1024),
                            frames=frames,
                            token_count=token_count,
                            protected_frame_mask=prot_frames,
                            static_saliency=sal_merge,
                            merge_ratio=self.asym_cfg.fastvggt_merge_ratio,
                            salient_keep_ratio=self.asym_cfg.fastvggt_salient_keep_ratio,
                        )
                        if merge_ctx.get("merged", False) and merge_bias is not None:
                            eff_bias = merge_bias
                            if loop_key_bias is not None:
                                kept_g = merge_ctx["kept_global"]  # type: ignore[index]
                                eff_bias = eff_bias + loop_key_bias[:, :, kept_g]  # type: ignore[index]
                            merged_out, _, _, _ = _routed_global_block_forward(
                                dec.global_block,
                                merged_feats,
                                gates=dec.global_gates(index, bsz),
                                bank_kv=loop_bank_kv,
                                bank_logit_bias=self.asym_cfg.static_bank_logit_bias,
                                key_bias=eff_bias,
                                return_ffn=False,
                            )
                            features = fastvggt_unmerge_tokens(merged_out, merge_ctx)
                        else:
                            features, last_ffn, _, _ = _routed_global_block_forward(
                                dec.global_block,
                                features.reshape(bsz, frames * token_count, 1024),
                                gates=dec.global_gates(index, bsz),
                                bank_kv=loop_bank_kv,
                                bank_logit_bias=self.asym_cfg.static_bank_logit_bias,
                                key_bias=loop_key_bias,
                                static_saliency=loop_saliency,
                                dynamic_mask_patch=cached_dyn_t if want_kv_prune else None,
                                historical_local_mask=historical_local_mask if want_kv_prune else None,
                                asym_cfg=self.asym_cfg if want_kv_prune else None,
                                return_ffn=want_kv_prune,
                            )
                    elif loop_key_bias is None and not want_kv_prune and loop_bank_kv is None:
                        features = dec.global_block(
                            features.reshape(bsz, frames * token_count, 1024),
                            gates=dec.global_gates(index, bsz),
                        )
                    else:
                        features, last_ffn, _, _ = _routed_global_block_forward(
                            dec.global_block,
                            features.reshape(bsz, frames * token_count, 1024),
                            gates=dec.global_gates(index, bsz),
                            bank_kv=loop_bank_kv,
                            bank_logit_bias=self.asym_cfg.static_bank_logit_bias,
                            key_bias=loop_key_bias,
                            static_saliency=loop_saliency,
                            dynamic_mask_patch=cached_dyn_t if want_kv_prune else None,
                            historical_local_mask=historical_local_mask if want_kv_prune else None,
                            asym_cfg=self.asym_cfg if want_kv_prune else None,
                            return_ffn=want_kv_prune,
                        )

                if (
                    latent_adapter is not None
                    and latent_state is not None
                    and latent_adapter.should_inject(index)
                ):
                    features, _ = latent_adapter.read_at_loop(
                        loop_index=index,
                        features=features.reshape(bsz, frames * token_count, 1024),
                        state=latent_state,
                        frames=frames,
                        token_count=token_count,
                    )

                if want_capture_bank and index == capture_loop:
                    bank_hidden = features.reshape(frames, token_count, 1024).detach()

            geometry = dec.readout(
                features.reshape(bsz * frames, token_count, 1024), positions
            )
        del features

        points, confidences = [], []
        ph_bs = max(1, int(getattr(self.asym_cfg, "point_head_batch_size", 1)))
        with torch.autocast("cuda", enabled=False):
            for frame_tokens in geometry[:, 5:].split(ph_bs):
                rays, log_depth, confidence, feature = self.model.point_head(
                    frame_tokens, height, width
                )
                coarse_depth = log_depth.exp().clamp_min(1e-6).log()
                points.append(self.model.depth_refiner(rays, coarse_depth, feature))
                confidences.append(confidence)
            local_points = torch.cat(points).reshape(bsz, frames, height, width, 3)
            confidence_probs = (
                torch.cat(confidences).reshape(bsz, frames, height, width).sigmoid()
            )
            cameras = self.model.camera_head(geometry, positions).reshape(bsz, frames, 4, 4)
            metric_scale = self.model.metric_head(geometry[:, 5:], positions[:, 5:], bsz)

        if frame_indices is not None and bsz == 1:
            for local_i, g_idx in enumerate(frame_indices):
                self.geo_conf_cache.put(
                    int(g_idx), confidence_probs[0, local_i].detach().cpu().to(torch.float16)
                )

        out: Dict[str, torch.Tensor] = {
            "initial": initial,
            "geometry": geometry,
            "positions": positions,
            "local_points": local_points,
            "camera_poses": cameras,
            "metric_scale": metric_scale,
            "confidence": confidence_probs,
        }
        if bank_hidden is not None:
            out["bank_hidden"] = bank_hidden
        return out

    def run_geometry_trainable_chunk(
        self,
        normalized_images: torch.Tensor,
        latent_adapter: Optional[torch.nn.Module],
        latent_state: Optional[torch.Tensor],
        frame_indices: Optional[Sequence[int]] = None,
        depth_sample_indices: Optional[Sequence[int]] = None,
        use_checkpointing: bool = True,
        patch_positions_fn=None,
        use_depth_refiner: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Differentiable GeometryDecoder chunk pass for Route B / Phase 2 LatentAdapter TBPTT training.

        When `latent_adapter is None` or `latent_state is None` (e.g., Chunk 0 frozen reference anchor
        under `skip_first_chunk=True`), runs the entire frozen GeometryDecoder + heads under `torch.no_grad()`
        with zero activation overhead and exact inference parity.

        Otherwise runs frozen encoder + loops 0..start_loop under torch.no_grad(), then injects the trainable
        O(1) LatentRecurrentCrossChunkAdapter at loops start_loop..end_loop with optional gradient
        checkpointing on frozen blocks so 99% of Pi4 stays frozen.
        """
        if patch_positions_fn is None:
            from pi4.models.layers import patch_positions as patch_positions_fn

        bsz, frames, _, height, width = normalized_images.shape
        device = normalized_images.device
        grid_hw = (height // 16, width // 16)
        positions = patch_positions_fn(bsz * frames, grid_hw[0], grid_hw[1], device)
        dec = self.model.geometry_decoder
        start_loop = int(getattr(latent_adapter, "start_loop", 12)) if latent_adapter is not None else 16
        num_loops = int(getattr(dec.frame_gates, "encoding", torch.empty(16, 1)).shape[0])

        amp_ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else nullcontext()
        )
        fp32_ctx = (
            torch.autocast("cuda", enabled=False)
            if device.type == "cuda"
            else nullcontext()
        )

        # Fast frozen anchor path (Chunk 0 / post-reset chunk 0 when skip_first_chunk=True)
        if latent_adapter is None or latent_state is None:
            with torch.no_grad(), amp_ctx:
                if frame_indices is not None and self.asym_cfg.cache_dino_tokens and bsz == 1:
                    tokens = self.encode_frames_cached(normalized_images, frame_indices)
                else:
                    tokens = self.model.encoder(normalized_images.flatten(0, 1))
                reg = dec.register_tokens.expand(bsz, frames, -1, -1).reshape(bsz * frames, 5, -1)
                features = torch.cat((reg, tokens), dim=1)
                token_count = features.shape[1]
                hidden_dim = features.shape[-1]
                for index in range(num_loops):
                    features = dec.frame_block(
                        features.reshape(bsz * frames, token_count, hidden_dim),
                        positions,
                        gates=dec.frame_gates(index, bsz * frames),
                    )
                    features = dec.global_block(
                        features.reshape(bsz, frames * token_count, hidden_dim),
                        gates=dec.global_gates(index, bsz),
                    )
                geometry = dec.readout(features.reshape(bsz * frames, token_count, hidden_dim), positions)
            with torch.no_grad(), fp32_ctx:
                cameras = self.model.camera_head(geometry, positions).reshape(bsz, frames, 4, 4)
                sampled_local_points: Optional[torch.Tensor] = None
                sampled_conf: Optional[torch.Tensor] = None
                if depth_sample_indices is not None and len(depth_sample_indices) > 0:
                    idx_t = torch.as_tensor(list(depth_sample_indices), device=device, dtype=torch.long)
                    sub_tokens = geometry.reshape(bsz, frames, token_count, hidden_dim)[:, idx_t, 5:, :]
                    sub_flat = sub_tokens.reshape(bsz * len(depth_sample_indices), token_count - 5, hidden_dim)
                    rays, log_depth, confidence, feat = self.model.point_head(sub_flat, height, width)
                    if use_depth_refiner:
                        coarse_depth = log_depth.exp().clamp_min(1e-6).log()
                        pts = self.model.depth_refiner(rays, coarse_depth, feat)
                    else:
                        depth_z = log_depth.exp().clamp_min(1e-6)[..., None]
                        pts = torch.cat((rays * depth_z, depth_z), dim=-1)
                    sampled_local_points = pts.reshape(bsz, len(depth_sample_indices), height, width, 3)
                    sampled_conf = confidence.reshape(bsz, len(depth_sample_indices), height, width).sigmoid()
            out_frozen: Dict[str, torch.Tensor] = {
                "geometry": geometry.reshape(bsz, frames, token_count, hidden_dim),
                "camera_poses": cameras,
                "delta_reg_loss": torch.zeros((), device=device, dtype=torch.float32),
            }
            if sampled_local_points is not None:
                out_frozen["sampled_local_points"] = sampled_local_points
            if sampled_conf is not None:
                out_frozen["sampled_confidence"] = sampled_conf
            return out_frozen

        # Prefix: frozen encoder + loops up to start_loop's frame/global blocks under no_grad()
        with torch.no_grad(), amp_ctx:
            if frame_indices is not None and self.asym_cfg.cache_dino_tokens and bsz == 1:
                tokens = self.encode_frames_cached(normalized_images, frame_indices)
            else:
                tokens = self.model.encoder(normalized_images.flatten(0, 1))
            reg = dec.register_tokens.expand(bsz, frames, -1, -1).reshape(bsz * frames, 5, -1)
            features = torch.cat((reg, tokens), dim=1)
            token_count = features.shape[1]
            hidden_dim = features.shape[-1]

            for index in range(min(start_loop + 1, num_loops)):
                features = dec.frame_block(
                    features.reshape(bsz * frames, token_count, hidden_dim),
                    positions,
                    gates=dec.frame_gates(index, bsz * frames),
                )
                features = dec.global_block(
                    features.reshape(bsz, frames * token_count, hidden_dim),
                    gates=dec.global_gates(index, bsz),
                )

        # Differentiable suffix: adapter injection at start_loop..end_loop + readout + heads
        features = features.detach().clone()
        delta_reg_total = features.new_zeros((), dtype=torch.float32)

        with amp_ctx:
            if start_loop < num_loops and latent_adapter.should_inject(start_loop):
                features, d_loss = latent_adapter.read_at_loop(
                    loop_index=start_loop,
                    features=features.reshape(bsz, frames * token_count, hidden_dim),
                    state=latent_state,
                    frames=frames,
                    token_count=token_count,
                )
                delta_reg_total = delta_reg_total + d_loss

            for index in range(start_loop + 1, num_loops):
                f_in = features.reshape(bsz * frames, token_count, hidden_dim)
                f_gates = dec.frame_gates(index, bsz * frames)
                if use_checkpointing and f_in.requires_grad:
                    features = torch.utils.checkpoint.checkpoint(
                        lambda x, p, g: dec.frame_block(x, p, gates=g),
                        f_in,
                        positions,
                        f_gates,
                        use_reentrant=False,
                    )
                else:
                    features = dec.frame_block(f_in, positions, gates=f_gates)

                g_in = features.reshape(bsz, frames * token_count, hidden_dim)
                g_gates = dec.global_gates(index, bsz)
                if use_checkpointing and g_in.requires_grad:
                    features = torch.utils.checkpoint.checkpoint(
                        lambda x, g: dec.global_block(x, gates=g),
                        g_in,
                        g_gates,
                        use_reentrant=False,
                    )
                else:
                    features = dec.global_block(g_in, gates=g_gates)

                if latent_adapter.should_inject(index):
                    features, d_loss = latent_adapter.read_at_loop(
                        loop_index=index,
                        features=features.reshape(bsz, frames * token_count, hidden_dim),
                        state=latent_state,
                        frames=frames,
                        token_count=token_count,
                    )
                    delta_reg_total = delta_reg_total + d_loss

            r_in = features.reshape(bsz * frames, token_count, hidden_dim)
            if use_checkpointing and r_in.requires_grad:
                geometry = torch.utils.checkpoint.checkpoint(
                    lambda x, p: dec.readout(x, p),
                    r_in,
                    positions,
                    use_reentrant=False,
                )
            else:
                geometry = dec.readout(r_in, positions)

        with fp32_ctx:
            if use_checkpointing and geometry.requires_grad:
                cameras = torch.utils.checkpoint.checkpoint(
                    lambda g, p: self.model.camera_head(g, p),
                    geometry,
                    positions,
                    use_reentrant=False,
                ).reshape(bsz, frames, 4, 4)
            else:
                cameras = self.model.camera_head(geometry, positions).reshape(bsz, frames, 4, 4)
            sampled_local_points: Optional[torch.Tensor] = None
            sampled_conf: Optional[torch.Tensor] = None
            if depth_sample_indices is not None and len(depth_sample_indices) > 0:
                idx_t = torch.as_tensor(list(depth_sample_indices), device=device, dtype=torch.long)
                sub_tokens = geometry.reshape(bsz, frames, token_count, hidden_dim)[:, idx_t, 5:, :]
                sub_flat = sub_tokens.reshape(bsz * len(depth_sample_indices), token_count - 5, hidden_dim)

                def _point_and_refine(sf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                    rays, log_depth, confidence, feat = self.model.point_head(sf, height, width)
                    if use_depth_refiner:
                        coarse_depth = log_depth.exp().clamp_min(1e-6).log()
                        pts_out = self.model.depth_refiner(rays, coarse_depth, feat)
                    else:
                        depth_z = log_depth.exp().clamp_min(1e-6)[..., None]
                        pts_out = torch.cat((rays * depth_z, depth_z), dim=-1)
                    return pts_out, confidence

                if use_checkpointing and sub_flat.requires_grad:
                    pts, confidence = torch.utils.checkpoint.checkpoint(
                        _point_and_refine,
                        sub_flat,
                        use_reentrant=False,
                    )
                else:
                    pts, confidence = _point_and_refine(sub_flat)
                sampled_local_points = pts.reshape(bsz, len(depth_sample_indices), height, width, 3)
                sampled_conf = confidence.reshape(bsz, len(depth_sample_indices), height, width).sigmoid()

        out: Dict[str, torch.Tensor] = {
            "geometry": geometry.reshape(bsz, frames, token_count, hidden_dim),
            "camera_poses": cameras,
            "delta_reg_loss": delta_reg_total,
        }
        if sampled_local_points is not None:
            out["sampled_local_points"] = sampled_local_points
        if sampled_conf is not None:
            out["sampled_confidence"] = sampled_conf
        return out

    @torch.inference_mode()
    def refine_camera_poses_static_weighted(
        self,
        geometry: torch.Tensor,
        positions: torch.Tensor,
        dynamic_mask: np.ndarray | torch.Tensor,
        geo_conf: np.ndarray | torch.Tensor,
        gamma: float = 2.0,
    ) -> torch.Tensor:
        """Training-free static-confidence weighted CameraHead pooling replacing uniform patch mean."""
        cam_head = self.model.camera_head
        device = geometry.device
        t_len = geometry.shape[0]
        with torch.autocast(device_type=device.type, enabled=False):
            features = cam_head.projects(geometry.float())
            for block in cam_head.blocks:
                features = block(features, positions)
            features = cam_head.linear_out(features)[:, 5:]
            for block in cam_head.res_conv:
                features = block(features)

            dyn_t = torch.as_tensor(dynamic_mask, device=device, dtype=torch.float32)
            conf_t = torch.as_tensor(geo_conf, device=device, dtype=torch.float32)
            if dyn_t.ndim == 3:
                dyn_t = dyn_t.unsqueeze(1)
            if conf_t.ndim == 3:
                conf_t = conf_t.unsqueeze(1)

            dyn_p = F.avg_pool2d(dyn_t.clamp(0.0, 1.0), 16, stride=16)[:, 0].reshape(t_len, -1)
            conf_p = F.avg_pool2d(conf_t.clamp(0.05, 1.0), 16, stride=16)[:, 0].reshape(t_len, -1)
            weights = (1.0 - dyn_p).clamp(0.0, 1.0).pow(gamma) * conf_p
            n_patch = weights.shape[1]
            w_sum = weights.sum(dim=1, keepdim=True)
            low_static = w_sum < (0.10 * n_patch)
            uniform = torch.full_like(weights, 1.0 / max(1, n_patch))
            w_norm = torch.where(low_static, uniform, weights / w_sum.clamp_min(1e-6))

            pooled = (features * w_norm.unsqueeze(-1)).sum(dim=1)
            mlp_feat = cam_head.more_mlps(pooled)
            raw_pose = cam_head.pose(mlp_feat.float())

            rotation = raw_pose[:, 3:].reshape(-1, 3, 3)
            left, _, right = torch.svd(F.normalize(rotation, dim=-1).transpose(-2, -1))
            determinant = torch.det(right @ left.transpose(-2, -1))
            rotation = torch.cat(
                (right[:, :, :-1], right[:, :, -1:] * determinant[:, None, None]), dim=-1
            ) @ left.transpose(-2, -1)
            pose = torch.zeros(t_len, 4, 4, device=device, dtype=torch.float32)
            pose[:, :3, :3] = rotation
            pose[:, :3, 3] = raw_pose[:, :3]
            pose[:, 3, 3] = 1.0
            return pose

    @torch.inference_mode()
    def run_motion_decoder(
        self,
        initial: torch.Tensor,
        geometry: torch.Tensor,
        positions: torch.Tensor,
        frames: int,
        frame_indices: Optional[Sequence[int]] = None,
        historical_local_mask: Optional[torch.Tensor] = None,
        query_bank: Optional[QueryTokenBank] = None,
        height: int = 512,
        width: int = 512,
    ) -> torch.Tensor:
        """Run frozen MotionDecoder with optional Asymmetric Dynamic KV + TTT-gated QueryTokenBank injection."""
        bsz = 1
        token_count = initial.shape[1]
        grid_hw = (height // 16, width // 16)
        device = initial.device
        mdec = self.model.motion_decoder

        use_routed = (
            self.asym_cfg.enabled
            and frame_indices is not None
            and historical_local_mask is not None
            and bool(historical_local_mask.any())
        )
        mot_kv_mask: Optional[torch.Tensor] = None
        bank_mot: Optional[torch.Tensor] = None
        bank_geo: Optional[torch.Tensor] = None
        if use_routed:
            mot_kv_mask = self._build_motion_kv_mask(
                frame_indices, historical_local_mask, query_bank, grid_hw, device
            )
            if query_bank is not None and self.asym_cfg.inject_query_bank:
                bank_mot, bank_geo = query_bank.gather_context(
                    set(int(i) for i in frame_indices), device=device, dtype=initial.dtype
                )

        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = initial
            for index in range(8):
                frame_geometry = geometry.reshape(bsz * frames, token_count, 1024)
                features = mdec.frame_block(
                    features.reshape_as(frame_geometry),
                    positions,
                    gates=mdec.frame_gates(index, bsz * frames),
                    modulation=mdec.frame_condition(frame_geometry, index),
                )
                global_geometry = geometry.reshape(bsz, frames * token_count, 1024)
                global_mod = mdec.global_condition(global_geometry, index)
                if use_routed:
                    bank_kv = None
                    if bank_mot is not None and bank_geo is not None:
                        bank_mod = mdec.global_condition(bank_geo, index)
                        bank_kv = _project_bank_kv(mdec.global_block, bank_mot, bank_mod)
                    features, _, _, _ = _routed_global_block_forward(
                        mdec.global_block,
                        features.reshape_as(global_geometry),
                        keep_kv_mask=mot_kv_mask,
                        gates=mdec.global_gates(index, bsz),
                        modulation=global_mod,
                        bank_kv=bank_kv,
                    )
                else:
                    features = mdec.global_block(
                        features.reshape_as(global_geometry),
                        gates=mdec.global_gates(index, bsz),
                        modulation=global_mod,
                    )
            motion_full = mdec.readout(
                features.reshape(bsz * frames, token_count, 1024), positions
            ).float()
        return motion_full

    @torch.inference_mode()
    def extract_tracker_features_cached(
        self,
        motion_spatial: torch.Tensor,
        normalized_images: torch.Tensor,
        frame_indices: Sequence[int],
        refresh_indices: Optional[set[int]] = None,
    ) -> torch.Tensor:
        """Compute/reuse per-frame [frames, 64, H//2, W//2] tracker features in CPU RAM."""
        from pi4.models.heads.tracking import _framewise
        from pi4.models.layers import feature_pyramid

        _, frames, _, height, width = normalized_images.shape
        tracker = self.model.tracker
        mean = normalized_images.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = normalized_images.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]

        out_feats = torch.empty(frames, 64, height // 2, width // 2, dtype=torch.bfloat16)
        compute_pos: List[int] = []
        for local_i, g_idx in enumerate(frame_indices):
            g_idx = int(g_idx)
            cached = None if (refresh_indices and g_idx in refresh_indices) else self.tracker_feat_cache.get(g_idx)
            if cached is not None and self.asym_cfg.cache_tracker_features:
                out_feats[local_i].copy_(cached)
            else:
                compute_pos.append(local_i)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(compute_pos), 8):
                batch_pos = compute_pos[start : start + 8]
                motion_list = []
                for p in batch_pos:
                    projected = tracker.proj(motion_spatial[p : p + 1].float())
                    motion_list.append(
                        tracker.motion_features(feature_pyramid(projected, height, width, 4))[0]
                    )
                imgs_sel = normalized_images[0, batch_pos]
                rgb = tracker.rgb_encoder((imgs_sel * std + mean).clamp(0, 1))
                values = _framewise(
                    tracker.head.fmap_conv,
                    torch.cat((torch.cat(motion_list).to(rgb.dtype), rgb), dim=1),
                    chunk_size=1,
                )
                for j, p in enumerate(batch_pos):
                    val_cpu = values[j].detach().cpu().to(torch.bfloat16)
                    out_feats[p].copy_(val_cpu)
                    if self.asym_cfg.cache_tracker_features:
                        self.tracker_feat_cache.put(int(frame_indices[p]), val_cpu)
                del motion_list, rgb, values
        if self.asym_cfg.tracker_window_on_gpu:
            out_feats = out_feats.to(tracker.head.fmap_conv.weight.device)
        return out_feats

    @torch.inference_mode()
    def track_from_query_frame(
        self,
        query_global_idx: int,
        window_tracker_feats: torch.Tensor,
        window_global_indices: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Pi4 TrackingHead for a specific query frame (even if distant/outside window)."""
        win_list = [int(i) for i in window_global_indices]
        q_idx = int(query_global_idx)
        device = next(self.model.parameters()).device

        with torch.autocast("cuda", dtype=torch.bfloat16):
            if q_idx in win_list:
                q_local = win_list.index(q_idx)
                if q_local == 0:
                    tracks, vis_logits, conf_logits = self.model.tracker.head(window_tracker_feats.unsqueeze(0))
                    return (
                        tracks[0].to(device),
                        vis_logits[0].sigmoid().to(device),
                        conf_logits[0].sigmoid().to(device),
                    )
                t_len = len(win_list)
                order = torch.arange(t_len)
                order = (order + q_local) % t_len
                restore = order.argsort()
                seq = window_tracker_feats[order].unsqueeze(0)
                tracks, vis_logits, conf_logits = self.model.tracker.head(seq)
                return (
                    tracks[0, restore].to(device),
                    vis_logits[0, restore].sigmoid().to(device),
                    conf_logits[0, restore].sigmoid().to(device),
                )

            q_feat = self.tracker_feat_cache.get(q_idx)
            if q_feat is None:
                raise KeyError(f"Tracker feature for distant query_frame={q_idx} is missing from cache")
            q_feat = q_feat.to(window_tracker_feats.device)
            seq = torch.cat((q_feat.unsqueeze(0), window_tracker_feats), dim=0).unsqueeze(0)
            tracks, vis_logits, conf_logits = self.model.tracker.head(seq)
            return (
                tracks[0, 1:].to(device),
                vis_logits[0, 1:].sigmoid().to(device),
                conf_logits[0, 1:].sigmoid().to(device),
            )

    @torch.inference_mode()
    def track_origin_points(self, query_frame, features, frame_ids, xy):
        """The origin subwindow starts at its query frame or follows a cached earlier frame."""
        outside = frame_ids[0] != query_frame
        if outside:
            if query_frame in frame_ids:
                raise ValueError("Origin window must begin at the in-window query")
            anchor = self.tracker_feat_cache.get(query_frame)
            if anchor is None:
                raise KeyError(f"Missing cached tracker feature for query frame {query_frame}")
            features = torch.cat((anchor.to(features.device)[None], features))
        points = torch.as_tensor(xy, dtype=torch.float32, device=features.device)
        readout = SparseTrackReadout(points, *features.shape[-2:])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            samples = self.model.tracker.head(features.unsqueeze(0), point_readout=readout)
        return samples[1:] if outside else samples

    @torch.inference_mode()
    def run_motion_mask_cached(
        self,
        motion_spatial: torch.Tensor,
        normalized_images: torch.Tensor,
        frame_indices: Sequence[int],
        new_only_indices: Optional[set[int]] = None,
    ) -> torch.Tensor:
        """Run expensive 1024x1024 Hiera MotionMask only on newly arriving frames."""
        _, frames, _, _, _ = normalized_images.shape
        device = normalized_images.device
        masks_out: List[Optional[torch.Tensor]] = [None] * frames
        miss_pos: List[int] = []

        for local_i, g_idx in enumerate(frame_indices):
            g_idx = int(g_idx)
            cached = self.motion_mask_cache.get(g_idx)
            if (
                cached is not None
                and self.asym_cfg.cache_motion_mask
                and (new_only_indices is None or g_idx not in new_only_indices)
            ):
                masks_out[local_i] = cached.to(device=device, dtype=torch.float32)
            else:
                miss_pos.append(local_i)

        if miss_pos:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.model.motion_mask(
                    motion_spatial[miss_pos], normalized_images[0, miss_pos]
                )
            probs = logits.float().sigmoid()
            for j, pos in enumerate(miss_pos):
                p_cpu = probs[j].detach().cpu().to(torch.float16)
                self.motion_mask_cache.put(int(frame_indices[pos]), p_cpu)
                masks_out[pos] = probs[j]

        return torch.stack([m for m in masks_out if m is not None], dim=0)

    @torch.inference_mode()
    def forward_exact_window(
        self,
        images: torch.Tensor,
        query_frame: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Exact single-window inference matching upstream Pi4.forward numerically."""
        return self.model(images, query_frame=query_frame)
