"""Inference-only storage and batching choices for the frozen B200 Tier-1 tracker."""
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@contextmanager
def fast_tracker(pipe, temporal_chunk=64):
    from pi4.models.heads import tracking

    if temporal_chunk not in (64, 256, 1024):
        raise ValueError("Unsupported temporal microbatch")
    adapter = pipe.adapter
    if not adapter.asym_cfg.tracker_window_on_gpu or adapter.model.training:
        raise ValueError("The fast path requires an eval model with GPU tracker windows")
    original_sample = adapter.sample_dino_at_pixels
    original_track = adapter.track_from_query_frame
    original_reset = adapter.reset_caches
    original_framewise = tracking._framewise
    maps = OrderedDict()
    weights = []

    def reset():
        maps.clear()
        original_reset()

    def sample(frame_idx, points_2d, image_hw):
        frame_idx = int(frame_idx)
        cached = adapter.dino_cache.get(frame_idx)
        if cached is None or len(points_2d) == 0:
            return None
        h, w = image_hw
        hp, wp = h // 16, w // 16
        if cached.shape[0] != hp * wp:
            return None
        saved = maps.get(frame_idx)
        if saved is None or saved[0] is not cached:
            fmap = cached.float().transpose(0, 1).reshape(1, cached.shape[1], hp, wp)
            maps[frame_idx] = (cached, fmap)
            if len(maps) > 64:
                maps.popitem(last=False)
        else:
            fmap = saved[1]
        maps.move_to_end(frame_idx)
        pts = np.asarray(points_2d, dtype=np.float32)
        gx = torch.from_numpy((pts[:, 0] + 0.5) * (2.0 / w) - 1.0)
        gy = torch.from_numpy((pts[:, 1] + 0.5) * (2.0 / h) - 1.0)
        grid = torch.stack((gx, gy), dim=-1).view(1, 1, -1, 2).clamp(-1.0, 1.0)
        sampled = F.grid_sample(fmap, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return F.normalize(sampled[0, :, 0, :].transpose(0, 1), dim=-1, eps=1e-8)

    def track(q, features, indices):
        if features.is_cuda and len(indices) and int(indices[0]) == int(q):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                coords, vis, conf = adapter.model.tracker.head(features.unsqueeze(0))
                return coords[0], vis[0].sigmoid(), conf[0].sigmoid()
        return original_track(q, features, indices)

    def framewise(op, values, chunk_size=8):
        if chunk_size == 64 and isinstance(op, tracking.Block):
            chunk_size = temporal_chunk
        return original_framewise(op, values, chunk_size)

    try:
        # All these tracker projections already run inside BF16 autocast. The final
        # coordinate and upsampling convolutions have explicit FP32 inputs and weights.
        for name, module in adapter.model.tracker.head.named_modules():
            if not isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                continue
            if name.startswith(("flow_head.", "upsample_weight.")):
                continue
            if module.weight.requires_grad:
                raise ValueError("Expected frozen tracker projections")
            weights.append((module, module.weight.data, module.bias.data if module.bias is not None else None))
            module.to(torch.bfloat16)
        adapter.reset_caches = reset
        adapter.sample_dino_at_pixels = sample
        adapter.track_from_query_frame = track
        if temporal_chunk != 64:
            tracking._framewise = framewise
        yield
    finally:
        adapter.sample_dino_at_pixels = original_sample
        adapter.track_from_query_frame = original_track
        adapter.reset_caches = original_reset
        tracking._framewise = original_framewise
        for module, weight, bias in weights:
            module.weight.data = weight
            if bias is not None:
                module.bias.data = bias
        maps.clear()

