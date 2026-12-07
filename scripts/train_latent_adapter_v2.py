#!/usr/bin/env python3
"""Phase 2 Trainer: Multi-Domain Basin-Conditioned O(1) LatentAdapter v2 on Frozen Pi4.

Trains ONLY the lightweight (~5M params, 32 KB O(1) state) LatentRecurrentCrossChunkAdapter v2
across 7 real+synthetic domains (DL3DV, Waymo 5-cam, ScanNet, ScanNet++, WildRGBD, vKITTI,
PointOdyssey train — ZERO test/benchmark leakage!) using strictly scale-invariant multi-chunk
geometric consistency losses:
  1. Frozen-anchor Chunk 0 (`skip_first_chunk=True`): Chunk 0 runs pure frozen Pi4 under no_grad(),
     providing an immutable gauge & metric-scale anchor (zero trivial collapse!).
  2. Full TBPTT over Chunks 1..K-1 (default K=4, 32 new + 8 overlap = 136 frames at 512x384):
     - Intra-chunk relative rotation & scale-normalized translation loss
     - Step-to-step AND anchor-to-chunk-0 cross-chunk log-scale consistency loss
     - Dimensionless overlap-anchored SE(3) cross-chunk pose chaining loss
     - Clip-anchored scale-invariant log-depth loss + overlap-frame cross-chunk depth seam loss
     - Mild zero-drift L2 delta regularization
  3. Random mid-clip basin-reset augmentation (`basin_reset_prob=0.10`) matching Level-1 Basin GCR.
  4. EMA weights + deterministic multi-domain held-out validation + step-0 frozen-Pi4 baseline check.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import multiprocessing as mp
from pathlib import Path
import queue
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.config import ExperimentConfig, load_config
from asymstream_pi4.datasets.mugen_h5 import (
    MugenH5MultiDomainSampler,
    StreamingClipSample,
    default_b200_train_domains,
    default_b200_val_domains,
)
from asymstream_pi4.models.latent_adapter import LatentRecurrentCrossChunkAdapter
from asymstream_pi4.pi4_adapter import FrozenPi4Adapter


def compute_streaming_adapter_v2_loss(
    chunk_poses: Sequence[torch.Tensor],
    chunk_gt_poses: Sequence[torch.Tensor],
    chunk_overlap_len: int,
    chunk_pred_depths: Sequence[Optional[torch.Tensor]],
    chunk_gt_depths: Sequence[Optional[torch.Tensor]],
    chunk_ov_pred_depths_prev: Sequence[Optional[torch.Tensor]],
    chunk_ov_pred_depths_cur: Sequence[Optional[torch.Tensor]],
    delta_reg_losses: Sequence[torch.Tensor],
    active_chunk_mask: Optional[Sequence[bool]] = None,
    basin_reset_before: Optional[Sequence[bool]] = None,
    w_intra_rot: float = 1.0,
    w_intra_trans: float = 1.0,
    w_cross_scale: float = 2.0,
    w_cross_pose: float = 2.0,
    w_depth: float = 1.0,
    w_ov_depth: float = 0.5,
    w_reg: float = 5e-3,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Strictly scale-invariant multi-chunk pose, scale, and depth consistency loss.

    Invariant to multiplying all GT poses and GT depths by ANY positive constant `c > 0`,
    so indoor RGB-D (0.5 m), arbitrary-scale COLMAP (DL3DV), and outdoor driving (80 m Waymo/vKITTI)
    produce balanced, dimensionless gradients.
    """
    n_k = len(chunk_poses)
    assert n_k == len(chunk_gt_poses) >= 1
    device = chunk_poses[0].device

    if active_chunk_mask is None:
        active_chunk_mask = [True] * n_k
    if basin_reset_before is None:
        basin_reset_before = [False] * n_k

    loss_intra_rot = torch.zeros((), device=device, dtype=torch.float32)
    loss_intra_trans = torch.zeros((), device=device, dtype=torch.float32)
    loss_cross_scale = torch.zeros((), device=device, dtype=torch.float32)
    loss_cross_pose = torch.zeros((), device=device, dtype=torch.float32)
    loss_depth = torch.zeros((), device=device, dtype=torch.float32)
    loss_ov_depth = torch.zeros((), device=device, dtype=torch.float32)
    loss_reg = torch.zeros((), device=device, dtype=torch.float32)

    chunk_scales: List[torch.Tensor] = []
    chunk_pred_spreads: List[torch.Tensor] = []
    chunk_gt_spreads: List[torch.Tensor] = []
    valid_scale_flags: List[bool] = []

    intra_cnt = 0
    trans_cnt = 0
    reg_cnt = 0

    for k, (pred_p, gt_p) in enumerate(zip(chunk_poses, chunk_gt_poses)):
        pred_p = pred_p.float()
        gt_p = gt_p.float()
        w_len = pred_p.shape[0]

        step = max(1, w_len // 10)
        idx = torch.arange(0, w_len, step, device=device)
        if idx[-1] != w_len - 1:
            idx = torch.cat((idx, torch.tensor([w_len - 1], device=device)))

        r_pred = pred_p[idx, :3, :3]
        t_pred = pred_p[idx, :3, 3]
        r_gt = gt_p[idx, :3, :3]
        t_gt = gt_p[idx, :3, 3]

        gt_spread = (t_gt - t_gt.mean(dim=0, keepdim=True)).norm(dim=-1).mean()
        pred_spread = (t_pred - t_pred.mean(dim=0, keepdim=True)).norm(dim=-1).mean()
        has_motion = float(gt_spread.item()) > 1e-4 and float(pred_spread.item()) > 1e-5
        if has_motion:
            chunk_scales.append(pred_spread.clamp_min(1e-5) / gt_spread.clamp_min(1e-5))
            chunk_pred_spreads.append(pred_spread.clamp_min(1e-5))
            chunk_gt_spreads.append(gt_spread.clamp_min(1e-5))
            valid_scale_flags.append(True)
        else:
            chunk_scales.append(torch.ones((), device=device))
            chunk_pred_spreads.append(torch.ones((), device=device))
            chunk_gt_spreads.append(torch.ones((), device=device))
            valid_scale_flags.append(False)

        if not active_chunk_mask[k]:
            continue

        rel_r_pred = torch.einsum("ika,jkb->ijab", r_pred, r_pred)
        rel_r_gt = torch.einsum("ika,jkb->ijab", r_gt, r_gt)
        loss_intra_rot = loss_intra_rot + F.smooth_l1_loss(rel_r_pred, rel_r_gt, beta=0.05)
        intra_cnt += 1

        if has_motion:
            diff_pred = t_pred[None, :, :] - t_pred[:, None, :]
            diff_gt = t_gt[None, :, :] - t_gt[:, None, :]
            rel_t_pred = torch.einsum("ika,ijk->ija", r_pred, diff_pred)
            rel_t_gt = torch.einsum("ika,ijk->ija", r_gt, diff_gt)
            loss_intra_trans = loss_intra_trans + F.smooth_l1_loss(
                rel_t_pred / pred_spread.clamp_min(1e-5),
                rel_t_gt / gt_spread.clamp_min(1e-5),
                beta=0.08,
            )
            trans_cnt += 1

        if k < len(delta_reg_losses):
            loss_reg = loss_reg + delta_reg_losses[k].float()
            reg_cnt += 1

    if intra_cnt > 0:
        loss_intra_rot = loss_intra_rot / float(intra_cnt)
    if trans_cnt > 0:
        loss_intra_trans = loss_intra_trans / float(trans_cnt)
    if reg_cnt > 0:
        loss_reg = loss_reg / float(reg_cnt)

    # Non-stationary motion floor per clip (strictly invariant to global GT scale!)
    valid_gt_vals = [float(s.item()) for s, ok in zip(chunk_gt_spreads, valid_scale_flags) if ok]
    max_clip_gt_spread = max(valid_gt_vals) if valid_gt_vals else 0.0
    moving_flags = [
        bool(ok and max_clip_gt_spread > 1e-4 and float(s.item()) >= 0.15 * max_clip_gt_spread)
        for s, ok in zip(chunk_gt_spreads, valid_scale_flags)
    ]

    # 2. Cross-chunk continuity within each contiguous basin (dimensionless & scale-invariant!)
    cross_pairs = 0
    scale_pairs = 0
    basin_anchor_k = 0
    for k in range(1, n_k):
        if basin_reset_before[k]:
            basin_anchor_k = k
            continue
        if not active_chunk_mask[k]:
            continue

        ov = min(int(chunk_overlap_len), chunk_poses[k - 1].shape[0], chunk_poses[k].shape[0])
        if ov >= 2:
            prev_p = chunk_poses[k - 1][-ov:].float()
            cur_p = chunk_poses[k][:ov].float()
            prev_gt = chunk_gt_poses[k - 1][-ov:].float()
            cur_gt = chunk_gt_poses[k][:ov].float()

            # Overlap relative rotation agreement across all overlap pairs (start -> end & start -> mid)
            mid = ov // 2
            for j_end in (mid, ov - 1):
                if j_end <= 0:
                    continue
                prev_r_rel = prev_p[0, :3, :3].transpose(-1, -2) @ prev_p[j_end, :3, :3]
                cur_r_rel = cur_p[0, :3, :3].transpose(-1, -2) @ cur_p[j_end, :3, :3]
                loss_cross_pose = loss_cross_pose + 0.5 * F.smooth_l1_loss(
                    cur_r_rel, prev_r_rel.detach(), beta=0.03
                )

            # Dimensionless overlap-anchored pure-SE(3) chaining (unit scale -> directly penalizes scale drift!)
            r_align = prev_p[mid, :3, :3] @ cur_p[mid, :3, :3].transpose(-1, -2)
            t_align = prev_p[mid, :3, 3] - (r_align @ cur_p[mid, :3, 3])
            cur_all = chunk_poses[k].float()
            gt_all = chunk_gt_poses[k].float()
            cur_c_aligned = (cur_all[:, :3, 3] @ r_align.transpose(-1, -2)) + t_align[None, :]

            anchor_c = prev_p[mid, :3, 3]
            gt_anchor_c = cur_gt[mid, :3, 3]
            disp_pred = (cur_c_aligned - anchor_c[None, :]) @ prev_p[mid, :3, :3]
            disp_gt = (gt_all[:, :3, 3] - gt_anchor_c[None, :]) @ prev_gt[mid, :3, :3]

            # Guard against stopped-camera/singular chunks (e.g., Waymo stopped at traffic light in k-1)
            if moving_flags[k - 1] and float(chunk_gt_spreads[k - 1].item()) >= 0.15 * float(chunk_gt_spreads[k].item()):
                pred_norm = disp_pred / chunk_pred_spreads[k - 1].detach().clamp_min(1e-5)
                gt_norm = disp_gt / chunk_gt_spreads[k - 1].clamp_min(1e-5)
                if float(gt_norm.abs().max().item()) <= 20.0:
                    loss_cross_pose = loss_cross_pose + F.smooth_l1_loss(pred_norm, gt_norm, beta=0.08)
            cross_pairs += 1

        # Dual cross-chunk scale consistency: step-to-step (k vs k-1) + anchor-to-basin-start (k vs anchor)
        if moving_flags[k] and moving_flags[k - 1]:
            log_step = torch.log(chunk_scales[k].clamp_min(1e-5)) - torch.log(
                chunk_scales[k - 1].detach().clamp_min(1e-5)
            )
            loss_cross_scale = loss_cross_scale + F.smooth_l1_loss(
                log_step, torch.zeros_like(log_step), beta=0.03
            )
            scale_pairs += 1
        if k > basin_anchor_k + 1 and moving_flags[k] and moving_flags[basin_anchor_k]:
            log_anc = torch.log(chunk_scales[k].clamp_min(1e-5)) - torch.log(
                chunk_scales[basin_anchor_k].detach().clamp_min(1e-5)
            )
            loss_cross_scale = loss_cross_scale + F.smooth_l1_loss(
                log_anc, torch.zeros_like(log_anc), beta=0.03
            )
            scale_pairs += 1

    if cross_pairs > 0:
        loss_cross_pose = loss_cross_pose / float(cross_pairs)
    if scale_pairs > 0:
        loss_cross_scale = loss_cross_scale / float(scale_pairs)

    # 3. Basin-anchored scale-invariant log-depth loss (exact invariance to GT depth units!)
    depth_terms = 0
    basin_depth_scale: Optional[torch.Tensor] = None
    for k, (pred_d, gt_d) in enumerate(zip(chunk_pred_depths, chunk_gt_depths)):
        if basin_reset_before[k]:
            basin_depth_scale = None
        if pred_d is None or gt_d is None:
            continue
        pd = pred_d.float()
        gd = gt_d.float().to(device=device)
        valid = torch.isfinite(pd) & torch.isfinite(gd) & (pd > 1e-4) & (gd > 1e-3)
        if int(valid.sum().item()) < 64:
            continue
        if basin_depth_scale is None:
            basin_depth_scale = torch.median(gd[valid] / pd[valid].clamp_min(1e-5)).detach().clamp(1e-5, 1e5)
        if not active_chunk_mask[k]:
            continue
        log_err = torch.log((pd[valid] * basin_depth_scale).clamp_min(1e-5)) - torch.log(gd[valid].clamp_min(1e-5))
        loss_depth = loss_depth + F.smooth_l1_loss(log_err, torch.zeros_like(log_err), beta=0.05)
        depth_terms += 1

    if depth_terms > 0:
        loss_depth = loss_depth / float(depth_terms)

    # 4. Overlap-frame cross-chunk depth seam consistency (eliminates dense pointmap seams!)
    ov_depth_terms = 0
    for k in range(1, n_k):
        if basin_reset_before[k] or not active_chunk_mask[k]:
            continue
        prev_od = chunk_ov_pred_depths_prev[k]
        cur_od = chunk_ov_pred_depths_cur[k]
        if prev_od is None or cur_od is None:
            continue
        p0 = prev_od.detach().float()
        p1 = cur_od.float()
        v = torch.isfinite(p0) & torch.isfinite(p1) & (p0 > 1e-4) & (p1 > 1e-4)
        if int(v.sum().item()) < 64:
            continue
        log_seam = torch.log(p1[v].clamp_min(1e-5)) - torch.log(p0[v].clamp_min(1e-5))
        loss_ov_depth = loss_ov_depth + F.smooth_l1_loss(log_seam, torch.zeros_like(log_seam), beta=0.03)
        ov_depth_terms += 1

    if ov_depth_terms > 0:
        loss_ov_depth = loss_ov_depth / float(ov_depth_terms)

    total = (
        w_intra_rot * loss_intra_rot
        + w_intra_trans * loss_intra_trans
        + w_cross_scale * loss_cross_scale
        + w_cross_pose * loss_cross_pose
        + w_depth * loss_depth
        + w_ov_depth * loss_ov_depth
        + w_reg * loss_reg
    )
    metrics = {
        "loss": float(total.detach().item()),
        "intra_rot": float(loss_intra_rot.detach().item()),
        "intra_trans": float(loss_intra_trans.detach().item()),
        "cross_scale": float(loss_cross_scale.detach().item()),
        "cross_pose": float(loss_cross_pose.detach().item()),
        "depth": float(loss_depth.detach().item()),
        "ov_depth": float(loss_ov_depth.detach().item()),
        "reg": float(loss_reg.detach().item()),
    }
    return total, metrics


def _run_clip_step_v2(
    pi4_adapter: FrozenPi4Adapter,
    latent_adapter: LatentRecurrentCrossChunkAdapter,
    clip: StreamingClipSample,
    overlap: int,
    depth_samples_per_chunk: int,
    device: torch.device,
    use_checkpointing: bool = True,
    basin_reset_prob: float = 0.0,
    rng: Optional[random.Random] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run one Phase 2 TBPTT forward pass over a multi-chunk StreamingClipSample."""
    pi4_adapter.reset_caches()
    state_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    state = latent_adapter.init_scene_state(batch_size=1, device=device, dtype=state_dtype)
    has_memory = False
    skip_first = bool(latent_adapter.skip_first_chunk)

    _, _, h, w = clip.rgb_tensor.shape
    grid_hw = (h // 16, w // 16)

    chunk_poses: List[torch.Tensor] = []
    chunk_gt_poses: List[torch.Tensor] = []
    chunk_pred_depths: List[Optional[torch.Tensor]] = []
    chunk_gt_depths: List[Optional[torch.Tensor]] = []
    chunk_ov_prev: List[Optional[torch.Tensor]] = [None] * len(clip.chunks)
    chunk_ov_cur: List[Optional[torch.Tensor]] = [None] * len(clip.chunks)
    delta_regs: List[torch.Tensor] = []
    active_mask: List[bool] = []
    basin_reset_before: List[bool] = [False] * len(clip.chunks)

    prev_tail_ov_depth: Optional[torch.Tensor] = None
    prev_tail_ov_gidx: Optional[int] = None

    for k, g_idx in enumerate(clip.chunks):
        # Optional mid-clip basin reset augmentation matching Level-1 Basin GCR
        if (
            k >= 2
            and k <= len(clip.chunks) - 2
            and basin_reset_prob > 0.0
            and rng is not None
            and rng.random() < basin_reset_prob
        ):
            state = latent_adapter.reset_state(state, blend=latent_adapter.basin_reset_blend)
            if latent_adapter.basin_reset_blend >= 0.999:
                has_memory = False
            basin_reset_before[k] = True

        imgs = clip.rgb_tensor[g_idx].unsqueeze(0).to(device=device)
        norm_imgs = pi4_adapter.normalize_images(imgs)
        w_len = len(g_idx)

        # Sample depth frames: interior frames + overlap midpoint (for seam consistency!)
        d_idx_set: set[int] = set()
        if depth_samples_per_chunk > 0:
            base_idx = np.linspace(0, w_len - 1, min(depth_samples_per_chunk, w_len)).round().astype(int).tolist()
            d_idx_set.update(base_idx)
        # Ensure overlap seam midpoint frame is included both at tail of chunk k-1 and head of chunk k
        tail_ov_local = max(0, w_len - max(1, overlap // 2))
        d_idx_set.add(tail_ov_local)
        head_ov_local: Optional[int] = None
        if k > 0 and prev_tail_ov_gidx is not None and prev_tail_ov_gidx in g_idx:
            head_ov_local = g_idx.index(prev_tail_ov_gidx)
            d_idx_set.add(head_ov_local)
        d_idx = sorted(d_idx_set)

        use_read = has_memory or (not skip_first)
        out = pi4_adapter.run_geometry_trainable_chunk(
            norm_imgs,
            latent_adapter=(latent_adapter if use_read else None),
            latent_state=(state if use_read else None),
            frame_indices=g_idx,
            depth_sample_indices=d_idx,
            use_checkpointing=use_checkpointing,
        )
        chunk_poses.append(out["camera_poses"][0])
        chunk_gt_poses.append(torch.from_numpy(clip.gt_poses_c2w[g_idx]).to(device=device, dtype=torch.float32))
        delta_regs.append(out["delta_reg_loss"])
        active_mask.append(use_read)

        if "sampled_local_points" in out:
            pred_z_all = out["sampled_local_points"][0, :, :, :, 2]  # [len(d_idx), H, W]
            if clip.gt_depths is not None:
                gt_z_all = torch.from_numpy(clip.gt_depths[[g_idx[i] for i in d_idx]])
                chunk_pred_depths.append(pred_z_all)
                chunk_gt_depths.append(gt_z_all)
            else:
                chunk_pred_depths.append(None)
                chunk_gt_depths.append(None)

            if head_ov_local is not None and prev_tail_ov_depth is not None and head_ov_local in d_idx:
                pos_cur = d_idx.index(head_ov_local)
                chunk_ov_prev[k] = prev_tail_ov_depth
                chunk_ov_cur[k] = pred_z_all[pos_cur]

            pos_tail = d_idx.index(tail_ov_local)
            prev_tail_ov_depth = pred_z_all[pos_tail]
            prev_tail_ov_gidx = g_idx[tail_ov_local]
        else:
            chunk_pred_depths.append(None)
            chunk_gt_depths.append(None)
            prev_tail_ov_depth = None
            prev_tail_ov_gidx = None

        # Update persistent O(1) scene memory using newly committed frames (keep full TBPTT gradient!)
        new_slice = slice(0, w_len) if (k == 0 or basin_reset_before[k]) else slice(min(overlap, w_len - 1), w_len)
        geom_new = out["geometry"][:, new_slice, :, :]
        state = latent_adapter.update_state(
            state,
            geom_new,
            static_patch_weights=None,
            grid_hw=grid_hw,
        )
        has_memory = True

    return compute_streaming_adapter_v2_loss(
        chunk_poses=chunk_poses,
        chunk_gt_poses=chunk_gt_poses,
        chunk_overlap_len=overlap,
        chunk_pred_depths=chunk_pred_depths,
        chunk_gt_depths=chunk_gt_depths,
        chunk_ov_pred_depths_prev=chunk_ov_prev,
        chunk_ov_pred_depths_cur=chunk_ov_cur,
        delta_reg_losses=delta_regs,
        active_chunk_mask=active_mask,
        basin_reset_before=basin_reset_before,
    )


def _run_batch_step_v2(
    pi4_adapter: FrozenPi4Adapter,
    latent_adapter: LatentRecurrentCrossChunkAdapter,
    clips: Sequence[StreamingClipSample],
    overlap: int,
    depth_samples_per_chunk: int,
    device: torch.device,
    use_checkpointing: bool = False,
    basin_reset_prob: float = 0.0,
    rng: Optional[random.Random] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """True batched multi-clip GPU TBPTT forward pass (`B >= 1`) saturating B200 180 GiB HBM3e.

    All clips in `clips` must share the same `(H, W)` and chunk schedule `chunks`.
    """
    bsz = len(clips)
    assert bsz >= 1
    if bsz == 1:
        return _run_clip_step_v2(
            pi4_adapter=pi4_adapter,
            latent_adapter=latent_adapter,
            clip=clips[0],
            overlap=overlap,
            depth_samples_per_chunk=depth_samples_per_chunk,
            device=device,
            use_checkpointing=use_checkpointing,
            basin_reset_prob=basin_reset_prob,
            rng=rng,
        )

    pi4_adapter.reset_caches()
    state_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    state = latent_adapter.init_scene_state(batch_size=bsz, device=device, dtype=state_dtype)
    has_memory = False
    skip_first = bool(latent_adapter.skip_first_chunk)

    chunks = clips[0].chunks
    n_k = len(chunks)
    _, _, h, w = clips[0].rgb_tensor.shape
    grid_hw = (h // 16, w // 16)

    per_b_poses: List[List[torch.Tensor]] = [[] for _ in range(bsz)]
    per_b_gt_poses: List[List[torch.Tensor]] = [[] for _ in range(bsz)]
    per_b_pred_d: List[List[Optional[torch.Tensor]]] = [[] for _ in range(bsz)]
    per_b_gt_d: List[List[Optional[torch.Tensor]]] = [[] for _ in range(bsz)]
    per_b_ov_prev: List[List[Optional[torch.Tensor]]] = [[None] * n_k for _ in range(bsz)]
    per_b_ov_cur: List[List[Optional[torch.Tensor]]] = [[None] * n_k for _ in range(bsz)]
    delta_regs: List[torch.Tensor] = []
    active_mask: List[bool] = []
    basin_reset_before: List[bool] = [False] * n_k

    prev_tail_ov_depth: Optional[torch.Tensor] = None  # [B, H, W]
    prev_tail_ov_gidx: Optional[int] = None

    for k, g_idx in enumerate(chunks):
        if (
            k >= 2
            and k <= n_k - 2
            and basin_reset_prob > 0.0
            and rng is not None
            and rng.random() < basin_reset_prob
        ):
            state = latent_adapter.reset_state(state, blend=latent_adapter.basin_reset_blend)
            if latent_adapter.basin_reset_blend >= 0.999:
                has_memory = False
            basin_reset_before[k] = True

        imgs = torch.stack([c.rgb_tensor[g_idx] for c in clips], dim=0).to(device=device, non_blocking=True)
        norm_imgs = pi4_adapter.normalize_images(imgs)
        w_len = len(g_idx)

        d_idx_set: set[int] = set()
        if depth_samples_per_chunk > 0:
            base_idx = np.linspace(0, w_len - 1, min(depth_samples_per_chunk, w_len)).round().astype(int).tolist()
            d_idx_set.update(base_idx)
        tail_ov_local = max(0, w_len - max(1, overlap // 2))
        d_idx_set.add(tail_ov_local)
        head_ov_local: Optional[int] = None
        if k > 0 and prev_tail_ov_gidx is not None and prev_tail_ov_gidx in g_idx:
            head_ov_local = g_idx.index(prev_tail_ov_gidx)
            d_idx_set.add(head_ov_local)
        d_idx = sorted(d_idx_set)

        use_read = has_memory or (not skip_first)
        out = pi4_adapter.run_geometry_trainable_chunk(
            norm_imgs,
            latent_adapter=(latent_adapter if use_read else None),
            latent_state=(state if use_read else None),
            frame_indices=None,
            depth_sample_indices=d_idx,
            use_checkpointing=use_checkpointing,
        )
        delta_regs.append(out["delta_reg_loss"])
        active_mask.append(use_read)

        pred_z_batch = out["sampled_local_points"][:, :, :, :, 2] if "sampled_local_points" in out else None
        g_idx_d = [g_idx[i] for i in d_idx]
        for bi, clip in enumerate(clips):
            per_b_poses[bi].append(out["camera_poses"][bi])
            per_b_gt_poses[bi].append(torch.from_numpy(clip.gt_poses_c2w[g_idx]).to(device=device, dtype=torch.float32))
            if pred_z_batch is not None and clip.gt_depths is not None:
                per_b_pred_d[bi].append(pred_z_batch[bi])
                per_b_gt_d[bi].append(torch.from_numpy(clip.gt_depths[g_idx_d]))
            else:
                per_b_pred_d[bi].append(None)
                per_b_gt_d[bi].append(None)
            if (
                pred_z_batch is not None
                and head_ov_local is not None
                and prev_tail_ov_depth is not None
                and head_ov_local in d_idx
            ):
                pos_cur = d_idx.index(head_ov_local)
                per_b_ov_prev[bi][k] = prev_tail_ov_depth[bi]
                per_b_ov_cur[bi][k] = pred_z_batch[bi, pos_cur]

        if pred_z_batch is not None:
            pos_tail = d_idx.index(tail_ov_local)
            prev_tail_ov_depth = pred_z_batch[:, pos_tail]
            prev_tail_ov_gidx = g_idx[tail_ov_local]
        else:
            prev_tail_ov_depth = None
            prev_tail_ov_gidx = None

        new_slice = slice(0, w_len) if (k == 0 or basin_reset_before[k]) else slice(min(overlap, w_len - 1), w_len)
        geom_new = out["geometry"][:, new_slice, :, :]
        state = latent_adapter.update_state(state, geom_new, static_patch_weights=None, grid_hw=grid_hw)
        has_memory = True

    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    m_sums: Dict[str, float] = {}
    for bi in range(bsz):
        l_b, m_b = compute_streaming_adapter_v2_loss(
            chunk_poses=per_b_poses[bi],
            chunk_gt_poses=per_b_gt_poses[bi],
            chunk_overlap_len=overlap,
            chunk_pred_depths=per_b_pred_d[bi],
            chunk_gt_depths=per_b_gt_d[bi],
            chunk_ov_pred_depths_prev=per_b_ov_prev[bi],
            chunk_ov_pred_depths_cur=per_b_ov_cur[bi],
            delta_reg_losses=delta_regs,
            active_chunk_mask=active_mask,
            basin_reset_before=basin_reset_before,
        )
        total_loss = total_loss + l_b / float(bsz)
        for km, v in m_b.items():
            m_sums[km] = m_sums.get(km, 0.0) + v / float(bsz)
    return total_loss, m_sums


@torch.no_grad()
def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


@torch.no_grad()
def _evaluate_val_suite(
    pi4_adapter: FrozenPi4Adapter,
    latent_adapter: LatentRecurrentCrossChunkAdapter,
    val_clips: Sequence[StreamingClipSample],
    overlap: int,
    depth_samples_per_chunk: int,
    device: torch.device,
    val_batch_size: int = 4,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    was_training = latent_adapter.training
    latent_adapter.eval()
    totals: Dict[str, float] = {}
    per_dom_sums: Dict[str, Dict[str, float]] = {}
    per_dom_cnts: Dict[str, int] = {}
    cnt = 0

    bsz_val = max(1, int(val_batch_size))
    # Group compatible val clips (same shape & chunk structure) for fast batched GPU inference
    idx_groups: Dict[Tuple[int, int, int, Tuple[Tuple[int, ...], ...]], List[StreamingClipSample]] = {}
    for clip in val_clips:
        key = (
            int(clip.rgb_tensor.shape[2]),
            int(clip.rgb_tensor.shape[3]),
            len(clip.chunks),
            tuple(tuple(ch) for ch in clip.chunks),
        )
        idx_groups.setdefault(key, []).append(clip)

    for group_clips in idx_groups.values():
        for start in range(0, len(group_clips), bsz_val):
            batch = group_clips[start : start + bsz_val]
            if len(batch) == 1:
                _, vm = _run_clip_step_v2(
                    pi4_adapter=pi4_adapter,
                    latent_adapter=latent_adapter,
                    clip=batch[0],
                    overlap=overlap,
                    depth_samples_per_chunk=depth_samples_per_chunk,
                    device=device,
                    use_checkpointing=False,
                    basin_reset_prob=0.0,
                    rng=None,
                )
                per_clip_metrics = [vm]
            else:
                # Run batched forward pass once across all clips in `batch`, then score each clip cleanly
                pi4_adapter.reset_caches()
                state_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
                b_len = len(batch)
                state = latent_adapter.init_scene_state(batch_size=b_len, device=device, dtype=state_dtype)
                has_memory = False
                skip_first = bool(latent_adapter.skip_first_chunk)
                chunks = batch[0].chunks
                n_k = len(chunks)
                _, _, h, w = batch[0].rgb_tensor.shape
                grid_hw = (h // 16, w // 16)

                per_b_poses: List[List[torch.Tensor]] = [[] for _ in range(b_len)]
                per_b_gt_poses: List[List[torch.Tensor]] = [[] for _ in range(b_len)]
                per_b_pred_d: List[List[Optional[torch.Tensor]]] = [[] for _ in range(b_len)]
                per_b_gt_d: List[List[Optional[torch.Tensor]]] = [[] for _ in range(b_len)]
                per_b_ov_prev: List[List[Optional[torch.Tensor]]] = [[None] * n_k for _ in range(b_len)]
                per_b_ov_cur: List[List[Optional[torch.Tensor]]] = [[None] * n_k for _ in range(b_len)]
                delta_regs: List[torch.Tensor] = []
                active_mask: List[bool] = []
                prev_tail_ov_depth: Optional[torch.Tensor] = None
                prev_tail_ov_gidx: Optional[int] = None

                for k, g_idx in enumerate(chunks):
                    imgs = torch.stack([c.rgb_tensor[g_idx] for c in batch], dim=0).to(device=device, non_blocking=True)
                    norm_imgs = pi4_adapter.normalize_images(imgs)
                    w_len = len(g_idx)
                    d_idx_set: set[int] = set()
                    if depth_samples_per_chunk > 0:
                        base_idx = np.linspace(0, w_len - 1, min(depth_samples_per_chunk, w_len)).round().astype(int).tolist()
                        d_idx_set.update(base_idx)
                    tail_ov_local = max(0, w_len - max(1, overlap // 2))
                    d_idx_set.add(tail_ov_local)
                    head_ov_local: Optional[int] = None
                    if k > 0 and prev_tail_ov_gidx is not None and prev_tail_ov_gidx in g_idx:
                        head_ov_local = g_idx.index(prev_tail_ov_gidx)
                        d_idx_set.add(head_ov_local)
                    d_idx = sorted(d_idx_set)

                    use_read = has_memory or (not skip_first)
                    out = pi4_adapter.run_geometry_trainable_chunk(
                        norm_imgs,
                        latent_adapter=(latent_adapter if use_read else None),
                        latent_state=(state if use_read else None),
                        frame_indices=None,
                        depth_sample_indices=d_idx,
                        use_checkpointing=False,
                    )
                    delta_regs.append(out["delta_reg_loss"])
                    active_mask.append(use_read)

                    pred_z_batch = out["sampled_local_points"][:, :, :, :, 2] if "sampled_local_points" in out else None
                    g_idx_d = [g_idx[i] for i in d_idx]
                    for bi, clip in enumerate(batch):
                        per_b_poses[bi].append(out["camera_poses"][bi])
                        per_b_gt_poses[bi].append(torch.from_numpy(clip.gt_poses_c2w[g_idx]).to(device=device, dtype=torch.float32))
                        if pred_z_batch is not None and clip.gt_depths is not None:
                            per_b_pred_d[bi].append(pred_z_batch[bi])
                            per_b_gt_d[bi].append(torch.from_numpy(clip.gt_depths[g_idx_d]))
                        else:
                            per_b_pred_d[bi].append(None)
                            per_b_gt_d[bi].append(None)
                        if (
                            pred_z_batch is not None
                            and head_ov_local is not None
                            and prev_tail_ov_depth is not None
                            and head_ov_local in d_idx
                        ):
                            pos_cur = d_idx.index(head_ov_local)
                            per_b_ov_prev[bi][k] = prev_tail_ov_depth[bi]
                            per_b_ov_cur[bi][k] = pred_z_batch[bi, pos_cur]

                    if pred_z_batch is not None:
                        pos_tail = d_idx.index(tail_ov_local)
                        prev_tail_ov_depth = pred_z_batch[:, pos_tail]
                        prev_tail_ov_gidx = g_idx[tail_ov_local]
                    else:
                        prev_tail_ov_depth = None
                        prev_tail_ov_gidx = None

                    new_slice = slice(0, w_len) if k == 0 else slice(min(overlap, w_len - 1), w_len)
                    state = latent_adapter.update_state(
                        state, out["geometry"][:, new_slice, :, :], static_patch_weights=None, grid_hw=grid_hw
                    )
                    has_memory = True

                per_clip_metrics = []
                for bi in range(b_len):
                    _, m_b = compute_streaming_adapter_v2_loss(
                        chunk_poses=per_b_poses[bi],
                        chunk_gt_poses=per_b_gt_poses[bi],
                        chunk_overlap_len=overlap,
                        chunk_pred_depths=per_b_pred_d[bi],
                        chunk_gt_depths=per_b_gt_d[bi],
                        chunk_ov_pred_depths_prev=per_b_ov_prev[bi],
                        chunk_ov_pred_depths_cur=per_b_ov_cur[bi],
                        delta_reg_losses=delta_regs,
                        active_chunk_mask=active_mask,
                        basin_reset_before=[False] * n_k,
                    )
                    per_clip_metrics.append(m_b)

            for clip, vm in zip(batch, per_clip_metrics):
                for km, v in vm.items():
                    totals[km] = totals.get(km, 0.0) + v
                d_bucket = per_dom_sums.setdefault(clip.domain, {})
                for km, v in vm.items():
                    d_bucket[km] = d_bucket.get(km, 0.0) + v
                per_dom_cnts[clip.domain] = per_dom_cnts.get(clip.domain, 0) + 1
                cnt += 1

    if was_training:
        latent_adapter.train()

    overall = {k: v / max(1, cnt) for k, v in totals.items()}
    per_domain = {
        dom: {k: v / max(1, per_dom_cnts[dom]) for k, v in sums.items()}
        for dom, sums in per_dom_sums.items()
    }
    return overall, per_domain


def _prefetch_worker(
    worker_id: int,
    domains,
    num_chunks: int,
    chunk_new: int,
    overlap: int,
    hw_choices,
    depth_samples_per_chunk: int,
    strict_full_len: bool,
    seed: int,
    out_q: "mp.Queue",
    stop_evt: "mp.Event",
) -> None:
    """Spawn-safe background HDF5 clip prefetcher (keeps B200 GPU saturated at >90% utilization)."""
    sampler = MugenH5MultiDomainSampler(
        domains=domains,
        num_chunks=num_chunks,
        chunk_new=chunk_new,
        overlap=overlap,
        target_hw_choices=hw_choices,
        depth_samples_per_chunk=depth_samples_per_chunk,
        strict_full_len=strict_full_len,
        seed=seed + 1009 * (worker_id + 1),
    )
    try:
        while not stop_evt.is_set():
            clip = sampler.sample_train_clip()
            while not stop_evt.is_set():
                try:
                    out_q.put(clip, timeout=0.5)
                    break
                except queue.Full:
                    continue
    finally:
        sampler.close()


class AsyncClipPrefetcher:
    """Multi-process asynchronous clip prefetcher over MugenH5MultiDomainSampler."""

    def __init__(
        self,
        domains,
        num_chunks: int,
        chunk_new: int,
        overlap: int,
        hw_choices,
        depth_samples_per_chunk: int,
        strict_full_len: bool,
        seed: int,
        num_workers: int = 8,
        queue_size: int = 32,
    ):
        self.num_workers = max(0, int(num_workers))
        self._sync_sampler: Optional[MugenH5MultiDomainSampler] = None
        self._procs: List[mp.Process] = []
        self._q: Optional[mp.Queue] = None
        self._stop: Optional[mp.Event] = None
        if self.num_workers <= 0:
            self._sync_sampler = MugenH5MultiDomainSampler(
                domains=domains,
                num_chunks=num_chunks,
                chunk_new=chunk_new,
                overlap=overlap,
                target_hw_choices=hw_choices,
                depth_samples_per_chunk=depth_samples_per_chunk,
                strict_full_len=strict_full_len,
                seed=seed,
            )
        else:
            ctx = mp.get_context("spawn")
            self._q = ctx.Queue(maxsize=max(4, int(queue_size)))
            self._stop = ctx.Event()
            for wid in range(self.num_workers):
                p = ctx.Process(
                    target=_prefetch_worker,
                    args=(
                        wid,
                        domains,
                        num_chunks,
                        chunk_new,
                        overlap,
                        hw_choices,
                        depth_samples_per_chunk,
                        strict_full_len,
                        seed,
                        self._q,
                        self._stop,
                    ),
                    daemon=True,
                )
                p.start()
                self._procs.append(p)

    def next_clip(self) -> StreamingClipSample:
        if self._sync_sampler is not None:
            return self._sync_sampler.sample_train_clip()
        assert self._q is not None
        return self._q.get()

    def close(self) -> None:
        if self._sync_sampler is not None:
            self._sync_sampler.close()
        if self._stop is not None:
            self._stop.set()
        if self._q is not None:
            try:
                while True:
                    self._q.get_nowait()
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Multi-Domain LatentAdapter v2 Trainer on B200")
    parser.add_argument("--config", type=str, default="configs/ablations/row7c_row5m_latent_v2.yaml")
    parser.add_argument("--weights-path", type=str, default=None, help="Override frozen Pi4 model.safetensors path")
    parser.add_argument("--mugen-root", type=str, default="/data7/mugen")
    parser.add_argument("--pointodyssey-root", type=str, default="/data5/d4rt_dataset/PointOdyssey")
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--total-opt-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4, help="GPU micro-batch of clips per forward/backward")
    parser.add_argument("--grad-accum", type=int, default=2, help="Micro-batches per optimizer step")
    parser.add_argument("--val-every-opt-steps", type=int, default=200)
    parser.add_argument("--val-clips-per-domain", type=int, default=8)
    parser.add_argument("--num-chunks", type=int, default=5)
    parser.add_argument("--chunk-new", type=int, default=32)
    parser.add_argument("--overlap", type=int, default=8)
    parser.add_argument("--depth-samples-per-chunk", type=int, default=4)
    parser.add_argument("--basin-reset-prob", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--gate-lr-mult", type=float, default=10.0, help="LR multiplier for zero-init residual gates")
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--use-checkpointing", action="store_true", default=False)
    parser.add_argument("--no-checkpointing", dest="use_checkpointing", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-prefetch-workers", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cfg: ExperimentConfig = load_config(args.config, overrides=args.override)
    if args.weights_path:
        cfg.weights_path = args.weights_path
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from pi4 import Pi4

    model = Pi4.from_pretrained(cfg.weights_path).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pi4_adapter = FrozenPi4Adapter(model, cfg.asym_kv)

    latent_adapter = LatentRecurrentCrossChunkAdapter(cfg.latent_adapter).to(device)
    ema_adapter = deepcopy(latent_adapter).eval()
    for p in ema_adapter.parameters():
        p.requires_grad_(False)

    print(
        f"[Phase2] LatentAdapter v2 params={latent_adapter.num_parameters():,} "
        f"(slots={cfg.latent_adapter.num_slots}, mem_dim={cfg.latent_adapter.mem_dim}, "
        f"loops={cfg.latent_adapter.start_loop}..{cfg.latent_adapter.end_loop}, "
        f"spatial_grid_pool={cfg.latent_adapter.spatial_grid_pool}, "
        f"skip_first={cfg.latent_adapter.skip_first_chunk}, "
        f"res_max={cfg.latent_adapter.residual_scale_max})",
        flush=True,
    )

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_domains = default_b200_train_domains(args.mugen_root, args.pointodyssey_root)
    val_domains = default_b200_val_domains(args.mugen_root, args.pointodyssey_root)
    # Fixed (384, 512) when batch_size > 1 so arbitrary multi-domain clips stack cleanly on B200 GPU!
    hw_choices = ((384, 512),) if args.batch_size > 1 else ((384, 512), (384, 512), (384, 512), (448, 448))
    val_sampler = MugenH5MultiDomainSampler(
        val_domains,
        num_chunks=args.num_chunks,
        chunk_new=args.chunk_new,
        overlap=args.overlap,
        target_hw_choices=((384, 512),),
        depth_samples_per_chunk=args.depth_samples_per_chunk,
        strict_full_len=(args.batch_size > 1),
        seed=args.seed + 10007,
    )
    print(f"[Phase2] Val domain scenes:   {val_sampler.domain_counts()}", flush=True)
    val_clips = val_sampler.build_fixed_val_clips(
        clips_per_domain=args.val_clips_per_domain,
        target_hw=(384, 512),
    )
    val_sampler.close()
    train_prefetcher = AsyncClipPrefetcher(
        domains=train_domains,
        num_chunks=args.num_chunks,
        chunk_new=args.chunk_new,
        overlap=args.overlap,
        hw_choices=hw_choices,
        depth_samples_per_chunk=args.depth_samples_per_chunk,
        strict_full_len=(args.batch_size > 1),
        seed=args.seed,
        num_workers=args.num_prefetch_workers,
        queue_size=min(24, max(12, args.num_prefetch_workers * 2)),
    )
    print(
        f"[Phase2] B200 High-Throughput Mode: batch_size={args.batch_size} x grad_accum={args.grad_accum} "
        f"(eff_batch={args.batch_size * args.grad_accum}), num_chunks={args.num_chunks}, "
        f"checkpointing={args.use_checkpointing}, prefetch_workers={args.num_prefetch_workers}",
        flush=True,
    )
    val_dom_counts: Dict[str, int] = {}
    for vc in val_clips:
        val_dom_counts[vc.domain] = val_dom_counts.get(vc.domain, 0) + 1
    print(f"[Phase2] Fixed val suite: {len(val_clips)} clips {val_dom_counts}", flush=True)

    gate_params = [
        p for n, p in latent_adapter.named_parameters() if n.endswith("gate_reg") or n.endswith("gate_patch")
    ]
    other_params = [
        p for n, p in latent_adapter.named_parameters() if not (n.endswith("gate_reg") or n.endswith("gate_patch"))
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": gate_params, "lr": args.lr * float(args.gate_lr_mult), "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    def lr_lambda(opt_step: int) -> float:
        if opt_step < args.warmup_steps:
            return float(opt_step + 1) / float(max(1, args.warmup_steps))
        prog = float(opt_step - args.warmup_steps) / float(max(1, args.total_opt_steps - args.warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_opt_step = 0
    best_val = float("inf")
    best_ema_val = float("inf")
    history: List[Dict[str, object]] = []
    last_ckpt = save_dir / "last.pt"

    if args.resume and last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        latent_adapter.load_state_dict(ck["model"])
        if "ema_model" in ck:
            ema_adapter.load_state_dict(ck["ema_model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_opt_step = int(ck.get("opt_step", 0))
        best_val = float(ck.get("best_val", float("inf")))
        best_ema_val = float(ck.get("best_ema_val", float("inf")))
        hist_path = save_dir / "history.json"
        if hist_path.is_file():
            history = json.loads(hist_path.read_text(encoding="utf-8"))
        print(
            f"[Phase2] Resumed from {last_ckpt} at opt_step={start_opt_step}, "
            f"best_val={best_val:.4f}, best_ema_val={best_ema_val:.4f}",
            flush=True,
        )
    else:
        # Step 0 exact frozen-Pi4 baseline validation (since gate_reg = gate_patch = 0!)
        t_val0 = time.perf_counter()
        v0, v0_dom = _evaluate_val_suite(
            pi4_adapter, latent_adapter, val_clips, args.overlap, args.depth_samples_per_chunk, device
        )
        best_val = v0["loss"]
        best_ema_val = v0["loss"]
        print(
            f"[Phase2] Step 0 (Exact Frozen Pi4 Baseline) val={v0['loss']:.4f} "
            f"(rot={v0['intra_rot']:.4f} trans={v0['intra_trans']:.4f} "
            f"c_scale={v0['cross_scale']:.4f} c_pose={v0['cross_pose']:.4f} "
            f"depth={v0['depth']:.4f} ov_d={v0['ov_depth']:.4f}) ({time.perf_counter()-t_val0:.1f}s)",
            flush=True,
        )
        for dom, dm in sorted(v0_dom.items()):
            print(
                f"  [val0/{dom:16s}] loss={dm['loss']:.4f} c_scale={dm['cross_scale']:.4f} "
                f"c_pose={dm['cross_pose']:.4f} depth={dm['depth']:.4f}",
                flush=True,
            )
        history.append({"opt_step": 0, "val": v0, "val_per_domain": v0_dom, "gates": latent_adapter.gate_summary()})
        (save_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    rng = random.Random(args.seed + start_opt_step * 997)
    latent_adapter.train()
    optimizer.zero_grad(set_to_none=True)
    tr_sums: Dict[str, float] = {}
    tr_dom_cnts: Dict[str, int] = {}
    tr_cnt = 0
    t_log = time.perf_counter()

    for opt_step in range(start_opt_step + 1, args.total_opt_steps + 1):
        valid_micro = 0
        for _ in range(args.grad_accum):
            batch_clips = [train_prefetcher.next_clip() for _ in range(max(1, args.batch_size))]
            loss, m = _run_batch_step_v2(
                pi4_adapter=pi4_adapter,
                latent_adapter=latent_adapter,
                clips=batch_clips,
                overlap=args.overlap,
                depth_samples_per_chunk=args.depth_samples_per_chunk,
                device=device,
                use_checkpointing=args.use_checkpointing,
                basin_reset_prob=args.basin_reset_prob,
                rng=rng,
            )
            if not torch.isfinite(loss):
                continue
            (loss / float(args.grad_accum)).backward()
            for km, v in m.items():
                tr_sums[km] = tr_sums.get(km, 0.0) + v
            for c_b in batch_clips:
                tr_dom_cnts[c_b.domain] = tr_dom_cnts.get(c_b.domain, 0) + 1
            tr_cnt += 1
            valid_micro += 1

        if valid_micro > 0:
            torch.nn.utils.clip_grad_norm_(latent_adapter.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            _update_ema(ema_adapter, latent_adapter, decay=args.ema_decay)
        optimizer.zero_grad(set_to_none=True)

        if opt_step % 10 == 0 or opt_step == 1:
            dt = time.perf_counter() - t_log
            avg = {k: v / max(1, tr_cnt) for k, v in tr_sums.items()}
            gates = latent_adapter.gate_summary()
            g_max = max(max(abs(a), abs(b)) for a, b in gates.values())
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
            print(
                f"[Opt {opt_step:04d}/{args.total_opt_steps}] "
                f"loss={avg.get('loss', 0):.4f} rot={avg.get('intra_rot', 0):.4f} "
                f"c_scale={avg.get('cross_scale', 0):.4f} c_pose={avg.get('cross_pose', 0):.4f} "
                f"depth={avg.get('depth', 0):.4f} ov_d={avg.get('ov_depth', 0):.4f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e} |g|_max={g_max:.4f} "
                f"vram={vram_gb:.1f}G ({dt:.1f}s) doms={tr_dom_cnts}",
                flush=True,
            )
            tr_sums.clear()
            tr_dom_cnts.clear()
            tr_cnt = 0
            t_log = time.perf_counter()

        if opt_step % args.val_every_opt_steps == 0 or opt_step == args.total_opt_steps:
            t_v = time.perf_counter()
            val_raw, val_raw_dom = _evaluate_val_suite(
                pi4_adapter, latent_adapter, val_clips, args.overlap, args.depth_samples_per_chunk, device
            )
            val_ema, val_ema_dom = _evaluate_val_suite(
                pi4_adapter, ema_adapter, val_clips, args.overlap, args.depth_samples_per_chunk, device
            )
            dt_v = time.perf_counter() - t_v
            print(
                f"[VAL @ opt {opt_step:04d}] "
                f"raw={val_raw['loss']:.4f} (c_scale={val_raw['cross_scale']:.4f}, c_pose={val_raw['cross_pose']:.4f}, d={val_raw['depth']:.4f}, ov_d={val_raw['ov_depth']:.4f}) | "
                f"ema={val_ema['loss']:.4f} (c_scale={val_ema['cross_scale']:.4f}, c_pose={val_ema['cross_pose']:.4f}, d={val_ema['depth']:.4f}, ov_d={val_ema['ov_depth']:.4f}) "
                f"({dt_v:.1f}s)",
                flush=True,
            )
            for dom, dm in sorted(val_ema_dom.items()):
                print(
                    f"  [ema/{dom:16s}] loss={dm['loss']:.4f} c_scale={dm['cross_scale']:.4f} "
                    f"c_pose={dm['cross_pose']:.4f} depth={dm['depth']:.4f}",
                    flush=True,
                )

            rec = {
                "opt_step": opt_step,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "val_raw": val_raw,
                "val_ema": val_ema,
                "val_ema_per_domain": val_ema_dom,
                "gates": latent_adapter.gate_summary(),
            }
            history.append(rec)
            (save_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

            la_cfg_dict = dict(cfg.latent_adapter.__dict__)
            if val_raw["loss"] < best_val:
                best_val = val_raw["loss"]
                torch.save({"model": latent_adapter.state_dict(), "latent_adapter_cfg": la_cfg_dict, "opt_step": opt_step, "val": val_raw}, save_dir / "best.pt")
            if val_ema["loss"] < best_ema_val:
                best_ema_val = val_ema["loss"]
                torch.save({"model": ema_adapter.state_dict(), "latent_adapter_cfg": la_cfg_dict, "opt_step": opt_step, "val": val_ema}, save_dir / "best_ema.pt")

            # Save step milestone & resumable last checkpoint
            torch.save(
                {"model": ema_adapter.state_dict(), "latent_adapter_cfg": la_cfg_dict, "opt_step": opt_step, "val": val_ema},
                save_dir / f"ema_step_{opt_step:04d}.pt",
            )
            torch.save(
                {
                    "opt_step": opt_step,
                    "model": latent_adapter.state_dict(),
                    "ema_model": ema_adapter.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_val": best_val,
                    "best_ema_val": best_ema_val,
                    "latent_adapter_cfg": la_cfg_dict,
                },
                last_ckpt,
            )

    train_prefetcher.close()
    print(f"[Phase2] Done! best_val={best_val:.4f}, best_ema_val={best_ema_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
