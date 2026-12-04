#!/usr/bin/env python3
"""Route B Trainer: Truncated BPTT for O(1)-VRAM LatentRecurrentCrossChunkAdapter on Frozen Pi4.

Trains ONLY the ~4.1M LatentRecurrentCrossChunkAdapter parameters (0% of Pi4 weights modified)
over multi-chunk streaming windows from PointOdyssey `train` (validated on `val`, zero test leakage).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.config import ExperimentConfig, load_config
from asymstream_pi4.datasets import PointOdysseyDataset
from asymstream_pi4.models.latent_adapter import LatentRecurrentCrossChunkAdapter
from asymstream_pi4.pi4_adapter import FrozenPi4Adapter


def _normalize_gt_scale(gt_centers: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return unit-spread GT camera centers and their scalar spread for scale-invariant loss."""
    mean_c = gt_centers.mean(dim=0, keepdim=True)
    centered = gt_centers - mean_c
    spread = centered.norm(dim=-1).mean().clamp_min(1e-3)
    return centered / spread, spread


def compute_streaming_adapter_loss(
    chunk_poses: Sequence[torch.Tensor],
    chunk_gt_poses: Sequence[torch.Tensor],
    chunk_overlap_len: int,
    chunk_pred_depths: Sequence[Optional[torch.Tensor]],
    chunk_gt_depths: Sequence[Optional[torch.Tensor]],
    delta_reg_losses: Sequence[torch.Tensor],
    w_intra_rot: float = 1.0,
    w_intra_trans: float = 1.0,
    w_cross_scale: float = 1.5,
    w_cross_pose: float = 1.5,
    w_depth: float = 0.5,
    w_reg: float = 1e-3,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Differentiable multi-chunk cross-chunk pose, scale, and depth consistency loss.

    All poses are [W, 4, 4] camera-to-world tensors on the same device.
    """
    assert len(chunk_poses) == len(chunk_gt_poses) >= 1
    device = chunk_poses[0].device

    loss_intra_rot = torch.zeros((), device=device, dtype=torch.float32)
    loss_intra_trans = torch.zeros((), device=device, dtype=torch.float32)
    loss_cross_scale = torch.zeros((), device=device, dtype=torch.float32)
    loss_cross_pose = torch.zeros((), device=device, dtype=torch.float32)
    loss_depth = torch.zeros((), device=device, dtype=torch.float32)
    loss_reg = torch.zeros((), device=device, dtype=torch.float32)

    chunk_scales: List[torch.Tensor] = []
    valid_scale_flags: List[bool] = []

    for k, (pred_p, gt_p) in enumerate(zip(chunk_poses, chunk_gt_poses)):
        pred_p = pred_p.float()
        gt_p = gt_p.float()
        w_len = pred_p.shape[0]

        # 1. Intra-chunk relative pose loss over evenly strided anchor pairs
        step = max(1, w_len // 10)
        idx = torch.arange(0, w_len, step, device=device)
        if idx[-1] != w_len - 1:
            idx = torch.cat((idx, torch.tensor([w_len - 1], device=device)))

        r_pred = pred_p[idx, :3, :3]  # [M, 3, 3]
        t_pred = pred_p[idx, :3, 3]  # [M, 3]
        r_gt = gt_p[idx, :3, :3]
        t_gt = gt_p[idx, :3, 3]

        # Pairwise relative rotations: R_i^T R_j
        rel_r_pred = torch.einsum("ika,jkb->ijab", r_pred, r_pred)
        rel_r_gt = torch.einsum("ika,jkb->ijab", r_gt, r_gt)
        loss_intra_rot = loss_intra_rot + F.smooth_l1_loss(rel_r_pred, rel_r_gt, beta=0.1)

        # Pairwise relative translations in frame i's camera coordinates, scale-normalized per chunk
        diff_pred = t_pred[None, :, :] - t_pred[:, None, :]  # [M, M, 3]
        diff_gt = t_gt[None, :, :] - t_gt[:, None, :]
        rel_t_pred = torch.einsum("ika,ijk->ija", r_pred, diff_pred)
        rel_t_gt = torch.einsum("ika,ijk->ija", r_gt, diff_gt)

        gt_spread = (t_gt - t_gt.mean(dim=0, keepdim=True)).norm(dim=-1).mean()
        pred_spread = (t_pred - t_pred.mean(dim=0, keepdim=True)).norm(dim=-1).mean()
        if float(gt_spread.item()) > 1e-3:
            norm_pred = rel_t_pred / pred_spread.clamp_min(1e-3)
            norm_gt = rel_t_gt / gt_spread.clamp_min(1e-3)
            loss_intra_trans = loss_intra_trans + F.smooth_l1_loss(norm_pred, norm_gt, beta=0.1)
            chunk_scales.append(pred_spread.clamp_min(1e-4) / gt_spread.clamp_min(1e-4))
            valid_scale_flags.append(True)
        else:
            chunk_scales.append(torch.ones((), device=device))
            valid_scale_flags.append(False)

        if k < len(delta_reg_losses):
            loss_reg = loss_reg + delta_reg_losses[k].float()

    n_chunks = float(len(chunk_poses))
    loss_intra_rot = loss_intra_rot / n_chunks
    loss_intra_trans = loss_intra_trans / n_chunks
    loss_reg = loss_reg / n_chunks

    # 2. Cross-chunk continuity (unit-scale overlap SE(3) chaining + log-scale consistency)
    cross_pairs = 0
    scale_pairs = 0
    for k in range(1, len(chunk_poses)):
        ov = min(int(chunk_overlap_len), chunk_poses[k - 1].shape[0], chunk_poses[k].shape[0])
        if ov >= 2:
            prev_p = chunk_poses[k - 1][-ov:].float()
            cur_p = chunk_poses[k][:ov].float()
            prev_gt = chunk_gt_poses[k - 1][-ov:].float()
            cur_gt = chunk_gt_poses[k][:ov].float()

            # Relative SE(3) between overlap frame 0 and overlap frame -1 must match across chunks
            prev_r_rel = prev_p[0, :3, :3].transpose(-1, -2) @ prev_p[-1, :3, :3]
            cur_r_rel = cur_p[0, :3, :3].transpose(-1, -2) @ cur_p[-1, :3, :3]
            loss_cross_pose = loss_cross_pose + F.smooth_l1_loss(cur_r_rel, prev_r_rel.detach(), beta=0.05)

            # Overlap-anchored unit-scale chaining of chunk k into chunk (k-1)'s gauge:
            # T_align = prev_p[mid] @ inv(cur_p[mid])  (pure SE(3), scale=1 -> penalizes scale drift!)
            mid = ov // 2
            r_align = prev_p[mid, :3, :3] @ cur_p[mid, :3, :3].transpose(-1, -2)
            t_align = prev_p[mid, :3, 3] - (r_align @ cur_p[mid, :3, 3])

            # Compare chained chunk k relative motion from overlap anchor against GT scaled by chunk (k-1)
            cur_all = chunk_poses[k].float()
            gt_all = chunk_gt_poses[k].float()
            cur_c_aligned = (cur_all[:, :3, 3] @ r_align.transpose(-1, -2)) + t_align[None, :]
            anchor_c = prev_p[mid, :3, 3]
            gt_anchor_c = cur_gt[mid, :3, 3]

            # Express displacements in overlap anchor camera frame (rotation-invariant gauge)
            disp_pred = (cur_c_aligned - anchor_c[None, :]) @ prev_p[mid, :3, :3]
            disp_gt = (gt_all[:, :3, 3] - gt_anchor_c[None, :]) @ prev_gt[mid, :3, :3]

            if valid_scale_flags[k - 1]:
                s_ref = chunk_scales[k - 1].detach().clamp(1e-3, 1e3)
                loss_cross_pose = loss_cross_pose + F.smooth_l1_loss(
                    disp_pred / s_ref, disp_gt, beta=0.1
                )
            cross_pairs += 1

        if valid_scale_flags[k] and valid_scale_flags[k - 1]:
            log_ratio = torch.log(chunk_scales[k].clamp_min(1e-4)) - torch.log(
                chunk_scales[k - 1].clamp_min(1e-4)
            )
            loss_cross_scale = loss_cross_scale + F.smooth_l1_loss(
                log_ratio, torch.zeros_like(log_ratio), beta=0.05
            )
            scale_pairs += 1

    if cross_pairs > 0:
        loss_cross_pose = loss_cross_pose / float(cross_pairs)
    if scale_pairs > 0:
        loss_cross_scale = loss_cross_scale / float(scale_pairs)

    # 3. Cross-chunk shared-scale log-depth consistency loss
    depth_terms = 0
    clip_depth_scale: Optional[torch.Tensor] = None
    for pred_d, gt_d in zip(chunk_pred_depths, chunk_gt_depths):
        if pred_d is None or gt_d is None:
            continue
        pd = pred_d.float()
        gd = gt_d.float().to(device=device)
        valid = torch.isfinite(pd) & torch.isfinite(gd) & (pd > 1e-3) & (gd > 0.05) & (gd < 100.0)
        if int(valid.sum().item()) < 64:
            continue
        if clip_depth_scale is None:
            # Anchor clip-wide depth scale on chunk 0 so subsequent chunks cannot drift in depth scale!
            clip_depth_scale = torch.median(gd[valid] / pd[valid].clamp_min(1e-4)).detach().clamp(1e-3, 1e3)
        log_err = torch.log((pd[valid] * clip_depth_scale).clamp_min(1e-4)) - torch.log(gd[valid])
        loss_depth = loss_depth + F.smooth_l1_loss(log_err, torch.zeros_like(log_err), beta=0.1)
        depth_terms += 1

    if depth_terms > 0:
        loss_depth = loss_depth / float(depth_terms)

    total = (
        w_intra_rot * loss_intra_rot
        + w_intra_trans * loss_intra_trans
        + w_cross_scale * loss_cross_scale
        + w_cross_pose * loss_cross_pose
        + w_depth * loss_depth
        + w_reg * loss_reg
    )
    metrics = {
        "loss": float(total.detach().item()),
        "intra_rot": float(loss_intra_rot.detach().item()),
        "intra_trans": float(loss_intra_trans.detach().item()),
        "cross_scale": float(loss_cross_scale.detach().item()),
        "cross_pose": float(loss_cross_pose.detach().item()),
        "depth": float(loss_depth.detach().item()),
        "reg": float(loss_reg.detach().item()),
    }
    return total, metrics


def _sample_clip_chunks(
    total_frames: int,
    num_chunks: int,
    chunk_new: int,
    overlap: int,
    rng: random.Random,
    deterministic: bool = False,
) -> List[List[int]]:
    """Build contiguous overlapping chunk index lists [K x W] inside [0, total_frames)."""
    clip_len = overlap + num_chunks * chunk_new
    if total_frames <= overlap + chunk_new:
        return [list(range(total_frames))]
    max_chunks = max(1, (total_frames - overlap) // chunk_new)
    eff_chunks = min(num_chunks, max_chunks)
    eff_len = overlap + eff_chunks * chunk_new
    max_start = max(0, total_frames - eff_len)
    start = (max_start // 2) if deterministic else rng.randint(0, max_start)

    chunks: List[List[int]] = []
    cur = start
    for k in range(eff_chunks):
        if k == 0:
            end = min(total_frames, cur + chunk_new + overlap)
            chunks.append(list(range(cur, end)))
            cur = end
        else:
            ov_start = max(start, cur - overlap)
            end = min(total_frames, cur + chunk_new)
            chunks.append(list(range(ov_start, end)))
            cur = end
    return chunks


def _run_clip_step(
    pi4_adapter: FrozenPi4Adapter,
    latent_adapter: LatentRecurrentCrossChunkAdapter,
    rgb_tensor: torch.Tensor,
    gt_poses_np: np.ndarray,
    gt_depths_np: Optional[np.ndarray],
    chunks: List[List[int]],
    overlap: int,
    depth_samples_per_chunk: int,
    device: torch.device,
    use_checkpointing: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run one TBPTT forward pass over `chunks` and return (loss, metrics)."""
    pi4_adapter.reset_caches()
    state_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    state = latent_adapter.init_scene_state(batch_size=1, device=device, dtype=state_dtype)

    chunk_poses: List[torch.Tensor] = []
    chunk_gt_poses: List[torch.Tensor] = []
    chunk_pred_depths: List[Optional[torch.Tensor]] = []
    chunk_gt_depths: List[Optional[torch.Tensor]] = []
    delta_regs: List[torch.Tensor] = []

    for k, g_idx in enumerate(chunks):
        imgs = rgb_tensor[g_idx].unsqueeze(0).to(device=device)
        norm_imgs = pi4_adapter.normalize_images(imgs)
        w_len = len(g_idx)

        d_idx: Optional[List[int]] = None
        if gt_depths_np is not None and depth_samples_per_chunk > 0:
            d_idx = sorted(
                set(np.linspace(0, w_len - 1, min(depth_samples_per_chunk, w_len)).round().astype(int).tolist())
            )

        out = pi4_adapter.run_geometry_trainable_chunk(
            norm_imgs,
            latent_adapter=latent_adapter,
            latent_state=state,
            frame_indices=g_idx,
            depth_sample_indices=d_idx,
            use_checkpointing=use_checkpointing,
        )
        chunk_poses.append(out["camera_poses"][0])
        chunk_gt_poses.append(torch.from_numpy(gt_poses_np[g_idx]).to(device=device, dtype=torch.float32))
        delta_regs.append(out["delta_reg_loss"])

        if d_idx is not None and "sampled_local_points" in out and gt_depths_np is not None:
            pred_z = out["sampled_local_points"][0, :, :, :, 2]
            gt_z = torch.from_numpy(gt_depths_np[[g_idx[i] for i in d_idx]])
            chunk_pred_depths.append(pred_z)
            chunk_gt_depths.append(gt_z)
        else:
            chunk_pred_depths.append(None)
            chunk_gt_depths.append(None)

        # Update persistent O(1) latent state using newly committed frames (keep gradient across chunks!)
        new_slice = slice(0, w_len) if k == 0 else slice(min(overlap, w_len - 1), w_len)
        geom_new = out["geometry"][:, new_slice, :, :]
        state = latent_adapter.update_state(state, geom_new, static_patch_weights=None)

    return compute_streaming_adapter_loss(
        chunk_poses=chunk_poses,
        chunk_gt_poses=chunk_gt_poses,
        chunk_overlap_len=overlap,
        chunk_pred_depths=chunk_pred_depths,
        chunk_gt_depths=chunk_gt_depths,
        delta_reg_losses=delta_regs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Route B O(1) LatentRecurrentCrossChunkAdapter on frozen Pi4")
    parser.add_argument("--config", type=str, default="configs/ablations/row7a_latent_adapter_no_gcr.yaml")
    parser.add_argument("--data-root", type=str, required=True, help="Root containing pointodyssey/{train,val}")
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--steps-per-epoch", type=int, default=64)
    parser.add_argument("--val-clips", type=int, default=12)
    parser.add_argument("--num-chunks", type=int, default=3)
    parser.add_argument("--chunk-new", type=int, default=32)
    parser.add_argument("--overlap", type=int, default=8)
    parser.add_argument("--depth-samples-per-chunk", type=int, default=4)
    parser.add_argument("--max-size", type=int, default=384, help="Training image long-side (384 or 512)")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-seqs", type=int, default=0, help="0 = use all available train seqs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cfg: ExperimentConfig = load_config(args.config, overrides=args.override)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from pi4 import Pi4

    model = Pi4.from_pretrained(cfg.weights_path).to(device).eval()
    pi4_adapter = FrozenPi4Adapter(model, cfg.asym_kv)
    latent_adapter = LatentRecurrentCrossChunkAdapter(cfg.latent_adapter).to(device)
    print(
        f"[RouteB] LatentRecurrentCrossChunkAdapter params: {latent_adapter.num_parameters():,} "
        f"(slots={cfg.latent_adapter.num_slots}, mem_dim={cfg.latent_adapter.mem_dim}, "
        f"loops={cfg.latent_adapter.start_loop}..{cfg.latent_adapter.end_loop})",
        flush=True,
    )

    po_root = Path(args.data_root) / "pointodyssey"
    train_ds = PointOdysseyDataset(po_root, split="train", max_size=args.max_size, max_frames=256, load_tracks=False)
    val_ds = PointOdysseyDataset(po_root, split="val", max_size=args.max_size, max_frames=256, load_tracks=False)
    train_indices = list(range(len(train_ds)))
    if args.max_train_seqs > 0:
        train_indices = train_indices[: args.max_train_seqs]
    val_indices = list(range(min(len(val_ds), args.val_clips)))
    print(f"[RouteB] Train seqs: {len(train_indices)}, Val seqs: {len(val_indices)}", flush=True)

    optimizer = torch.optim.AdamW(latent_adapter.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_opt_steps = max(1, (args.epochs * args.steps_per_epoch) // max(1, args.grad_accum))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=args.lr * 0.05)

    start_epoch = 0
    best_val = float("inf")
    last_ckpt = save_dir / "last.pt"
    if args.resume and last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        latent_adapter.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        best_val = float(ck.get("best_val", float("inf")))
        print(f"[RouteB] Resumed from {last_ckpt} at epoch {start_epoch}, best_val={best_val:.4f}", flush=True)

    history: List[Dict[str, float]] = []
    rng = random.Random(args.seed + start_epoch * 997)
    train_cache: Dict[int, object] = {}
    val_cache: Dict[int, object] = {}

    for epoch in range(start_epoch, args.epochs):
        t0 = time.perf_counter()
        latent_adapter.train()
        optimizer.zero_grad(set_to_none=True)
        tr_sums: Dict[str, float] = {}
        tr_cnt = 0

        for step in range(args.steps_per_epoch):
            seq_idx = rng.choice(train_indices)
            sample = train_cache.get(seq_idx)
            if sample is None:
                sample = train_ds[seq_idx]
                train_cache[seq_idx] = sample
            if sample.gt_poses_c2w is None or sample.rgb_tensor.shape[0] < args.overlap + args.chunk_new:
                continue
            chunks = _sample_clip_chunks(
                sample.rgb_tensor.shape[0],
                num_chunks=args.num_chunks,
                chunk_new=args.chunk_new,
                overlap=args.overlap,
                rng=rng,
                deterministic=False,
            )
            loss, m = _run_clip_step(
                pi4_adapter=pi4_adapter,
                latent_adapter=latent_adapter,
                rgb_tensor=sample.rgb_tensor,
                gt_poses_np=sample.gt_poses_c2w,
                gt_depths_np=sample.gt_depths,
                chunks=chunks,
                overlap=args.overlap,
                depth_samples_per_chunk=args.depth_samples_per_chunk,
                device=device,
                use_checkpointing=True,
            )
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            (loss / float(args.grad_accum)).backward()
            for k_m, v_m in m.items():
                tr_sums[k_m] = tr_sums.get(k_m, 0.0) + v_m
            tr_cnt += 1

            if (step + 1) % args.grad_accum == 0 or (step + 1) == args.steps_per_epoch:
                torch.nn.utils.clip_grad_norm_(latent_adapter.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 16 == 0 or (step + 1) == args.steps_per_epoch:
                print(
                    f"[Ep {epoch:02d} step {step + 1:02d}/{args.steps_per_epoch}] "
                    f"loss={tr_sums.get('loss', 0.0)/max(1, tr_cnt):.4f} "
                    f"cross_scale={tr_sums.get('cross_scale', 0.0)/max(1, tr_cnt):.4f} "
                    f"cross_pose={tr_sums.get('cross_pose', 0.0)/max(1, tr_cnt):.4f} "
                    f"cached={len(train_cache)}/{len(train_indices)} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

        # Validation on held-out PointOdyssey val split
        latent_adapter.eval()
        val_sums: Dict[str, float] = {}
        val_cnt = 0
        with torch.no_grad():
            for v_idx in val_indices:
                sample = val_cache.get(v_idx)
                if sample is None:
                    sample = val_ds[v_idx]
                    val_cache[v_idx] = sample
                if sample.gt_poses_c2w is None or sample.rgb_tensor.shape[0] < args.overlap + args.chunk_new:
                    continue
                chunks = _sample_clip_chunks(
                    sample.rgb_tensor.shape[0],
                    num_chunks=args.num_chunks,
                    chunk_new=args.chunk_new,
                    overlap=args.overlap,
                    rng=rng,
                    deterministic=True,
                )
                _, vm = _run_clip_step(
                    pi4_adapter=pi4_adapter,
                    latent_adapter=latent_adapter,
                    rgb_tensor=sample.rgb_tensor,
                    gt_poses_np=sample.gt_poses_c2w,
                    gt_depths_np=sample.gt_depths,
                    chunks=chunks,
                    overlap=args.overlap,
                    depth_samples_per_chunk=args.depth_samples_per_chunk,
                    device=device,
                    use_checkpointing=False,
                )
                for k_m, v_m in vm.items():
                    val_sums[k_m] = val_sums.get(k_m, 0.0) + v_m
                val_cnt += 1

        tr_avg = {k: v / max(1, tr_cnt) for k, v in tr_sums.items()}
        val_avg = {k: v / max(1, val_cnt) for k, v in val_sums.items()}
        val_loss = val_avg.get("loss", float("inf"))
        dt = time.perf_counter() - t0
        rec = {
            "epoch": epoch,
            "train_loss": tr_avg.get("loss", math.nan),
            "val_loss": val_loss,
            "val_cross_scale": val_avg.get("cross_scale", math.nan),
            "val_cross_pose": val_avg.get("cross_pose", math.nan),
            "val_depth": val_avg.get("depth", math.nan),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "sec": dt,
        }
        history.append(rec)
        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] train={rec['train_loss']:.4f} "
            f"val={val_loss:.4f} (cross_scale={rec['val_cross_scale']:.4f}, "
            f"cross_pose={rec['val_cross_pose']:.4f}, depth={rec['val_depth']:.4f}) "
            f"lr={rec['lr']:.2e} ({dt:.1f}s)",
            flush=True,
        )

        payload = {
            "epoch": epoch,
            "model": latent_adapter.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val": min(best_val, val_loss),
            "latent_adapter_cfg": cfg.latent_adapter.__dict__,
        }
        torch.save(payload, last_ckpt)
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": latent_adapter.state_dict(), "latent_adapter_cfg": cfg.latent_adapter.__dict__}, save_dir / "best.pt")

        (save_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
