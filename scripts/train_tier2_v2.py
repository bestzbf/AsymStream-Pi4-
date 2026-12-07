#!/usr/bin/env python3
"""Phase 3 Trainer: Scale-Invariant Bidirectional 4D Track & Occlusion Refiner (Tier-2 v2).

Trains on Sim(3)-prealigned multi-domain caches (PointOdyssey train + DynamicReplica train +
Real-world ScanNet/ScanNet++/WildRGBD/DL3DV geometric reprojection tracks — ZERO PStudio or
PointOdyssey-test leakage!) with:
  - Step-0 exact Tier-1 baseline verification (`AJ_3D`, `APD_3D`, `OA`, `AJ_3D_reapp` on val cache!)
  - Strictly scale-invariant 16-dim features + Bidirectional Parallel-Scan Dual-State SSM
  - Exact zero-init residual gates on top of calibrated Tier-1 (`po_static_visibility` + `raw_3d`)
  - EMA weights + Cosine LR with warmup + best val AJ_3D / loss checkpointing
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.config import load_config
from asymstream_pi4.datasets import CachedTier2TrackDataset
from asymstream_pi4.models import CrossChunkDualStateSSMRefiner, Tier2RefinerLoss


@torch.no_grad()
def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_e, p in zip(ema_model.parameters(), model.parameters()):
        p_e.mul_(decay).add_(p, alpha=1.0 - decay)


@torch.no_grad()
def _evaluate_val_tracking_metrics(
    model: CrossChunkDualStateSSMRefiner,
    criterion: Tier2RefinerLoss,
    val_loader: DataLoader,
) -> Dict[str, float]:
    """Compute val loss + approximate TAPVid-3D-style OA, APD_3D, AJ_3D, and reappearance OA/AJ_3D."""
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    n_batches = 0

    oa_corr = 0.0
    oa_tot = 0.0
    reapp_oa_corr = 0.0
    reapp_oa_tot = 0.0

    # 5 relative 3D thresholds (1%, 2%, 4%, 8%, 16% of depth) matching TAPVid-3D depth-relative APD!
    rel_thresh = (0.01, 0.02, 0.04, 0.08, 0.16)
    apd_hits = [0.0] * len(rel_thresh)
    apd_tot = 0.0
    aj_tp = [0.0] * len(rel_thresh)
    aj_den = [0.0] * len(rel_thresh)
    reapp_tp = [0.0] * len(rel_thresh)
    reapp_den = [0.0] * len(rel_thresh)

    for batch in val_loader:
        feats = batch["features"].cuda()
        raw_3d = batch["raw_3d"].cuda()
        ref_3d = batch["ref_3d"].cuda()
        gt_3d = batch["gt_3d"].cuda()
        gt_vis = batch["gt_vis"].cuda()
        valid = batch["valid"].cuda()
        seam = batch["seam_mask"].cuda()
        vis_prior = batch["raw_vis"].cuda() if "raw_vis" in batch else None
        has_2d = "has_2d_proj" in batch and bool((batch["has_2d_proj"] > 0.5).any())

        pred = model(feats, raw_3d, refresh_tracks_3d=ref_3d, vis_prior=vis_prior)
        loss, _ = criterion(
            pred,
            gt_3d,
            gt_vis,
            valid,
            seam_mask=seam,
            camera_poses_w2c=(batch["camera_poses_w2c"].cuda() if has_2d else None),
            intrinsics=(batch["intrinsics"].cuda() if has_2d else None),
            gt_2d=(batch["gt_2d"].cuda() if has_2d else None),
            zbuf_diff=feats[..., 3],
            proj_valid_mask=((batch["has_2d_proj"].cuda() > 0.5) if has_2d else None),
        )
        loss_sum += float(loss.item())
        n_batches += 1

        p3 = pred["refined_tracks_3d"].reshape(-1, pred["refined_tracks_3d"].shape[-2], 3)
        g3 = gt_3d.reshape(-1, gt_3d.shape[-2], 3)
        pv = (pred["visibility"].reshape(-1, gt_vis.shape[-1]) >= 0.5)
        gv = (gt_vis.reshape(-1, gt_vis.shape[-1]) > 0.5)
        vm = (valid.reshape(-1, valid.shape[-1]) > 0.5)

        # Reappearance mask (aligned with tracking_metrics.py): VISIBLE frames after at least 1 occlusion!
        occ_seen = torch.cumsum((vm & (~gv)).long(), dim=1) > 0
        reapp_m = vm & gv & occ_seen

        oa_corr += float((pv == gv)[vm].float().sum().item())
        oa_tot += float(vm.float().sum().item())
        if reapp_m.any():
            reapp_oa_corr += float((pv == gv)[reapp_m].float().sum().item())
            reapp_oa_tot += float(reapp_m.float().sum().item())

        depth = g3.norm(dim=-1).clamp(min=1e-3)
        rel_err = (p3 - g3).norm(dim=-1) / depth  # [M, T]
        vis_val = vm & gv
        apd_tot += float(vis_val.float().sum().item())
        for ti, thr in enumerate(rel_thresh):
            within = rel_err <= thr
            apd_hits[ti] += float((vis_val & within).float().sum().item())
            tp_mask = vm & gv & pv & within
            den_mask = vm & (gv | pv)
            aj_tp[ti] += float(tp_mask.float().sum().item())
            aj_den[ti] += float(den_mask.float().sum().item())
            if reapp_m.any():
                reapp_tp[ti] += float((reapp_m & gv & pv & within).float().sum().item())
                reapp_den[ti] += float((reapp_m & (gv | pv)).float().sum().item())

    if was_training:
        model.train()

    oa = 100.0 * oa_corr / max(1.0, oa_tot)
    oa_reapp = 100.0 * reapp_oa_corr / max(1.0, reapp_oa_tot)
    apd = 100.0 * float(np.mean([h / max(1.0, apd_tot) for h in apd_hits]))
    aj = 100.0 * float(np.mean([tp / max(1.0, dn) for tp, dn in zip(aj_tp, aj_den)]))
    aj_reapp = 100.0 * float(np.mean([tp / max(1.0, dn) for tp, dn in zip(reapp_tp, reapp_den)]))
    return {
        "val_loss": loss_sum / max(1, n_batches),
        "oa": oa,
        "apd_3d": apd,
        "aj_3d": aj,
        "oa_reapp": oa_reapp,
        "aj_3d_reapp": aj_reapp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: Scale-Invariant Bidirectional Tier-2 v2 Trainer")
    parser.add_argument("--config", default=str(ROOT / "configs/ablations/row6f_row5m_tier2_v2.yaml"))
    parser.add_argument("--train-cache", required=True, help="Comma-separated list of v2 train cache dirs")
    parser.add_argument("--val-cache", required=True, help="Comma-separated list of v2 val cache dirs")
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cfg = load_config(args.config)
    cfg.ssm_refiner.epochs = int(args.epochs)
    cfg.ssm_refiner.lr = float(args.lr)
    cfg_sha = hashlib.sha256(json.dumps(cfg.to_dict(), sort_keys=True, default=str).encode("utf-8")).hexdigest()

    g_sz = args.group_size if (cfg.ssm_refiner.use_spatial_n2n and args.group_size > 1) else None
    # Note: caches built by cache_tier2_v2_multidomain.py are ALREADY Sim(3)-prealigned -> align_gt_scale=False!
    train_ds = CachedTier2TrackDataset(
        args.train_cache,
        seq_len=args.seq_len,
        group_size=g_sz,
        align_gt_scale=False,
        augment_periodic_roll=False,
    )
    val_ds = CachedTier2TrackDataset(
        args.val_cache,
        seq_len=args.seq_len,
        group_size=g_sz,
        align_gt_scale=False,
        augment_periodic_roll=False,
    )
    if len(train_ds) == 0:
        raise FileNotFoundError(f"Empty Tier-2 v2 train cache: {args.train_cache}")
    if len(val_ds) == 0:
        raise FileNotFoundError(f"Empty Tier-2 v2 val cache: {args.val_cache}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = CrossChunkDualStateSSMRefiner(cfg.ssm_refiner).cuda()
    ema_model = deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    criterion = Tier2RefinerLoss(cfg.ssm_refiner)
    gate_params = [p for n, p in model.named_parameters() if n.endswith("_res_gate")]
    other_params = [p for n, p in model.named_parameters() if not n.endswith("_res_gate")]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": float(cfg.ssm_refiner.lr), "weight_decay": float(cfg.ssm_refiner.weight_decay)},
            {"params": gate_params, "lr": float(cfg.ssm_refiner.lr) * 10.0, "weight_decay": 0.0},
        ]
    )
    warmup = max(1, min(3, cfg.ssm_refiner.epochs // 8))

    def lr_fn(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / float(max(1, cfg.ssm_refiner.epochs - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Phase3 Tier-2 v2] params={n_params:,} train_files={len(train_ds.files)} ({len(train_ds)} samples) "
        f"val_files={len(val_ds.files)} ({len(val_ds)} samples) bidir={cfg.ssm_refiner.bidirectional} "
        f"scale_inv={cfg.ssm_refiner.scale_invariant_v2}",
        flush=True,
    )

    # Step 0 exact Tier-1 baseline verification!
    base_val = _evaluate_val_tracking_metrics(model, criterion, val_loader)
    print(
        f"[Epoch 00 (Exact Tier-1 Baseline)] val_loss={base_val['val_loss']:.4f} "
        f"AJ_3D={base_val['aj_3d']:.2f}% APD_3D={base_val['apd_3d']:.2f}% OA={base_val['oa']:.2f}% "
        f"AJ_reapp={base_val['aj_3d_reapp']:.2f}% OA_reapp={base_val['oa_reapp']:.2f}%",
        flush=True,
    )

    best_aj = base_val["aj_3d"]
    best_ema_aj = base_val["aj_3d"]
    best_loss = base_val["val_loss"]
    history: List[Dict[str, object]] = [{"epoch": 0, "val": base_val}]
    ssm_cfg_dict = dict(cfg.ssm_refiner.__dict__)

    for epoch in range(1, cfg.ssm_refiner.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        sums = {"loss_total": 0.0, "loss_3d": 0.0, "loss_2d": 0.0, "loss_vis": 0.0, "loss_seam": 0.0, "loss_zbuf": 0.0}
        nb = 0
        for batch in train_loader:
            feats = batch["features"].cuda(non_blocking=True)
            raw_3d = batch["raw_3d"].cuda(non_blocking=True)
            ref_3d = batch["ref_3d"].cuda(non_blocking=True)
            gt_3d = batch["gt_3d"].cuda(non_blocking=True)
            gt_vis = batch["gt_vis"].cuda(non_blocking=True)
            valid = batch["valid"].cuda(non_blocking=True)
            seam = batch["seam_mask"].cuda(non_blocking=True)
            vis_prior = batch["raw_vis"].cuda(non_blocking=True) if "raw_vis" in batch else None
            has_2d = "has_2d_proj" in batch and bool((batch["has_2d_proj"] > 0.5).any())

            # Sim(3)-equivariant random global SO(3) rotation + scale [0.25x .. 4.0x] augmentation
            if cfg.ssm_refiner.scale_invariant_v2:
                sc = float(math.exp(random.uniform(math.log(0.25), math.log(4.0))))
                q_rot, _ = torch.linalg.qr(torch.randn(3, 3, device=raw_3d.device, dtype=torch.float32))
                if torch.linalg.det(q_rot) < 0:
                    q_rot[:, 0] = -q_rot[:, 0]
                raw_3d = torch.matmul(raw_3d, q_rot.T) * sc
                ref_3d = torch.matmul(ref_3d, q_rot.T) * sc
                gt_3d = torch.matmul(gt_3d, q_rot.T) * sc
                if has_2d:
                    w2c = batch["camera_poses_w2c"].cuda(non_blocking=True).clone()
                    w2c[..., :3, :3] = torch.matmul(w2c[..., :3, :3], q_rot.T)
                    w2c[..., :3, 3] *= sc
                else:
                    w2c = None
            else:
                w2c = batch["camera_poses_w2c"].cuda(non_blocking=True) if has_2d else None

            optimizer.zero_grad(set_to_none=True)
            pred = model(feats, raw_3d, refresh_tracks_3d=ref_3d, vis_prior=vis_prior)
            loss, stats = criterion(
                pred,
                gt_3d,
                gt_vis,
                valid,
                seam_mask=seam,
                camera_poses_w2c=w2c,
                intrinsics=(batch["intrinsics"].cuda(non_blocking=True) if has_2d else None),
                gt_2d=(batch["gt_2d"].cuda(non_blocking=True) if has_2d else None),
                zbuf_diff=feats[..., 3],
                proj_valid_mask=((batch["has_2d_proj"].cuda(non_blocking=True) > 0.5) if has_2d else None),
            )
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            _update_ema(ema_model, model, decay=args.ema_decay)
            for k in sums:
                sums[k] += float(stats.get(k, 0.0))
            nb += 1

        scheduler.step()
        val_raw = _evaluate_val_tracking_metrics(model, criterion, val_loader)
        val_ema = _evaluate_val_tracking_metrics(ema_model, criterion, val_loader)
        dt = time.perf_counter() - t0
        tr_avg = {k: v / max(1, nb) for k, v in sums.items()}
        vg = float(torch.tanh(model.vis_res_gate).item()) if model.vis_res_gate is not None else 0.0
        dg = float(torch.tanh(model.delta_res_gate).item()) if model.delta_res_gate is not None else 0.0
        ag = float(torch.tanh(model.anchor_res_gate).item()) if model.anchor_res_gate is not None else 0.0
        print(
            f"[Ep {epoch:02d}/{cfg.ssm_refiner.epochs}] tr={tr_avg['loss_total']:.4f} "
            f"(3d={tr_avg['loss_3d']:.3f} vis={tr_avg['loss_vis']:.3f} 2d={tr_avg['loss_2d']:.3f}) | "
            f"val_raw: loss={val_raw['val_loss']:.4f} AJ={val_raw['aj_3d']:.2f}% APD={val_raw['apd_3d']:.2f}% "
            f"OA={val_raw['oa']:.2f}% reapp={val_raw['aj_3d_reapp']:.2f}% (OAr={val_raw['oa_reapp']:.1f}%) | "
            f"val_ema: AJ={val_ema['aj_3d']:.2f}% APD={val_ema['apd_3d']:.2f}% OA={val_ema['oa']:.2f}% reapp={val_ema['aj_3d_reapp']:.2f}% (OAr={val_ema['oa_reapp']:.1f}%) | "
            f"g=({vg:+.3f},{dg:+.3f},{ag:+.3f}) ({dt:.1f}s)",
            flush=True,
        )

        rec = {"epoch": epoch, "train": tr_avg, "val_raw": val_raw, "val_ema": val_ema}
        history.append(rec)
        (save_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        base_payload = {
            "epoch": epoch,
            "config_name": str(cfg.name),
            "config_sha256": cfg_sha,
            "ssm_refiner_cfg": ssm_cfg_dict,
        }
        torch.save({**base_payload, "model": model.state_dict(), "val": val_raw}, save_dir / "last.pt")
        if val_raw["aj_3d"] > best_aj:
            best_aj = val_raw["aj_3d"]
            torch.save({**base_payload, "model": model.state_dict(), "val": val_raw}, save_dir / "best_aj3d.pt")
        if val_ema["aj_3d"] > best_ema_aj:
            best_ema_aj = val_ema["aj_3d"]
            torch.save({**base_payload, "model": ema_model.state_dict(), "val": val_ema}, save_dir / "best_ema_aj3d.pt")
        if val_ema["val_loss"] < best_loss:
            best_loss = val_ema["val_loss"]
            torch.save({**base_payload, "model": ema_model.state_dict(), "val": val_ema}, save_dir / "best_ema_loss.pt")

    print(
        f"[Phase3] Done! Base AJ_3D={base_val['aj_3d']:.2f}% -> best_raw={best_aj:.2f}% best_ema={best_ema_aj:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
