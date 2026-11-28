#!/usr/bin/env python3
"""Train Tier-2 Cross-Chunk Parallel-Scan Dual-State SSM + 3D N2N Refiner on mixed caches."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.config import load_config
from asymstream_pi4.datasets import CachedTier2TrackDataset
from asymstream_pi4.models import CrossChunkDualStateSSMRefiner, Tier2RefinerLoss


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Tier-2 SSM Refiner on mixed Pi4 caches")
    parser.add_argument("--config", default=str(ROOT / "configs/ablations/row6_asymstream_tier2.yaml"))
    parser.add_argument("--train-cache", default=str(ROOT / "outputs/tier2_cache/train"))
    parser.add_argument("--val-cache", default=str(ROOT / "outputs/tier2_cache/val"))
    parser.add_argument("--save-dir", default=str(ROOT / "checkpoints/tier2_ssm"))
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--group-size", type=int, default=16, help="Co-existing tracks per scene group for 3D N2N")
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs")
    parser.add_argument("--lambda-selfsup", type=float, default=None, help="Weight for real_selfsup pseudo-GT samples")
    parser.add_argument("--augment-periodic-roll", action="store_true", help="Enable TAPNext++ long-occlusion drift augmentation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.ssm_refiner.epochs = int(args.epochs)
    lambda_selfsup = (
        float(args.lambda_selfsup)
        if args.lambda_selfsup is not None
        else float(getattr(cfg.ssm_refiner, "lambda_selfsup", 0.25))
    )

    g_sz = args.group_size if (cfg.ssm_refiner.use_spatial_n2n and args.group_size > 1) else None
    train_ds = CachedTier2TrackDataset(
        args.train_cache,
        seq_len=args.seq_len,
        group_size=g_sz,
        augment_periodic_roll=args.augment_periodic_roll,
    )
    val_ds = CachedTier2TrackDataset(args.val_cache, seq_len=args.seq_len, group_size=g_sz)
    if len(train_ds) == 0:
        raise FileNotFoundError(f"Empty training cache: {args.train_cache}. Run cache_tier2_features.py first.")

    batch_sz = max(1, cfg.ssm_refiner.batch_size // 4) if g_sz is not None else cfg.ssm_refiner.batch_size
    train_loader = DataLoader(train_ds, batch_size=batch_sz, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_sz, shuffle=False) if len(val_ds) > 0 else None

    model = CrossChunkDualStateSSMRefiner(cfg.ssm_refiner).cuda()
    criterion = Tier2RefinerLoss(cfg.ssm_refiner)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.ssm_refiner.lr, weight_decay=cfg.ssm_refiner.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.ssm_refiner.epochs), eta_min=cfg.ssm_refiner.lr * 0.05
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(1, cfg.ssm_refiner.epochs + 1):
        model.train()
        total_loss = 0.0
        sums = {"loss_3d": 0.0, "loss_vis": 0.0, "loss_seam": 0.0, "loss_zbuf": 0.0}
        for batch in train_loader:
            feats = batch["features"].cuda()
            raw_3d = batch["raw_3d"].cuda()
            ref_3d = batch["ref_3d"].cuda()
            gt_3d = batch["gt_3d"].cuda()
            gt_vis = batch["gt_vis"].cuda()
            valid = batch["valid"].cuda()
            seam = batch["seam_mask"].cuda()
            is_sup = batch["is_supervised"].cuda()
            sw = torch.where(is_sup > 0.5, torch.ones_like(is_sup), torch.full_like(is_sup, lambda_selfsup))

            optimizer.zero_grad(set_to_none=True)
            pred = model(feats, raw_3d, refresh_tracks_3d=ref_3d)
            loss, stats = criterion(
                pred,
                gt_3d,
                gt_vis,
                valid,
                seam_mask=seam,
                zbuf_diff=feats[..., 3],
                sample_weight=sw,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            for k in sums:
                sums[k] += float(stats.get(k, 0.0))

        scheduler.step()
        nb = max(1, len(train_loader))
        avg_train = total_loss / nb
        avg_val = avg_train
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    v_feats = batch["features"].cuda()
                    pred = model(
                        v_feats,
                        batch["raw_3d"].cuda(),
                        refresh_tracks_3d=batch["ref_3d"].cuda(),
                    )
                    l, _ = criterion(
                        pred,
                        batch["gt_3d"].cuda(),
                        batch["gt_vis"].cuda(),
                        batch["valid"].cuda(),
                        seam_mask=batch["seam_mask"].cuda(),
                        zbuf_diff=v_feats[..., 3],
                    )
                    val_loss += float(l.item())
            avg_val = val_loss / max(1, len(val_loader))

        print(
            f"Epoch {epoch:02d}/{cfg.ssm_refiner.epochs} | train={avg_train:.4f} | val={avg_val:.4f} "
            f"| l3d={sums['loss_3d']/nb:.4f} lvis={sums['loss_vis']/nb:.4f} "
            f"lseam={sums['loss_seam']/nb:.4f} lzbuf={sums['loss_zbuf']/nb:.4f}",
            flush=True,
        )
        torch.save({"model": model.state_dict(), "epoch": epoch}, save_dir / "last.pt")
        if avg_val <= best_val:
            best_val = avg_val
            torch.save({"model": model.state_dict(), "epoch": epoch}, save_dir / "best.pt")


if __name__ == "__main__":
    main()
