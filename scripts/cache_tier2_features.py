#!/usr/bin/env python3
"""Offline cache frozen Tier-1 Pi4 chunk track features (supervised + real self-supervised) to .npz."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.config import load_config
from asymstream_pi4.datasets import (
    BonnDynamicDataset,
    DynamicReplicaDataset,
    PointOdysseyDataset,
    SintelDynamicDataset,
    Stereo4DDataset,
    TUMDynamicsDataset,
)
from asymstream_pi4.models import build_tier2_refiner_features
from asymstream_pi4.pi4_adapter import FrozenPi4Adapter
from asymstream_pi4.pipelines import AsymStreamPi4Pipeline

DEFAULT_ROOTS = {
    "pointodyssey": ROOT / "data/pointodyssey",
    "dynamic_replica": ROOT / "data/dynamic_replica",
    "stereo4d": ROOT / "data/stereo4d",
    "tum": ROOT / "data/tum_dynamics",
    "bonn": ROOT / "data/bonn",
    "sintel": ROOT / "data/sintel",
}


def _make_grid_queries(height: int, width: int, num_queries: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate an interior frame-0 pixel query grid for real videos lacking 3D track GT."""
    side = max(4, int(round(np.sqrt(num_queries))))
    mx = max(8.0, 0.08 * width)
    my = max(8.0, 0.08 * height)
    xs = np.linspace(mx, width - 1.0 - mx, side, dtype=np.float32)
    ys = np.linspace(my, height - 1.0 - my, side, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    q_pts = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)[:num_queries].astype(np.float32)
    q_frames = np.zeros(len(q_pts), dtype=np.int64)
    return q_pts, q_frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline cache Tier-2 SSM features from frozen Pi4")
    parser.add_argument("--config", default=str(ROOT / "configs/ablations/row5_asymstream_tier1.yaml"))
    parser.add_argument(
        "--dataset",
        default="pointodyssey",
        choices=["pointodyssey", "dynamic_replica", "stereo4d", "tum", "bonn", "sintel"],
    )
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--cache-dir", default=str(ROOT / "outputs/tier2_cache"))
    parser.add_argument("--max-seqs", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--num-real-queries", type=int, default=256)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--use-propagated-zbuf", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    use_prop_zbuf = bool(args.use_propagated_zbuf or cfg.ssm_refiner.use_propagated_zbuf)
    mf = args.max_frames if args.max_frames is not None else cfg.max_frames
    data_root = Path(args.data_root) if args.data_root is not None else DEFAULT_ROOTS[args.dataset]

    if args.dataset == "pointodyssey":
        ds = PointOdysseyDataset(data_root, split=args.split, max_size=cfg.window.max_size, max_frames=mf)
    elif args.dataset == "dynamic_replica":
        ds = DynamicReplicaDataset(data_root, split=args.split, max_size=cfg.window.max_size, max_frames=mf)
    elif args.dataset == "stereo4d":
        ds = Stereo4DDataset(data_root, split=args.split, max_size=cfg.window.max_size, max_frames=mf)
    elif args.dataset == "tum":
        ds = TUMDynamicsDataset(data_root, max_size=cfg.window.max_size, max_frames=mf)
    elif args.dataset == "sintel":
        ds = SintelDynamicDataset(data_root, max_size=cfg.window.max_size, max_frames=mf)
    else:
        ds = BonnDynamicDataset(data_root, max_size=cfg.window.max_size, max_frames=mf)

    if len(ds) == 0:
        raise FileNotFoundError(f"No sequences found for dataset={args.dataset} under {data_root} ({args.split})")

    from pi4 import Pi4

    model = Pi4.from_pretrained(cfg.weights_path).cuda().eval()
    adapter = FrozenPi4Adapter(model, cfg.asym_kv)
    pipe = AsymStreamPi4Pipeline(adapter, cfg)

    cache_dir = Path(args.cache_dir)
    if args.dataset == "pointodyssey" and cache_dir.name == "tier2_cache":
        cache_dir = cache_dir / args.split
    cache_dir.mkdir(parents=True, exist_ok=True)
    limit = len(ds) if args.max_seqs is None else min(len(ds), args.max_seqs)

    for idx in range(limit):
        try:
            sample = ds[idx]
            out_file = cache_dir / f"{args.dataset}_{sample.seq_name.replace('/', '_')}.npz"
            legacy_file = cache_dir / f"{sample.seq_name.replace('/', '_')}.npz"
            if not args.overwrite and (out_file.is_file() or legacy_file.is_file()):
                continue

            is_real_selfsup = sample.gt_tracks_3d is None or args.dataset in ("tum", "bonn", "sintel")
            if sample.query_points_2d is not None and sample.query_frames is not None:
                q_pts = sample.query_points_2d
                q_frames = sample.query_frames
            else:
                _, _, h, w = sample.rgb_tensor.shape
                q_pts, q_frames = _make_grid_queries(h, w, args.num_real_queries)

            out = pipe.run(
                sample.rgb_tensor,
                query_points_2d=q_pts,
                query_frames=q_frames,
            )
            assert out.tracks_2d is not None and out.tracks_3d is not None
            assert out.tracking_confidence is not None and out.visibility is not None
            t_len = out.tracks_3d.shape[1]

            raw3d_np = np.nan_to_num(out.tracks_3d, nan=0.0).astype(np.float32)
            t2d_np = np.nan_to_num(out.tracks_2d, nan=0.0).astype(np.float32)
            t2d_cpu = torch.from_numpy(t2d_np)
            t3d_cpu = torch.from_numpy(raw3d_np)
            poses_cpu = torch.from_numpy(out.camera_poses)
            lpts_cpu = torch.from_numpy(out.local_points)
            gconf_cpu = torch.from_numpy(out.confidence)
            mconf_cpu = torch.from_numpy(out.tracking_confidence)
            vis_cpu = torch.from_numpy(out.visibility)

            raw_seams = out.extra.get("seam_flags") if out.extra else None
            if raw_seams is not None and len(raw_seams) == t_len:
                seam_mask = np.asarray(raw_seams, dtype=np.float32).copy()
            else:
                seam_mask = np.zeros(t_len, dtype=np.float32)
                stride_chunk = cfg.window.chunk_new
                seam_mask[stride_chunk::stride_chunk] = 1.0
            seam_cpu = torch.from_numpy(seam_mask)
            qf_cpu = torch.from_numpy(q_frames)

            dino_o_raw = out.extra.get("dino_cos_origin") if out.extra else None
            dino_r_raw = out.extra.get("dino_cos_refresh") if out.extra else None
            ref3d_raw = out.extra.get("ref_tracks_3d") if out.extra else None
            orig3d_raw = out.extra.get("origin_tracks_3d") if out.extra else None
            raw_vis_np = (
                np.asarray(out.extra["raw_vis"], dtype=np.float32)
                if (out.extra and "raw_vis" in out.extra)
                else out.visibility.astype(np.float32)
            )

            dino_o_np = (
                np.where(np.isfinite(dino_o_raw), dino_o_raw, raw_vis_np).astype(np.float32)
                if dino_o_raw is not None
                else None
            )
            dino_r_np = (
                np.where(np.isfinite(dino_r_raw), dino_r_raw, out.tracking_confidence).astype(np.float32)
                if dino_r_raw is not None
                else None
            )
            if use_prop_zbuf and orig3d_raw is not None and ref3d_raw is not None:
                diff_r = np.linalg.norm(
                    np.nan_to_num(ref3d_raw, nan=0.0) - raw3d_np, axis=-1
                )
                use_orig = (diff_r < 1e-4) & np.isfinite(orig3d_raw).all(axis=-1)
                alt_raw = np.where(use_orig[..., None], orig3d_raw, ref3d_raw)
                ref3d_np = np.where(np.isfinite(alt_raw), alt_raw, raw3d_np).astype(np.float32)
            else:
                ref3d_np = (
                    np.where(np.isfinite(ref3d_raw), ref3d_raw, raw3d_np).astype(np.float32)
                    if ref3d_raw is not None
                    else None
                )
            orig3d_np = (
                np.where(np.isfinite(orig3d_raw), orig3d_raw, raw3d_np).astype(np.float32)
                if orig3d_raw is not None
                else raw3d_np
            )

            feats_t = build_tier2_refiner_features(
                tracks_2d=t2d_cpu,
                tracks_3d=t3d_cpu,
                camera_poses=poses_cpu,
                local_points=lpts_cpu,
                mot_conf=mconf_cpu,
                geo_conf_map=gconf_cpu,
                vis_prior=torch.from_numpy(raw_vis_np),
                seam_flags=seam_cpu,
                query_frames=qf_cpu,
                refresh_tracks_3d=(torch.from_numpy(ref3d_np) if ref3d_np is not None else None),
                dino_cos_origin=(torch.from_numpy(dino_o_np) if dino_o_np is not None else None),
                dino_cos_refresh=(torch.from_numpy(dino_r_np) if dino_r_np is not None else None),
                metric_scale=1.0,
                use_propagated_zbuf=use_prop_zbuf,
            )
            feats_np = feats_t.cpu().numpy()

            if is_real_selfsup:
                # High-precision anchor-agreement + physical Z-buffer self-supervised pseudo-labels
                ref_eff = ref3d_np if ref3d_np is not None else raw3d_np
                zbuf_diff = feats_np[..., 3]
                agree = np.linalg.norm(raw3d_np - ref_eff, axis=-1) <= 0.06
                on_surf = np.abs(zbuf_diff) <= 0.06
                hi_conf = (
                    (out.tracking_confidence >= 0.70)
                    & (out.visibility >= 0.70)
                    & np.isfinite(out.tracks_3d).all(axis=-1)
                )
                pseudo_occ = zbuf_diff > 0.12
                gt_3d_out = np.where(agree[..., None], 0.5 * (raw3d_np + ref_eff), raw3d_np).astype(np.float32)
                gt_2d_out = t2d_np
                gt_vis_out = np.where(pseudo_occ, 0.0, (out.visibility >= 0.65).astype(np.float32)).astype(np.float32)
                valid_out = ((agree & on_surf & hi_conf) | pseudo_occ).astype(np.float32)
                is_sup_flag = np.float32(0.0)
            else:
                assert sample.gt_tracks_3d is not None and sample.gt_visibs is not None and sample.gt_valids is not None
                gt_3d_out = np.nan_to_num(sample.gt_tracks_3d, nan=0.0).astype(np.float32)
                gt_2d_out = (
                    np.nan_to_num(sample.gt_tracks_2d, nan=0.0).astype(np.float32)
                    if sample.gt_tracks_2d is not None
                    else t2d_np
                )
                gt_vis_out = sample.gt_visibs.astype(np.float32)
                valid_out = sample.gt_valids.astype(np.float32)
                is_sup_flag = np.float32(1.0)

            has_2d_proj = np.float32(0.0)
            w2c_out = np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0)
            intr_out = np.repeat(np.eye(3, dtype=np.float32)[None], t_len, axis=0)
            if (
                not is_real_selfsup
                and sample.gt_poses_c2w is not None
                and sample.intrinsics is not None
                and sample.gt_tracks_2d is not None
            ):
                c2w_gt = np.asarray(sample.gt_poses_c2w[:t_len], dtype=np.float64)
                intr_raw = np.asarray(sample.intrinsics, dtype=np.float32)
                intr_gt = (
                    np.repeat(intr_raw[None], t_len, axis=0)
                    if intr_raw.ndim == 2
                    else intr_raw[:t_len]
                )
                if (
                    len(c2w_gt) == t_len
                    and len(intr_gt) == t_len
                    and np.isfinite(c2w_gt).all()
                    and np.isfinite(intr_gt).all()
                ):
                    w2c_cand = np.linalg.inv(c2w_gt)
                    # Self-check GT 3D -> 2D reprojection consistency before enabling loss_2d
                    p_cam_chk = (
                        np.einsum("tij,ntj->nti", w2c_cand[:, :3, :3], gt_3d_out.astype(np.float64))
                        + w2c_cand[:, :3, 3][None, :, :]
                    )
                    m_chk = (
                        (gt_vis_out > 0.5)
                        & (valid_out > 0.5)
                        & np.isfinite(p_cam_chk).all(axis=-1)
                        & (p_cam_chk[..., 2] > 0.1)
                        & np.isfinite(gt_2d_out).all(axis=-1)
                    )
                    if int(m_chk.sum()) >= 16:
                        uv_h = np.einsum(
                            "tij,ntj->nti",
                            intr_gt.astype(np.float64),
                            p_cam_chk / np.maximum(p_cam_chk[..., 2:3], 0.1),
                        )
                        err_px = np.linalg.norm(uv_h[..., :2][m_chk] - gt_2d_out[m_chk], axis=-1)
                        med_err = float(np.median(err_px))
                        if np.isfinite(med_err) and med_err < 2.0:
                            w2c_out = w2c_cand.astype(np.float32)
                            intr_out = intr_gt.astype(np.float32)
                            has_2d_proj = np.float32(1.0)

            import hashlib as _hl, json as _js
            cfg_sha = _hl.sha256(_js.dumps(cfg.to_dict(), sort_keys=True, default=str).encode("utf-8")).hexdigest()
            np.savez_compressed(
                out_file,
                features=feats_np.astype(np.float16),
                raw_3d=raw3d_np,
                ref_3d=(ref3d_np if ref3d_np is not None else raw3d_np),
                origin_3d=orig3d_np,
                raw_vis=raw_vis_np,
                gt_3d=gt_3d_out,
                gt_2d=gt_2d_out,
                gt_vis=gt_vis_out,
                valid=valid_out,
                seam_mask=seam_mask,
                camera_poses_w2c=w2c_out,
                intrinsics=intr_out,
                has_2d_proj=has_2d_proj,
                is_supervised=is_sup_flag,
                use_propagated_zbuf=np.float32(1.0 if use_prop_zbuf else 0.0),
                source_config_name=np.array(str(cfg.name)),
                source_config_sha256=np.array(cfg_sha),
            )
            print(
                f"[{idx + 1}/{limit}] Cached {out_file.name} (T={t_len}, sup={bool(is_sup_flag > 0.5)})",
                flush=True,
            )
        except Exception as exc:
            print(f"[WARN] Skipping seq idx={idx} ({args.dataset}): {exc}", flush=True)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
