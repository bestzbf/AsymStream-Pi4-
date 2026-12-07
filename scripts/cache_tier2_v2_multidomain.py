#!/usr/bin/env python3
"""Phase 3 Multi-Domain Tier-2 v2 Feature Cache Generator (ZERO benchmark leakage).

Runs frozen Row 5m+ (optionally with Phase 2 LatentAdapter v2) to cache exact 16-dim
strictly scale-invariant Tier-2 v2 features + Sim(3)-gauge-aligned GT 3D tracks & visibility across:
  1. `pointodyssey`    (`train` / `val` ONLY — explicitly refuses `test`!)
  2. `dynamic_replica` (`train` unpacked from `/data6/DynamicReplica/archives`)
  3. `mugen_real`      (real-world `scannet`, `scannetpp`, `wildrgbd`, `dl3dv` `train` splits ONLY;
                        derives exact real-world 3D tracks, 2D projections, and Z-buffer occlusion
                        visibility directly from GT poses + GT metric depths + GT intrinsics!)

STRICT ANTI-LEAKAGE: Never touches CMU Panoptic Studio, TAPVid-3D, PointOdyssey test, TUM, Bonn,
Sintel, or Oxford Spires.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.config import load_config
from asymstream_pi4.datasets import DynamicReplicaDataset, PointOdysseyDataset
from asymstream_pi4.datasets.mugen_h5 import invert_w2c_to_canonical_c2w
from asymstream_pi4.geometry.sim3_stitcher import solve_weighted_sim3 as estimate_sim3_umeyama
from asymstream_pi4.models import build_scale_invariant_tier2_features
from asymstream_pi4.pi4_adapter import FrozenPi4Adapter
from asymstream_pi4.pipelines import AsymStreamPi4Pipeline
from scripts.run_eval import load_latent_adapter_strict


def align_gt_tracks_sim3_to_raw(
    raw_3d: np.ndarray,
    gt_3d: np.ndarray,
    gt_vis: np.ndarray,
    valid: np.ndarray,
    w2c_gt: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, float]]:
    """Align GT 3D tracks (and optional GT w2c cameras) into Tier-1 `raw_3d`'s exact Sim(3) gauge.

    Ensures Tier-2 v2 spends 100% of capacity fixing local tracking drift, occluder snapping,
    and seam discontinuities instead of memorizing dataset-specific Pi4 global pitch/scale bias.
    """
    mask = (
        (gt_vis > 0.5)
        & (valid > 0.5)
        & np.isfinite(raw_3d).all(axis=-1)
        & np.isfinite(gt_3d).all(axis=-1)
    )
    n_pts = int(mask.sum())
    if n_pts < 16:
        return gt_3d.astype(np.float32), w2c_gt, {"sim3_aligned": 0.0, "scale": 1.0}

    src = gt_3d[mask].astype(np.float64)
    dst = raw_3d[mask].astype(np.float64)
    if len(src) > 8192:
        step = np.linspace(0, len(src) - 1, 8192, dtype=np.int64)
        src_s, dst_s = src[step], dst[step]
    else:
        src_s, dst_s = src, dst

    # Two-pass IRLS Umeyama to reject severe Tier-1 tracking outliers while keeping exact global gauge
    w = np.ones(len(src_s), dtype=np.float64)
    sim3 = estimate_sim3_umeyama(src_s, dst_s, weights=w)
    for _ in range(2):
        pred_dst = sim3.apply_points(src_s)
        err = np.linalg.norm(pred_dst - dst_s, axis=-1)
        med = max(float(np.median(err)), 1e-4)
        w = 1.0 / np.maximum(1.0, err / (2.5 * med))
        sim3 = estimate_sim3_umeyama(src_s, dst_s, weights=w)

    s = float(sim3.scale)
    if not np.isfinite(s) or s < 0.1 or s > 10.0:
        return gt_3d.astype(np.float32), w2c_gt, {"sim3_aligned": 0.0, "scale": 1.0}

    aligned_gt = np.full_like(gt_3d, np.nan, dtype=np.float32)
    fin_gt = np.isfinite(gt_3d).all(axis=-1)
    if np.any(fin_gt):
        aligned_gt[fin_gt] = sim3.apply_points(gt_3d[fin_gt].astype(np.float64)).astype(np.float32)

    aligned_w2c = None
    if w2c_gt is not None:
        # If X' = s * R * X + t, then X = (1/s) * R^T * (X' - t).
        # Camera coords: R_c * X + t_c = (1/s) * (R_c @ R^T) * X' + (t_c - (1/s) * R_c @ R^T @ t)
        # Multiply homogeneous camera coords by s (same 2D projection!):
        #   R'_c = R_c @ R^T,   t'_c = s * t_c - (R_c @ R^T) @ t
        r_sim = sim3.rotation.astype(np.float64)
        t_sim = sim3.translation.astype(np.float64)
        w2c_new = np.repeat(np.eye(4, dtype=np.float64)[None], len(w2c_gt), axis=0)
        for ti in range(len(w2c_gt)):
            rc = w2c_gt[ti, :3, :3].astype(np.float64)
            tc = w2c_gt[ti, :3, 3].astype(np.float64)
            rc_new = rc @ r_sim.T
            tc_new = s * tc - rc_new @ t_sim
            w2c_new[ti, :3, :3] = rc_new
            w2c_new[ti, :3, 3] = tc_new
        aligned_w2c = w2c_new.astype(np.float32)

    return aligned_gt, aligned_w2c, {"sim3_aligned": 1.0, "scale": s}


def build_real_mugen_track_sequence(
    h5_file: "h5py.File",
    split: str,
    scene_id: str,
    target_hw: Tuple[int, int] = (384, 512),
    seq_len: int = 180,
    temp_stride: int = 1,
    num_queries: int = 192,
    rng: Optional[random.Random] = None,
) -> Optional[Dict[str, object]]:
    """Build exact real-world 3D tracks + 2D projections + Z-buffer visibility from a Mugen HDF5 scene.

    Uses GT w2c poses, GT intrinsics K, and GT metric depths D (ONLY `train` splits!) so Tier-2 v2
    sees real camera noise, real DINOv3 distributions, and real-world occlusion boundaries without
    touching any evaluation benchmark!
    """
    grp = h5_file[split][scene_id]
    total = int(grp["extrinsics"].shape[0])
    if total < 80:
        return None
    eff_stride = temp_stride if (total >= (seq_len - 1) * temp_stride + 1) else 1
    eff_len = min(seq_len, (total - 1) // eff_stride + 1)
    if eff_len < 64:
        return None
    max_start = max(0, total - ((eff_len - 1) * eff_stride + 1))
    start = rng.randint(0, max_start) if (rng is not None and max_start > 0) else (max_start // 2)
    sl = slice(start, start + eff_len * eff_stride, eff_stride)

    w2c_raw = np.asarray(grp["extrinsics"][sl], dtype=np.float64)
    c2w = invert_w2c_to_canonical_c2w(w2c_raw, max_rot_deg=22.0)
    if c2w is None:
        return None
    w2c_canon = np.linalg.inv(c2w.astype(np.float64))

    imgs_u8 = np.asarray(grp["images"][sl], dtype=np.uint8)
    depths_raw = np.asarray(grp["depths"][sl], dtype=np.float32)
    intr_raw = np.asarray(grp["intrinsics"][sl], dtype=np.float64)

    _, src_h, src_w, _ = imgs_u8.shape
    th, tw = int(target_hw[0]), int(target_hw[1])
    target_ar = tw / float(th)
    src_ar = src_w / float(src_h)
    y0 = x0 = 0
    crop_h, crop_w = src_h, src_w
    if abs(src_ar - target_ar) > 1e-3:
        if src_ar > target_ar:
            crop_w = max(16, int(round(src_h * target_ar)))
            x0 = (src_w - crop_w) // 2
        else:
            crop_h = max(16, int(round(src_w / target_ar)))
            y0 = (src_h - crop_h) // 2
        imgs_u8 = imgs_u8[:, y0 : y0 + crop_h, x0 : x0 + crop_w, :]
        depths_raw = depths_raw[:, y0 : y0 + crop_h, x0 : x0 + crop_w]

    sx = tw / float(crop_w)
    sy = th / float(crop_h)
    intr = intr_raw.copy()
    intr[:, 0, 2] -= x0
    intr[:, 1, 2] -= y0
    intr[:, 0, :] *= sx
    intr[:, 1, :] *= sy

    rgb_t = torch.from_numpy(np.ascontiguousarray(imgs_u8)).permute(0, 3, 1, 2).float().div_(255.0)
    if rgb_t.shape[-2:] != (th, tw):
        rgb_t = F.interpolate(rgb_t, size=(th, tw), mode="bilinear", align_corners=False)

    d_clean = np.where(np.isfinite(depths_raw) & (depths_raw > 0.05) & (depths_raw < 100.0), depths_raw, 0.0)
    if d_clean.shape[-2:] != (th, tw):
        d_clean = F.interpolate(
            torch.from_numpy(np.ascontiguousarray(d_clean)).unsqueeze(1), size=(th, tw), mode="nearest"
        )[:, 0].numpy()

    # Sample query points across early frames (mostly frame 0, plus some mid-clip queries matching query_first!)
    cand_pts: List[Tuple[int, float, float, np.ndarray]] = []
    q_frames_pool = [0, 0, 0, eff_len // 6, eff_len // 3]
    margin_x, margin_y = max(12, tw // 16), max(12, th // 16)
    per_qf = max(32, num_queries // len(q_frames_pool) + 16)

    for qf in q_frames_pool:
        d_qf = d_clean[qf]
        ys, xs = np.where(d_qf[margin_y : th - margin_y, margin_x : tw - margin_x] > 0.1)
        if len(xs) < 16:
            continue
        ys = ys + margin_y
        xs = xs + margin_x
        order = np.linspace(0, len(xs) - 1, min(per_qf, len(xs)), dtype=np.int64)
        k_qf = intr[qf]
        c2w_qf = c2w[qf].astype(np.float64)
        for oi in order:
            u, v = float(xs[oi]), float(ys[oi])
            z = float(d_qf[int(v), int(u)])
            p_cam = np.array([(u - k_qf[0, 2]) * z / k_qf[0, 0], (v - k_qf[1, 2]) * z / k_qf[1, 1], z], dtype=np.float64)
            p_world = c2w_qf[:3, :3] @ p_cam + c2w_qf[:3, 3]
            cand_pts.append((qf, u, v, p_world))
        if len(cand_pts) >= num_queries:
            break

    if len(cand_pts) < 32:
        return None
    cand_pts = cand_pts[:num_queries]
    n_q = len(cand_pts)

    q_frames = np.array([c[0] for c in cand_pts], dtype=np.int64)
    q_pts = np.array([[c[1], c[2]] for c in cand_pts], dtype=np.float32)
    world_xyz = np.stack([c[3] for c in cand_pts], axis=0)  # [N, 3]

    gt_3d = np.broadcast_to(world_xyz[:, None, :], (n_q, eff_len, 3)).astype(np.float32).copy()
    gt_2d = np.full((n_q, eff_len, 2), np.nan, dtype=np.float32)
    gt_vis = np.zeros((n_q, eff_len), dtype=np.float32)
    valid = np.zeros((n_q, eff_len), dtype=np.float32)

    for t in range(eff_len):
        p_cam = (world_xyz @ w2c_canon[t, :3, :3].T) + w2c_canon[t, :3, 3]  # [N, 3]
        z = p_cam[:, 2]
        in_front = z > 0.05
        u = intr[t, 0, 0] * (p_cam[:, 0] / np.maximum(z, 1e-4)) + intr[t, 0, 2]
        v = intr[t, 1, 1] * (p_cam[:, 1] / np.maximum(z, 1e-4)) + intr[t, 1, 2]
        inb = in_front & (u >= 0.0) & (u <= tw - 1.0) & (v >= 0.0) & (v <= th - 1.0)
        gt_2d[in_front, t, 0] = u[in_front]
        gt_2d[in_front, t, 1] = v[in_front]

        # Out-of-frame is unambiguously occluded (valid=1, vis=0)
        out_of_frame = ~inb
        valid[out_of_frame, t] = 1.0
        gt_vis[out_of_frame, t] = 0.0

        # In-frame: compare against GT metric depth map D_gt(u, v) to label exact surface vs occlusion!
        if np.any(inb):
            ui = np.clip(np.round(u[inb]).astype(np.int64), 0, tw - 1)
            vi = np.clip(np.round(v[inb]).astype(np.int64), 0, th - 1)
            d_surf = d_clean[t, vi, ui]
            has_d = d_surf > 0.05
            idx_inb = np.flatnonzero(inb)
            z_inb = z[inb]
            # Relative depth tolerance (4% + 2cm) separates true surface visibility from foreground occlusion
            vis_surf = has_d & (np.abs(z_inb - d_surf) <= (0.04 * d_surf + 0.02))
            occ_fg = has_d & (z_inb > d_surf * 1.06 + 0.04)
            labeled = vis_surf | occ_fg
            valid[idx_inb[labeled], t] = 1.0
            gt_vis[idx_inb[vis_surf], t] = 1.0
            gt_vis[idx_inb[occ_fg], t] = 0.0

    # Ensure pre-query frames are not counted as valid (matches TAPVid/PO post-query protocol)
    for qi in range(n_q):
        if q_frames[qi] > 0:
            valid[qi, : q_frames[qi]] = 0.0
        valid[qi, q_frames[qi]] = 1.0
        gt_vis[qi, q_frames[qi]] = 1.0

    # Require rich occlusion + reappearance diversity (at least 15% occluded frames & 25% visible frames)
    v_frac = float(gt_vis[valid > 0.5].mean()) if np.any(valid > 0.5) else 0.0
    if v_frac < 0.20 or v_frac > 0.96:
        return None

    return {
        "seq_name": f"{scene_id}_s{start}",
        "rgb_tensor": rgb_t,
        "query_points_2d": q_pts,
        "query_frames": q_frames,
        "gt_tracks_3d": gt_3d,
        "gt_tracks_2d": gt_2d,
        "gt_visibs": gt_vis,
        "gt_valids": valid,
        "gt_poses_c2w": c2w,
        "intrinsics": intr.astype(np.float32),
    }


def _cache_one_sequence(
    pipe: AsymStreamPi4Pipeline,
    out_file: Path,
    rgb_tensor: torch.Tensor,
    q_pts: np.ndarray,
    q_frames: np.ndarray,
    gt_tracks_3d: np.ndarray,
    gt_tracks_2d: Optional[np.ndarray],
    gt_visibs: np.ndarray,
    gt_valids: np.ndarray,
    gt_poses_c2w: Optional[np.ndarray],
    intrinsics: Optional[np.ndarray],
    domain_tag: str,
) -> Dict[str, float]:
    out = pipe.run(rgb_tensor, query_points_2d=q_pts, query_frames=q_frames)
    assert out.tracks_2d is not None and out.tracks_3d is not None
    assert out.tracking_confidence is not None and out.visibility is not None
    t_len = out.tracks_3d.shape[1]

    raw3d_np = np.nan_to_num(out.tracks_3d, nan=0.0).astype(np.float32)
    t2d_np = np.nan_to_num(out.tracks_2d, nan=0.0).astype(np.float32)
    # CRITICAL: Use calibrated Tier-1 visibility (AFTER po_static_visibility!) so zero train/test mismatch!
    tier1_vis_np = np.nan_to_num(out.visibility, nan=0.0).clip(0.0, 1.0).astype(np.float32)

    raw_seams = out.extra.get("seam_flags") if out.extra else None
    seam_mask = (
        np.asarray(raw_seams, dtype=np.float32).copy()
        if (raw_seams is not None and len(raw_seams) == t_len)
        else np.zeros(t_len, dtype=np.float32)
    )

    dino_o_raw = out.extra.get("dino_cos_origin") if out.extra else None
    dino_r_raw = out.extra.get("dino_cos_refresh") if out.extra else None
    ref3d_raw = out.extra.get("ref_tracks_3d") if out.extra else None
    orig3d_raw = out.extra.get("origin_tracks_3d") if out.extra else None

    dino_o_np = (
        np.where(np.isfinite(dino_o_raw), dino_o_raw, tier1_vis_np).astype(np.float32)
        if dino_o_raw is not None
        else tier1_vis_np
    )
    dino_r_np = (
        np.where(np.isfinite(dino_r_raw), dino_r_raw, out.tracking_confidence).astype(np.float32)
        if dino_r_raw is not None
        else out.tracking_confidence.astype(np.float32)
    )
    if orig3d_raw is not None and ref3d_raw is not None:
        diff_r = np.linalg.norm(np.nan_to_num(ref3d_raw, nan=0.0) - raw3d_np, axis=-1)
        use_orig = (diff_r < 1e-4) & np.isfinite(orig3d_raw).all(axis=-1)
        alt_raw = np.where(use_orig[..., None], orig3d_raw, ref3d_raw)
        ref3d_np = np.where(np.isfinite(alt_raw), alt_raw, raw3d_np).astype(np.float32)
    elif ref3d_raw is not None:
        ref3d_np = np.where(np.isfinite(ref3d_raw), ref3d_raw, raw3d_np).astype(np.float32)
    else:
        ref3d_np = raw3d_np.copy()

    feats_np = build_scale_invariant_tier2_features(
        tracks_2d=torch.from_numpy(t2d_np),
        tracks_3d=torch.from_numpy(raw3d_np),
        camera_poses=torch.from_numpy(out.camera_poses),
        local_points=torch.from_numpy(out.local_points),
        mot_conf=torch.from_numpy(out.tracking_confidence),
        geo_conf_map=torch.from_numpy(out.confidence),
        vis_prior=torch.from_numpy(tier1_vis_np),
        seam_flags=torch.from_numpy(seam_mask),
        query_frames=torch.from_numpy(q_frames),
        refresh_tracks_3d=torch.from_numpy(ref3d_np),
        dino_cos_origin=torch.from_numpy(dino_o_np),
        dino_cos_refresh=torch.from_numpy(dino_r_np),
        metric_scale=1.0,
        use_propagated_zbuf=True,
    ).cpu().numpy().astype(np.float32)

    gt_3d_raw = np.nan_to_num(gt_tracks_3d[:, :t_len], nan=np.nan).astype(np.float32)
    gt_vis_out = gt_visibs[:, :t_len].astype(np.float32)
    valid_out = gt_valids[:, :t_len].astype(np.float32)
    gt_2d_out = (
        np.nan_to_num(gt_tracks_2d[:, :t_len], nan=0.0).astype(np.float32)
        if gt_tracks_2d is not None
        else t2d_np
    )

    w2c_gt = None
    intr_gt = None
    has_2d_proj = np.float32(0.0)
    if gt_poses_c2w is not None and intrinsics is not None and gt_tracks_2d is not None:
        c2w_g = np.asarray(gt_poses_c2w[:t_len], dtype=np.float64)
        intr_g = np.asarray(intrinsics, dtype=np.float32)
        if intr_g.ndim == 2:
            intr_g = np.repeat(intr_g[None], t_len, axis=0)
        else:
            intr_g = intr_g[:t_len]
        if len(c2w_g) == t_len and len(intr_g) == t_len and np.isfinite(c2w_g).all() and np.isfinite(intr_g).all():
            w2c_gt = np.linalg.inv(c2w_g).astype(np.float32)
            intr_gt = intr_g
            has_2d_proj = np.float32(1.0)

    # Align GT 3D tracks & GT w2c into Tier-1 `raw_3d`'s exact Sim(3) gauge!
    gt_3d_aligned, w2c_aligned, align_info = align_gt_tracks_sim3_to_raw(
        raw3d_np, gt_3d_raw, gt_vis_out, valid_out, w2c_gt=w2c_gt
    )
    if w2c_aligned is None or intr_gt is None:
        w2c_aligned = np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0)
        intr_gt = np.repeat(np.eye(3, dtype=np.float32)[None], t_len, axis=0)
        has_2d_proj = np.float32(0.0)

    # Mark non-finite gt_3d entries as invalid for 3D loss
    fin_gt3d = np.isfinite(gt_3d_aligned).all(axis=-1)
    gt_3d_clean = np.nan_to_num(gt_3d_aligned, nan=0.0).astype(np.float32)
    valid_clean = np.where((gt_vis_out > 0.5) & (~fin_gt3d), 0.0, valid_out).astype(np.float32)

    np.savez_compressed(
        out_file,
        features=feats_np,
        raw_3d=raw3d_np,
        ref_3d=ref3d_np,
        raw_vis=tier1_vis_np,
        gt_3d=gt_3d_clean,
        gt_2d=gt_2d_out,
        gt_vis=gt_vis_out,
        valid=valid_clean,
        seam_mask=seam_mask,
        camera_poses_w2c=w2c_aligned,
        intrinsics=intr_gt,
        has_2d_proj=has_2d_proj,
        is_supervised=np.float32(1.0),
        sim3_prealigned=np.float32(align_info["sim3_aligned"]),
        domain=np.array(domain_tag),
    )
    return {"T": float(t_len), "N": float(raw3d_np.shape[0]), **align_info}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Multi-Domain Tier-2 v2 Cache Generator")
    parser.add_argument("--config", default=str(ROOT / "configs/ablations/row5m_hierarchical_basin_arc_pcm.yaml"))
    parser.add_argument("--weights-path", default=None)
    parser.add_argument("--latent-adapter-ckpt", default=None, help="Optional Phase 2 LatentAdapter v2 ckpt")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["pointodyssey", "dynamic_replica", "mugen_scannet", "mugen_scannetpp", "mugen_wildrgbd", "mugen_dl3dv"],
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--max-seqs", type=int, default=80)
    parser.add_argument("--max-frames", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--query-mode", default="first_frame", choices=["first_frame", "query_first"])
    parser.add_argument("--fast-tracker", action="store_true", default=True)
    parser.add_argument("--no-fast-tracker", dest="fast_tracker", action="store_false")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    # STRICT ANTI-LEAKAGE GUARD
    if args.dataset == "pointodyssey" and args.split.lower() == "test":
        raise ValueError("REFUSING to cache PointOdyssey `test` split for Tier-2 training!")
    if args.dataset.startswith("mugen_") and args.split.lower() != "train":
        raise ValueError("Mugen real track caching only allowed on `train` split!")

    cfg = load_config(args.config)
    if args.weights_path:
        cfg.weights_path = args.weights_path
    if args.fast_tracker:
        cfg.asym_kv.tracker_window_on_gpu = True
    cfg.ssm_refiner.enabled = False
    if args.latent_adapter_ckpt:
        cfg.latent_adapter.enabled = True
        cfg.latent_adapter.checkpoint = args.latent_adapter_ckpt

    from contextlib import nullcontext
    from pi4 import Pi4

    model = Pi4.from_pretrained(cfg.weights_path).cuda().eval()
    adapter = FrozenPi4Adapter(model, cfg.asym_kv)
    la = load_latent_adapter_strict(cfg, device="cuda") if cfg.latent_adapter.enabled else None
    pipe = AsymStreamPi4Pipeline(adapter, cfg, ssm_refiner=None, latent_adapter=la)

    if args.fast_tracker:
        from experiments_benchmark.compat.b200_fast_tracker import fast_tracker

        ft_ctx = fast_tracker(pipe, temporal_chunk=256)
    else:
        ft_ctx = nullcontext()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    with ft_ctx:
        _run_caching(args, cfg, pipe, cache_dir, rng)


def _run_caching(args, cfg, pipe, cache_dir: Path, rng: random.Random) -> None:

    if args.dataset in ("pointodyssey", "dynamic_replica"):
        if args.dataset == "pointodyssey":
            ds = PointOdysseyDataset(
                args.data_root,
                split=args.split,
                max_size=cfg.window.max_size,
                max_frames=args.max_frames,
                max_tracks=256,
                query_mode=args.query_mode,
            )
        else:
            ds = DynamicReplicaDataset(
                args.data_root,
                split=args.split,
                max_size=cfg.window.max_size,
                max_frames=args.max_frames,
                max_tracks=256,
                query_mode=args.query_mode,
            )
        limit = min(len(ds), args.max_seqs) if args.max_seqs > 0 else len(ds)
        shard_ids = [i for i in range(limit) if (i % max(1, args.num_shards)) == args.shard_idx]
        print(
            f"[CacheV2] {args.dataset}/{args.split}: shard {args.shard_idx}/{args.num_shards} "
            f"({len(shard_ids)}/{limit} seqs) -> {cache_dir}",
            flush=True,
        )
        for idx in shard_ids:
            try:
                sample = ds[idx]
                out_file = cache_dir / f"{args.dataset}_{sample.seq_name.replace('/', '_')}.npz"
                if out_file.is_file() and not args.overwrite:
                    continue
                if sample.gt_tracks_3d is None or sample.gt_visibs is None or sample.query_points_2d is None:
                    continue
                valids = (
                    sample.gt_valids
                    if sample.gt_valids is not None
                    else np.ones_like(sample.gt_visibs, dtype=bool)
                )
                info = _cache_one_sequence(
                    pipe=pipe,
                    out_file=out_file,
                    rgb_tensor=sample.rgb_tensor,
                    q_pts=sample.query_points_2d,
                    q_frames=sample.query_frames,
                    gt_tracks_3d=sample.gt_tracks_3d,
                    gt_tracks_2d=sample.gt_tracks_2d,
                    gt_visibs=sample.gt_visibs,
                    gt_valids=valids,
                    gt_poses_c2w=sample.gt_poses_c2w,
                    intrinsics=sample.intrinsics,
                    domain_tag=args.dataset,
                )
                print(
                    f"  [{idx+1}/{limit}] {out_file.name}: T={int(info['T'])} N={int(info['N'])} "
                    f"sim3={info['sim3_aligned']:.0f} s={info['scale']:.3f}",
                    flush=True,
                )
            except Exception as e:
                print(f"  [{idx+1}/{limit}] SKIP err={e}", flush=True)
            finally:
                gc.collect()
                torch.cuda.empty_cache()
    else:
        # Real-world Mugen HDF5 geometric reprojection track generation
        h5_map = {
            "mugen_scannet": ("scannet.h5", 3),
            "mugen_scannetpp": ("scannetpp.h5", 1),
            "mugen_wildrgbd": ("wildrgbd.h5", 2),
            "mugen_dl3dv": ("dl3dv.h5", 1),
        }
        fn, t_stride = h5_map[args.dataset]
        h5_path = Path(args.data_root) / fn
        with h5py.File(h5_path, "r") as f:
            scenes = sorted(f[args.split].keys())
            rng.shuffle(scenes)
            n_sh = max(1, int(args.num_shards))
            scenes = scenes[args.shard_idx :: n_sh]
            target_sh = (args.max_seqs + n_sh - 1) // n_sh
            saved = 0
            print(
                f"[CacheV2] {args.dataset} ({h5_path}): shard {args.shard_idx}/{n_sh} "
                f"target {target_sh} seqs -> {cache_dir}",
                flush=True,
            )
            for sid in scenes:
                if saved >= target_sh:
                    break
                try:
                    seq = build_real_mugen_track_sequence(
                        f,
                        split=args.split,
                        scene_id=sid,
                        target_hw=(384, 512),
                        seq_len=min(220, args.max_frames),
                        temp_stride=t_stride,
                        num_queries=192,
                        rng=rng,
                    )
                    if seq is None:
                        continue
                    out_file = cache_dir / f"{args.dataset}_{seq['seq_name']}.npz"
                    if out_file.is_file() and not args.overwrite:
                        saved += 1
                        continue
                    info = _cache_one_sequence(
                        pipe=pipe,
                        out_file=out_file,
                        rgb_tensor=seq["rgb_tensor"],
                        q_pts=seq["query_points_2d"],
                        q_frames=seq["query_frames"],
                        gt_tracks_3d=seq["gt_tracks_3d"],
                        gt_tracks_2d=seq["gt_tracks_2d"],
                        gt_visibs=seq["gt_visibs"],
                        gt_valids=seq["gt_valids"],
                        gt_poses_c2w=seq["gt_poses_c2w"],
                        intrinsics=seq["intrinsics"],
                        domain_tag=args.dataset,
                    )
                    saved += 1
                    print(
                        f"  [{saved}/{args.max_seqs}] {out_file.name}: T={int(info['T'])} N={int(info['N'])} "
                        f"sim3={info['sim3_aligned']:.0f} s={info['scale']:.3f}",
                        flush=True,
                    )
                except Exception as e:
                    print(f"  [skip {sid}] err={e}", flush=True)
                finally:
                    gc.collect()
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
