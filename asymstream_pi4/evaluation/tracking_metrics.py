"""Official-protocol 3D & long-term point tracking metrics (TAPVid-3D, PointOdyssey, Post-Occlusion)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def _align_tracks_3d(
    pred: np.ndarray,  # [N, T, 3]
    gt: np.ndarray,  # [N, T, 3]
    vis: np.ndarray,  # [N, T] bool
    query_frames: Optional[np.ndarray] = None,
    mode: str = "median",
) -> np.ndarray:
    """Align predicted 3D coordinates to GT following TAPVid-3D metrics.py scaling modes."""
    pred = np.asarray(pred, dtype=np.float64).copy()
    gt = np.asarray(gt, dtype=np.float64)
    vis = np.asarray(vis, dtype=bool)
    valid = vis & np.isfinite(pred).all(axis=-1) & np.isfinite(gt).all(axis=-1)

    if mode == "unaligned":
        return pred
    if not np.any(valid):
        return pred

    pred_norms = np.linalg.norm(pred, axis=-1)
    gt_norms = np.linalg.norm(gt, axis=-1)

    if mode == "median":
        p_med = np.median(pred_norms[valid])
        g_med = np.median(gt_norms[valid])
        scale = g_med / max(float(p_med), 1e-8)
        return pred * scale

    if mode == "mean":
        p_mean = np.mean(pred_norms[valid])
        g_mean = np.mean(gt_norms[valid])
        scale = g_mean / max(float(p_mean), 1e-8)
        return pred * scale

    if mode == "per_trajectory":
        for i in range(pred.shape[0]):
            qf = int(query_frames[i]) if query_frames is not None else int(np.argmax(valid[i]))
            if valid[i, qf] and pred_norms[i, qf] > 1e-8:
                scale = gt_norms[i, qf] / pred_norms[i, qf]
            elif np.any(valid[i]):
                scale = np.median(gt_norms[i, valid[i]]) / max(
                    float(np.median(pred_norms[i, valid[i]])), 1e-8
                )
            else:
                scale = 1.0
            pred[i] *= scale
        return pred

    if mode == "local_neighborhood":
        # Scale each point trajectory using local spatial neighborhood median on query frame
        for i in range(pred.shape[0]):
            qf = int(query_frames[i]) if query_frames is not None else int(np.argmax(valid[i]))
            if not valid[i, qf]:
                continue
            dists = np.linalg.norm(pred[:, qf] - pred[i, qf], axis=-1)
            nbrs = valid[:, qf] & (dists < 0.25 * max(float(pred_norms[i, qf]), 1e-3))
            if np.any(nbrs):
                scale = np.median(gt_norms[nbrs, qf]) / max(
                    float(np.median(pred_norms[nbrs, qf])), 1e-8
                )
                pred[i] *= scale
        return pred

    raise ValueError(f"Unsupported TAPVid-3D scaling alignment mode: {mode}")


def _to_camera_frame(tracks_world: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    w2c = np.linalg.inv(np.asarray(c2w, dtype=np.float64))
    return np.einsum("tij,ntj->nti", w2c[:, :3, :3], tracks_world) + w2c[None, :, :3, 3]


def _to_world_frame(tracks_cam: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    c2w = np.asarray(c2w, dtype=np.float64)
    return np.einsum("tij,ntj->nti", c2w[:, :3, :3], tracks_cam) + c2w[None, :, :3, 3]


def world_to_camera_tracks(tracks_world: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """Transform [N, T, 3] 3D tracks from canonical world space into per-frame camera coordinates."""
    return _to_camera_frame(np.asarray(tracks_world, dtype=np.float64), c2w)


def camera_to_world_tracks(tracks_cam: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """Transform [N, T, 3] 3D tracks from per-frame camera coordinates into canonical world space."""
    return _to_world_frame(np.asarray(tracks_cam, dtype=np.float64), c2w)


def compute_tapvid3d_metrics(
    pred_tracks_3d: np.ndarray,
    pred_vis: np.ndarray,
    gt_tracks_3d: np.ndarray,
    gt_vis: np.ndarray,
    query_frames: Optional[np.ndarray] = None,
    alignment: str = "median",
    eval_mask: Optional[np.ndarray] = None,
    align_mask: Optional[np.ndarray] = None,
    thresholds: Sequence[float] = (0.05, 0.1, 0.2, 0.4, 0.8),
    depth_adaptive: bool = True,
    vis_threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute TAPVid-3D AJ_3D, APD_3D, and Occlusion Accuracy (OA).

    Args:
        pred_tracks_3d: [N, T, 3] predicted 3D tracks.
        pred_vis: [N, T] predicted visibility probabilities in [0, 1] or bool.
        gt_tracks_3d: [N, T, 3] ground-truth 3D tracks.
        gt_vis: [N, T] ground-truth visibility bool.
        eval_mask: Optional [N, T] bool mask restricting evaluation (e.g. post-query or post-occlusion).
        align_mask: Optional [N, T] bool mask used to compute global scale alignment (defaults to eval_mask).
        thresholds: 3D distance thresholds (scaled by gt depth when `depth_adaptive=True`).
    """
    pred_3d = np.asarray(pred_tracks_3d, dtype=np.float64)
    gt_3d = np.asarray(gt_tracks_3d, dtype=np.float64)
    gt_v = np.asarray(gt_vis, dtype=bool)
    pred_v = np.asarray(pred_vis) >= vis_threshold

    if eval_mask is None:
        eval_mask = np.isfinite(gt_3d).all(axis=-1)
        if query_frames is not None:
            t_idx = np.arange(gt_3d.shape[1])[None, :]
            eval_mask = eval_mask & (t_idx >= query_frames[:, None])
    else:
        eval_mask = np.asarray(eval_mask, dtype=bool) & np.isfinite(gt_3d).all(axis=-1)

    if not np.any(eval_mask):
        return {"aj_3d": float("nan"), "apd_3d": float("nan"), "oa": float("nan")}

    scale_mask = (
        (np.asarray(align_mask, dtype=bool) & np.isfinite(gt_3d).all(axis=-1))
        if align_mask is not None
        else eval_mask
    )
    aligned = _align_tracks_3d(
        pred_3d, gt_3d, gt_v & scale_mask, query_frames=query_frames, mode=alignment
    )

    # Occlusion Accuracy over all evaluated points
    oa = float(np.mean((pred_v == gt_v)[eval_mask]))

    vis_eval = eval_mask & gt_v
    if not np.any(vis_eval):
        return {"aj_3d": 0.0, "apd_3d": 0.0, "oa": oa}

    pred_finite = np.isfinite(aligned).all(axis=-1)
    l2_err = np.where(
        pred_finite,
        np.linalg.norm(aligned - gt_3d, axis=-1),
        np.inf,
    )
    gt_depth_scale = np.maximum(np.linalg.norm(gt_3d, axis=-1), 1e-3) if depth_adaptive else 1.0

    apd_per_thresh = []
    aj_per_thresh = []
    for tau in thresholds:
        tol = tau * gt_depth_scale
        within = (l2_err <= tol) & pred_finite
        # APD: fraction of GT-visible points within 3D threshold
        apd_per_thresh.append(float(np.mean(within[vis_eval])))

        # AJ_3D: TP / (TP + FP + FN) accounting for both positional accuracy & visibility
        tp = float(np.sum(within & pred_v & gt_v & eval_mask))
        fp = float(np.sum((~within | ~gt_v) & pred_v & eval_mask))
        fn = float(np.sum((~pred_v) & gt_v & eval_mask))
        denom = tp + fp + fn
        aj_per_thresh.append(tp / denom if denom > 0 else 0.0)

    return {
        "aj_3d": float(np.mean(aj_per_thresh)),
        "apd_3d": float(np.mean(apd_per_thresh)),
        "oa": oa,
    }


def compute_tapvid3d_official_metrics(
    pred_tracks_3d: np.ndarray,
    pred_vis: np.ndarray,
    gt_tracks_3d: np.ndarray,
    gt_vis: np.ndarray,
    intrinsics: np.ndarray,
    orig_hw: Tuple[int, int],
    scale_xy: Tuple[float, float] = (1.0, 1.0),
    query_frames: Optional[np.ndarray] = None,
    scaling: str = "median",
    metric_eval_resolution: int = 256,
    post_query_only: bool = False,
    vis_threshold: float = 0.5,
    prefix: str = "official_",
) -> Dict[str, float]:
    """Exact DeepMind TAPVid-3D official metric implementation (tapnet/tapvid3d/evaluation/metrics.py).

    Matches official protocol:
      - Isotropic smallest-side intrinsics rescaling to `metric_eval_resolution` (default 256).
      - Depth-adaptive back-projected pixel thresholds: (gt_z / sqrt(fx_eval * fy_eval)) * {1, 2, 4, 8, 16}.
      - Global scale alignment over points visible in BOTH GT and prediction (`~(gt_occ | pred_occ)`).
      - Official Jaccard denominator: TP / (gt_positives + FP), counting out-of-threshold visible
        predictions as both missed GT positives and false positives.
      - Supports both full-sequence (`post_query_only=False`) and causal online (`post_query_only=True`).
    """
    pred_3d = np.asarray(pred_tracks_3d, dtype=np.float64)
    gt_3d = np.asarray(gt_tracks_3d, dtype=np.float64)
    gt_v = np.asarray(gt_vis, dtype=bool)
    pred_v = np.asarray(pred_vis) >= vis_threshold

    eval_mask = np.isfinite(gt_3d).all(axis=-1)
    if post_query_only and query_frames is not None:
        t_idx = np.arange(gt_3d.shape[1])[None, :]
        eval_mask = eval_mask & (t_idx >= np.asarray(query_frames, dtype=np.int64)[:, None])

    if not np.any(eval_mask):
        return {
            f"{prefix}aj_3d": float("nan"),
            f"{prefix}apd_3d": float("nan"),
            f"{prefix}oa": float("nan"),
        }

    # Rescale camera focal lengths from original image resolution to metric_eval_resolution smallest side
    intr = np.asarray(intrinsics, dtype=np.float64)
    if intr.ndim == 3:
        fx_cur, fy_cur = float(intr[0, 0, 0]), float(intr[0, 1, 1])
    elif intr.ndim == 2:
        fx_cur, fy_cur = float(intr[0, 0]), float(intr[1, 1])
    else:
        fx_cur, fy_cur = float(intr.reshape(-1)[0]), float(intr.reshape(-1)[1])

    sx = max(float(scale_xy[0]), 1e-8)
    sy = max(float(scale_xy[1]), 1e-8)
    fx_orig = fx_cur / sx
    fy_orig = fy_cur / sy
    min_side = float(min(int(orig_hw[0]), int(orig_hw[1])))
    res_scale = float(metric_eval_resolution) / max(min_side, 1.0)
    mean_focal = float(np.sqrt(max(fx_orig * res_scale * fy_orig * res_scale, 1e-12)))

    pred_fin = np.isfinite(pred_3d).all(axis=-1)
    pred_safe = np.where(pred_fin[..., None], pred_3d, 0.0)
    pred_norms = np.sqrt(np.maximum(1e-12, np.sum(np.square(pred_safe), axis=-1)))
    gt_norms = np.sqrt(np.maximum(1e-12, np.sum(np.square(np.where(eval_mask[..., None], gt_3d, 0.0)), axis=-1)))

    if scaling == "none" or scaling == "unaligned":
        aligned = pred_3d
    elif scaling == "per_trajectory" and query_frames is not None:
        aligned = pred_3d.copy()
        q_idx = np.clip(np.asarray(query_frames, dtype=np.int64), 0, gt_3d.shape[1] - 1)
        for i in range(gt_3d.shape[0]):
            qf = int(q_idx[i])
            if pred_fin[i, qf] and eval_mask[i, qf]:
                sf = max(float(gt_3d[i, qf, 2]), 1e-12) / max(float(pred_safe[i, qf, 2]), 1e-12)
                aligned[i] = pred_3d[i] * sf
    else:
        both_vis = eval_mask & gt_v & pred_v & pred_fin
        if scaling == "median_on_queries" and query_frames is not None:
            q_idx = np.clip(np.asarray(query_frames, dtype=np.int64), 0, gt_3d.shape[1] - 1)
            rows_n = np.arange(gt_3d.shape[0])
            q_ok = eval_mask[rows_n, q_idx] & pred_fin[rows_n, q_idx]
            if np.any(q_ok):
                sf = float(np.nanmedian(gt_norms[rows_n[q_ok], q_idx[q_ok]])) / max(
                    float(np.nanmedian(pred_norms[rows_n[q_ok], q_idx[q_ok]])), 1e-12
                )
            else:
                sf = 1.0
        elif np.any(both_vis):
            if scaling == "mean":
                sf = float(np.nanmean(gt_norms[both_vis])) / max(float(np.nanmean(pred_norms[both_vis])), 1e-12)
            else:  # default "median"
                sf = float(np.nanmedian(gt_norms[both_vis])) / max(float(np.nanmedian(pred_norms[both_vis])), 1e-12)
        else:
            sf = 1.0
        aligned = pred_3d * sf

    oa = float(np.mean((pred_v == gt_v)[eval_mask]))
    visible = gt_v & eval_mask
    pred_visible = pred_v & eval_mask
    gt_positives = float(np.sum(visible))
    if gt_positives <= 0.0:
        return {f"{prefix}aj_3d": 0.0, f"{prefix}apd_3d": 0.0, f"{prefix}oa": oa}

    sq_dist = np.where(
        pred_fin & eval_mask,
        np.sum(np.square(np.where(pred_fin[..., None], aligned, 0.0) - np.where(eval_mask[..., None], gt_3d, 0.0)), axis=-1),
        np.inf,
    )
    multiplier = np.where(eval_mask, gt_3d[..., 2], 0.0) / mean_focal

    apd_list = []
    aj_list = []
    for px_thresh in (1, 2, 4, 8, 16):
        pt_thresh = float(px_thresh) * multiplier
        within = (sq_dist < np.square(pt_thresh)) & pred_fin & (pt_thresh > 0.0)
        is_correct = within & visible
        apd_list.append(float(np.sum(is_correct)) / gt_positives)

        tp = float(np.sum(is_correct & pred_visible))
        fp = float(np.sum(((~gt_v) | (~within)) & pred_visible))
        denom = gt_positives + fp
        aj_list.append(tp / denom if denom > 0.0 else 0.0)

    return {
        f"{prefix}aj_3d": float(np.mean(aj_list)),
        f"{prefix}apd_3d": float(np.mean(apd_list)),
        f"{prefix}oa": oa,
    }


def compute_pointodyssey_metrics(
    pred_tracks_2d: Optional[np.ndarray],
    pred_tracks_3d: np.ndarray,
    pred_vis: np.ndarray,
    gt_tracks_2d: Optional[np.ndarray],
    gt_tracks_3d: np.ndarray,
    gt_vis: np.ndarray,
    gt_valids: Optional[np.ndarray] = None,
    query_frames: Optional[np.ndarray] = None,
    survival_px_thresh: float = 50.0,
    survival_3d_rel_thresh: float = 0.4,
    alignment: str = "median",
) -> Dict[str, float]:
    """Compute PointOdyssey long-term metrics: AJ_3D, APD_3D, OA, MTE, Survival, delta_avg_2d."""
    valid_mask = np.isfinite(gt_tracks_3d).all(axis=-1)
    if gt_valids is not None:
        valid_mask = valid_mask & np.asarray(gt_valids, dtype=bool)
    if query_frames is not None:
        t_idx = np.arange(gt_tracks_3d.shape[1])[None, :]
        valid_mask = valid_mask & (t_idx >= query_frames[:, None])

    res = compute_tapvid3d_metrics(
        pred_tracks_3d=pred_tracks_3d,
        pred_vis=pred_vis,
        gt_tracks_3d=gt_tracks_3d,
        gt_vis=gt_vis,
        query_frames=query_frames,
        alignment=alignment,
        eval_mask=valid_mask,
    )

    # 3D Survival & 3D MTE
    aligned_3d = _align_tracks_3d(
        pred_tracks_3d, gt_tracks_3d, gt_vis & valid_mask, query_frames=query_frames, mode=alignment
    )
    err_3d = np.linalg.norm(aligned_3d - gt_tracks_3d, axis=-1)
    gt_norm = np.maximum(np.linalg.norm(gt_tracks_3d, axis=-1), 1e-3)
    vis_valid = valid_mask & gt_vis
    fin_3d = vis_valid & np.isfinite(err_3d)
    res["mte_3d"] = float(np.median(err_3d[fin_3d])) if np.any(fin_3d) else float("nan")

    surv_3d_list = []
    for i in range(gt_tracks_3d.shape[0]):
        q_start = int(query_frames[i]) if query_frames is not None else 0
        span = max(1, gt_tracks_3d.shape[1] - q_start)
        fail_mask = vis_valid[i, q_start:] & (
            (~np.isfinite(err_3d[i, q_start:]))
            | (err_3d[i, q_start:] > survival_3d_rel_thresh * gt_norm[i, q_start:])
        )
        if np.any(fail_mask):
            first_fail = int(np.argmax(fail_mask))
            surv_3d_list.append(first_fail / span)
        else:
            surv_3d_list.append(1.0)
    res["survival_3d"] = float(np.mean(surv_3d_list)) if surv_3d_list else 0.0

    # 2D PointOdyssey metrics (MTE, Survival@50px, delta_avg)
    if pred_tracks_2d is not None and gt_tracks_2d is not None:
        p2d = np.asarray(pred_tracks_2d, dtype=np.float64)
        g2d = np.asarray(gt_tracks_2d, dtype=np.float64)
        err_2d = np.linalg.norm(p2d - g2d, axis=-1)
        vis2d = vis_valid & np.isfinite(g2d).all(axis=-1)
        if np.any(vis2d):
            fin_2d = vis2d & np.isfinite(err_2d)
            res["mte_2d"] = float(np.median(err_2d[fin_2d])) if np.any(fin_2d) else float("nan")
            res["delta_avg_2d"] = float(
                np.mean([np.mean(err_2d[vis2d] <= px) for px in (1.0, 2.0, 4.0, 8.0, 16.0)])
            )
            surv_2d_list = []
            for i in range(g2d.shape[0]):
                q_start = int(query_frames[i]) if query_frames is not None else 0
                span = max(1, g2d.shape[1] - q_start)
                fail = vis2d[i, q_start:] & (
                    (~np.isfinite(err_2d[i, q_start:])) | (err_2d[i, q_start:] > survival_px_thresh)
                )
                surv_2d_list.append((int(np.argmax(fail)) / span) if np.any(fail) else 1.0)
            res["survival_2d"] = float(np.mean(surv_2d_list))

    return res


def compute_post_long_occlusion_metrics(
    pred_tracks_3d: np.ndarray,
    pred_vis: np.ndarray,
    gt_tracks_3d: np.ndarray,
    gt_vis: np.ndarray,
    query_frames: Optional[np.ndarray] = None,
    min_occl_frames: int = 64,
    alignment: str = "median",
) -> Dict[str, float]:
    """Diagnostic metric: evaluate ONLY post-reappearance frames after >= min_occl_frames occlusion."""
    n_q, t_len, _ = gt_tracks_3d.shape
    gt_v = np.asarray(gt_vis, dtype=bool)
    reapp_mask = np.zeros((n_q, t_len), dtype=bool)
    num_qualified_tracks = 0

    for i in range(n_q):
        q_start = int(query_frames[i]) if query_frames is not None else 0
        occl_run = 0
        recovered = False
        has_reappeared = False
        for t in range(q_start, t_len):
            if not gt_v[i, t]:
                if not recovered:
                    occl_run += 1
            else:
                if occl_run >= min_occl_frames:
                    recovered = True
                occl_run = 0
                if recovered:
                    reapp_mask[i, t] = True
                    has_reappeared = True
        if has_reappeared:
            num_qualified_tracks += 1

    if not np.any(reapp_mask):
        return {
            "aj_3d_reapp": float("nan"),
            "apd_3d_reapp": float("nan"),
            "oa_reapp": float("nan"),
            "num_long_occl_tracks": 0,
        }

    full_align_mask = np.isfinite(gt_tracks_3d).all(axis=-1)
    if query_frames is not None:
        t_idx = np.arange(t_len)[None, :]
        full_align_mask = full_align_mask & (t_idx >= query_frames[:, None])

    metrics = compute_tapvid3d_metrics(
        pred_tracks_3d=pred_tracks_3d,
        pred_vis=pred_vis,
        gt_tracks_3d=gt_tracks_3d,
        gt_vis=gt_vis,
        query_frames=query_frames,
        alignment=alignment,
        eval_mask=reapp_mask,
        align_mask=full_align_mask,
    )
    return {
        "aj_3d_reapp": metrics["aj_3d"],
        "apd_3d_reapp": metrics["apd_3d"],
        "oa_reapp": metrics["oa"],
        "num_long_occl_tracks": num_qualified_tracks,
    }


def compute_ajrd_metrics(
    pred_tracks_3d: np.ndarray,
    pred_vis: np.ndarray,
    gt_tracks_3d: np.ndarray,
    gt_vis: np.ndarray,
    query_frames: Optional[np.ndarray] = None,
    min_occl_gap: int = 1,
    alignment: str = "median",
) -> Dict[str, float]:
    """TAPNext++-aligned Re-Detection Average Jaccard (AJRD) after any occlusion >= min_occl_gap."""
    base = compute_post_long_occlusion_metrics(
        pred_tracks_3d=pred_tracks_3d,
        pred_vis=pred_vis,
        gt_tracks_3d=gt_tracks_3d,
        gt_vis=gt_vis,
        query_frames=query_frames,
        min_occl_frames=max(1, int(min_occl_gap)),
        alignment=alignment,
    )
    return {
        "ajrd_3d": base["aj_3d_reapp"],
        "apd_rd_3d": base["apd_3d_reapp"],
        "oa_rd": base["oa_reapp"],
        "num_redetect_tracks": base["num_long_occl_tracks"],
    }
