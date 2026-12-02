"""Sequence-wide shared pinhole estimation and ray-consistent 3D track stabilization."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def estimate_shared_sequence_pinhole(
    local_points: np.ndarray,
    dynamic_mask: Optional[np.ndarray] = None,
    confidence: Optional[np.ndarray] = None,
    tau_motion: float = 0.35,
    max_frames: int = 32,
) -> Tuple[float, float, float, float]:
    """Estimate a single temporally stable (fx, fy, cx, cy) across a [T, H, W, 3] sequence."""
    pts_all = np.asarray(local_points, dtype=np.float64)
    t_len, h, w = pts_all.shape[:3]
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    f_def = float(max(h, w))
    f_lo, f_hi = 0.25 * f_def, 4.0 * f_def
    if t_len == 0 or h < 4 or w < 4:
        return f_def, f_def, cx, cy

    f_ids = (
        np.arange(t_len, dtype=np.int64)
        if t_len <= max_frames
        else np.linspace(0, t_len - 1, max_frames, dtype=np.int64)
    )
    step = max(1, min(h, w) // 24)
    ys = np.arange(0, h, step, dtype=np.float64)
    xs = np.arange(0, w, step, dtype=np.float64)
    uu, vv = np.meshgrid(xs, ys)

    fx_vals = []
    fy_vals = []
    for f in f_ids:
        pts = pts_all[int(f), ::step, ::step]
        z = pts[..., 2]
        mask = np.isfinite(pts).all(axis=-1) & (z > 0.1)
        if dynamic_mask is not None and len(dynamic_mask) > int(f):
            dyn = np.asarray(dynamic_mask[int(f), ::step, ::step], dtype=np.float64)
            stat = mask & (dyn < tau_motion)
            if int(stat.sum()) >= 32:
                mask = stat
        if confidence is not None and len(confidence) > int(f):
            conf = np.asarray(confidence[int(f), ::step, ::step], dtype=np.float64)
            hi = mask & (conf > 0.2)
            if int(hi.sum()) >= 32:
                mask = hi

        mx = mask & (np.abs(pts[..., 0] / np.maximum(z, 1e-6)) > 0.05) & (np.abs(uu - cx) > 2.0)
        if int(mx.sum()) >= 16:
            cand = (uu[mx] - cx) / (pts[mx, 0] / z[mx])
            cand = cand[np.isfinite(cand) & (cand > f_lo) & (cand < f_hi)]
            if len(cand) >= 16:
                fx_vals.append(float(np.median(cand)))

        my = mask & (np.abs(pts[..., 1] / np.maximum(z, 1e-6)) > 0.05) & (np.abs(vv - cy) > 2.0)
        if int(my.sum()) >= 16:
            cand = (vv[my] - cy) / (pts[my, 1] / z[my])
            cand = cand[np.isfinite(cand) & (cand > f_lo) & (cand < f_hi)]
            if len(cand) >= 16:
                fy_vals.append(float(np.median(cand)))

    fx = float(np.median(fx_vals)) if fx_vals else f_def
    fy = float(np.median(fy_vals)) if fy_vals else fx
    return fx, fy, cx, cy


def stabilize_tracks_shared_focal(
    tracks_2d: np.ndarray,
    tracks_3d: np.ndarray,
    camera_poses: np.ndarray,
    local_points: np.ndarray,
    dynamic_mask: Optional[np.ndarray] = None,
    confidence: Optional[np.ndarray] = None,
    query_frames: Optional[np.ndarray] = None,
    target_intrinsics: Optional[Tuple[float, float, float, float]] = None,
    tau_motion: float = 0.35,
    min_ray_cos: float = 0.70,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Re-lift 3D tracks onto consistent camera rays while preserving camera-center radial distance.

    When `target_intrinsics` is None, estimates a single sequence-wide shared pinhole directly from
    predicted static `local_points` (pure RGB, zero GT), eliminating inter-chunk focal breathing.
    When `target_intrinsics` is supplied, aligns rays to the specified calibrated pinhole.
    """
    out_3d = np.asarray(tracks_3d, dtype=np.float32).copy()
    t2d = np.asarray(tracks_2d, dtype=np.float64)
    poses = np.asarray(camera_poses, dtype=np.float64)
    n_q, t_len = out_3d.shape[:2]
    h, w = local_points.shape[1:3]

    if target_intrinsics is not None:
        fx, fy, cx, cy = [float(v) for v in target_intrinsics]
    else:
        fx, fy, cx, cy = estimate_shared_sequence_pinhole(
            local_points, dynamic_mask=dynamic_mask, confidence=confidence, tau_motion=tau_motion
        )

    qf = (
        np.asarray(query_frames, dtype=np.int64)
        if query_frames is not None and len(query_frames) == n_q
        else np.zeros(n_q, dtype=np.int64)
    )
    angles_deg = []
    corrected = 0
    for t in range(t_len):
        pose_t = poses[t]
        if not np.isfinite(pose_t).all():
            continue
        try:
            w2c = np.linalg.inv(pose_t)
        except np.linalg.LinAlgError:
            continue

        pts_w = out_3d[:, t].astype(np.float64)
        uv_t = t2d[:, t]
        active = (
            (t >= qf)
            & np.isfinite(pts_w).all(axis=-1)
            & np.isfinite(uv_t).all(axis=-1)
            & (uv_t[:, 0] >= -0.1 * w)
            & (uv_t[:, 0] <= 1.1 * w)
            & (uv_t[:, 1] >= -0.1 * h)
            & (uv_t[:, 1] <= 1.1 * h)
        )
        idx = np.flatnonzero(active)
        if len(idx) == 0:
            continue

        p_cam = (pts_w[idx] @ w2c[:3, :3].T) + w2c[:3, 3]
        radii = np.linalg.norm(p_cam, axis=-1)
        valid_c = np.isfinite(p_cam).all(axis=-1) & (p_cam[:, 2] > 0.05) & (radii > 0.05)
        if not np.any(valid_c):
            continue

        idx_v = idx[valid_c]
        p_cam_v = p_cam[valid_c]
        rad_v = radii[valid_c]
        uv_v = uv_t[idx_v]

        ray_new = np.stack([(uv_v[:, 0] - cx) / fx, (uv_v[:, 1] - cy) / fy, np.ones(len(idx_v))], axis=-1)
        ray_new /= np.maximum(np.linalg.norm(ray_new, axis=-1, keepdims=True), 1e-8)
        ray_old = p_cam_v / rad_v[:, None]
        cos_ang = np.clip(np.sum(ray_new * ray_old, axis=-1), -1.0, 1.0)
        keep = cos_ang >= float(min_ray_cos)
        if not np.any(keep):
            continue

        idx_k = idx_v[keep]
        p_cam_new = ray_new[keep] * rad_v[keep, None]
        p_world_new = (p_cam_new @ pose_t[:3, :3].T) + pose_t[:3, 3]
        out_3d[idx_k, t] = p_world_new.astype(np.float32)
        corrected += int(len(idx_k))
        angles_deg.extend(np.rad2deg(np.arccos(cos_ang[keep])).tolist())

    med_ang = float(np.median(angles_deg)) if angles_deg else 0.0
    return out_3d, {
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "corrected_points": float(corrected),
        "median_angle_deg": med_ang,
    }
