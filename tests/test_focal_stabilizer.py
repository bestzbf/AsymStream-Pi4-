"""Unit tests for shared-sequence focal estimation and ray-consistent 3D track stabilization."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from asymstream_pi4.config import load_config
from asymstream_pi4.geometry.focal_stabilizer import (
    estimate_shared_sequence_pinhole,
    stabilize_tracks_shared_focal,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_pinhole_pointmaps(t_len: int, h: int, w: int, focals: list[float]) -> np.ndarray:
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    ys, xs = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    out = np.zeros((t_len, h, w, 3), dtype=np.float32)
    for t, f in enumerate(focals):
        z = 4.0 + 0.2 * np.sin(xs * 0.1)
        out[t, :, :, 0] = ((xs - cx) / f * z).astype(np.float32)
        out[t, :, :, 1] = ((ys - cy) / f * z).astype(np.float32)
        out[t, :, :, 2] = z.astype(np.float32)
    return out


def test_shared_focal_stabilizer_corrects_focal_bias_and_preserves_radius():
    t_len, h, w = 8, 64, 64
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    f_true = 555.0
    f_biased = 420.0  # -24% focal bias (DriveTrack regime)

    poses = np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0)
    poses[:, 0, 3] = np.linspace(0.0, 0.7, t_len, dtype=np.float32)
    local_pts = _make_pinhole_pointmaps(t_len, h, w, [f_biased] * t_len)

    # True 3D points and their exact 2D projections under f_true
    rng = np.random.default_rng(3)
    n_q = 12
    uv = np.zeros((n_q, t_len, 2), dtype=np.float32)
    uv[..., 0] = rng.uniform(8.0, w - 8.0, size=(n_q, t_len))
    uv[..., 1] = rng.uniform(8.0, h - 8.0, size=(n_q, t_len))
    radii_true = rng.uniform(2.5, 10.0, size=(n_q, t_len))

    tracks_true = np.zeros((n_q, t_len, 3), dtype=np.float32)
    tracks_biased = np.zeros((n_q, t_len, 3), dtype=np.float32)
    for t in range(t_len):
        for n in range(n_q):
            r_t = np.array([(uv[n, t, 0] - cx) / f_true, (uv[n, t, 1] - cy) / f_true, 1.0])
            r_t /= np.linalg.norm(r_t)
            r_b = np.array([(uv[n, t, 0] - cx) / f_biased, (uv[n, t, 1] - cy) / f_biased, 1.0])
            r_b /= np.linalg.norm(r_b)
            p_cam_t = r_t * radii_true[n, t]
            p_cam_b = r_b * radii_true[n, t]
            tracks_true[n, t] = (p_cam_t @ poses[t, :3, :3].T + poses[t, :3, 3]).astype(np.float32)
            tracks_biased[n, t] = (p_cam_b @ poses[t, :3, :3].T + poses[t, :3, 3]).astype(np.float32)

    corrected, stats = stabilize_tracks_shared_focal(
        tracks_2d=uv,
        tracks_3d=tracks_biased,
        camera_poses=poses,
        local_points=local_pts,
        target_intrinsics=(f_true, f_true, cx, cy),
    )
    assert stats["corrected_points"] == float(n_q * t_len)
    assert np.allclose(corrected, tracks_true, atol=1e-4)

    # Pure-RGB shared focal estimation across chunks with breathing focal lengths (realistic ~53 deg FOV on 64x64)
    breathing_pts = _make_pinhole_pointmaps(9, h, w, [56.0, 58.0, 60.0, 64.0, 64.0, 64.0, 68.0, 70.0, 72.0])
    fx, fy, _, _ = estimate_shared_sequence_pinhole(breathing_pts)
    assert abs(fx - 64.0) < 0.25 and abs(fy - 64.0) < 0.25

    cfg = load_config(ROOT / "configs/ablations/row5h_focal_surface.yaml")
    assert cfg.tracker.stabilize_shared_focal is True
    assert cfg.tracker.use_target_surface_anchor is True
    assert cfg.gcr.multi_keyframe_gauge is True
