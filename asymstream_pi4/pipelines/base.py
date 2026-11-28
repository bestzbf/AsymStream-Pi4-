"""Shared output contract and abstract runner for all streaming & baseline pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class Streaming4DOutput:
    """Unified output structure across Row 0 - Row 6 pipelines."""

    camera_poses: np.ndarray  # [T, 4, 4] camera-to-world (metric-aligned world units if scaled)
    depths: np.ndarray  # [T, H, W] metric depth maps
    local_points: np.ndarray  # [T, H, W, 3] camera-local XYZ (metric units)
    confidence: np.ndarray  # [T, H, W] geometry confidence in [0, 1]
    dynamic_mask: np.ndarray  # [T, H, W] moving-object probability in [0, 1]
    metric_scale: float = 1.0
    tracks_2d: Optional[np.ndarray] = None  # [N_q, T, 2] queried 2D tracks
    tracks_3d: Optional[np.ndarray] = None  # [N_q, T, 3] queried 3D tracks in world coordinates
    visibility: Optional[np.ndarray] = None  # [N_q, T] visibility prob in [0, 1]
    tracking_confidence: Optional[np.ndarray] = None  # [N_q, T] tracking conf in [0, 1]
    peak_vram_gib: float = 0.0
    elapsed_sec: float = 0.0
    fps: float = 0.0
    num_chunks: int = 1
    oom_triggered: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


def canonicalize_world_to_frame0(
    poses_c2w: np.ndarray,
    tracks_3d: Optional[np.ndarray] = None,
    ref_tracks_3d: Optional[np.ndarray] = None,
    world_pts: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Left-multiply SE(3) w2c[0] so camera frame 0 is Identity and 3D world coords match."""
    poses_64 = np.asarray(poses_c2w, dtype=np.float64)
    if poses_64.shape[0] == 0:
        return poses_c2w, tracks_3d, ref_tracks_3d, world_pts
    w2c0 = np.linalg.inv(poses_64[0])
    poses_out = (w2c0[None] @ poses_64).astype(np.float32)

    def _xform(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if arr is None:
            return None
        out = np.asarray(arr, dtype=np.float32).copy()
        fin = np.isfinite(out).all(axis=-1)
        if np.any(fin):
            pts = out[fin].astype(np.float64)
            out[fin] = ((pts @ w2c0[:3, :3].T) + w2c0[:3, 3]).astype(np.float32)
        return out

    return poses_out, _xform(tracks_3d), _xform(ref_tracks_3d), _xform(world_pts)
