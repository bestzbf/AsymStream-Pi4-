"""Video depth evaluation (per-sequence scale-only alignment + metric direct)."""

from __future__ import annotations

from typing import Dict

import numpy as np


def evaluate_video_depth(
    pred_depths: np.ndarray,
    gt_depths: np.ndarray,
    alignment: str = "scale_only_seq",  # scale_only_seq | metric_direct
    min_depth: float = 1e-3,
    max_depth: float = 80.0,
) -> Dict[str, float]:
    """Compute AbsRel and delta accuracy thresholds over a video sequence.

    Args:
        pred_depths: [T, H, W] predicted depth maps.
        gt_depths: [T, H, W] ground-truth metric depths.
        alignment: `scale_only_seq` scales entire sequence by single median ratio;
                   `metric_direct` evaluates raw metric prediction.
    """
    pred = np.asarray(pred_depths, dtype=np.float64)
    gt = np.asarray(gt_depths, dtype=np.float64)
    valid = np.isfinite(pred) & np.isfinite(gt) & (gt > min_depth) & (gt < max_depth) & (pred > min_depth)
    if not np.any(valid):
        return {
            "abs_rel": float("nan"),
            "delta_125": float("nan"),
            "delta_125_2": float("nan"),
            "delta_125_3": float("nan"),
            "depth_scale": 1.0,
        }

    p_val = pred[valid]
    g_val = gt[valid]
    if alignment == "scale_only_seq":
        scale = float(np.median(g_val) / max(float(np.median(p_val)), 1e-8))
        p_val = p_val * scale
    elif alignment == "metric_direct":
        scale = 1.0
    else:
        raise ValueError(f"Unsupported depth alignment mode: {alignment}")

    p_val = np.clip(p_val, min_depth, max_depth)
    abs_rel = float(np.mean(np.abs(p_val - g_val) / g_val))
    ratio = np.maximum(p_val / g_val, g_val / p_val)
    return {
        "abs_rel": abs_rel,
        "delta_125": float(np.mean(ratio < 1.25)),
        "delta_125_2": float(np.mean(ratio < (1.25 ** 2))),
        "delta_125_3": float(np.mean(ratio < (1.25 ** 3))),
        "depth_scale": scale,
    }
