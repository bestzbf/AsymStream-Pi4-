"""Full-sequence Sim(3) Umeyama camera pose evaluation (ATE RMSE, RPE trans, RPE rot)."""

from __future__ import annotations

from typing import Dict

import numpy as np

from ..geometry.sim3_stitcher import solve_weighted_sim3


def _rotation_angle_deg(r_err: np.ndarray) -> np.ndarray:
    traces = np.trace(r_err, axis1=-2, axis2=-1)
    cos_theta = np.clip((traces - 1.0) * 0.5, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


def evaluate_camera_pose(
    pred_c2w: np.ndarray,
    gt_c2w: np.ndarray,
    delta: int = 1,
    align_sim3: bool = True,
) -> Dict[str, float]:
    """Evaluate camera trajectory over the full sequence using Sim(3) Umeyama alignment.

    Args:
        pred_c2w: [T, 4, 4] predicted camera-to-world matrices.
        gt_c2w: [T, 4, 4] ground-truth camera-to-world matrices.
        delta: frame step for RPE calculation.
        align_sim3: if True, applies full-sequence Sim(3) alignment before ATE/RPE.
    Returns:
        dict with `ate_rmse`, `rpe_trans`, `rpe_rot_deg`, `sim3_scale`.
    """
    pred = np.asarray(pred_c2w, dtype=np.float64)
    gt = np.asarray(gt_c2w, dtype=np.float64)
    if pred.shape != gt.shape or pred.shape[0] < 2:
        raise ValueError(f"Invalid pose shapes: pred={pred.shape}, gt={gt.shape}")

    if align_sim3:
        sim3 = solve_weighted_sim3(pred[:, :3, 3], gt[:, :3, 3])
        pred_aligned = sim3.apply_camera_poses(pred)
        scale = float(sim3.scale)
    else:
        pred_aligned = pred.copy()
        scale = 1.0

    # ATE RMSE on camera translations
    trans_err = np.linalg.norm(pred_aligned[:, :3, 3] - gt[:, :3, 3], axis=1)
    ate_rmse = float(np.sqrt(np.mean(trans_err ** 2)))

    # RPE on relative poses T_i^{-1} T_{i+delta}
    if pred.shape[0] <= delta:
        return {
            "ate_rmse": ate_rmse,
            "rpe_trans": 0.0,
            "rpe_rot_deg": 0.0,
            "sim3_scale": scale,
        }

    pred_rel = np.linalg.inv(pred_aligned[:-delta]) @ pred_aligned[delta:]
    gt_rel = np.linalg.inv(gt[:-delta]) @ gt[delta:]
    err_rel = np.linalg.inv(gt_rel) @ pred_rel
    rpe_trans = float(np.sqrt(np.mean(np.sum(err_rel[:, :3, 3] ** 2, axis=1))))
    rpe_rot_deg = float(np.sqrt(np.mean(_rotation_angle_deg(err_rel[:, :3, :3]) ** 2)))

    return {
        "ate_rmse": ate_rmse,
        "rpe_trans": rpe_trans,
        "rpe_rot_deg": rpe_rot_deg,
        "sim3_scale": scale,
    }
