"""Choose a 3D tracking anchor using the predicted surface at its own target pixel."""

import numpy as np


def surface_residuals(points, world_to_camera, intrinsics, depth, confidence):
    """Return relative z errors, with infinity for points lacking a surface witness."""
    h, w = depth.shape
    errors = np.full(len(points), np.inf, dtype=np.float32)
    if h < 6 or w < 6:
        return errors
    fx, fy, cx, cy = intrinsics
    camera = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    front = np.flatnonzero(np.isfinite(camera).all(axis=1) & (camera[:, 2] > 1e-4))
    uv = (camera[front, :2] / camera[front, 2:] * [fx, fy] + [cx, cy]).astype(np.float32)
    inside = (uv[:, 0] >= 2) & (uv[:, 0] < w - 3) & (uv[:, 1] >= 2) & (uv[:, 1] < h - 3)
    indices = front[inside]
    x, y = np.rint(uv[inside]).astype(np.intp).T
    z = depth[y, x]
    valid = np.isfinite(z) & (z > 1e-4) & np.isfinite(confidence[y, x])
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
        neighbor = depth[y + dy, x + dx]
        valid &= np.isfinite(neighbor) & (neighbor > 0)
    indices = indices[valid]
    errors[indices] = np.minimum(np.abs(camera[indices, 2] - z[valid]) / z[valid], 2.)
    return errors


def prefer_alternate(current_error, alternate_error):
    """The predeclared margin is three points of relative surface-depth error."""
    valid = np.isfinite(current_error) & np.isfinite(alternate_error)
    take = np.zeros(valid.shape, dtype=bool)
    take[valid] = current_error[valid] - alternate_error[valid] > 0.03
    return take


def select_surface_tracks(tracks, origin, refresh, query_frames, poses, pointmaps, confidence, estimate_intrinsics):
    """Re-rank the two final world-space candidates, keeping the query anchor itself fixed."""
    output = tracks.copy()
    query_frames = np.asarray(query_frames)
    supported = switched = 0
    for frame, pose in enumerate(poses):
        current = tracks[:, frame]
        original = origin[:, frame]
        refreshed = refresh[:, frame]
        active = (frame > query_frames) & np.isfinite(current).all(axis=-1)
        if not np.any(active):
            continue
        # If refresh already won, the original is the independent alternative.
        finite_pair = active & np.isfinite(refreshed).all(axis=-1)
        same_refresh = np.zeros(len(current), dtype=bool)
        same_refresh[finite_pair] = np.linalg.norm(refreshed[finite_pair] - current[finite_pair], axis=-1) < 1e-4
        alternate = np.where(same_refresh[:, None], original, refreshed)
        rows = np.flatnonzero(active & np.isfinite(alternate).all(axis=-1))
        rows = rows[np.linalg.norm(alternate[rows] - current[rows], axis=-1) > 1e-4]
        if not rows.size or not np.isfinite(pose).all():
            continue
        try:
            world_to_camera = np.linalg.inv(pose.astype(np.float64))
        except np.linalg.LinAlgError:
            continue
        pointmap = pointmaps[frame]
        k = estimate_intrinsics(pointmap)
        pair = np.concatenate([current[rows], alternate[rows]])
        depth = pointmap[..., 2]
        error = surface_residuals(pair, world_to_camera, k, depth, confidence[frame].reshape(depth.shape))
        raw_error, alt_error = np.split(error, 2)
        take = prefer_alternate(raw_error, alt_error)
        chosen = rows[take]
        output[chosen, frame] = alternate[chosen]
        supported += int((np.isfinite(raw_error) & np.isfinite(alt_error)).sum())
        switched += len(chosen)
    return output, {"supported": supported, "switched": switched}
