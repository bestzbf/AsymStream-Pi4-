"""Diagnose a matched DriveTrack pair from saved camera-space predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from run_matched_baseline import ExperimentConfig, build_dataset, digest, sequence_names
from asymstream_pi4.evaluation.tracking_metrics import compute_tapvid3d_metrics


def load_prediction(directory, sample, input_hash, gt_hash):
    report = json.loads((directory / "results.json").read_text())
    for index, row in enumerate(report["per_sequence"]):
        if row["seq"] == sample.seq_name:
            break
    else:
        raise ValueError(f"Saved report does not contain {sample.seq_name}")
    if (row["input_sha256"], row["gt_sha256"]) != (input_hash, gt_hash):
        raise ValueError(f"Input or annotation differs from the saved run at {directory}")
    protocol = report["protocol"]
    if any(protocol[key] != expected for key, expected in (
        ("all_frames", True), ("rgb_long_edge", 512), ("tapvid_alignment", "median"),
        ("tapvid_query_mode", "query_first"), ("tapvid_coordinate_frame", "camera"),
    )):
        raise ValueError(f"Incompatible scoring protocol at {directory}")
    with np.load(directory / f"{index:04d}.npz", allow_pickle=False) as npz:
        if npz["tracks_coord_frame"].item() != "camera":
            raise ValueError(f"Expected per-frame camera coordinates at {directory}")
        tracks = npz["tracks_3d"].astype(np.float64)
        visibility = npz["visibility"]
    if tracks.shape != sample.gt_tracks_3d.shape or visibility.shape != sample.gt_visibs.shape:
        raise ValueError(f"Prediction shape differs from the matched sample at {directory}")
    rescored = compute_tapvid3d_metrics(tracks, visibility, sample.gt_tracks_3d, sample.gt_visibs, sample.query_frames)
    for metric, value in rescored.items():
        np.testing.assert_allclose(value, row[metric], atol=1e-12, rtol=0)
    return tracks, visibility, rescored


def transformed(tracks, transform):
    return np.einsum("tij,ntj->nti", transform[:, :3, :3], tracks) + transform[None, :, :3, 3]


def project(tracks, intrinsics):
    pixels = np.einsum("tij,ntj->nti", intrinsics, tracks)
    return pixels[..., :2] / np.where(pixels[..., 2:3] > 0, pixels[..., 2:3], np.nan)


def quantify(errors, mask):
    selected = np.asarray(errors)[mask]
    selected = selected[np.isfinite(selected)]
    if selected.size == 0:
        return {"n": 0, "median": None, "p90": None}
    return {"n": int(selected.size), "median": float(np.median(selected)), "p90": float(np.quantile(selected, .9))}


def contribution(scores):
    """Average the marginal changes in both replacement orders, in percentage points."""
    start, first, second, both = (scores[key]["aj_3d"] for key in (
        "tier1_both", "tapip3d_first", "tapip3d_second", "tapip3d_both",
    ))
    return {
        "both_changes_pp": 100 * (both - start),
        "first_component_pp": 50 * ((first - start) + (both - second)),
        "second_component_pp": 50 * ((second - start) + (both - first)),
    }


def fit_query_pinhole(tracks, queries, query_frames):
    """Fit focal lengths and principal point on one set of query frames, test on the other."""
    anchors = tracks[np.arange(len(query_frames)), query_frames]
    if np.any(~np.isfinite(anchors)) or np.any(anchors[:, 2] <= 0):
        raise ValueError("The pinhole diagnostic requires finite query anchors with positive depth")
    slopes = anchors[:, :2] / anchors[:, 2, None]
    all_slopes = tracks[..., :2] / np.where(tracks[..., 2, None] > 0, tracks[..., 2, None], np.nan)
    pixels = np.empty_like(all_slopes)
    folds = []
    for parity in (0, 1):
        test = query_frames % 2 == parity
        train = ~test
        if np.count_nonzero(train) < 8 or not test.any():
            raise ValueError("Need anchors in both temporal folds for the pinhole diagnostic")
        focal, principal = [], []
        for axis in (0, 1):
            design = np.column_stack((slopes[train, axis], np.ones(train.sum())))
            params, _, rank, _ = np.linalg.lstsq(design, queries[train, axis], rcond=None)
            if rank < 2 or params[0] <= 0:
                raise ValueError("Invalid fitted pinhole intrinsics")
            focal.append(float(params[0]))
            principal.append(float(params[1]))
        pixels[test] = all_slopes[test] * focal + principal
        folds.append({"heldout_query_frame_parity": parity, "num_fit_queries": int(train.sum()),
                      "focal_px": focal, "principal_px": principal})
    return pixels, folds


def diagnose(sample, extrinsics_w2c, predictions):
    gt = sample.gt_tracks_3d.astype(np.float64)
    gt_v = sample.gt_visibs
    q = sample.query_frames
    rows = np.arange(len(q))
    offsets = np.arange(gt.shape[1])[None, :] - q[:, None]
    considered = (offsets >= 0) & np.isfinite(gt).all(axis=-1)
    visible = considered & gt_v
    anchor_valid = visible[rows, q]
    transforms = np.asarray(extrinsics_w2c, dtype=np.float64)
    if transforms.shape != (gt.shape[1], 4, 4) or not np.isfinite(transforms).all():
        raise ValueError("Invalid ground-truth world-to-camera poses")
    np.testing.assert_allclose(transforms[:, 3], np.broadcast_to([0, 0, 0, 1], transforms[:, 3].shape), atol=1e-5)
    rotations = transforms[:, :3, :3]
    np.testing.assert_allclose(rotations @ np.swapaxes(rotations, -1, -2),
                               np.broadcast_to(np.eye(3), rotations.shape), atol=1e-5)
    if np.any(np.linalg.det(rotations) <= 0):
        raise ValueError("Invalid ground-truth pose orientation")
    cam_to_world = np.linalg.inv(transforms)
    g_world = transformed(gt, cam_to_world)
    g_anchor = g_world[rows, q, None, :]
    g_range = np.linalg.norm(gt, axis=-1)
    g_ray = gt / np.where(g_range[..., None] > 0, g_range[..., None], np.nan)
    g_projected = project(gt, sample.intrinsics)
    q_reprojection = np.linalg.norm(g_projected[rows, q] - sample.query_points_2d, axis=-1)
    if np.median(q_reprojection[anchor_valid]) > 2:
        raise ValueError("GT camera-space XYZ does not reproduce the provided query pixels")
    inverse_k = np.linalg.inv(sample.intrinsics)
    q_pixels = np.column_stack((sample.query_points_2d, np.ones(len(q))))
    input_rays = np.einsum("nij,nj->ni", inverse_k[q], q_pixels)
    input_rays /= np.linalg.norm(input_rays, axis=-1, keepdims=True)

    def score(tracks, visibility=gt_v):
        # Every intervention inherits the original clip-level scale.
        return compute_tapvid3d_metrics(tracks, visibility, gt, gt_v, q, alignment="unaligned")

    components = {}
    stats = {}
    for name, (tracks, visibility, archived_score) in predictions.items():
        finite = np.isfinite(tracks).all(axis=-1)
        valid_scale = visible & finite
        if not np.any(valid_scale):
            raise ValueError(f"Missing finite predictions required for median alignment: {name}")
        norm = np.linalg.norm(tracks, axis=-1)
        scale = np.median(g_range[valid_scale]) / max(float(np.median(norm[valid_scale])), 1e-8)
        p = tracks * scale
        p_range = norm * scale
        p_ray = p / np.where(p_range[..., None] > 0, p_range[..., None], np.nan)
        pred_pixels = project(p, sample.intrinsics)
        pix = np.linalg.norm(pred_pixels - g_projected, axis=-1)
        fitted_pixels, folds = fit_query_pinhole(p, sample.query_points_2d, q)
        fitted_error = np.linalg.norm(fitted_pixels - g_projected, axis=-1)
        fitted_pixels_h = np.concatenate((fitted_pixels, np.ones_like(fitted_pixels[..., :1])), axis=-1)
        recalibrated_rays = np.einsum("tij,ntj->nti", inverse_k, fitted_pixels_h)
        recalibrated_rays /= np.linalg.norm(recalibrated_rays, axis=-1, keepdims=True)
        radial = (p_range - g_range) / np.maximum(g_range, 1e-3)
        rel_error = np.linalg.norm(p - gt, axis=-1) / np.maximum(g_range, 1e-3)
        w = transformed(p, cam_to_world)
        anchor = w[rows, q, None, :]
        motion = w - anchor
        anchor_on_input_ray = (input_rays * p_range[rows, q, None])
        calibrated_anchor = (np.einsum("nij,nj->ni", cam_to_world[q, :3, :3], anchor_on_input_ray)
                             + cam_to_world[q, :3, 3])[:, None, :]
        components[name] = {"range": p_range, "ray": p_ray, "anchor": anchor, "motion": motion}
        np.testing.assert_allclose(list(score(p, visibility).values()), list(archived_score.values()), atol=1e-12, rtol=0)
        groups = {
            "query": offsets == 0, "1_to_5": (offsets >= 1) & (offsets <= 5),
            "6_to_15": (offsets >= 6) & (offsets <= 15), "16_to_30": (offsets >= 16) & (offsets <= 30),
            "after_30": offsets > 30,
        }
        stats[name] = {
            "native": archived_score,
            "gt_visibility": score(p),
            "missed_visible_n": int((visible & ~visibility).sum()),
            "false_visible_n": int((considered & ~gt_v & visibility).sum()),
            "median_scale": float(scale),
            "range_abs_rel": quantify(abs(radial), visible),
            "gt_k_reprojection_px": quantify(pix, visible),
            "query_reprojection_vs_input_px": quantify(
                np.linalg.norm(pred_pixels[rows, q] - sample.query_points_2d, axis=-1), anchor_valid
            ),
            "pinhole_from_input_queries": {
                "fits": folds,
                "query_error_heldout_px": quantify(fitted_error[rows, q], anchor_valid),
                "all_visible_error_px": quantify(fitted_error, visible),
                "gt_k_recalibration_preserving_range_and_visibility": score(p_range[..., None] * recalibrated_rays, visibility),
            },
            "relative_motion_in_gt_world_m": quantify(
                np.linalg.norm(motion - (g_world - g_anchor), axis=-1), visible & (offsets > 0) & anchor_valid[:, None]
            ),
            "by_query_horizon": {
                tag: {
                    "n_visible": int((visible & mask).sum()),
                    "within_tapvid_5pct": float(np.mean((rel_error <= .05)[visible & mask])),
                    "range_signed_rel": quantify(radial, visible & mask),
                    "range_abs_rel": quantify(abs(radial), visible & mask),
                    "gt_k_reprojection_px": quantify(pix, visible & mask),
                    "fit_k_reprojection_px": quantify(fitted_error, visible & mask),
                }
                for tag, mask in groups.items()
            },
            "oracles": {
                "gt_range": score(g_range[..., None] * p_ray),
                "gt_ray": score(p_range[..., None] * g_ray),
                "gt_query_anchor": score(transformed(g_anchor + motion, transforms)),
                "gt_query_ray_preserve_predicted_range": score(transformed(calibrated_anchor + motion, transforms)),
                "gt_relative_motion": score(transformed(anchor + (g_world - g_anchor), transforms)),
            },
        }

    tier, tap = components["tier1"], components["tapip3d"]
    cases = {"tier1_both": (tier, tier), "tapip3d_first": (tap, tier),
             "tapip3d_second": (tier, tap), "tapip3d_both": (tap, tap)}
    range_ray = {k: score(a["range"][..., None] * b["ray"]) for k, (a, b) in cases.items()}
    anchor_motion = {k: score(transformed(a["anchor"] + b["motion"], transforms)) for k, (a, b) in cases.items()}
    for label, model in (("tier1_both", "tier1"), ("tapip3d_both", "tapip3d")):
        for crossed in (range_ray[label], anchor_motion[label]):
            np.testing.assert_allclose(list(crossed.values()), list(stats[model]["gt_visibility"].values()),
                                       rtol=0, atol=1e-10)
    return {
        "num_queries": len(q), "num_frames": int(gt.shape[1]),
        "evaluated_positions": int(considered.sum()), "gt_visible_positions": int(visible.sum()),
        "gt_input_query_reprojection_px": quantify(q_reprojection, anchor_valid),
        "gt_focal_px_first_frame": [float(sample.intrinsics[0, 0, 0]), float(sample.intrinsics[0, 1, 1])],
        "gt_principal_px_first_frame": [float(sample.intrinsics[0, 0, 2]), float(sample.intrinsics[0, 1, 2])],
        "methods": stats,
        "crossed_range_ray": {"aj_components": contribution(range_ray), "scores": range_ray,
                              "components_in_order": ["camera_center_range", "camera_ray"]},
        "crossed_anchor_motion": {"aj_components": contribution(anchor_motion), "scores": anchor_motion,
                                  "components_in_order": ["query_anchor_in_gt_world", "relative_motion_in_gt_world"]},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--sequence", required=True)
    p.add_argument("--tier1-output", type=Path, required=True)
    p.add_argument("--tapip3d-output", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = ExperimentConfig()
    cfg.window.max_size = 512
    cfg.max_frames = None
    dataset = build_dataset("tapvid3d_drivetrack", args.data_root, cfg, split="test")
    index = sequence_names(dataset).index(args.sequence)
    sample = dataset[index]
    input_hash = digest(sample.rgb_tensor, sample.query_points_2d, sample.query_frames)
    gt_hash = digest(None, sample.gt_poses_c2w, sample.gt_depths, sample.gt_tracks_3d, sample.gt_visibs)
    predictions = {name: load_prediction(path, sample, input_hash, gt_hash) for name, path in
                   (("tier1", args.tier1_output), ("tapip3d", args.tapip3d_output))}
    with np.load(dataset.npz_files[index], allow_pickle=False) as data:
        extr = data["extrinsics_w2c"][:len(sample.rgb_tensor)]
    result = diagnose(sample, extr, predictions)
    result.update(sequence=sample.seq_name, input_sha256=input_hash, gt_sha256=gt_hash,
                  gt_extrinsics_sha256=digest(extr))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
