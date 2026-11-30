#!/usr/bin/env python3
"""Generate and score external predictions on explicitly selected project sequences."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from asymstream_pi4.config import ExperimentConfig
from eval_external_predictions import evaluate_external_sequence
from matched_baseline_adapters import ADAPTERS
from run_eval import build_dataset


def sequence_names(dataset):
    if hasattr(dataset, "npz_files"):
        return [p.relative_to(dataset.root).as_posix() for p in dataset.npz_files]
    if hasattr(dataset, "seqs") and all(isinstance(x, str) for x in dataset.seqs):
        return list(dataset.seqs)
    return [dataset[i].seq_name for i in range(len(dataset))]


def digest(tensor, *others):
    h = hashlib.sha256()
    for array in (tensor, *others):
        if array is None:
            continue
        if torch.is_tensor(array):
            array = array.detach().cpu().numpy()
        buf = np.ascontiguousarray(array)
        h.update(str((buf.shape, buf.dtype.str)).encode())
        h.update(memoryview(buf).cast("B"))
    return h.hexdigest()


def _validate_pose_depth(sample, prediction):
    frames, _, height, width = sample.rgb_tensor.shape
    pose, depth = prediction["camera_poses"], prediction["depths"]
    if sample.gt_depths is None or sample.gt_poses_c2w is None:
        raise ValueError("The declared pose and depth evaluation requires both ground truths")
    if pose.shape != (frames, 4, 4) or depth.shape != (frames, height, width):
        raise ValueError("Prediction grid or timestamps differ from the prepared benchmark")
    np.testing.assert_allclose(pose[:, 3], np.tile([0, 0, 0, 1], (frames, 1)), atol=1e-5)
    rotation = pose[:, :3, :3].astype(np.float64)
    if not np.isfinite(pose).all() or not np.isfinite(depth).all():
        raise ValueError("Nonfinite pose or depth prediction")
    np.testing.assert_allclose(
        rotation @ rotation.transpose(0, 2, 1),
        np.broadcast_to(np.eye(3), rotation.shape),
        atol=2e-3,
    )
    if (np.linalg.det(rotation) <= 0).any() or not (depth > 0).any():
        raise ValueError("Invalid camera rotation or empty positive depth")


def _validate_tracks(sample, prediction, require_camera_frame: bool):
    frames = sample.rgb_tensor.shape[0]
    n = len(sample.query_frames)
    tracks, visibility = prediction["tracks_3d"], prediction["visibility"]
    if tracks.shape != (n, frames, 3) or visibility.shape != (n, frames):
        raise ValueError("Prediction does not cover all requested queries and frames")
    if visibility.dtype != np.bool_:
        raise ValueError("The tracker must export native boolean visibility")
    frame_name = prediction.get("tracks_coord_frame")
    if require_camera_frame:
        if frame_name != "camera":
            raise ValueError("TAPVid-3D prediction must be in per-frame camera coordinates")
    elif frame_name not in ("world", "camera"):
        raise ValueError("PointOdyssey tracker prediction must specify tracks_coord_frame ('world' or 'camera')")
    elif frame_name == "camera" and "camera_poses" not in prediction:
        raise ValueError("PointOdyssey camera-frame tracker prediction requires camera_poses")
    if sample.gt_tracks_3d.shape != tracks.shape or sample.gt_visibs.shape != visibility.shape:
        raise ValueError("Invalid 3D tracking annotation layout")
    if not np.issubdtype(tracks.dtype, np.floating):
        raise ValueError("3D track coordinates must be floating point")


def validate_prediction(sample, prediction):
    if sample.dataset_name.startswith("tapvid3d"):
        _validate_tracks(sample, prediction, require_camera_frame=True)
    elif sample.dataset_name == "pointodyssey":
        has_geo = "camera_poses" in prediction and "depths" in prediction
        has_trk = "tracks_3d" in prediction and "visibility" in prediction
        if not has_geo and not has_trk:
            raise ValueError("PointOdyssey prediction must provide pose+depth or 3D tracking outputs")
        if has_geo:
            _validate_pose_depth(sample, prediction)
        if has_trk:
            _validate_tracks(sample, prediction, require_camera_frame=False)
    else:
        _validate_pose_depth(sample, prediction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=ADAPTERS)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--asset-root", required=True, type=Path)
    parser.add_argument("--mvmc-root", type=Path, help="MVMC benchmark library for shared tracker baselines")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sequence", action="append", required=True, help="Exact sequence ID, repeat per case")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    tracking = args.dataset.startswith("tapvid3d")
    is_pointodyssey = args.dataset == "pointodyssey"
    tracker = args.method.startswith("omega-")
    if (tracker and not (tracking or is_pointodyssey)) or (
        tracking and not tracker and args.method != "asymstream-tier1"
    ):
        parser.error("Select a compatible pose/depth or tracking adapter for this dataset")
    if len(set(args.sequence)) != len(args.sequence):
        parser.error("Sequence IDs must be distinct")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("Expose one leased GPU through CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.enable_cudnn_sdp(False)
    cfg = ExperimentConfig()
    cfg.window.max_size = 512
    cfg.max_frames = None
    dataset = build_dataset(args.dataset, args.data_root.resolve(), cfg, split=args.split)
    indices = {name: i for i, name in enumerate(sequence_names(dataset))}
    if missing := set(args.sequence) - indices.keys():
        parser.error(f"Missing requested dataset sequences: {sorted(missing)}")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    predictor, variant = ADAPTERS[args.method](args.asset_root.resolve(), args.mvmc_root.resolve() if args.mvmc_root else None)
    rows = []
    for num, name in enumerate(args.sequence):
        sample = dataset[indices[name]]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        with torch.no_grad():
            pass_queries = tracking or (is_pointodyssey and tracker)
            query_xy = sample.query_points_2d if pass_queries else None
            query_t = sample.query_frames if pass_queries else None
            prediction = predictor(sample.rgb_tensor, query_xy, query_t)
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        validate_prediction(sample, prediction)
        output = args.output / f"{num:04d}.npz"
        with output.open("xb") as stream:
            np.savez(stream, **prediction, fps=len(sample.rgb_tensor) / seconds,
                     peak_vram_gib=torch.cuda.max_memory_allocated() / 1024**3, oom=False)
        row, _ = evaluate_external_sequence(sample, output, cfg)
        if tracking:
            post_query = np.arange(len(sample.rgb_tensor))[None, :] >= sample.query_frames[:, None]
            missing = post_query & ~np.isfinite(prediction["tracks_3d"]).all(axis=-1)
            row.update(track_positions_after_query=int(post_query.sum()),
                       missing_track_positions_after_query=int(missing.sum()),
                       visible_missing_track_positions_after_query=int((missing & prediction["visibility"]).sum()))
        row.update(input_sha256=digest(sample.rgb_tensor, sample.query_points_2d, sample.query_frames),
                   gt_sha256=digest(None, sample.gt_poses_c2w, sample.gt_depths, sample.gt_tracks_3d, sample.gt_visibs),
                   input_hw=list(sample.rgb_tensor.shape[-2:]), seconds=seconds)
        # The project scorer returns NaN for absent long-occlusion support.
        row = {
            key: (None if isinstance(value, (float, np.floating)) and not math.isfinite(value)
                  else value.item() if isinstance(value, np.generic) else value)
            for key, value in row.items()
        }
        rows.append(row)
        (args.output / f"{num:04d}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
        print(f"{args.method} {args.dataset} {num + 1}/{len(args.sequence)} {name} {seconds:.2f}s", flush=True)

    keys = set.intersection(*(set(row) for row in rows))
    means = {}
    for k in sorted(keys - {"T", "oom", "num_chunks", "input_hw", "seconds"}):
        if all(isinstance(r[k], (int, float)) for r in rows):
            means[k] = sum(r[k] for r in rows) / len(rows)
    report = {"schema": "asymstream-matched-baseline-v1", "method": args.method, "variant": variant,
              "dataset": args.dataset, "split": args.split, "scope": "explicit sequences",
              "num_sequences": len(rows), "total_frames": sum(row["T"] for row in rows),
              "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "protocol": {"rgb_long_edge": cfg.window.max_size, "all_frames": True,
                           "pose_alignment": cfg.eval.pose_alignment, "depth_alignment": cfg.eval.depth_alignment,
                           "tapvid_query_mode": cfg.eval.tapvid_query_mode, "tapvid_alignment": cfg.eval.tapvid_alignment,
                           "tapvid_coordinate_frame": cfg.eval.tapvid_coord_frame},
              "means": means, "per_sequence": rows}
    temp = args.output / ".results.json.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    os.replace(temp, args.output / "results.json")


if __name__ == "__main__":
    main()
