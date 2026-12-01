#!/usr/bin/env python3
"""Evaluate external SOTA baselines' exported .npz predictions using identical dataset & metric protocols."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from asymstream_pi4.config import ExperimentConfig
from asymstream_pi4.datasets import SequenceSample
from asymstream_pi4.pipelines.base import canonicalize_world_to_frame0
from asymstream_pi4.evaluation import (
    camera_to_world_tracks,
    compute_pointodyssey_metrics,
    compute_post_long_occlusion_metrics,
    compute_tapvid3d_metrics,
    compute_tapvid3d_official_metrics,
    evaluate_camera_pose,
    evaluate_video_depth,
    format_markdown_table,
    save_eval_results,
    summarize_efficiency,
    world_to_camera_tracks,
)
from run_eval import build_dataset


def _resolve_pred_file(pred_dir: Path, seq_name: str) -> Optional[Path]:
    clean = seq_name.removesuffix(".npz")
    candidates = [
        pred_dir / f"{clean}.npz",
        pred_dir / seq_name,
        pred_dir / Path(seq_name).name,
        pred_dir / f"{clean.replace('/', '_')}.npz",
        pred_dir / f"{Path(clean).name}.npz",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _to_nt_shape(arr: np.ndarray, n_q: Optional[int], t_len: int) -> np.ndarray:
    if arr.ndim >= 2 and arr.shape[0] == t_len and (arr.shape[1] != t_len or (n_q is not None and arr.shape[1] == n_q)):
        perm = (1, 0) + tuple(range(2, arr.ndim))
        arr = np.transpose(arr[:t_len], perm)
    elif arr.ndim >= 2 and arr.shape[1] >= t_len:
        arr = arr[:, :t_len]
    return arr


def _resize_depths(depths: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    t_len, dh, dw = depths.shape
    th, tw = target_hw
    if (dh, dw) == (th, tw):
        return depths.astype(np.float32, copy=False)
    out = np.empty((t_len, th, tw), dtype=np.float32)
    for t in range(t_len):
        out[t] = cv2.resize(depths[t].astype(np.float32), (tw, th), interpolation=cv2.INTER_NEAREST)
    return out


def _canonicalize_c2w(mats: np.ndarray, t_len: int, is_c2w: bool) -> np.ndarray:
    arr = np.asarray(mats[:t_len], dtype=np.float64)
    if arr.shape[-2:] == (3, 4):
        mats4 = np.repeat(np.eye(4, dtype=np.float64)[None], arr.shape[0], axis=0)
        mats4[:, :3, :4] = arr
        arr = mats4
    return (arr if is_c2w else np.linalg.inv(arr)).astype(np.float32)


def _resolve_tracks_coord_frame(
    tr3d: np.ndarray,
    dataset_name: str,
    target_tapvid_frame: str,
    src_frame: str,
    pred_poses: Optional[np.ndarray],
) -> np.ndarray:
    """Convert predicted 3D tracks between canonical world and per-frame camera coordinates."""
    if dataset_name.startswith("tapvid3d"):
        if target_tapvid_frame == "camera":
            if src_frame == "world":
                if pred_poses is None:
                    raise ValueError(
                        "Cannot convert world-frame tracks_3d to TAPVid-3D camera coordinates without camera poses."
                    )
                return world_to_camera_tracks(tr3d, pred_poses).astype(np.float32)
            if src_frame == "auto" and pred_poses is not None:
                return world_to_camera_tracks(tr3d, pred_poses).astype(np.float32)
            return tr3d
        if src_frame == "camera" and pred_poses is not None:
            return camera_to_world_tracks(tr3d, pred_poses).astype(np.float32)
        return tr3d

    if src_frame == "camera":
        if pred_poses is None:
            raise ValueError(
                "Cannot convert camera-frame tracks_3d to PointOdyssey world coordinates without camera poses."
            )
        if dataset_name == "pointodyssey":
            pred_poses, _, _, _ = canonicalize_world_to_frame0(pred_poses)
        return camera_to_world_tracks(tr3d, pred_poses).astype(np.float32)
    return tr3d


def evaluate_external_sequence(
    sample: SequenceSample,
    pred_npz: Path,
    cfg: ExperimentConfig,
    tracks_frame: str = "auto",
) -> Tuple[Dict[str, Any], SimpleNamespace]:
    """Compute exact benchmark metrics from a single external baseline .npz file."""
    t_len, _, h, w = sample.rgb_tensor.shape
    with np.load(pred_npz, allow_pickle=True) as data:
        oom = bool(np.asarray(data["oom"]).item()) if "oom" in data else False
        peak_vram = float(np.asarray(data["peak_vram_gib"]).item()) if "peak_vram_gib" in data else 0.0
        fps = float(np.asarray(data["fps"]).item()) if "fps" in data else 0.0
        num_chunks = int(np.asarray(data["num_chunks"]).item()) if "num_chunks" in data else 1

        res: Dict[str, Any] = {
            "seq": sample.seq_name,
            "T": int(t_len),
            "oom": oom,
            "peak_vram_gib": peak_vram,
            "fps": fps,
            "num_chunks": num_chunks,
        }
        eff = SimpleNamespace(peak_vram_gib=peak_vram, fps=fps, oom_triggered=oom)
        if oom:
            return res, eff

        # 1. Camera poses (c2w or w2c auto-converted)
        pred_poses = None
        if "camera_poses" in data:
            pred_poses = _canonicalize_c2w(data["camera_poses"], t_len, is_c2w=True)
        elif "poses_c2w" in data:
            pred_poses = _canonicalize_c2w(data["poses_c2w"], t_len, is_c2w=True)
        elif "extrinsics_w2c" in data or "w2c" in data:
            key = "extrinsics_w2c" if "extrinsics_w2c" in data else "w2c"
            pred_poses = _canonicalize_c2w(data[key], t_len, is_c2w=False)

        if sample.gt_poses_c2w is not None and pred_poses is not None:
            res.update(
                evaluate_camera_pose(
                    pred_poses,
                    sample.gt_poses_c2w,
                    align_sim3=(cfg.eval.pose_alignment == "sim3_full_seq"),
                )
            )

        # 2. Video depth
        if sample.gt_depths is not None and "depths" in data:
            depths = _resize_depths(np.asarray(data["depths"][:t_len], dtype=np.float32), (h, w))
            res.update(
                evaluate_video_depth(
                    depths,
                    sample.gt_depths,
                    alignment=cfg.eval.depth_alignment,
                )
            )

        # 3. 3D / 2D Point tracking
        if sample.gt_tracks_3d is not None and "tracks_3d" in data:
            n_q = int(sample.gt_tracks_3d.shape[0])
            tr3d = _to_nt_shape(np.asarray(data["tracks_3d"], dtype=np.float32), n_q, t_len)
            if "visibility" in data:
                vis = _to_nt_shape(np.asarray(data["visibility"], dtype=np.float32), n_q, t_len)
            elif "visibs" in data:
                vis = _to_nt_shape(np.asarray(data["visibs"], dtype=np.float32), n_q, t_len)
            else:
                vis = np.isfinite(tr3d).all(axis=-1).astype(np.float32)

            if "tracks_2d" in data:
                tr2d = _to_nt_shape(np.asarray(data["tracks_2d"], dtype=np.float32), n_q, t_len).copy()
                if "pred_hw" in data:
                    ph, pw = [float(x) for x in np.asarray(data["pred_hw"]).reshape(-1)[:2]]
                    if ph > 0 and pw > 0 and (int(ph) != h or int(pw) != w):
                        tr2d[..., 0] *= w / pw
                        tr2d[..., 1] *= h / ph
            else:
                tr2d = None

            src_frame = tracks_frame.strip().lower()
            if src_frame == "auto" and "tracks_coord_frame" in data:
                src_frame = str(np.asarray(data["tracks_coord_frame"]).item()).strip().lower()
            if src_frame not in {"auto", "world", "camera"}:
                raise ValueError(
                    f"Unsupported tracks coordinate frame '{src_frame}'; expected auto|world|camera."
                )
            tr3d_eval = _resolve_tracks_coord_frame(
                tr3d=tr3d,
                dataset_name=sample.dataset_name,
                target_tapvid_frame=cfg.eval.tapvid_coord_frame,
                src_frame=src_frame,
                pred_poses=pred_poses,
            )

            if sample.dataset_name.startswith("tapvid3d"):
                res.update(
                    compute_tapvid3d_metrics(
                        pred_tracks_3d=tr3d_eval,
                        pred_vis=vis,
                        gt_tracks_3d=sample.gt_tracks_3d,
                        gt_vis=sample.gt_visibs,
                        query_frames=sample.query_frames,
                        alignment=cfg.eval.tapvid_alignment,
                    )
                )
                if sample.intrinsics is not None:
                    res.update(
                        compute_tapvid3d_official_metrics(
                            pred_tracks_3d=tr3d_eval,
                            pred_vis=vis,
                            gt_tracks_3d=sample.gt_tracks_3d,
                            gt_vis=sample.gt_visibs,
                            intrinsics=sample.intrinsics,
                            orig_hw=sample.orig_hw,
                            scale_xy=sample.scale_xy,
                            query_frames=sample.query_frames,
                            scaling=cfg.eval.tapvid_alignment,
                            post_query_only=False,
                            prefix="official_",
                        )
                    )
                    res.update(
                        compute_tapvid3d_official_metrics(
                            pred_tracks_3d=tr3d_eval,
                            pred_vis=vis,
                            gt_tracks_3d=sample.gt_tracks_3d,
                            gt_vis=sample.gt_visibs,
                            intrinsics=sample.intrinsics,
                            orig_hw=sample.orig_hw,
                            scale_xy=sample.scale_xy,
                            query_frames=sample.query_frames,
                            scaling=cfg.eval.tapvid_alignment,
                            post_query_only=True,
                            prefix="official_post_query_",
                        )
                    )
            else:
                res.update(
                    compute_pointodyssey_metrics(
                        pred_tracks_2d=tr2d,
                        pred_tracks_3d=tr3d_eval,
                        pred_vis=vis,
                        gt_tracks_2d=sample.gt_tracks_2d,
                        gt_tracks_3d=sample.gt_tracks_3d,
                        gt_vis=sample.gt_visibs,
                        gt_valids=sample.gt_valids,
                        query_frames=sample.query_frames,
                        survival_px_thresh=cfg.eval.survival_px_threshold,
                        alignment=cfg.eval.tapvid_alignment,
                    )
                )
            res.update(
                compute_post_long_occlusion_metrics(
                    pred_tracks_3d=tr3d_eval,
                    pred_vis=vis,
                    gt_tracks_3d=sample.gt_tracks_3d,
                    gt_vis=sample.gt_visibs,
                    query_frames=sample.query_frames,
                    min_occl_frames=cfg.eval.min_long_occlusion_frames,
                    alignment=cfg.eval.tapvid_alignment,
                )
            )
    return res, eff


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate external baseline .npz predictions on AsymStream-Pi4 benchmarks")
    parser.add_argument("--method", required=True, help="Baseline identifier (e.g. lingbot_map2, infinitevggt, cut3r, tapip3d)")
    parser.add_argument(
        "--dataset",
        required=True,
        help="pointodyssey|tapvid3d|tapvid3d_pstudio|tapvid3d_adt|tapvid3d_drivetrack|tum_dynamics|tum_long|bonn|sintel|long3d",
    )
    parser.add_argument("--split", default="test", help="Split for PointOdyssey (sample|val|test)")
    parser.add_argument("--pred-dir", required=True, help="Directory holding per-sequence .npz predictions")
    parser.add_argument("--data-root", default=str(ROOT / "data"))
    parser.add_argument("--output-dir", default=str(ROOT / "outputs_external"))
    parser.add_argument(
        "--tracks-frame",
        choices=["auto", "world", "camera"],
        default="auto",
        help="Coordinate frame of exported tracks_3d (auto converts world->camera on TAPVid-3D when poses are given)",
    )
    parser.add_argument("--max-seqs", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    cfg = ExperimentConfig(name=args.method, max_frames=args.max_frames)
    ds = build_dataset(args.dataset, Path(args.data_root), cfg, split=args.split)
    if len(ds) == 0:
        raise FileNotFoundError(f"Dataset '{args.dataset}' (split={args.split}) is empty under {args.data_root}")

    pred_dir = Path(args.pred_dir)
    seq_results: Dict[str, Any] = {}
    eff_items: List[Tuple[int, Any]] = []
    limit = len(ds) if args.max_seqs is None else min(len(ds), args.max_seqs)

    for idx in range(limit):
        sample = ds[idx]
        npz_path = _resolve_pred_file(pred_dir, sample.seq_name)
        if npz_path is None:
            raise FileNotFoundError(f"Prediction .npz missing for seq '{sample.seq_name}' under {pred_dir}")
        metrics, eff = evaluate_external_sequence(sample, npz_path, cfg, tracks_frame=args.tracks_frame)
        seq_results[sample.seq_name] = metrics
        eff_items.append((int(sample.rgb_tensor.shape[0]), eff))
        print(f"[{idx + 1}/{limit}] {sample.seq_name}: {metrics}", flush=True)
        del sample
        gc.collect()

    summary: Dict[str, Any] = {"method": args.method, "dataset": args.dataset, "split": args.split}
    numeric_keys = sorted(
        {
            k
            for m in seq_results.values()
            if not m.get("oom", False)
            for k, v in m.items()
            if isinstance(v, (int, float)) and np.isfinite(v)
        }
    )
    for k in numeric_keys:
        vals = [m[k] for m in seq_results.values() if not m.get("oom", False) and k in m and np.isfinite(m[k])]
        if vals:
            summary[k] = float(np.mean(vals))
    summary.update(summarize_efficiency(eff_items))

    print("\n=== External Baseline Summary ===")
    print(format_markdown_table([summary]))
    save_eval_results(
        Path(args.output_dir) / args.dataset,
        f"{args.method}_{args.dataset}_{args.split}",
        [summary],
        seq_results,
    )


if __name__ == "__main__":
    main()
