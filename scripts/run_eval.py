#!/usr/bin/env python3
"""Run unified evaluation on PointOdyssey, TAPVid-3D, TUM, Bonn, Sintel, or Long3D."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.config import ExperimentConfig, load_config
from asymstream_pi4.datasets import (
    BonnDynamicDataset,
    Long3DDataset,
    PointOdysseyDataset,
    SequenceSample,
    SintelDynamicDataset,
    TAPVid3DDataset,
    TUMDynamicsDataset,
    TUMLongDataset,
)
from asymstream_pi4.evaluation import (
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
from asymstream_pi4.models import CrossChunkDualStateSSMRefiner
from asymstream_pi4.pi4_adapter import FrozenPi4Adapter
from asymstream_pi4.pipelines import (
    AsymStreamPi4Pipeline,
    FullJointPi4Pipeline,
    NaiveChunkPi4Pipeline,
    StrideSubsamplePi4Pipeline,
)


def build_dataset(name: str, data_root: Path, cfg: ExperimentConfig, split: str = "test"):
    ms, mf = cfg.window.max_size, cfg.max_frames
    if name == "pointodyssey":
        return PointOdysseyDataset(data_root / "pointodyssey", split=split, max_size=ms, max_frames=mf)
    if name.startswith("tapvid3d"):
        subset = None if name == "tapvid3d" else name.split("_", 1)[1]
        return TAPVid3DDataset(
            data_root / "tapvid3d",
            subset=subset,
            query_mode=cfg.eval.tapvid_query_mode,
            max_size=ms,
            max_frames=mf,
        )
    if name == "tum_dynamics":
        return TUMDynamicsDataset(data_root / "tum_dynamics", max_size=ms, max_frames=mf)
    if name == "tum_long":
        return TUMLongDataset(data_root / "tum_long", max_size=ms, max_frames=mf)
    if name == "bonn":
        return BonnDynamicDataset(data_root / "bonn", max_size=ms, max_frames=mf)
    if name == "sintel":
        return SintelDynamicDataset(data_root / "sintel", max_size=ms, max_frames=mf)
    if name == "long3d":
        return Long3DDataset(data_root / "long3d", max_size=ms, max_frames=mf)
    raise ValueError(f"Unknown dataset: {name}")


def compute_run_provenance(cfg: ExperimentConfig) -> Dict[str, str]:
    """Compute SHA-256 fingerprints of config and Tier-2 checkpoint for strict reproducibility."""
    prov: Dict[str, str] = {
        "config_sha256": hashlib.sha256(
            json.dumps(cfg.to_dict(), sort_keys=True, default=str).encode("utf-8")
        ).hexdigest(),
    }
    if cfg.ssm_refiner.enabled and cfg.ssm_refiner.checkpoint:
        ckpt_path = Path(cfg.ssm_refiner.checkpoint)
        if ckpt_path.is_file():
            prov["tier2_checkpoint_sha256"] = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    return prov


def load_tier2_refiner_strict(cfg: ExperimentConfig, device: str = "cuda") -> CrossChunkDualStateSSMRefiner:
    """Instantiate and strictly load Tier-2 refiner weights; fail loud if checkpoint is missing."""
    if not cfg.ssm_refiner.checkpoint:
        raise ValueError(
            "ssm_refiner.enabled=True requires an explicit ssm_refiner.checkpoint path; "
            "refusing to run an uninitialized Tier-2 refiner."
        )
    ckpt_path = Path(cfg.ssm_refiner.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Tier-2 SSM checkpoint not found: {ckpt_path}. "
            "Refusing to silently fall back to random initialization."
        )
    ssm_refiner = CrossChunkDualStateSSMRefiner(cfg.ssm_refiner).to(device).eval()
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    ssm_refiner.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
    return ssm_refiner


def build_pipeline(cfg: ExperimentConfig):
    from pi4 import Pi4

    model = Pi4.from_pretrained(cfg.weights_path).cuda().eval()
    adapter = FrozenPi4Adapter(model, cfg.asym_kv)

    ssm_refiner = load_tier2_refiner_strict(cfg, device="cuda") if cfg.ssm_refiner.enabled else None

    if cfg.method == "full_joint":
        return FullJointPi4Pipeline(adapter, cfg)
    if cfg.method == "stride_subsample":
        return StrideSubsamplePi4Pipeline(adapter, cfg)
    if cfg.method == "naive_chunk":
        return NaiveChunkPi4Pipeline(adapter, cfg)
    return AsymStreamPi4Pipeline(adapter, cfg, ssm_refiner=ssm_refiner)


def evaluate_sample(sample: SequenceSample, out, cfg: ExperimentConfig) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "seq": sample.seq_name,
        "T": int(sample.rgb_tensor.shape[0]),
        "oom": out.oom_triggered,
        "peak_vram_gib": out.peak_vram_gib,
        "fps": out.fps,
        "num_chunks": out.num_chunks,
    }
    if out.oom_triggered:
        return res

    if sample.gt_poses_c2w is not None:
        res.update(
            evaluate_camera_pose(
                out.camera_poses,
                sample.gt_poses_c2w,
                align_sim3=(cfg.eval.pose_alignment == "sim3_full_seq"),
            )
        )
    if sample.gt_depths is not None:
        res.update(
            evaluate_video_depth(
                out.depths,
                sample.gt_depths,
                alignment=cfg.eval.depth_alignment,
            )
        )
    if sample.gt_tracks_3d is not None and out.tracks_3d is not None and out.visibility is not None:
        if sample.dataset_name.startswith("tapvid3d"):
            pred_tracks_3d_eval = (
                world_to_camera_tracks(out.tracks_3d, out.camera_poses).astype(np.float32)
                if cfg.eval.tapvid_coord_frame == "camera" and out.camera_poses is not None
                else out.tracks_3d
            )
            res.update(
                compute_tapvid3d_metrics(
                    pred_tracks_3d=pred_tracks_3d_eval,
                    pred_vis=out.visibility,
                    gt_tracks_3d=sample.gt_tracks_3d,
                    gt_vis=sample.gt_visibs,
                    query_frames=sample.query_frames,
                    alignment=cfg.eval.tapvid_alignment,
                )
            )
            if sample.intrinsics is not None:
                res.update(
                    compute_tapvid3d_official_metrics(
                        pred_tracks_3d=pred_tracks_3d_eval,
                        pred_vis=out.visibility,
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
                        pred_tracks_3d=pred_tracks_3d_eval,
                        pred_vis=out.visibility,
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
            pred_tracks_3d_eval = out.tracks_3d
            res.update(
                compute_pointodyssey_metrics(
                    pred_tracks_2d=out.tracks_2d,
                    pred_tracks_3d=pred_tracks_3d_eval,
                    pred_vis=out.visibility,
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
                pred_tracks_3d=pred_tracks_3d_eval,
                pred_vis=out.visibility,
                gt_tracks_3d=sample.gt_tracks_3d,
                gt_vis=sample.gt_visibs,
                query_frames=sample.query_frames,
                min_occl_frames=cfg.eval.min_long_occlusion_frames,
                alignment=cfg.eval.tapvid_alignment,
            )
        )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AsymStream-Pi4 or baseline on a benchmark")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--dataset",
        required=True,
        help="pointodyssey|tapvid3d|tapvid3d_adt|tapvid3d_pstudio|tapvid3d_drivetrack|tum_dynamics|tum_long|bonn|sintel|long3d",
    )
    parser.add_argument("--split", default="test", help="Split for PointOdyssey (sample|val|test)")
    parser.add_argument("--data-root", default=str(ROOT / "data"))
    parser.add_argument("--max-seqs", type=int, default=None)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    ds = build_dataset(args.dataset, Path(args.data_root), cfg, split=args.split)
    if len(ds) == 0:
        raise FileNotFoundError(f"Dataset '{args.dataset}' (split={args.split}) is empty under {args.data_root}")

    pipe = build_pipeline(cfg)
    seq_results: Dict[str, Any] = {}
    eff_items = []
    limit = len(ds) if args.max_seqs is None else min(len(ds), args.max_seqs)

    for idx in range(limit):
        sample = ds[idx]
        out = pipe.run(
            sample.rgb_tensor,
            query_points_2d=sample.query_points_2d,
            query_frames=sample.query_frames,
        )
        seq_len_t = int(sample.rgb_tensor.shape[0])
        metrics = evaluate_sample(sample, out, cfg)
        seq_results[sample.seq_name] = metrics
        eff_items.append(
            (
                seq_len_t,
                SimpleNamespace(
                    peak_vram_gib=out.peak_vram_gib,
                    fps=out.fps,
                    oom_triggered=out.oom_triggered,
                ),
            )
        )
        print(f"[{idx + 1}/{limit}] {sample.seq_name}: {metrics}", flush=True)
        del sample, out
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Aggregate numeric means across non-OOM sequences
    summary: Dict[str, Any] = {
        "method": cfg.name,
        "dataset": args.dataset,
        "split": args.split,
        **compute_run_provenance(cfg),
    }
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

    print("\n=== Summary ===")
    print(format_markdown_table([summary]))
    save_eval_results(
        Path(cfg.output_dir) / args.dataset,
        f"{cfg.name}_{args.dataset}_{args.split}",
        [summary],
        seq_results,
    )


if __name__ == "__main__":
    main()
