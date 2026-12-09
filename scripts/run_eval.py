#!/usr/bin/env python3
"""Run unified evaluation on PointOdyssey, TAPVid-3D, TUM, Bonn, Sintel, or Long3D."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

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
from asymstream_pi4.models import CrossChunkDualStateSSMRefiner, LatentRecurrentCrossChunkAdapter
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
        minival = False
        if subset is not None and subset.endswith("_minival"):
            subset = subset[: -len("_minival")]
            minival = True
        return TAPVid3DDataset(
            data_root / "tapvid3d",
            subset=subset,
            query_mode=cfg.eval.tapvid_query_mode,
            max_size=ms,
            max_frames=mf,
            minival=minival,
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
    """Compute SHA-256 fingerprints of config and trainable checkpoints for strict reproducibility."""
    prov: Dict[str, str] = {
        "config_sha256": hashlib.sha256(
            json.dumps(cfg.to_dict(), sort_keys=True, default=str).encode("utf-8")
        ).hexdigest(),
    }
    if cfg.ssm_refiner.enabled and cfg.ssm_refiner.checkpoint:
        ckpt_path = Path(cfg.ssm_refiner.checkpoint)
        if ckpt_path.is_file():
            prov["tier2_checkpoint_sha256"] = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    if cfg.latent_adapter.enabled and cfg.latent_adapter.checkpoint:
        la_path = Path(cfg.latent_adapter.checkpoint)
        if la_path.is_file():
            prov["latent_adapter_checkpoint_sha256"] = hashlib.sha256(la_path.read_bytes()).hexdigest()
    if cfg.sim3.neural_factor_enabled and cfg.sim3.neural_factor_checkpoint:
        nf_path = Path(cfg.sim3.neural_factor_checkpoint)
        if nf_path.is_file():
            prov["neural_factor_checkpoint_sha256"] = hashlib.sha256(nf_path.read_bytes()).hexdigest()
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
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and isinstance(state.get("ssm_refiner_cfg"), dict):
        saved_cfg = state["ssm_refiner_cfg"]
        for attr in (
            "hidden_dim",
            "num_layers",
            "state_dim",
            "use_spatial_n2n",
            "n2n_k_neighbors",
            "num_virtual_tracks",
            "causal",
            "use_propagated_zbuf",
            "scale_invariant_v2",
            "bidirectional",
            "stream_overlap",
            "vis_res_max",
            "vis_res_temp",
            "vis_prior_bias",
            "delta_res_max",
            "zbuf_rel_tau",
        ):
            if attr in saved_cfg:
                setattr(cfg.ssm_refiner, attr, saved_cfg[attr])
    ssm_refiner = CrossChunkDualStateSSMRefiner(cfg.ssm_refiner).to(device).eval()
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    ssm_refiner.load_state_dict(sd, strict=True)
    return ssm_refiner


def load_latent_adapter_strict(
    cfg: ExperimentConfig, device: str = "cuda"
) -> LatentRecurrentCrossChunkAdapter:
    """Instantiate and strictly load Route B LatentAdapter weights; fail loud if checkpoint is missing."""
    if not cfg.latent_adapter.checkpoint:
        raise ValueError(
            "latent_adapter.enabled=True requires an explicit latent_adapter.checkpoint path; "
            "refusing to run an uninitialized latent adapter."
        )
    ckpt_path = Path(cfg.latent_adapter.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"LatentAdapter checkpoint not found: {ckpt_path}. "
            "Refusing to silently fall back to random initialization."
        )
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and isinstance(state.get("latent_adapter_cfg"), dict):
        saved_cfg = state["latent_adapter_cfg"]
        for attr in (
            "num_slots",
            "mem_dim",
            "num_heads",
            "start_loop",
            "end_loop",
            "spatial_grid_pool",
            "residual_scale_max",
        ):
            if attr in saved_cfg:
                setattr(cfg.latent_adapter, attr, saved_cfg[attr])
    la = LatentRecurrentCrossChunkAdapter(cfg.latent_adapter).to(device).eval()
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    la.load_state_dict(sd, strict=True)
    return la


def build_pipeline(cfg: ExperimentConfig):
    from pi4 import Pi4

    model = Pi4.from_pretrained(cfg.weights_path).cuda().eval()
    adapter = FrozenPi4Adapter(model, cfg.asym_kv)

    ssm_refiner = load_tier2_refiner_strict(cfg, device="cuda") if cfg.ssm_refiner.enabled else None
    latent_adapter = (
        load_latent_adapter_strict(cfg, device="cuda") if cfg.latent_adapter.enabled else None
    )

    if cfg.method == "full_joint":
        return FullJointPi4Pipeline(adapter, cfg)
    if cfg.method == "stride_subsample":
        return StrideSubsamplePi4Pipeline(adapter, cfg)
    if cfg.method == "naive_chunk":
        return NaiveChunkPi4Pipeline(adapter, cfg)
    return AsymStreamPi4Pipeline(
        adapter, cfg, ssm_refiner=ssm_refiner, latent_adapter=latent_adapter
    )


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


def aggregate_eval_summary(
    seq_results: Dict[str, Any],
    cfg: ExperimentConfig,
    dataset: str,
    split: str,
) -> Dict[str, Any]:
    """Aggregate per-sequence metrics and efficiency statistics into a single summary dict."""
    summary: Dict[str, Any] = {
        "method": cfg.name,
        "dataset": dataset,
        "split": split,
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

    eff_items = [
        (
            int(m.get("T", 0)),
            SimpleNamespace(
                peak_vram_gib=float(m.get("peak_vram_gib", 0.0)),
                fps=float(m.get("fps", 0.0)),
                oom_triggered=bool(m.get("oom", False)),
            ),
        )
        for m in seq_results.values()
    ]
    summary.update(summarize_efficiency(eff_items))
    return summary


def merge_eval_shards(
    output_dir: Path,
    cfg: ExperimentConfig,
    dataset: str,
    split: str,
    num_shards: int,
    cleanup_shards: bool = False,
) -> Path:
    """Merge round-robin shard result JSONs into the canonical single-file evaluation output."""
    if num_shards < 2:
        raise ValueError(f"num_shards must be >= 2 for merging, got {num_shards}")
    ds_dir = Path(output_dir) / dataset
    base_name = f"{cfg.name}_{dataset}_{split}"
    merged_seq: Dict[str, Any] = {}
    shard_files: List[Path] = []
    expected_sha: Optional[str] = None

    for shard_idx in range(num_shards):
        shard_stem = f"{base_name}_shard{shard_idx}of{num_shards}"
        jf = ds_dir / f"{shard_stem}_results.json"
        if not jf.is_file():
            raise FileNotFoundError(f"Missing shard result file: {jf}")
        payload = json.loads(jf.read_text(encoding="utf-8"))
        summary_list = payload.get("summary", [])
        if summary_list and isinstance(summary_list, list):
            sha = summary_list[0].get("config_sha256")
            if expected_sha is None:
                expected_sha = sha
            elif sha != expected_sha:
                raise ValueError(
                    f"Config SHA mismatch across shards ({jf.name}: {sha} != {expected_sha})"
                )
        per_seq = payload.get("per_sequence", {})
        overlap = set(merged_seq) & set(per_seq)
        if overlap:
            raise ValueError(f"Duplicate sequences across shards in {jf.name}: {sorted(overlap)[:5]}")
        merged_seq.update(per_seq)
        shard_files.append(jf)

    ordered_seq = {k: merged_seq[k] for k in sorted(merged_seq)}
    summary = aggregate_eval_summary(ordered_seq, cfg, dataset, split)
    out_json = save_eval_results(ds_dir, base_name, [summary], ordered_seq)
    if cleanup_shards:
        for jf in shard_files:
            stem = jf.name[: -len("_results.json")]
            for suffix in ("_results.json", "_table.md", "_table.tex"):
                (ds_dir / f"{stem}{suffix}").unlink(missing_ok=True)
    return out_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AsymStream-Pi4 or baseline on a benchmark")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--dataset",
        required=True,
        help="pointodyssey|tapvid3d|tapvid3d_adt|tapvid3d_pstudio|tapvid3d_pstudio_minival|tapvid3d_adt_minival|tapvid3d_drivetrack|tapvid3d_drivetrack_minival|tum_dynamics|tum_long|bonn|sintel|long3d",
    )
    parser.add_argument("--split", default="test", help="Split for PointOdyssey (sample|val|test)")
    parser.add_argument("--data-root", default=str(ROOT / "data"))
    parser.add_argument("--max-seqs", type=int, default=None)
    parser.add_argument("--shard-idx", type=int, default=0, help="0-based shard index for parallel GPU evaluation")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of round-robin shards")
    parser.add_argument(
        "--merge-shards",
        type=int,
        default=0,
        help="If >=2, merge existing shard results into the canonical output without running inference",
    )
    parser.add_argument("--cleanup-shards", action="store_true", help="Remove shard files after successful merge")
    parser.add_argument(
        "--fast-tracker",
        action="store_true",
        help="Enable GPU-resident Pi4 tracker buffers + persistent BF16 tracker weights & DINO map cache",
    )
    parser.add_argument(
        "--fast-tracker-chunk",
        type=int,
        default=256,
        choices=(64, 256, 1024),
        help="Temporal microbatch size for TrackingHead._framewise under --fast-tracker",
    )
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    if args.num_shards < 1 or not (0 <= args.shard_idx < args.num_shards):
        parser.error(f"Invalid shard specification: shard_idx={args.shard_idx}, num_shards={args.num_shards}")

    cfg = load_config(args.config, overrides=args.override)
    if args.fast_tracker:
        cfg.asym_kv.tracker_window_on_gpu = True

    if args.merge_shards >= 2:
        merged = merge_eval_shards(
            Path(cfg.output_dir),
            cfg,
            args.dataset,
            args.split,
            num_shards=args.merge_shards,
            cleanup_shards=args.cleanup_shards,
        )
        payload = json.loads(merged.read_text(encoding="utf-8"))
        print(f"\n=== Merged {args.merge_shards} shards ({len(payload['per_sequence'])} seqs) -> {merged} ===")
        print(format_markdown_table(payload["summary"]))
        return

    ds = build_dataset(args.dataset, Path(args.data_root), cfg, split=args.split)
    if len(ds) == 0:
        raise FileNotFoundError(f"Dataset '{args.dataset}' (split={args.split}) is empty under {args.data_root}")

    pipe = build_pipeline(cfg)
    seq_results: Dict[str, Any] = {}
    limit = len(ds) if args.max_seqs is None else min(len(ds), args.max_seqs)
    selected_indices = [idx for idx in range(limit) if idx % args.num_shards == args.shard_idx]

    if args.fast_tracker:
        from experiments_benchmark.compat.b200_fast_tracker import fast_tracker

        ctx = fast_tracker(pipe, temporal_chunk=args.fast_tracker_chunk)
    else:
        ctx = nullcontext()

    with ctx:
        for local_pos, idx in enumerate(selected_indices, start=1):
            sample = ds[idx]
            out = pipe.run(
                sample.rgb_tensor,
                query_points_2d=sample.query_points_2d,
                query_frames=sample.query_frames,
            )
            metrics = evaluate_sample(sample, out, cfg)
            seq_results[sample.seq_name] = metrics
            shard_tag = f" [shard {args.shard_idx}/{args.num_shards}]" if args.num_shards > 1 else ""
            print(f"[{local_pos}/{len(selected_indices)}]{shard_tag} {sample.seq_name}: {metrics}", flush=True)
            del sample, out
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = aggregate_eval_summary(seq_results, cfg, args.dataset, args.split)
    print("\n=== Summary ===")
    print(format_markdown_table([summary]))
    run_name = f"{cfg.name}_{args.dataset}_{args.split}"
    if args.num_shards > 1:
        run_name = f"{run_name}_shard{args.shard_idx}of{args.num_shards}"
    save_eval_results(
        Path(cfg.output_dir) / args.dataset,
        run_name,
        [summary],
        seq_results,
    )


if __name__ == "__main__":
    main()
