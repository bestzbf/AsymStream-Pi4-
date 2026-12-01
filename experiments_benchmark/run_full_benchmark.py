"""Score every scene listed in a frozen benchmark manifest, with one visible GPU."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import torch

from run_matched_baseline import (
    ADAPTERS,
    ExperimentConfig,
    build_dataset,
    digest,
    evaluate_external_sequence,
    sequence_names,
    validate_prediction,
)
from asymstream_pi4.config import load_config
from matched_baseline_adapters import asymstream_tier1, build_tier1_pipeline
from run_eval import evaluate_sample


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def dataset_names(dataset):
    if hasattr(dataset, "seq_dirs"):
        return [path.name for path in dataset.seq_dirs]
    return sequence_names(dataset)


def scoring_protocol(cfg):
    return {
        "rgb_long_edge": cfg.window.max_size,
        "all_frames": cfg.max_frames is None,
        "pose_alignment": cfg.eval.pose_alignment,
        "depth_alignment": cfg.eval.depth_alignment,
        "tapvid_query_mode": cfg.eval.tapvid_query_mode,
        "tapvid_alignment": cfg.eval.tapvid_alignment,
        "tapvid_coordinate_frame": cfg.eval.tapvid_coord_frame,
    }


def matched_original(path, dataset, split, method, protocol):
    if path is None or dataset == "pointodyssey":
        return {}
    aggregate = json.loads(path.read_text())
    records = [r for r in aggregate["results"] if r["method"] == method and r["dataset"] == dataset
               and r["split"] == split and r["protocol"] == protocol and "B200" in r["gpu"]
               and r["torch"] == torch.__version__]
    if len(records) > 1:
        raise ValueError("Archive contains duplicate matched records")
    return {row["seq"]: row for record in records for row in record["per_sequence"] if not row["oom"]}


def sample_identity(sample):
    annotations = [sample.gt_poses_c2w, sample.gt_depths, sample.gt_tracks_3d, sample.gt_visibs]
    if sample.dataset_name == "pointodyssey":
        annotations.extend([sample.gt_tracks_2d, sample.gt_valids])
    return {
        "seq": sample.seq_name,
        "T": len(sample.rgb_tensor),
        "input_sha256": digest(sample.rgb_tensor, sample.query_points_2d, sample.query_frames),
        "gt_sha256": digest(None, *annotations),
        "input_hw": list(sample.rgb_tensor.shape[-2:]),
    }


def score_sample(sample, infer, config, native, pass_queries, scratch):
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.monotonic()
    try:
        with torch.no_grad():
            if native:
                output = infer(sample.rgb_tensor, query_points_2d=sample.query_points_2d,
                               query_frames=sample.query_frames)
            else:
                args_xy = sample.query_points_2d if pass_queries else None
                args_t = sample.query_frames if pass_queries else None
                output = infer(sample.rgb_tensor, args_xy, args_t)
        torch.cuda.synchronize()
    except torch.OutOfMemoryError:
        return {"oom": True, "seconds": time.monotonic() - start,
                "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30}
    elapsed = time.monotonic() - start
    if native:
        metrics = evaluate_sample(sample, output, config)
    else:
        validate_prediction(sample, output)
        with tempfile.TemporaryDirectory(prefix="pred-", dir=scratch) as folder:
            prediction = Path(folder) / "pred.npz"
            np.savez(prediction, **output, fps=len(sample.rgb_tensor) / max(elapsed, 1e-6),
                     peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30, oom=False)
            metrics, _ = evaluate_external_sequence(sample, prediction, config)
        metrics.update({key: output[key] for key in ("cache_eviction_calls", "cache_tokens_removed") if key in output})
    return {**metrics, "seconds": elapsed}


def cleaned(row):
    out = {}
    for key, value in row.items():
        if isinstance(value, np.generic):
            value = value.item()
        out[key] = None if isinstance(value, float) and not math.isfinite(value) else value
    return out


def run(args):
    manifest_raw = args.manifest.read_bytes()
    scope = json.loads(manifest_raw)
    dataset_name, split, names = scope["dataset"], scope["split"], scope["sequences"]
    if not names or len(set(names)) != len(names) or len(names) != scope["num_sequences"]:
        raise ValueError("Expected a nonempty, exact scene list in the manifest")
    if not args.verify_scope and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise ValueError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    tapvid = dataset_name.startswith("tapvid3d_")
    is_pointodyssey = dataset_name == "pointodyssey"
    is_tracker = args.method.startswith("omega-")
    is_asymstream = args.method.startswith("asymstream-")
    native = is_pointodyssey and is_asymstream
    if not is_asymstream and (args.pi4_source or args.tracker_window_on_gpu or args.config or args.tier2_checkpoint):
        raise ValueError("AsymStream config, checkpoint, and Pi4 tracking storage options are scoped to asymstream-*")
    if is_tracker and not (tapvid or is_pointodyssey):
        raise ValueError("The VGGT-Ω tracker adapters require TAPVid-3D or PointOdyssey")
    if tapvid and not (is_asymstream or is_tracker):
        raise ValueError("Select a method with TAPVid-3D track and visibility outputs")
    pass_queries = tapvid or (is_pointodyssey and is_tracker)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.enable_cudnn_sdp(False)

    repo = Path(__file__).resolve().parents[1]
    method_default_cfg = {
        "asymstream-tier1": repo / "configs/ablations/row5_asymstream_tier1.yaml",
        "asymstream-row5g": repo / "configs/ablations/row5g_asymstream_pose_gcr.yaml",
        "asymstream-row6d": repo / "configs/ablations/row6d_asymstream_gcr_ssm.yaml",
    }
    use_explicit_cfg = args.config is not None or args.method in {"asymstream-row5g", "asymstream-row6d"}
    if native or use_explicit_cfg:
        cfg_path = args.config.resolve() if args.config is not None else method_default_cfg[args.method]
        config = load_config(cfg_path)
        config.weights_path = str(args.asset_root.resolve() / "weights/pi4/model.safetensors")
        if args.tier2_checkpoint is not None:
            config.ssm_refiner.checkpoint = str(args.tier2_checkpoint.resolve())
        if config.ssm_refiner.enabled:
            if not config.ssm_refiner.checkpoint or not Path(config.ssm_refiner.checkpoint).is_file():
                raise FileNotFoundError(
                    f"Tier-2 SSM checkpoint missing for {args.method}: {config.ssm_refiner.checkpoint}. "
                    "Pass --tier2-checkpoint <path> explicitly."
                )
    else:
        config = ExperimentConfig()
    config.window.max_size = 512
    config.max_frames = None
    config.asym_kv.tracker_window_on_gpu = args.tracker_window_on_gpu
    protocol = scoring_protocol(config)
    dataset = build_dataset(dataset_name, args.data_root, config, split=split)
    indexes = {name: i for i, name in enumerate(dataset_names(dataset))}
    if set(indexes) != set(names):
        absent = sorted(set(names) - indexes.keys())[:8]
        extra = sorted(indexes.keys() - set(names))[:8]
        raise ValueError(f"Dataset differs from frozen scope (missing {absent}, extra {extra})")
    if args.verify_scope:
        print(f"Verified {dataset_name}/{split}: {len(names)} scenes via the project loader")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    config_sha = hashlib.sha256(json.dumps(asdict(config), sort_keys=True, default=str).encode()).hexdigest()
    plan = {"schema": "asymstream-full-scene-eval-v1", "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
            "config_sha256": config_sha,
            "method": args.method, "dataset": dataset_name, "split": split, "protocol": protocol,
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    if config.ssm_refiner.enabled and config.ssm_refiner.checkpoint:
        plan["tier2_checkpoint_sha256"] = hashlib.sha256(Path(config.ssm_refiner.checkpoint).read_bytes()).hexdigest()
    revision = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
    ) if (repo / ".git").exists() else None
    if revision is not None and revision.returncode == 0:
        plan["source_revision"] = revision.stdout.strip()
    if args.tracker_window_on_gpu:
        source = args.pi4_source or args.asset_root / "sources/pi4"
        head = source / "pi4/models/heads/tracking.py"
        plan["tracker_window_on_gpu"] = True
        plan["pi4_tracking_source_sha256"] = hashlib.sha256(head.read_bytes()).hexdigest()
    plan_path = args.output / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError("Existing output uses a different run plan")
    else:
        write_json(plan_path, plan)
    archive = {} if (args.tracker_window_on_gpu or use_explicit_cfg) else matched_original(
        args.reuse_report, dataset_name, split, args.method, protocol
    )
    infer = None
    rows = []
    for i, name in enumerate(names):
        loader_name = f"{split}/{name}" if is_pointodyssey else name
        row_path = args.output / f"{i:05d}.json"
        if row_path.exists():
            row = json.loads(row_path.read_text())
            if row["seq"] != loader_name:
                raise ValueError(f"Resume index disagrees with manifest at {row_path}")
        else:
            sample = dataset[indexes[name]]
            if sample.seq_name != loader_name:
                raise ValueError(f"Dataset returned {sample.seq_name!r} at {name!r}, expected {loader_name!r}")
            identity = sample_identity(sample)
            prior = archive.get(name)
            if prior and all(prior.get(k) == v for k, v in identity.items()):
                row = {**prior, "reused_matched_scene": True}
            else:
                if infer is None:
                    if native:
                        infer = build_tier1_pipeline(
                            args.asset_root.resolve(), config, pi4_source=args.pi4_source,
                            tracker_window_on_gpu=args.tracker_window_on_gpu,
                        ).run
                    elif is_asymstream:
                        infer, _ = ADAPTERS[args.method](
                            args.asset_root.resolve(), None,
                            config=(config if use_explicit_cfg else None),
                            pi4_source=args.pi4_source,
                            tracker_window_on_gpu=args.tracker_window_on_gpu,
                        )
                    else:
                        infer, _ = ADAPTERS[args.method](args.asset_root.resolve(), args.mvmc_root)
                score = score_sample(sample, infer, config, native, pass_queries, args.output)
                row = cleaned(score | identity)
            write_json(row_path, row)
            print(f"{args.method} {dataset_name}/{split} {i + 1}/{len(names)} {name} "
                  f"oom={row['oom']} reused={bool(row.get('reused_matched_scene'))}", flush=True)
            del sample
            gc.collect()
            torch.cuda.empty_cache()
        rows.append(row)
    scored = [row for row in rows if not row["oom"]]
    metric_keys = set.intersection(*(set(row) for row in scored)) if scored else set()
    excluded = {"T", "oom", "num_chunks", "input_hw", "seconds", "reused_matched_scene"}
    means = {k: sum(row[k] for row in scored) / len(scored) for k in sorted(metric_keys - excluded)
             if all(type(row[k]) in {int, float} for row in scored)}
    report = plan | {"source_scope": scope, "num_sequences": len(rows), "num_scored": len(scored),
                     "num_oom": len(rows) - len(scored), "total_frames": sum(row["T"] for row in rows),
                     "means": means, "per_sequence": rows}
    write_json(args.output / "results.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--method", choices=ADAPTERS, default="asymstream-tier1")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--asset-root", required=True, type=Path)
    parser.add_argument("--mvmc-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reuse-report", type=Path)
    parser.add_argument("--verify-scope", action="store_true", help="Check the dataset manifest through the loader on CPU")
    parser.add_argument("--pi4-source", type=Path)
    parser.add_argument("--tracker-window-on-gpu", action="store_true")
    parser.add_argument("--config", type=Path, help="Optional explicit AsymStream YAML config override")
    parser.add_argument("--tier2-checkpoint", type=Path, help="Optional Tier-2 SSM/DeltaNet checkpoint path")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
