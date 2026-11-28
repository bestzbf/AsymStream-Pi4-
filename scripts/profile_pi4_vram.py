#!/usr/bin/env python3
"""Sweep video length T to profile Peak VRAM (GiB) and FPS on single RTX 3090."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.config import load_config
from asymstream_pi4.evaluation.reporting import format_markdown_table, save_eval_results
from asymstream_pi4.pi4_adapter import FrozenPi4Adapter
from asymstream_pi4.pipelines import AsymStreamPi4Pipeline, FullJointPi4Pipeline, NaiveChunkPi4Pipeline


def _build_pipeline(cfg_path: str, weights: str):
    cfg = load_config(cfg_path, overrides=[f"weights_path={weights}"])
    from pi4 import Pi4

    model = Pi4.from_pretrained(cfg.weights_path).cuda().eval()
    adapter = FrozenPi4Adapter(model, cfg.asym_kv)
    if cfg.method == "full_joint":
        return cfg, FullJointPi4Pipeline(adapter, cfg)
    if cfg.method == "naive_chunk":
        return cfg, NaiveChunkPi4Pipeline(adapter, cfg)
    return cfg, AsymStreamPi4Pipeline(adapter, cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Pi4 vs AsymStream-Pi4 VRAM scaling")
    parser.add_argument("--weights", default=str(ROOT / "checkpoints" / "pi4" / "model.safetensors"))
    parser.add_argument("--lengths", nargs="+", type=int, default=[64, 150, 300, 500, 1000, 2000])
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num-queries", type=int, default=64)
    parser.add_argument(
        "--configs",
        nargs="+",
        default=[
            str(ROOT / "configs/ablations/row0_full_joint.yaml"),
            str(ROOT / "configs/ablations/row2_naive_chunk.yaml"),
            str(ROOT / "configs/ablations/row5_asymstream_tier1.yaml"),
        ],
    )
    parser.add_argument("--output-dir", default=str(ROOT / "outputs/vram_profile"))
    args = parser.parse_args()

    rows: List[Dict[str, object]] = []
    for cfg_path in args.configs:
        cfg, pipe = _build_pipeline(cfg_path, args.weights)
        for t_len in args.lengths:
            torch.manual_seed(cfg.seed)
            imgs = torch.rand(t_len, 3, args.height, args.width, dtype=torch.float32)
            q_pts = np.stack(
                [
                    np.linspace(16, args.width - 16, args.num_queries),
                    np.linspace(16, args.height - 16, args.num_queries),
                ],
                axis=-1,
            ).astype(np.float32)
            q_frames = np.zeros(args.num_queries, dtype=np.int64)
            out = pipe.run(imgs, query_points_2d=q_pts, query_frames=q_frames)
            row = {
                "method": cfg.name,
                "T": t_len,
                "oom": out.oom_triggered,
                "peak_vram_gib": out.peak_vram_gib,
                "elapsed_sec": out.elapsed_sec,
                "fps": out.fps,
                "num_chunks": out.num_chunks,
            }
            rows.append(row)
            print(row, flush=True)
            if out.oom_triggered:
                # Skip larger T for full_joint once OOM hits
                break
        del pipe
        torch.cuda.empty_cache()

    print("\n" + format_markdown_table(rows))
    save_eval_results(args.output_dir, "vram_scaling", rows, {"rows": rows})


if __name__ == "__main__":
    main()
