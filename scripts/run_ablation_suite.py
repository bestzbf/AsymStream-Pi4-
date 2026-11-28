#!/usr/bin/env python3
"""Run Row 0 - Row 6 ablation suite across benchmarks and emit combined paper tables."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List
import json

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.evaluation.reporting import format_markdown_table, save_eval_results


DEFAULT_ROWS = [
    "configs/ablations/row0_full_joint.yaml",
    "configs/ablations/row1_stride.yaml",
    "configs/ablations/row2_naive_chunk.yaml",
    "configs/ablations/row3_masked_sim3.yaml",
    "configs/ablations/row4_hybrid_window.yaml",
    "configs/ablations/row5_asymstream_tier1.yaml",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full AsymStream-Pi4 ablation suite")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--configs", nargs="+", default=DEFAULT_ROWS)
    parser.add_argument("--max-seqs", type=int, default=None)
    parser.add_argument("--output-dir", default=str(ROOT / "outputs/ablation_suite"))
    args = parser.parse_args()

    combined_rows: List[Dict[str, Any]] = []
    for cfg_rel in args.configs:
        cfg_path = ROOT / cfg_rel if not Path(cfg_rel).is_absolute() else Path(cfg_rel)
        cmd = [
            sys.executable,
            str(ROOT / "scripts/run_eval.py"),
            "--config",
            str(cfg_path),
            "--dataset",
            args.dataset,
            "--split",
            args.split,
        ]
        if args.max_seqs is not None:
            cmd.extend(["--max-seqs", str(args.max_seqs)])
        print(f"=== Running {cfg_path.name} ===", flush=True)
        subprocess.run(cmd, check=True)

        # Collect generated summary JSON
        name = cfg_path.stem
        out_json = ROOT / "outputs" / args.dataset / f"{name}_{args.dataset}_{args.split}_results.json"
        if out_json.is_file():
            with out_json.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            combined_rows.extend(data.get("summary", []))

    print("\n=== Combined Ablation Table ===")
    print(format_markdown_table(combined_rows))
    save_eval_results(
        args.output_dir,
        f"ablation_{args.dataset}_{args.split}",
        combined_rows,
        {"rows": combined_rows},
    )


if __name__ == "__main__":
    main()
