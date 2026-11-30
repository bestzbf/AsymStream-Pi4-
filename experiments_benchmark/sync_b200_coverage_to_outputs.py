#!/usr/bin/env python3
"""Sync completed B200 coverage.json runs into local outputs/ and outputs_external/ without overwriting RTX 3090 runs."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.evaluation.efficiency_metrics import summarize_efficiency
from asymstream_pi4.evaluation.reporting import save_eval_results


def _build_summary_and_per_seq(run: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    raw_method = str(run["method"])
    method_name = "row5_asymstream_tier1" if raw_method == "asymstream-tier1" else raw_method
    dataset = str(run["dataset"])
    split = str(run.get("split", "test"))
    per_seq_list: List[Dict[str, Any]] = [
        dict(row) for row in run.get("per_sequence", []) if isinstance(row, dict) and "seq" in row
    ]
    per_seq_dict: Dict[str, Dict[str, Any]] = {str(row["seq"]): row for row in per_seq_list}

    summary: Dict[str, Any] = {"method": method_name, "dataset": dataset, "split": split}
    means = run.get("means") or {}
    for k, v in means.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            summary[str(k)] = float(v)

    # Fill any additional finite numeric metrics averaged across non-OOM sequences
    non_oom = [row for row in per_seq_list if not row.get("oom", False)]
    if non_oom:
        extra_keys = sorted(
            {
                k
                for row in non_oom
                for k, v in row.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            }
        )
        for k in extra_keys:
            if k in summary or k in {"oom", "seconds", "reused_matched_scene"}:
                continue
            vals = [
                float(row[k])
                for row in non_oom
                if k in row
                and isinstance(row[k], (int, float))
                and not isinstance(row[k], bool)
                and math.isfinite(float(row[k]))
            ]
            if vals:
                summary[k] = sum(vals) / len(vals)

    eff_items = [
        (
            int(row.get("T") or 0),
            SimpleNamespace(
                peak_vram_gib=float(row.get("peak_vram_gib") or 0.0),
                fps=float(row.get("fps") or 0.0),
                oom_triggered=bool(row.get("oom", False)),
            ),
        )
        for row in per_seq_list
    ]
    summary.update(summarize_efficiency(eff_items))
    return summary, per_seq_dict


def _existing_seq_count(path: Path) -> int:
    if not path.is_file():
        return -1
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        per_seq = payload.get("per_sequence", {})
        return len(per_seq) if isinstance(per_seq, dict) else 0
    except Exception:
        return 0


def sync_coverage(
    coverage_json: Path,
    native_out_dir: Path,
    external_out_dir: Path,
    dry_run: bool = False,
) -> List[Tuple[str, Path, int]]:
    """Import completed B200 runs; preserve pre-existing native RTX 3090 results."""
    cov = json.loads(coverage_json.read_text(encoding="utf-8"))
    events: List[Tuple[str, Path, int]] = []

    for run in cov.get("results", []):
        num_sequences = int(run.get("num_sequences", 0))
        num_scored = int(run.get("num_scored", 0))
        num_oom = int(run.get("num_oom", 0))
        if num_sequences <= 0 or (num_scored + num_oom) != num_sequences:
            continue

        raw_method = str(run["method"])
        is_native = raw_method == "asymstream-tier1"
        summary, per_seq_dict = _build_summary_and_per_seq(run)
        dataset = str(summary["dataset"])
        split = str(summary["split"])
        stem = f"{summary['method']}_{dataset}_{split}"
        out_dir = (native_out_dir if is_native else external_out_dir) / dataset
        out_json = out_dir / f"{stem}_results.json"

        existing_n = _existing_seq_count(out_json)
        if is_native and existing_n >= len(per_seq_dict):
            events.append(("skip_existing_native", out_json, existing_n))
            continue

        if not dry_run:
            save_eval_results(out_dir, stem, [summary], per_seq_dict)
        action = "would_write" if dry_run else "wrote"
        events.append((action, out_json, len(per_seq_dict)))

    return events


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--coverage-json",
        type=Path,
        default=ROOT / "experiments_benchmark/results/b200_full_single_gpu_20261128/coverage.json",
    )
    parser.add_argument("--native-out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--external-out", type=Path, default=ROOT / "outputs_external")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    events = sync_coverage(args.coverage_json, args.native_out, args.external_out, dry_run=args.dry_run)
    for action, path, count in events:
        print(f"[{action}] ({count} seqs) {path}")


if __name__ == "__main__":
    main()
