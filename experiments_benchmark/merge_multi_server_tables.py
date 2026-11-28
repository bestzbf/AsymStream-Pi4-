#!/usr/bin/env python3
"""Merge RTX 3090, high-VRAM server, and external baseline JSON results into unified comparison tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.evaluation.reporting import format_markdown_table, save_eval_results

_PREFERRED_PREFIXES = (
    "row0_",
    "row1_",
    "row2_",
    "row3_",
    "row4_",
    "row5_",
    "row5b_",
    "row5c_",
    "row5d_",
    "row5e_",
    "row5f_",
    "row6_",
    "row6b_",
    "row6c_",
)


def _method_sort_key(row: Dict[str, Any]) -> Tuple[int, str]:
    name = str(row.get("method", ""))
    for idx, pref in enumerate(_PREFERRED_PREFIXES):
        if name.startswith(pref):
            return (idx, name)
    return (len(_PREFERRED_PREFIXES), name)


def merge_tables(input_dirs: List[Path], output_dir: Path) -> Dict[str, Path]:
    """Scan JSON files across input_dirs and write unified tables per (dataset, split)."""
    grouped: Dict[Tuple[str, str], Dict[str, Tuple[int, Dict[str, Any]]]] = {}

    for base in input_dirs:
        if not base.exists():
            continue
        for json_file in sorted(base.rglob("*_results.json")):
            if "ablation_suite" in json_file.parts or "tier2_cache" in json_file.parts:
                continue
            try:
                payload = json.loads(json_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            summaries = payload.get("summary", [])
            per_seq = payload.get("per_sequence", {})
            n_seq = len(per_seq) if isinstance(per_seq, dict) else 0
            for row in summaries:
                ds = row.get("dataset")
                split = row.get("split")
                method = row.get("method")
                if not ds or not split or not method:
                    continue
                bucket = grouped.setdefault((str(ds), str(split)), {})
                prev = bucket.get(str(method))
                if prev is None or n_seq >= prev[0]:
                    bucket[str(method)] = (n_seq, row)

    written: Dict[str, Path] = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    for (ds, split), methods_map in sorted(grouped.items()):
        rows = [v[1] for v in methods_map.values()]
        rows.sort(key=_method_sort_key)
        stem = f"{ds}_{split}_merged"
        print(f"\n=== {stem} ({len(rows)} methods) ===")
        print(format_markdown_table(rows))
        written[stem] = save_eval_results(output_dir, stem, rows, {"rows": rows})
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge multi-server evaluation JSON results into unified tables")
    parser.add_argument(
        "--input-dirs",
        nargs="+",
        default=[
            str(ROOT / "experiments_benchmark/results/per_dataset"),
            str(ROOT / "outputs"),
            str(ROOT / "outputs_high_vram"),
            str(ROOT / "outputs_external"),
        ],
    )
    parser.add_argument("--output-dir", default=str(ROOT / "experiments_benchmark/merged_tables"))
    args = parser.parse_args()
    merge_tables([Path(p) for p in args.input_dirs], Path(args.output_dir))


if __name__ == "__main__":
    main()
