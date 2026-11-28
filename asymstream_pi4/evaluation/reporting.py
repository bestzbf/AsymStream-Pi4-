"""JSON result serialization and Markdown/LaTeX paper table formatting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from tabulate import tabulate


def format_markdown_table(rows: List[Dict[str, Any]], floatfmt: str = ".4f") -> str:
    if not rows:
        return "(no results)"
    return tabulate(rows, headers="keys", tablefmt="github", floatfmt=floatfmt)


def format_latex_table(rows: List[Dict[str, Any]], floatfmt: str = ".4f") -> str:
    if not rows:
        return ""
    return tabulate(rows, headers="keys", tablefmt="latex_booktabs", floatfmt=floatfmt)


def save_eval_results(
    output_dir: str | Path,
    run_name: str,
    summary_rows: List[Dict[str, Any]],
    per_sequence: Dict[str, Any],
) -> Path:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_name": run_name,
        "summary": summary_rows,
        "per_sequence": per_sequence,
    }
    json_file = out_path / f"{run_name}_results.json"
    with json_file.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    md_file = out_path / f"{run_name}_table.md"
    with md_file.open("w", encoding="utf-8") as fh:
        fh.write(format_markdown_table(summary_rows) + "\n")

    tex_file = out_path / f"{run_name}_table.tex"
    with tex_file.open("w", encoding="utf-8") as fh:
        fh.write(format_latex_table(summary_rows) + "\n")

    return json_file
