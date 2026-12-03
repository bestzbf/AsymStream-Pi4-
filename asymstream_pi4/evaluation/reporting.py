"""JSON result serialization and Markdown/LaTeX paper table formatting."""

from __future__ import annotations

import json
import os
import tempfile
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


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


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
    _atomic_write_text(json_file, json.dumps(payload, indent=2))

    md_file = out_path / f"{run_name}_table.md"
    _atomic_write_text(md_file, format_markdown_table(summary_rows) + "\n")

    tex_file = out_path / f"{run_name}_table.tex"
    _atomic_write_text(tex_file, format_latex_table(summary_rows) + "\n")

    return json_file
