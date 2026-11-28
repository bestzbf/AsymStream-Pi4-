#!/usr/bin/env python3
"""Select the winning Tier-1 config from Phase-1 fast shootout and emit row6c YAML."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.evaluation.reporting import format_markdown_table

DEFAULT_CANDIDATES = [
    "row5_asymstream_tier1",
    "row5b_asymstream_gcr",
    "row5c_asymstream_gcr_trajbank",
    "row5d_asymstream_wave1_gcr_2pass",
    "row5e_asymstream_wave2_salad_fast",
    "row5f_asymstream_wave3_trackon2",
]


def _load_summary(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    rows = data.get("summary", [])
    return rows[0] if rows else None


def select_best_tier1(
    outputs_dir: Path,
    configs_dir: Path,
    out_txt: Path,
    out_yaml: Path,
    candidates: Optional[List[str]] = None,
) -> str:
    """Rank Tier-1 candidates across PO-sample, TUM, Bonn, and optional PStudio."""
    names = candidates or DEFAULT_CANDIDATES
    metrics_by_cand: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for name in names:
        metrics_by_cand[name] = {
            "po_sample": _load_summary(outputs_dir / "pointodyssey" / f"{name}_pointodyssey_sample_results.json") or {},
            "tum": _load_summary(outputs_dir / "tum_dynamics" / f"{name}_tum_dynamics_test_results.json") or {},
            "bonn": _load_summary(outputs_dir / "bonn" / f"{name}_bonn_test_results.json") or {},
            "pstudio": _load_summary(outputs_dir / "tapvid3d_pstudio" / f"{name}_tapvid3d_pstudio_test_results.json") or {},
        }

    baseline_po = metrics_by_cand.get("row5_asymstream_tier1", {}).get("po_sample", {})
    base_aj = float(baseline_po.get("aj_3d", 0.0) or 0.0)

    def _collect_vals(ds_key: str, metric: str) -> List[float]:
        vals = []
        for n in names:
            v = metrics_by_cand[n][ds_key].get(metric)
            if isinstance(v, (int, float)):
                vals.append(float(v))
        return vals

    def _norm_high(val: Optional[float], all_vals: List[float]) -> float:
        if val is None or not all_vals:
            return 0.0
        lo, hi = min(all_vals), max(all_vals)
        return (float(val) - lo) / (hi - lo) if hi > lo + 1e-9 else 0.5

    def _norm_low(val: Optional[float], all_vals: List[float]) -> float:
        if val is None or not all_vals:
            return 0.0
        lo, hi = min(all_vals), max(all_vals)
        return (hi - float(val)) / (hi - lo) if hi > lo + 1e-9 else 0.5

    po_aj_all = _collect_vals("po_sample", "aj_3d")
    po_re_all = _collect_vals("po_sample", "aj_3d_reapp")
    tum_ate_all = _collect_vals("tum", "ate_rmse")
    tum_rel_all = _collect_vals("tum", "abs_rel")
    bonn_ate_all = _collect_vals("bonn", "ate_rmse")
    bonn_rel_all = _collect_vals("bonn", "abs_rel")
    pst_aj_all = _collect_vals("pstudio", "aj_3d")

    scored_rows: List[Dict[str, Any]] = []
    best_name = "row5_asymstream_tier1"
    best_score = -1e9

    for name in names:
        m = metrics_by_cand[name]
        has_any = any(bool(m[k]) for k in m)
        if not has_any:
            continue

        oom_bad = any(float(m[k].get("oom_rate", 0.0) or 0.0) > 0.0 for k in m if m[k])
        po_aj = m["po_sample"].get("aj_3d")
        regressed = (
            base_aj > 0.0
            and isinstance(po_aj, (int, float))
            and float(po_aj) < 0.85 * base_aj
        )

        # Normalized composite score across geometry & tracking
        weights_terms = []
        if isinstance(po_aj, (int, float)):
            weights_terms.append((0.30, _norm_high(po_aj, po_aj_all)))
        if isinstance(m["po_sample"].get("aj_3d_reapp"), (int, float)):
            weights_terms.append((0.20, _norm_high(m["po_sample"].get("aj_3d_reapp"), po_re_all)))
        if isinstance(m["tum"].get("ate_rmse"), (int, float)):
            weights_terms.append((0.15, _norm_low(m["tum"].get("ate_rmse"), tum_ate_all)))
        if isinstance(m["tum"].get("abs_rel"), (int, float)):
            weights_terms.append((0.10, _norm_low(m["tum"].get("abs_rel"), tum_rel_all)))
        if isinstance(m["bonn"].get("ate_rmse"), (int, float)):
            weights_terms.append((0.15, _norm_low(m["bonn"].get("ate_rmse"), bonn_ate_all)))
        if isinstance(m["bonn"].get("abs_rel"), (int, float)):
            weights_terms.append((0.10, _norm_low(m["bonn"].get("abs_rel"), bonn_rel_all)))
        if isinstance(m["pstudio"].get("aj_3d"), (int, float)):
            weights_terms.append((0.25, _norm_high(m["pstudio"].get("aj_3d"), pst_aj_all)))

        w_sum = sum(w for w, _ in weights_terms)
        score = (sum(w * v for w, v in weights_terms) / w_sum) if w_sum > 0 else 0.0
        vetoed = oom_bad or regressed
        if vetoed:
            score -= 10.0

        scored_rows.append(
            {
                "method": name,
                "score": round(score, 4),
                "vetoed": vetoed,
                "po_aj3d": po_aj,
                "po_reapp": m["po_sample"].get("aj_3d_reapp"),
                "tum_ate": m["tum"].get("ate_rmse"),
                "tum_rel": m["tum"].get("abs_rel"),
                "bonn_ate": m["bonn"].get("ate_rmse"),
                "bonn_rel": m["bonn"].get("abs_rel"),
                "pstudio_aj3d": m["pstudio"].get("aj_3d"),
            }
        )
        if not vetoed and score > best_score:
            best_score = score
            best_name = name

    best_yaml = f"{best_name}.yaml"
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(best_yaml + "\n", encoding="utf-8")

    # Emit row6c combining winning Tier-1 config + trained GatedDeltaNet Tier-2 checkpoint
    row6c_cfg = {
        "base": best_yaml,
        "name": "row6c_asymstream_best_tier1_deltanet",
        "ssm_refiner": {
            "enabled": True,
            "use_spatial_n2n": True,
            "causal": True,
            "use_gated_deltanet": True,
            "deltanet_num_heads": 4,
            "deltanet_head_dim": 16,
            "enable_ego_allo_decoupling": True,
            "checkpoint": str(ROOT / "checkpoints/tier2_deltanet/best.pt"),
        },
    }
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    with out_yaml.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(row6c_cfg, fh, sort_keys=False)

    print("=== Phase-1 Tier-1 Shootout Selection ===")
    if scored_rows:
        print(format_markdown_table(scored_rows))
    print(f"Winner: {best_yaml} -> wrote {out_txt} and {out_yaml}")
    return best_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Select best Tier-1 ablation config from Phase-1 results")
    parser.add_argument("--outputs-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--configs-dir", default=str(ROOT / "configs/ablations"))
    parser.add_argument("--out-txt", default=str(ROOT / "outputs/ablation_suite/best_tier1_config.txt"))
    parser.add_argument(
        "--out-yaml",
        default=str(ROOT / "configs/ablations/row6c_asymstream_best_tier1_deltanet.yaml"),
    )
    args = parser.parse_args()
    select_best_tier1(
        outputs_dir=Path(args.outputs_dir),
        configs_dir=Path(args.configs_dir),
        out_txt=Path(args.out_txt),
        out_yaml=Path(args.out_yaml),
    )


if __name__ == "__main__":
    main()
