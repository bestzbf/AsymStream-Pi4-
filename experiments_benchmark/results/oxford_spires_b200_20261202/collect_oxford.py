"""Collect route receipts using the official Oxford micro-AUC aggregation."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics

from run_oxford import METHODS, OFFICIAL_COMMIT, load_official, read_json


def input_identity(row):
    return (
        hashlib.sha256(json.dumps(row["raw_ids"]).encode()).hexdigest(),
        hashlib.sha256(json.dumps(row["image_sha256"]).encode()).hexdigest(),
    )


def collect(plan, receipt_root, aggregate):
    proto = plan["protocol"]
    out = dict(official_scorer_revision=OFFICIAL_COMMIT, plan_id=plan["plan_id"],
               protocol=proto, methods={})
    for method in METHODS:
        method_out = out["methods"][method] = dict(scenes=[], pending=[])
        scores = []
        for row in plan["scenes"]:
            path = receipt_root / method / row["name"] / "result.json"
            if not path.is_file():
                method_out["pending"].append(row["name"])
                continue
            report = read_json(path)
            expected = (method, row["name"], plan["plan_id"], proto["name"], len(row["raw_ids"]), *input_identity(row))
            actual = (report["method"], report["scene"], report["plan_id"], report["protocol"],
                      report["frame_count"], report["raw_ids_sha256"], report["input_sha256"])
            if expected != actual or report["official_scorer_revision"] != OFFICIAL_COMMIT:
                raise ValueError(f"Route identity or scorer differs from frozen plan: {path}")
            method_out["scenes"].append(report)
            if report["status"] == "scored":
                receipts = report["model"]
                model_id = {k: v for k, v in receipts.items() if k not in {"num_chunks", "full_rgb_frames", "persistent_raw_ids"}}
                model_id["depth_enabled"] = proto["kind"] == "dense"
                scores.append(dict(scene=report["scene"], plan_id=plan["plan_id"], protocol=proto["name"],
                                   model=model_id, metrics=report["metrics"],
                                   inference_source_sha256=report["adapter_sha256"],
                                   scorer_source_sha256=OFFICIAL_COMMIT,
                                   scorer_versions=report["scorer_versions"]))
        method_out["aggregate"] = aggregate(plan, scores)
        method_out["scored"] = len(scores)
        method_out["cuda_oom"] = sum(r["status"] == "cuda_oom" for r in method_out["scenes"])
        method_out["needs_retry"] = [r["scene"] for r in method_out["scenes"] if r["status"] not in {"scored", "cuda_oom"}]
        if scores:
            scored_rows = [r for r in method_out["scenes"] if r["status"] == "scored"]
            method_out["resources_on_scored_routes"] = {
                "peak_vram_allocated_gib": max(r["vram_peak_allocated_gib"] for r in scored_rows),
                "peak_vram_reserved_gib": max(r["vram_peak_reserved_gib"] for r in scored_rows),
                "median_first_prediction_seconds": statistics.median(r["first_prediction_seconds"] for r in scored_rows),
                "median_final_inference_seconds": statistics.median(r["final_inference_seconds"] for r in scored_rows),
                "sum_prediction_wall_seconds": sum(r["seconds_through_prediction_save"] for r in scored_rows),
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lingbot-source", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--receipts", required=True, type=Path,
                        help="Directory containing <method>/<scene>/result.json")
    args = parser.parse_args()
    upstream = load_official(args.lingbot_source.resolve())
    from benchmark.evaluate import aggregate
    result = collect(upstream.load_plan(args.plan), args.receipts, aggregate)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
