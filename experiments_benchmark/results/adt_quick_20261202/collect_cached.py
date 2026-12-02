"""Collect a complete legacy ADT-12 row from the archived B200 scene files on CPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
METRICS = ("aj_3d", "apd_3d", "oa")


def collect(run_dir, panel_path, reference_path):
    panel = json.loads(panel_path.read_bytes())
    reference = json.loads(reference_path.read_bytes())
    if hashlib.sha256(panel_path.read_bytes()).hexdigest() != reference["panel_sha256"]:
        raise ValueError("The panel changed since the archived comparison")
    plan_bytes = (run_dir / "plan.json").read_bytes()
    plan = json.loads(plan_bytes)
    method = plan["method"]
    if (
        method not in reference["results"]
        or plan["dataset"] != panel["dataset"]
        or plan["manifest_sha256"] != panel["source_manifest_sha256"]
        or plan["split"] != "test"
        or plan["protocol"] != reference["protocol"]
    ):
        raise ValueError("The archived run differs in method, dataset, scope, or evaluator configuration")
    if method == "asymstream-tier1":
        if hashlib.sha256(plan_bytes).hexdigest() != reference["tier1_plan_sha256"]:
            raise ValueError("Tier-1 plan differs from the independently validated B200 run")
    elif plan["config_sha256"] != reference["frozen_eval_config_sha256"]:
        raise ValueError("External method configuration differs from the archived comparison")
    values = []
    for item in panel["members"]:
        record = json.loads((run_dir / f"{item['index']:05d}.json").read_bytes())
        if record["oom"] or record["T"] != item["frames"] or any(
            record[k] != item[k] for k in ("seq", "input_hw", "input_sha256", "gt_sha256")
        ):
            raise ValueError(f"Invalid or mismatched scene {item['seq']}")
        scores = {k: record[k] for k in METRICS}
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in scores.values()):
            raise ValueError(f"Invalid metric in {item['seq']}")
        values.append({"seq": item["seq"], **scores})
    return {
        "panel_sha256": reference["panel_sha256"],
        "scorer": reference["scorer"],
        "method": method,
        "clips": len(values),
        "macro_percent": {k: 100 * mean(x[k] for x in values) for k in METRICS},
        "per_clip_fraction": values,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Archive directory with plan.json and numbered scene JSON files")
    args = parser.parse_args()
    print(json.dumps(collect(args.run_dir, HERE / "panel.json", HERE / "archived_scores.json"), indent=2))
