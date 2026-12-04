"""Run all frozen VGGT-Long B2 benchmarks after the verified B1 report."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

from run_vggt_long_b2 import METHOD, OfficialModel, sha256, verify_scope


OXFORD = Path("/workspace/AsymStream-Pi4/outputs_external/oxford_spires_20261202")
WORKSPACE = OXFORD.parents[1]
ASSETS = WORKSPACE / "benchmark_assets"
B2 = OXFORD / "b2"
SOURCE = OXFORD / "row5i-origin-main-62eadd5"
OUTPUT = WORKSPACE / "outputs_external/vggt_long_b2"
BENCHMARK_REVISION = "62eadd517a26965098c380413d63806ff9dbb386"
OFFICIAL_SCORER = "6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf"
TERMINAL = {"scored", "cuda_oom", "complete_with_oom"}


@dataclass(frozen=True)
class Case:
    label: str
    mode: str
    plan: Path

    @property
    def output(self) -> Path:
        return OUTPUT / self.label

    @property
    def receipt(self) -> Path:
        return self.output / ("result.json" if self.mode == "oxford" else "results.json")


def cases() -> tuple[Case, ...]:
    routes = OXFORD / "plans/routes"
    pose = Case("oxford_christ-church-05_pose", "oxford", routes / "pose/christ-church-05/plan/plan.json")
    dense = Case("oxford_christ-church-05_dense", "oxford", routes / "dense/christ-church-05/plan/plan.json")
    manifests = tuple(
        Case(name, "matched", ASSETS / "manifests" / f"{name}.json")
        for name in ("tum_long", "bonn", "tum_dynamics", "pointodyssey_test")
    )
    return (pose, *manifests, dense)  # Leave the longest CPU scorer at the end of the GPU queue.


def read(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def require(condition, message: str):
    if not condition:
        raise ValueError(message)


def write(path: Path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_status(state: str, records: dict, **details):
    write(B2 / "status.json", {
        "state": state,
        "cases": records,
        "counts": dict(Counter(item["state"] for item in records.values())),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        **details,
    })


def readiness():
    return {
        "b1": (read(OXFORD / "b1/status.json") or {}).get("phase"),
        "table": (read(OXFORD / "b1/aggregate_status.json") or {}).get("phase"),
        "weights": (read(ASSETS / "weights/vggt-long/assets_status.json") or {}).get("state"),
        "deps": (OXFORD / "toolchain/vggt-long-site/deps.ready").is_file(),
        "source": (ASSETS / "sources/vggt-long/.git").is_dir(),
    }


def verified_b1(root: Path) -> str:
    status = read(root / "status.json")
    aggregate = read(root / "aggregate_status.json")
    require(status and aggregate and status["phase"] == aggregate["phase"] == "complete",
            "B1 queue and official aggregate must both be complete")
    raw = (root / "report.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == aggregate.get("report_sha256"), "B1 report SHA-256 differs from the official receipt")
    report = json.loads(raw)
    require(report.get("official_scorer_revision") == OFFICIAL_SCORER
            and report.get("b1_status") == status
            and status.get("total") == len(status["cases"]) == 42
            and all(row.get("state") in {"scored", "cuda_oom"} for row in status["cases"].values())
            and set(report["protocols"]) == {"pose", "dense"},
            "B1 official report does not bind the complete 42-case matrix")
    methods = {"lingbot-map-v2-causal", "stable3r-bounded"}
    require(aggregate.get("incomplete") == [] and all(
        set(track.get("methods", {})) == methods
        and all(m["aggregate"]["complete"] is True and m["aggregate"]["evaluated_scenes"] == 10
                for m in track["methods"].values())
        for track in report["protocols"].values()
    ), "B1 official pose and dense tables require both baselines on all ten routes")
    return digest


def is_sha(text) -> bool:
    return isinstance(text, str) and re.fullmatch(r"[0-9a-f]{64}", text) is not None


def finite_numbers(row: dict, keys) -> bool:
    return all(type(row.get(key)) in (int, float) and math.isfinite(row[key]) for key in keys)


def validate_oxford(case: Case, result: dict, model: dict):
    plan = read(case.plan)
    protocol, scene = plan["protocol"], plan["scenes"][0]
    identity = {
        "method": METHOD,
        "scene": "christ-church-05",
        "plan_id": plan["plan_id"],
        "protocol": protocol["name"],
        "input_scope": protocol["input_scope"],
        "input_wh": protocol["input_wh"],
        "frame_count": len(scene["raw_ids"]),
        "input_sha256": hashlib.sha256(json.dumps(scene["image_sha256"]).encode()).hexdigest(),
        "raw_ids_sha256": hashlib.sha256(json.dumps(scene["raw_ids"]).encode()).hexdigest(),
        "official_scorer_revision": OFFICIAL_SCORER,
        "adapter_sha256": sha256(SOURCE / "experiments_benchmark/results/oxford_spires_b200_20261202/run_oxford.py"),
    }
    require(all(result.get(k) == v for k, v in identity.items()), f"Oxford receipt identity mismatch: {case.label}")
    if result.get("status") == "cuda_oom":
        require(finite_numbers(result, ("gpu_memory_before_mib",)) and result["gpu_memory_before_mib"] < 1024
                and bool(result.get("error")), "Oxford OOM is missing exclusive-device evidence")
        return {"state": "cuda_oom", "frames": result["frame_count"]}

    dense = protocol["kind"] == "dense"
    names = {"poses_c2w.npy", "depth.npy", "intrinsics.npy"} if dense else {"poses_c2w.npy"}
    metrics = ("cd_m", "accuracy_m", "completeness_m", "f1_pct") if dense else (
        "ate_m", "rpe_translation_m", "rpe_rotation_deg",
    )
    predictions = result.get("prediction_receipts", {})
    require(result.get("status") == "scored" and result.get("model") == model
            and set(predictions) == names and all(is_sha(v) for v in predictions.values())
            and finite_numbers(result.get("metrics", {}), metrics)
            and finite_numbers(result, ("final_inference_seconds", "vram_peak_allocated_gib")),
            f"Oxford score, model binding or prediction hashes are incomplete: {case.label}")
    return {"state": "scored", "frames": result["frame_count"]}


def validate_matched(case: Case, model: dict):
    scope = read(case.plan)
    plan = read(case.output / "plan.json")
    model_file = read(case.output / "vggt_long_model.json")
    result = read(case.receipt)
    paths = sorted(case.output.glob("[0-9][0-9][0-9][0-9][0-9].json"))
    if model_file is not None:
        require(model_file == model, f"Existing {case.label} belongs to a different model or adapter")
    if plan is not None or paths or result is not None:
        require(plan and model_file == model, f"Unbound {case.label} scene receipts")
        expected_plan = {"manifest_sha256": sha256(case.plan), "method": METHOD,
                         "dataset": scope["dataset"], "split": scope["split"],
                         "source_revision": BENCHMARK_REVISION}
        require(all(plan.get(key) == value for key, value in expected_plan.items())
                and is_sha(plan.get("config_sha256")) and plan.get("protocol", {}).get("all_frames") is True,
                f"Existing {case.label} has a different scoring plan")

    sequence_ids = scope["sequences"]
    if scope["dataset"] == "pointodyssey":
        sequence_ids = [f"{scope['split']}/{name}" for name in sequence_ids]
    rows = {}
    for path in paths:
        index = int(path.stem)
        require(index < len(sequence_ids), f"Unexpected scene row: {path}")
        row = read(path)
        require(row.get("seq") == sequence_ids[index] and type(row.get("T")) is int and row["T"] > 0
                and all(is_sha(row.get(key)) for key in ("input_sha256", "gt_sha256"))
                and type(row.get("oom")) is bool and finite_numbers(row, ("seconds", "peak_vram_gib"))
                and (row["oom"] or finite_numbers(row, ("ate_rmse", "rpe_trans", "rpe_rot_deg", "abs_rel"))),
                f"Invalid or incomplete per-scene receipt: {path}")
        rows[index] = row

    if result is None:
        return None, len(rows)  # The matched runner resumes from validated numbered scene receipts.

    ordered = [rows[i] for i in sorted(rows)]
    ok = sum(not row["oom"] for row in ordered)
    require(len(rows) == len(sequence_ids) == result.get("num_sequences")
            and result.get("per_sequence") == ordered and result.get("source_scope") == scope
            and all(result.get(key) == value for key, value in plan.items())
            and result.get("num_scored") == ok and result.get("num_oom") == len(rows) - ok
            and result.get("total_frames") == sum(row["T"] for row in ordered),
            f"Matched aggregate is incomplete or disagrees with its numbered receipts: {case.label}")
    return {"state": "scored" if ok == len(rows) else "complete_with_oom",
            "scored_scenes": ok, "total_scenes": len(rows)}, len(rows)


def completed(case: Case, model: dict):
    if case.mode == "matched":
        record, progress = validate_matched(case, model)
    else:
        receipt = read(case.receipt)
        record, progress = (validate_oxford(case, receipt, model), 1) if receipt is not None else (None, 0)
    if record is None:
        return None, progress
    memory = case.output / "device_memory_mib.csv"
    values = [int(line) for line in memory.read_text().splitlines() if line.isdigit()] if memory.is_file() else []
    return {**record, "receipt": str(case.receipt), "receipt_sha256": sha256(case.receipt),
            "peak_device_gib": max(values) / 1024 if values else None}, progress


class BusyDevice(RuntimeError):
    pass


def run_case(case: Case, model: dict, records: dict, b1_sha: str):
    verify_scope(case.mode, case.plan)
    previous, progress = completed(case, model)
    if previous:
        return {**previous, "reused_receipt": True}
    case.output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(B2 / "run_vggt_long_b2.py"), case.mode,
               "--asym-source", str(SOURCE), "--assets", str(ASSETS),
               "--plan", str(case.plan), "--output", str(case.output)]
    if case.mode == "oxford":
        command += ["--lingbot-source", str(OXFORD / "lingbot-official")]
    else:
        command += ["--data-root", str(WORKSPACE / "data")]
    with (OXFORD / "gpu_case.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        active = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True,
        ).strip()
        if active:
            raise BusyDevice("B200 has a compute process outside this queue")
        log_path = case.output / "run.log"
        records[case.label] = {"state": "running", "log": str(log_path), "existing_scene_rows": progress}
        save_status("running", records, active=case.label, b1_report_sha256=b1_sha)
        start = time.monotonic()
        with (case.output / "device_memory_mib.csv").open("a") as mem, log_path.open("a") as log:
            sampler = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "250"],
                stdout=mem, stderr=subprocess.DEVNULL,
            )
            try:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            finally:
                sampler.terminate()
                sampler.wait()
    if process.returncode:
        return {"state": "failed", "returncode": process.returncode, "log": str(log_path)}
    receipt, _ = completed(case, model)
    require(receipt is not None, f"Missing final aggregate after successful command: {case.label}")
    return {**receipt, "wall_seconds": time.monotonic() - start}


def main():
    B2.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lineup = cases()
    records = {case.label: {"state": "pending"} for case in lineup}
    with (B2 / "queue.lock").open("a") as qlock:
        fcntl.flock(qlock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while (state := readiness()) != {
            "b1": "complete", "table": "complete", "weights": "ready", "deps": True, "source": True,
        }:
            save_status("waiting_for_b1_and_assets", records, dependencies=state)
            time.sleep(60)
        try:
            b1_sha = verified_b1(OXFORD / "b1")
            have = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
            require(have == BENCHMARK_REVISION, "B2 matched scorer checkout differs from its pinned revision")
            model = OfficialModel(ASSETS).receipt
            staged = read(ASSETS / "weights/vggt-long/assets_status.json")["files"]
            require({k: v.get("sha256") for k, v in staged.items()} == model["weights_sha256"],
                    "Staged weights do not match the immutable model binding")
        except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
            save_status("needs_review", records, error=str(exc))
            return
        for case in lineup:
            while True:
                try:
                    records[case.label] = run_case(case, model, records, b1_sha)
                except BusyDevice as exc:
                    save_status("blocked_gpu_busy", records, active=case.label, error=str(exc), b1_report_sha256=b1_sha)
                    time.sleep(30)
                    continue
                except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
                    records[case.label] = {"state": "needs_review", "error": str(exc)}
                break
            save_status("running", records, b1_report_sha256=b1_sha)
        outcomes = {record["state"] for record in records.values()}
        final = "complete" if outcomes == {"scored"} else (
            "complete_with_oom" if outcomes <= TERMINAL else "needs_review"
        )
        save_status(final, records, b1_report_sha256=b1_sha)


if __name__ == "__main__":
    main()
