"""Resume the Oxford benchmark, one method and one route per B200 process."""
import argparse
import hashlib
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


METHODS = ("row5g", "lingbot-map-v2-causal", "stable3r-bounded", "pi4-joint")
GPU_STATES = {"scored", "cuda_oom"}


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def report(path, phase, **kwargs):
    save(path, {"phase": phase, "updated_utc": utc(), "pid": os.getpid(), **kwargs})
    print(utc(), phase, kwargs, flush=True)


def current_b200():
    desc = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()
    if len(desc) != 1:
        raise RuntimeError("Expected exactly one physical GPU in this workspace")
    uuid, name, mib = (x.strip() for x in desc[0].split(","))
    if name != "NVIDIA B200" or int(mib) < 180000:
        raise RuntimeError(f"Expected one full B200, got {name} ({mib} MiB)")
    return uuid


def wait_idle(status, context):
    while subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    ).strip():
        report(status, "waiting_for_idle_gpu", **context)
        time.sleep(15)


def freeze_plans(args, key, protocol, raw_root, reference_root=None, scene=None):
    sys.path.insert(0, str(args.lingbot_source))
    from benchmark.datasets.adapters import prepare_native
    from benchmark.datasets.protocols import get_protocol
    from benchmark.prepare import load_plan, prepare

    expected = [scene] if scene is not None else get_protocol(protocol)["expected_scenes"]
    root = args.output / "plans" / key if scene is None else args.output / "plans/routes" / key / scene
    plan_file = root / "plan" / "plan.json"
    if plan_file.is_file():
        plan = load_plan(plan_file)
    else:
        if not raw_root.is_dir() or not all((raw_root / name / "poses_c2w.txt").is_file() for name in expected):
            return None
        if reference_root is not None and not all(
            (reference_root / (name + ".reference.npz")).is_file() for name in expected
        ):
            return None
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            archived = root.with_name(root.name + ".incomplete." + str(time.time_ns()))
            root.rename(archived)
        kwargs = {"reference_root": reference_root} if reference_root is not None else {}
        prepare_native(protocol, raw_root, root / "data", scenes=expected, **kwargs)
        plan = prepare(root / "data" / "dataset.json", root / "plan")
    if plan["diagnostic"] or plan["protocol"]["name"] != protocol:
        raise ValueError("Formal queue requires a frozen, complete Oxford protocol")
    if {r["name"] for r in plan["scenes"]} != set(expected):
        raise ValueError("Oxford plan is missing routes")
    return plan_file, plan


def verify_case(row, plan, method, receipt):
    actual = read(receipt)
    expected = {
        "plan_id": plan["plan_id"],
        "method": method,
        "scene": row["name"],
        "frame_count": len(row["raw_ids"]),
        "raw_ids_sha256": hashlib.sha256(json.dumps(row["raw_ids"]).encode()).hexdigest(),
        "input_sha256": hashlib.sha256(json.dumps(row["image_sha256"]).encode()).hexdigest(),
    }
    if any(actual[k] != value for k, value in expected.items()):
        raise ValueError(f"Receipt does not match benchmark plan: {receipt}")
    if actual["status"] not in GPU_STATES:
        raise ValueError(f"Incomplete or non-exclusive outcome: {receipt}")
    if not isinstance(actual.get("vram_peak_reserved_gib"), (int, float)):
        raise ValueError(f"Missing CUDA memory measurement: {receipt}")


def run_monitored(command, env, log, directory, locks):
    memory_path = directory / "device_memory_mib.csv"
    with memory_path.open("w+") as memory_file:
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--loop-ms=200"],
            stdout=memory_file, stderr=subprocess.DEVNULL,
        )
        try:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    pass_fds=locks)
        finally:
            monitor.terminate()
            monitor.wait()
        memory_file.seek(0)
        values = [int(line.strip()) for line in memory_file if line.strip().isdigit()]
    if result.returncode == 0 and values:
        path = directory / "result.json"
        if path.is_file():
            receipt = read(path)
            receipt["device_vram_peak_gib_sampled"] = max(values) / 1024
            receipt["device_vram_samples"] = len(values)
            receipt["device_vram_sample_interval_ms"] = 200
            save(path, receipt)
    return result.returncode


def run_suite(args, key, frozen, queue_lock):
    plan_file, plan = frozen
    status = args.output / f"status_{key}.json"
    runner = Path(__file__).with_name("run_oxford.py")
    n_cases = len(METHODS) * len(plan["scenes"])
    gpu_uuid = current_b200()
    results = args.output / "cases" / key
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    if args.point_scoring_path is not None:
        extra = str(args.point_scoring_path)
        if env.get("PYTHONPATH"):
            extra += os.pathsep + env["PYTHONPATH"]
        env["PYTHONPATH"] = extra
    errors = []
    done = 0
    for row in sorted(plan["scenes"], key=lambda item: item["raw_count"]):
        name = row["name"]
        for method in METHODS:
            directory = results / method / name
            receipt = directory / "result.json"
            if receipt.is_file():
                verify_case(row, plan, method, receipt)
                done += 1
                continue
            context = dict(scene=name, method=method, verified=done, total=n_cases, gpu_uuid=gpu_uuid)
            directory.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable, "-u", str(runner),
                "--assets", str(args.assets),
                "--lingbot-source", str(args.lingbot_source),
                "--asym-source", str(args.asym_source),
                "--plan", str(plan_file),
                "--method", method,
                "--scene", name,
                "--output", str(directory),
            ]
            with (args.output / "gpu_case.lock").open("a") as case_lock, (directory / "run.log").open("a") as log:
                fcntl.flock(case_lock, fcntl.LOCK_EX)
                wait_idle(status, context)
                report(status, "running", **context)
                log.write(f"\n=== {utc()} ===\n")
                log.flush()
                code = run_monitored(command, env, log, directory, (queue_lock.fileno(), case_lock.fileno()))
            if code or not receipt.is_file():
                errors.append({"scene": name, "method": method, "code": code})
                report(status, "case_error", **context, errors=errors)
                if code in (-9, 137, 143):
                    break
            else:
                verify_case(row, plan, method, receipt)
                done += 1
        else:
            continue
        break
    report(status, "complete" if done == n_cases else "needs_review", verified=done, total=n_cases, errors=errors, gpu_uuid=gpu_uuid)
    return done == n_cases


def adopt_prefill(args, key, full_plan):
    from benchmark.prepare import load_plan

    for row in full_plan["scenes"]:
        name = row["name"]
        old_plan_path = args.output / "plans/routes" / key / name / "plan/plan.json"
        if not old_plan_path.is_file():
            continue
        old_plan = load_plan(old_plan_path)
        if old_plan["protocol"] != full_plan["protocol"]:
            raise ValueError(f"{name}: prefill benchmark changed protocol")
        old_row = old_plan["scenes"][0]
        exact_fields = (
            "name", "raw_count", "raw_ids", "persistent", "image_sha256",
            "gt_sha256", "reference_sha256",
        )
        if any(row.get(field) != old_row.get(field) for field in exact_fields):
            raise ValueError(f"{name}: prefill RGB, GT, reference, or frame selection changed")
        for method in METHODS:
            original = args.output / "cases" / f"{key}_prefill" / method / name / "result.json"
            target = args.output / "cases" / key / method / name / "result.json"
            if target.is_file() or not original.is_file():
                continue
            verify_case(old_row, old_plan, method, original)
            case = read(original)
            case["source_route_plan_id"] = case["plan_id"]
            case["source_route_receipt_sha256"] = hashlib.sha256(original.read_bytes()).hexdigest()
            case["plan_id"] = full_plan["plan_id"]
            target.parent.mkdir(parents=True, exist_ok=True)
            save(target, case)
            verify_case(row, full_plan, method, target)


def prefill_ready_route(args, key, protocol, raw_root, reference_root, attempted, queue_lock):
    from benchmark.datasets.protocols import get_protocol

    counts = get_protocol(protocol)["expected_raw_counts"]
    for scene in sorted(counts, key=counts.get):
        if scene in attempted:
            continue
        one_route = freeze_plans(args, key, protocol, raw_root, reference_root, scene=scene)
        if one_route is None:
            continue
        attempted.add(scene)
        run_suite(args, f"{key}_prefill", one_route, queue_lock)
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--lingbot-source", required=True, type=Path)
    parser.add_argument("--asym-source", required=True, type=Path)
    parser.add_argument("--pose-root", required=True, type=Path)
    parser.add_argument("--dense-root", type=Path)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--point-scoring-path", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--wait-data", action="store_true")
    parser.add_argument("--pose-complete", action="store_true", help="Skip pose, resume dense only")
    args = parser.parse_args()
    if (args.dense_root is None) != (args.reference_root is None):
        parser.error("Dense evaluation requires the matching metric RGB and TLS references")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "gpu_queue.lock").open("a") as queue_lock:
        try:
            fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        specs = [] if args.pose_complete else [("pose", "oxford_trajectory", args.pose_root, None)]
        if args.dense_root is not None:
            specs.append(("dense", "oxford_dense", args.dense_root, args.reference_root))
        failures = False
        for key, protocol, raw_root, reference_root in specs:
            plan = freeze_plans(args, key, protocol, raw_root, reference_root)
            attempted = set()
            while plan is None and args.wait_data:
                report(args.output / f"status_{key}.json", "waiting_for_dataset")
                did_work = prefill_ready_route(args, key, protocol, raw_root, reference_root, attempted, queue_lock)
                if not did_work:
                    time.sleep(30)
                plan = freeze_plans(args, key, protocol, raw_root, reference_root)
            if plan is None:
                raise FileNotFoundError(raw_root)
            adopt_prefill(args, key, plan[1])
            failures |= not run_suite(args, key, plan, queue_lock)
        if failures:
            sys.exit(1)


if __name__ == "__main__":
    main()
