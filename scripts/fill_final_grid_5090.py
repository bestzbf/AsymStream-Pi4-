"""Inspect or fill the six missing 5090 decision cells after the current queues."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


FAST = Path("/mnt/zbf/AsymStream-Pi4-fast")
DATA = Path("/media/f/zbf/asymstream_pi4_data")
SHARED = Path("/media/f/zbf/shared_results")
NAS = SHARED / "weidian-5090-gpu0"
OXFORD_NAS = SHARED / "weidian-5090-gpu1/oxford_cc05"
PREP = DATA / "oxford_spires/prepared_cc05"
RAW = DATA / "oxford_spires/raw_hf"
CHECKPOINT = SHARED / "route_b_latent_adapter_v1/best.pt"
CHECKPOINT_SHA = "8f34d75f60131d6d4d22b48cf0607289979ddb805e3322aa8b059c10949888a5"
WEIGHTS = FAST / "checkpoints/pi4/model.safetensors"
ROW7A = "row7a_latent_adapter_no_gcr"
ROW7B5K = "row7b_route_b_plus_row5k"
ROW5K = "row5k_odom_rot_chain_pgo"
COUNTS = {"tum_long": 2, "tum_dynamics": 4, "bonn": 8, "pointodyssey": 13}
LANES = {"run_5090_route_ab_gpu0.sh", "run_5090_row5k_gpu0_followup.sh"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def valid_standard(path, method, dataset, config_shas, checkpoint_sha):
    result = read_json(path)
    if not isinstance(result, dict) or result.get("run_name") != f"{method}_{dataset}_test":
        return False
    summary, scenes = result.get("summary"), result.get("per_sequence")
    if not isinstance(summary, list) or len(summary) != 1 or not isinstance(scenes, dict):
        return False
    row = summary[0]
    if not isinstance(row, dict):
        return False
    if (row.get("method"), row.get("dataset"), row.get("split"),
        row.get("latent_adapter_checkpoint_sha256")) != (method, dataset, "test", checkpoint_sha):
        return False
    if row.get("config_sha256") not in config_shas:
        return False
    if len(scenes) != COUNTS[dataset]:
        return False
    metrics = ("ate_rmse", "rpe_trans", "abs_rel")
    for scene, measured in scenes.items():
        if not isinstance(measured, dict) or measured.get("seq") != scene or measured.get("oom") is not False:
            return False
        if type(measured.get("T")) is not int or measured["T"] <= 0 or not all(number(measured.get(key)) for key in metrics):
            return False
    return all(number(row.get(key)) for key in metrics)


def valid_oxford(path, method, config_shas, checkpoint_sha):
    result = read_json(path)
    if not isinstance(result, dict) or result.get("config_name") != method or result.get("num_frames") != 3961:
        return False
    prov = result.get("provenance", {})
    row = result.get("metrics", {})
    return (
        isinstance(prov, dict) and isinstance(row, dict)
        and prov.get("config_sha256") in config_shas
        and prov.get("latent_adapter_checkpoint_sha256") == checkpoint_sha
        and row.get("valid_gt_frames") == 3961
        and all(number(row.get(key)) for key in ("ate_m", "rpe400_trans_m", "rpe800_trans_m"))
    )


def active_lanes():
    live = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            arguments = (proc / "cmdline").read_bytes().split(b"\x00")
        except OSError:
            continue
        if LANES.intersection(Path(os.fsdecode(argument)).name for argument in arguments[:3]):
            live.append(proc.name)
    return sorted(live)


def gpu0_processes():
    command = ["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader"]
    return subprocess.check_output(command, text=True).split()


def verify_assets(checkpoint_sha):
    meta = read_json(PREP / "meta.json")
    expected = {"num_frames": 3961, "valid_gt_frames": 3961, "wh": [512, 384]}
    if not isinstance(meta, dict) or any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("Prepared Oxford input does not match the existing 5090 protocol")
    for path in (PREP / "rgb_u8.npy", PREP / "gt_poses.npy", PREP / "valid_gt_mask.npy", WEIGHTS):
        if not path.is_file():
            raise FileNotFoundError(path)
    if WEIGHTS.resolve() != (Path("/mnt/zbf/AsymStream-Pi4") / "checkpoints/pi4/model.safetensors").resolve():
        raise ValueError("Frozen Pi4 path changed from current 5090 jobs")
    history = read_json(CHECKPOINT.parent / "history.json")
    if not isinstance(history, list) or [row["epoch"] for row in history] != list(range(8)):
        raise ValueError("Route B training checkpoint is not from the completed eight-epoch run")
    if sha256(CHECKPOINT) != checkpoint_sha:
        raise ValueError("Pinned Route B checkpoint changed")
    for path, count in ((DATA/"tum_long", 2), (DATA/"bonn", 8),
                        (DATA/"tum_dynamics", 4), (DATA/"pointodyssey/test", 13)):
        if not path.is_dir() or sum(entry.is_dir() for entry in path.iterdir()) < count:
            raise ValueError(f"Existing evaluation data are incomplete: {path.name}")


def environment():
    cache = Path("/media/f/zbf/.cache")
    return dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0", PYTHONNOUSERSITE="1", OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", HF_HOME=str(cache/"huggingface"),
        TORCH_HOME=str(cache/"torch"), XDG_CACHE_HOME=str(cache),
        PYTHONPATH=os.pathsep.join(str(path) for path in (FAST/"third_party/Pi4", FAST/"third_party/flex_gemm", FAST)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Execute missing cells once both existing GPU 0 lanes finish")
    parser.add_argument("--adapter-sha256", default=CHECKPOINT_SHA)
    args = parser.parse_args()
    verify_assets(args.adapter_sha256)
    sys.path.insert(0, str(FAST))
    from asymstream_pi4.config import load_config

    def fingerprint(config, overrides, fast_tracker=False):
        resolved = load_config(config, overrides=overrides)
        if fast_tracker:
            resolved.asym_kv.tracker_window_on_gpu = True
        values = resolved.to_dict()

        def digest(obj):
            encoded = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
            return hashlib.sha256(encoded).hexdigest()

        config_shas = {digest(values)}
        if resolved.name == ROW7A:
            # Commit 04c12e27 added disabled defaults to the resolved dataclass.
            # Recognize earlier Row 7a receipts only with these three neutral changes.
            if (resolved.gcr.enabled or resolved.sim3.enable_pose_graph_opt
                or resolved.sim3.enable_loop_subwindow_pgo):
                raise ValueError("Row 7a no longer matches the pure-stitching configuration")
            for group, key in (
                ("sim3", "loop_max_odom_heading_deg"), ("sim3", "loop_max_corr_rot_deg"),
                ("gcr", "min_chain_covis_ratio"),
            ):
                if values[group].pop(key) != 0.0:
                    raise ValueError(f"Row 7a has an active new default: {group}.{key}")
            config_shas.add(digest(values))
        return resolved, config_shas

    row7a_config = FAST / "configs/ablations" / f"{ROW7A}.yaml"
    row5k_config = FAST / "configs/ablations" / f"{ROW5K}.yaml"
    adapter = [f"latent_adapter.checkpoint={CHECKPOINT}"]
    config_a, sha_a = fingerprint(row7a_config, adapter, fast_tracker=True)
    # The completed Row 7a rows used the inherited output path and only the final
    # checkpoint override. Require their exact effective config before extending it.
    for dataset in ("tum_dynamics", "bonn"):
        existing = Path(config_a.output_dir) / dataset / f"{ROW7A}_{dataset}_test_results.json"
        if not valid_standard(existing, ROW7A, dataset, sha_a, args.adapter_sha256):
            raise ValueError(f"Existing Row 7a {dataset} result does not match this effective configuration")

    oxford_overrides = [f"weights_path={WEIGHTS}", *adapter]
    _, oxford_sha = fingerprint(row7a_config, oxford_overrides)
    combined = [f"name={ROW7B5K}", "latent_adapter.enabled=true", *adapter]
    config_b, sha_b = fingerprint(row5k_config, combined, fast_tracker=True)
    if Path(config_a.output_dir) != FAST / "outputs" or Path(config_b.output_dir) != FAST / "outputs":
        raise ValueError("Standard evaluator output location changed")

    oxford = OXFORD_NAS / f"{ROW7A}_cc05_results.json"
    jobs = [(
        f"oxford_cc05/{ROW7A}", oxford, oxford,
        lambda path: valid_oxford(path, ROW7A, oxford_sha, args.adapter_sha256),
        [str(FAST/"scripts/eval_oxford_cc05_local.py"), "--config", str(row7a_config),
         "--raw-root", str(RAW), "--prep-dir", str(PREP), "--output-json", str(oxford),
         *[item for override in oxford_overrides for item in ("--override", override)]],
    )]
    for method, config, options, config_sha, datasets in (
        (ROW7A, row7a_config, adapter, sha_a, ("tum_long",)),
        (ROW7B5K, row5k_config, combined, sha_b, tuple(COUNTS)),
    ):
        for dataset in datasets:
            basename = f"{method}_{dataset}_test_results.json"

            def verify(path, method=method, dataset=dataset, config_sha=config_sha):
                return valid_standard(path, method, dataset, config_sha, args.adapter_sha256)

            jobs.append((
                f"{dataset}/{method}", FAST/"outputs"/dataset/basename, NAS/dataset/basename, verify,
                [str(FAST/"scripts/run_eval.py"), "--config", str(config), "--dataset", dataset,
                 "--split", "test", "--data-root", str(DATA), "--fast-tracker", "--override", *options],
            ))
    print(json.dumps({"checkpoint_sha256": args.adapter_sha256, "live_lane_pids": active_lanes(),
                      "cases": {label: "complete" if verify(path) or verify(copy) else "pending"
                                for label, path, copy, verify, _ in jobs}}, indent=2), flush=True)
    if not args.run:
        return
    with Path("/tmp/asymstream_5090_gpu0_final_grid.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("5090 final-grid queue already owns the GPU 0 handoff")
        failures = []
        for label, receipt, archive, verify, command in jobs:
            while active_lanes() or gpu0_processes():
                time.sleep(30)
            if sha256(CHECKPOINT) != args.adapter_sha256:
                raise ValueError("Pinned Route B checkpoint changed while waiting")
            if verify(archive):
                print(f"COMPLETE {label}", flush=True)
                continue
            if archive.exists() and archive != receipt:
                raise FileExistsError(f"Conflicting receipt in NAS archive: {label}")
            if not verify(receipt):
                if receipt.exists():
                    raise FileExistsError(f"Conflicting existing result: {label}")
                print(f"START {label}", flush=True)
                completed = subprocess.run([sys.executable, "-u", *command], cwd=FAST, env=environment())
                if completed.returncode or not verify(receipt):
                    print(f"FAILED {label}: returncode={completed.returncode}", flush=True)
                    failures.append(label)
                    continue
            if archive != receipt:
                archive.parent.mkdir(parents=True, exist_ok=True)
                tmp = archive.with_name(f".{archive.name}.{os.getpid()}.tmp")
                shutil.copyfile(receipt, tmp)
                tmp.replace(archive)
            print(f"VERIFIED {label} {sha256(archive)}", flush=True)
        if failures:
            raise RuntimeError(f"Unfinished decision cells: {', '.join(failures)}")


if __name__ == "__main__":
    main()
