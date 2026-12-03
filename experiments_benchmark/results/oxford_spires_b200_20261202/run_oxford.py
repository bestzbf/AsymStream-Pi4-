"""Run four RGB-only methods on a frozen official LingBot-Map 2.0 Oxford plan.

Use one fresh process per method and route. The owner must reserve an exclusive
GPU before spawning. The script writes an atomic per-scene result, and the
official scoring functions consume unmodified camera-to-world and depth arrays.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
from importlib.metadata import version
import resource
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

METHODS = ("row5g", "row5i", "lingbot-map-v2-causal", "stable3r-bounded", "pi4-joint")
OFFICIAL_COMMIT = "6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, allow_nan=False, sort_keys=True, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def sha256(path):
    with path.open("rb") as handle:
        return streamed_sha256(handle)


def streamed_sha256(handle):
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def revision(root):
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
    ).strip()


def load_official(lingbot_source):
    """Pin the released scorer and refuse a different benchmark package."""
    lingbot_source = lingbot_source.resolve()
    if revision(lingbot_source) != OFFICIAL_COMMIT:
        raise ValueError("Expected the pinned official LingBot-Map 2.0 release")
    sys.path.insert(0, str(lingbot_source))
    upstream = importlib.import_module("benchmark.prepare")
    if not Path(upstream.__file__).resolve().is_relative_to(lingbot_source):
        raise RuntimeError("Imported a different benchmark package")
    return upstream


def as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def pinhole_from_points(frame, step=8):
    """Recover fx,fy,cx,cy from predicted X/Z,Y/Z without reference K.

    The fit allows noncentred principal points. Return pixel residuals to
    disclose how closely the model's estimated rays follow a pinhole camera.
    """
    y, x = np.mgrid[:frame.shape[0]:step, :frame.shape[1]:step]
    point = frame[::step, ::step].astype(np.float64)
    keep = np.isfinite(point).all(axis=-1) & (point[..., 2] > 0)
    ray = point[keep, :2] / point[keep, 2, None]
    if len(ray) < 16:
        raise ValueError("Too few finite positive points to derive intrinsics")
    pixels = np.column_stack([x[keep], y[keep]])
    weights = np.ones(len(ray), dtype=bool)
    for _ in range(3):
        rx, ry = (ray[weights, i] for i in (0, 1))
        xfit = np.linalg.lstsq(np.column_stack([rx, np.ones(len(rx))]), pixels[weights, 0], rcond=None)[0]
        yfit = np.linalg.lstsq(np.column_stack([ry, np.ones(len(ry))]), pixels[weights, 1], rcond=None)[0]
        projected = ray * [xfit[0], yfit[0]] + [xfit[1], yfit[1]]
        residual = np.linalg.norm(projected - pixels, axis=1)
        trimmed = residual <= max(1.0, float(np.quantile(residual, 0.85)))
        if np.count_nonzero(trimmed) < 16 or np.array_equal(weights, trimmed):
            break
        weights = trimmed
    fx, cx = xfit
    fy, cy = yfit
    if min(fx, fy) <= 0 or not np.isfinite([fx, fy, cx, cy]).all():
        raise ValueError("Nonpositive or nonfinite focal inferred from model points")
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    return K, np.quantile(residual, [0.5, 0.95]).tolist()


class Outputs:
    """Write frame-indexed metric inputs without accumulating dense arrays on GPU."""

    def __init__(self, root, n, height, width, dense):
        self.poses = np.lib.format.open_memmap(root / "poses_c2w.npy", mode="w+", dtype=np.float32, shape=(n, 4, 4))
        self.depths = None
        self.intrinsics = None
        self.fit_error = []
        self.seen = 0
        self.hw = (height, width)
        if dense:
            self.depths = np.lib.format.open_memmap(
                root / "depth.npy", mode="w+", dtype=np.float32, shape=(n, height, width),
            )
            self.intrinsics = np.lib.format.open_memmap(root / "intrinsics.npy", mode="w+", dtype=np.float32, shape=(n, 3, 3))

    def append(self, poses, *, points=None, intrinsics=None, depth=None):
        poses = as_numpy(poses)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError("Expected a batch of C2W poses")
        if not np.isfinite(poses).all() or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5):
            raise ValueError("Nonfinite pose or camera matrix not homogeneous")
        stop = self.seen + len(poses)
        if stop > len(self.poses):
            raise ValueError("Adapter returned extra frames")
        self.poses[self.seen:stop] = poses
        if self.depths is not None:
            if points is None and (intrinsics is None or depth is None):
                raise ValueError("Dense scorer requires XYZ or both K and optical-axis depth")
            for j in range(len(poses)):
                if points is not None:
                    h, w = self.hw
                    frame = as_numpy(points[j, :h, :w])
                    K, error = pinhole_from_points(frame)
                    self.fit_error.append(error)
                    z = frame[..., 2]
                else:
                    K = as_numpy(intrinsics[j])
                    z = as_numpy(depth[j]).squeeze()
                if K.shape != (3, 3) or z.shape != self.hw:
                    raise ValueError("Geometry output dimensions differ from official crop")
                self.intrinsics[self.seen + j] = K
                self.depths[self.seen + j] = z
        self.seen = stop

    def flush(self):
        if self.seen != len(self.poses):
            raise ValueError("Adapter omitted RGB frames from the frozen plan")
        for value in (self.poses, self.depths, self.intrinsics):
            if value is not None:
                value.flush()


class Timing:
    def __init__(self):
        self.t0 = None
        self.first = None
        self.first_scope = None
        self.final = None

    def start(self):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.t0 = time.perf_counter()

    def emitted(self, scope):
        if self.first is None:
            torch.cuda.synchronize()
            self.first = time.perf_counter() - self.t0
            self.first_scope = scope

    def finish(self):
        torch.cuda.synchronize()
        self.final = time.perf_counter() - self.t0


class HostArrays:
    """File back the unchanged FP32 buffers in the Row 5g pipeline."""

    def __init__(self, work, shape):
        self.work = work
        self.shapes = {shape, (*shape, 3)}
        self.index = 0

    def __getattr__(self, name):
        return getattr(np, name)

    def zeros(self, shape, *args, **kwargs):
        dtype = np.dtype(kwargs.get("dtype", args[0] if args else np.float64))
        if isinstance(shape, tuple) and shape in self.shapes and dtype == np.float32:
            self.index += 1
            return np.memmap(self.work / f"geometry-{self.index}.raw", mode="w+", dtype=dtype, shape=shape)
        return np.zeros(shape, *args, **kwargs)


def rgb_frames(row, wh):
    from PIL import Image
    from lingbot_map2.utils.load_fn import cover_resize

    # The pose and dense Oxford releases both contain individual RGB images.
    refs = row["images"]
    digests = row["image_sha256"]
    if len(refs) != len(digests) or len(refs) != len(row["raw_ids"]):
        raise ValueError("Invalid frozen Oxford frame list")
    for raw, expected in zip(refs, digests):
        path = Path(raw)
        if sha256(path) != expected:
            raise ValueError(f"RGB changed after planning: {path}")
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        # Exact logical tensor values used by the upstream loader.
        yield torch.from_numpy(cover_resize(rgb, wh)).permute(2, 0, 1).float().div_(255)


def staged_rgb(row, wh, scratch):
    width, height = wh
    frames = np.memmap(scratch / "rgb.f32", mode="w+", dtype=np.float32, shape=(len(row["raw_ids"]), height, width, 3))
    for index, frame in enumerate(rgb_frames(row, wh)):
        frames[index] = frame.permute(1, 2, 0).numpy()
    frames.flush()
    return torch.from_numpy(frames).permute(0, 3, 1, 2)


def row5g(args, rgb, wh, out, timer, scratch):
    sys.path[:0] = [str(args.asym_source), str(args.asym_source / "scripts"), str(args.asym_source / "experiments_benchmark")]
    from asymstream_pi4.config import load_config
    import asymstream_pi4.pipelines.streaming_pipeline as streaming
    from matched_baseline_adapters import build_tier1_pipeline

    weights = args.assets / "weights/pi4/model.safetensors"
    backbone_source = args.pi4_source or args.assets / "sources/pi4"
    config = (
        Path(args.asym_config).resolve()
        if getattr(args, "asym_config", None)
        else args.asym_source
        / (
            "configs/ablations/row5i_long_horizon_loop_pgo.yaml"
            if args.method == "row5i"
            else "configs/ablations/row5g_asymstream_pose_gcr.yaml"
        )
    )
    cfg = load_config(config)
    if args.method == "row5g" and not cfg.gcr.final_pass:
        raise ValueError("Expected the frozen default Row 5g, including final GCR")
    pipe = build_tier1_pipeline(args.assets, cfg, pi4_source=backbone_source)
    schedule = pipe.scheduler.build_step
    def observed_step(*items, **kwargs):
        if kwargs.get("chunk_idx") == 1:
            timer.emitted("first committed chunk in memory, before final GCR")
        return schedule(*items, **kwargs)
    timer.start()
    with patch.object(streaming, "np", HostArrays(scratch, (len(rgb), wh[1], wh[0]))), patch.object(pipe.scheduler, "build_step", observed_step):
        output = pipe.run(rgb)
    timer.emitted("final batch returned")
    timer.finish()
    if output.oom_triggered:
        raise torch.OutOfMemoryError("Row 5g reported CUDA OOM")
    out.append(output.camera_poses, points=output.local_points)
    diag_keys = (
        "num_loop_edges",
        "loop_edges_pcm_kept",
        "loop_candidates_tried",
        "loop_skipped_radius",
        "gcr_triggers",
        "gcr_skipped_global_covis",
        "gcr_rejected_rpe_guard",
        "pg_init_cost",
        "pg_final_cost",
    )
    diag = {k: output.extra[k] for k in diag_keys if isinstance(output.extra, dict) and k in output.extra}
    return dict(weights_sha256=sha256(weights), revision=revision(args.asym_source), config_sha256=sha256(config),
                pi4_revision=revision(backbone_source), num_chunks=output.num_chunks, full_rgb_frames=len(rgb),
                retained_outputs="disk-backed host", pipeline_diag=diag)


def pi4_joint(args, rgb, out, timer):
    source = args.assets / "sources/pi4"
    sys.path[:0] = [str(source), str(args.assets / "sources/flex_gemm")]
    from pi4 import Pi4

    weights = args.assets / "weights/pi4/model.safetensors"
    model = Pi4.from_pretrained(weights).cuda().eval()
    timer.start()
    output = model(rgb[None].cuda())
    timer.emitted("full sequence batch returned")
    timer.finish()
    out.append(output["camera_poses"][0], points=output["local_points"][0])
    return dict(weights_sha256=sha256(weights), revision=revision(source), full_rgb_frames=len(rgb))


def stable3r(args, rgb, wh, out, timer):
    import torch.nn.functional as F

    source = args.assets / "sources/stable3r"
    sys.path.insert(0, str(source))
    from stable3r.models.inference import MemoryConfig
    from stable3r.models.loader import load_stable3r

    weights = args.assets / "weights/stable3r"
    if not weights.exists():
        weights = args.assets / "weights/Stable3R"
    model = load_stable3r(weights, device="cuda", backend="reference")
    memory = MemoryConfig(mid_mem=16, sparse_mem=4, anchor_gap_G=50)
    width, height = wh
    pad_right, pad_bottom = -width % 14, -height % 14

    class Frames:
        def __len__(self):
            return len(rgb)

        def __iter__(self):
            for frame in rgb:
                yield F.pad(frame, (0, pad_right, 0, pad_bottom)).cuda().contiguous()

    native_forward = model.forward
    # The FERM loop consumes exactly one GPU camera row and the cache from
    # forward. Other results feed the native output list only, so keep them in
    # the common file-backed sink to avoid retaining every dense frame on GPU.
    def observed_forward_native_camera(*items, **kwargs):
        prediction = native_forward(*items, **kwargs)
        timer.emitted("first frame poses and points available")
        out.append(prediction["camera_poses"][0], points=prediction["local_points"][0])
        return {"past_key_values": prediction["past_key_values"], "camera_poses": prediction["camera_poses"]}

    timer.start()
    with torch.autocast("cuda", dtype=torch.bfloat16), patch.object(model, "forward", observed_forward_native_camera):
        model.inference_stream_framelevel_mem(
            Frames(), mid_mem=memory.mid_mem, sparse_mem=memory.sparse_mem, recent_mem=memory.recent_mem,
            anchor_gap_G=memory.anchor_gap_G, tau_phi=memory.tau_phi, tau_nu=memory.tau_nu,
            return_stacked=False, ferm_opts=dict(anchor_policy=memory.anchor_policy, mid_policy=memory.mid_policy,
                                                 use_gray_sharpness=memory.use_gray_sharpness),
        )
    timer.finish()
    return dict(weights_files={path.name: sha256(path) for path in sorted(weights.iterdir()) if path.suffix in {".bin", ".safetensors", ".pt", ".pth", ".json"}},
                revision=revision(source), backend="reference", memory_mode="FERM", mid_mem=16, sparse_mem=4,
                anchor_gap_G=50, input_padding_right=pad_right, input_padding_bottom=pad_bottom,
                retained_outputs="disk-backed host with native GPU pose cache and per-frame transfer")


def lingbot(args, plan, row, rgb, out, timer):
    runtime = args.assets / "runtime"
    sys.path.append(str(runtime / "lingbot"))
    ninja = runtime / "ninja-bin/bin"
    if (ninja / "ninja").is_file():
        os.environ["PATH"] = str(ninja) + os.pathsep + os.environ.get("PATH", "")
    from benchmark.methods.lingbot_map2 import load_model
    assets = args.assets / "weights/lingbot-map-v2"
    checkpoint = assets / "model_weights.pt"
    config = assets / "config.json"
    if not checkpoint.is_file():
        checkpoint = assets / "model.safetensors"
    # Match the official all-route maximum cache capacity even when a route is
    # run early using a one-route plan. Diagnostic prefixes use their own capacity.
    from benchmark.datasets.protocols import selection
    if plan.get("diagnostic"):
        model_plan = plan
    else:
        protocol = plan["protocol"]
        model_plan = {
            **plan,
            "scenes": [
                {"persistent": selection(protocol, count)[1]}
                for count in protocol["expected_raw_counts"].values()
            ],
        }
    model = load_model(model_plan, checkpoint, config=config, depth=True,
                       compile=args.lingbot_compile, device="cuda:0")
    timer.start()
    with model.create_stream(output_device="cpu") as stream:
        for index, frame in enumerate(rgb):
            pred = stream.online(frame, persistent=row["persistent"][index])
            if pred is not None:
                expected = plan["protocol"]["prefix"] if out.seen == 0 else 1
                if len(pred["poses_c2w"]) != expected:
                    raise ValueError("Unexpected LingBot output count")
                timer.emitted("official initialized streaming predictions returned")
                out.append(pred["poses_c2w"], depth=pred["depth"], intrinsics=pred["intrinsics"])
    timer.finish()
    return dict(weights_sha256=sha256(checkpoint), revision=OFFICIAL_COMMIT, compile=args.lingbot_compile, cache_capacity=model.config.max_frames,
                persistent_raw_ids=[i for i, keep in zip(row["raw_ids"], row["persistent"]) if keep])


def gpu_memory():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.used,memory.total", "--format=csv,noheader,nounits"], text=True,
    ).splitlines()
    if len(result) != 1:
        raise ValueError("Run on one visible physical B200")
    uid, used, total = (column.strip() for column in result[0].split(","))
    return uid, int(used), int(total)


def score(args, plan, row, out):
    protocol = plan["protocol"]
    if protocol["kind"] == "dense":
        from benchmark.benchmark.evaluation.points import evaluate_dense, validate_reference
        reference = Path(row["reference"])
        if sha256(reference) != row["reference_sha256"]:
            raise ValueError("Frozen dense reference hash mismatch")
        validate_reference(reference, row["raw_ids"], protocol)
        return evaluate_dense({"depth": out.depths, "intrinsics": out.intrinsics, "poses_c2w": out.poses}, reference, protocol)
    from benchmark.benchmark.evaluation.pose import evaluate_pose
    reference = np.load(args.plan.parent / row["gt_file"], mmap_mode="r", allow_pickle=False)
    return evaluate_pose(reference, out.poses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--lingbot-source", required=True, type=Path)
    parser.add_argument("--asym-source", required=True, type=Path)
    parser.add_argument("--asym-config", type=Path, help="Optional YAML config override for row5i/diagnostic ablations")
    parser.add_argument("--pi4-source", type=Path, help="Existing Row 5g-only file-backed Pi4 source copy")
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lingbot-compile", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    official = load_official(args.lingbot_source.resolve())
    plan = official.load_plan(args.plan)
    proto = plan["protocol"]
    if proto["dataset"] != "oxford" or proto["input_wh"] != [512, 384]:
        raise ValueError("Expected a frozen official 512x384 Oxford plan")
    row = next(row for row in plan["scenes"] if row["name"] == args.scene)
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "result.json"
    if result_path.exists():
        raise FileExistsError(f"Existing route receipt is immutable: {result_path}")
    global np, torch
    import numpy as np
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.device_count() != 1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected one NVIDIA B200")
    uid, used_mib, total_mib = gpu_memory()
    start = time.perf_counter()
    report = dict(method=args.method, scene=args.scene, plan_id=plan["plan_id"], protocol=proto["name"],
                  input_scope=proto["input_scope"], input_wh=proto["input_wh"], frame_count=len(row["raw_ids"]),
                  raw_ids_sha256=hashlib.sha256(json.dumps(row["raw_ids"]).encode()).hexdigest(),
                  input_sha256=hashlib.sha256(json.dumps(row["image_sha256"]).encode()).hexdigest(),
                  gpu=torch.cuda.get_device_name(0), gpu_uuid=uid, gpu_total_mib=total_mib,
                  gpu_memory_before_mib=used_mib, torch=torch.__version__, official_scorer_revision=OFFICIAL_COMMIT,
                  adapter_sha256=sha256(Path(__file__)),
                  geometry_output="pose_and_dense" if proto["kind"] == "dense" else "pose")
    timer = Timing()
    width, height = proto["input_wh"]
    args.plan = args.plan.resolve()
    args.assets = args.assets.resolve()
    args.asym_source = args.asym_source.resolve()
    with tempfile.TemporaryDirectory(dir=args.output, prefix="scratch-") as name:
        scratch = Path(name)
        out = Outputs(scratch, len(row["raw_ids"]), height, width, proto["kind"] == "dense")
        try:
            with torch.inference_mode():
                rgb = staged_rgb(row, proto["input_wh"], scratch)
                if args.method == "lingbot-map-v2-causal":
                    report["model"] = lingbot(args, plan, row, rgb, out, timer)
                elif args.method == "stable3r-bounded":
                    report["model"] = stable3r(args, rgb, proto["input_wh"], out, timer)
                elif args.method in ("row5g", "row5i"):
                    report["model"] = row5g(args, rgb, proto["input_wh"], out, timer, scratch)
                else:
                    report["model"] = pi4_joint(args, rgb, out, timer)
        except torch.OutOfMemoryError as error:
            report.update(status="cuda_oom" if used_mib < 1024 else "oom_needs_exclusive_retry", error=str(error))
        if "status" not in report:
            out.flush()
            report["prediction_receipts"] = {path.name: sha256(path) for path in sorted(scratch.glob("*.npy"))}
            if out.fit_error:
                report["pinhole_fit_px_scene_medians"] = np.median(out.fit_error, axis=0).tolist()
            report["seconds_through_prediction_save"] = time.perf_counter() - start
            score_start = time.perf_counter()
            report["metrics"] = score(args, plan, row, out)
            packages = ["numpy", "scipy"] + (["open3d"] if proto["kind"] == "dense" else [])
            report["scorer_versions"] = {name: version(name) for name in packages}
            report["scoring_seconds"] = time.perf_counter() - score_start
            report["status"] = "scored"
        report["vram_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        report["vram_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        report["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        report["first_prediction_seconds"] = timer.first
        report["first_prediction_scope"] = timer.first_scope
        report["final_inference_seconds"] = timer.final
        report["inference_wall_elapsed_seconds"] = time.perf_counter() - start
        report["timing_scope"] = (
            "cold scene; model load and staging included in through-prediction-save, "
            "excluded from first/final inference; H2D transfers and streamed prediction copies are timed; "
            "final output conversion, hashing and official scoring are measured separately"
        )
        write_json(result_path, report)
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
