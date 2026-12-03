#!/usr/bin/env python3
"""Regenerate LingBot Oxford dense metric inputs and refs from pinned vendor TLS.

The output follows LingBot's released dense scorer, with an explicitly regenerated
reference because the original prepared depth bundle has no published digest.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


LINGBOT2_REVISION = "6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf"
REFERENCE_ORIGIN = "regenerated_vendor_tls_v1_projection_with_v2_scorer"
TLS = {
    "bodleian-library": "merged-cloud-1cm.e57",
    "christ-church": "merged-cloud-1cm.pcd",
    "keble-college": "merged-cloud-1cm.pcd",
    "observatory-quarter": "merged-clouds-5cm.pcd",
}
RAW_PREFIX = 3840
METRIC_STRIDE = 10


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def short_name(route):
    return route[11:]


def route_map(source):
    return {short_name(route): route for route in source.ROUTES}


def stage_clouds(source, args, sites):
    dataset = source.Dataset(args.metadata_host, args.file_host, args.source_manifest)
    assets = dataset.list("ground_truth_map")
    for site in sorted(sites):
        path = f"ground_truth_map/{site}/{TLS[site]}"
        item = assets[path]
        print(f"Staging {path} ({item.size:,} bytes)", flush=True)
        destination = dataset.download(item, args.root / "official_raw")
        result = {
            "reference_origin": REFERENCE_ORIGIN,
            "dataset_revision": source.OXFORD_REVISION,
            "source_path": path,
            "source_size": item.size,
            "source_sha256": item.sha256,
        }
        source.write_json(destination.with_suffix(".source.json"), result)
        print(json.dumps(result), flush=True)


def selection(poses, count_expected):
    import numpy as np

    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < RAW_PREFIX:
        raise ValueError("Expected full-length RGB-indexed C2W poses")
    good = np.isfinite(poses[:RAW_PREFIX]).all(axis=(1, 2))
    raw_indices = np.flatnonzero(good)
    if len(raw_indices) != count_expected:
        raise ValueError(f"Metric source has {len(raw_indices)} poses, expected {count_expected}")
    return raw_indices, list(range(0, len(raw_indices), METRIC_STRIDE))


def audit(source, root, scene):
    import numpy as np

    route = route_map(source)[scene]
    full = root / "oxford_full" / scene
    raw_scene = root / "official_raw" / "sequences" / route
    poses_file = full / "poses_c2w.txt"
    intrinsics_file = full / "intrinsics.txt"
    names_file = full / "camera_source_names.txt"
    verified = json.loads((full / "verified.json").read_text())
    if verified.get("oxford_revision") != source.OXFORD_REVISION:
        raise ValueError(f"{scene}: upstream asset pin differs")
    if verified.get("lingbot_preprocess_revision") != source.PREPROCESS_REVISION:
        raise ValueError(f"{scene}: exported full calibration pin differs")
    poses = np.loadtxt(poses_file).reshape(-1, 4, 4)
    names = names_file.read_text().splitlines()
    expected_full = source.ROUTES[route]
    if len(poses) != expected_full or len(names) != expected_full:
        raise ValueError(f"{scene}: full source count differs ({len(poses)}, {len(names)})")
    with zipfile.ZipFile(raw_scene / "raw" / "images.zip") as archive:
        zip_names = sorted(name for name in archive.namelist() if name.startswith("cam0/") and name.lower().endswith(".jpg"))
        if names != zip_names:
            raise ValueError(f"{scene}: rectified index and pinned raw ZIP index differ")
        source_crcs = {name: f"{archive.getinfo(name).CRC:08x}" for name in zip_names[:RAW_PREFIX]}

    metric_to_raw, metric_ids = selection(poses, source.DENSE_COUNTS[route])
    planned = [
        {
            "metric_id": j,
            "raw_id": int(metric_to_raw[j]),
            "source_camera_entry": names[int(metric_to_raw[j])],
            "source_camera_crc32": source_crcs[names[int(metric_to_raw[j])]],
        }
        for j in metric_ids
    ]
    report = {
        "scene": scene,
        "reference_origin": REFERENCE_ORIGIN,
        "source_route": route,
        "dataset_revision": source.OXFORD_REVISION,
        "lingbot_preprocess_revision": source.PREPROCESS_REVISION,
        "lingbot_scorer_revision": LINGBOT2_REVISION,
        "full_raw_rgb_count": expected_full,
        "source_raw_prefix": RAW_PREFIX,
        "metric_source_rgb_count": len(metric_to_raw),
        "metric_stride": METRIC_STRIDE,
        "metric_evaluated_count": len(metric_ids),
        "missing_gt_in_raw_prefix": np.flatnonzero(~np.isfinite(poses[:RAW_PREFIX]).all(axis=(1, 2))).tolist(),
        "full_camera_names_sha256": source.digest(names_file, "sha256"),
        "full_c2w_sha256": source.digest(poses_file, "sha256"),
        "calibration_sha256": source.digest(intrinsics_file, "sha256"),
        "raw_gt_tum_sha256": source.digest(raw_scene / "processed" / "trajectory" / "gt-tum.txt", "sha256"),
        "selected": planned,
    }
    return full, poses[metric_to_raw], metric_to_raw, report


def write_selected_sources(source, root, scene):
    import numpy as np

    full, selected_poses, to_raw, report = audit(source, root, scene)
    folder = root / "oxford_metric" / scene
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "frame_selection.json"
    if marker.exists():
        old = json.loads(marker.read_text())
        if old != report:
            raise ValueError(f"{scene}: existing dense selection changed; use a new output root")
    images = folder / "images"
    images.mkdir(exist_ok=True)
    for metric_id, raw_id in enumerate(to_raw):
        origin = full / "images" / f"{raw_id:06d}.png"
        if not origin.is_file():
            raise FileNotFoundError(origin)
        destination = images / f"{metric_id:06d}.png"
        if destination.is_symlink():
            if destination.resolve(strict=True) == origin.resolve(strict=True):
                continue
            raise ValueError(f"Unexpected RGB link: {destination}")
        destination.symlink_to(origin.resolve(strict=True))
    expected_names = [f"{j:06d}.png" for j in range(len(to_raw))]
    if sorted(p.name for p in images.glob("*.png")) != expected_names:
        raise ValueError(f"{scene}: dense image tree differs from accepted metric manifest")
    tmp_pose = folder / ".poses_c2w.txt.tmp"
    np.savetxt(tmp_pose, selected_poses.reshape(-1, 16), fmt="%.10f")
    tmp_pose.replace(folder / "poses_c2w.txt")
    shutil.copyfile(full / "intrinsics.txt", folder / "intrinsics.txt")
    source.write_json(marker, report)
    return folder, selected_poses, report


def e57_world_xyz(source, path):
    """Decode Cartesian scan records in chunks and preserve the E57 world frame."""
    import numpy as np
    import pye57

    output = path.with_suffix(".world_xyz.npy")
    receipt = output.with_suffix(".json")
    source_sha = source.digest(path, "sha256")
    if receipt.is_file():
        info = json.loads(receipt.read_text())
        if info["e57_sha256"] != source_sha or source.digest(output, "sha256") != info["world_xyz_sha256"]:
            raise ValueError("Bodleian E57 conversion provenance mismatch")
        return np.load(output, mmap_mode="r")[:info["valid_points"]]

    temp = output.with_suffix(".tmp.npy")
    written = 0
    scan_info = []
    fields = ["cartesianX", "cartesianY", "cartesianZ"]
    with pye57.E57(str(path)) as e57:
        headers = [e57.get_header(i) for i in range(e57.scan_count)]
        total = sum(h.point_count for h in headers)
        xyz = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(total, 3))
        for h in headers:
            need = set(fields) - set(h.point_fields)
            if need:
                raise ValueError(f"Bodleian merged E57 must contain Cartesian fields: {sorted(need)}")
            invalid_field = "cartesianInvalidState"
            has_invalid = invalid_field in h.point_fields
            arrays, buffers = e57.make_buffers(fields + ([invalid_field] if has_invalid else []), 262_144)
            reader = h.points.reader(buffers)
            scanned = 0
            prev = written
            try:
                while (size := reader.read()) > 0:
                    local = np.column_stack([arrays[key][:size] for key in fields])
                    good = np.isfinite(local).all(axis=1)
                    if has_invalid:
                        good &= arrays[invalid_field][:size] == 0
                    world = local[good] @ h.rotation_matrix.T + h.translation
                    xyz[written:written + len(world)] = world.astype(np.float32)
                    written += len(world)
                    scanned += size
            finally:
                reader.close()
            if scanned != h.point_count:
                raise ValueError(f"Truncated E57 scan ({scanned} vs {h.point_count})")
            scan_info.append({
                "raw_count": scanned,
                "valid_count": written - prev,
                "rotation_matrix": h.rotation_matrix.tolist(),
                "translation": h.translation.tolist(),
            })
        if written < 3:
            raise ValueError("No usable Bodleian TLS points")
        xyz.flush()
        del xyz
    temp.replace(output)
    source.write_json(receipt, {
        "e57_sha256": source_sha,
        "world_xyz_sha256": source.digest(output, "sha256"),
        "raw_points": total,
        "valid_points": written,
        "dtype": "float32",
        "scans": scan_info,
    })
    return np.load(output, mmap_mode="r")[:written]


def prepare_depth(v1, source, folder, poses, plan, tls_path, backend):
    import numpy as np
    import torch

    source_file = tls_path.with_suffix(".source.json")
    provenance = json.loads(source_file.read_text())
    if source.digest(tls_path, "sha256") != provenance["source_sha256"]:
        raise ValueError("Raw TLS file digest mismatch against vendor pin")
    if tls_path.suffix == ".e57":
        points = e57_world_xyz(source, tls_path)
    else:
        points, _ = v1.load_tls_cloud(tls_path)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError(f"Invalid TLS XYZ array for {plan['scene']}")
    fx, fy, cx, cy, width, height = np.loadtxt(folder / "intrinsics.txt")
    width, height = int(width), int(height)
    points_gpu = None
    if backend == "cuda":
        if not torch.cuda.is_available() or not v1.ensure_visibility_extension():
            raise RuntimeError("CUDA reference prep requires the pinned LingBot visibility extension")
        points_gpu = torch.from_numpy(np.array(points, dtype=np.float32, order="C", copy=True)).cuda()

    depth_root = folder / "depth"
    depth_root.mkdir(exist_ok=True)
    settings = {
        "near_m": 0.1,
        "far_m": 200.0,
        "visibility_threshold": 2.5,
        "visibility_radius": 20,
        "border_mask_px": 20,
        "backend": backend,
    }
    depth_marker = folder / "depth_parameters.json"
    receipt = {"source": provenance, "point_count": len(points), "parameters": settings,
               "frame_selection_sha256": source.digest(folder / "frame_selection.json", "sha256")}
    if depth_marker.is_file() and json.loads(depth_marker.read_text()) != receipt:
        raise ValueError("Existing depth inputs use a different backend or source; choose a new output")
    source.write_json(depth_marker, receipt)
    manifest = depth_root / "hashes.json"
    checksums = json.loads(manifest.read_text()) if manifest.exists() else {}
    for i, entry in enumerate(plan["selected"], 1):
        metric_id = entry["metric_id"]
        name = f"{metric_id:06d}.npy"
        dst = depth_root / name
        if dst.exists():
            expected = checksums.get(name)
            if expected and source.digest(dst, "sha256") == expected:
                continue
        depth, _ = v1.frustum_cull_and_project(
            points, poses[metric_id], fx, fy, cx, cy, width, height,
            near_plane=settings["near_m"], far_plane=settings["far_m"], pts_gpu=points_gpu,
        )
        filtered = v1.apply_visibility_filter(depth, fx, fy, cx, cy, threshold=2.5, radius=20)
        filtered[:20] = 0
        filtered[-20:] = 0
        filtered[:, :20] = 0
        filtered[:, -20:] = 0
        if not np.isfinite(filtered).all() or (filtered < 0).any():
            raise ValueError(f"Invalid TLS depth for {plan['scene']} metric frame {metric_id}")
        temp = dst.with_suffix(".tmp.npy")
        np.save(temp, filtered.astype(np.float32, copy=False), allow_pickle=False)
        temp.replace(dst)
        checksums[name] = source.digest(dst, "sha256")
        source.write_json(manifest, checksums)
        if i % 10 == 0:
            print(f"{plan['scene']}: projected {i}/{len(plan['selected'])} canonical metric views", flush=True)
    return receipt


def build_reference(source, args, scene, folder):
    root = args.lingbot2_root.resolve(strict=True)
    pin = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if pin != LINGBOT2_REVISION:
        raise ValueError(f"Expected LingBot2 Git pin {LINGBOT2_REVISION}, found {pin}")
    scope = ("preprocess", "benchmark")
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no", "--", *scope], text=True)
    if dirty:
        raise ValueError("Pinned LingBot2 preprocessing/scorer source has tracked local edits")
    reference_root = args.root / "references" / "oxford"
    reference_root.mkdir(parents=True, exist_ok=True)
    destination = reference_root / f"{scene}.reference.npz"
    marker = reference_root / f"{scene}.reference.json"
    provenance = {
        "scene": scene,
        "reference_origin": REFERENCE_ORIGIN,
        "lingbot_scorer_revision": LINGBOT2_REVISION,
        "frame_selection_sha256": source.digest(folder / "frame_selection.json", "sha256"),
        "depth_parameters_sha256": source.digest(folder / "depth_parameters.json", "sha256"),
        "depth_hash_manifest_sha256": source.digest(folder / "depth" / "hashes.json", "sha256"),
    }
    if destination.exists() and marker.exists():
        existing = json.loads(marker.read_text())
        if all(existing.get(k) == v for k, v in provenance.items()) and existing.get("reference_sha256") == source.digest(destination, "sha256"):
            print(f"Already verified: {destination}", flush=True)
            return
        raise ValueError(f"Reference provenance mismatch: {destination}")
    if destination.exists():
        raise FileExistsError(f"Raw reference exists without provenance: {destination}")
    with tempfile.TemporaryDirectory(prefix=f".{scene}.", dir=reference_root) as staging:
        staged_root = Path(staging)
        subprocess.run([
            sys.executable, str(root / "preprocess" / "dense.py"),
            "--protocol", "oxford_dense", "--root", str(args.root / "oxford_metric"),
            "--scene", scene, "--output", str(staged_root / "bundle"),
            "--build-reference", "--reference-root", str(staged_root),
        ], cwd=root, check=True)
        staged = staged_root / destination.name
        provenance["reference_sha256"] = source.digest(staged, "sha256")
        official_receipt = staged.with_suffix(".provenance.json")
        if official_receipt.is_file():
            official_receipt.replace(destination.with_suffix(".provenance.json"))
        source.write_json(marker, provenance)
        staged.replace(destination)
    print(json.dumps(provenance, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data-script", required=True, type=Path)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--metadata-host", default="https://huggingface.co")
    parser.add_argument("--file-host", default="https://huggingface.co")
    parser.add_argument("--scene", action="append", help="short route name (repeat or omit for all)")
    parser.add_argument("--lingbot1-prep", type=Path)
    parser.add_argument("--lingbot2-root", type=Path)
    parser.add_argument("--projection-backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("command", choices=("stage-tls", "audit", "prepare", "reference"))
    args = parser.parse_args()
    args.root = args.root.resolve()
    source = load_module("oxford_source_prep", args.data_script)
    routes = route_map(source)
    scenes = args.scene or list(routes)
    if bad := set(scenes) - routes.keys():
        parser.error(f"unknown scenes: {sorted(bad)}")
    if args.command == "stage-tls":
        stage_clouds(source, args, {s.rsplit("-", 1)[0] for s in scenes})
        return
    if args.command == "audit":
        for scene in scenes:
            _, _, _, receipt = audit(source, args.root, scene)
            receipt.pop("selected")
            print(json.dumps(receipt), flush=True)
        return
    if args.command == "reference" and args.lingbot2_root is None:
        parser.error("reference requires --lingbot2-root")
    if args.command == "prepare":
        if args.lingbot1_prep is None:
            parser.error("prepare requires --lingbot1-prep")
        if source.digest(args.lingbot1_prep, "sha256") != source.PREPROCESS_SHA256:
            raise ValueError("LingBot1 preparation source differs from the frozen vendor exporter")
        v1 = load_module("lingbot_oxford_legacy", args.lingbot1_prep)
    for scene in scenes:
        if args.command == "reference":
            build_reference(source, args, scene, args.root / "oxford_metric" / scene)
            continue
        folder, poses, plan = write_selected_sources(source, args.root, scene)
        site = scene.rsplit("-", 1)[0]
        cloud = args.root / "official_raw" / "ground_truth_map" / site / TLS[site]
        prepare_depth(v1, source, folder, poses, plan, cloud, args.projection_backend)


if __name__ == "__main__":
    main()
