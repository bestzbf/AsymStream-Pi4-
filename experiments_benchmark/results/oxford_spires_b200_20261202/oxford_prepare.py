#!/usr/bin/env python3
"""Acquire pinned Oxford Spires cam0 data and reproduce the LingBot v1 pose export."""

from __future__ import annotations

import argparse
import ast
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import shutil
import sys
import time
from urllib.request import Request, urlopen
import zipfile


REPOSITORY = "ori-drs/oxford_spires_dataset"
OXFORD_REVISION = "6dd5b6ec224e098b1dc1a795668392fc3d3e8d81"
PREPROCESS_REVISION = "0d9b790b395b7aa09860e9b4c08d8b46cf7620fe"
PREPROCESS_SHA256 = "0ab682e8362d6c8da743a45d8c76b69c2de5eda540a0423b1c07460a0469287d"
ROUTES = {
    "2024-05-20-bodleian-library-02": 4966,
    "2024-03-18-christ-church-02": 11775,
    "2024-03-18-christ-church-03": 6204,
    "2024-03-20-christ-church-05": 3961,
    "2024-03-12-keble-college-02": 5969,
    "2024-03-12-keble-college-03": 5682,
    "2024-03-12-keble-college-04": 13518,
    "2024-03-12-keble-college-05": 11544,
    "2024-03-13-observatory-quarter-01": 5746,
    "2024-03-13-observatory-quarter-02": 5469,
}
DENSE_COUNTS = {route: 3840 for route in ROUTES}
DENSE_COUNTS["2024-03-18-christ-church-02"] = 3821
DENSE_COUNTS["2024-03-13-observatory-quarter-02"] = 3839

CALIBRATION = ("calibration/cam0.yaml", "calibration/cam-lidar-imu.yaml")
CHUNK = 8 * 1024 * 1024


def digest(path, algorithm, git_blob=False):
    out = hashlib.new(algorithm)
    if git_blob:
        out.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            out.update(chunk)
    return out.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


@dataclass
class Artifact:
    path: str
    size: int
    sha256: str | None
    oid: str

    @classmethod
    def read(cls, row):
        return cls(row["path"], row["size"], row.get("lfs", {}).get("oid"), row["oid"])

    def valid(self, destination):
        if not destination.is_file() or destination.stat().st_size != self.size:
            return False
        if self.sha256:
            return digest(destination, "sha256") == self.sha256
        return digest(destination, "sha1", git_blob=True) == self.oid


class Dataset:
    def __init__(self, metadata_host, file_host, source_manifest=None):
        self.metadata_host = metadata_host.rstrip("/")
        self.file_host = file_host.rstrip("/")
        self.artifacts = None
        if source_manifest:
            manifest = json.loads(source_manifest.read_text())
            if manifest.get("revision") != OXFORD_REVISION:
                raise ValueError("Oxford source manifest does not match pinned release")
            self.artifacts = {
                path: Artifact(path, record["size"], record.get("sha256"), record["git_oid"])
                for path, record in manifest["files"].items()
            }

    def list(self, directory):
        if self.artifacts is not None:
            return {
                path: record for path, record in self.artifacts.items()
                if path.startswith(directory.rstrip("/") + "/")
            }
        url = f"{self.metadata_host}/api/datasets/{REPOSITORY}/tree/{OXFORD_REVISION}/{directory}?recursive=true&expand=false"
        with urlopen(url, timeout=25) as response:
            rows = json.load(response)
        return {row["path"]: Artifact.read(row) for row in rows if row["type"] == "file"}

    def url(self, artifact):
        return f"{self.file_host}/datasets/{REPOSITORY}/resolve/{OXFORD_REVISION}/{artifact.path}"

    @contextmanager
    def open_range(self, artifact, begin, end):
        request = Request(self.url(artifact), headers={
            "Range": f"bytes={begin}-{end - 1}",
            "Accept-Encoding": "identity",
        })
        with urlopen(request, timeout=90) as response:
            required_range = f"bytes {begin}-{end - 1}/{artifact.size}"
            if response.status != 206 or response.headers.get("Content-Range") != required_range:
                raise IOError(f"Range query not honored for {artifact.path}: expected {required_range}")
            yield response

    def download(self, artifact, raw_root):
        destination = raw_root / artifact.path
        if artifact.valid(destination):
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(f"{destination.suffix}.part")
        begin = partial.stat().st_size if partial.exists() else 0
        if begin > artifact.size:
            raise IOError(f"Partial file exceeds pinned byte count: {partial}")
        if not begin:
            with urlopen(self.url(artifact), timeout=90) as response, partial.open("wb") as f:
                shutil.copyfileobj(response, f, CHUNK)
        elif begin < artifact.size:
            with self.open_range(artifact, begin, artifact.size) as response, partial.open("ab") as f:
                shutil.copyfileobj(response, f, CHUNK)
        if not artifact.valid(partial):
            raise IOError(f"Pinned length or digest mismatch: {partial}")
        partial.replace(destination)
        return destination


class ZipIndexReader(io.RawIOBase):
    """Read only the ZIP index windows required by zipfile, caching them for staging."""

    def __init__(self, dataset, artifact):
        self.dataset = dataset
        self.artifact = artifact
        self.offset = 0
        self.windows = []

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        if whence == 0:
            new = offset
        elif whence == 1:
            new = self.offset + offset
        elif whence == 2:
            new = self.artifact.size + offset
        else:
            raise ValueError("Unknown seek mode")
        if new < 0:
            raise OSError("negative seek")
        self.offset = new
        return self.offset

    def read(self, n=-1):
        begin = self.offset
        end = self.artifact.size if n == -1 else min(begin + n, self.artifact.size)
        if end <= begin:
            return b""
        for start, data in self.windows:
            if start <= begin and end <= start + len(data):
                self.offset = end
                return data[begin - start:end - start]
        if end - begin > 64 * 1024 * 1024:
            raise IOError("ZIP index unexpectedly larger than 64 MiB")
        with self.dataset.open_range(self.artifact, begin, end) as response:
            data = response.read(end - begin + 1)
        if len(data) != end - begin:
            raise IOError("Short or oversized ZIP index response")
        self.windows.append((begin, data))
        self.offset = end
        return data


def indexed_cam0(dataset, artifact):
    reader = ZipIndexReader(dataset, artifact)
    with zipfile.ZipFile(reader) as archive:
        # Full local header, payload and optional descriptor lie in the
        # half-open region from this local header to the next local header.
        ordered = sorted(archive.infolist(), key=lambda x: x.header_offset)
        stops = [member.header_offset for member in ordered[1:]] + [archive.start_dir]
        members = [(member, end) for member, end in zip(ordered, stops)
                   if member.filename.startswith("cam0/") and member.filename.lower().endswith(".jpg")]
    if not members:
        raise IOError("Pinned ZIP contains no camera-zero JPEG members")
    intervals = []
    for member, end in members:
        start = member.header_offset
        if end <= start or end - start < member.compress_size:
            raise IOError(f"Inconsistent ZIP member interval: {member.filename}")
        if intervals and start - intervals[-1][1] <= 2 * 1024 * 1024:
            intervals[-1][1] = end
        else:
            intervals.append([start, end])
    chunks = [(offset, min(offset + 64 * 1024 * 1024, end))
              for start, end in intervals for offset in range(start, end, 64 * 1024 * 1024)]
    return members, reader.windows, chunks


def association_counts(members, gt_file, dataset):
    with urlopen(dataset.url(gt_file), timeout=25) as response:
        payload = response.read(gt_file.size + 1)
    actual_oid = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
    if len(payload) != gt_file.size or actual_oid != gt_file.oid:
        raise ValueError(f"Unexpected GT identity for {gt_file.path}")
    stamps = sorted(float(line.split()[0]) for line in payload.decode().splitlines()
                    if line.strip() and not line.lstrip().startswith("#"))
    accepted = []
    for member, _ in sorted(members, key=lambda row: row[0].filename):
        stamp = float(Path(member.filename).stem)
        nearest = bisect_left(stamps, stamp)
        neighbors = stamps[max(nearest - 1, 0):nearest + 1]
        accepted.append(any(abs(t - stamp) <= 0.1 for t in neighbors))
    return {"full_associated": sum(accepted), "dense_prefix_associated": sum(accepted[:3840])}


def stage_camera_zip(dataset, artifact, raw_root, inspect=False, gt_file=None, probe=False):
    members, index, intervals = indexed_cam0(dataset, artifact)
    nbytes = sum(end - begin for begin, end in intervals) + sum(len(data) for _, data in index)
    report = {"pinned_source_sha256": artifact.sha256, "source_bytes": artifact.size,
              "cam0_members": len(members), "selected_bytes": nbytes, "range_requests": len(intervals)}
    probe_result = {}
    if gt_file:
        probe_result.update(association_counts(members, gt_file, dataset))
    if probe:
        reader = ZipIndexReader(dataset, artifact)
        start = time.monotonic()
        with zipfile.ZipFile(reader) as archive:
            jpeg = archive.read(members[0][0].filename)
        if not jpeg.startswith(b"\xff\xd8"):
            raise IOError("Sample payload is not JPEG")
        probe_result.update(probe_jpeg_bytes=len(jpeg), probe_seconds=time.monotonic() - start)
    print(json.dumps({"source": artifact.path, **report, **probe_result}), flush=True)
    if inspect:
        return {**report, **probe_result}
    destination = raw_root / artifact.path
    destination.parent.mkdir(parents=True, exist_ok=True)
    marker = destination.with_suffix(".cam0.json")
    if destination.is_file() and marker.is_file() and json.loads(marker.read_text()) == report:
        return
    if artifact.valid(destination):
        return
    partial = destination.with_suffix(".cam0.part")
    progress = destination.with_suffix(".cam0.ranges.json")
    state = json.loads(progress.read_text()) if progress.is_file() and partial.is_file() else {}
    if state.get("artifact") != artifact.sha256:
        state = {"artifact": artifact.sha256, "ranges": []}
        with partial.open("wb") as f:
            f.truncate(artifact.size)
    complete = set(tuple(x) for x in state["ranges"])
    with partial.open("r+b") as f:
        for begin, data in index:
            f.seek(begin)
            f.write(data)
        for begin, end in intervals:
            if (begin, end) in complete:
                continue
            for attempt in range(4):
                f.seek(begin)
                try:
                    with dataset.open_range(artifact, begin, end) as response:
                        needed = end - begin
                        while needed:
                            chunk = response.read(min(needed, CHUNK))
                            if not chunk:
                                raise IOError("Short camera payload response")
                            f.write(chunk)
                            needed -= len(chunk)
                    break
                except (OSError, ValueError) as exc:
                    if attempt == 3:
                        raise
                    print(f"Camera range retry {attempt + 1}: {type(exc).__name__}", file=sys.stderr, flush=True)
                    time.sleep(2 ** attempt)
            f.flush()
            complete.add((begin, end))
            state["ranges"] = sorted(complete)
            write_json(progress, state)
    # ZIP enforces CRC32 for every JPEG when the upstream preprocessing reads it.
    # Check first and last now to validate that byte ranges were placed correctly.
    with zipfile.ZipFile(partial) as archive:
        for member, _ in (members[0], members[-1]):
            if not archive.read(member.filename).startswith(b"\xff\xd8"):
                raise IOError(f"Non-JPEG payload: {member.filename}")
    partial.replace(destination)
    write_json(marker, report)


def prepare_one(module, raw_root, full_root, route):
    import cv2
    import numpy as np

    expected = ROUTES[route]
    short_route = re.sub(r"^\d{4}-\d{2}-\d{2}-", "", route)
    destination = full_root / short_route
    marker = destination / "verified.json"
    identity = {
        "images": expected,
        "oxford_revision": OXFORD_REVISION,
        "lingbot_preprocess_revision": PREPROCESS_REVISION,
        "mode": "full_cam0_preserve_missing_gt",
    }
    if marker.is_file() and all(json.loads(marker.read_text()).get(k) == v for k, v in identity.items()):
        print(f"Already verified {short_route} ({expected} frames)", flush=True)
        return
    if destination.exists():
        raise ValueError(f"Prepared destination exists without matching provenance: {destination}")
    working_root = full_root / ".staging"
    working_root.mkdir(exist_ok=True, parents=True)
    staged = working_root / short_route
    image_dir = staged / "images"
    image_dir.mkdir(exist_ok=True, parents=True)

    calib_dir = raw_root / "calibration"
    matrix, distortion, width, height = module.load_cam0_intrinsics(calib_dir / "cam0.yaml")
    rectifier = module.ImageRectifier(matrix, distortion, width, height)
    camera_from_lidar = module.load_T_cam0_lidar(calib_dir / "cam-lidar-imu.yaml")
    lidar_from_base = np.linalg.inv(module.build_T_base_lidar())
    base_from_camera = np.linalg.inv(camera_from_lidar @ lidar_from_base)
    seq_dir = raw_root / "sequences" / route
    trajectory = seq_dir / "processed" / "trajectory" / "gt-tum.txt"
    stamps, rows = module.load_tum(trajectory)
    images_zip = seq_dir / "raw" / "images.zip"
    poses = np.full((expected, 4, 4), np.nan, dtype=np.float64)
    matched = 0
    with zipfile.ZipFile(images_zip) as archive:
        members = sorted(name for name in archive.namelist()
                         if name.startswith("cam0/") and name.lower().endswith(".jpg"))
        if len(members) != expected:
            raise ValueError(f"{route}: got {len(members)} raw cam0 frames; expected {expected}")
        for i, member in enumerate(members):
            source_stamp = float(Path(member).stem)
            nearest, _ = module.find_nearest(source_stamp, stamps, 0.1)
            name = image_dir / f"{i:06d}.png"
            if nearest is not None:
                poses[i] = module.tum_line_to_T_WB(rows[nearest]) @ base_from_camera
                matched += 1
            if name.is_file():
                continue
            encoded_image = archive.read(member)
            image = cv2.imdecode(np.frombuffer(encoded_image, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (height, width):
                raise ValueError(f"Invalid original camera image: {member}")
            rectified = rectifier.rectify(image)
            temporary = name.with_suffix(".tmp.png")
            if not cv2.imwrite(str(temporary), rectified):
                raise IOError(f"Could not write rectified camera image: {temporary}")
            temporary.replace(name)
            if (i + 1) % 500 == 0:
                print(f"{short_route}: rectified {i + 1}/{expected}", flush=True)

    finite = np.isfinite(poses).all(axis=(1, 2))
    if not np.allclose(poses[finite, 3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError(f"Invalid camera-to-world matrices: {route}")
    if not np.allclose(np.linalg.det(poses[finite, :3, :3]), 1.0, atol=1e-5):
        raise ValueError(f"Invalid camera rotations: {route}")
    if matched == 0 or matched != int(finite.sum()):
        raise ValueError(f"Invalid count of matched ground truths: {route}")
    np.savetxt(staged / "poses_c2w.txt", poses.reshape(-1, 16), fmt="%.10f")
    (staged / "camera_source_names.txt").write_text("\n".join(members) + "\n")
    (staged / "intrinsics.txt").write_text(
        f"{rectifier.fx:.10f} {rectifier.fy:.10f} {rectifier.cx:.10f} {rectifier.cy:.10f} {width} {height}\n"
    )
    write_json(staged / "verified.json", {**identity, "matched_poses": matched})
    staged.rename(destination)
    print(f"Verified {short_route}: {expected} frames, {matched} GT poses", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "fetch", "prepare", "all"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--route", action="append", choices=sorted(ROUTES))
    parser.add_argument("--metadata-host", default="https://huggingface.co")
    parser.add_argument("--source-manifest", type=Path, help="Use pinned official Git/LFS metadata")
    parser.add_argument("--file-host", default="https://huggingface.co")
    parser.add_argument("--full-zip", action="store_true", help="Download and verify the full three-camera LFS ZIP")
    parser.add_argument("--upstream-preprocessor", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--check-associations", action="store_true", help="Inspect timestamps and verify full and dense-prefix counts")
    parser.add_argument("--probe-jpeg", action="store_true", help="Check a camera JPEG via the same range API and CRC")
    args = parser.parse_args()
    routes = args.route or sorted(ROUTES, key=ROUTES.get)
    raw_root = args.root / "official_raw"
    full_root = args.root / "oxford_full"
    source = Dataset(args.metadata_host, args.file_host, args.source_manifest)
    if args.action in ("inspect", "fetch", "all"):
        calibration = source.list("calibration")
        if args.action != "inspect":
            for path in CALIBRATION:
                source.download(calibration[path], raw_root)

        def fetch(route):
            prefix = f"sequences/{route}"
            files = source.list(prefix)
            image_zip = files[prefix + "/raw/images.zip"]
            gt_file = files[prefix + "/processed/trajectory/gt-tum.txt"]
            if args.action == "inspect":
                counts = stage_camera_zip(source, image_zip, raw_root, inspect=True,
                                          gt_file=gt_file if args.check_associations else None,
                                          probe=args.probe_jpeg)
                if counts and args.check_associations and (
                    counts["cam0_members"] != ROUTES[route]
                    or counts["dense_prefix_associated"] != DENSE_COUNTS[route]
                ):
                    raise ValueError(f"{route}: pinned counts differ: {counts}")
                return
            source.download(gt_file, raw_root)
            if args.full_zip:
                print(json.dumps({"source": image_zip.path, "source_bytes": image_zip.size,
                                  "pinned_source_sha256": image_zip.sha256}), flush=True)
                source.download(image_zip, raw_root)
            else:
                stage_camera_zip(source, image_zip, raw_root)

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(fetch, routes))
    if args.action in ("prepare", "all"):
        if not args.upstream_preprocessor:
            parser.error("--upstream-preprocessor is required for prepare/all")
        spec = importlib.util.spec_from_file_location("lingbot_oxford", args.upstream_preprocessor)
        module = importlib.util.module_from_spec(spec)
        source = args.upstream_preprocessor.read_bytes()
        if hashlib.sha256(source).hexdigest() != PREPROCESS_SHA256:
            raise ValueError("Upstream LingBot preprocessor differs from pinned source")
        # Official RGB pose preparation never invokes the TLS helpers. Omit
        # their optional Open3D import in installations without that library.
        # Leave all official image and pose function bodies untouched.
        if importlib.util.find_spec("open3d") is None:
            tree = ast.parse(source, filename=str(args.upstream_preprocessor))
            tree.body = [
                node for node in tree.body
                if not (isinstance(node, ast.Import)
                        and [alias.name for alias in node.names] == ["open3d"])
            ]
            exec(compile(tree, str(args.upstream_preprocessor), "exec"), module.__dict__)
        else:
            spec.loader.exec_module(module)
        import cv2
        cv2.setNumThreads(1)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(lambda route: prepare_one(module, raw_root, full_root, route), routes))


if __name__ == "__main__":
    main()
