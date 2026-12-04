"""VGGT-Long with AsymStream's frozen geometry and Oxford scoring entry points."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Iterator

import numpy as np
from PIL import Image


METHOD = "vggt-long"
SOURCE_REVISION = "52711e462568f7d6410bf21400977869d6629226"
VGGT_SHA = "d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0"
WEIGHTS = {"VGGT": "model.pt", "SALAD": "dino_salad.ckpt", "DNIO": "dinov2_vitb14_pretrain.pth"}
MANIFEST_DIGESTS = {
    "5a9328a648e58c194dd465e5afac2f982c226215555c8687e9c9dc3cb0bd186c": ("tum_long", "test", 2),
    "f89984c548bd7a0699fe104a2a38f6641845e3002365b2c607c5db4a83eaf3c0": ("tum_dynamics", "test", 4),
    "ad8f806304ce5ef73365b7f2094cd5adcf3639330576232f316c7c432b80f3be": ("bonn", "test", 8),
    "a46ed72ac9170379ab9a02b8bf9e79cdc842ef7393dca521fcb0faf82f49d15a": ("pointodyssey", "test", 13),
}
OXFORD_DIGESTS = {
    "44b044b092395cd433baebc03e72b651455ccedd78da0dc20f9bd5df3e266854":
        ("33d602d3c1b66fd349d49b986b0e9b38d71af5ef0ddf13c8ac88a146c34f86e0", 3961),
    "67a5f5e4791414592601e2a4a9404e1be46d627ec3bc546fe1137b6b62e0c3ec":
        ("50b74f6b1b9a466842e2f6155903aa08a6e7013aad1890756b00b7652d348d92", 384),
}
OXFORD_BENCHMARK = "experiments_benchmark/results/oxford_spires_b200_20261202/run_oxford.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8 << 20), b""):
            digest.update(buf)
    return digest.hexdigest()


def verify_scope(kind: str, path: Path) -> None:
    raw = path.read_bytes()
    data = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    if kind == "matched":
        expected = MANIFEST_DIGESTS.get(digest)
        observed = data["dataset"], data["split"], len(data["sequences"])
    else:
        expected = OXFORD_DIGESTS.get(digest)
        scenes = data["scenes"]
        if len(scenes) != 1 or scenes[0]["name"] != "christ-church-05":
            raise ValueError("Expected a frozen Christ Church-05 plan")
        observed = data["plan_id"], len(scenes[0]["raw_ids"])
    if expected is None or observed != expected:
        raise ValueError(f"Input does not match the frozen {kind} B2 protocol: {path}")


def stage_rgb(rgb, folder: Path) -> None:
    """Serialize the prepared RGB tensor to lossless inputs for VGGT-Long."""
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError("Expected [T,3,H,W] RGB from the frozen loader")
    folder.mkdir()
    for i in range(len(rgb)):
        frame = rgb[i]
        if hasattr(frame, "detach"):
            frame = frame.detach().cpu().numpy()
        rgb_hwc = np.moveaxis(np.asarray(frame), 0, -1)
        if rgb_hwc.dtype != np.uint8:
            as_bytes = rgb_hwc * 255.0
            rounded = np.rint(as_bytes)
            if not np.isfinite(as_bytes).all() or as_bytes.min() < 0 or as_bytes.max() > 255:
                raise ValueError(f"Invalid normalized RGB at frame {i}")
            if not np.allclose(as_bytes, rounded, atol=3e-5, rtol=0):
                raise ValueError(f"Frozen frame {i} cannot be losslessly staged as RGB8")
            rgb_hwc = rounded.astype(np.uint8)
        Image.fromarray(rgb_hwc).save(folder / f"{i:06d}.png", compress_level=1)


def export_depth_and_intrinsics(depths, intrinsics, target_hw: tuple[int, int], scale: float):
    """Map float optical-axis depth, and K, from the upstream VGGT crop back to RGB coordinates."""
    import cv2

    depth = np.asarray(depths, dtype=np.float32)
    matrices = np.asarray(intrinsics, dtype=np.float32)
    H, W = target_hw
    width = 518
    resized_h = round(H * (width / W) / 14) * 14
    crop_top = max(0, (resized_h - 518) // 2)
    height = min(resized_h, 518)
    if depth.shape != (len(matrices), height, width) or matrices.shape != (len(matrices), 3, 3):
        raise ValueError(f"Unexpected VGGT shape for source {target_hw}: {depth.shape}, {matrices.shape}")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid Sim(3) scale: {scale}")
    sy, sx = resized_h / H, width / W
    to_model = np.array([[sx, 0, (sx - 1) / 2],
                         [0, sy, (sy - 1) / 2 - crop_top], [0, 0, 1]], dtype=np.float32)
    mapped_K = np.linalg.inv(to_model) @ matrices
    if not np.isfinite(mapped_K).all() or (mapped_K[:, (0, 1), (0, 1)] <= 0).any():
        raise ValueError("Invalid camera matrix in VGGT-Long export")

    source_y = ((np.arange(H, dtype=np.float32) + 0.5) * sy - 0.5 - crop_top)
    map_x, map_y = np.meshgrid(
        (np.arange(W, dtype=np.float32) + 0.5) * sx - 0.5, source_y,
    )
    covered_rows = (source_y >= -0.5) & (source_y < height - 0.5)
    result = np.empty((len(depth), H, W), dtype=np.float32)
    for i, frame in enumerate(depth):
        aligned = frame * scale
        if crop_top == 0:
            result[i] = cv2.resize(aligned, (W, H), interpolation=cv2.INTER_LINEAR)
        else:
            result[i] = cv2.remap(aligned, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            result[i, ~covered_rows] = np.nan
    return result, mapped_K


def load_poses(folder: Path, count: int) -> np.ndarray:
    packed = np.loadtxt(folder / "camera_poses.txt", dtype=np.float32, ndmin=2)
    if packed.shape != (count, 16):
        raise ValueError(f"Expected one flattened 4x4 C2W per RGB, got {packed.shape}")
    poses = packed.reshape(count, 4, 4)
    if not np.isfinite(poses).all() or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("VGGT-Long output contained nonfinite or nonhomogeneous C2W matrices")
    return poses


def depth_batches(pipeline, hw: tuple[int, int], count: int) -> Iterator[tuple[slice, np.ndarray, np.ndarray]]:
    """Export the portion of every chunk owned by the same later-overlap rule as the poses."""
    chunks = pipeline.chunk_indices
    cumulative = pipeline.sim3_list
    if not chunks or len(cumulative) != len(chunks) - 1:
        raise ValueError("Unexpected VGGT-Long cumulative Sim(3) graph")
    previous_end = 0
    for i, (start, end) in enumerate(chunks):
        stop = chunks[i + 1][0] if i + 1 < len(chunks) else end
        if start != previous_end or not start < stop <= end <= count:
            raise ValueError(f"VGGT-Long chunks cannot own an exact sequence prefix: {chunks}")
        path = Path(pipeline.result_unaligned_dir) / f"chunk_{i}.npy"
        # These object arrays were written by this run in its private temporary directory.
        arrays = np.load(path, allow_pickle=True).item()
        own = int(stop - start)
        depth = np.asarray(arrays["depth"])
        if depth.ndim == 2 and end - start == 1:
            depth = depth[None]
        if depth.shape[0] != end - start:
            raise ValueError(f"Chunk {i} depth count differs from its frame range")
        scale = 1.0 if i == 0 else float(np.asarray(cumulative[i - 1][0]).item())
        exported = export_depth_and_intrinsics(depth[:own], arrays["intrinsic"][:own], hw, scale)
        del arrays, depth
        yield slice(start, stop), *exported
        previous_end = stop
    if previous_end != count:
        raise ValueError("VGGT-Long depth coverage did not reach the last input frame")


@contextmanager
def upstream_dir(path: Path):
    previous_cwd = Path.cwd()
    previous_path = sys.path.copy()
    try:
        os.chdir(path)
        sys.path.insert(0, str(path))
        yield
    finally:
        os.chdir(previous_cwd)
        sys.path[:] = previous_path


class OfficialModel:
    def __init__(self, assets: Path):
        import yaml

        self.source = assets / "sources/vggt-long"
        self.weights = assets / "weights/vggt-long"
        revision = subprocess.check_output(["git", "-C", str(self.source), "rev-parse", "HEAD"],
                                           text=True).strip()
        if revision != SOURCE_REVISION:
            raise ValueError(f"Expected official VGGT-Long {SOURCE_REVISION}, found {revision}")
        if subprocess.check_output(["git", "-C", str(self.source), "diff", "HEAD", "--name-only"],
                                   text=True).strip():
            raise ValueError("VGGT-Long source has changed from the pinned revision")
        config_path = self.source / "configs/base_config.yaml"
        self.config = yaml.safe_load(config_path.read_text())
        if self.config["Weights"]["model"] != "VGGT" or self.config["Model"]["useDBoW"]:
            raise ValueError("Expected the published VGGT/SALAD defaults")
        self.config["Model"]["delete_temp_files"] = False
        self.config["Loop"]["SIM3_Optimizer"]["lang_version"] = "python"
        hashes = {}
        for key, name in WEIGHTS.items():
            path = self.weights / name
            hashes[name] = sha256(path)
            self.config["Weights"][key] = str(path.resolve())
        if hashes["model.pt"] != VGGT_SHA:
            raise ValueError("Expected the official facebook/VGGT-1B checkpoint digest")
        self.receipt = {
            "method": METHOD,
            "revision": revision,
            "weights_sha256": hashes,
            "original_config_sha256": sha256(config_path),
            "effective_config_sha256": hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest(),
            "chunk_size": self.config["Model"]["chunk_size"],
            "chunk_overlap": self.config["Model"]["overlap"],
            "offline_final_global_sim3": True,
            "loop_solver": "official_python",
            "depth_frame_owner": "last_covering_chunk",
            "adapter_sha256": sha256(Path(__file__).resolve()),
        }

    @contextmanager
    def predict(self, rgb, scratch: Path):
        image_dir = (scratch / "rgb").resolve()
        pred_dir = (scratch / "output").resolve()
        stage_rgb(rgb, image_dir)
        with upstream_dir(self.source):
            from vggt_long import VGGT_Long, warmup_numba

            warmup_numba()
            model = VGGT_Long(str(image_dir), str(pred_dir), self.config)
            model.run()
        expected_files = list(sorted(image_dir.glob("*.png")))
        if list(map(Path, model.img_list)) != expected_files or len(model.img_list) != len(rgb):
            raise ValueError("VGGT-Long input frame order differs from the frozen sample")
        yield model, load_poses(pred_dir, len(rgb))


def write_model_receipt(path: Path, receipt: dict) -> None:
    if path.is_file():
        if json.loads(path.read_text()) != receipt:
            raise ValueError(f"Existing output was bound to a different adapter/model: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(path)


def matched(args, model: OfficialModel) -> None:
    sys.path[:0] = [str(args.asym_source), str(args.asym_source / "scripts"),
                    str(args.asym_source / "experiments_benchmark")]
    import run_full_benchmark as benchmark

    def build_adapter(asset_root, library):
        def infer(rgb, query_xy, query_t):
            if query_xy is not None or query_t is not None:
                raise ValueError("VGGT-Long B2 exports geometry only")
            h, w = map(int, rgb.shape[-2:])
            # run_full_benchmark archives the resulting float32 memmap before releasing the sample.
            with TemporaryDirectory(prefix="vggt-long-", dir=args.output) as folder:
                scratch = Path(folder)
                final_depths = np.lib.format.open_memmap(
                    scratch / "depth_float32.npy", "w+", dtype=np.float32, shape=(len(rgb), h, w),
                )
                with model.predict(rgb, scratch) as (pipeline, poses):
                    for index, depth, _ in depth_batches(pipeline, (h, w), len(rgb)):
                        final_depths[index] = depth
                final_depths.flush()
                return {"camera_poses": poses, "depths": final_depths}
        return infer, "Official VGGT-Long, full-sequence retrieval and Sim(3) loop closure"

    benchmark.ADAPTERS[METHOD] = build_adapter
    write_model_receipt(args.output / "vggt_long_model.json", model.receipt)
    sys.argv = [str(benchmark.__file__), "--manifest", str(args.plan), "--method", METHOD,
                "--data-root", str(args.data_root), "--asset-root", str(args.assets),
                "--output", str(args.output)]
    benchmark.main()


def oxford(args, model: OfficialModel) -> None:
    path = args.asym_source / OXFORD_BENCHMARK
    spec = importlib.util.spec_from_file_location("oxford_vggt_long_benchmark", path)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)

    def infer(benchmark_args, rgb, out, timer):
        model_folder = Path(out.poses.filename).resolve().parent / "vg"
        model_folder.mkdir()
        timer.start()
        with model.predict(rgb, model_folder) as (pipeline, poses):
            if out.depths is None:
                out.append(poses)
            else:
                for index, depth, intrinsics in depth_batches(pipeline, out.hw, len(rgb)):
                    out.append(poses[index], depth=depth, intrinsics=intrinsics)
        timer.emitted("first and final output available after offline Sim(3) refinement")
        timer.finish()
        return model.receipt

    # The pinned Oxford runner routes methods outside its named streaming cases to pi4_joint.
    # Rebind that dispatch in this child process without changing the shared checkout.
    benchmark.METHODS = (*benchmark.METHODS, METHOD)
    benchmark.pi4_joint = infer
    sys.argv = [str(path), "--assets", str(args.assets), "--lingbot-source", str(args.lingbot_source),
                "--asym-source", str(args.asym_source), "--plan", str(args.plan), "--method", METHOD,
                "--scene", "christ-church-05", "--output", str(args.output)]
    benchmark.main()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("matched", "oxford"))
    parser.add_argument("--asym-source", required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--assets", required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--plan", required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--output", required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--data-root", type=lambda p: Path(p).resolve())
    parser.add_argument("--lingbot-source", type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    if args.kind == "matched" and args.data_root is None:
        parser.error("matched mode requires --data-root")
    if args.kind == "oxford" and args.lingbot_source is None:
        parser.error("Oxford mode requires --lingbot-source")
    verify_scope(args.kind, args.plan)
    model = OfficialModel(args.assets)
    {"matched": matched, "oxford": oxford}[args.kind](args, model)


if __name__ == "__main__":
    main()
