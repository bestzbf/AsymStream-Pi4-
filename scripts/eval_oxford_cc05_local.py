#!/usr/bin/env python3
"""Standalone RTX 5090 evaluator for Oxford Spires Christ Church-05 (3,961 frames, ~7.6 GiB VRAM).

Prepares rectified 512x384 cam0 frames + associated TUM GT poses once onto NAS scratch,
then runs any AsymStream-Pi4 config (Row 5g/5i/5j/7a/7b) using file-backed HostArrays so
host RAM & local NVMe stay tiny while matching B200's Sim(3) ATE & RPE@800 protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.config import load_config
from asymstream_pi4.geometry.sim3_stitcher import solve_weighted_sim3
from scripts.run_eval import build_pipeline, compute_run_provenance


def _parse_cam0_yaml(cam0_path: Path) -> Tuple[np.ndarray, np.ndarray, str]:
    raw = yaml.safe_load(cam0_path.read_text(encoding="utf-8"))
    node = raw.get("cam0", raw) if isinstance(raw, dict) else {}
    if isinstance(node.get("camera_matrix"), dict) and "data" in node["camera_matrix"]:
        k_mat = np.asarray(node["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
    else:
        intr = node.get("intrinsics", [1.0, 1.0, 0.0, 0.0])
        k_mat = np.array(
            [[float(intr[0]), 0.0, float(intr[2])], [0.0, float(intr[1]), float(intr[3])], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    if isinstance(node.get("distortion_coefficients"), dict) and "data" in node["distortion_coefficients"]:
        dist = np.asarray(node["distortion_coefficients"]["data"], dtype=np.float64).reshape(-1)
    else:
        dist = np.asarray(node.get("distortion_coeffs", [0.0, 0.0, 0.0, 0.0]), dtype=np.float64).reshape(-1)
    dmodel = str(node.get("distortion_model", "radtan")).lower()
    return k_mat, dist, dmodel


def _parse_t_base_cam0(extr_path: Path) -> np.ndarray:
    """Exact LingBot v1 Oxford chain: T_base_cam0 = inv(T_cam0_lidar @ inv(T_base_lidar))."""
    if not extr_path.is_file():
        return np.eye(4, dtype=np.float64)
    raw = yaml.safe_load(extr_path.read_text(encoding="utf-8")) or {}
    cam0 = raw.get("cam0", {})
    if "T_cam_lidar" not in cam0:
        return np.eye(4, dtype=np.float64)
    t_cam0_lidar = np.asarray(cam0["T_cam_lidar"], dtype=np.float64).reshape(4, 4)
    t_base_lidar = np.eye(4, dtype=np.float64)
    t_base_lidar[0, 0] = -1.0
    t_base_lidar[1, 1] = -1.0
    t_base_lidar[2, 3] = 0.124
    t_cam0_base = t_cam0_lidar @ np.linalg.inv(t_base_lidar)
    return np.linalg.inv(t_cam0_base)


def _parse_tum_poses(gt_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    ts_list: List[float] = []
    poses: List[np.ndarray] = []
    for line in gt_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 8:
            continue
        ts = float(parts[0])
        tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
        qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        mat[:3, 3] = [tx, ty, tz]
        ts_list.append(ts)
        poses.append(mat)
    return np.asarray(ts_list, dtype=np.float64), np.stack(poses, axis=0)


def _extract_ts_from_name(name: str) -> float:
    stem = Path(name).stem
    # Oxford Spires naming: e.g. 1710935600_123456789.png or 1710935600.123456.jpg
    for tok in reversed(stem.split("/")):
        clean = tok.replace("cam0_", "").replace("img_", "")
        if "_" in clean:
            parts = clean.split("_")
            if len(parts) >= 2 and parts[-2].isdigit() and parts[-1].isdigit():
                sec = float(parts[-2])
                nsec = float(parts[-1]) / (10.0 ** len(parts[-1]))
                return sec + nsec
        try:
            return float(clean)
        except ValueError:
            continue
    return -1.0


def prepare_cc05_on_nas(raw_root: Path, prep_dir: Path, out_wh: Tuple[int, int] = (512, 384)) -> Path:
    """Extract & rectify cam0 frames from images.zip once into NAS memmap + associated GT poses."""
    meta_path = prep_dir / "meta.json"
    rgb_path = prep_dir / "rgb_u8.npy"
    gt_path = prep_dir / "gt_poses.npy"
    if meta_path.is_file() and rgb_path.is_file() and gt_path.is_file():
        return prep_dir

    prep_dir.mkdir(parents=True, exist_ok=True)
    seq_dir = raw_root / "sequences" / "2024-03-20-christ-church-05"
    zip_path = seq_dir / "raw" / "images.zip"
    gt_txt = seq_dir / "processed" / "trajectory" / "gt-tum.txt"
    cam0_yaml = raw_root / "calibration" / "cam0.yaml"
    extr_yaml = raw_root / "calibration" / "cam-lidar-imu.yaml"

    k_mat, dist, dmodel = _parse_cam0_yaml(cam0_yaml)
    t_base_cam0 = _parse_t_base_cam0(extr_yaml)
    gt_ts, gt_poses_wb = _parse_tum_poses(gt_txt)
    gt_poses_raw = gt_poses_wb @ t_base_cam0[None, :, :]

    with zipfile.ZipFile(zip_path, "r") as zf:
        all_names = [
            n for n in zf.namelist()
            if ("cam0" in n.lower()) and n.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        if not all_names:
            all_names = [n for n in zf.namelist() if n.lower().endswith((".png", ".jpg", ".jpeg"))]
        all_names.sort(key=lambda n: (_extract_ts_from_name(n), n))
        n_frames = len(all_names)
        w_out, h_out = int(out_wh[0]), int(out_wh[1])
        rgb_mm = np.lib.format.open_memmap(
            str(rgb_path), mode="w+", dtype=np.uint8, shape=(n_frames, 3, h_out, w_out)
        )
        gt_assoc = np.full((n_frames, 4, 4), np.nan, dtype=np.float64)
        valid_mask = np.zeros(n_frames, dtype=bool)
        map1 = map2 = None

        for i, name in enumerate(all_names):
            buf = np.frombuffer(zf.read(name), dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            h_in, w_in = bgr.shape[:2]
            if map1 is None and (
                np.any(np.abs(dist) > 1e-8) or ("equidistant" in dmodel) or ("fisheye" in dmodel)
            ):
                if "equidistant" in dmodel or "fisheye" in dmodel:
                    new_k = k_mat.copy()
                    new_k[0, 2] = w_in / 2.0
                    new_k[1, 2] = h_in / 2.0
                    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
                        k_mat, dist[:4], np.eye(3), new_k, (w_in, h_in), cv2.CV_32FC1
                    )
                else:
                    new_k, _ = cv2.getOptimalNewCameraMatrix(k_mat, dist, (w_in, h_in), 0.0)
                    map1, map2 = cv2.initUndistortRectifyMap(
                        k_mat, dist, None, new_k, (w_in, h_in), cv2.CV_32FC1
                    )
            if map1 is not None and map2 is not None:
                bgr = cv2.remap(
                    bgr, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
                )
            rgb = cv2.cvtColor(cv2.resize(bgr, (w_out, h_out), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            rgb_mm[i] = np.transpose(rgb, (2, 0, 1))

            ts = _extract_ts_from_name(name)
            if ts > 0:
                idx = int(np.searchsorted(gt_ts, ts))
                cands = [c for c in (idx - 1, idx) if 0 <= c < len(gt_ts)]
                best = min(cands, key=lambda c: abs(gt_ts[c] - ts))
                if abs(gt_ts[best] - ts) <= 0.10:
                    gt_assoc[i] = gt_poses_raw[best]
                    valid_mask[i] = True
            if (i + 1) % 500 == 0 or (i + 1) == n_frames:
                print(f"[prep-cc05] {i + 1}/{n_frames} frames prepared (valid GT={int(valid_mask.sum())})", flush=True)

        rgb_mm.flush()
        np.save(str(gt_path), gt_assoc)
        np.save(str(prep_dir / "valid_gt_mask.npy"), valid_mask)
        meta = {
            "num_frames": n_frames,
            "valid_gt_frames": int(valid_mask.sum()),
            "wh": [w_out, h_out],
            "distortion_model": dmodel,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return prep_dir


def score_oxford_poses(pred_poses: np.ndarray, gt_poses: np.ndarray, valid_mask: np.ndarray) -> Dict[str, float]:
    """Compute Sim(3)-aligned ATE and RPE@400 / RPE@800 matching B200 Oxford scorer."""
    idx = np.where(valid_mask)[0]
    p_pred = pred_poses[idx].astype(np.float64)
    p_gt = gt_poses[idx].astype(np.float64)
    c_pred = p_pred[:, :3, 3]
    c_gt = p_gt[:, :3, 3]
    tf = solve_weighted_sim3(c_pred, c_gt, np.ones(len(idx), dtype=np.float64))
    aligned = tf.apply_camera_poses(p_pred)
    ate = float(np.sqrt(np.mean(np.sum((aligned[:, :3, 3] - c_gt) ** 2, axis=1))))

    def _rpe_gap(gap: int) -> Tuple[float, float]:
        if len(aligned) <= gap:
            return float("nan"), float("nan")
        t_errs, r_errs = [], []
        for i in range(len(aligned) - gap):
            j = i + gap
            rel_p = np.linalg.inv(aligned[i]) @ aligned[j]
            rel_g = np.linalg.inv(p_gt[i]) @ p_gt[j]
            err = np.linalg.inv(rel_g) @ rel_p
            t_errs.append(float(np.linalg.norm(err[:3, 3])))
            tr = float(np.clip((np.trace(err[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
            r_errs.append(float(np.degrees(np.arccos(tr))))
        return float(np.sqrt(np.mean(np.square(t_errs)))), float(np.sqrt(np.mean(np.square(r_errs))))

    rpe400_t, rpe400_r = _rpe_gap(400)
    rpe800_t, rpe800_r = _rpe_gap(800)
    return {
        "valid_gt_frames": int(len(idx)),
        "ate_m": ate,
        "sim3_scale": float(tf.scale),
        "rpe400_trans_m": rpe400_t,
        "rpe400_rot_deg": rpe400_r,
        "rpe800_trans_m": rpe800_t,
        "rpe800_rot_deg": rpe800_r,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Oxford Spires Christ Church-05 locally on RTX 5090")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--raw-root", type=str, required=True)
    parser.add_argument("--prep-dir", type=str, required=True)
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--save-poses", type=str, default=None)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()

    prep_dir = prepare_cc05_on_nas(Path(args.raw_root), Path(args.prep_dir))
    rgb_u8 = np.load(str(prep_dir / "rgb_u8.npy"), mmap_mode="r")
    gt_poses = np.load(str(prep_dir / "gt_poses.npy"))
    valid_mask = np.load(str(prep_dir / "valid_gt_mask.npy"))

    cfg = load_config(args.config, overrides=args.override)
    pipe = build_pipeline(cfg)
    rgb_f32 = torch.from_numpy(np.asarray(rgb_u8, dtype=np.float32) / 255.0)

    t0 = time.perf_counter()
    out = pipe.run(rgb_f32)
    infer_s = time.perf_counter() - t0

    metrics = score_oxford_poses(out.camera_poses, gt_poses, valid_mask)
    diag_keys = (
        "num_loop_edges",
        "loop_edges_pcm_kept",
        "loop_max_span_kept",
        "online_pgo_triggers",
        "loop_candidates_tried",
        "loop_skipped_radius",
        "loop_rejected_patch_geo",
        "loop_rejected_neural",
        "pgo_applied",
        "pgo_rejected_reason",
        "max_pgo_rot_deg",
        "max_pgo_log_scale",
        "max_seq_rot_deg",
        "max_seq_log_scale",
        "gnc_inlier_loops",
        "gcr_triggers",
        "gcr_skipped_global_covis",
        "gcr_rejected_rpe_guard",
        "num_basins",
        "basin_gcr_applied",
        "intra_basin_stiff_edges",
        "pg_init_cost",
        "pg_final_cost",
    )
    diag = {k: out.extra[k] for k in diag_keys if isinstance(out.extra, dict) and k in out.extra}
    payload = {
        "config_name": cfg.name,
        "provenance": compute_run_provenance(cfg),
        "num_frames": int(rgb_u8.shape[0]),
        "num_chunks": int(out.num_chunks),
        "peak_vram_gib": float(out.peak_vram_gib),
        "inference_seconds": float(infer_s),
        "metrics": metrics,
        "pipeline_diag": diag,
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.save_poses:
        sp = Path(args.save_poses)
        sp.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(sp), out.camera_poses.astype(np.float32))
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
