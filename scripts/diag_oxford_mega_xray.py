#!/usr/bin/env python3
"""Fast B200 X-Ray Diagnostic for Oxford Spires Mega-Routes & Challenging Revisits.

Runs one exact frozen-Pi4 streaming pass (open-loop + Basin GCR, without PGO), evaluates GT revisit
recall/precision across cosine/pyramid/heading/radius regimes, runs subwindow Pi4 verification on a
globally stratified pool (<= 600 pairs covering the full route), compares true vs false feature
distributions (Track 1 analytical & Track 2 NeuralLoopFactorNet), and saves compact xray_cache.pt.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OXFORD_DIR = ROOT / "outputs_external/oxford_spires_20261202"
OFFICIAL = OXFORD_DIR / "lingbot-official"
ASSETS = ROOT / "benchmark_assets"
PI4_SRC = ASSETS / "sources/pi4"
for p in (
    str(ROOT),
    str(ROOT / "scripts"),
    str(ROOT / "experiments_benchmark"),
    str(OFFICIAL),
    str(PI4_SRC),
    str(ASSETS / "sources/flex_gemm"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from asymstream_pi4.config import load_config
from asymstream_pi4.geometry.sim3_stitcher import (
    Sim3Edge,
    Sim3PoseGraphOptimizer,
    Sim3Transform,
    solve_weighted_sim3,
    warp_trajectory_to_keyframe_poses,
)
import asymstream_pi4.pipelines.streaming_pipeline as streaming
from asymstream_pi4.pipelines.baselines import _world_points_from_local
from matched_baseline_adapters import build_tier1_pipeline


class HostArrays:
    """File-back massive FP32 buffers on disk like official run_oxford.py."""

    def __init__(self, work: Path, shape: Tuple[int, int, int]):
        self.work = work
        self.shapes = {shape, (*shape, 3)}
        self.index = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)

    def zeros(self, shape: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        dtype = np.dtype(kwargs.get("dtype", args[0] if args else np.float64))
        if isinstance(shape, tuple) and shape in self.shapes and dtype == np.float32:
            self.index += 1
            return np.memmap(self.work / f"geo-{self.index}.raw", mode="w+", dtype=dtype, shape=shape)
        return np.zeros(shape, *args, **kwargs)


def stage_rgb_parallel(image_paths: Sequence[str], wh: Tuple[int, int], scratch: Path) -> torch.Tensor:
    from PIL import Image
    from lingbot_map2.utils.load_fn import cover_resize

    width, height = int(wh[0]), int(wh[1])
    n = len(image_paths)
    mm = np.memmap(scratch / "rgb.f32", mode="w+", dtype=np.float32, shape=(n, height, width, 3))

    def _load_one(idx_path: Tuple[int, str]) -> None:
        i, p = idx_path
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
        mm[i] = cover_resize(arr, (width, height)) / 255.0

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(_load_one, enumerate(image_paths)))
    mm.flush()
    return torch.from_numpy(mm).permute(0, 3, 1, 2)


def sim3_ate(pred_poses: np.ndarray, gt_poses: np.ndarray) -> float:
    p = np.asarray(pred_poses, dtype=np.float64)
    g = np.asarray(gt_poses, dtype=np.float64)
    valid = np.isfinite(p[:, :3, 3]).all(axis=1) & np.isfinite(g[:, :3, 3]).all(axis=1)
    idx = np.where(valid)[0]
    if len(idx) < 3:
        return float("nan")
    c_p = p[idx, :3, 3]
    c_g = g[idx, :3, 3]
    tf = solve_weighted_sim3(c_p, c_g, np.ones(len(idx), dtype=np.float64))
    aligned = tf.apply_points(c_p)
    return float(np.sqrt(np.mean(np.sum((aligned - c_g) ** 2, axis=1))))


def _pyramid_sim(q_cur: Optional[Sequence[Optional[np.ndarray]]], q_src: Optional[Sequence[Optional[np.ndarray]]]) -> float:
    if not q_cur or not q_src:
        return 0.0
    best = -1.0
    for qc in q_cur:
        if qc is None:
            continue
        c = np.asarray(qc, dtype=np.float32)
        if c.shape[0] != 4:
            continue
        c = c / np.linalg.norm(c, axis=-1, keepdims=True).clip(min=1e-6)
        for qs in q_src:
            if qs is None:
                continue
            s = np.asarray(qs, dtype=np.float32)
            if s.shape[0] != 4:
                continue
            s = s / np.linalg.norm(s, axis=-1, keepdims=True).clip(min=1e-6)
            direct = float(np.mean(np.sum(c * s, axis=-1)))
            shift_rl = 0.5 * (float(np.dot(c[1], s[0])) + float(np.dot(c[3], s[2])))
            shift_lr = 0.5 * (float(np.dot(c[0], s[1])) + float(np.dot(c[2], s[3])))
            best = max(best, direct, shift_rl, shift_lr)
    return float(max(-1.0, best))


def _quantile_summary(vals: Sequence[float]) -> str:
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return "n=0"
    p10, p50, p75, p90 = np.percentile(arr, [10, 50, 75, 90])
    return f"n={len(arr)} p10={p10:.3f} p50={p50:.3f} p75={p75:.3f} p90={p90:.3f}"


def _pgo_eval_subset(
    chunk_sim3_init: List[Sim3Transform],
    seq_edges: List[Sim3Edge],
    loop_edges: List[Sim3Edge],
    global_poses: np.ndarray,
    chunk_keyframes: Dict[int, int],
    gt_poses: np.ndarray,
    robust_kernel: str,
    gnc_cbar: float = 0.25,
) -> Tuple[float, Dict[str, float]]:
    if not loop_edges:
        return sim3_ate(global_poses, gt_poses), {"init_cost": 0.0, "final_cost": 0.0}
    opt = Sim3PoseGraphOptimizer(
        max_iters=30,
        huber_delta=0.25,
        normalize_translation=True,
        robust_kernel=robust_kernel,
        gnc_cbar=gnc_cbar,
        gnc_stages=6,
    )
    opt_nodes, pg_stats = opt.optimize(chunk_sim3_init, seq_edges + loop_edges)
    kfs, tgts, scs = [], [], []
    for k in range(len(chunk_sim3_init)):
        kf = chunk_keyframes.get(k)
        if kf is None:
            continue
        delta = opt_nodes[k].compose(chunk_sim3_init[k].inverse())
        kfs.append(int(kf))
        tgts.append(delta.apply_camera_poses(global_poses[kf]))
        scs.append(float(delta.scale))
    warped, _, _ = warp_trajectory_to_keyframe_poses(global_poses, kfs, np.stack(tgts, axis=0), scs)
    return sim3_ate(warped, gt_poses), pg_stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--config", default="configs/ablations/row9_neural_factor_pgo.yaml")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-subwindows", type=int, default=600)
    args = parser.parse_args()

    t0 = time.perf_counter()
    upstream = importlib.import_module("benchmark.prepare")
    plan_path = OXFORD_DIR / "plans/routes/pose" / args.scene / "plan/plan.json"
    plan = upstream.load_plan(plan_path)
    row = next(r for r in plan["scenes"] if r["name"] == args.scene)
    gt_poses = np.load(plan_path.parent / row["gt_file"], mmap_mode="r", allow_pickle=False)
    wh = tuple(plan["protocol"]["input_wh"])

    cfg = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    w_cand = ASSETS / "weights/pi4/model.safetensors"
    if w_cand.is_file():
        cfg.weights_path = str(w_cand)
    cfg.sim3.enable_pose_graph_opt = False
    cfg.sim3.enable_loop_subwindow_pgo = True
    cfg.sim3.enable_online_incremental_pgo = False
    cfg.sim3.loop_require_regime2 = False
    cfg.sim3.loop_skip_when_gcr_applied = False
    cfg.sim3.loop_spatial_radius_ratio = 0.0
    cfg.sim3.loop_max_odom_heading_deg = 0.0
    min_loop_gap = max(2, int(cfg.sim3.loop_subwindow_min_chunk_gap))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=out_dir, prefix="xray-scratch-") as s_name:
        scratch = Path(s_name)
        rgb = stage_rgb_parallel(row["images"], wh, scratch)
        print(f"[{args.scene}] Staged {len(rgb)} RGB frames in {time.perf_counter() - t0:.1f}s", flush=True)

        pipe = build_tier1_pipeline(ASSETS, cfg, pi4_source=PI4_SRC)
        chunk_frames_map: Dict[int, List[int]] = {}
        chunk_keyframes: Dict[int, int] = {}
        captured_graph: Dict[str, Any] = {}
        pre_canon_p0: List[np.ndarray] = []
        sentinel_injected = [False]
        sentinel_verified = [False]

        orig_build_step = pipe.scheduler.build_step
        orig_record_place = pipe.anchor_mgr.record_chunk_place
        orig_canon = streaming.canonicalize_world_to_frame0

        def wrapped_build_step(*b_args: Any, **b_kwargs: Any) -> Any:
            step = orig_build_step(*b_args, **b_kwargs)
            c_idx = b_kwargs.get("chunk_idx")
            if c_idx is None and b_args:
                c_idx = int(b_args[0])
            if c_idx is not None:
                chunk_frames_map[int(c_idx)] = list(step.new_indices)
            return step

        def wrapped_record_place(c_idx: int, frame_ids: Sequence[int], protos: Any, **kw: Any) -> Any:
            if frame_ids:
                chunk_keyframes[int(c_idx)] = int(frame_ids[len(frame_ids) // 2])
            return orig_record_place(c_idx, frame_ids, protos, **kw)

        def wrapped_retrieve(*r_args: Any, **r_kwargs: Any) -> List[Tuple[int, float]]:
            # Inject 1 dummy hit on the first eligible chunk so _solve_pcm_and_pgo is guaranteed to run at end
            c_now = int(r_kwargs.get("current_chunk_idx", r_args[1] if len(r_args) > 1 else 0))
            if (not sentinel_injected[0]) and c_now >= min_loop_gap:
                sentinel_injected[0] = True
                return [(0, 1.0)]
            return []

        def wrapped_verify(*v_args: Any, **v_kwargs: Any) -> Sim3Edge:
            sentinel_verified[0] = True
            src_c = int(v_kwargs.get("src_chunk", v_args[1] if len(v_args) > 1 else 0))
            dst_c = int(v_kwargs.get("dst_chunk", v_args[2] if len(v_args) > 2 else min_loop_gap))
            return Sim3Edge(src=src_c, dst=dst_c, rel_sim3=Sim3Transform.identity(), weight=1.0, is_loop=True)

        def wrapped_solve_pgo(
            chunk_sim3_init: List[Sim3Transform],
            seq_edges: List[Sim3Edge],
            raw_loops: List[Sim3Edge],
            chunk_centers: Optional[Sequence[np.ndarray]],
            min_req_loops: int = 1,
        ) -> Tuple[List[Sim3Transform], List[Sim3Edge], Dict[str, float], bool, str, Dict[str, float]]:
            captured_graph["chunk_sim3_init"] = [
                Sim3Transform(float(t.scale), t.rotation.copy(), t.translation.copy()) for t in chunk_sim3_init
            ]
            captured_graph["seq_edges"] = list(seq_edges)
            captured_graph["chunk_centers"] = (
                [np.array(c, dtype=np.float64, copy=True) for c in chunk_centers]
                if chunk_centers is not None
                else None
            )
            return (
                list(chunk_sim3_init),
                [],
                {"init_cost": 0.0, "final_cost": 0.0, "iters": 0.0, "gnc_inlier_loops": 0.0},
                False,
                "xray_skip",
                {},
            )

        def wrapped_canon(poses: np.ndarray, **ckw: Any) -> Any:
            if not pre_canon_p0:
                pre_canon_p0.append(np.array(poses[0], dtype=np.float64, copy=True))
            return orig_canon(poses, **ckw)

        t_stream = time.perf_counter()
        host_arr = HostArrays(scratch, (len(rgb), wh[1], wh[0]))
        with (
            patch.object(streaming, "np", host_arr),
            patch.object(pipe.scheduler, "build_step", wrapped_build_step),
            patch.object(pipe.anchor_mgr, "record_chunk_place", wrapped_record_place),
            patch.object(pipe.anchor_mgr, "retrieve_loop_chunks", wrapped_retrieve),
            patch.object(pipe, "_verify_loop_closure_subwindow", wrapped_verify),
            patch.object(pipe, "_solve_pcm_and_pgo", wrapped_solve_pgo),
            patch.object(streaming, "canonicalize_world_to_frame0", wrapped_canon),
        ):
            out = pipe.run(rgb)
        print(
            f"[{args.scene}] Streaming pass done in {time.perf_counter() - t_stream:.1f}s "
            f"(chunks={out.num_chunks}, sentinel={sentinel_injected[0]}/{sentinel_verified[0]}, captured={'chunk_sim3_init' in captured_graph})",
            flush=True,
        )
        if "chunk_sim3_init" not in captured_graph:
            raise RuntimeError(
                f"Failed to capture graph from _solve_pcm_and_pgo: sentinel={sentinel_injected[0]}/{sentinel_verified[0]}"
            )

        # Put chunk_sim3_init in canonical frame-0 coordinates matching out.camera_poses
        global_poses = np.array(out.camera_poses, dtype=np.float32, copy=False)
        t0_mat = pre_canon_p0[0] if pre_canon_p0 else np.eye(4, dtype=np.float64)
        inv_t0_m = np.linalg.inv(t0_mat)
        inv_t0 = Sim3Transform(scale=1.0, rotation=inv_t0_m[:3, :3], translation=inv_t0_m[:3, 3])
        chunk_sim3_init = [inv_t0.compose(t) for t in captured_graph["chunk_sim3_init"]]
        seq_edges: List[Sim3Edge] = captured_graph["seq_edges"]
        n_chunks = len(chunk_sim3_init)
        open_ate = sim3_ate(global_poses, gt_poses)
        print(f"[{args.scene}] Open-Loop + Basin-GCR ATE = {open_ate:.3f} m", flush=True)

        # Refine chunk_keyframes using actual chunk midpoint
        for c_i, flist in chunk_frames_map.items():
            if flist:
                chunk_keyframes[c_i] = int(flist[len(flist) // 2])

        # Compute full pair-wise GT + retrieval statistics across all pairs (c_j - c_i >= 6)
        protos_map = pipe.anchor_mgr.chunk_place_protos
        pyrs_map = pipe.anchor_mgr.chunk_place_pyramids
        norm_protos: Dict[int, np.ndarray] = {}
        for c_i, plist in protos_map.items():
            arrs = []
            for p in plist:
                if p is not None:
                    v = np.asarray(p, dtype=np.float32).reshape(-1)
                    arrs.append(v / max(float(np.linalg.norm(v)), 1e-6))
            if arrs:
                norm_protos[c_i] = np.stack(arrs, axis=0)

        # Cumulative open-loop path length at chunk keyframes
        kf_pos = np.array([global_poses[chunk_keyframes[k], :3, 3] for k in range(n_chunks)], dtype=np.float64)
        cum_path = np.zeros(n_chunks, dtype=np.float64)
        for k in range(1, n_chunks):
            kf_a, kf_b = chunk_keyframes[k - 1], chunk_keyframes[k]
            seg = global_poses[kf_a : kf_b + 1, :3, 3].astype(np.float64)
            cum_path[k] = cum_path[k - 1] + (
                float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()) if len(seg) > 1 else 0.0
            )

        gt_mids = np.array([gt_poses[chunk_keyframes[k]] for k in range(n_chunks)], dtype=np.float64)
        gt_valid = np.isfinite(gt_mids[:, :3, 3]).all(axis=1)

        true_pairs: List[Dict[str, Any]] = []
        cand_pool_all: List[Tuple[int, int, float, float, bool, float, float, float, float]] = []
        min_gap = max(6, int(cfg.sim3.loop_subwindow_min_chunk_gap))
        for j in range(min_gap, n_chunks):
            pj = norm_protos.get(j)
            if pj is None:
                continue
            kf_j = chunk_keyframes[j]
            per_chunk_hits: List[Tuple[int, float, float, bool, float, float, float, float]] = []
            for i in range(0, j - min_gap + 1):
                pi = norm_protos.get(i)
                if pi is None:
                    continue
                gcos = float(np.clip((pj @ pi.T).max(), -1.0, 1.0))
                pcos = _pyramid_sim(pyrs_map.get(j), pyrs_map.get(i)) if (i in pyrs_map and j in pyrs_map) else gcos
                is_true = False
                gt_d = float("nan")
                gt_a = float("nan")
                if gt_valid[i] and gt_valid[j]:
                    gt_d = float(np.linalg.norm(gt_mids[j, :3, 3] - gt_mids[i, :3, 3]))
                    r_g = gt_mids[i, :3, :3].T @ gt_mids[j, :3, :3]
                    gt_a = float(np.degrees(np.arccos(float(np.clip((np.trace(r_g) - 1.0) * 0.5, -1.0, 1.0)))))
                    is_true = gt_d < 8.0

                kf_i = chunk_keyframes[i]
                r_o = global_poses[kf_i, :3, :3].astype(np.float64).T @ global_poses[kf_j, :3, :3].astype(np.float64)
                odom_h = float(np.degrees(np.arccos(float(np.clip((np.trace(r_o) - 1.0) * 0.5, -1.0, 1.0)))))
                path_l = max(float(cum_path[j] - cum_path[i]), 1e-4)
                odom_dr = float(np.linalg.norm(kf_pos[j] - kf_pos[i]) / path_l)

                if is_true:
                    true_pairs.append(
                        {
                            "span": j - i,
                            "gt_d": gt_d,
                            "gt_a": gt_a,
                            "gcos": gcos,
                            "pcos": pcos,
                            "odom_h": odom_h,
                            "odom_dr": odom_dr,
                        }
                    )
                if gcos >= 0.65:
                    per_chunk_hits.append((i, gcos, pcos, is_true, gt_d, gt_a, odom_h, odom_dr))

            if per_chunk_hits:
                per_chunk_hits.sort(key=lambda x: -x[1])
                long_thr = max(24, j // 3)
                longs = [h for h in per_chunk_hits if (j - h[0]) >= long_thr][:2]
                picked = list(longs)
                seen_i = {h[0] for h in picked}
                for h in per_chunk_hits:
                    if len(picked) >= 4:
                        break
                    if h[0] not in seen_i:
                        picked.append(h)
                        seen_i.add(h[0])
                for h in picked:
                    cand_pool_all.append((h[0], j, *h[1:]))

        # Print GT recall breakdown
        print(f"[{args.scene}] GT true revisit pairs (dist<8m): total={len(true_pairs)}", flush=True)
        for lbl, sub in (
            ("short(<50)", [t for t in true_pairs if t["span"] < 50]),
            ("long(>=50)", [t for t in true_pairs if t["span"] >= 50]),
        ):
            n_t = max(1, len(sub))
            print(
                f"  GT {lbl:10s} (N={len(sub):4d}): "
                f"gcos>=0.65:{sum(t['gcos']>=0.65 for t in sub)/n_t:.2f} "
                f"gcos>=0.70:{sum(t['gcos']>=0.70 for t in sub)/n_t:.2f} "
                f"gcos>=0.72:{sum(t['gcos']>=0.72 for t in sub)/n_t:.2f} | "
                f"pyr>=0.70:{sum(t['pcos']>=0.70 for t in sub)/n_t:.2f} "
                f"pyr>=0.72:{sum(t['pcos']>=0.72 for t in sub)/n_t:.2f} | "
                f"odomH<=85:{sum(t['odom_h']<=85 for t in sub)/n_t:.2f} "
                f"<=120:{sum(t['odom_h']<=120 for t in sub)/n_t:.2f} | "
                f"dr<=0.18:{sum(t['odom_dr']<=0.18 for t in sub)/n_t:.2f} "
                f"<=0.30:{sum(t['odom_dr']<=0.30 for t in sub)/n_t:.2f} "
                f"<=0.50:{sum(t['odom_dr']<=0.50 for t in sub)/n_t:.2f}",
                flush=True,
            )

        # Globally stratified selection across ALL chunks up to max_subwindows (never starve tail chunks!)
        if len(cand_pool_all) > args.max_subwindows:
            long_c = [c for c in cand_pool_all if (c[1] - c[0]) >= max(24, c[1] // 3)]
            short_c = [c for c in cand_pool_all if (c[1] - c[0]) < max(24, c[1] // 3)]
            n_long = min(len(long_c), int(args.max_subwindows * 0.65))
            idx_l = np.linspace(0, len(long_c) - 1, n_long, dtype=np.int64) if n_long > 0 else []
            sel_l = [long_c[int(k)] for k in idx_l]
            n_short = min(len(short_c), args.max_subwindows - len(sel_l))
            idx_s = np.linspace(0, len(short_c) - 1, n_short, dtype=np.int64) if n_short > 0 else []
            cand_eval = sel_l + [short_c[int(k)] for k in idx_s]
        else:
            cand_eval = cand_pool_all
        cand_eval.sort(key=lambda c: (c[1], c[0]))

        # Run frozen-Pi4 subwindow verification on all cand_eval
        half_k = max(4, min(28, int(cfg.sim3.loop_subwindow_half_frames)))
        h_img, w_img = int(rgb.shape[-2]), int(rgb.shape[-1])
        records: List[Dict[str, Any]] = []
        oracle_edges: List[Sim3Edge] = []
        local_pts_arr = out.local_points
        conf_arr = out.confidence
        dyn_arr = out.dynamic_mask

        def _pick_even(seq: List[int], cap: int) -> List[int]:
            if len(seq) <= cap:
                return list(seq)
            idx = np.linspace(0, len(seq) - 1, cap, dtype=np.int64)
            return [int(seq[int(i)]) for i in idx]

        t_ver = time.perf_counter()
        for idx_c, (src_c, dst_c, gcos, pcos, is_true, gt_d, gt_a, odom_h, odom_dr) in enumerate(cand_eval):
            fa = _pick_even(chunk_frames_map.get(src_c, []), half_k)
            fb = [f for f in _pick_even(chunk_frames_map.get(dst_c, []), half_k) if f not in set(fa)]
            if len(fa) < 3 or len(fb) < 3:
                continue
            loop_frames = fa + fb
            n_a = len(fa)
            with torch.inference_mode():
                imgs_l = rgb[loop_frames].unsqueeze(0).to(pipe.device)
                norm_l = pipe.adapter.normalize_images(imgs_l)
                l_geo = pipe.adapter.run_geometry(norm_l, frame_indices=loop_frames)
            l_loc = l_geo["local_points"][0].cpu().numpy()
            l_pos = l_geo["camera_poses"][0].cpu().numpy()
            l_ms = float(l_geo["metric_scale"][0].item())
            l_cf = l_geo["confidence"][0].cpu().numpy()
            l_world = _world_points_from_local(l_loc, l_pos, l_ms)
            l_pos_s = l_pos.copy()
            l_pos_s[:, :3, 3] *= l_ms
            l_loc_s = (l_loc * l_ms).astype(np.float32)

            ref_wa = _world_points_from_local(local_pts_arr[fa], global_poses[fa], 1.0)
            ref_wb = _world_points_from_local(local_pts_arr[fb], global_poses[fb], 1.0)
            sim3_a, st_a = pipe.stitcher.align_chunk(
                chunk_world_pts=l_world[:n_a],
                global_world_pts=ref_wa,
                chunk_geo_conf=l_cf[:n_a],
                global_geo_conf=conf_arr[fa],
                chunk_dyn_mask=dyn_arr[fa],
                global_dyn_mask=dyn_arr[fa],
                chunk_poses=l_pos_s[:n_a],
                global_poses=global_poses[fa],
            )
            sim3_b, st_b = pipe.stitcher.align_chunk(
                chunk_world_pts=l_world[n_a:],
                global_world_pts=ref_wb,
                chunk_geo_conf=l_cf[n_a:],
                global_geo_conf=conf_arr[fb],
                chunk_dyn_mask=dyn_arr[fb],
                global_dyn_mask=dyn_arr[fb],
                chunk_poses=l_pos_s[n_a:],
                global_poses=global_poses[fb],
            )
            sr_a = float(st_a.get("static_ratio", 0.0))
            sr_b = float(st_b.get("static_ratio", 0.0))
            if sr_a < 0.15 or sr_b < 0.15:
                continue
            res_a = float(st_a.get("rel_median_residual", st_a.get("median_residual", 1.0)))
            res_b = float(st_b.get("rel_median_residual", st_b.get("median_residual", 1.0)))
            scale_ld = abs(float(np.log(max(float(sim3_a.scale), 1e-6) / max(float(sim3_b.scale), 1e-6))))

            pick_a = sorted({0, n_a // 2, n_a - 1})
            n_b = len(fb)
            pick_b = sorted({0, n_b // 2, n_b - 1})
            best_cov = 0
            best_zerr = float("inf")
            for ia in pick_a:
                fa_g = fa[ia]
                for ib in pick_b:
                    fb_g = fb[ib]
                    jb = n_a + ib
                    intr_b = pipe._estimate_pinhole_from_local_pts(l_loc_s[jb])
                    ze, _, ncov = pipe._verify_cross_frame_static_pair(
                        l_pos_s[ia], l_pos_s[jb], l_loc_s[ia], l_loc_s[jb],
                        dyn_arr[fa_g], dyn_arr[fb_g], l_cf[ia], l_cf[jb], intr_b,
                        tau_motion=cfg.sim3.tau_motion,
                    )
                    if ncov > best_cov or (ncov == best_cov and np.isfinite(ze) and ze < best_zerr):
                        best_cov = int(ncov)
                        if np.isfinite(ze):
                            best_zerr = float(ze)

            corr_dst = sim3_a.compose(sim3_b.inverse())
            tr_c = float(np.clip((np.trace(corr_dst.rotation) - 1.0) * 0.5, -1.0, 1.0))
            corr_rot = float(np.degrees(np.arccos(tr_c)))

            sf_m, df_m = fa[len(fa) // 2], fb[len(fb) // 2]
            path_l = max(float(cum_path[dst_c] - cum_path[src_c]), 1e-4)
            c_dst = global_poses[df_m, :3, 3].astype(np.float64)
            shift_n = float(np.linalg.norm(corr_dst.apply_points(c_dst[None, :])[0] - c_dst))
            rel_shift = float(shift_n / path_l)

            sp_grid, gl_vec, p_stats = pipe.compute_loop_patch_geo_features(
                loop_poses_scaled=l_pos_s, loop_local_scaled=l_loc_s, loop_conf=l_cf,
                fa=fa, fb=fb, global_dyn=dyn_arr, get_dino_tokens_fn=pipe.adapter.get_frame_dino_tokens,
                sim3_a=sim3_a, sim3_b=sim3_b, stats_a=st_a, stats_b=st_b,
                proto_max_cos=gcos, proto_mean_cos=gcos, image_hw=(h_img, w_img),
                odom_heading_deg=odom_h, chunk_gap=(dst_c - src_c), rel_path_shift=rel_shift,
                corr_rot_deg=corr_rot, tau_motion=cfg.sim3.tau_motion,
            )
            p_loop = float("nan")
            info7 = None
            if pipe.neural_factor_net is not None:
                p_loop, info7 = pipe.neural_factor_net.score_loop(sp_grid, gl_vec, clamp=cfg.sim3.neural_factor_weight_clamp)

            rel_loop = chunk_sim3_init[src_c].inverse().compose(corr_dst.compose(chunk_sim3_init[dst_c]))
            err_t_m, err_r_deg, err_s_log = float("nan"), float("nan"), float("nan")
            if gt_valid[src_c] and gt_valid[dst_c]:
                ga_m = gt_mids[src_c]
                gb_m = gt_mids[dst_c]
                t_ga = Sim3Transform(scale=1.0, rotation=ga_m[:3, :3], translation=ga_m[:3, 3])
                t_gb = Sim3Transform(scale=1.0, rotation=gb_m[:3, :3], translation=gb_m[:3, 3])
                rel_gt = t_ga.inverse().compose(t_gb)
                diff_g = rel_gt.inverse().compose(rel_loop)
                err_t_m = float(np.linalg.norm(diff_g.translation))
                trg = float(np.clip((np.trace(diff_g.rotation) - 1.0) * 0.5, -1.0, 1.0))
                err_r_deg = float(np.degrees(np.arccos(trg)))
                err_s_log = abs(float(np.log(max(float(rel_loop.scale), 1e-6))))

            rec = {
                "src_c": int(src_c), "dst_c": int(dst_c), "span": int(dst_c - src_c),
                "is_true_gt": bool(is_true), "gt_dist_m": gt_d, "gt_ang_deg": gt_a,
                "gcos": gcos, "pcos": pcos, "odom_head_deg": odom_h, "odom_dist_ratio": odom_dr,
                "res_max": max(res_a, res_b), "scale_log_diff": scale_ld,
                "best_cross_covis": best_cov, "best_cross_z_err": best_zerr,
                "corr_rot_deg": corr_rot, "rel_path_shift": rel_shift,
                **{k: float(v) for k, v in p_stats.items()},
                "neural_p_loop": p_loop,
                "neural_info7": info7,
                "sp_grid": sp_grid, "gl_vec": gl_vec,
                "rel_sim3": rel_loop,
                "err_t_m": err_t_m, "err_r_deg": err_r_deg, "err_s_log": err_s_log,
            }
            records.append(rec)
            if is_true and max(res_a, res_b) <= 0.12 and best_cov >= 32:
                oracle_edges.append(
                    Sim3Edge(src=src_c, dst=dst_c, rel_sim3=rel_loop, weight=2.0, info_diag=info7, is_loop=True)
                )

        print(f"[{args.scene}] Evaluated {len(records)}/{len(cand_eval)} subwindows in {time.perf_counter() - t_ver:.1f}s", flush=True)
        for tag, flt in (
            ("TRUE_short(<50)", lambda r: r["is_true_gt"] and r["span"] < 50),
            ("TRUE_long(>=50)", lambda r: r["is_true_gt"] and r["span"] >= 50),
            ("FALSE_short(<50)", lambda r: not r["is_true_gt"] and r["span"] < 50),
            ("FALSE_long(>=50)", lambda r: not r["is_true_gt"] and r["span"] >= 50),
        ):
            sub = [r for r in records if flt(r)]
            print(f"  [{tag:16s}] count={len(sub)}", flush=True)
            if sub:
                for key in ("res_max", "best_cross_z_err", "corr_rot_deg", "rel_path_shift", "reproj_cos_med", "reproj_cos_p75", "lowe_margin_p75", "neural_p_loop", "err_r_deg"):
                    print(f"    {key:18s}: {_quantile_summary([x[key] for x in sub])}", flush=True)

        ate_huber, st_hub = _pgo_eval_subset(chunk_sim3_init, seq_edges, oracle_edges, global_poses, chunk_keyframes, gt_poses, "huber")
        ate_gnc, st_gnc = _pgo_eval_subset(chunk_sim3_init, seq_edges, oracle_edges, global_poses, chunk_keyframes, gt_poses, "gnc_tls", gnc_cbar=0.25)
        print(
            f"[{args.scene}] ORACLE PGO (n_true_edges={len(oracle_edges)}): "
            f"open={open_ate:.3f}m | huber={ate_huber:.3f}m {st_hub} | gnc_tls(0.25)={ate_gnc:.3f}m {st_gnc}",
            flush=True,
        )

        # Save lightweight compact cache (<20 MB) for offline zero-GPU experimentation
        torch.save(
            {
                "scene": args.scene,
                "open_ate": open_ate,
                "n_chunks": n_chunks,
                "chunk_keyframes": chunk_keyframes,
                "chunk_sim3_init": chunk_sim3_init,
                "seq_edges": seq_edges,
                "global_poses": global_poses,
                "gt_poses": np.asarray(gt_poses, dtype=np.float32),
                "true_pairs": true_pairs,
                "records": records,
            },
            out_dir / "xray_cache.pt",
        )
        print(f"[{args.scene}] Saved {out_dir / 'xray_cache.pt'} cleanly", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
