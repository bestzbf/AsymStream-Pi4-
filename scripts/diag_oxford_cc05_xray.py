#!/usr/bin/env python3
"""One-shot X-ray diagnostic for Oxford Spires Christ Church-05 (3,961 frames).

Runs clean 83-chunk frozen-Pi4 stitching ONCE (~10 min on RTX 5090), then:
  1. Decomposes the 6.2m pure-Sim(3) trajectory error into per-chunk scale drift, rotation drift,
     and position error vs GT.
  2. Logs DINOv3 cosine similarity, odometry heading/radius, and frozen-Pi4 loop-subwindow
     verification stats across ALL GT true loops and ALL visually/geometrically plausible candidates.
  3. Saves lightweight cache (poses, chunk_sim3_init, prototypes, loop edges) onto NAS so
     pose-graph optimization and filtering strategies can be analyzed in <1s on CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.config import load_config
from asymstream_pi4.geometry.sim3_stitcher import (
    Sim3Edge,
    Sim3PoseGraphOptimizer,
    Sim3Transform,
    _orth_rot,
    filter_pcm_consistent_loop_edges,
    solve_weighted_sim3,
    warp_trajectory_to_keyframe_poses,
)
from asymstream_pi4.pipelines.streaming_pipeline import _world_points_from_local
from scripts.eval_oxford_cc05_local import prepare_cc05_on_nas, score_oxford_poses
from scripts.run_eval import build_pipeline


def _rot_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    tr = float(np.clip((np.trace(_orth_rot(r_a).T @ _orth_rot(r_b)) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(tr)))


def _analyze_drift_profile(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> Dict[str, Any]:
    idx = np.where(valid)[0]
    p_p = pred[idx].astype(np.float64)
    p_g = gt[idx].astype(np.float64)
    tf = solve_weighted_sim3(p_p[:, :3, 3], p_g[:, :3, 3], np.ones(len(idx)))
    aligned = tf.apply_camera_poses(p_p)
    pos_err = np.linalg.norm(aligned[:, :3, 3] - p_g[:, :3, 3], axis=1)

    # Local 200-frame windowed scale ratio & rotation error to see where drift accumulates
    seg_stats: List[Dict[str, float]] = []
    for s in range(0, len(idx) - 100, 200):
        e = min(len(idx), s + 200)
        dp = np.linalg.norm(np.diff(aligned[s:e, :3, 3], axis=0), axis=1).sum()
        dg = np.linalg.norm(np.diff(p_g[s:e, :3, 3], axis=0), axis=1).sum()
        local_scale = float(dp / max(dg, 1e-6))
        r_errs = [_rot_deg(aligned[t, :3, :3], p_g[t, :3, :3]) for t in range(s, e, 10)]
        seg_stats.append(
            {
                "f_start": int(idx[s]),
                "f_end": int(idx[e - 1]),
                "ate_seg_m": float(np.sqrt(np.mean(pos_err[s:e] ** 2))),
                "mean_err_m": float(np.mean(pos_err[s:e])),
                "local_scale_ratio": local_scale,
                "mean_rot_err_deg": float(np.mean(r_errs)),
            }
        )
    return {
        "global_ate_m": float(np.sqrt(np.mean(pos_err ** 2))),
        "global_sim3_scale": float(tf.scale),
        "segments_200f": seg_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/ablations/row5k_odom_rot_chain_pgo.yaml")
    parser.add_argument("--raw-root", type=str, required=True)
    parser.add_argument("--prep-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--weights-path", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prep_dir = prepare_cc05_on_nas(Path(args.raw_root), Path(args.prep_dir))
    rgb_u8 = np.load(str(prep_dir / "rgb_u8.npy"), mmap_mode="r")
    gt_poses = np.load(str(prep_dir / "gt_poses.npy"))
    valid_mask = np.load(str(prep_dir / "valid_gt_mask.npy"))
    rgb_f32 = torch.from_numpy(np.asarray(rgb_u8, dtype=np.float32) / 255.0)

    # Run pure clean stitch-only (GCR=OFF, PGO=OFF) while capturing chunk structures
    cfg = load_config(
        args.config,
        overrides=[
            f"weights_path={args.weights_path}",
            "gcr.enabled=false",
            "sim3.enable_loop_subwindow_pgo=false",
        ],
    )
    pipe = build_pipeline(cfg)

    # Monkey-patch run_geometry or simply hook into a diagnostic run by temporarily enabling loop logging?
    # Better: run pipe.run once cleanly to get exact stitch-only poses & populate DINO prototypes + chunk_place_bank!
    t0 = time.perf_counter()
    out = pipe.run(rgb_f32)
    dt_stitch = time.perf_counter() - t0

    poses_stitch = np.asarray(out.camera_poses, dtype=np.float64)
    metrics_stitch = score_oxford_poses(poses_stitch, gt_poses, valid_mask)
    drift_profile = _analyze_drift_profile(poses_stitch, gt_poses, valid_mask)
    print(f"[XRAY] Stitch-only done in {dt_stitch:.1f}s: {json.dumps(metrics_stitch)}", flush=True)

    np.save(out_dir / "poses_stitch.npy", poses_stitch.astype(np.float32))

    # Reconstruct chunk frame lists matching scheduler (48 new, 12 overlap -> 83 chunks)
    t_len = rgb_f32.shape[0]
    chunk_new = int(cfg.window.chunk_new)
    overlap = int(cfg.window.overlap)
    chunk_frames: List[List[int]] = []
    cur = 0
    while cur < t_len:
        end = min(t_len, cur + (chunk_new + overlap if cur == 0 else chunk_new))
        chunk_frames.append(list(range(cur, end)))
        cur = end
    n_chunks = len(chunk_frames)
    mid_frames = [fl[len(fl) // 2] for fl in chunk_frames]

    # Save DINO prototypes per chunk from anchor_mgr.chunk_place_bank
    place_bank = pipe.anchor_mgr.chunk_place_bank
    chunk_protos: Dict[int, List[np.ndarray]] = {}
    for cid, entry in place_bank.items():
        plist = [np.asarray(p, dtype=np.float32) for p in entry.get("protos", []) if p is not None]
        if plist:
            chunk_protos[int(cid)] = plist

    def _chunk_cos(ca: int, cb: int) -> float:
        pa = chunk_protos.get(ca, [])
        pb = chunk_protos.get(cb, [])
        if not pa or not pb:
            return -1.0
        best = -1.0
        for u in pa:
            for v in pb:
                c = float(np.clip(np.dot(u, v), -1.0, 1.0))
                if c > best:
                    best = c
        return best

    # Precompute cumulative odometry arc length & GT arc length
    step_o = np.linalg.norm(np.diff(poses_stitch[:, :3, 3], axis=0), axis=1)
    arc_o = np.concatenate([[0.0], np.cumsum(step_o)])
    step_g = np.linalg.norm(np.diff(gt_poses[:, :3, 3], axis=0), axis=1)
    arc_g = np.concatenate([[0.0], np.cumsum(step_g)])

    # Identify (A) all GT true same-heading loops (gap>=12, gt_dist<12m, gt_rot<40deg)
    # and (B) all odometry-plausible visual candidates (gap>=12, head<=55deg, d_cur<=0.18*arc, cos>=0.65)
    cand_set: Dict[Tuple[int, int], str] = {}
    for ci in range(n_chunks):
        for cj in range(ci + 12, n_chunks):
            fi, fj = mid_frames[ci], mid_frames[cj]
            gt_d = float(np.linalg.norm(gt_poses[fi, :3, 3] - gt_poses[fj, :3, 3]))
            gt_r = _rot_deg(gt_poses[fi, :3, :3], gt_poses[fj, :3, :3])
            if gt_d < 12.0 and gt_r < 40.0:
                cand_set[(ci, cj)] = "gt_true_loop"

    # Also add top visually + geometrically plausible candidates (what online pipeline sees!)
    for cj in range(12, n_chunks):
        scored_ci: List[Tuple[float, int]] = []
        fj = mid_frames[cj]
        for ci in range(0, cj - 11):
            fi = mid_frames[ci]
            cos_v = _chunk_cos(ci, cj)
            if cos_v < 0.65:
                continue
            hd = _rot_deg(poses_stitch[fi, :3, :3], poses_stitch[fj, :3, :3])
            dc = float(np.linalg.norm(poses_stitch[fj, :3, 3] - poses_stitch[fi, :3, 3]))
            al = float(arc_o[fj] - arc_o[fi])
            if hd <= 55.0 and dc <= max(0.18 * al, 4.0):
                scored_ci.append((cos_v, ci))
        scored_ci.sort(reverse=True)
        for cos_v, ci in scored_ci[:2]:
            if (ci, cj) not in cand_set:
                cand_set[(ci, cj)] = "online_geo_cand"

    print(f"[XRAY] Evaluating {len(cand_set)} loop pairs with frozen Pi4...", flush=True)
    local_pts_all = np.asarray(out.local_points, dtype=np.float32)
    conf_all = np.asarray(out.confidence, dtype=np.float32)
    dyn_all = np.asarray(out.dynamic_mask, dtype=np.float32)

    loop_records: List[Dict[str, Any]] = []
    with torch.inference_mode():
        for (ci, cj), kind in sorted(cand_set.items()):
            fa = chunk_frames[ci]
            fb = chunk_frames[cj]
            fi, fj = mid_frames[ci], mid_frames[cj]
            half_k = 16
            fa_s = [fa[int(i)] for i in np.linspace(0, len(fa) - 1, min(half_k, len(fa)), dtype=int)]
            fb_s = [fb[int(i)] for i in np.linspace(0, len(fb) - 1, min(half_k, len(fb)), dtype=int)]
            lf = fa_s + fb_s
            n_a = len(fa_s)
            imgs_l = rgb_f32[lf].unsqueeze(0).to(pipe.device)
            norm_l = pipe.adapter.normalize_images(imgs_l)
            geo = pipe.adapter.run_geometry(norm_l, frame_indices=lf, return_bank_hidden=False)
            l_loc = geo["local_points"][0].cpu().numpy()
            l_pos = geo["camera_poses"][0].cpu().numpy()
            l_ms = float(geo["metric_scale"][0].item())
            l_cnf = geo["confidence"][0].cpu().numpy()
            l_w = _world_points_from_local(l_loc, l_pos, l_ms)
            l_ps = l_pos.copy()
            l_ps[:, :3, 3] *= l_ms
            l_ls = (l_loc * l_ms).astype(np.float32)

            ref_wa = _world_points_from_local(local_pts_all[fa_s], poses_stitch[fa_s], 1.0)
            ref_wb = _world_points_from_local(local_pts_all[fb_s], poses_stitch[fb_s], 1.0)
            sim_a, st_a = pipe.stitcher.align_chunk(
                l_w[:n_a], ref_wa, l_cnf[:n_a], conf_all[fa_s], dyn_all[fa_s], dyn_all[fa_s],
                chunk_poses=l_ps[:n_a], global_poses=poses_stitch[fa_s],
            )
            sim_b, st_b = pipe.stitcher.align_chunk(
                l_w[n_a:], ref_wb, l_cnf[n_a:], conf_all[fb_s], dyn_all[fb_s], dyn_all[fb_s],
                chunk_poses=l_ps[n_a:], global_poses=poses_stitch[fb_s],
            )
            corr = sim_a.compose(sim_b.inverse())
            corr_rot = _rot_deg(corr.rotation, np.eye(3))
            corr_log_s = float(np.log(max(float(corr.scale), 1e-6)))
            c_dst = poses_stitch[fj, :3, 3]
            c_dst_new = corr.apply_points(c_dst[None, :])[0]
            shift = float(np.linalg.norm(c_dst_new - c_dst))
            al = float(arc_o[fj] - arc_o[fi])

            # True GT relative error vs corr-corrected error!
            gt_rel = np.linalg.inv(gt_poses[fi]) @ gt_poses[fj]
            cur_rel = np.linalg.inv(poses_stitch[fi]) @ poses_stitch[fj]
            new_fj_pose = corr.apply_camera_poses(poses_stitch[fj])
            corr_rel = np.linalg.inv(poses_stitch[fi]) @ new_fj_pose
            cur_rel_rot_err = _rot_deg(cur_rel[:3, :3], gt_rel[:3, :3])
            corr_rel_rot_err = _rot_deg(corr_rel[:3, :3], gt_rel[:3, :3])

            # Best cross-half 3D covisibility
            best_cov, best_z = 0, 99.0
            for ia in sorted({0, n_a // 2, n_a - 1}):
                for ib in sorted({0, len(fb_s) // 2, len(fb_s) - 1}):
                    jb = n_a + ib
                    intr_b = pipe._estimate_pinhole_from_local_pts(l_ls[jb])
                    ze, _, nc = pipe._verify_cross_frame_static_pair(
                        l_ps[ia], l_ps[jb], l_ls[ia], l_ls[jb],
                        dyn_all[fa_s[ia]], dyn_all[fb_s[ib]], l_cnf[ia], l_cnf[jb], intr_b,
                    )
                    if nc > best_cov:
                        best_cov = int(nc)
                        best_z = float(ze) if np.isfinite(ze) else 99.0

            rec = {
                "src_c": ci, "dst_c": cj, "kind": kind,
                "f_src": fi, "f_dst": fj,
                "cos": round(_chunk_cos(ci, cj), 4),
                "odom_dist": round(float(np.linalg.norm(poses_stitch[fj, :3, 3] - poses_stitch[fi, :3, 3])), 3),
                "odom_head_deg": round(_rot_deg(poses_stitch[fi, :3, :3], poses_stitch[fj, :3, :3]), 2),
                "odom_arc": round(al, 1),
                "gt_dist": round(float(np.linalg.norm(gt_poses[fj, :3, 3] - gt_poses[fi, :3, 3])), 3),
                "gt_rot_deg": round(_rot_deg(gt_poses[fi, :3, :3], gt_poses[fj, :3, :3]), 2),
                "res_a": round(float(st_a.get("rel_median_residual", 1.0)), 4),
                "res_b": round(float(st_b.get("rel_median_residual", 1.0)), 4),
                "scale_log_diff": round(abs(corr_log_s), 4),
                "corr_rot_deg": round(corr_rot, 2),
                "shift_m": round(shift, 3),
                "shift_arc_ratio": round(shift / max(al, 1.0), 4),
                "cross_covis": best_cov,
                "cross_z_err": round(best_z, 4),
                "cur_rel_rot_err_deg": round(cur_rel_rot_err, 2),
                "corr_rel_rot_err_deg": round(corr_rel_rot_err, 2),
                "corr_scale": float(corr.scale),
                "corr_R": corr.rotation.tolist(),
                "corr_t": corr.translation.tolist(),
            }
            loop_records.append(rec)
            print(
                f"  [{kind:15s}] ({ci:2d}->{cj:2d}) cos={rec['cos']:.3f} gt_d={rec['gt_dist']:5.1f}m "
                f"od_d={rec['odom_dist']:5.1f}m hd={rec['odom_head_deg']:4.1f}d | "
                f"res=({rec['res_a']:.3f},{rec['res_b']:.3f}) cov={best_cov:4d} z={best_z:.3f} | "
                f"corr_rot={corr_rot:5.1f}d shift={shift:5.1f}m ({rec['shift_arc_ratio']:.3f}) | "
                f"rel_rot_err: {cur_rel_rot_err:4.1f}d -> {corr_rel_rot_err:4.1f}d",
                flush=True,
            )

    summary = {
        "stitch_metrics": metrics_stitch,
        "drift_profile": drift_profile,
        "mid_frames": mid_frames,
        "loop_records": loop_records,
    }
    (out_dir / "xray_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[XRAY] Saved full summary to {out_dir / 'xray_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
