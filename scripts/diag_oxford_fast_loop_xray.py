#!/usr/bin/env python3
"""Fast (~75s) GPU loop-closure X-ray reusing saved poses_stitch.npy (NO 10-min stitch rerun!)."""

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
from asymstream_pi4.geometry.sim3_stitcher import _orth_rot
from asymstream_pi4.pipelines.streaming_pipeline import _world_points_from_local
from scripts.run_eval import build_pipeline


def _rot_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    tr = float(np.clip((np.trace(_orth_rot(r_a).T @ _orth_rot(r_b)) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(tr)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prep-dir", type=str, required=True)
    parser.add_argument("--xray-dir", type=str, required=True)
    parser.add_argument("--weights-path", type=str, required=True)
    args = parser.parse_args()

    prep_dir = Path(args.prep_dir)
    xray_dir = Path(args.xray_dir)
    rgb_u8 = np.load(str(prep_dir / "rgb_u8.npy"), mmap_mode="r")
    gt_poses = np.load(str(prep_dir / "gt_poses.npy"))
    poses_stitch = np.load(str(xray_dir / "poses_stitch.npy")).astype(np.float64)
    rgb_f32 = torch.from_numpy(np.asarray(rgb_u8, dtype=np.float32) / 255.0)
    t_len = rgb_f32.shape[0]

    cfg = load_config(
        "configs/ablations/row5k_odom_rot_chain_pgo.yaml",
        overrides=[f"weights_path={args.weights_path}"],
    )
    pipe = build_pipeline(cfg)

    chunk_frames: List[List[int]] = []
    cur = 0
    while cur < t_len:
        end = min(t_len, cur + (60 if cur == 0 else 48))
        chunk_frames.append(list(range(cur, end)))
        cur = end
    n_c = len(chunk_frames)
    mids = [fl[len(fl) // 2] for fl in chunk_frames]

    # 1. Extract 3 DINOv3 prototypes per chunk in ~4s!
    t0 = time.perf_counter()
    chunk_protos: Dict[int, List[np.ndarray]] = {}
    with torch.inference_mode():
        sample_frames: List[int] = []
        chunk_pick_map: Dict[int, List[int]] = {}
        for ci, fl in enumerate(chunk_frames):
            picks = sorted({fl[0], fl[len(fl) // 2], fl[-1]})
            chunk_pick_map[ci] = picks
            sample_frames.extend(picks)
        # Run encoder in batches of 32 frames to populate DINO cache
        for b0 in range(0, len(sample_frames), 32):
            bf = sample_frames[b0 : b0 + 32]
            imgs = rgb_f32[bf].unsqueeze(0).to(pipe.device)
            norm = pipe.adapter.normalize_images(imgs)
            _ = pipe.adapter.encode_frames_cached(norm, bf)
        for ci, picks in chunk_pick_map.items():
            plist = [pipe.adapter.get_frame_dino_prototype(f) for f in picks]
            chunk_protos[ci] = [p for p in plist if p is not None]
    print(f"[FAST-XRAY] Extracted DINOv3 prototypes for {n_c} chunks in {time.perf_counter()-t0:.1f}s", flush=True)

    # Save prototypes for instant CPU retrieval analysis
    np.savez(
        xray_dir / "chunk_protos.npz",
        **{f"c{ci}": np.stack(ps, axis=0) for ci, ps in chunk_protos.items() if ps},
    )

    def _chunk_cos(ca: int, cb: int) -> float:
        pa, pb = chunk_protos.get(ca, []), chunk_protos.get(cb, [])
        if not pa or not pb:
            return -1.0
        return float(max(np.clip(np.dot(u, v), -1.0, 1.0) for u in pa for v in pb))

    step_o = np.linalg.norm(np.diff(poses_stitch[:, :3, 3], axis=0), axis=1)
    arc_o = np.concatenate([[0.0], np.cumsum(step_o)])

    # Check ALL GT true same-heading loops (<12m, <45deg) AND top online candidates (head<=55, d<=0.18*arc, cos>=0.65)
    cand_set: Dict[Tuple[int, int], str] = {}
    for ci in range(n_c):
        for cj in range(ci + 12, n_c):
            fi, fj = mids[ci], mids[cj]
            gd = float(np.linalg.norm(gt_poses[fj, :3, 3] - gt_poses[fi, :3, 3]))
            gr = _rot_deg(gt_poses[fi, :3, :3], gt_poses[fj, :3, :3])
            if gd < 12.0 and gr < 45.0:
                cand_set[(ci, cj)] = "gt_true_loop"

    for cj in range(12, n_c):
        fj = mids[cj]
        hits = []
        for ci in range(0, cj - 11):
            fi = mids[ci]
            cv = _chunk_cos(ci, cj)
            if cv < 0.65:
                continue
            hd = _rot_deg(poses_stitch[fi, :3, :3], poses_stitch[fj, :3, :3])
            dc = float(np.linalg.norm(poses_stitch[fj, :3, 3] - poses_stitch[fi, :3, 3]))
            al = float(arc_o[fj] - arc_o[fi])
            if hd <= 55.0 and dc <= max(0.18 * al, 4.0):
                hits.append((cv, ci))
        hits.sort(reverse=True)
        for cv, ci in hits[:2]:
            if (ci, cj) not in cand_set:
                cand_set[(ci, cj)] = "online_cand"

    print(f"[FAST-XRAY] Testing {len(cand_set)} loop pairs with frozen Pi4...", flush=True)
    # Also run single-chunk Pi4 on any chunk involved so we get exact local points without full 83-chunk rerun
    needed_chunks = sorted({c for pair in cand_set for c in pair})
    chunk_ref_pts: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    with torch.inference_mode():
        for ci in needed_chunks:
            fl = chunk_frames[ci]
            sub = [fl[int(i)] for i in np.linspace(0, len(fl) - 1, min(16, len(fl)), dtype=int)]
            imgs = rgb_f32[sub].unsqueeze(0).to(pipe.device)
            norm = pipe.adapter.normalize_images(imgs)
            geo = pipe.adapter.run_geometry(norm, frame_indices=sub, return_bank_hidden=False)
            lp = geo["local_points"][0].cpu().numpy()
            cp = geo["camera_poses"][0].cpu().numpy()
            ms = float(geo["metric_scale"][0].item())
            cn = geo["confidence"][0].cpu().numpy()
            # Align this mini-chunk to poses_stitch[sub] via camera centers to match stitched scale
            cp_s = cp.copy()
            cp_s[:, :3, 3] *= ms
            dp_s = np.linalg.norm(np.diff(poses_stitch[sub, :3, 3], axis=0), axis=1).sum()
            dp_c = np.linalg.norm(np.diff(cp_s[:, :3, 3], axis=0), axis=1).sum()
            sc = float(dp_s / max(dp_c, 1e-4))
            lp_scaled = (lp * (ms * sc)).astype(np.float32)
            chunk_ref_pts[ci] = (np.asarray(sub, dtype=np.int64), lp_scaled, cn.astype(np.float32))

        records: List[Dict[str, Any]] = []
        for (ci, cj), kind in sorted(cand_set.items()):
            fa_s, lp_a, cn_a = chunk_ref_pts[ci]
            fb_s, lp_b, cn_b = chunk_ref_pts[cj]
            fa_list, fb_list = fa_s.tolist(), fb_s.tolist()
            fi, fj = mids[ci], mids[cj]
            lf = fa_list + fb_list
            n_a = len(fa_list)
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

            ref_wa = _world_points_from_local(lp_a, poses_stitch[fa_list], 1.0)
            ref_wb = _world_points_from_local(lp_b, poses_stitch[fb_list], 1.0)
            dyn_z_a = np.zeros_like(cn_a)
            dyn_z_b = np.zeros_like(cn_b)
            sim_a, st_a = pipe.stitcher.align_chunk(
                l_w[:n_a], ref_wa, l_cnf[:n_a], cn_a, dyn_z_a, dyn_z_a,
                chunk_poses=l_ps[:n_a], global_poses=poses_stitch[fa_list],
            )
            sim_b, st_b = pipe.stitcher.align_chunk(
                l_w[n_a:], ref_wb, l_cnf[n_a:], cn_b, dyn_z_b, dyn_z_b,
                chunk_poses=l_ps[n_a:], global_poses=poses_stitch[fb_list],
            )
            corr = sim_a.compose(sim_b.inverse())
            corr_rot = _rot_deg(corr.rotation, np.eye(3))
            corr_log_s = float(np.log(max(float(corr.scale), 1e-6)))
            c_dst = poses_stitch[fj, :3, 3]
            c_dst_new = corr.apply_points(c_dst[None, :])[0]
            shift = float(np.linalg.norm(c_dst_new - c_dst))
            al = float(arc_o[fj] - arc_o[fi])

            # Pose error improvement!
            gt_rel = np.linalg.inv(gt_poses[fi]) @ gt_poses[fj]
            cur_rel = np.linalg.inv(poses_stitch[fi]) @ poses_stitch[fj]
            new_fj_pose = corr.apply_camera_poses(poses_stitch[fj])
            corr_rel = np.linalg.inv(poses_stitch[fi]) @ new_fj_pose
            cur_r_err = _rot_deg(cur_rel[:3, :3], gt_rel[:3, :3])
            corr_r_err = _rot_deg(corr_rel[:3, :3], gt_rel[:3, :3])

            best_cov, best_z = 0, 99.0
            for ia in sorted({0, n_a // 2, n_a - 1}):
                for ib in sorted({0, len(fb_list) // 2, len(fb_list) - 1}):
                    jb = n_a + ib
                    intr_b = pipe._estimate_pinhole_from_local_pts(l_ls[jb])
                    ze, _, nc = pipe._verify_cross_frame_static_pair(
                        l_ps[ia], l_ps[jb], l_ls[ia], l_ls[jb],
                        dyn_z_a[ia], dyn_z_b[ib], l_cnf[ia], l_cnf[jb], intr_b,
                    )
                    if nc > best_cov:
                        best_cov = int(nc)
                        best_z = float(ze) if np.isfinite(ze) else 99.0

            rec = {
                "src_c": ci, "dst_c": cj, "kind": kind,
                "f_src": fi, "f_dst": fj,
                "cos": round(_chunk_cos(ci, cj), 4),
                "odom_dist": round(float(np.linalg.norm(poses_stitch[fj, :3, 3] - poses_stitch[fi, :3, 3])), 2),
                "odom_head_deg": round(_rot_deg(poses_stitch[fi, :3, :3], poses_stitch[fj, :3, :3]), 1),
                "odom_arc": round(al, 1),
                "gt_dist": round(float(np.linalg.norm(gt_poses[fj, :3, 3] - gt_poses[fi, :3, 3])), 2),
                "gt_rot_deg": round(_rot_deg(gt_poses[fi, :3, :3], gt_poses[fj, :3, :3]), 1),
                "res_a": round(float(st_a.get("rel_median_residual", 1.0)), 4),
                "res_b": round(float(st_b.get("rel_median_residual", 1.0)), 4),
                "scale_log_diff": round(abs(corr_log_s), 4),
                "corr_rot_deg": round(corr_rot, 2),
                "shift_m": round(shift, 2),
                "shift_arc_ratio": round(shift / max(al, 1.0), 4),
                "cross_covis": best_cov,
                "cross_z_err": round(best_z, 4),
                "cur_r_err": round(cur_r_err, 2),
                "corr_r_err": round(corr_r_err, 2),
                "corr_scale": float(corr.scale),
                "corr_R": corr.rotation.tolist(),
                "corr_t": corr.translation.tolist(),
            }
            records.append(rec)
            print(
                f"  [{kind:12s}] ({ci:2d}->{cj:2d}) cos={rec['cos']:.3f} gt_d={rec['gt_dist']:5.1f}m "
                f"od_d={rec['odom_dist']:5.1f}m hd={rec['odom_head_deg']:4.1f}d | "
                f"res=({rec['res_a']:.3f},{rec['res_b']:.3f}) s_log={rec['scale_log_diff']:.3f} cov={best_cov:4d} z={best_z:.3f} | "
                f"c_rot={corr_rot:5.1f}d sh={shift:5.1f}m({rec['shift_arc_ratio']:.3f}) | "
                f"GT_rot_err: {cur_r_err:4.1f}d->{corr_r_err:4.1f}d",
                flush=True,
            )

    (xray_dir / "fast_loop_xray.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[FAST-XRAY] DONE in {time.perf_counter()-t0:.1f}s -> {xray_dir / 'fast_loop_xray.json'}", flush=True)


if __name__ == "__main__":
    main()
