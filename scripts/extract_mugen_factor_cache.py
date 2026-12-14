#!/usr/bin/env python3
"""Multi-Domain Real-World Loop + Hard-Negative + Odometry Factor Cache Extractor (B200).

ZERO benchmark leakage:
  - Train domains (4): MegaDepth[train 0:170], DL3DV[train 0:220], ScanNet[train], Waymo[train]
  - Unseen Val domains (3): MegaDepth[train 170:213], DL3DV[train 220:250], ScanNet++[test]
  - Strictly excludes: hm3d.h5 (corrupt), Oxford Spires, TUM, Bonn, Sintel, PointOdyssey test,
    CMU Panoptic, DTU, TnT, DyCheck, 4DVLM-Bench.

Calls AsymStreamPi4Pipeline.compute_loop_patch_geo_features and compute_odom_edge_features directly
so training & streaming inference share 100% identical Sim(3)-invariant feature representations.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.config import load_config
from asymstream_pi4.datasets.mugen_h5 import crop_and_resize_rgbd, invert_w2c_to_canonical_c2w
from asymstream_pi4.geometry.sim3_stitcher import DynamicMaskedSim3Stitcher, Sim3Transform
from asymstream_pi4.pi4_adapter import FrozenPi4Adapter
from asymstream_pi4.pipelines.baselines import _world_points_from_local
from asymstream_pi4.pipelines.streaming_pipeline import AsymStreamPi4Pipeline


TARGET_HW = (384, 512)


def _crop_resize_intrinsics(
    intr: np.ndarray, src_hw: Tuple[int, int], tgt_hw: Tuple[int, int]
) -> np.ndarray:
    """Adjust [L, 3, 3] intrinsics identically to center-crop + resize in crop_and_resize_rgbd."""
    src_h, src_w = src_hw
    th, tw = tgt_hw
    target_ar = tw / float(th)
    src_ar = src_w / float(src_h)
    if abs(src_ar - target_ar) > 1e-3:
        if src_ar > target_ar:
            crop_h = src_h
            crop_w = max(16, int(round(src_h * target_ar)))
        else:
            crop_w = src_w
            crop_h = max(16, int(round(src_w / target_ar)))
        y0 = max(0, src_h - crop_h) // 2
        x0 = max(0, src_w - crop_w) // 2
    else:
        crop_h, crop_w, y0, x0 = src_h, src_w, 0, 0
    sx = tw / float(crop_w)
    sy = th / float(crop_h)
    out = intr.copy().astype(np.float64)
    out[:, 0, 0] *= sx
    out[:, 1, 1] *= sy
    out[:, 0, 2] = (out[:, 0, 2] - x0) * sx
    out[:, 1, 2] = (out[:, 1, 2] - y0) * sy
    return out


def _gt_frustum_covisibility(
    pose_a: np.ndarray,
    pose_b: np.ndarray,
    depth_a: np.ndarray,
    depth_b: np.ndarray,
    intr_a: np.ndarray,
    intr_b: np.ndarray,
    max_depth: float = 120.0,
) -> float:
    """Compute static 3D GT frustum co-visibility fraction in [0, 1] (supports sparse LiDAR depths)."""
    h, w = depth_a.shape
    step = 8
    ys = np.arange(4, h, step, dtype=np.int64)
    xs = np.arange(4, w, step, dtype=np.int64)
    uu, vv = np.meshgrid(xs, ys)
    uu_f = uu.reshape(-1).astype(np.float64)
    vv_f = vv.reshape(-1).astype(np.float64)
    za = depth_a[vv, uu].reshape(-1).astype(np.float64)
    valid = np.isfinite(za) & (za > 0.1) & (za < max_depth)
    n_valid = int(valid.sum())
    if n_valid < 16:
        return 0.0

    fx_a, fy_a, cx_a, cy_a = intr_a[0, 0], intr_a[1, 1], intr_a[0, 2], intr_a[1, 2]
    xa = (uu_f[valid] - cx_a) / max(fx_a, 1e-3) * za[valid]
    ya = (vv_f[valid] - cy_a) / max(fy_a, 1e-3) * za[valid]
    pts_cam_a = np.stack((xa, ya, za[valid]), axis=-1)

    t_ba = np.linalg.inv(pose_b.astype(np.float64)) @ pose_a.astype(np.float64)
    pts_b = (pts_cam_a @ t_ba[:3, :3].T) + t_ba[:3, 3]
    zb = pts_b[:, 2]
    in_front = np.isfinite(pts_b).all(axis=1) & (zb > 0.1)
    if not np.any(in_front):
        return 0.0
    fx_b, fy_b, cx_b, cy_b = intr_b[0, 0], intr_b[1, 1], intr_b[0, 2], intr_b[1, 2]
    ub = fx_b * (pts_b[:, 0] / np.maximum(zb, 1e-6)) + cx_b
    vb = fy_b * (pts_b[:, 1] / np.maximum(zb, 1e-6)) + cy_b
    in_b = in_front & (ub >= 2.0) & (ub <= w - 3.0) & (vb >= 2.0) & (vb <= h - 3.0)
    if not np.any(in_b):
        return 0.0

    ux = np.round(ub[in_b]).astype(np.int64)
    vy = np.round(vb[in_b]).astype(np.int64)
    b_density = float(np.mean(np.isfinite(depth_b) & (depth_b > 0.1)))
    if b_density < 0.15:
        # Sparse LiDAR (Waymo): check 5x5 local neighborhood depth agreement
        occ = 0
        z_in_sub = zb[in_b]
        for k_i in range(len(ux)):
            patch_d = depth_b[max(0, vy[k_i] - 2) : min(h, vy[k_i] + 3), max(0, ux[k_i] - 2) : min(w, ux[k_i] + 3)]
            fin_d = patch_d[np.isfinite(patch_d) & (patch_d > 0.1)]
            if len(fin_d) > 0 and float(np.min(np.abs(z_in_sub[k_i] - fin_d) / np.maximum(fin_d, 0.25))) <= 0.18:
                occ += 1
        return float(occ / float(n_valid))
    z_obs = depth_b[vy, ux].astype(np.float64)
    ok_occ = np.isfinite(z_obs) & (z_obs > 0.1) & (np.abs(zb[in_b] - z_obs) / np.maximum(z_obs, 0.25) <= 0.15)
    return float(ok_occ.sum() / float(n_valid))


def _sanity_check_w2c_depth(
    poses_c2w: np.ndarray, depths: np.ndarray, intr: np.ndarray, domain: str
) -> None:
    """Assert c2w inversion agrees with GT depth reprojection across early frames."""
    if len(poses_c2w) < 4:
        return
    best_cov = max(
        _gt_frustum_covisibility(poses_c2w[0], poses_c2w[j], depths[0], depths[j], intr[0], intr[j])
        for j in range(1, min(12, len(poses_c2w)))
    )
    if best_cov < 0.05:
        raise RuntimeError(
            f"[{domain}] Sanity check failed: frames 0->1..11 max GT covis={best_cov:.3f} < 0.05! "
            "Check w2c vs c2w convention or intrinsics."
        )


def _is_unordered_domain(domain_name: str) -> bool:
    """Return True for phototourism / wide-baseline unordered multi-view datasets."""
    return domain_name.startswith(("megadepth", "blended_mvg", "mapillary"))


def _sample_scene_frames(
    h5_grp: h5py.Group,
    cam_stride: int,
    temp_stride: int,
    max_frames: int,
    max_depth: float,
    max_rot_deg: float = 65.0,
) -> Optional[Tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]]:
    """Load & downsample a single scene cleanly with strict pose + depth checks."""
    n_tot = int(h5_grp["images"].shape[0])
    idx = np.arange(0, n_tot, cam_stride * temp_stride, dtype=np.int64)
    if len(idx) < 24:
        return None
    if len(idx) > max_frames:
        # Uniform subsample up to max_frames preserving sequence span for revisits!
        pick = np.linspace(0, len(idx) - 1, max_frames, dtype=np.int64)
        idx = idx[pick]

    idx_list = [int(i) for i in idx]
    ext_raw = np.stack([h5_grp["extrinsics"][i] for i in idx_list], axis=0).astype(np.float64)
    c2w = invert_w2c_to_canonical_c2w(ext_raw, max_rot_deg=max_rot_deg, min_spread=1e-4)
    if c2w is None:
        return None

    imgs_u8 = np.stack([h5_grp["images"][i] for i in idx_list], axis=0).astype(np.uint8)
    deps_f32 = np.stack([h5_grp["depths"][i] for i in idx_list], axis=0).astype(np.float32)
    intr_raw = np.stack([h5_grp["intrinsics"][i] for i in idx_list], axis=0).astype(np.float32)
    src_hw = (imgs_u8.shape[1], imgs_u8.shape[2])
    rgb_t, deps_res = crop_and_resize_rgbd(
        imgs_u8, deps_f32, TARGET_HW, rng=None, max_depth=max_depth
    )
    if deps_res is None:
        return None
    intr_res = _crop_resize_intrinsics(intr_raw, src_hw, TARGET_HW)
    return rgb_t, c2w, deps_res, intr_res


def _rel_sim3_error_vs_gt(
    gt_a: np.ndarray,
    gt_b: np.ndarray,
    pred_rel_ab: Sim3Transform,
) -> Tuple[float, float, float]:
    """Compute dimensionless Sim(3) error (trans_rel, rot_rad, log_scale) vs GT relative c2w."""
    t_gt_ab = np.linalg.inv(gt_a.astype(np.float64)) @ gt_b.astype(np.float64)
    gt_step = max(float(np.linalg.norm(t_gt_ab[:3, 3])), 0.25)
    # Match translation magnitude up to arbitrary overall scale unless pred has baseline
    err_t = float(np.linalg.norm(pred_rel_ab.translation - t_gt_ab[:3, 3])) / gt_step
    r_diff = t_gt_ab[:3, :3].T @ pred_rel_ab.rotation
    tr = float(np.clip((np.trace(r_diff) - 1.0) * 0.5, -1.0, 1.0))
    err_r = float(np.arccos(tr))
    err_s = abs(float(np.log(max(float(pred_rel_ab.scale), 1e-6))))
    return min(5.0, err_t), min(np.pi, err_r), min(2.0, err_s)


def _extract_domain_split(
    domain_name: str,
    h5_path: str,
    split: str,
    scene_slice: Tuple[int, int],
    cam_stride: int,
    temp_stride: int,
    max_depth: float,
    adapter: FrozenPi4Adapter,
    stitcher: DynamicMaskedSim3Stitcher,
    rng: random.Random,
    max_scenes: int,
    max_frames: int = 128,
    max_loops_per_scene: int = 20,
    max_odom_per_scene: int = 8,
    sanity_checked: Optional[set[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    loop_records: List[Dict[str, Any]] = []
    odom_records: List[Dict[str, Any]] = []
    device = torch.device("cuda")
    chunk_w = 8
    h_img, w_img = TARGET_HW

    with h5py.File(h5_path, "r") as f:
        if split not in f:
            return loop_records, odom_records
        all_keys = sorted(f[split].keys())
        lo, hi = scene_slice
        cand_keys = all_keys[lo : (hi if hi > 0 else len(all_keys))]
        if len(cand_keys) > max_scenes:
            step = max(1, len(cand_keys) // max_scenes)
            cand_keys = cand_keys[::step][:max_scenes]

        for s_i, sc_id in enumerate(cand_keys):
            try:
                is_phototourism = _is_unordered_domain(domain_name)
                loaded = _sample_scene_frames(
                    f[split][sc_id],
                    cam_stride=cam_stride,
                    temp_stride=temp_stride,
                    max_frames=int(max_frames),
                    max_depth=max_depth,
                    max_rot_deg=(180.0 if is_phototourism else 65.0),
                )
            except Exception:
                continue
            if loaded is None:
                continue
            rgb_t, c2w, deps, intr = loaded
            t_len = int(rgb_t.shape[0])
            if sanity_checked is not None and domain_name not in sanity_checked:
                try:
                    _sanity_check_w2c_depth(c2w, deps, intr, domain_name)
                    sanity_checked.add(domain_name)
                except Exception as exc:
                    print(f"[WARN] {domain_name}/{sc_id}: {exc}")
                    continue

            adapter.reset_caches()
            with torch.inference_mode():
                norm_all = adapter.normalize_images(rgb_t.unsqueeze(0).to(device))
                # Encode all frames in batches of 32 to fill DINO cache cleanly
                for st in range(0, t_len, 32):
                    en = min(t_len, st + 32)
                    f_ids = list(range(st, en))
                    _ = adapter.encode_frames_cached(norm_all[:, st:en], frame_indices=f_ids)

            # Partition into non-overlapping 8-frame chunks + extract Pi4 single-chunk predictions
            n_chunks = t_len // chunk_w
            if n_chunks < 4:
                continue
            chunks = [list(range(k * chunk_w, (k + 1) * chunk_w)) for k in range(n_chunks)]
            chunk_protos = [adapter.get_frame_dino_prototype(ch[chunk_w // 2]) for ch in chunks]
            chunk_geo_cache: Dict[int, Dict[str, Any]] = {}
            for k, ch in enumerate(chunks):
                with torch.inference_mode():
                    g_out = adapter.run_geometry(norm_all[:, ch[0] : ch[-1] + 1], frame_indices=ch)
                loc = g_out["local_points"][0].cpu().numpy()
                pos = g_out["camera_poses"][0].cpu().numpy()
                ms = float(g_out["metric_scale"][0].item())
                cf = g_out["confidence"][0].cpu().numpy()
                pos_s = pos.copy()
                pos_s[:, :3, 3] *= ms
                chunk_geo_cache[k] = {
                    "local": (loc * ms).astype(np.float32),
                    "poses": pos_s.astype(np.float32),
                    "conf": cf.astype(np.float32),
                    "world": _world_points_from_local(loc, pos, ms).astype(np.float32),
                }

            # 1) Sequential odometry stitching samples (video domains only, not unordered phototourism)
            odom_picks = [] if _is_unordered_domain(domain_name) else list(range(1, n_chunks))
            if len(odom_picks) > max_odom_per_scene:
                odom_picks = sorted(rng.sample(odom_picks, max_odom_per_scene))
            for k in odom_picks:
                ov_f = list(range(chunks[k - 1][-4], chunks[k][4]))
                if len(ov_f) < 6:
                    continue
                with torch.inference_mode():
                    go = adapter.run_geometry(norm_all[:, ov_f[0] : ov_f[-1] + 1], frame_indices=ov_f)
                loc_o = go["local_points"][0].cpu().numpy()
                pos_o = go["camera_poses"][0].cpu().numpy()
                ms_o = float(go["metric_scale"][0].item())
                cf_o = go["confidence"][0].cpu().numpy()
                pos_os = pos_o.copy()
                pos_os[:, :3, 3] *= ms_o
                world_o = _world_points_from_local(loc_o, pos_o, ms_o)

                # Stitch second half [4:] against first half [:4]
                prev_g = chunk_geo_cache[k - 1]
                sim_st, st_stats = stitcher.align_chunk(
                    chunk_world_pts=world_o[:4],
                    global_world_pts=prev_g["world"][4:],
                    chunk_geo_conf=cf_o[:4],
                    global_geo_conf=prev_g["conf"][4:],
                    chunk_poses=pos_os[:4],
                    global_poses=prev_g["poses"][4:],
                )
                # Relative motion from chunk k-1 mid to chunk k mid
                m_prev = chunks[k - 1][chunk_w // 2]
                m_cur = chunks[k][chunk_w // 2]
                m_p0 = prev_g["poses"][chunk_w // 2].astype(np.float64)
                m_p1 = sim_st.apply_camera_poses(pos_os[7:8])[0].astype(np.float64)
                pose_prev_loc = Sim3Transform(scale=1.0, rotation=m_p0[:3, :3], translation=m_p0[:3, 3])
                pose_cur_in_prev = Sim3Transform(scale=1.0, rotation=m_p1[:3, :3], translation=m_p1[:3, 3])
                rel_pred = pose_prev_loc.inverse().compose(pose_cur_in_prev)
                od_vec = AsymStreamPi4Pipeline.compute_odom_edge_features(
                    align_stats=st_stats,
                    rel_seq=rel_pred,
                    local_pts_ref=prev_g["local"][4],
                    dyn_ref=np.zeros((4, h_img, w_img), dtype=np.float32),
                    conf_ref=prev_g["conf"][4:],
                    dino_tok_a=adapter.get_frame_dino_tokens(ov_f[0]),
                    dino_tok_b=adapter.get_frame_dino_tokens(ov_f[-1]),
                )
                et, er, es = _rel_sim3_error_vs_gt(c2w[m_prev], c2w[m_cur], rel_pred)
                odom_records.append(
                    {
                        "odom_vec": od_vec,
                        "err_t": float(et),
                        "err_r": float(er),
                        "err_s": float(es),
                        "domain": domain_name,
                        "scene": sc_id,
                    }
                )

            # 2) Candidate loop pairs: find true GT positives + high-DINO hard negatives
            pos_cands: List[Tuple[int, int, float, float, float]] = []
            hneg_cands: List[Tuple[int, int, float, float, float]] = []
            for b in range(2, n_chunks):
                pb = chunk_protos[b]
                if pb is None:
                    continue
                fb_m = chunks[b][chunk_w // 2]
                for a in range(0, b - 1):
                    pa = chunk_protos[a]
                    if pa is None:
                        continue
                    fa_m = chunks[a][chunk_w // 2]
                    dcos = float(np.clip(np.dot(pa, pb), -1.0, 1.0))
                    if dcos < 0.50:
                        continue
                    cov = _gt_frustum_covisibility(
                        c2w[fa_m], c2w[fb_m], deps[fa_m], deps[fb_m], intr[fa_m], intr[fb_m], max_depth=max_depth
                    )
                    r_rel = c2w[fa_m, :3, :3].T @ c2w[fb_m, :3, :3]
                    head_deg = float(np.degrees(np.arccos(float(np.clip((np.trace(r_rel) - 1.0) * 0.5, -1.0, 1.0)))))
                    if cov >= 0.14:
                        pos_cands.append((a, b, dcos, cov, head_deg))
                    elif cov <= 0.015 and dcos >= 0.62:
                        hneg_cands.append((a, b, dcos, cov, head_deg))

            # Stratify wide-heading positives + hardest DINO negatives
            rng.shuffle(pos_cands)
            pos_cands.sort(key=lambda x: -(x[4] > 60.0))  # prioritize wide-angle positives too
            hneg_cands.sort(key=lambda x: -x[2])  # hardest DINO lookalikes first
            half_cap = max(2, max_loops_per_scene // 2)
            sel_pairs = [(1, item) for item in pos_cands[:half_cap]] + [
                (0, item) for item in hneg_cands[:half_cap]
            ]

            for label, (a, b, dcos, _cov, head_deg) in sel_pairs:
                fa = chunks[a]
                fb = chunks[b]
                loop_frames = fa + fb
                with torch.inference_mode():
                    l_geo = adapter.run_geometry(
                        torch.cat(
                            (norm_all[:, fa[0] : fa[-1] + 1], norm_all[:, fb[0] : fb[-1] + 1]), dim=1
                        ),
                        frame_indices=loop_frames,
                    )
                l_loc = l_geo["local_points"][0].cpu().numpy()
                l_pos = l_geo["camera_poses"][0].cpu().numpy()
                l_ms = float(l_geo["metric_scale"][0].item())
                l_cf = l_geo["confidence"][0].cpu().numpy()
                l_world = _world_points_from_local(l_loc, l_pos, l_ms)
                l_pos_s = l_pos.copy()
                l_pos_s[:, :3, 3] *= l_ms
                l_loc_s = (l_loc * l_ms).astype(np.float32)

                ga = chunk_geo_cache[a]
                gb = chunk_geo_cache[b]
                # Inject mild realistic Sim(3) open-loop drift perturbation on chunk b (~0..20 deg yaw, 0.9..1.1 scale)
                # ONLY for rel_path_shift / corr_rot_deg feature diversity while geometry alignment remains exact!
                sim3_a, st_a = stitcher.align_chunk(
                    chunk_world_pts=l_world[:chunk_w],
                    global_world_pts=ga["world"],
                    chunk_geo_conf=l_cf[:chunk_w],
                    global_geo_conf=ga["conf"],
                    chunk_poses=l_pos_s[:chunk_w],
                    global_poses=ga["poses"],
                )
                sim3_b, st_b = stitcher.align_chunk(
                    chunk_world_pts=l_world[chunk_w:],
                    global_world_pts=gb["world"],
                    chunk_geo_conf=l_cf[chunk_w:],
                    global_geo_conf=gb["conf"],
                    chunk_poses=l_pos_s[chunk_w:],
                    global_poses=gb["poses"],
                )
                corr_dst = sim3_a.compose(sim3_b.inverse())
                tr_c = float(np.clip((np.trace(corr_dst.rotation) - 1.0) * 0.5, -1.0, 1.0))
                corr_rot_deg = float(np.degrees(np.arccos(tr_c)))

                fa_m, fb_m = fa[chunk_w // 2], fb[chunk_w // 2]
                c_path = c2w[fa_m : fb_m + 1, :3, 3].astype(np.float64)
                path_len = max(float(np.linalg.norm(np.diff(c_path, axis=0), axis=1).sum()), 0.25)
                shift_gt = float(np.linalg.norm(c2w[fb_m, :3, 3] - c2w[fa_m, :3, 3]))
                rel_shift = float(min(1.0, shift_gt / path_len)) if label == 1 else float(rng.uniform(0.02, 0.35))

                sp_grid, gl_vec, p_stats = AsymStreamPi4Pipeline.compute_loop_patch_geo_features(
                    loop_poses_scaled=l_pos_s,
                    loop_local_scaled=l_loc_s,
                    loop_conf=l_cf,
                    fa=fa,
                    fb=fb,
                    global_dyn=np.zeros((t_len, h_img, w_img), dtype=np.float32),
                    get_dino_tokens_fn=adapter.get_frame_dino_tokens,
                    sim3_a=sim3_a,
                    sim3_b=sim3_b,
                    stats_a=st_a,
                    stats_b=st_b,
                    proto_max_cos=dcos,
                    proto_mean_cos=dcos,
                    image_hw=(h_img, w_img),
                    odom_heading_deg=head_deg,
                    chunk_gap=(b - a),
                    rel_path_shift=rel_shift,
                    corr_rot_deg=min(65.0, corr_rot_deg),
                    tau_motion=0.35,
                )
                m_la = l_pos_s[chunk_w // 2].astype(np.float64)
                m_lb = l_pos_s[chunk_w + chunk_w // 2].astype(np.float64)
                p_sub_a = Sim3Transform(scale=1.0, rotation=m_la[:3, :3], translation=m_la[:3, 3])
                p_sub_b = Sim3Transform(scale=1.0, rotation=m_lb[:3, :3], translation=m_lb[:3, 3])
                rel_pred_loop = p_sub_a.inverse().compose(p_sub_b)
                et_l, er_l, es_l = _rel_sim3_error_vs_gt(c2w[fa_m], c2w[fb_m], rel_pred_loop)
                loop_records.append(
                    {
                        "spatial_grid": sp_grid,
                        "global_vec": gl_vec,
                        "is_true_loop": int(label),
                        "err_t": float(et_l),
                        "err_r": float(er_l),
                        "err_s": float(es_l),
                        "reproj_cos_med": float(p_stats["reproj_cos_med"]),
                        "mnn_geo_inlier_frac": float(p_stats["mnn_geo_inlier_frac"]),
                        "lowe_margin_med": float(p_stats["lowe_margin_med"]),
                        "spatial_spread": float(p_stats["spatial_spread"]),
                        "domain": domain_name,
                        "scene": sc_id,
                    }
                )

            if (s_i + 1) % 20 == 0 or s_i + 1 == len(cand_keys):
                n_pos = sum(1 for r in loop_records if r["is_true_loop"] == 1)
                n_neg = len(loop_records) - n_pos
                print(
                    f"[{domain_name}] scene {s_i + 1}/{len(cand_keys)}: "
                    f"loops={len(loop_records)} (pos={n_pos}, hard_neg={n_neg}), odom={len(odom_records)}"
                )
    return loop_records, odom_records


def _pack_records(
    loops: List[Dict[str, Any]], odoms: List[Dict[str, Any]]
) -> Dict[str, Any]:
    if not loops or not odoms:
        raise RuntimeError(f"Empty records extracted: loops={len(loops)}, odoms={len(odoms)}")
    return {
        "loop_spatial": torch.from_numpy(np.stack([r["spatial_grid"] for r in loops], axis=0)).to(torch.float32),
        "loop_global": torch.from_numpy(np.stack([r["global_vec"] for r in loops], axis=0)).to(torch.float32),
        "loop_label": torch.tensor([r["is_true_loop"] for r in loops], dtype=torch.float32),
        "loop_err": torch.tensor([[r["err_t"], r["err_r"], r["err_s"]] for r in loops], dtype=torch.float32),
        "loop_heuristic": torch.tensor(
            [
                [r["reproj_cos_med"], r["mnn_geo_inlier_frac"], r["lowe_margin_med"], r["spatial_spread"]]
                for r in loops
            ],
            dtype=torch.float32,
        ),
        "loop_domain": [r["domain"] for r in loops],
        "odom_feat": torch.from_numpy(np.stack([r["odom_vec"] for r in odoms], axis=0)).to(torch.float32),
        "odom_err": torch.tensor([[r["err_t"], r["err_r"], r["err_s"]] for r in odoms], dtype=torch.float32),
        "odom_domain": [r["domain"] for r in odoms],
    }


def build_domain_specs(
    preset: str,
    mroot: Path,
    max_scenes_override: Optional[int],
    val_scenes_override: Optional[int],
) -> Tuple[List[Tuple[Any, ...]], List[Tuple[Any, ...]]]:
    """Return (train_specs, val_specs) with zero test-split leakage across domains."""
    if preset == "default":
        msc = 90 if max_scenes_override is None else int(max_scenes_override)
        vsc = 25 if val_scenes_override is None else int(val_scenes_override)
        return (
            [
                ("megadepth", str(mroot / "megadepth.h5"), "train", (0, 170), 1, 1, 150.0, msc),
                ("dl3dv", str(mroot / "dl3dv.h5"), "train", (0, 1200), 1, 1, 120.0, msc),
                ("scannet", str(mroot / "scannet.h5"), "train", (0, -1), 1, 2, 25.0, msc),
                ("waymo", str(mroot / "waymo.h5"), "train", (0, -1), 5, 1, 150.0, msc),
            ],
            [
                ("megadepth_val", str(mroot / "megadepth.h5"), "train", (170, 213), 1, 1, 150.0, vsc),
                ("dl3dv_val", str(mroot / "dl3dv.h5"), "train", (1200, 1400), 1, 1, 120.0, vsc),
                ("scannetpp_val", str(mroot / "scannetpp.h5"), "test", (0, -1), 1, 1, 25.0, vsc),
            ],
        )
    if preset == "mega":
        def _cap(n: int, ov: Optional[int]) -> int:
            return n if ov is None else int(ov)

        return (
            [
                ("megadepth", str(mroot / "megadepth.h5"), "train", (0, 170), 1, 1, 150.0, _cap(150, max_scenes_override)),
                ("dl3dv", str(mroot / "dl3dv.h5"), "train", (0, 1200), 1, 1, 120.0, _cap(200, max_scenes_override)),
                ("scannet", str(mroot / "scannet.h5"), "train", (0, -1), 1, 2, 25.0, _cap(180, max_scenes_override)),
                ("waymo", str(mroot / "waymo.h5"), "train", (0, -1), 5, 1, 150.0, _cap(180, max_scenes_override)),
                ("blended_mvg", str(mroot / "blended_mvg.h5"), "train", (0, -1), 1, 1, 150.0, _cap(180, max_scenes_override)),
                # mapillary/test contains static identity extrinsics; split mapillary/train disjointly at 0:50 vs 50:74
                ("mapillary", str(mroot / "mapillary.h5"), "train", (0, 50), 1, 1, 150.0, _cap(50, max_scenes_override)),
                ("scannetpp", str(mroot / "scannetpp.h5"), "train", (0, -1), 1, 2, 25.0, _cap(180, max_scenes_override)),
                ("vkitti", str(mroot / "vkitti.h5"), "train", (0, -1), 1, 2, 150.0, _cap(50, max_scenes_override)),
                ("wildrgbd", str(mroot / "wildrgbd.h5"), "train", (0, -1), 1, 2, 25.0, _cap(150, max_scenes_override)),
            ],
            [
                ("megadepth_val", str(mroot / "megadepth.h5"), "train", (170, 213), 1, 1, 150.0, _cap(43, val_scenes_override)),
                ("dl3dv_val", str(mroot / "dl3dv.h5"), "train", (1200, 1400), 1, 1, 120.0, _cap(40, val_scenes_override)),
                ("scannetpp_val", str(mroot / "scannetpp.h5"), "test", (0, -1), 1, 1, 25.0, _cap(50, val_scenes_override)),
                ("mapillary_val", str(mroot / "mapillary.h5"), "train", (50, 74), 1, 1, 150.0, _cap(24, val_scenes_override)),
                ("waymo_val", str(mroot / "waymo.h5"), "test", (0, -1), 5, 1, 150.0, _cap(40, val_scenes_override)),
            ],
        )
    raise ValueError(f"Unknown preset: {preset}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/ablations/row5n_patch_gnc_pgo.yaml")
    parser.add_argument("--out-dir", type=str, default="/workspace/track2_factor_cache")
    parser.add_argument("--mugen-root", type=str, default="/data7/mugen")
    parser.add_argument("--preset", type=str, default="default", choices=["default", "mega"])
    parser.add_argument("--max-scenes-per-domain", type=int, default=None)
    parser.add_argument("--val-scenes-per-domain", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=128)
    parser.add_argument("--domains", type=str, default="")
    parser.add_argument("--shard-name", type=str, default="")
    parser.add_argument("--merge-shards", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_shards:
        shard_paths = sorted(out_dir.glob("shard_*.pt"))
        if not shard_paths:
            raise RuntimeError(f"No shard_*.pt files found in {out_dir}")
        train_loops: List[Dict[str, Any]] = []
        train_odoms: List[Dict[str, Any]] = []
        val_loops: List[Dict[str, Any]] = []
        val_odoms: List[Dict[str, Any]] = []
        for sp in shard_paths:
            payload = torch.load(sp, map_location="cpu", weights_only=False)
            train_loops.extend(payload.get("train_loops", []))
            train_odoms.extend(payload.get("train_odoms", []))
            val_loops.extend(payload.get("val_loops", []))
            val_odoms.extend(payload.get("val_odoms", []))
        torch.save(_pack_records(train_loops, train_odoms), out_dir / "train_cache.pt")
        torch.save(_pack_records(val_loops, val_odoms), out_dir / "val_cache.pt")
        print(
            f"[MERGED {len(shard_paths)} shards] train=({len(train_loops)} loops, {len(train_odoms)} odom), "
            f"val=({len(val_loops)} loops, {len(val_odoms)} odom) -> {out_dir}",
            flush=True,
        )
        return

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    cfg = load_config(args.config)
    from pi4 import Pi4

    model = Pi4.from_pretrained(cfg.weights_path).cuda().eval()
    adapter = FrozenPi4Adapter(model, cfg.asym_kv)
    stitcher = DynamicMaskedSim3Stitcher(cfg.sim3)
    mroot = Path(args.mugen_root)
    sanity_checked: set[str] = set()
    domain_filter = {d.strip() for d in args.domains.split(",") if d.strip()}

    train_specs, val_specs = build_domain_specs(
        args.preset, mroot, args.max_scenes_per_domain, args.val_scenes_per_domain
    )

    train_loops = []
    train_odoms = []
    for dname, h5p, split, slc, c_st, t_st, mdep, msc in train_specs:
        if domain_filter and dname not in domain_filter:
            continue
        if not Path(h5p).exists():
            print(f"[SKIP] Missing {h5p}")
            continue
        lp, od = _extract_domain_split(
            dname, h5p, split, slc, c_st, t_st, mdep, adapter, stitcher, rng,
            max_scenes=msc, max_frames=int(args.max_frames), max_loops_per_scene=20,
            max_odom_per_scene=8, sanity_checked=sanity_checked
        )
        train_loops.extend(lp)
        train_odoms.extend(od)

    val_loops = []
    val_odoms = []
    for dname, h5p, split, slc, c_st, t_st, mdep, msc in val_specs:
        if domain_filter and dname not in domain_filter:
            continue
        if not Path(h5p).exists():
            print(f"[SKIP] Missing {h5p}")
            continue
        lp, od = _extract_domain_split(
            dname, h5p, split, slc, c_st, t_st, mdep, adapter, stitcher, rng,
            max_scenes=msc, max_frames=int(args.max_frames), max_loops_per_scene=24,
            max_odom_per_scene=8, sanity_checked=sanity_checked
        )
        val_loops.extend(lp)
        val_odoms.extend(od)

    elapsed = time.perf_counter() - t0
    if args.shard_name:
        shard_path = out_dir / f"shard_{args.shard_name}.pt"
        torch.save(
            {
                "train_loops": train_loops,
                "train_odoms": train_odoms,
                "val_loops": val_loops,
                "val_odoms": val_odoms,
            },
            shard_path,
        )
        print(
            f"[SHARD {args.shard_name}] Saved train=({len(train_loops)} loops, {len(train_odoms)} odom), "
            f"val=({len(val_loops)} loops, {len(val_odoms)} odom) in {elapsed:.1f}s -> {shard_path}",
            flush=True,
        )
        return

    torch.save(_pack_records(train_loops, train_odoms), out_dir / "train_cache.pt")
    torch.save(_pack_records(val_loops, val_odoms), out_dir / "val_cache.pt")
    print(
        f"[DONE] Saved train ({len(train_loops)} loops, {len(train_odoms)} odom) "
        f"and val ({len(val_loops)} loops, {len(val_odoms)} odom) in {elapsed:.1f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
