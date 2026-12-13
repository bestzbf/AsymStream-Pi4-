"""AsymStream-Pi4 unified streaming pipeline supporting Row 3, Row 4, Row 5 (Tier 1), and Row 6 (Tier 2)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..config import ExperimentConfig
from ..geometry.focal_stabilizer import stabilize_tracks_shared_focal
from ..geometry.target_surface import select_surface_tracks
from ..geometry.sim3_stitcher import (
    DynamicMaskedSim3Stitcher,
    Sim3Edge,
    Sim3PoseGraphOptimizer,
    Sim3Transform,
    _orth_rot,
    blend_se3_pose,
    check_pgo_solution_safety,
    compute_salad_root_scale,
    filter_pcm_consistent_loop_edges,
    interpolate_sim3_keyframes,
    sim3_log,
    solve_weighted_sim3,
    warp_trajectory_to_keyframe_poses,
)
from ..memory.anchor_manager import (
    AnchorManager,
    _sample_static_world_points,
    compute_geometric_surprise,
)
from ..memory.asym_kv_routing import QueryTokenBank, StaticTrajectoryBank
from ..memory.window_scheduler import HybridWindowScheduler
from ..models.latent_adapter import LatentRecurrentCrossChunkAdapter
from ..models.neural_factor_net import (
    LOOP_GLOBAL_DIM,
    LOOP_SPATIAL_CHANNELS,
    LOOP_SPATIAL_HW,
    ODOM_FEAT_DIM,
    NeuralLoopFactorNet,
    load_neural_factor_net_strict,
)
from ..models.po_static_visibility import po_static_visibility_from_channels
from ..models.ssm_refiner import (
    CrossChunkDualStateSSMRefiner,
    build_scale_invariant_tier2_features,
    build_tier2_refiner_features,
    tracking_visibility_channels,
)
from ..pi4_adapter import FrozenPi4Adapter
from .base import Streaming4DOutput, canonicalize_world_to_frame0
from .baselines import (
    _lift_sampled_tracks,
    _peak_vram_gib,
    _reset_vram,
    _sample_and_lift_sparse_tracks_gpu,
    _sample_dense_tracks,
    _world_points_from_local,
)


def _frame_selector(positions: List[int]):
    """Use a tensor view for contiguous frames, and preserve explicit anchor gaps."""
    if positions and all(pos == positions[0] + offset for offset, pos in enumerate(positions)):
        return slice(positions[0], positions[-1] + 1)
    return positions


class AsymStreamPi4Pipeline:
    """O(1)-memory streaming 4D reconstruction & long-horizon tracking over frozen Pi4."""

    def __init__(
        self,
        adapter: FrozenPi4Adapter,
        cfg: ExperimentConfig,
        ssm_refiner: Optional[CrossChunkDualStateSSMRefiner] = None,
        latent_adapter: Optional[LatentRecurrentCrossChunkAdapter] = None,
        neural_factor_net: Optional[NeuralLoopFactorNet] = None,
    ):
        self.adapter = adapter
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cfg = cfg
        if (
            cfg.tracker.po_static_visibility
            and cfg.ssm_refiner.enabled
            and not cfg.ssm_refiner.scale_invariant_v2
        ):
            raise ValueError("PO static visibility requires Tier-1 trajectories")
        self.scheduler = HybridWindowScheduler(cfg.window)
        self.anchor_mgr = AnchorManager(cfg.window, cfg.tracker)
        self.stitcher = DynamicMaskedSim3Stitcher(cfg.sim3)
        self.query_bank = QueryTokenBank(
            patch_radius=cfg.asym_kv.query_patch_radius,
            max_tokens=cfg.asym_kv.max_query_bank_tokens,
        )
        self.static_bank = StaticTrajectoryBank(
            tokens_per_frame=cfg.asym_kv.static_bank_tokens_per_frame,
            max_tokens=cfg.asym_kv.static_bank_max_tokens,
            include_registers=cfg.asym_kv.static_bank_include_registers,
        )
        self.ssm_refiner = ssm_refiner
        self.latent_adapter = latent_adapter
        if neural_factor_net is None and cfg.sim3.neural_factor_enabled:
            neural_factor_net = load_neural_factor_net_strict(
                cfg.sim3.neural_factor_checkpoint, device="cpu"
            )
        self.neural_factor_net = neural_factor_net

    @staticmethod
    def _zbuf_surface_score(
        pts_2d: np.ndarray,
        pts_3d_world: np.ndarray,
        depth_map_hw: np.ndarray,
        pose_c2w: np.ndarray,
        tau: float = 0.15,
    ) -> np.ndarray:
        """Track-On2/Z-buffer surface consistency weight in (0, 1] for candidate re-ranking."""
        n_pts = pts_2d.shape[0]
        scores = np.ones((n_pts,), dtype=np.float32)
        h, w = depth_map_hw.shape[:2]
        fin = np.isfinite(pts_2d).all(axis=-1) & np.isfinite(pts_3d_world).all(axis=-1)
        if not np.any(fin):
            return scores
        w2c = np.linalg.inv(np.asarray(pose_c2w, dtype=np.float64))
        p_cam = (pts_3d_world[fin].astype(np.float64) @ w2c[:3, :3].T) + w2c[:3, 3]
        z_cam = p_cam[:, 2]
        ux = np.clip(np.round(pts_2d[fin, 0]).astype(np.int64), 0, w - 1)
        uy = np.clip(np.round(pts_2d[fin, 1]).astype(np.int64), 0, h - 1)
        z_surf = depth_map_hw[uy, ux].astype(np.float64)
        valid_z = np.isfinite(z_cam) & np.isfinite(z_surf) & (z_surf > 1e-4)
        sub_scores = np.ones((int(fin.sum()),), dtype=np.float32)
        if np.any(valid_z):
            dz = np.abs(z_cam[valid_z] - z_surf[valid_z])
            sub_scores[valid_z] = np.exp(-dz / max(float(tau), 1e-3)).astype(np.float32)
        scores[fin] = sub_scores
        return scores

    @staticmethod
    def _frame_sharpness(images_cpu: Optional[torch.Tensor], frame_idx: int) -> float:
        """Fast grayscale Laplacian-variance sharpness score (Stable3R/FrameVGGT-inspired)."""
        if images_cpu is None or frame_idx < 0 or frame_idx >= len(images_cpu):
            return 1.0
        img = images_cpu[int(frame_idx)]
        if img.ndim != 3 or img.shape[1] < 8 or img.shape[2] < 8:
            return 1.0
        stride = max(1, min(int(img.shape[1]), int(img.shape[2])) // 64)
        sub = img[:, ::stride, ::stride].float()
        gray = 0.299 * sub[0] + 0.587 * sub[1] + 0.114 * sub[2]
        if gray.shape[0] < 3 or gray.shape[1] < 3:
            return 1.0
        lap = (
            4.0 * gray[1:-1, 1:-1]
            - gray[:-2, 1:-1]
            - gray[2:, 1:-1]
            - gray[1:-1, :-2]
            - gray[1:-1, 2:]
        )
        val = float(lap.var().item())
        return val if np.isfinite(val) and val >= 0.0 else 0.0

    @staticmethod
    def _align_gcr_pose_gauge(
        src_poses_scaled: np.ndarray,
        dst_poses: np.ndarray,
        s_gauge: float,
        weights: Optional[np.ndarray] = None,
        irls_iters: int = 4,
    ) -> Sim3Transform:
        """Robust multi-keyframe camera-tripod SE(3) gauge alignment with fixed scale s_gauge.

        Avoids single-frame f0 bias (e.g., blurred/dynamic frame 0) while staying full-rank
        even for stationary or low-translation cameras via orthogonal camera-axis tripods.
        """
        src = np.asarray(src_poses_scaled, dtype=np.float64)
        dst = np.asarray(dst_poses, dtype=np.float64)
        k_num = min(len(src), len(dst))
        if k_num == 0:
            return Sim3Transform.identity()
        valid = np.array(
            [np.isfinite(src[i]).all() and np.isfinite(dst[i]).all() for i in range(k_num)],
            dtype=bool,
        )
        idx = np.flatnonzero(valid)
        if len(idx) == 0:
            return Sim3Transform.identity()
        if len(idx) == 1:
            i0 = int(idx[0])
            r_g = _orth_rot(dst[i0, :3, :3]) @ _orth_rot(src[i0, :3, :3]).T
            t_g = dst[i0, :3, 3] - float(s_gauge) * (r_g @ src[i0, :3, 3])
            return Sim3Transform(scale=float(s_gauge), rotation=r_g, translation=t_g)

        src_v = src[idx]
        dst_v = dst[idx]
        c_src = src_v[:, :3, 3] * float(s_gauge)
        c_dst = dst_v[:, :3, 3]
        span = float(np.max(np.linalg.norm(c_dst - c_dst[0:1], axis=-1))) if len(c_dst) >= 2 else 0.0
        arm = max(0.35 * span, 0.50)

        # Build 4 correspondence points per keyframe: camera center + 3 orthogonal axis tips
        pts_s = np.empty((len(idx), 4, 3), dtype=np.float64)
        pts_d = np.empty((len(idx), 4, 3), dtype=np.float64)
        pts_s[:, 0] = c_src
        pts_d[:, 0] = c_dst
        for a in range(3):
            r_s = np.stack([_orth_rot(m[:3, :3])[:, a] for m in src_v], axis=0)
            r_d = np.stack([_orth_rot(m[:3, :3])[:, a] for m in dst_v], axis=0)
            pts_s[:, a + 1] = c_src + arm * r_s
            pts_d[:, a + 1] = c_dst + arm * r_d

        if weights is not None and len(weights) >= k_num:
            base_w = np.clip(np.asarray(weights, dtype=np.float64)[idx], 0.05, 10.0)
        else:
            base_w = np.ones(len(idx), dtype=np.float64)

        w_cur = base_w.copy()
        tf = Sim3Transform.identity()
        src_flat = pts_s.reshape(-1, 3)
        dst_flat = pts_d.reshape(-1, 3)
        for _ in range(max(1, int(irls_iters))):
            w_flat = np.repeat(w_cur, 4)
            tf = solve_weighted_sim3(src_flat, dst_flat, w_flat, fix_scale=True)
            pred = tf.apply_points(src_flat).reshape(len(idx), 4, 3)
            kf_err = np.linalg.norm(pred - pts_d, axis=-1).mean(axis=-1)
            delta = max(float(np.median(kf_err)) * 1.5, 0.05)
            huber = np.where(kf_err <= delta, 1.0, delta / np.maximum(kf_err, 1e-8))
            w_cur = base_w * huber

        return Sim3Transform(scale=float(s_gauge), rotation=_orth_rot(tf.rotation), translation=tf.translation)

    def _select_gcr_keyframes(
        self,
        chunk_keyframes: Dict[int, int],
        max_k: int,
        committed_end: Optional[int] = None,
        global_dyn: Optional[np.ndarray] = None,
        global_conf: Optional[np.ndarray] = None,
        global_poses: Optional[np.ndarray] = None,
        images_cpu: Optional[torch.Tensor] = None,
        start_frame: int = 0,
    ) -> List[int]:
        """Select a bounded diverse subset R (|R| <= max_k) of keyframes within [start_frame, committed_end)."""
        max_k = max(2, int(max_k))
        t_start = max(0, int(start_frame))
        if (
            self.cfg.gcr.dense_uniform_keyframes
            and committed_end is not None
            and committed_end - t_start >= 2
        ):
            t_end = int(committed_end)
            span_len = t_end - t_start
            cap = min(max_k, span_len)
            must: set[int] = {t_start, t_end - 1}
            for sa in self.anchor_mgr.static_anchors:
                sa_i = int(sa)
                if t_start <= sa_i < t_end:
                    must.add(sa_i)
            selected: set[int] = set(must)
            if len(selected) >= cap:
                sel_sorted = sorted(selected)
                if len(sel_sorted) > cap:
                    mid = sel_sorted[1:-1]
                    take = np.linspace(0, len(mid) - 1, cap - 2, dtype=np.int64)
                    return sorted({sel_sorted[0], sel_sorted[-1], *(mid[int(i)] for i in take)})
                return sel_sorted

            has_qual = (
                global_dyn is not None
                and global_conf is not None
                and global_dyn.shape[0] >= t_end
                and global_conf.shape[0] >= t_end
            )
            tau_m = float(self.cfg.sim3.tau_motion)

            def _frame_qual(cf: int) -> float:
                if not has_qual:
                    return 1.0
                assert global_dyn is not None and global_conf is not None
                return float((1.0 - np.mean(global_dyn[cf] > tau_m)) * np.mean(global_conf[cf]))

            if (
                self.cfg.gcr.use_motion_kcenter_keyframes
                and global_poses is not None
                and len(global_poses) >= t_end
            ):
                poses_sub = np.asarray(global_poses[:t_end], dtype=np.float64)
                centers = poses_sub[:, :3, 3]
                rots = poses_sub[:, :3, :3]
                fin_p = np.isfinite(poses_sub).all(axis=(1, 2))
                traj_span = (
                    float(np.max(np.linalg.norm(centers[fin_p] - centers[fin_p][0:1], axis=-1)))
                    if int(fin_p.sum()) >= 2
                    else 0.0
                )
                norm_scale = max(traj_span * 0.25, 0.25)

                # Cumulative motion arc-length (translation + rotation + small time floor)
                step_m = np.full(t_end, 0.02, dtype=np.float64)
                step_m[0] = 0.0
                for t_i in range(1, t_end):
                    if fin_p[t_i] and fin_p[t_i - 1]:
                        dt_n = min(float(np.linalg.norm(centers[t_i] - centers[t_i - 1])) / norm_scale, 2.0)
                        tr_r = float(np.trace(rots[t_i - 1].T @ rots[t_i]))
                        ang = float(np.arccos(np.clip(0.5 * (tr_r - 1.0), -1.0, 1.0)))
                        dr_n = min(ang / 0.25, 4.0)
                        step_m[t_i] = dt_n + dr_n + 0.02
                cum_m = np.cumsum(step_m)
                total_m = float(cum_m[-1]) if t_end > 1 else 1.0

                rem = cap - len(selected)
                n_arc = rem if rem <= 4 else max(2, int(round(rem * 0.65)))
                m_edges = np.linspace(0.0, total_m, n_arc + 1)
                for b in range(n_arc):
                    lo = int(np.searchsorted(cum_m, m_edges[b], side="left"))
                    hi = int(np.searchsorted(cum_m, m_edges[b + 1], side="right"))
                    lo = max(0, min(t_end - 1, lo))
                    hi = max(lo + 1, min(t_end, hi))
                    cands = (
                        list(range(lo, hi))
                        if (hi - lo) <= 8
                        else np.linspace(lo, hi - 1, 8, dtype=np.int64).tolist()
                    )
                    sh_vals = [self._frame_sharpness(images_cpu, int(c)) for c in cands]
                    sh_max = max(max(sh_vals), 1e-6)
                    best_f = int(cands[0])
                    best_sc = -1.0
                    for cf_raw, sh_v in zip(cands, sh_vals):
                        cf = int(cf_raw)
                        sh_fac = 0.55 + 0.45 * (sh_v / sh_max) if images_cpu is not None else 1.0
                        sc = _frame_qual(cf) * sh_fac
                        if sc > best_sc:
                            best_sc = sc
                            best_f = cf
                    if best_f not in selected and len(selected) < cap:
                        selected.add(best_f)

                # Fill remaining slots via Stable3R/FrameVGGT-inspired k-center farthest-first coverage
                if len(selected) < cap:
                    pool_raw = (
                        list(range(t_end))
                        if t_end <= 128
                        else np.linspace(0, t_end - 1, 128, dtype=np.int64).tolist()
                    )
                    pool = [int(f) for f in sorted(set(pool_raw)) if int(f) not in selected and fin_p[int(f)]]
                    if pool:
                        q_pool = np.array([_frame_qual(f) for f in pool], dtype=np.float64)
                        q_thr = 0.40 * float(np.median(q_pool))
                        pool_hi = [f for f, q in zip(pool, q_pool) if q >= q_thr]
                        if len(pool_hi) >= (cap - len(selected)):
                            pool = pool_hi

                        def _pose_sig(f: int) -> np.ndarray:
                            pos_n = centers[f] / max(traj_span, 0.25)
                            fwd = rots[f, :3, 2]
                            vec = np.concatenate((pos_n, fwd), axis=0)
                            return vec / max(float(np.linalg.norm(vec)), 1e-6)

                        all_need = sorted(selected | set(pool))
                        sigs = {f: _pose_sig(f) for f in all_need}
                        protos: Dict[int, Optional[np.ndarray]] = {}
                        proto_fn = getattr(self.adapter, "get_frame_dino_prototype", None)
                        for f in all_need:
                            p_t = proto_fn(f) if proto_fn is not None else None
                            if p_t is not None:
                                pn = (
                                    p_t.detach().float().cpu().numpy()
                                    if isinstance(p_t, torch.Tensor)
                                    else np.asarray(p_t, dtype=np.float32)
                                ).reshape(-1)
                                pn = pn / max(float(np.linalg.norm(pn)), 1e-6)
                                protos[f] = pn
                            else:
                                protos[f] = None

                        def _pair_dist(fa: int, fb: int) -> float:
                            dp = float(max(0.0, 1.0 - float(np.dot(sigs[fa], sigs[fb]))))
                            pa, pb = protos.get(fa), protos.get(fb)
                            if pa is not None and pb is not None and pa.shape == pb.shape:
                                dd = float(max(0.0, 1.0 - float(np.dot(pa, pb))))
                                return 0.60 * dp + 0.40 * dd
                            return dp

                        ref_list = sorted(selected)
                        cand_set = list(pool)
                        while len(selected) < cap and cand_set:
                            best_f = cand_set[0]
                            best_d = -1.0
                            for cf in cand_set:
                                min_d = min(_pair_dist(cf, rf) for rf in ref_list)
                                if min_d > best_d:
                                    best_d = min_d
                                    best_f = cf
                            selected.add(best_f)
                            ref_list.append(best_f)
                            cand_set.remove(best_f)

                return sorted(selected)

            # Legacy dense uniform temporal binning: pick lowest-dynamic highest-conf frame per bin
            edges = np.linspace(t_start, t_end, cap + 1, dtype=np.int64)
            bin_picks: List[int] = []
            for b in range(cap):
                lo = int(edges[b])
                hi = max(lo + 1, min(t_end, int(edges[b + 1])))
                if not has_qual or (hi - lo) <= 1:
                    pick_f = min(t_end - 1, (lo + hi - 1) // 2)
                else:
                    # Subsample at most 8 candidates inside large bins for fast O(1) selection
                    cands = (
                        range(lo, hi)
                        if (hi - lo) <= 8
                        else np.linspace(lo, hi - 1, 8, dtype=np.int64).tolist()
                    )
                    best_f = lo
                    best_sc = -1.0
                    for cand_f in cands:
                        cf = int(cand_f)
                        sc = _frame_qual(cf)
                        if sc > best_sc:
                            best_sc = sc
                            best_f = cf
                    pick_f = best_f
                if pick_f not in selected:
                    bin_picks.append(pick_f)

            need = cap - len(selected)
            if len(bin_picks) <= need:
                selected.update(bin_picks)
            elif need > 0:
                idx_take = np.linspace(0, len(bin_picks) - 1, need, dtype=np.int64)
                for ii in idx_take:
                    selected.add(bin_picks[int(ii)])
            return sorted(selected)

        must_legacy: set[int] = {0}
        for sa in self.anchor_mgr.static_anchors:
            if committed_end is None or int(sa) < committed_end:
                must_legacy.add(int(sa))
        if chunk_keyframes:
            last_kf = int(chunk_keyframes[max(chunk_keyframes.keys())])
            if committed_end is None or last_kf < committed_end:
                must_legacy.add(last_kf)

        selected_l = sorted(must_legacy)
        if len(selected_l) > max_k:
            first_f = selected_l[0]
            last_f = selected_l[-1]
            middle = selected_l[1:-1]
            take = np.linspace(0, len(middle) - 1, max_k - 2, dtype=np.int64)
            return sorted({first_f, last_f, *(middle[int(i)] for i in take)})

        pool = [
            f
            for f in sorted(set(chunk_keyframes.values()))
            if f not in must_legacy and (committed_end is None or f < committed_end)
        ]
        if pool and len(selected_l) < max_k:
            need = max_k - len(selected_l)
            if len(pool) <= need:
                selected_l.extend(pool)
            else:
                pick = np.linspace(0, len(pool) - 1, need, dtype=np.int64)
                selected_l.extend(pool[int(i)] for i in pick)
        return sorted(set(selected_l))

    @staticmethod
    def _verify_pose_gcr_keyframe(
        target_local: np.ndarray,
        cur_local: np.ndarray,
        dyn_mask: np.ndarray,
        conf_tgt: np.ndarray,
        conf_cur: np.ndarray,
        tau_motion: float = 0.35,
    ) -> Tuple[Optional[float], float, float]:
        """Compute (scale_ratio, static_ratio, relative_local_residual) for GCR keyframe acceptance."""
        p_tgt = np.asarray(target_local, dtype=np.float64).reshape(-1, 3)
        p_cur = np.asarray(cur_local, dtype=np.float64).reshape(-1, 3)
        z_tgt = p_tgt[:, 2]
        z_cur = p_cur[:, 2]
        dyn = np.asarray(dyn_mask, dtype=np.float64).reshape(-1)
        ct = np.asarray(conf_tgt, dtype=np.float64).reshape(-1)
        cc = np.asarray(conf_cur, dtype=np.float64).reshape(-1)

        valid = (
            np.isfinite(p_tgt).all(axis=1)
            & np.isfinite(p_cur).all(axis=1)
            & (z_tgt > 0.05)
            & (z_cur > 0.05)
        )
        n_valid = int(valid.sum())
        if n_valid < 32:
            return None, 0.0, float("inf")

        stat = valid & (dyn < tau_motion) & (ct > 0.15) & (cc > 0.15)
        static_ratio = float(stat.sum() / max(n_valid, 1))
        mask = stat if int(stat.sum()) >= 64 else valid
        ratios = z_tgt[mask] / z_cur[mask]
        good_r = np.isfinite(ratios) & (ratios > 0.05) & (ratios < 20.0)
        if int(good_r.sum()) < 32:
            return None, static_ratio, float("inf")
        s_med = float(np.median(ratios[good_r]))

        # Relative camera-frame 3D residual (invariant to global pose drift; catches collapsed/corrupt GCR frames)
        p_t_m = p_tgt[mask][good_r]
        p_c_m = p_cur[mask][good_r] * s_med
        denom = np.maximum(np.linalg.norm(p_t_m, axis=1), 0.25)
        rel_err = np.linalg.norm(p_c_m - p_t_m, axis=1) / denom
        rel_res = float(np.median(rel_err))
        return s_med, static_ratio, rel_res

    @staticmethod
    def _robust_static_depth_ratio(
        num_local: np.ndarray,
        den_local: np.ndarray,
        dyn_mask: np.ndarray,
        conf_a: np.ndarray,
        conf_b: np.ndarray,
        tau_motion: float = 0.35,
    ) -> Optional[float]:
        """Compute robust median static depth ratio median(z_num / z_den) for one keyframe."""
        s_med, _, _ = AsymStreamPi4Pipeline._verify_pose_gcr_keyframe(
            num_local, den_local, dyn_mask, conf_a, conf_b, tau_motion=tau_motion
        )
        return s_med

    @staticmethod
    def _estimate_pinhole_from_local_pts(local_pts: np.ndarray) -> Tuple[float, float, float, float]:
        """Estimate effective (fx, fy, cx, cy) directly from a [H, W, 3] camera-frame pointmap."""
        h, w = local_pts.shape[:2]
        cx = (w - 1) * 0.5
        cy = (h - 1) * 0.5
        step = max(1, min(h, w) // 32)
        ys = np.arange(0, h, step, dtype=np.float64)
        xs = np.arange(0, w, step, dtype=np.float64)
        uu, vv = np.meshgrid(xs, ys)
        pts = np.asarray(local_pts[::step, ::step], dtype=np.float64)
        z = pts[..., 2]
        fin = np.isfinite(pts).all(axis=-1) & (z > 0.1)
        f_default = float(max(h, w))
        f_lo, f_hi = 0.25 * f_default, 4.0 * f_default

        fx = f_default
        mx = fin & (np.abs(pts[..., 0] / np.maximum(z, 1e-6)) > 0.05) & (np.abs(uu - cx) > 2.0)
        if int(mx.sum()) >= 16:
            cand_fx = (uu[mx] - cx) / (pts[mx, 0] / z[mx])
            cand_fx = cand_fx[np.isfinite(cand_fx) & (cand_fx > f_lo) & (cand_fx < f_hi)]
            if len(cand_fx) >= 16:
                fx = float(np.median(cand_fx))

        fy = fx
        my = fin & (np.abs(pts[..., 1] / np.maximum(z, 1e-6)) > 0.05) & (np.abs(vv - cy) > 2.0)
        if int(my.sum()) >= 16:
            cand_fy = (vv[my] - cy) / (pts[my, 1] / z[my])
            cand_fy = cand_fy[np.isfinite(cand_fy) & (cand_fy > f_lo) & (cand_fy < f_hi)]
            if len(cand_fy) >= 16:
                fy = float(np.median(cand_fy))
        return fx, fy, cx, cy

    @staticmethod
    def _verify_cross_frame_static_pair(
        pose_a: np.ndarray,
        pose_b: np.ndarray,
        local_a: np.ndarray,
        local_b: np.ndarray,
        dyn_a: np.ndarray,
        dyn_b: np.ndarray,
        conf_a: np.ndarray,
        conf_b: np.ndarray,
        intr_b: Tuple[float, float, float, float],
        tau_motion: float = 0.35,
        dino_sampler_a=None,
        dino_sampler_b=None,
    ) -> Tuple[float, Optional[float], int]:
        """Verify relative pose (pose_a -> pose_b) on held-out static 3D-to-2D correspondences.

        Catches world-frame pose errors (e.g. 5 deg yaw bias) even when per-frame local pointmaps
        are clean, via both projected depth agreement and optional DINOv3 appearance cosine.
        """
        h, w = local_a.shape[:2]
        fx, fy, cx, cy = intr_b
        step = max(1, min(h, w) // 24)
        ys = np.arange(step // 2, h, step, dtype=np.int64)
        xs = np.arange(step // 2, w, step, dtype=np.int64)
        uu, vv = np.meshgrid(xs, ys)
        pts_a = np.asarray(local_a[vv, uu], dtype=np.float64).reshape(-1, 3)
        da = np.asarray(dyn_a[vv, uu], dtype=np.float64).reshape(-1)
        ca = np.asarray(conf_a[vv, uu], dtype=np.float64).reshape(-1)
        xy_a = np.stack((uu.reshape(-1), vv.reshape(-1)), axis=-1).astype(np.float32)

        valid_a = np.isfinite(pts_a).all(axis=1) & (pts_a[:, 2] > 0.1) & (da < tau_motion) & (ca > 0.15)
        if int(valid_a.sum()) < 16:
            return float("inf"), None, 0

        pts_a_v = pts_a[valid_a]
        xy_a_v = xy_a[valid_a]
        t_ba = np.linalg.inv(np.asarray(pose_b, dtype=np.float64)) @ np.asarray(pose_a, dtype=np.float64)
        pts_in_b = (pts_a_v @ t_ba[:3, :3].T) + t_ba[:3, 3]
        z_in_b = pts_in_b[:, 2]
        pos_z = np.isfinite(pts_in_b).all(axis=1) & (z_in_b > 0.1)
        if int(pos_z.sum()) < 16:
            return float("inf"), None, 0

        u_b = fx * (pts_in_b[:, 0] / np.maximum(z_in_b, 1e-6)) + cx
        v_b = fy * (pts_in_b[:, 1] / np.maximum(z_in_b, 1e-6)) + cy
        in_img = pos_z & (u_b >= 1.0) & (u_b <= w - 2.0) & (v_b >= 1.0) & (v_b <= h - 2.0)
        if int(in_img.sum()) < 16:
            return float("inf"), None, 0

        ux = np.round(u_b[in_img]).astype(np.int64)
        vy = np.round(v_b[in_img]).astype(np.int64)
        z_obs_b = np.asarray(local_b[vy, ux, 2], dtype=np.float64)
        db = np.asarray(dyn_b[vy, ux], dtype=np.float64)
        cb = np.asarray(conf_b[vy, ux], dtype=np.float64)
        ok_b = np.isfinite(z_obs_b) & (z_obs_b > 0.1) & (db < tau_motion) & (cb > 0.15)
        n_covis = int(ok_b.sum())
        if n_covis < 12:
            return float("inf"), None, n_covis

        z_pred = z_in_b[in_img][ok_b]
        z_gt_b = z_obs_b[ok_b]
        rel_z_err = float(np.median(np.abs(z_pred - z_gt_b) / np.maximum(z_gt_b, 0.25)))

        mean_cos: Optional[float] = None
        if dino_sampler_a is not None and dino_sampler_b is not None:
            xy_a_ok = xy_a_v[in_img][ok_b]
            xy_b_ok = np.stack((u_b[in_img][ok_b], v_b[in_img][ok_b]), axis=-1).astype(np.float32)
            tok_a = dino_sampler_a(xy_a_ok)
            tok_b = dino_sampler_b(xy_b_ok)
            if tok_a is not None and tok_b is not None and len(tok_a) == len(tok_b) and len(tok_a) >= 12:
                mean_cos = float((tok_a * tok_b).sum(dim=-1).mean().item())

        return rel_z_err, mean_cos, n_covis

    @torch.inference_mode()
    def _run_bidirectional_gcr(
        self,
        images_cpu: torch.Tensor,
        recon_frames: List[int],
        committed_end: int,
        global_poses: np.ndarray,
        global_local_pts: np.ndarray,
        global_world_pts: np.ndarray,
        global_conf: np.ndarray,
        global_dyn: np.ndarray,
        chunk_keyframes: Dict[int, int],
        out_3d: Optional[np.ndarray],
        ref_3d: Optional[np.ndarray],
        height: int,
        width: int,
        use_static_bank: bool,
        origin_3d: Optional[np.ndarray] = None,
        start_frame: int = 0,
        frame_scales: Optional[np.ndarray] = None,
        collar_end: int = 0,
        is_multi_basin: bool = False,
    ) -> Dict[str, Any]:
        """LingBot-Map 2.0-inspired training-free Periodic / Hierarchical-Basin Bidirectional GCR."""
        t_start = max(0, int(start_frame))
        c_end = int(collar_end) if int(collar_end) > t_start else 0
        write_start = max(t_start, c_end - 1) if c_end > t_start else t_start
        if committed_end - write_start <= 1 or len(recon_frames) < 2:
            return {"applied": 0.0, "accepted_kfs": float(len(recon_frames))}

        def _scaled_local(f_idx: int) -> np.ndarray:
            if frame_scales is None:
                return global_local_pts[f_idx]
            sf = float(frame_scales[f_idx])
            return global_local_pts[f_idx] if abs(sf - 1.0) <= 1e-6 else (global_local_pts[f_idx] * sf)

        if self.cfg.gcr.require_global_covis and len(recon_frames) >= 4:
            # Pre-GCR Dual-Regime Workspace Compactness & Co-Visibility Gate (~1 ms CPU, BEFORE Pi4):
            # Bidirectional GCR excels in compact co-visible workspaces (indoor rooms, orbiting objects)
            # where camera baselines stay bounded relative to scene depth, while large-scale multi-basin
            # exploration (bbox_diag / med_depth > threshold) transitions cleanly to Arc-PCM Loop PGO.
            if self.cfg.gcr.max_submap_diag_depth_ratio > 0.0:
                diag_start = write_start if is_multi_basin else t_start
                sub_centers = global_poses[diag_start:committed_end, :3, 3].astype(np.float64)
                fin_c = np.isfinite(sub_centers).all(axis=1)
                if int(fin_c.sum()) >= 4:
                    c_ok = sub_centers[fin_c]
                    bbox_diag = float(np.linalg.norm(c_ok.max(axis=0) - c_ok.min(axis=0)))
                    z_pick = [
                        recon_frames[i]
                        for i in np.linspace(0, len(recon_frames) - 1, min(8, len(recon_frames)), dtype=int)
                    ]
                    z_vals = [
                        float(np.nanmedian(_scaled_local(f)[..., 2]))
                        for f in z_pick
                        if np.isfinite(global_local_pts[f, ..., 2]).any()
                    ]
                    med_z_ws = max(float(np.median(z_vals)) if z_vals else 1.0, 0.5)
                    diag_ratio = bbox_diag / med_z_ws
                    diag_limit = float(self.cfg.gcr.max_submap_diag_depth_ratio) * (1.15 if is_multi_basin else 1.0)
                    if diag_ratio > diag_limit:
                        return {
                            "applied": 0.0,
                            "accepted_kfs": 0.0,
                            "skipped_global_covis": 1.0,
                            "bbox_diag_depth_ratio": float(diag_ratio),
                        }
            max_long_cos = -1.0
            max_3d_covis = 0
            min_end_dist = float("inf")
            fail_3d = False
            fail_cos = False
            fail_dist = False
            if not is_multi_basin:
                frac_div = 5 if self.cfg.gcr.max_submap_diag_depth_ratio > 0.0 else 3
                third = max(2, len(recon_frames) // frac_div)
                early_kfs = recon_frames[:third]
                late_kfs = recon_frames[-third:]
                pick_e = [early_kfs[i] for i in np.linspace(0, len(early_kfs) - 1, min(4, len(early_kfs)), dtype=int)]
                pick_l = [late_kfs[i] for i in np.linspace(0, len(late_kfs) - 1, min(4, len(late_kfs)), dtype=int)]

                for fa in pick_e:
                    pa = self.adapter.get_frame_dino_prototype(fa)
                    loc_a = _scaled_local(fa)
                    ca = global_poses[fa, :3, 3].astype(np.float64)
                    for fb in pick_l:
                        if fb == fa:
                            continue
                        cb = global_poses[fb, :3, 3].astype(np.float64)
                        d_ab = float(np.linalg.norm(cb - ca))
                        if d_ab < min_end_dist:
                            min_end_dist = d_ab
                        pb = self.adapter.get_frame_dino_prototype(fb)
                        if pa is not None and pb is not None:
                            c_val = float(np.clip(np.dot(pa, pb), -1.0, 1.0))
                            if c_val > max_long_cos:
                                max_long_cos = c_val
                        loc_b = _scaled_local(fb)
                        intr_b = self._estimate_pinhole_from_local_pts(loc_b)
                        _, _, n_cov = self._verify_cross_frame_static_pair(
                            global_poses[fa],
                            global_poses[fb],
                            loc_a,
                            loc_b,
                            global_dyn[fa],
                            global_dyn[fb],
                            global_conf[fa],
                            global_conf[fb],
                            intr_b,
                            tau_motion=self.cfg.sim3.tau_motion,
                        )
                        if n_cov > max_3d_covis:
                            max_3d_covis = int(n_cov)
                fail_3d = max_3d_covis < int(self.cfg.gcr.global_covis_min_3d_pts)
                fail_cos = max_long_cos < float(self.cfg.gcr.global_covis_cos_thresh)
                if self.cfg.gcr.max_endpoint_dist_depth_ratio > 0.0 and np.isfinite(min_end_dist):
                    z_samples = [
                        float(np.nanmedian(_scaled_local(f)[..., 2]))
                        for f in (pick_e[:2] + pick_l[:2])
                        if np.isfinite(global_local_pts[f, ..., 2]).any()
                    ]
                    med_z_sub = max(float(np.median(z_samples)) if z_samples else 1.0, 0.5)
                    fail_dist = (min_end_dist / med_z_sub) > float(self.cfg.gcr.max_endpoint_dist_depth_ratio)
            fail_chain = False
            chain_covis_ratio = 1.0
            if self.cfg.gcr.min_chain_covis_ratio > 0.0 and len(recon_frames) >= 4:
                n_pairs = len(recon_frames) - 1
                n_ok = 0
                min_pts_c = int(self.cfg.gcr.global_covis_min_3d_pts)
                for m_i in range(n_pairs):
                    fa_c = recon_frames[m_i]
                    fb_c = recon_frames[m_i + 1]
                    loc_a_c = _scaled_local(fa_c)
                    loc_b_c = _scaled_local(fb_c)
                    intr_b_c = self._estimate_pinhole_from_local_pts(loc_b_c)
                    _, _, n_cov_c = self._verify_cross_frame_static_pair(
                        global_poses[fa_c],
                        global_poses[fb_c],
                        loc_a_c,
                        loc_b_c,
                        global_dyn[fa_c],
                        global_dyn[fb_c],
                        global_conf[fa_c],
                        global_conf[fb_c],
                        intr_b_c,
                        tau_motion=self.cfg.sim3.tau_motion,
                    )
                    if int(n_cov_c) >= min_pts_c:
                        n_ok += 1
                chain_covis_ratio = float(n_ok) / float(max(n_pairs, 1))
                fail_chain = chain_covis_ratio < float(self.cfg.gcr.min_chain_covis_ratio)
            skip_submap = (
                fail_chain
                if is_multi_basin
                else (
                    (fail_3d or fail_dist or fail_chain)
                    if self.cfg.gcr.require_3d_covis_only
                    else ((fail_3d and fail_cos) or fail_chain)
                )
            )
            if skip_submap:
                return {
                    "applied": 0.0,
                    "accepted_kfs": 0.0,
                    "skipped_global_covis": 1.0,
                    "max_long_cos": float(max_long_cos),
                    "max_3d_covis": float(max_3d_covis),
                    "chain_covis_ratio": float(chain_covis_ratio),
                    "min_end_dist": float(min_end_dist) if np.isfinite(min_end_dist) else -1.0,
                }

        imgs_r = images_cpu[recon_frames].unsqueeze(0).to(self.device)
        norm_r = self.adapter.normalize_images(imgs_r)
        recon_geo = self.adapter.run_geometry(
            norm_r,
            frame_indices=recon_frames,
            historical_local_mask=None,
            static_bank=None,
            return_bank_hidden=use_static_bank,
        )
        recon_local = recon_geo["local_points"][0].cpu().numpy()
        recon_poses = recon_geo["camera_poses"][0].cpu().numpy()
        recon_mscale = float(recon_geo["metric_scale"][0].item())
        recon_conf = recon_geo["confidence"][0].cpu().numpy()
        recon_world = _world_points_from_local(recon_local, recon_poses, recon_mscale)
        recon_poses_scaled = recon_poses.copy()
        recon_poses_scaled[:, :3, 3] *= recon_mscale
        recon_local_scaled = (recon_local * recon_mscale).astype(np.float32)

        if self.cfg.gcr.use_pose_anchored_gcr:
            # Exact Pose-Anchored Bidirectional GCR: preserve global bidirectional Pi4 camera poses directly
            # instead of noisy 1-frame pointmap refitting, while scaling per-frame dense depth cleanly.
            f0 = recon_frames[0]
            gauge_ratios: List[float] = []
            valid_g_idx: List[int] = []
            valid_g_frames: List[int] = []
            valid_g_weights: List[float] = []
            for r_i, f in enumerate(recon_frames):
                if t_start <= f < committed_end:
                    rat = self._robust_static_depth_ratio(
                        _scaled_local(f),
                        recon_local_scaled[r_i],
                        global_dyn[f],
                        global_conf[f],
                        recon_conf[r_i],
                        tau_motion=self.cfg.sim3.tau_motion,
                    )
                    if rat is not None:
                        gauge_ratios.append(rat)
                    valid_g_idx.append(r_i)
                    valid_g_frames.append(f)
                    stat_w = float(
                        (1.0 - np.mean(global_dyn[f] > self.cfg.sim3.tau_motion))
                        * np.mean(np.minimum(global_conf[f], recon_conf[r_i]))
                    )
                    valid_g_weights.append(max(stat_w, 0.05))
            s_gauge = float(np.clip(np.median(gauge_ratios), 0.1, 10.0)) if gauge_ratios else 1.0
            # Overlap-Anchored Basin Gauge for multi-basin B_m (m >= 2): align the full shared collar
            # [t_start, c_end) to committed Basin B_{m-1} via Dynamic-Masked Sim(3) for sub-0.1 deg seam precision.
            collar_pos = [r_i for r_i, f in enumerate(recon_frames) if t_start <= f < c_end] if c_end > t_start else []
            if len(collar_pos) >= 2:
                collar_frames = [recon_frames[r_i] for r_i in collar_pos]
                ref_collar_loc = np.stack([_scaled_local(f) for f in collar_frames], axis=0)
                ref_collar_world = _world_points_from_local(ref_collar_loc, global_poses[collar_frames], 1.0)
                sim3_gauge, collar_stats = self.stitcher.align_chunk(
                    chunk_world_pts=recon_world[collar_pos],
                    global_world_pts=ref_collar_world,
                    chunk_geo_conf=recon_conf[collar_pos],
                    global_geo_conf=global_conf[collar_frames],
                    chunk_dyn_mask=global_dyn[collar_frames],
                    global_dyn_mask=global_dyn[collar_frames],
                    chunk_poses=recon_poses_scaled[collar_pos],
                    global_poses=global_poses[collar_frames],
                )
                collar_rel = float(collar_stats.get("rel_median_residual", collar_stats.get("median_residual", 1.0)))
                collar_poses_al = sim3_gauge.apply_camera_poses(recon_poses_scaled[collar_pos])
                collar_rot_errs: List[float] = []
                for c_i, cf in enumerate(collar_frames):
                    if np.isfinite(global_poses[cf, :3, :3]).all() and np.isfinite(collar_poses_al[c_i, :3, :3]).all():
                        r_c_diff = _orth_rot(global_poses[cf, :3, :3]).T @ _orth_rot(collar_poses_al[c_i, :3, :3])
                        tr_c = float(np.clip((np.trace(r_c_diff) - 1.0) * 0.5, -1.0, 1.0))
                        collar_rot_errs.append(float(np.degrees(np.arccos(tr_c))))
                med_collar_rot = float(np.median(collar_rot_errs)) if collar_rot_errs else 0.0
                max_collar_rot = float(self.cfg.gcr.basin_collar_max_rot_deg)
                if (
                    collar_stats.get("static_ratio", 0.0) < 0.20
                    or collar_rel > float(self.cfg.gcr.basin_collar_max_rel_residual)
                    or (max_collar_rot > 0.0 and med_collar_rot > max_collar_rot)
                    or abs(float(np.log(max(float(sim3_gauge.scale), 1e-6) / max(s_gauge, 1e-6)))) > 0.20
                ):
                    return {
                        "applied": 0.0,
                        "accepted_kfs": 0.0,
                        "rejected_rpe_guard": 1.0,
                        "collar_rel_residual": collar_rel,
                        "collar_med_rot_deg": med_collar_rot,
                    }
                s_gauge = float(sim3_gauge.scale)
                # Preserve exact multi-frame collar rotation & scale while pinning seam camera center to 0.000m offset
                if write_start in recon_frames and np.isfinite(global_poses[write_start, :3, 3]).all():
                    seam_r_i = recon_frames.index(write_start)
                    p_seam_tgt = sim3_gauge.apply_camera_poses(
                        recon_poses_scaled[seam_r_i : seam_r_i + 1]
                    )[0, :3, 3].astype(np.float64)
                    dt_seam = global_poses[write_start, :3, 3].astype(np.float64) - p_seam_tgt
                    sim3_gauge = Sim3Transform(
                        scale=sim3_gauge.scale,
                        rotation=sim3_gauge.rotation,
                        translation=sim3_gauge.translation + dt_seam,
                    )
            elif self.cfg.gcr.multi_keyframe_gauge and len(valid_g_idx) >= 2 and t_start == 0:
                sim3_gauge = self._align_gcr_pose_gauge(
                    recon_poses_scaled[valid_g_idx],
                    global_poses[valid_g_frames],
                    s_gauge=s_gauge,
                    weights=np.asarray(valid_g_weights, dtype=np.float64),
                )
            else:
                r_gauge = _orth_rot(global_poses[f0, :3, :3]) @ _orth_rot(recon_poses_scaled[0, :3, :3]).T
                t_gauge = global_poses[f0, :3, 3].astype(np.float64) - s_gauge * (
                    r_gauge @ recon_poses_scaled[0, :3, 3].astype(np.float64)
                )
                sim3_gauge = Sim3Transform(scale=s_gauge, rotation=r_gauge, translation=t_gauge)
            target_poses_all = sim3_gauge.apply_camera_poses(recon_poses_scaled)
            recon_world = sim3_gauge.apply_points(recon_world).astype(np.float32)
            target_local_all = (recon_local_scaled * s_gauge).astype(np.float32)

            accepted_frames: List[int] = []
            accepted_targets: List[np.ndarray] = []
            accepted_scales: List[float] = []
            accepted_r_pos: Dict[int, int] = {}
            max_res = float(self.cfg.gcr.max_residual)
            max_log_s = float(self.cfg.gcr.max_scale_log_diff)

            # Rotation-compensated parallax guard (baseline / scene depth) so pure rotations preserve scale
            valid_kf_pos = [global_poses[f, :3, 3].astype(np.float64) for f in recon_frames if t_start <= f < committed_end]
            traj_span = (
                float(max(np.linalg.norm(p - valid_kf_pos[0]) for p in valid_kf_pos))
                if len(valid_kf_pos) >= 2
                else 0.0
            )
            scene_depths = [
                float(np.nanmedian(_scaled_local(f)[..., 2]))
                for f in recon_frames[:8]
                if t_start <= f < committed_end and np.isfinite(global_local_pts[f, ..., 2]).any()
            ]
            med_scene_z = max(float(np.median(scene_depths)) if scene_depths else 1.0, 0.25)
            low_parallax = (traj_span / med_scene_z) < 0.03

            def _pair_rejected(
                fa: int,
                pose_a_old: np.ndarray,
                pose_a_new: np.ndarray,
                scale_a: float,
                fb: int,
                pose_b_new: np.ndarray,
                scale_b: float,
                min_old_covis: int = 32,
            ) -> bool:
                loc_a = _scaled_local(fa)
                loc_b = _scaled_local(fb)
                intr_b = self._estimate_pinhole_from_local_pts(loc_b)
                dino_a_fn = lambda xy, _fa=fa: self.adapter.sample_dino_at_pixels(_fa, xy, (height, width))
                dino_b_fn = lambda xy, _fb=fb: self.adapter.sample_dino_at_pixels(_fb, xy, (height, width))
                z_old, cos_old, n_old = self._verify_cross_frame_static_pair(
                    pose_a_old,
                    global_poses[fb],
                    loc_a,
                    loc_b,
                    global_dyn[fa],
                    global_dyn[fb],
                    global_conf[fa],
                    global_conf[fb],
                    intr_b,
                    tau_motion=self.cfg.sim3.tau_motion,
                    dino_sampler_a=dino_a_fn,
                    dino_sampler_b=dino_b_fn,
                )
                if n_old < min_old_covis:
                    if self.cfg.gcr.reject_low_covis_pairs:
                        pa = self.adapter.get_frame_dino_prototype(fa)
                        pb = self.adapter.get_frame_dino_prototype(fb)
                        if pa is not None and pb is not None:
                            if float(np.clip(np.dot(pa, pb), -1.0, 1.0)) < float(self.cfg.gcr.pair_covis_cos_thresh):
                                return True
                        elif abs(fb - fa) > 25:
                            return True
                    return False
                z_new, cos_new, n_new = self._verify_cross_frame_static_pair(
                    pose_a_new,
                    pose_b_new,
                    loc_a * scale_a,
                    loc_b * scale_b,
                    global_dyn[fa],
                    global_dyn[fb],
                    global_conf[fa],
                    global_conf[fb],
                    intr_b,
                    tau_motion=self.cfg.sim3.tau_motion,
                    dino_sampler_a=dino_a_fn,
                    dino_sampler_b=dino_b_fn,
                )
                if n_new < max(8, int(0.15 * n_old)):
                    return True
                if n_new >= 16 and np.isfinite(z_new) and np.isfinite(z_old):
                    if z_new > max(0.20, z_old * 1.35 + 0.04):
                        return True
                if cos_old is not None and cos_new is not None:
                    if cos_new < cos_old - 0.08 and cos_new < 0.72:
                        return True
                return False

            if c_end > t_start and 0 <= write_start < committed_end and np.isfinite(global_poses[write_start]).all():
                # Pin the exact seam frame (last frame of immutable Basin B_{m-1}) for exact C0 continuity
                accepted_frames.append(write_start)
                accepted_targets.append(global_poses[write_start].astype(np.float64).copy())
                accepted_scales.append(1.0)

            for r_i, f in enumerate(recon_frames):
                if f < write_start or f >= committed_end:
                    continue
                if c_end > t_start and f <= write_start:
                    continue
                if not (np.isfinite(target_poses_all[r_i]).all() and np.isfinite(global_poses[f]).all()):
                    continue
                if c_end <= t_start and r_i == 0 and (t_start > 0 or not self.cfg.gcr.multi_keyframe_gauge):
                    accepted_frames.append(f)
                    accepted_targets.append(target_poses_all[r_i])
                    accepted_scales.append(1.0)
                    accepted_r_pos[f] = r_i
                    continue

                s_f, static_ratio, rel_res = self._verify_pose_gcr_keyframe(
                    target_local_all[r_i],
                    _scaled_local(f),
                    global_dyn[f],
                    recon_conf[r_i],
                    global_conf[f],
                    tau_motion=self.cfg.sim3.tau_motion,
                )
                if s_f is None:
                    if r_i == 0:
                        accepted_frames.append(f)
                        accepted_targets.append(target_poses_all[r_i])
                        accepted_scales.append(1.0)
                        accepted_r_pos[f] = r_i
                    continue
                scale_log_diff = abs(float(np.log(max(s_f, 1e-6))))
                if rel_res > max_res or scale_log_diff > max_log_s:
                    if r_i == 0:
                        accepted_frames.append(f)
                        accepted_targets.append(target_poses_all[r_i])
                        accepted_scales.append(1.0)
                        accepted_r_pos[f] = r_i
                    continue
                s_eff = 1.0 if (low_parallax or static_ratio < 0.12) else float(s_f)

                # Independent cross-frame static pose verification against previous accepted keyframe
                if accepted_frames:
                    f_prev = accepted_frames[-1]
                    p_prev_tgt = accepted_targets[-1]
                    s_prev = accepted_scales[-1]
                    if self.cfg.gcr.multi_keyframe_gauge:
                        rej = _pair_rejected(
                            f_prev,
                            global_poses[f_prev],
                            p_prev_tgt,
                            s_prev,
                            f,
                            target_poses_all[r_i],
                            s_eff,
                            min_old_covis=24,
                        )
                        # Prevent cascade rejection when an intermediate frame was skipped during rapid pan
                        if rej and r_i > 0 and (r_i - accepted_r_pos[f_prev]) > 1:
                            f_imm = recon_frames[r_i - 1]
                            if f_imm < committed_end and np.isfinite(target_poses_all[r_i - 1]).all():
                                rej = _pair_rejected(
                                    f_imm,
                                    global_poses[f_imm],
                                    target_poses_all[r_i - 1],
                                    1.0,
                                    f,
                                    target_poses_all[r_i],
                                    s_eff,
                                    min_old_covis=24,
                                )
                        if rej:
                            continue
                    else:
                        if _pair_rejected(
                            f_prev,
                            global_poses[f_prev],
                            p_prev_tgt,
                            s_prev,
                            f,
                            target_poses_all[r_i],
                            s_eff,
                            min_old_covis=32,
                        ):
                            continue

                accepted_frames.append(f)
                accepted_targets.append(target_poses_all[r_i])
                accepted_scales.append(s_eff)
                accepted_r_pos[f] = r_i

            n_eligible_kfs = sum(1 for f in recon_frames if write_start <= f < committed_end)
            min_accept = max(2, int(0.40 * max(n_eligible_kfs, 1)))
            if len(accepted_frames) < min_accept:
                return {"applied": 0.0, "accepted_kfs": float(len(accepted_frames))}

            if is_multi_basin and self.cfg.gcr.basin_preserve_arc_scale and len(accepted_frames) >= 2:
                # Arc-Length-Preserving Similarity Re-Gauge for open multi-basin GCR:
                # preserves 100% of bidirectional GCR's rotation & 3D directional geometry while
                # eliminating wide-baseline monocular scale foreshortening relative to dense 1-frame chunks.
                l_old = sum(
                    float(
                        np.linalg.norm(
                            global_poses[accepted_frames[j + 1], :3, 3].astype(np.float64)
                            - global_poses[accepted_frames[j], :3, 3].astype(np.float64)
                        )
                    )
                    for j in range(len(accepted_frames) - 1)
                )
                l_new = sum(
                    float(
                        np.linalg.norm(
                            accepted_targets[j + 1][:3, 3].astype(np.float64)
                            - accepted_targets[j][:3, 3].astype(np.float64)
                        )
                    )
                    for j in range(len(accepted_frames) - 1)
                )
                if l_old > 1e-4 and l_new > 1e-4:
                    raw_arc_ratio = l_old / l_new
                    if abs(float(np.log(max(raw_arc_ratio, 1e-6)))) > 0.20:
                        return {
                            "applied": 0.0,
                            "accepted_kfs": float(len(accepted_frames)),
                            "rejected_rpe_guard": 1.0,
                            "raw_arc_ratio": float(raw_arc_ratio),
                        }
                    s_arc = float(np.clip(raw_arc_ratio, 0.85, 1.18))
                    p_seam = accepted_targets[0][:3, 3].astype(np.float64).copy()
                    for j in range(len(accepted_targets)):
                        t_adj = accepted_targets[j].astype(np.float64).copy()
                        t_adj[:3, 3] = p_seam + s_arc * (t_adj[:3, 3] - p_seam)
                        accepted_targets[j] = t_adj
                        accepted_scales[j] = 1.0
                    recon_world = (p_seam[None, None, None, :] + s_arc * (recon_world.astype(np.float64) - p_seam[None, None, None, :])).astype(np.float32)

            run_rpe_guard = self.cfg.gcr.verify_local_rpe_guard or (
                is_multi_basin and float(self.cfg.gcr.basin_max_med_rot_jump_deg) > 0.0
            )
            if run_rpe_guard and len(accepted_frames) >= 3:
                # Post-GCR Local Relative-Pose (RPE) Writeback Guard: reject proposals that bend/distort
                # inter-keyframe steps relative to clean streaming odometry.
                rot_jumps: List[float] = []
                step_log_errs: List[float] = []
                raw_step_log_errs: List[float] = []
                for idx_j in range(len(accepted_frames) - 1):
                    fa_g = accepted_frames[idx_j]
                    fb_g = accepted_frames[idx_j + 1]
                    po_a = global_poses[fa_g].astype(np.float64)
                    po_b = global_poses[fb_g].astype(np.float64)
                    pn_a = accepted_targets[idx_j].astype(np.float64)
                    pn_b = accepted_targets[idx_j + 1].astype(np.float64)
                    r_old_rel = _orth_rot(po_a[:3, :3]).T @ _orth_rot(po_b[:3, :3])
                    r_new_rel = _orth_rot(pn_a[:3, :3]).T @ _orth_rot(pn_b[:3, :3])
                    r_diff = r_old_rel.T @ r_new_rel
                    tr = float(np.clip((np.trace(r_diff) - 1.0) * 0.5, -1.0, 1.0))
                    rot_jumps.append(float(np.degrees(np.arccos(tr))))

                    d_old = float(np.linalg.norm(po_b[:3, 3] - po_a[:3, 3]))
                    d_new = float(np.linalg.norm(pn_b[:3, 3] - pn_a[:3, 3]))
                    s_mid = 0.5 * (float(accepted_scales[idx_j]) + float(accepted_scales[idx_j + 1]))
                    if d_old > 0.05:
                        step_log_errs.append(abs(float(np.log((d_new + 0.05) / (d_old * s_mid + 0.05)))))
                        raw_step_log_errs.append(abs(float(np.log((d_new + 0.05) / (d_old + 0.05)))))
                med_rot = float(np.median(rot_jumps)) if rot_jumps else 0.0
                max_rot = float(np.max(rot_jumps)) if rot_jumps else 0.0
                med_step_err = float(np.median(step_log_errs)) if step_log_errs else 0.0
                max_step_err = float(np.max(step_log_errs)) if step_log_errs else 0.0
                med_raw_step_err = float(np.median(raw_step_log_errs)) if raw_step_log_errs else 0.0
                max_raw_step_lim = float(self.cfg.gcr.basin_max_med_step_log_err)
                failed_guard = (
                    (med_rot > 8.0 or max_rot > 18.0 or med_step_err > 0.30 or max_step_err > 0.65)
                    if self.cfg.gcr.verify_local_rpe_guard
                    else (
                        med_rot > float(self.cfg.gcr.basin_max_med_rot_jump_deg)
                        or med_step_err > 0.25
                        or (max_raw_step_lim > 0.0 and med_raw_step_err > max_raw_step_lim)
                    )
                )
                if failed_guard:
                    return {
                        "applied": 0.0,
                        "accepted_kfs": float(len(accepted_frames)),
                        "rejected_rpe_guard": 1.0,
                        "med_rot_jump_deg": med_rot,
                        "max_rot_jump_deg": max_rot,
                        "med_step_log_err": med_step_err,
                        "med_raw_step_log_err": med_raw_step_err,
                    }

            old_last_pos = global_poses[committed_end - 1, :3, 3].astype(np.float64).copy()
            shifted_kfs = [f - write_start for f in accepted_frames]
            new_poses, scales_per_frame, deltas_per_frame = warp_trajectory_to_keyframe_poses(
                global_poses[write_start:committed_end],
                shifted_kfs,
                np.stack(accepted_targets, axis=0),
                accepted_scales,
            )
            dt_last = deltas_per_frame[-1]
            s_tail = float(np.median(scales_per_frame[-min(12, len(scales_per_frame)) :]))
            t_tail = new_poses[-1, :3, 3].astype(np.float64) - s_tail * (dt_last.rotation @ old_last_pos)
            tail_delta = Sim3Transform(scale=s_tail, rotation=dt_last.rotation.copy(), translation=t_tail)
            global_poses[write_start:committed_end] = new_poses.astype(np.float32)
            for local_t in range(committed_end - write_start):
                t = write_start + local_t
                dt = deltas_per_frame[local_t]
                s_val = float(scales_per_frame[local_t])
                if frame_scales is not None:
                    frame_scales[t] *= s_val
                else:
                    global_local_pts[t] = (global_local_pts[t] * s_val).astype(np.float32)
                if self.cfg.gcr.update_tracks_3d:
                    if out_3d is not None:
                        pts_t = out_3d[:, t]
                        fin = np.isfinite(pts_t).all(axis=-1)
                        if np.any(fin):
                            out_3d[fin, t] = dt.apply_points(pts_t[fin]).astype(np.float32)
                    if ref_3d is not None:
                        rpts_t = ref_3d[:, t]
                        rfin = np.isfinite(rpts_t).all(axis=-1)
                        if np.any(rfin):
                            ref_3d[rfin, t] = dt.apply_points(rpts_t[rfin]).astype(np.float32)
                    if origin_3d is not None:
                        opts_t = origin_3d[:, t]
                        ofin = np.isfinite(opts_t).all(axis=-1)
                        if np.any(ofin):
                            origin_3d[ofin, t] = dt.apply_points(opts_t[ofin]).astype(np.float32)
        else:
            # Gauge-anchor bidirectional reconstruction to Frame 0 / earliest reconsolidated frame
            f0 = recon_frames[0]
            sim3_gauge, _ = self.stitcher.align_chunk(
                chunk_world_pts=recon_world[0:1],
                global_world_pts=global_world_pts[f0 : f0 + 1],
                chunk_geo_conf=recon_conf[0:1],
                global_geo_conf=global_conf[f0 : f0 + 1],
                chunk_dyn_mask=global_dyn[f0 : f0 + 1],
                global_dyn_mask=global_dyn[f0 : f0 + 1],
            )
            recon_world = sim3_gauge.apply_points(recon_world).astype(np.float32)

            accepted_frames = []
            accepted_deltas: List[Sim3Transform] = []
            accepted_r_pos = {}

            for r_i, f in enumerate(recon_frames):
                if f < t_start or f >= committed_end:
                    continue
                if r_i == 0:
                    accepted_frames.append(f)
                    accepted_deltas.append(Sim3Transform.identity())
                    accepted_r_pos[f] = r_i
                    continue

                delta_f, f_stats = self.stitcher.align_chunk(
                    chunk_world_pts=global_world_pts[f : f + 1],
                    global_world_pts=recon_world[r_i : r_i + 1],
                    chunk_geo_conf=global_conf[f : f + 1],
                    global_geo_conf=recon_conf[r_i : r_i + 1],
                    chunk_dyn_mask=global_dyn[f : f + 1],
                    global_dyn_mask=global_dyn[f : f + 1],
                )
                scale_log_diff = abs(float(np.log(max(float(delta_f.scale), 1e-6))))
                if (
                    f_stats.get("static_ratio", 0.0) >= 0.10
                    and f_stats.get("median_residual", 1.0) <= float(self.cfg.gcr.max_residual)
                    and scale_log_diff <= float(self.cfg.gcr.max_scale_log_diff)
                ):
                    accepted_frames.append(f)
                    accepted_deltas.append(delta_f)
                    accepted_r_pos[f] = r_i

            if len(accepted_frames) < 2:
                return {"applied": 0.0, "accepted_kfs": float(len(accepted_frames))}

            deltas_per_frame = interpolate_sim3_keyframes(
                committed_end - t_start,
                [f - t_start for f in accepted_frames],
                accepted_deltas,
            )
            tail_delta = deltas_per_frame[-1]
            for local_t in range(committed_end - t_start):
                t = t_start + local_t
                dt = deltas_per_frame[local_t]
                global_poses[t] = dt.apply_camera_poses(global_poses[t]).astype(np.float32)
                if frame_scales is not None:
                    frame_scales[t] *= float(dt.scale)
                else:
                    global_local_pts[t] = (global_local_pts[t] * float(dt.scale)).astype(np.float32)
                if self.cfg.gcr.update_tracks_3d:
                    if out_3d is not None:
                        pts_t = out_3d[:, t]
                        fin = np.isfinite(pts_t).all(axis=-1)
                        if np.any(fin):
                            out_3d[fin, t] = dt.apply_points(pts_t[fin]).astype(np.float32)
                    if ref_3d is not None:
                        rpts_t = ref_3d[:, t]
                        rfin = np.isfinite(rpts_t).all(axis=-1)
                        if np.any(rfin):
                            ref_3d[rfin, t] = dt.apply_points(rpts_t[rfin]).astype(np.float32)
                    if origin_3d is not None:
                        opts_t = origin_3d[:, t]
                        ofin = np.isfinite(opts_t).all(axis=-1)
                        if np.any(ofin):
                            origin_3d[ofin, t] = dt.apply_points(opts_t[ofin]).astype(np.float32)

        # Rewrite internal working geometry memory (true GCR state reconsolidation)
        ov_keep = max(
            int(self.cfg.window.overlap),
            int(self.cfg.gcr.basin_overlap_frames) if self.cfg.gcr.enable_hierarchical_basins else 0,
        )
        ov_start = max(t_start, committed_end - ov_keep)
        active_world = (
            set(chunk_keyframes.values())
            | set(self.anchor_mgr.static_anchors)
            | set(range(ov_start, committed_end))
        )
        hp, wp = height // 16, width // 16
        bank_hidden = recon_geo.get("bank_hidden")

        for f, r_i in accepted_r_pos.items():
            global_world_pts[f] = recon_world[r_i].astype(np.float32)
            global_conf[f] = recon_conf[r_i].astype(np.float32)
            if use_static_bank and bank_hidden is not None:
                dyn_p = F.avg_pool2d(
                    torch.as_tensor(global_dyn[f])[None, None].float(), 16, stride=16
                )[0, 0]
                conf_p = F.avg_pool2d(
                    torch.as_tensor(global_conf[f])[None, None].float(), 16, stride=16
                )[0, 0]
                self.static_bank.store_frame(f, bank_hidden[r_i], dyn_p, conf_p, (hp, wp))

        for t in active_world:
            if write_start <= t < committed_end and t not in accepted_r_pos:
                global_world_pts[t] = deltas_per_frame[t - write_start].apply_points(global_world_pts[t]).astype(np.float32)

        for sa in list(self.anchor_mgr.static_anchors):
            if write_start <= sa < committed_end:
                self.anchor_mgr.static_poses[sa] = global_poses[sa].astype(np.float64)
                samp = _sample_static_world_points(global_world_pts[sa], global_dyn[sa], global_conf[sa])
                if samp is not None:
                    self.anchor_mgr.static_world_samples[sa] = samp

        return {
            "applied": 1.0,
            "accepted_kfs": float(len(accepted_frames)),
            "start_frame": float(write_start),
            "deltas": deltas_per_frame,
            "tail_delta": tail_delta,
        }

    @staticmethod
    def compute_odom_edge_features(
        align_stats: Dict[str, float],
        rel_seq: Sim3Transform,
        local_pts_ref: np.ndarray,
        dyn_ref: np.ndarray,
        conf_ref: np.ndarray,
        dino_tok_a: Optional[torch.Tensor] = None,
        dino_tok_b: Optional[torch.Tensor] = None,
        tau_motion: float = 0.35,
    ) -> np.ndarray:
        """Extract 11 Sim(3)-invariant dimensionless features for a sequential odometry edge."""
        static_ratio = float(align_stats.get("static_ratio", 1.0))
        rel_res = float(align_stats.get("rel_median_residual", align_stats.get("median_residual", 0.0)))
        num_inliers = float(align_stats.get("num_inliers", 0.0))

        tr_r = float(np.clip((np.trace(rel_seq.rotation) - 1.0) * 0.5, -1.0, 1.0))
        rot_rad = float(np.arccos(tr_r))
        abs_log_s = abs(float(np.log(max(float(rel_seq.scale), 1e-6))))

        z_arr = np.asarray(local_pts_ref[..., 2], dtype=np.float64).reshape(-1)
        z_fin = z_arr[np.isfinite(z_arr) & (z_arr > 0.1)]
        if len(z_fin) >= 16:
            q25, q50, q75 = np.percentile(z_fin, [25.0, 50.0, 75.0])
            med_z = max(float(q50), 0.25)
            depth_iqr = float((q75 - q25) / med_z)
        else:
            med_z = 1.0
            depth_iqr = 0.0
        trans_over_depth = float(np.linalg.norm(rel_seq.translation)) / med_z

        overlap_cos = 0.5
        overlap_lowe = 0.05
        if dino_tok_a is not None and dino_tok_b is not None and dino_tok_a.shape == dino_tok_b.shape:
            fa_n = F.normalize(dino_tok_a.float(), dim=-1)
            fb_n = F.normalize(dino_tok_b.float(), dim=-1)
            sim_mat = fa_n @ fb_n.T  # [N, N]
            top2_vals = torch.topk(sim_mat, k=min(2, sim_mat.shape[1]), dim=1).values
            overlap_cos = float(top2_vals[:, 0].mean().item())
            if top2_vals.shape[1] >= 2:
                overlap_lowe = float((top2_vals[:, 0] - top2_vals[:, 1]).clamp(min=0.0).mean().item())

        mean_dyn = float(np.mean(np.asarray(dyn_ref, dtype=np.float64) > float(tau_motion)))
        mean_conf = float(np.mean(np.asarray(conf_ref, dtype=np.float64)))

        vec = np.array(
            [
                static_ratio,
                rel_res,
                min(1.0, num_inliers / 50000.0),
                rot_rad / np.pi,
                min(5.0, trans_over_depth),
                min(2.0, abs_log_s),
                overlap_cos,
                overlap_lowe,
                min(5.0, depth_iqr),
                mean_dyn,
                mean_conf,
            ],
            dtype=np.float32,
        )
        return np.nan_to_num(vec, nan=0.0, posinf=5.0, neginf=-5.0)

    @staticmethod
    def compute_loop_patch_geo_features(
        loop_poses_scaled: np.ndarray,
        loop_local_scaled: np.ndarray,
        loop_conf: np.ndarray,
        fa: Sequence[int],
        fb: Sequence[int],
        global_dyn: np.ndarray,
        get_dino_tokens_fn,
        sim3_a: Sim3Transform,
        sim3_b: Sim3Transform,
        stats_a: Dict[str, float],
        stats_b: Dict[str, float],
        proto_max_cos: float,
        proto_mean_cos: float,
        image_hw: Tuple[int, int],
        odom_heading_deg: float,
        chunk_gap: int,
        rel_path_shift: float,
        corr_rot_deg: float,
        tau_motion: float = 0.35,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Extract Sim(3)-invariant [8, 12, 16] spatial DINOv3 patch-reprojection map & [24] global features."""
        h, w = int(image_hw[0]), int(image_hw[1])
        hp, wp = max(1, h // 16), max(1, w // 16)
        n_patches = hp * wp
        img_diag = max(float(np.hypot(h, w)), 1.0)
        n_a, n_b = len(fa), len(fb)
        pick_a = sorted({0, n_a // 2, n_a - 1})
        pick_b = sorted({0, n_b // 2, n_b - 1})

        u_c = (np.arange(wp, dtype=np.float64) + 0.5) * 16.0
        v_c = (np.arange(hp, dtype=np.float64) + 0.5) * 16.0
        uu_p, vv_p = np.meshgrid(u_c, v_c)
        uu_flat = uu_p.reshape(-1)
        vv_flat = vv_p.reshape(-1)
        ux_i = np.clip(np.round(uu_flat).astype(np.int64), 0, w - 1)
        vy_i = np.clip(np.round(vv_flat).astype(np.int64), 0, h - 1)

        row_idx = torch.arange(n_patches) // wp
        col_idx = torch.arange(n_patches) % wp

        best_rank = -1e9
        best_map: Optional[torch.Tensor] = None
        best_metrics: Dict[str, float] = {
            "reproj_cos_med": 0.0,
            "reproj_cos_p75": 0.0,
            "reproj_cos_p25": 0.0,
            "mnn_frac_frustum": 0.0,
            "mnn_geo_inlier_frac": 0.0,
            "lowe_margin_med": 0.0,
            "lowe_margin_p75": 0.0,
            "spatial_spread": 0.0,
            "covis_frac": 0.0,
            "rel_z_err_med": 1.0,
            "parallax_med": 0.0,
            "n_covis": 0.0,
        }
        pass_pairs = 0
        total_pairs = 0

        for ia in pick_a:
            fa_g = int(fa[ia])
            tok_a = get_dino_tokens_fn(fa_g)
            pose_a = np.asarray(loop_poses_scaled[ia], dtype=np.float64)
            loc_a = np.asarray(loop_local_scaled[ia], dtype=np.float64)
            pts_a = loc_a[vy_i, ux_i]  # [N, 3]
            da = np.asarray(global_dyn[fa_g], dtype=np.float64)[vy_i, ux_i]
            ca = np.asarray(loop_conf[ia], dtype=np.float64)[vy_i, ux_i]
            # World viewing rays per patch in camera a (unit vector from cam_a to point)
            rays_a_loc = pts_a / np.maximum(np.linalg.norm(pts_a, axis=1, keepdims=True), 1e-6)
            rays_a_w = rays_a_loc @ pose_a[:3, :3].T

            f_a_norm: Optional[torch.Tensor] = None
            if tok_a is not None and tok_a.shape[0] == n_patches:
                f_a_norm = F.normalize(tok_a.detach().float().cpu(), dim=-1, eps=1e-8)

            for ib in pick_b:
                total_pairs += 1
                fb_g = int(fb[ib])
                jb = n_a + ib
                pose_b = np.asarray(loop_poses_scaled[jb], dtype=np.float64)
                loc_b = np.asarray(loop_local_scaled[jb], dtype=np.float64)
                fx, fy, cx, cy = AsymStreamPi4Pipeline._estimate_pinhole_from_local_pts(loc_b)

                valid_a = np.isfinite(pts_a).all(axis=1) & (pts_a[:, 2] > 0.1) & (da < tau_motion) & (ca > 0.15)
                if int(valid_a.sum()) < 16:
                    continue

                t_ba = np.linalg.inv(pose_b) @ pose_a
                pts_in_b = (pts_a @ t_ba[:3, :3].T) + t_ba[:3, 3]
                z_in_b = pts_in_b[:, 2]
                in_front = valid_a & np.isfinite(pts_in_b).all(axis=1) & (z_in_b > 0.1)
                u_b = fx * (pts_in_b[:, 0] / np.maximum(z_in_b, 1e-6)) + cx
                v_b = fy * (pts_in_b[:, 1] / np.maximum(z_in_b, 1e-6)) + cy
                in_frustum = in_front & (u_b >= 1.0) & (u_b <= w - 2.0) & (v_b >= 1.0) & (v_b <= h - 2.0)
                n_frust = int(in_frustum.sum())
                if n_frust < 16:
                    continue

                ux_p = np.clip(np.round(u_b).astype(np.int64), 0, w - 1)
                vy_p = np.clip(np.round(v_b).astype(np.int64), 0, h - 1)
                z_obs_b = loc_b[vy_p, ux_p, 2]
                db = np.asarray(global_dyn[fb_g], dtype=np.float64)[vy_p, ux_p]
                cb = np.asarray(loop_conf[jb], dtype=np.float64)[vy_p, ux_p]
                ok_b = in_frustum & np.isfinite(z_obs_b) & (z_obs_b > 0.1) & (db < tau_motion) & (cb > 0.15)
                n_covis = int(ok_b.sum())
                if n_covis < 12:
                    continue

                rel_z_err = np.zeros(n_patches, dtype=np.float64)
                rel_z_err[ok_b] = np.abs(z_in_b[ok_b] - z_obs_b[ok_b]) / np.maximum(z_obs_b[ok_b], 0.25)
                z_cons = np.where(ok_b, np.exp(-rel_z_err / 0.15), 0.0)
                med_z_err = float(np.median(rel_z_err[ok_b]))
                geo_good = ok_b & (rel_z_err <= 0.18)

                # Viewing parallax (1 - cos between cam rays in world frame)
                pts_in_b_n = pts_in_b / np.maximum(np.linalg.norm(pts_in_b, axis=1, keepdims=True), 1e-6)
                rays_b_w = pts_in_b_n @ pose_b[:3, :3].T
                ray_dots = np.clip(np.sum(rays_a_w * rays_b_w, axis=1), -1.0, 1.0)
                parallax = np.where(ok_b, 1.0 - np.abs(ray_dots), 0.0)

                tok_b = get_dino_tokens_fn(fb_g)
                cos_reproj = np.zeros(n_patches, dtype=np.float32)
                lowe_margin = np.zeros(n_patches, dtype=np.float32)
                is_mnn = np.zeros(n_patches, dtype=np.float32)
                mnn_geo_score = np.zeros(n_patches, dtype=np.float32)
                mnn_geo_mask = np.zeros(n_patches, dtype=bool)

                if f_a_norm is not None and tok_b is not None and tok_b.shape[0] == n_patches:
                    f_b_norm = F.normalize(tok_b.detach().float().cpu(), dim=-1, eps=1e-8)
                    fmap_b = f_b_norm.transpose(0, 1).reshape(1, -1, hp, wp)
                    gx = torch.from_numpy(((u_b + 0.5) * (2.0 / w) - 1.0).astype(np.float32))
                    gy = torch.from_numpy(((v_b + 0.5) * (2.0 / h) - 1.0).astype(np.float32))
                    grid = torch.stack((gx, gy), dim=-1).view(1, 1, -1, 2).clamp(-1.0, 1.0)
                    sampled_b = F.grid_sample(fmap_b, grid, mode="bilinear", padding_mode="border", align_corners=False)
                    f_b_samp = F.normalize(sampled_b[0, :, 0, :].transpose(0, 1), dim=-1, eps=1e-8)
                    cos_reproj = (f_a_norm * f_b_samp).sum(dim=-1).numpy().astype(np.float32)

                    sim_mat = f_a_norm @ f_b_norm.T  # [N, N]
                    best_b = sim_mat.argmax(dim=1)
                    best_a = sim_mat.argmax(dim=0)
                    ar = torch.arange(n_patches)
                    mnn_t = best_a[best_b] == ar
                    is_mnn = mnn_t.numpy().astype(np.float32)

                    top1_sim = sim_mat[ar, best_b]
                    r1 = (best_b // wp).unsqueeze(1)
                    c1 = (best_b % wp).unsqueeze(1)
                    adj_mask = ((row_idx.unsqueeze(0) - r1).abs() <= 1) & ((col_idx.unsqueeze(0) - c1).abs() <= 1)
                    sim_excl = sim_mat.masked_fill(adj_mask, -1e4)
                    top2_sim = sim_excl.max(dim=1).values
                    lowe_margin = (top1_sim - top2_sim).clamp(min=0.0).numpy().astype(np.float32)

                    u_mnn = ((best_b % wp).numpy().astype(np.float64) + 0.5) * 16.0
                    v_mnn = ((best_b // wp).numpy().astype(np.float64) + 0.5) * 16.0
                    mnn_pix_err = np.hypot(u_b - u_mnn, v_b - v_mnn) / img_diag
                    mnn_geo_score = np.where(ok_b, np.exp(-mnn_pix_err / 0.08), 0.0).astype(np.float32)
                    mnn_geo_mask = ok_b & (mnn_t.numpy()) & (rel_z_err <= 0.18) & (mnn_pix_err <= 0.10)

                stat_conf = np.where(
                    ok_b, np.clip((1.0 - da) * ca * (1.0 - db) * cb, 0.0, 1.0), 0.0
                ).astype(np.float32)

                cos_ok = cos_reproj[ok_b]
                reproj_med = float(np.median(cos_ok))
                reproj_p75 = float(np.percentile(cos_ok, 75.0))
                reproj_p25 = float(np.percentile(cos_ok, 25.0))
                lowe_ok = lowe_margin[ok_b]
                lowe_med = float(np.median(lowe_ok))
                lowe_p75 = float(np.percentile(lowe_ok, 75.0))
                mnn_frust_frac = float((is_mnn[ok_b] > 0.5).mean())
                mnn_geo_frac = float(mnn_geo_mask.sum() / max(1, n_frust))
                covis_frac = float(n_covis / float(max(n_patches, 1)))

                inlier_mask = geo_good & (cos_reproj >= 0.30)
                if int(inlier_mask.sum()) >= 4:
                    u_in = uu_flat[inlier_mask] / float(w)
                    v_in = vv_flat[inlier_mask] / float(h)
                    spatial_spread = float(np.hypot(np.std(u_in), np.std(v_in)))
                else:
                    spatial_spread = 0.0

                if med_z_err <= 0.18 and n_covis >= 24 and reproj_med >= 0.35:
                    pass_pairs += 1

                rank_score = reproj_med * min(1.0, covis_frac / 0.20) + 0.5 * mnn_geo_frac + 0.15 * float(np.median(z_cons[ok_b]))
                if rank_score > best_rank:
                    best_rank = rank_score
                    sp_ch = np.stack(
                        (
                            np.where(ok_b, cos_reproj, 0.0).astype(np.float32),
                            z_cons.astype(np.float32),
                            lowe_margin.astype(np.float32),
                            np.where(ok_b, is_mnn, 0.0).astype(np.float32),
                            mnn_geo_score.astype(np.float32),
                            parallax.astype(np.float32),
                            stat_conf,
                            ok_b.astype(np.float32),
                        ),
                        axis=0,
                    ).reshape(LOOP_SPATIAL_CHANNELS, hp, wp)
                    best_map = F.adaptive_avg_pool2d(torch.from_numpy(sp_ch)[None], LOOP_SPATIAL_HW)[0]
                    best_metrics = {
                        "reproj_cos_med": reproj_med,
                        "reproj_cos_p75": reproj_p75,
                        "reproj_cos_p25": reproj_p25,
                        "mnn_frac_frustum": mnn_frust_frac,
                        "mnn_geo_inlier_frac": mnn_geo_frac,
                        "lowe_margin_med": lowe_med,
                        "lowe_margin_p75": lowe_p75,
                        "spatial_spread": spatial_spread,
                        "covis_frac": covis_frac,
                        "rel_z_err_med": med_z_err,
                        "parallax_med": float(np.median(parallax[ok_b])),
                        "n_covis": float(n_covis),
                    }

        if best_map is None:
            spatial_grid = np.zeros((LOOP_SPATIAL_CHANNELS, LOOP_SPATIAL_HW[0], LOOP_SPATIAL_HW[1]), dtype=np.float32)
        else:
            spatial_grid = np.nan_to_num(best_map.numpy().astype(np.float32), nan=0.0, posinf=1.0, neginf=-1.0)

        scale_log_diff = abs(float(np.log(max(float(sim3_a.scale), 1e-6) / max(float(sim3_b.scale), 1e-6))))
        res_a = float(stats_a.get("rel_median_residual", stats_a.get("median_residual", 1.0)))
        res_b = float(stats_b.get("rel_median_residual", stats_b.get("median_residual", 1.0)))
        sr_a = float(stats_a.get("static_ratio", 0.0))
        sr_b = float(stats_b.get("static_ratio", 0.0))
        pair_pass_frac = float(pass_pairs / max(1, total_pairs))
        best_metrics["pair_pass_frac"] = pair_pass_frac

        global_vec = np.array(
            [
                float(proto_max_cos),
                float(proto_mean_cos),
                best_metrics["reproj_cos_med"],
                best_metrics["reproj_cos_p75"],
                best_metrics["reproj_cos_p25"],
                best_metrics["mnn_frac_frustum"],
                best_metrics["mnn_geo_inlier_frac"],
                best_metrics["lowe_margin_med"],
                best_metrics["lowe_margin_p75"],
                best_metrics["spatial_spread"],
                best_metrics["covis_frac"],
                pair_pass_frac,
                min(2.0, best_metrics["rel_z_err_med"]),
                best_metrics["parallax_med"],
                sr_a,
                sr_b,
                min(2.0, res_a),
                min(2.0, res_b),
                min(2.0, scale_log_diff),
                min(1.0, float(corr_rot_deg) / 180.0),
                min(2.0, float(rel_path_shift)),
                min(1.0, float(odom_heading_deg) / 180.0),
                float(np.log1p(max(0, int(chunk_gap))) / 6.0),
                float(best_metrics["n_covis"] / float(max(n_patches, 1))),
            ],
            dtype=np.float32,
        )
        global_vec = np.nan_to_num(global_vec, nan=0.0, posinf=2.0, neginf=-2.0)
        return spatial_grid, global_vec, best_metrics

    def _solve_pcm_and_pgo(
        self,
        chunk_sim3_init: List[Sim3Transform],
        seq_edges: List[Sim3Edge],
        raw_loops: List[Sim3Edge],
        chunk_centers: Optional[Sequence[np.ndarray]],
        min_req_loops: int = 1,
    ) -> Tuple[List[Sim3Transform], List[Sim3Edge], Dict[str, float], bool, str, Dict[str, float]]:
        """Run optional Cascaded Span-Weighted PCM + GNC-TLS PGO + Safety Verification."""
        pg_huber = (
            float(self.cfg.sim3.pose_graph_huber_delta)
            if self.cfg.sim3.enable_loop_subwindow_pgo
            else float(self.cfg.sim3.huber_delta)
        )
        pg_opt = Sim3PoseGraphOptimizer(
            max_iters=self.cfg.sim3.pose_graph_max_iters,
            huber_delta=pg_huber,
            normalize_translation=bool(self.cfg.sim3.pose_graph_normalize_trans),
            robust_kernel=str(self.cfg.sim3.pose_graph_robust_kernel),
            gnc_cbar=float(self.cfg.sim3.pose_graph_gnc_cbar),
            gnc_stages=int(self.cfg.sim3.pose_graph_gnc_stages),
        )

        def _pcm_filter(l_edges: Sequence[Sim3Edge], ref_nodes: Optional[Sequence[Sim3Transform]] = None):
            if not self.cfg.sim3.enable_pcm_loop_filter:
                kept_all = list(l_edges)
                return kept_all, {
                    "raw_loops": float(len(kept_all)),
                    "pcm_kept": float(len(kept_all)),
                    "max_clique": float(len(kept_all)),
                    "max_span_kept": float(max((abs(e.dst - e.src) for e in kept_all), default=0)),
                    "best_score": float(len(kept_all)),
                }
            return filter_pcm_consistent_loop_edges(
                chunk_sim3_init=chunk_sim3_init,
                loop_edges=l_edges,
                min_clique_size=int(self.cfg.sim3.pcm_min_clique_size),
                max_rot_deg=float(self.cfg.sim3.pcm_max_rot_deg),
                max_scale_log=float(self.cfg.sim3.pcm_max_scale_log),
                max_trans_ratio=float(self.cfg.sim3.pcm_max_trans_ratio),
                max_trans_floor=float(self.cfg.sim3.pcm_max_trans_floor),
                chunk_centers=chunk_centers,
                rot_drift_deg_per_100m=float(self.cfg.sim3.pcm_rot_drift_per_100m),
                scale_drift_per_100m=float(self.cfg.sim3.pcm_scale_drift_per_100m),
                scale_invariant_arc=bool(self.cfg.sim3.pcm_scale_invariant_arc),
                trans_floor_steps=float(self.cfg.sim3.pcm_trans_floor_steps),
                span_weighted=bool(self.cfg.sim3.pcm_span_weighted),
                span_weight_beta=float(self.cfg.sim3.pcm_span_weight_beta),
                reference_nodes=ref_nodes,
            )

        def _check_safe(nodes_cand: List[Sim3Transform]) -> Tuple[bool, str, Dict[str, float]]:
            if self.cfg.sim3.pgo_seq_distortion_guard:
                return check_pgo_solution_safety(
                    chunk_sim3_init,
                    nodes_cand,
                    max_seq_rot_deg=float(self.cfg.sim3.pgo_max_seq_rot_deg),
                    max_seq_log_scale=float(self.cfg.sim3.pgo_max_seq_log_scale),
                    use_length_scaled_caps=True,
                )
            rot_cap_leg = (
                max(float(self.cfg.sim3.loop_max_corr_rot_deg) * 1.25, 15.0)
                if self.cfg.sim3.loop_max_corr_rot_deg > 0.0
                else 9999.0
            )
            scale_cap_leg = 0.45 if self.cfg.sim3.loop_max_corr_rot_deg > 0.0 else 999.0
            return check_pgo_solution_safety(
                chunk_sim3_init,
                nodes_cand,
                max_seq_rot_deg=9999.0,
                max_seq_log_scale=999.0,
                use_length_scaled_caps=False,
                legacy_rot_cap_deg=rot_cap_leg,
                legacy_log_scale_cap=scale_cap_leg,
            )

        kept_1, pcm_stats_1 = _pcm_filter(raw_loops, ref_nodes=None)
        if len(kept_1) < max(1, int(min_req_loops)):
            return (
                list(chunk_sim3_init),
                kept_1,
                {"init_cost": 0.0, "final_cost": 0.0, "iters": 0.0, "gnc_inlier_loops": 0.0},
                False,
                "insufficient_pcm_loops",
                {"max_pgo_rot_deg": 0.0, "max_pgo_log_scale": 0.0, "max_seq_rot_deg": 0.0, "max_seq_log_scale": 0.0, **pcm_stats_1},
            )

        opt_nodes, pg_stats = pg_opt.optimize(chunk_sim3_init, seq_edges + kept_1)
        safe_1, reason_1, safe_stats_1 = _check_safe(opt_nodes)
        kept_final, pcm_stats_final = kept_1, pcm_stats_1

        if safe_1 and self.cfg.sim3.enable_cascaded_pcm_pgo and len(raw_loops) > len(kept_1):
            kept_2, pcm_stats_2 = _pcm_filter(raw_loops, ref_nodes=opt_nodes)
            better_stage2 = (
                len(kept_2) > len(kept_1)
                or float(pcm_stats_2.get("best_score", 0.0)) > float(pcm_stats_1.get("best_score", 0.0)) * 1.05
            )
            if len(kept_2) >= max(1, int(min_req_loops)) and better_stage2:
                opt_2, pg_stats_2 = pg_opt.optimize(opt_nodes, seq_edges + kept_2)
                safe_2, reason_2, safe_stats_2 = _check_safe(opt_2)
                if safe_2:
                    opt_nodes, pg_stats = opt_2, pg_stats_2
                    safe_1, reason_1, safe_stats_1 = safe_2, reason_2, safe_stats_2
                    kept_final, pcm_stats_final = kept_2, pcm_stats_2

        merged_stats = {**safe_stats_1, **pcm_stats_final}
        return opt_nodes, kept_final, pg_stats, safe_1, reason_1, merged_stats

    @torch.inference_mode()
    def _verify_loop_closure_subwindow(
        self,
        images_cpu: torch.Tensor,
        src_chunk: int,
        dst_chunk: int,
        src_frames: List[int],
        dst_frames: List[int],
        global_poses: np.ndarray,
        global_local_pts: np.ndarray,
        global_conf: np.ndarray,
        global_dyn: np.ndarray,
        chunk_sim3_init: List[Sim3Transform],
        frame_scales: Optional[np.ndarray] = None,
        shadow_corr_src: Optional[Sim3Transform] = None,
        shadow_corr_dst: Optional[Sim3Transform] = None,
        proto_max_cos: float = 0.0,
        proto_mean_cos: float = 0.0,
        odom_heading_deg: float = 0.0,
        is_wide_heading: bool = False,
        reject_stats: Optional[Dict[str, int]] = None,
    ) -> Optional[Sim3Edge]:
        """Run one O(1)-VRAM frozen-Pi4 pass on [src_frames + dst_frames] (<=64) to verify a Sim(3) loop edge."""
        half_k = max(4, min(28, int(self.cfg.sim3.loop_subwindow_half_frames)))
        if not src_frames or not dst_frames:
            return None

        def _pick_even(seq: List[int], cap: int) -> List[int]:
            if len(seq) <= cap:
                return list(seq)
            idx = np.linspace(0, len(seq) - 1, cap, dtype=np.int64)
            return [int(seq[int(i)]) for i in idx]

        fa = _pick_even(src_frames, half_k)
        fb = [f for f in _pick_even(dst_frames, half_k) if f not in set(fa)]
        if len(fa) < 3 or len(fb) < 3:
            return None

        loop_frames = fa + fb
        n_a = len(fa)
        imgs_l = images_cpu[loop_frames].unsqueeze(0).to(self.device)
        norm_l = self.adapter.normalize_images(imgs_l)
        loop_geo = self.adapter.run_geometry(
            norm_l,
            frame_indices=loop_frames,
            historical_local_mask=None,
            static_bank=None,
            return_bank_hidden=False,
        )
        loop_local = loop_geo["local_points"][0].cpu().numpy()
        loop_poses = loop_geo["camera_poses"][0].cpu().numpy()
        loop_mscale = float(loop_geo["metric_scale"][0].item())
        loop_conf = loop_geo["confidence"][0].cpu().numpy()
        loop_world = _world_points_from_local(loop_local, loop_poses, loop_mscale)
        loop_poses_scaled = loop_poses.copy()
        loop_poses_scaled[:, :3, 3] *= loop_mscale

        def _fresh_world(f_list: List[int]) -> np.ndarray:
            loc_arr = np.stack(
                [
                    global_local_pts[f] * (float(frame_scales[f]) if frame_scales is not None else 1.0)
                    for f in f_list
                ],
                axis=0,
            )
            return _world_points_from_local(loc_arr, global_poses[f_list], 1.0)

        ref_world_a = _fresh_world(fa)
        ref_world_b = _fresh_world(fb)

        sim3_a, stats_a = self.stitcher.align_chunk(
            chunk_world_pts=loop_world[:n_a],
            global_world_pts=ref_world_a,
            chunk_geo_conf=loop_conf[:n_a],
            global_geo_conf=global_conf[fa],
            chunk_dyn_mask=global_dyn[fa],
            global_dyn_mask=global_dyn[fa],
            chunk_poses=loop_poses_scaled[:n_a],
            global_poses=global_poses[fa],
        )
        sim3_b, stats_b = self.stitcher.align_chunk(
            chunk_world_pts=loop_world[n_a:],
            global_world_pts=ref_world_b,
            chunk_geo_conf=loop_conf[n_a:],
            global_geo_conf=global_conf[fb],
            chunk_dyn_mask=global_dyn[fb],
            global_dyn_mask=global_dyn[fb],
            chunk_poses=loop_poses_scaled[n_a:],
            global_poses=global_poses[fb],
        )

        base_max_log_s = float(self.cfg.sim3.loop_subwindow_max_scale_log_diff)
        max_log_s = base_max_log_s
        if self.cfg.sim3.loop_enable_patch_reproj_verify and self.cfg.sim3.loop_adaptive_scale_per_10chunks > 0.0:
            span_c_s = abs(int(dst_chunk) - int(src_chunk))
            max_log_s = min(
                float(self.cfg.sim3.loop_adaptive_scale_cap),
                base_max_log_s + float(self.cfg.sim3.loop_adaptive_scale_per_10chunks) * (float(span_c_s) / 10.0),
            )
        scale_log_diff = abs(
            float(np.log(max(float(sim3_a.scale), 1e-6) / max(float(sim3_b.scale), 1e-6)))
        )
        if self.cfg.sim3.loop_use_relative_residual:
            res_a = float(stats_a.get("rel_median_residual", stats_a.get("median_residual", 1.0)))
            res_b = float(stats_b.get("rel_median_residual", stats_b.get("median_residual", 1.0)))
            res_thresh = float(self.cfg.sim3.loop_subwindow_max_rel_residual)
        else:
            res_a = float(stats_a.get("median_residual", 1.0))
            res_b = float(stats_b.get("median_residual", 1.0))
            res_thresh = float(self.cfg.sim3.loop_subwindow_max_residual)

        if (
            stats_a.get("static_ratio", 0.0) < 0.20
            or stats_b.get("static_ratio", 0.0) < 0.20
            or res_a > res_thresh
            or res_b > res_thresh
            or scale_log_diff > max_log_s
        ):
            return None

        # Cross-half 3D frustum co-visibility anti-aliasing check inside frozen Pi4 loop subwindow
        min_cross_covis = int(self.cfg.sim3.loop_subwindow_min_cross_covis)
        if self.cfg.sim3.loop_use_relative_residual and min_cross_covis > 0:
            loop_local_scaled = (loop_local * loop_mscale).astype(np.float32)
            pick_a = sorted({0, n_a // 2, n_a - 1})
            n_b = len(fb)
            pick_b = sorted({0, n_b // 2, n_b - 1})
            best_cross_ok = False
            for ia in pick_a:
                fa_g = fa[ia]
                for ib in pick_b:
                    fb_g = fb[ib]
                    jb = n_a + ib
                    intr_b = self._estimate_pinhole_from_local_pts(loop_local_scaled[jb])
                    z_err, _, n_cov = self._verify_cross_frame_static_pair(
                        loop_poses_scaled[ia],
                        loop_poses_scaled[jb],
                        loop_local_scaled[ia],
                        loop_local_scaled[jb],
                        global_dyn[fa_g],
                        global_dyn[fb_g],
                        loop_conf[ia],
                        loop_conf[jb],
                        intr_b,
                        tau_motion=self.cfg.sim3.tau_motion,
                    )
                    max_z_thr = float(self.cfg.sim3.loop_subwindow_max_cross_z_err)
                    z_ok = (max_z_thr <= 0.0) or (np.isfinite(z_err) and z_err <= max_z_thr)
                    if n_cov >= min_cross_covis and z_ok:
                        best_cross_ok = True
                        break
                if best_cross_ok:
                    break
            if not best_cross_ok:
                return None

        # Exact relative Sim(3) loop constraint: T_dst_target = (S_a o S_b^{-1}) o T_dst_cur
        corr_dst = sim3_a.compose(sim3_b.inverse())
        corr_shadow: Optional[Sim3Transform] = None
        if shadow_corr_src is not None and shadow_corr_dst is not None:
            corr_shadow = shadow_corr_src.compose(corr_dst).compose(shadow_corr_dst.inverse())

        tr_c = float(np.clip((np.trace(corr_dst.rotation) - 1.0) * 0.5, -1.0, 1.0))
        corr_rot_deg = float(np.degrees(np.arccos(tr_c)))
        best_corr_rot_deg = corr_rot_deg
        if corr_shadow is not None:
            tr_cs = float(np.clip((np.trace(corr_shadow.rotation) - 1.0) * 0.5, -1.0, 1.0))
            best_corr_rot_deg = min(best_corr_rot_deg, float(np.degrees(np.arccos(tr_cs))))

        # Odometry-prior rotation consistency guard (length-adaptive when enabled)
        rot_lim_deg = float(self.cfg.sim3.loop_max_corr_rot_deg)
        if self.cfg.sim3.loop_enable_patch_reproj_verify and self.cfg.sim3.loop_adaptive_rot_per_10chunks > 0.0:
            span_c = abs(int(dst_chunk) - int(src_chunk))
            rot_lim_deg = min(
                float(self.cfg.sim3.loop_adaptive_rot_cap_deg),
                float(self.cfg.sim3.loop_adaptive_rot_base_deg)
                + float(self.cfg.sim3.loop_adaptive_rot_per_10chunks) * (float(span_c) / 10.0),
            )
        if rot_lim_deg > 0.0 and best_corr_rot_deg > rot_lim_deg:
            return None

        # Path-length plausibility guard: prevent impossible teleports from perceptual aliasing
        rel_path_shift = 0.0
        if self.cfg.sim3.loop_use_relative_residual and self.cfg.sim3.loop_max_shift_path_ratio > 0.0:
            src_f_mid = fa[len(fa) // 2]
            dst_f_mid = fb[len(fb) // 2]
            f_lo, f_hi = min(src_f_mid, dst_f_mid), max(src_f_mid, dst_f_mid)
            if f_hi > f_lo:
                centers = global_poses[f_lo : f_hi + 1, :3, 3].astype(np.float64)
                path_len = float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum())
                c_dst = global_poses[dst_f_mid, :3, 3].astype(np.float64)
                c_dst_new = corr_dst.apply_points(c_dst[None, :])[0]
                shift_norm = float(np.linalg.norm(c_dst_new - c_dst))
                best_shift = shift_norm
                if corr_shadow is not None and shadow_corr_dst is not None:
                    c_dst_sh = shadow_corr_dst.apply_points(c_dst[None, :])[0]
                    c_dst_sh_new = corr_shadow.apply_points(c_dst_sh[None, :])[0]
                    best_shift = min(best_shift, float(np.linalg.norm(c_dst_sh_new - c_dst_sh)))
                rel_path_shift = float(best_shift / max(path_len, 1e-4))
                if self.cfg.sim3.pcm_scale_invariant_arc:
                    n_span_chunks = max(1, abs(int(dst_chunk) - int(src_chunk)))
                    avg_chunk_step = path_len / float(n_span_chunks)
                    shift_floor = float(self.cfg.sim3.pcm_trans_floor_steps) * max(avg_chunk_step, 1e-4)
                else:
                    shift_floor = 2.0
                max_shift = max(float(self.cfg.sim3.loop_max_shift_path_ratio) * path_len, shift_floor)
                if best_shift > max_shift:
                    return None

        edge_weight = float(self.cfg.sim3.loop_subwindow_edge_weight)
        edge_quality = 1.0
        edge_info_diag: Optional[np.ndarray] = None

        if self.cfg.sim3.loop_enable_patch_reproj_verify or (
            self.neural_factor_net is not None and self.cfg.sim3.neural_factor_enabled
        ):
            h_img, w_img = int(images_cpu.shape[-2]), int(images_cpu.shape[-1])
            loop_local_scaled = (loop_local * loop_mscale).astype(np.float32)
            sp_grid, gl_vec, p_stats = self.compute_loop_patch_geo_features(
                loop_poses_scaled=loop_poses_scaled,
                loop_local_scaled=loop_local_scaled,
                loop_conf=loop_conf,
                fa=fa,
                fb=fb,
                global_dyn=global_dyn,
                get_dino_tokens_fn=self.adapter.get_frame_dino_tokens,
                sim3_a=sim3_a,
                sim3_b=sim3_b,
                stats_a=stats_a,
                stats_b=stats_b,
                proto_max_cos=proto_max_cos,
                proto_mean_cos=proto_mean_cos,
                image_hw=(h_img, w_img),
                odom_heading_deg=odom_heading_deg,
                chunk_gap=abs(int(dst_chunk) - int(src_chunk)),
                rel_path_shift=rel_path_shift,
                corr_rot_deg=best_corr_rot_deg,
                tau_motion=self.cfg.sim3.tau_motion,
            )
            if self.neural_factor_net is not None and self.cfg.sim3.neural_factor_enabled and not self.cfg.sim3.neural_factor_soft_fusion:
                p_loop, info7 = self.neural_factor_net.score_loop(
                    sp_grid, gl_vec, clamp=float(self.cfg.sim3.neural_factor_weight_clamp)
                )
                min_p = float(self.cfg.sim3.neural_factor_prob_thresh)
                if is_wide_heading:
                    min_p = max(min_p, 0.65)
                if p_loop < min_p:
                    if reject_stats is not None:
                        reject_stats["neural"] = reject_stats.get("neural", 0) + 1
                    return None
                edge_quality = float(p_loop)
                edge_weight = float(self.cfg.sim3.loop_subwindow_edge_weight) * (0.5 + edge_quality)
                if self.cfg.sim3.neural_factor_use_loop_cov:
                    edge_info_diag = info7
            else:
                res_fuse = self.evaluate_analytical_and_soft_neural_loop(
                    p_stats=p_stats,
                    sp_grid=sp_grid,
                    gl_vec=gl_vec,
                    is_wide_heading=is_wide_heading,
                    best_corr_rot_deg=best_corr_rot_deg,
                    rel_path_shift=rel_path_shift,
                    scale_log_diff=scale_log_diff,
                    base_max_log_s=base_max_log_s,
                    reject_stats=reject_stats,
                )
                if res_fuse is None:
                    return None
                edge_weight, edge_quality, edge_info_diag = res_fuse

        t_dst_target = corr_dst.compose(chunk_sim3_init[dst_chunk])
        rel_loop = chunk_sim3_init[src_chunk].inverse().compose(t_dst_target)
        return Sim3Edge(
            src=int(src_chunk),
            dst=int(dst_chunk),
            rel_sim3=rel_loop,
            weight=edge_weight,
            info_diag=edge_info_diag,
            quality=edge_quality,
            is_loop=True,
        )

    def evaluate_analytical_and_soft_neural_loop(
        self,
        p_stats: Dict[str, float],
        sp_grid: np.ndarray,
        gl_vec: np.ndarray,
        is_wide_heading: bool,
        best_corr_rot_deg: float,
        rel_path_shift: float,
        scale_log_diff: float,
        base_max_log_s: float,
        reject_stats: Optional[Dict[str, int]] = None,
    ) -> Optional[Tuple[float, float, Optional[np.ndarray]]]:
        """Run Track 1 analytical patch-reprojection gate and optional Track 2 soft neural fusion."""
        base_min_cos = float(self.cfg.sim3.loop_patch_reproj_min_cos)
        base_min_cos_p75 = float(self.cfg.sim3.loop_patch_reproj_min_cos_p75)
        base_min_lowe_p75 = float(self.cfg.sim3.loop_patch_min_lowe_p75)
        base_min_mnn = float(self.cfg.sim3.loop_patch_reproj_min_inlier_frac)
        is_extended_regime = bool(
            is_wide_heading
            or best_corr_rot_deg > 25.0
            or rel_path_shift > 0.10
            or scale_log_diff > base_max_log_s
        )
        if is_extended_regime:
            min_cos = (
                float(self.cfg.sim3.loop_wide_heading_min_patch_cos)
                if is_wide_heading
                else base_min_cos
            )
            min_cos_p75 = (
                max(base_min_cos_p75, 0.56) if base_min_cos_p75 > 0.0 else 0.0
            )
            min_lowe_p75 = base_min_lowe_p75 * (0.75 if is_wide_heading else 1.0)
            min_mnn_frac = (
                min(base_min_mnn, 0.03) if is_wide_heading else base_min_mnn
            )
        else:
            min_cos = max(0.36, base_min_cos - 0.08)
            min_cos_p75 = (
                max(0.46, base_min_cos_p75 - 0.09)
                if base_min_cos_p75 > 0.0
                else 0.0
            )
            min_lowe_p75 = (
                max(0.022, base_min_lowe_p75 * 0.55)
                if base_min_lowe_p75 > 0.0
                else 0.0
            )
            min_mnn_frac = min(base_min_mnn, 0.03)

        ok_patch = (
            p_stats["reproj_cos_med"] >= min_cos
            and (min_cos_p75 <= 0.0 or p_stats["reproj_cos_p75"] >= min_cos_p75)
            and p_stats["mnn_geo_inlier_frac"] >= min_mnn_frac
            and p_stats["lowe_margin_med"] >= float(self.cfg.sim3.loop_patch_min_lowe_margin)
            and (min_lowe_p75 <= 0.0 or p_stats["lowe_margin_p75"] >= min_lowe_p75)
            and p_stats["spatial_spread"] >= float(self.cfg.sim3.loop_patch_min_spatial_spread)
        )
        if not ok_patch:
            if reject_stats is not None:
                reject_stats["patch_geo"] = reject_stats.get("patch_geo", 0) + 1
            return None

        q_geo = float(
            np.clip(
                0.40 * p_stats["reproj_cos_p75"]
                + 0.30 * p_stats["reproj_cos_med"]
                + 0.15 * min(1.0, p_stats["mnn_geo_inlier_frac"] / 0.25)
                + 0.15 * min(1.0, p_stats["lowe_margin_p75"] / 0.08),
                0.10,
                1.0,
            )
        )
        edge_quality = q_geo
        edge_info_diag: Optional[np.ndarray] = None
        if (
            self.neural_factor_net is not None
            and self.cfg.sim3.neural_factor_enabled
            and self.cfg.sim3.neural_factor_soft_fusion
        ):
            p_loop, info7 = self.neural_factor_net.score_loop(
                sp_grid, gl_vec, clamp=float(self.cfg.sim3.neural_factor_weight_clamp)
            )
            soft_min_p = float(self.cfg.sim3.neural_factor_prob_thresh)
            if soft_min_p > 0.0 and p_loop < soft_min_p:
                if reject_stats is not None:
                    reject_stats["neural"] = reject_stats.get("neural", 0) + 1
                return None
            alpha = float(np.clip(self.cfg.sim3.neural_factor_quality_alpha, 0.0, 1.0))
            edge_quality = float(
                np.clip((1.0 - alpha) * q_geo + alpha * float(p_loop), 0.10, 1.0)
            )
            if self.cfg.sim3.neural_factor_use_loop_cov:
                edge_info_diag = info7

        edge_weight = float(self.cfg.sim3.loop_subwindow_edge_weight) * (0.5 + edge_quality)
        return edge_weight, edge_quality, edge_info_diag

    @torch.inference_mode()
    def run(
        self,
        images_cpu: torch.Tensor,  # [T, 3, H, W] in [0, 1]
        query_points_2d: Optional[np.ndarray] = None,
        query_frames: Optional[np.ndarray] = None,
    ) -> Streaming4DOutput:
        t_len, _, h, w = images_cpu.shape
        _reset_vram()
        t0 = time.perf_counter()

        self.adapter.reset_caches()
        self.anchor_mgr.reset()
        self.query_bank.clear()
        self.static_bank.clear()

        has_tracks = query_frames is not None and len(query_frames) > 0
        n_q = len(query_frames) if has_tracks else 0
        if has_tracks:
            assert query_points_2d is not None and query_frames is not None
            self.anchor_mgr.register_queries(query_frames.tolist())

        global_poses = np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0)
        global_local_pts = np.zeros((t_len, h, w, 3), dtype=np.float32)
        global_world_pts = np.zeros((t_len, h, w, 3), dtype=np.float32)
        global_conf = np.zeros((t_len, h, w), dtype=np.float32)
        global_dyn = np.zeros((t_len, h, w), dtype=np.float32)
        global_mscale = 1.0

        out_2d = np.full((n_q, t_len, 2), np.nan, dtype=np.float32) if has_tracks else None
        out_3d = np.full((n_q, t_len, 3), np.nan, dtype=np.float32) if has_tracks else None
        origin_3d = np.full((n_q, t_len, 3), np.nan, dtype=np.float32) if has_tracks else None
        out_vis = np.zeros((n_q, t_len), dtype=np.float32) if has_tracks else None
        out_tconf = np.zeros((n_q, t_len), dtype=np.float32) if has_tracks else None
        ref_3d = np.full((n_q, t_len, 3), np.nan, dtype=np.float32) if has_tracks else None
        dino_cos_origin = np.full((n_q, t_len), np.nan, dtype=np.float32) if has_tracks else None
        dino_cos_refresh = np.full((n_q, t_len), np.nan, dtype=np.float32) if has_tracks else None
        refresh_dino_tokens: Dict[int, torch.Tensor] = {}

        seam_flags = np.zeros((t_len,), dtype=np.float32)
        chunk_frame_owner = np.zeros((t_len,), dtype=np.int64)
        chunk_frames_map: Dict[int, List[int]] = {}
        frame_scales: Optional[np.ndarray] = (
            np.ones((t_len,), dtype=np.float64) if self.cfg.gcr.lazy_local_point_scaling else None
        )
        chunk_sim3_init: List[Sim3Transform] = []
        pose_graph_edges: List[Sim3Edge] = []
        num_loop_edges = 0
        ttt_betas: List[float] = []

        cursor = 0
        chunk_idx = 0
        prev_end = 0
        use_hybrid_anchors = self.cfg.window.k_static > 0 or self.cfg.window.k_dynamic > 0
        use_static_bank = self.cfg.asym_kv.enabled and self.cfg.asym_kv.inject_static_trajectory_bank
        chunk_keyframes: Dict[int, int] = {0: 0}
        last_gcr_chunk = -1
        last_loop_chunk = -999
        gcr_count = 0
        final_gcr_applied = False
        gcr_skipped_global_covis = 0
        gcr_rejected_rpe_guard = 0
        num_basins = 1
        basin_gcr_applied = 0
        basin_start_chunk = 0
        basin_start_frame = 0
        basin_collar_end = 0
        basin_exceed_streak = 0
        basin_first_exceed_chunk = -1
        basin_first_exceed_end = 0
        reconsolidated_intra_edges: set[int] = set()
        loop_candidates_tried = 0
        loop_skipped_radius = 0
        loop_reject_stats: Dict[str, int] = {"patch_geo": 0, "neural": 0}
        pcm_kept_edges = 0
        loop_max_span_kept = 0
        online_pgo_triggers = 0
        last_online_pgo_chunk = -999
        last_online_pgo_loops = 0
        last_online_pgo_kept = 0
        shadow_deltas: List[Sim3Transform] = []
        pgo_applied = False
        pgo_rejected_reason = "not_triggered"
        pgo_safe_stats: Dict[str, float] = {
            "max_pgo_rot_deg": 0.0,
            "max_pgo_log_scale": 0.0,
            "max_seq_rot_deg": 0.0,
            "max_seq_log_scale": 0.0,
            "max_span_kept": 0.0,
        }
        chunk_place_protos_now: List[Optional[np.ndarray]] = []
        chunk_place_pyramids_now: Optional[List[Optional[np.ndarray]]] = None
        twopass_count = 0
        surprise_ema = 0.0
        latent_state: Optional[torch.Tensor] = None
        latent_has_memory = False
        latent_basin_resets = 0
        if self.latent_adapter is not None:
            state_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            latent_state = self.latent_adapter.init_scene_state(
                batch_size=1, device=self.device, dtype=state_dtype
            )

        def _sync_chunk_graph_after_gcr(gcr_res: Dict[str, Any], committed_end: int) -> None:
            """Keep chunk_sim3_init & incident sequential odometry edges synced after Submap/Full GCR."""
            deltas = gcr_res.get("deltas")
            if not isinstance(deltas, list):
                return
            s_f = int(gcr_res.get("start_frame", 0.0))
            modified_chunks: set[int] = set()
            for k in range(len(chunk_sim3_init)):
                kf = chunk_keyframes.get(k)
                if kf is not None and s_f <= kf < committed_end:
                    dt_k = deltas[kf - s_f]
                    chunk_sim3_init[k] = dt_k.compose(chunk_sim3_init[k])
                    modified_chunks.add(k)
            for edge_i, e in enumerate(pose_graph_edges):
                if (
                    e.dst == e.src + 1
                    and e.dst < len(chunk_sim3_init)
                    and (e.src in modified_chunks or e.dst in modified_chunks)
                ):
                    w_seq = (
                        float(self.cfg.gcr.basin_intra_edge_weight)
                        if (self.cfg.gcr.enable_hierarchical_basins and e.src in reconsolidated_intra_edges)
                        else 1.0
                    )
                    pose_graph_edges[edge_i] = Sim3Edge(
                        src=e.src,
                        dst=e.dst,
                        rel_sim3=chunk_sim3_init[e.src].inverse().compose(chunk_sim3_init[e.dst]),
                        weight=w_seq,
                        info_diag=e.info_diag,
                        quality=e.quality,
                        is_loop=False,
                    )

        def _median_chunk_step_now() -> float:
            kfs_sorted = [chunk_keyframes[k] for k in sorted(chunk_keyframes.keys()) if 0 <= chunk_keyframes[k] < t_len]
            if len(kfs_sorted) < 2:
                return 1.0
            pts_k = global_poses[kfs_sorted, :3, 3].astype(np.float64)
            steps_k = np.linalg.norm(np.diff(pts_k, axis=0), axis=1)
            pos_s = steps_k[np.isfinite(steps_k) & (steps_k > 1e-6)]
            return float(np.median(pos_s)) if len(pos_s) > 0 else 1.0

        def _workspace_diag_ratio(start_f: int, end_f: int) -> float:
            if end_f - start_f < 4:
                return 0.0
            sub_c = global_poses[start_f:end_f, :3, 3].astype(np.float64)
            fin_c = np.isfinite(sub_c).all(axis=1)
            if int(fin_c.sum()) < 4:
                return 0.0
            c_ok = sub_c[fin_c]
            bbox_diag = float(np.linalg.norm(c_ok.max(axis=0) - c_ok.min(axis=0)))
            kfs_in = [
                chunk_keyframes[k]
                for k in sorted(chunk_keyframes.keys())
                if start_f <= chunk_keyframes[k] < end_f
            ]
            if not kfs_in:
                kfs_in = [int(i) for i in np.linspace(start_f, end_f - 1, min(8, end_f - start_f), dtype=int)]
            z_pick = [kfs_in[i] for i in np.linspace(0, len(kfs_in) - 1, min(8, len(kfs_in)), dtype=int)]
            z_vals = []
            for f_z in z_pick:
                if np.isfinite(global_local_pts[f_z, ..., 2]).any():
                    sf_z = float(frame_scales[f_z]) if frame_scales is not None else 1.0
                    z_vals.append(float(np.nanmedian(global_local_pts[f_z, ..., 2])) * sf_z)
            med_z_ws = max(float(np.median(z_vals)) if z_vals else 1.0, 0.5)
            return float(bbox_diag / med_z_ws)

        def _in_regime2_workspace(committed_end_now: int) -> bool:
            if num_basins > 1 or gcr_skipped_global_covis > 0:
                return True
            thresh_ws = float(self.cfg.gcr.max_submap_diag_depth_ratio)
            if thresh_ws <= 0.0 or committed_end_now < 4:
                return True
            return _workspace_diag_ratio(0, committed_end_now) > thresh_ws

        def _select_basin_keyframes(b_start: int, b_collar_end: int, b_end: int) -> List[int]:
            max_k = max(4, int(self.cfg.gcr.max_keyframes))
            collar_kfs: List[int] = []
            if b_collar_end > b_start:
                c_len = b_collar_end - b_start
                n_c = min(int(self.cfg.gcr.basin_overlap_frames), c_len)
                collar_kfs = sorted({int(i) for i in np.linspace(b_start, b_collar_end - 1, max(2, n_c), dtype=int)})
                if (b_collar_end - 1) not in collar_kfs:
                    collar_kfs.append(b_collar_end - 1)
            rem_k = max(2, max_k - len(collar_kfs))
            if b_collar_end > b_start:
                int_start = min(b_collar_end + 6, b_end - 1) if (b_end - b_collar_end) > 12 else b_collar_end
            else:
                int_start = b_start
            int_kfs = self._select_gcr_keyframes(
                chunk_keyframes,
                rem_k,
                committed_end=b_end,
                global_dyn=global_dyn,
                global_conf=global_conf,
                global_poses=global_poses,
                images_cpu=images_cpu,
                start_frame=int_start,
            )
            return sorted(set(collar_kfs) | set(int_kfs))

        def _carry_forward_tail_after_basin(
            dt_tail: Sim3Transform, tail_start: int, tail_end: int, tail_chunk_indices: List[int]
        ) -> None:
            """Rigidly carry forward the newly started basin's chunks so basin seam stays exact C0."""
            if tail_end <= tail_start:
                return
            for t in range(tail_start, tail_end):
                global_poses[t] = dt_tail.apply_camera_poses(global_poses[t]).astype(np.float32)
                if frame_scales is not None:
                    frame_scales[t] *= float(dt_tail.scale)
                else:
                    global_local_pts[t] = (global_local_pts[t] * float(dt_tail.scale)).astype(np.float32)
                global_world_pts[t] = dt_tail.apply_points(global_world_pts[t]).astype(np.float32)
                if self.cfg.gcr.update_tracks_3d:
                    if out_3d is not None:
                        fin = np.isfinite(out_3d[:, t]).all(axis=-1)
                        if np.any(fin):
                            out_3d[fin, t] = dt_tail.apply_points(out_3d[fin, t]).astype(np.float32)
                    if ref_3d is not None:
                        rfin = np.isfinite(ref_3d[:, t]).all(axis=-1)
                        if np.any(rfin):
                            ref_3d[rfin, t] = dt_tail.apply_points(ref_3d[rfin, t]).astype(np.float32)
                    if origin_3d is not None:
                        ofin = np.isfinite(origin_3d[:, t]).all(axis=-1)
                        if np.any(ofin):
                            origin_3d[ofin, t] = dt_tail.apply_points(origin_3d[ofin, t]).astype(np.float32)
            for sa in list(self.anchor_mgr.static_anchors):
                if tail_start <= sa < tail_end:
                    self.anchor_mgr.static_poses[sa] = global_poses[sa].astype(np.float64)
                    samp = _sample_static_world_points(global_world_pts[sa], global_dyn[sa], global_conf[sa])
                    if samp is not None:
                        self.anchor_mgr.static_world_samples[sa] = samp
            updated_chunks: set[int] = set()
            for t_c in tail_chunk_indices:
                if 0 <= t_c < len(chunk_sim3_init):
                    chunk_sim3_init[t_c] = dt_tail.compose(chunk_sim3_init[t_c])
                    updated_chunks.add(t_c)
            if updated_chunks:
                for edge_i, e in enumerate(pose_graph_edges):
                    if (
                        e.dst == e.src + 1
                        and e.dst < len(chunk_sim3_init)
                        and (e.src in updated_chunks or e.dst in updated_chunks)
                    ):
                        pose_graph_edges[edge_i] = Sim3Edge(
                            src=e.src,
                            dst=e.dst,
                            rel_sim3=chunk_sim3_init[e.src].inverse().compose(chunk_sim3_init[e.dst]),
                            weight=e.weight,
                        )

        while cursor < t_len:
            final_gcr_applied = False
            prev_chunk_end = prev_end
            chunk_place_protos_now: List[Optional[np.ndarray]] = []
            if chunk_idx > 0 and use_hybrid_anchors:
                if self.cfg.window.covis_gated_static_anchors and prev_end > 0:
                    ref_f = prev_end - 1
                    ref_proto = self.adapter.get_frame_dino_prototype(ref_f)
                    ref_loc = (
                        global_local_pts[ref_f] * float(frame_scales[ref_f])
                        if frame_scales is not None
                        else global_local_pts[ref_f]
                    )
                    m_stat = self.anchor_mgr.select_covisible_static_anchors(
                        cur_proto=ref_proto,
                        cur_pose=global_poses[ref_f],
                        cur_local_pts=ref_loc,
                        cos_thresh=self.cfg.window.anchor_inject_cos_thresh,
                        min_cov=self.cfg.window.anchor_inject_min_cov,
                    )
                else:
                    m_stat = self.anchor_mgr.static_anchors
            else:
                m_stat = []
            m_dyn = (
                self.anchor_mgr.get_dynamic_anchor_frames(cursor + self.cfg.window.chunk_new)
                if (chunk_idx > 0 and has_tracks and self.cfg.window.k_dynamic > 0)
                else []
            )
            step = self.scheduler.build_step(
                chunk_idx=chunk_idx,
                new_start=cursor,
                total_frames=t_len,
                static_anchors=m_stat,
                dynamic_anchors=m_dyn,
                prev_end=prev_end,
            )
            g_idx = step.global_indices
            new_set = set(step.new_indices)
            hist_mask = torch.tensor(
                [i not in new_set and i not in step.overlap_indices for i in g_idx],
                dtype=torch.bool,
                device=self.device,
            )

            imgs_chunk = images_cpu[g_idx].unsqueeze(0).to(self.device)
            norm_imgs = self.adapter.normalize_images(imgs_chunk)

            # 1. Geometry Branch (DINOv3 cache + Asymmetric Per-Head KV Routing + PAGE4D Soft Bias + StaticBank)
            use_latent_read = (
                self.latent_adapter is not None
                and latent_state is not None
                and (latent_has_memory or not self.cfg.latent_adapter.skip_first_chunk)
            )
            geo_extra_kwargs: Dict[str, Any] = (
                {"latent_adapter": self.latent_adapter, "latent_state": latent_state}
                if use_latent_read
                else {}
            )
            chunk_geo = self.adapter.run_geometry(
                norm_imgs,
                frame_indices=g_idx,
                historical_local_mask=hist_mask,
                static_bank=(self.static_bank if use_static_bank else None),
                return_bank_hidden=use_static_bank,
                **geo_extra_kwargs,
            )
            local_pts = chunk_geo["local_points"][0].cpu().numpy()
            poses = chunk_geo["camera_poses"][0].cpu().numpy()
            mscale = float(chunk_geo["metric_scale"][0].item())
            conf = chunk_geo["confidence"][0].cpu().numpy()
            raw_world_pts = _world_points_from_local(local_pts, poses, mscale)
            raw_poses_scaled = poses.copy()
            raw_poses_scaled[:, :3, 3] *= mscale

            # 2. Motion Branch + MotionMask (run Hiera MotionMask only on new frames)
            motion_full = self.adapter.run_motion_decoder(
                chunk_geo["initial"],
                chunk_geo["geometry"],
                chunk_geo["positions"],
                frames=len(g_idx),
                frame_indices=g_idx,
                historical_local_mask=hist_mask,
                query_bank=self.query_bank if self.cfg.asym_kv.enabled else None,
                height=h,
                width=w,
            )
            motion_sp = motion_full[:, 5:]
            dyn_chunk = (
                self.adapter.run_motion_mask_cached(
                    motion_sp, norm_imgs, g_idx, new_only_indices=new_set
                )
                .cpu()
                .numpy()
            )
            if self.cfg.asym_kv.enabled and self.cfg.asym_kv.enable_high_dyn_twopass:
                new_loc_tp = [g_idx.index(i) for i in step.new_indices]
                if (
                    new_loc_tp
                    and float((dyn_chunk[new_loc_tp] > 0.5).mean())
                    >= float(self.cfg.asym_kv.high_dyn_twopass_thresh)
                ):
                    chunk_geo = self.adapter.run_geometry(
                        norm_imgs,
                        frame_indices=g_idx,
                        historical_local_mask=hist_mask,
                        static_bank=(self.static_bank if use_static_bank else None),
                        return_bank_hidden=use_static_bank,
                        **geo_extra_kwargs,
                    )
                    local_pts = chunk_geo["local_points"][0].cpu().numpy()
                    poses = chunk_geo["camera_poses"][0].cpu().numpy()
                    mscale = float(chunk_geo["metric_scale"][0].item())
                    conf = chunk_geo["confidence"][0].cpu().numpy()
                    raw_world_pts = _world_points_from_local(local_pts, poses, mscale)
                    raw_poses_scaled = poses.copy()
                    raw_poses_scaled[:, :3, 3] *= mscale
                    twopass_count += 1

            if self.cfg.asym_kv.enabled and self.cfg.asym_kv.use_static_camera_pooling:
                poses_ref = self.adapter.refine_camera_poses_static_weighted(
                    chunk_geo["geometry"],
                    chunk_geo["positions"],
                    dynamic_mask=dyn_chunk,
                    geo_conf=conf,
                    gamma=self.cfg.asym_kv.cam_pool_gamma,
                )
                chunk_geo["camera_poses"] = poses_ref.unsqueeze(0)
                poses = poses_ref.cpu().numpy()
                raw_world_pts = _world_points_from_local(local_pts, poses, mscale)
                raw_poses_scaled = poses.copy()
                raw_poses_scaled[:, :3, 3] *= mscale

            if self.latent_adapter is not None and latent_state is not None:
                new_loc_la = [g_idx.index(i) for i in step.new_indices]
                if new_loc_la:
                    with torch.inference_mode():
                        geom_new = chunk_geo["geometry"][new_loc_la].unsqueeze(0)
                        dyn_new_t = torch.from_numpy(dyn_chunk[new_loc_la]).to(
                            device=self.device, dtype=torch.float32
                        )
                        conf_new_t = torch.from_numpy(conf[new_loc_la]).to(
                            device=self.device, dtype=torch.float32
                        )
                        dyn_p = F.avg_pool2d(dyn_new_t.unsqueeze(1), 16, stride=16)[:, 0].reshape(
                            1, len(new_loc_la), -1
                        )
                        conf_p = F.avg_pool2d(conf_new_t.unsqueeze(1), 16, stride=16)[:, 0].reshape(
                            1, len(new_loc_la), -1
                        )
                        static_w = (1.0 - dyn_p).clamp(0.0, 1.0).pow(
                            self.latent_adapter.update_static_gamma
                        ) * conf_p.clamp(0.05, 1.0)
                        latent_state = self.latent_adapter.update_state(
                            latent_state,
                            geom_new,
                            static_patch_weights=static_w,
                            grid_hw=(h // 16, w // 16),
                        ).detach()
                        latent_has_memory = True

            # 3. Dynamic-Masked Dual-Anchor Sim(3) Alignment + Optional Pose-Graph Edges
            sim3 = Sim3Transform.identity()
            align_stats: Dict[str, float] = {"static_ratio": 1.0, "median_residual": 0.0}
            if chunk_idx > 0:
                shared_global = list(step.overlap_indices)
                if self.cfg.sim3.use_global_static_anchors and (
                    not self.cfg.sim3.align_overlap_only or not shared_global
                ):
                    for sa in step.static_anchors:
                        if sa not in shared_global:
                            shared_global.append(sa)
                shared_local = [g_idx.index(i) for i in shared_global]
                if shared_local:
                    root_scale_target: Optional[float] = None
                    if self.cfg.sim3.enable_salad_scale_anchor and 0 in g_idx:
                        idx0 = g_idx.index(0)
                        root_scale_target, _ = compute_salad_root_scale(
                            raw_world_pts[idx0],
                            global_world_pts[0],
                            conf[idx0],
                            global_conf[0],
                            chunk_dyn=dyn_chunk[idx0],
                            global_dyn=global_dyn[0],
                            tau_motion=self.cfg.sim3.tau_motion,
                        )
                    sim3, align_stats = self.stitcher.align_chunk(
                        chunk_world_pts=raw_world_pts[shared_local],
                        global_world_pts=global_world_pts[shared_global],
                        chunk_geo_conf=conf[shared_local],
                        global_geo_conf=global_conf[shared_global],
                        chunk_dyn_mask=dyn_chunk[shared_local],
                        global_dyn_mask=global_dyn[shared_global],
                        scale_anchor_target=root_scale_target,
                        scale_anchor_weight=(
                            self.cfg.sim3.salad_scale_weight
                            if self.cfg.sim3.enable_salad_scale_anchor
                            else 0.0
                        ),
                        chunk_poses=raw_poses_scaled[shared_local],
                        global_poses=global_poses[shared_global],
                    )
                    world_pts = sim3.apply_points(raw_world_pts).astype(np.float32)
                    poses_scaled = sim3.apply_camera_poses(raw_poses_scaled).astype(np.float32)
                    local_pts_scaled = (local_pts * (mscale * float(sim3.scale))).astype(np.float32)
                else:
                    world_pts = raw_world_pts.astype(np.float32)
                    poses_scaled = raw_poses_scaled.astype(np.float32)
                    local_pts_scaled = (local_pts * mscale).astype(np.float32)

                rel_seq = chunk_sim3_init[chunk_idx - 1].inverse().compose(sim3)
                odom_info_diag: Optional[np.ndarray] = None
                if (
                    self.neural_factor_net is not None
                    and self.cfg.sim3.neural_factor_enabled
                    and self.cfg.sim3.neural_factor_use_odom_cov
                    and shared_local
                ):
                    ref_li = shared_local[0]
                    ref_gi_a = shared_global[0]
                    ref_gi_b = shared_global[-1]
                    od_feat = self.compute_odom_edge_features(
                        align_stats=align_stats,
                        rel_seq=rel_seq,
                        local_pts_ref=local_pts_scaled[ref_li],
                        dyn_ref=dyn_chunk[shared_local],
                        conf_ref=conf[shared_local],
                        dino_tok_a=self.adapter.get_frame_dino_tokens(ref_gi_a),
                        dino_tok_b=self.adapter.get_frame_dino_tokens(ref_gi_b),
                        tau_motion=self.cfg.sim3.tau_motion,
                    )
                    odom_info_diag = self.neural_factor_net.score_odom(
                        od_feat, clamp=float(self.cfg.sim3.neural_factor_odom_clamp)
                    )
                pose_graph_edges.append(
                    Sim3Edge(
                        src=chunk_idx - 1,
                        dst=chunk_idx,
                        rel_sim3=rel_seq,
                        weight=1.0,
                        info_diag=odom_info_diag,
                        is_loop=False,
                    )
                )

                # Optional scale-consistent loop-closure constraints via distant static anchors
                if self.cfg.sim3.enable_pose_graph_opt and step.static_anchors:
                    mid_new = step.new_indices[len(step.new_indices) // 2] if step.new_indices else g_idx[-1]
                    cur_proto = self.adapter.get_frame_dino_prototype(mid_new)
                    proto_hits = {
                        anc_f: cos_s
                        for anc_f, _sc, cos_s in self.anchor_mgr.detect_loop_anchors(
                            cur_proto,
                            current_chunk_idx=chunk_idx,
                            min_chunk_gap=self.cfg.sim3.loop_min_chunk_gap,
                            cos_thresh=self.cfg.sim3.loop_proto_cos_thresh,
                        )
                    }
                    chunk_loop_candidates: List[tuple[int, Sim3Transform]] = []
                    for sa in step.static_anchors:
                        src_chunk = self.anchor_mgr.static_chunk_idx.get(sa, 0)
                        if chunk_idx - src_chunk < self.cfg.sim3.loop_min_chunk_gap:
                            continue
                        if cur_proto is not None and sa not in proto_hits and sa in self.anchor_mgr.static_prototypes:
                            continue
                        sa_loc = g_idx.index(sa)
                        sim3_loop, lstats = self.stitcher.align_chunk(
                            chunk_world_pts=raw_world_pts[sa_loc : sa_loc + 1],
                            global_world_pts=global_world_pts[sa : sa + 1],
                            chunk_geo_conf=conf[sa_loc : sa_loc + 1],
                            global_geo_conf=global_conf[sa : sa + 1],
                            chunk_dyn_mask=dyn_chunk[sa_loc : sa_loc + 1],
                            global_dyn_mask=global_dyn[sa : sa + 1],
                        )
                        scale_log_diff = abs(
                            float(np.log(max(float(sim3_loop.scale), 1e-6) / max(float(sim3.scale), 1e-6)))
                        )
                        if (
                            lstats.get("static_ratio", 0.0) >= 0.40
                            and lstats.get("median_residual", 1.0) <= self.cfg.sim3.loop_max_median_residual
                            and scale_log_diff <= self.cfg.sim3.loop_max_scale_log_diff
                        ):
                            rel_loop = chunk_sim3_init[src_chunk].inverse().compose(sim3_loop)
                            chunk_loop_candidates.append((src_chunk, rel_loop))
                    if chunk_loop_candidates:
                        w_loop = float(self.cfg.sim3.loop_edge_weight) / len(chunk_loop_candidates)
                        for src_chunk, rel_loop in chunk_loop_candidates:
                            pose_graph_edges.append(
                                Sim3Edge(src=src_chunk, dst=chunk_idx, rel_sim3=rel_loop, weight=w_loop)
                            )
                            num_loop_edges += 1
            else:
                world_pts = raw_world_pts.astype(np.float32)
                poses_scaled = raw_poses_scaled.astype(np.float32)
                local_pts_scaled = (local_pts * mscale).astype(np.float32)
                global_mscale = mscale

            chunk_sim3_init.append(sim3)
            chunk_frames_map[chunk_idx] = list(step.new_indices)

            # Commit newly arrived frames (+ smoothly blend overlap if configured)
            for l_i, t_global in enumerate(g_idx):
                if t_global in new_set or chunk_idx == 0:
                    global_poses[t_global] = poses_scaled[l_i]
                    global_local_pts[t_global] = local_pts_scaled[l_i]
                    global_world_pts[t_global] = world_pts[l_i]
                    global_conf[t_global] = conf[l_i]
                    global_dyn[t_global] = dyn_chunk[l_i]
                    chunk_frame_owner[t_global] = chunk_idx
                elif t_global in step.overlap_indices and self.cfg.sim3.blend_overlap:
                    ov_pos = step.overlap_indices.index(t_global)
                    w_new = (ov_pos + 1) / (len(step.overlap_indices) + 1)
                    global_world_pts[t_global] = (
                        (1.0 - w_new) * global_world_pts[t_global] + w_new * world_pts[l_i]
                    )
                    if self.cfg.sim3.blend_overlap_poses:
                        global_poses[t_global] = blend_se3_pose(
                            global_poses[t_global], poses_scaled[l_i], w_new
                        ).astype(np.float32)

            if chunk_idx > 0 and step.new_indices:
                seam_flags[step.new_indices[0]] = 1.0

            # Update static coordinate anchors M_stat & TrajectoryBank on healthy chunks;
            # always record chunk keyframes & place prototypes so outdoor scale never drops loop recall.
            new_local = [g_idx.index(i) for i in step.new_indices]
            new_protos = [self.adapter.get_frame_dino_prototype(i) for i in step.new_indices]
            align_err_check = (
                float(align_stats.get("rel_median_residual", align_stats.get("median_residual", 0.0)))
                if self.cfg.sim3.loop_use_relative_residual
                else float(align_stats.get("median_residual", 0.0))
            )
            chunk_healthy = chunk_idx == 0 or align_err_check <= float(
                self.cfg.sim3.anchor_max_inlier_residual
            )
            if chunk_healthy:
                self.anchor_mgr.update_static_anchors(
                    step.new_indices,
                    poses_scaled[new_local],
                    dynamic_masks=dyn_chunk[new_local],
                    geo_conf=conf[new_local],
                    world_points=world_pts[new_local],
                    local_points=local_pts_scaled[new_local],
                    frame_prototypes=new_protos,
                    chunk_idx=chunk_idx,
                )
            if new_local:
                scores_new = [
                    float((1.0 - np.mean(dyn_chunk[li] > 0.5)) * np.mean(conf[li]))
                    for li in new_local
                ]
                best_pos = int(np.argmax(scores_new))
                best_kf = int(step.new_indices[best_pos])
                best_li = int(new_local[best_pos])
                if chunk_healthy or chunk_idx not in chunk_keyframes:
                    chunk_keyframes[chunk_idx] = best_kf

                # Archive 3 lightweight place prototypes (+ optional 2x2 pyramid) per chunk for full-history loop retrieval
                n_new = len(step.new_indices)
                pick_p = sorted({0, n_new // 2, n_new - 1})
                place_f = [int(step.new_indices[p]) for p in pick_p]
                place_p = [new_protos[p] for p in pick_p]
                place_pyr: Optional[List[Optional[np.ndarray]]] = None
                if self.cfg.sim3.loop_use_spatial_pyramid_retrieval:
                    place_pyr = [
                        self.adapter.get_frame_dino_pyramid_prototype(f_p, (h, w)) for f_p in place_f
                    ]
                self.anchor_mgr.record_chunk_place(
                    chunk_idx, place_f, place_p, pyramid_protos=place_pyr
                )
                chunk_place_protos_now = place_p
                chunk_place_pyramids_now = place_pyr
                if chunk_healthy and use_static_bank and "bank_hidden" in chunk_geo:
                    dyn_p = F.avg_pool2d(
                        torch.as_tensor(dyn_chunk[best_li])[None, None].float(), 16, stride=16
                    )[0, 0]
                    conf_p = F.avg_pool2d(
                        torch.as_tensor(conf[best_li])[None, None].float(), 16, stride=16
                    )[0, 0]
                    self.static_bank.store_frame(
                        best_kf,
                        chunk_geo["bank_hidden"][best_li],
                        dyn_p,
                        conf_p,
                        (h // 16, w // 16),
                    )

            # 4. Persistent Multi-Anchor 3D Tracking + Real DINOv3 Appearance Wiring
            if has_tracks:
                assert query_points_2d is not None and query_frames is not None
                use_window_views = self.cfg.asym_kv.tracker_window_views or self.cfg.asym_kv.sparse_origin_readout
                t_feats = self.adapter.extract_tracker_features_cached(
                    motion_sp, norm_imgs, g_idx, refresh_indices=set(g_idx)
                )

                for qf, state in self.anchor_mgr.query_states.items():
                    if qf in g_idx:
                        if state.origin_tokens is None:
                            pts_idx_o = np.asarray(state.active_point_indices, dtype=np.int64)
                            state.origin_tokens = self.adapter.sample_dino_at_pixels(
                                qf, query_points_2d[pts_idx_o], (h, w)
                            )
                            if self.cfg.tracker.enable_multi_template_memory and state.origin_tokens is not None:
                                state.push_template(
                                    state.origin_tokens,
                                    max_size=self.cfg.tracker.template_bank_size,
                                    max_sim_thresh=self.cfg.tracker.template_min_novelty_cos,
                                )
                        if (qf, "origin") not in self.query_bank.entries:
                            l_pos = g_idx.index(qf)
                            pts_q = torch.from_numpy(query_points_2d[state.active_point_indices])
                            p_idx = self.query_bank.build_neighborhood_indices(
                                pts_q,
                                (h, w),
                                patch_size=16,
                                radius=self.cfg.asym_kv.query_patch_radius,
                            )
                            self.query_bank.store_entry(
                                qf,
                                "origin",
                                p_idx,
                                motion_full[l_pos],
                                chunk_geo["geometry"][l_pos],
                            )

                max_t_in_chunk = g_idx[-1]
                active_q_frames = sorted(
                    qf for qf in self.anchor_mgr.query_states if qf <= max_t_in_chunk
                )
                refresh_track_cache: Dict[
                    Tuple[int, Tuple[int, ...]], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
                ] = {}
                for qf in active_q_frames:
                    state = self.anchor_mgr.query_states[qf]
                    pts_idx = np.asarray(state.active_point_indices, dtype=np.int64)
                    if qf not in g_idx and self.adapter.tracker_feat_cache.get(qf) is None:
                        continue
                    if qf in g_idx and qf > g_idx[0]:
                        orig_g_idx = [t for t in g_idx if t >= qf]
                        orig_pos = [g_idx.index(t) for t in orig_g_idx]
                    else:
                        orig_g_idx = g_idx
                        orig_pos = list(range(len(g_idx)))
                    orig_sel = _frame_selector(orig_pos) if use_window_views else orig_pos
                    origin_xy = query_points_2d[pts_idx]
                    geometry = (chunk_geo["local_points"][:, orig_sel],
                                chunk_geo["camera_poses"][:, orig_sel], chunk_geo["metric_scale"])
                    transform = sim3 if chunk_idx > 0 else None
                    if self.cfg.asym_kv.sparse_origin_readout and len(origin_xy) and np.isfinite(origin_xy).all():
                        points = self.adapter.track_origin_points(qf, t_feats[orig_sel], orig_g_idx, origin_xy)
                        s2d, s3d, svis, sconf = _lift_sampled_tracks(
                            points[:, :2].transpose(1, 2), points[:, 2], points[:, 3], *geometry, sim3=transform
                        )
                    else:
                        tr2d, vis, tconf = self.adapter.track_from_query_frame(qf, t_feats[orig_sel], orig_g_idx)
                        s2d, s3d, svis, sconf = _sample_and_lift_sparse_tracks_gpu(
                            tr2d, vis, tconf, *geometry, origin_xy, sim3=transform
                        )
                    assert (
                        out_2d is not None
                        and out_3d is not None
                        and out_vis is not None
                        and out_tconf is not None
                    )
                    if chunk_idx == 0 and orig_g_idx[0] > g_idx[0]:
                        for t_pre in g_idx:
                            if t_pre < orig_g_idx[0]:
                                out_2d[pts_idx, t_pre] = query_points_2d[pts_idx]
                                out_3d[pts_idx, t_pre] = s3d[:, 0]
                    orig_l_map = {t_global: l_i for l_i, t_global in enumerate(orig_g_idx)}
                    for l_i, t_global in enumerate(orig_g_idx):
                        if t_global in new_set or chunk_idx == 0:
                            out_2d[pts_idx, t_global] = s2d[:, l_i]
                            out_3d[pts_idx, t_global] = s3d[:, l_i]
                            if origin_3d is not None:
                                origin_3d[pts_idx, t_global] = s3d[:, l_i]
                            out_vis[pts_idx, t_global] = svis[:, l_i]
                            out_tconf[pts_idx, t_global] = sconf[:, l_i]

                            # Sample cached DINOv3 appearance cosine similarity vs origin & refresh anchors
                            cur_xy = s2d[:, l_i]
                            if np.isfinite(cur_xy).all() and (
                                state.origin_tokens is not None or qf in refresh_dino_tokens
                            ):
                                cur_dino = self.adapter.sample_dino_at_pixels(t_global, cur_xy, (h, w))
                                if cur_dino is not None:
                                    if state.origin_tokens is not None and dino_cos_origin is not None:
                                        if self.cfg.tracker.enable_multi_template_memory and state.template_bank:
                                            co = state.max_template_cosine(cur_dino)
                                        else:
                                            co = (state.origin_tokens * cur_dino).sum(dim=-1).numpy()
                                        if co is not None:
                                            dino_cos_origin[pts_idx, t_global] = co.astype(np.float32)
                                    ref_tok = refresh_dino_tokens.get(qf, state.origin_tokens)
                                    if ref_tok is not None and dino_cos_refresh is not None:
                                        cr = (ref_tok * cur_dino).sum(dim=-1).numpy()
                                        dino_cos_refresh[pts_idx, t_global] = cr.astype(np.float32)

                    if (
                        self.cfg.tracker.use_refresh_anchor
                        and state.refresh_frame != qf
                        and (
                            state.refresh_frame in g_idx
                            or self.adapter.tracker_feat_cache.get(state.refresh_frame) is not None
                        )
                    ):
                        rf = state.refresh_frame
                        ref_xy = np.clip(out_2d[pts_idx, rf], [0, 0], [w - 1, h - 1])
                        valid_ref = (
                            np.isfinite(ref_xy).all(axis=1)
                            & (out_vis[pts_idx, rf] >= self.cfg.tracker.tau_vis)
                            & (out_tconf[pts_idx, rf] >= self.cfg.tracker.tau_conf)
                        )
                        if valid_ref.any():
                            ov_start = (
                                max(0, step.new_indices[0] - self.cfg.window.overlap)
                                if step.new_indices
                                else g_idx[0]
                            )
                            start_t = max(ov_start, rf) if rf in g_idx else ov_start
                            local_g_idx = [t for t in g_idx if t >= start_t]
                            if rf in g_idx and rf not in local_g_idx:
                                local_g_idx = [rf] + local_g_idx
                            local_pos = [g_idx.index(t) for t in local_g_idx]
                            local_sel = _frame_selector(local_pos) if use_window_views else local_pos
                            cache_key = (int(rf), tuple(local_g_idx))
                            cached_ref = refresh_track_cache.get(cache_key)
                            if cached_ref is None:
                                cached_ref = self.adapter.track_from_query_frame(
                                    rf, t_feats[local_sel], local_g_idx
                                )
                                refresh_track_cache[cache_key] = cached_ref
                            r_tr2d, r_vis, r_conf = cached_ref
                            rs2d, rs3d, rsvis, rsconf = _sample_and_lift_sparse_tracks_gpu(
                                r_tr2d,
                                r_vis,
                                r_conf,
                                chunk_geo["local_points"][:, local_sel],
                                chunk_geo["camera_poses"][:, local_sel],
                                chunk_geo["metric_scale"],
                                ref_xy[valid_ref],
                                sim3=(sim3 if chunk_idx > 0 else None),
                            )
                            assert ref_3d is not None
                            valid_pts_idx = pts_idx[valid_ref]
                            orig_tok_v = state.origin_tokens[valid_ref] if state.origin_tokens is not None else None
                            prev_ref_full = refresh_dino_tokens.get(qf, state.origin_tokens)
                            ref_tok_v = prev_ref_full[valid_ref] if prev_ref_full is not None else None
                            for rl_i, t_global in enumerate(local_g_idx):
                                if t_global in new_set or chunk_idx == 0:
                                    gl_i = local_pos[rl_i]
                                    orig_l_i = orig_l_map.get(t_global)
                                    ref_3d[valid_pts_idx, t_global] = rs3d[:, rl_i]

                                    # Origin-verified Progressive Dual-Anchor Fusion for Tier-1 outputs
                                    cur_rxy = rs2d[:, rl_i]
                                    cur_rxy_safe = np.where(
                                        np.isfinite(cur_rxy),
                                        np.clip(cur_rxy, [0, 0], [w - 1, h - 1]),
                                        0.0,
                                    ).astype(np.float32)
                                    cur_dino_r = (
                                        self.adapter.sample_dino_at_pixels(t_global, cur_rxy_safe, (h, w))
                                        if (orig_tok_v is not None or ref_tok_v is not None)
                                        else None
                                    )
                                    if cur_dino_r is not None:
                                        cos_r_orig = (
                                            (orig_tok_v * cur_dino_r).sum(dim=-1).numpy().astype(np.float32)
                                            if orig_tok_v is not None
                                            else np.ones(len(valid_pts_idx), dtype=np.float32)
                                        )
                                        cos_r_ref = (
                                            (ref_tok_v * cur_dino_r).sum(dim=-1).numpy().astype(np.float32)
                                            if ref_tok_v is not None
                                            else cos_r_orig
                                        )
                                        cos_r_best = np.maximum(cos_r_orig, cos_r_ref)
                                        if self.cfg.tracker.enable_multi_template_memory and state.template_bank:
                                            cos_r_bank = state.max_template_cosine(
                                                cur_dino_r, subset_mask=valid_ref
                                            )
                                            if cos_r_bank is not None and len(cos_r_bank) == len(valid_pts_idx):
                                                cos_r_best = np.maximum(cos_r_best, cos_r_bank)
                                    else:
                                        cos_r_best = np.ones(len(valid_pts_idx), dtype=np.float32)

                                    co_v = (
                                        dino_cos_origin[valid_pts_idx, t_global]
                                        if dino_cos_origin is not None
                                        else np.ones(len(valid_pts_idx), dtype=np.float32)
                                    )
                                    co_v = np.where(np.isfinite(co_v), co_v, 1.0)
                                    sc_r = rsconf[:, rl_i] * np.clip(cos_r_best, 0.25, 1.0)
                                    if orig_l_i is not None:
                                        sc_o = sconf[valid_ref, orig_l_i] * np.clip(co_v, 0.10, 1.0)
                                        if self.cfg.tracker.enable_zbuf_candidate_rerank:
                                            z_sc_r = self._zbuf_surface_score(
                                                cur_rxy,
                                                rs3d[:, rl_i],
                                                local_pts_scaled[gl_i, ..., 2],
                                                poses_scaled[gl_i],
                                                tau=self.cfg.tracker.zbuf_rerank_tau,
                                            )
                                            z_sc_o = self._zbuf_surface_score(
                                                s2d[valid_ref, orig_l_i],
                                                s3d[valid_ref, orig_l_i],
                                                local_pts_scaled[gl_i, ..., 2],
                                                poses_scaled[gl_i],
                                                tau=self.cfg.tracker.zbuf_rerank_tau,
                                            )
                                            sc_r = sc_r * z_sc_r
                                            sc_o = sc_o * z_sc_o
                                        origin_override = (
                                            (svis[valid_ref, orig_l_i] >= 0.60)
                                            & (co_v >= 0.60)
                                            & (sc_o > 1.25 * sc_r)
                                        )
                                    else:
                                        origin_override = np.zeros(len(valid_pts_idx), dtype=bool)
                                    use_ref = np.isfinite(cur_rxy).all(axis=-1) & (~origin_override)
                                    if np.any(use_ref):
                                        sub_idx = valid_pts_idx[use_ref]
                                        out_2d[sub_idx, t_global] = cur_rxy[use_ref]
                                        out_vis[sub_idx, t_global] = rsvis[use_ref, rl_i]
                                        out_tconf[sub_idx, t_global] = rsconf[use_ref, rl_i]
                                        fin_r3d = np.isfinite(rs3d[use_ref, rl_i]).all(axis=-1)
                                        if np.any(fin_r3d):
                                            out_3d[sub_idx[fin_r3d], t_global] = rs3d[use_ref, rl_i][fin_r3d]

                    # Evaluate candidate refresh anchor at next chunk overlap start using FUSED outputs
                    next_ov_offset = max(0, len(step.new_indices) - self.cfg.window.overlap)
                    cand_t = step.new_indices[next_ov_offset]
                    cand_l = g_idx.index(cand_t)
                    cand_xy = np.clip(out_2d[pts_idx, cand_t], [0, 0], [w - 1, h - 1])
                    cand_vis = out_vis[pts_idx, cand_t]
                    cand_conf = out_tconf[pts_idx, cand_t]
                    vis_ok = (
                        (cand_vis >= self.cfg.tracker.tau_vis)
                        & (cand_conf >= self.cfg.tracker.tau_conf)
                        & np.isfinite(cand_xy).all(axis=-1)
                    )
                    if float(vis_ok.mean()) >= 0.25:
                        vis_mean = float(np.nanmean(cand_vis[vis_ok]))
                        conf_mean = float(np.nanmean(cand_conf[vis_ok]))
                        cand_xy_safe = np.where(np.isfinite(cand_xy), cand_xy, 0.0).astype(np.float32)
                        cand_dino = self.adapter.sample_dino_at_pixels(cand_t, cand_xy_safe, (h, w))
                        prev_ref_tok = refresh_dino_tokens.get(qf, state.origin_tokens)
                        if (
                            self.anchor_mgr.update_refresh_anchor(
                                qf,
                                cand_t,
                                vis_mean,
                                conf_mean,
                                origin_patch_feat=(
                                    prev_ref_tok[vis_ok] if prev_ref_tok is not None else None
                                ),
                                candidate_patch_feat=(
                                    cand_dino[vis_ok] if cand_dino is not None else None
                                ),
                            )
                            and cand_t in g_idx
                        ):
                            if cand_dino is not None:
                                refresh_dino_tokens[qf] = cand_dino
                                if self.cfg.tracker.enable_multi_template_memory:
                                    state.push_template(
                                        cand_dino,
                                        max_size=self.cfg.tracker.template_bank_size,
                                        max_sim_thresh=self.cfg.tracker.template_min_novelty_cos,
                                    )
                            p_idx_r = self.query_bank.build_neighborhood_indices(
                                torch.from_numpy(cand_xy[vis_ok]),
                                (h, w),
                                patch_size=16,
                                radius=self.cfg.asym_kv.query_patch_radius,
                            )
                            beta = self.query_bank.update_ttt_gated_refresh(
                                qf,
                                p_idx_r,
                                motion_full[cand_l],
                                chunk_geo["geometry"][cand_l],
                                temperature=self.cfg.asym_kv.ttt_gate_temperature,
                            )
                            ttt_betas.append(beta)

                refresh_track_cache.clear()
            prev_end = step.new_indices[-1] + 1
            if self.cfg.gcr.enabled or self.cfg.gcr.use_surprise_trigger:
                mid_new_s = step.new_indices[len(step.new_indices) // 2] if step.new_indices else g_idx[-1]
                mid_proto_s = self.adapter.get_frame_dino_prototype(mid_new_s)
                max_anc_cos = (
                    max(
                        (float(np.clip(np.dot(mid_proto_s, v), -1.0, 1.0)) for v in self.anchor_mgr.static_prototypes.values()),
                        default=1.0,
                    )
                    if (mid_proto_s is not None and self.anchor_mgr.static_prototypes)
                    else 1.0
                )
                surprise_ema = compute_geometric_surprise(
                    align_stats.get("median_residual", 0.0),
                    sim3.scale,
                    max_anc_cos,
                    prev_surprise=surprise_ema,
                    momentum=self.cfg.gcr.surprise_momentum,
                )

            basin_closed_this_chunk = False
            if self.cfg.gcr.enabled and self.cfg.gcr.enable_hierarchical_basins and chunk_idx > basin_start_chunk:
                thresh_ws = float(self.cfg.gcr.max_submap_diag_depth_ratio)
                cur_basin_ratio = _workspace_diag_ratio(basin_start_frame, prev_end) if thresh_ws > 0.0 else 0.0
                exceeded_ws = thresh_ws > 0.0 and cur_basin_ratio > thresh_ws
                if exceeded_ws:
                    if basin_exceed_streak == 0:
                        basin_first_exceed_chunk = chunk_idx
                        basin_first_exceed_end = prev_chunk_end
                    basin_exceed_streak += 1
                else:
                    basin_exceed_streak = 0
                    basin_first_exceed_chunk = -1
                    basin_first_exceed_end = 0
                exit_confirmed = (
                    exceeded_ws
                    if num_basins > 1
                    else (basin_exceed_streak >= max(1, int(self.cfg.gcr.basin_exit_confirm_chunks)))
                )
                exceeded_cap = (
                    num_basins > 1
                    and int(self.cfg.gcr.basin_max_chunks) > 0
                    and (chunk_idx - basin_start_chunk) >= int(self.cfg.gcr.basin_max_chunks)
                )
                if exit_confirmed or exceeded_cap:
                    basin_closed_this_chunk = True
                    use_first_cut = (
                        num_basins == 1
                        and exit_confirmed
                        and basin_first_exceed_chunk > basin_start_chunk
                        and basin_first_exceed_end > max(basin_start_frame, basin_collar_end) + 1
                    )
                    close_chunk = basin_first_exceed_chunk if use_first_cut else chunk_idx
                    close_end = basin_first_exceed_end if use_first_cut else prev_chunk_end
                    basin_exceed_streak = 0
                    basin_first_exceed_chunk = -1
                    basin_first_exceed_end = 0
                    closed_chunks = close_chunk - basin_start_chunk
                    if (
                        closed_chunks >= int(self.cfg.gcr.basin_min_chunks)
                        and close_end > max(basin_start_frame, basin_collar_end) + 1
                    ):
                        r_frames_b = _select_basin_keyframes(basin_start_frame, basin_collar_end, close_end)
                        gcr_res_b = self._run_bidirectional_gcr(
                            images_cpu=images_cpu,
                            recon_frames=r_frames_b,
                            committed_end=close_end,
                            global_poses=global_poses,
                            global_local_pts=global_local_pts,
                            global_world_pts=global_world_pts,
                            global_conf=global_conf,
                            global_dyn=global_dyn,
                            chunk_keyframes=chunk_keyframes,
                            out_3d=out_3d,
                            ref_3d=ref_3d,
                            height=h,
                            width=w,
                            use_static_bank=use_static_bank,
                            origin_3d=origin_3d,
                            start_frame=basin_start_frame,
                            frame_scales=frame_scales,
                            collar_end=basin_collar_end,
                            is_multi_basin=True,
                        )
                        if gcr_res_b.get("applied", 0.0) > 0.5:
                            for k_in in range(basin_start_chunk, close_chunk - 1):
                                reconsolidated_intra_edges.add(k_in)
                            _sync_chunk_graph_after_gcr(gcr_res_b, close_end)
                            tail_chunks = list(range(close_chunk, chunk_idx + 1))
                            dt_tail_b = gcr_res_b.get("tail_delta")
                            if isinstance(dt_tail_b, Sim3Transform):
                                _carry_forward_tail_after_basin(dt_tail_b, close_end, prev_end, tail_chunks)
                            else:
                                b_deltas = gcr_res_b.get("deltas")
                                if isinstance(b_deltas, list) and b_deltas:
                                    _carry_forward_tail_after_basin(b_deltas[-1], close_end, prev_end, tail_chunks)
                            last_gcr_chunk = close_chunk - 1
                            gcr_count += 1
                            basin_gcr_applied += 1
                        else:
                            if gcr_res_b.get("skipped_global_covis", 0.0) > 0.5:
                                gcr_skipped_global_covis += 1
                            if gcr_res_b.get("rejected_rpe_guard", 0.0) > 0.5:
                                gcr_rejected_rpe_guard += 1
                    num_basins += 1
                    basin_collar_end = close_end
                    basin_start_frame = max(0, close_end - int(self.cfg.gcr.basin_overlap_frames))
                    basin_start_chunk = close_chunk
                    if (
                        self.latent_adapter is not None
                        and latent_state is not None
                        and self.cfg.latent_adapter.reset_on_basin_close
                    ):
                        blend = float(self.cfg.latent_adapter.basin_reset_blend)
                        latent_state = self.latent_adapter.reset_state(latent_state, blend=blend).detach()
                        if blend >= 0.999:
                            latent_has_memory = False
                        latent_basin_resets += 1

            # Level 2: Inter-Basin Frozen-Pi4 Loop-Closure Subwindow verification (runs AFTER Level 1 basin closure)
            allow_online_loop = (
                (not self.cfg.sim3.loop_require_regime2)
                or (not self.cfg.gcr.enabled)
                or _in_regime2_workspace(prev_end)
            )
            if (
                new_local
                and self.cfg.sim3.enable_loop_subwindow_pgo
                and allow_online_loop
                and chunk_idx >= int(self.cfg.sim3.loop_subwindow_min_chunk_gap)
                and (chunk_idx - last_loop_chunk) >= int(self.cfg.sim3.loop_subwindow_cooldown_chunks)
                and num_loop_edges < int(self.cfg.sim3.loop_max_total_edges)
            ):
                med_c_step_online = _median_chunk_step_now() if self.cfg.sim3.pcm_scale_invariant_arc else 8.0
                max_cand_gpu = max(1, int(self.cfg.sim3.loop_max_candidates_per_chunk))
                use_geo_pregate = (
                    self.cfg.sim3.loop_spatial_radius_ratio > 0.0
                    or self.cfg.sim3.loop_max_odom_heading_deg > 0.0
                )
                query_hits = (
                    max(len(self.anchor_mgr.chunk_place_protos), max_cand_gpu * 8)
                    if use_geo_pregate
                    else max_cand_gpu
                )
                loop_hits = self.anchor_mgr.retrieve_loop_chunks(
                    chunk_place_protos_now,
                    current_chunk_idx=chunk_idx,
                    min_chunk_gap=int(self.cfg.sim3.loop_subwindow_min_chunk_gap),
                    cos_thresh=float(self.cfg.sim3.loop_subwindow_cos_thresh),
                    max_hits=query_hits,
                    use_max_sim=bool(self.cfg.sim3.loop_use_max_proto_sim),
                    cur_pyramids=chunk_place_pyramids_now,
                    use_pyramid=bool(self.cfg.sim3.loop_use_spatial_pyramid_retrieval),
                    stratified=bool(self.cfg.sim3.loop_stratified_candidate_selection) and (not use_geo_pregate),
                )
                # When geo pre-gate is active, evaluate stratified candidates among geometrically plausible hits
                tried_this_chunk = 0
                long_span_gap_c = max(24, int(chunk_idx) // 3)
                passed_pregate: List[Tuple[int, float, float, bool]] = []
                for src_c, cos_s in loop_hits:
                    src_flist = chunk_frames_map.get(src_c, [])
                    dst_flist = chunk_frames_map.get(chunk_idx, [])
                    best_head_deg = 0.0
                    is_wide_h = False
                    if use_geo_pregate and src_flist and dst_flist:
                        sf_m = src_flist[len(src_flist) // 2]
                        df_m = dst_flist[len(dst_flist) // 2]
                        sh_src = shadow_deltas[src_c] if (shadow_deltas and 0 <= src_c < len(shadow_deltas)) else None
                        sh_dst = shadow_deltas[-1] if shadow_deltas else None
                        if self.cfg.sim3.loop_max_odom_heading_deg > 0.0:
                            r_src = global_poses[sf_m, :3, :3].astype(np.float64)
                            r_dst = global_poses[df_m, :3, :3].astype(np.float64)
                            tr_h = float(np.clip((np.trace(r_src.T @ r_dst) - 1.0) * 0.5, -1.0, 1.0))
                            best_head_deg = float(np.degrees(np.arccos(tr_h)))
                            if sh_src is not None and sh_dst is not None:
                                r_s_sh = sh_src.rotation @ r_src
                                r_d_sh = sh_dst.rotation @ r_dst
                                tr_hs = float(np.clip((np.trace(r_s_sh.T @ r_d_sh) - 1.0) * 0.5, -1.0, 1.0))
                                best_head_deg = min(best_head_deg, float(np.degrees(np.arccos(tr_hs))))
                            head_allow = float(self.cfg.sim3.loop_max_odom_heading_deg)
                            if self.cfg.sim3.loop_enable_patch_reproj_verify:
                                head_allow = max(head_allow, float(self.cfg.sim3.loop_wide_heading_deg))
                            if best_head_deg > head_allow:
                                loop_skipped_radius += 1
                                continue
                            is_wide_h = best_head_deg > float(self.cfg.sim3.loop_max_odom_heading_deg)
                        if self.cfg.sim3.loop_spatial_radius_ratio > 0.0:
                            lo_f, hi_f = min(sf_m, df_m), max(sf_m, df_m)
                            c_path = global_poses[lo_f : hi_f + 1, :3, 3].astype(np.float64)
                            path_l = float(np.linalg.norm(np.diff(c_path, axis=0), axis=1).sum()) if len(c_path) > 1 else 0.0
                            p_src_raw = global_poses[sf_m, :3, 3].astype(np.float64)
                            p_dst_raw = global_poses[df_m, :3, 3].astype(np.float64)
                            d_cur = float(np.linalg.norm(p_dst_raw - p_src_raw))
                            rad_floor = (
                                0.5 * med_c_step_online if self.cfg.sim3.pcm_scale_invariant_arc else 4.0
                            )
                            max_rad = max(float(self.cfg.sim3.loop_spatial_radius_ratio) * path_l, rad_floor)
                            rad_ok = d_cur <= max_rad
                            if not rad_ok and sh_src is not None and sh_dst is not None:
                                p_src_sh = sh_src.apply_points(p_src_raw[None, :])[0]
                                p_dst_sh = sh_dst.apply_points(p_dst_raw[None, :])[0]
                                rad_ok = float(np.linalg.norm(p_dst_sh - p_src_sh)) <= max_rad
                            if not rad_ok:
                                loop_skipped_radius += 1
                                continue
                    passed_pregate.append((src_c, cos_s, best_head_deg, is_wide_h))
                    if not self.cfg.sim3.loop_stratified_candidate_selection and len(passed_pregate) >= max_cand_gpu:
                        break

                if self.cfg.sim3.loop_stratified_candidate_selection and len(passed_pregate) > max_cand_gpu:
                    long_pg = [item for item in passed_pregate if (chunk_idx - item[0]) >= long_span_gap_c]
                    long_q = max(1, max_cand_gpu // 2) if long_pg else 0
                    chosen_pg = list(long_pg[:long_q])
                    chosen_ids = {item[0] for item in chosen_pg}
                    for item in passed_pregate:
                        if len(chosen_pg) >= max_cand_gpu:
                            break
                        if item[0] not in chosen_ids:
                            chosen_pg.append(item)
                            chosen_ids.add(item[0])
                    passed_pregate = chosen_pg
                else:
                    passed_pregate = passed_pregate[:max_cand_gpu]

                for src_c, cos_s, best_head_deg, is_wide_h in passed_pregate:
                    if num_loop_edges >= int(self.cfg.sim3.loop_max_total_edges):
                        break
                    if tried_this_chunk >= max_cand_gpu:
                        break
                    src_flist = chunk_frames_map.get(src_c, [])
                    dst_flist = chunk_frames_map.get(chunk_idx, [])
                    tried_this_chunk += 1
                    loop_candidates_tried += 1
                    sh_src_v = shadow_deltas[src_c] if (shadow_deltas and 0 <= src_c < len(shadow_deltas)) else None
                    sh_dst_v = shadow_deltas[-1] if shadow_deltas else None
                    loop_edge = self._verify_loop_closure_subwindow(
                        images_cpu=images_cpu,
                        src_chunk=src_c,
                        dst_chunk=chunk_idx,
                        src_frames=src_flist,
                        dst_frames=dst_flist,
                        global_poses=global_poses,
                        global_local_pts=global_local_pts,
                        global_conf=global_conf,
                        global_dyn=global_dyn,
                        chunk_sim3_init=chunk_sim3_init,
                        frame_scales=frame_scales,
                        shadow_corr_src=sh_src_v,
                        shadow_corr_dst=sh_dst_v,
                        proto_max_cos=float(cos_s),
                        proto_mean_cos=float(cos_s),
                        odom_heading_deg=float(best_head_deg),
                        is_wide_heading=bool(is_wide_h),
                        reject_stats=loop_reject_stats,
                    )
                    if loop_edge is not None:
                        pose_graph_edges.append(loop_edge)
                        num_loop_edges += 1
                        last_loop_chunk = chunk_idx

                # Read-Only Shadow Cascaded Arc-PCM PGO: maintains a drift-corrected shadow trajectory
                if (
                    self.cfg.sim3.enable_online_incremental_pgo
                    and self.cfg.sim3.enable_pcm_loop_filter
                    and chunk_idx >= 3
                    and (chunk_idx - last_online_pgo_chunk) >= int(self.cfg.sim3.online_pgo_min_chunk_gap)
                    and (num_loop_edges - last_online_pgo_loops) >= int(self.cfg.sim3.online_pgo_min_new_loops)
                ):
                    seq_e_on = [e for e in pose_graph_edges if abs(e.dst - e.src) == 1]
                    raw_l_on = [e for e in pose_graph_edges if abs(e.dst - e.src) > 1]
                    n_now = len(chunk_sim3_init)
                    ch_c_on = [
                        global_poses[chunk_keyframes[k], :3, 3].astype(np.float64)
                        if k in chunk_keyframes and 0 <= chunk_keyframes[k] < prev_end
                        else np.asarray(chunk_sim3_init[k].translation, dtype=np.float64)
                        for k in range(n_now)
                    ]
                    opt_on, kept_on, _pg_on_stats, safe_on, _rsn_on, _sf_on = self._solve_pcm_and_pgo(
                        chunk_sim3_init=chunk_sim3_init,
                        seq_edges=seq_e_on,
                        raw_loops=raw_l_on,
                        chunk_centers=ch_c_on,
                        min_req_loops=max(2, int(self.cfg.sim3.pcm_min_clique_size)),
                    )
                    if safe_on and len(kept_on) >= max(2, int(self.cfg.sim3.pcm_min_clique_size)) and len(kept_on) > last_online_pgo_kept:
                        shadow_deltas = [opt_on[k].compose(chunk_sim3_init[k].inverse()) for k in range(n_now)]
                        online_pgo_triggers += 1
                        last_online_pgo_chunk = chunk_idx
                        last_online_pgo_loops = num_loop_edges
                        last_online_pgo_kept = len(kept_on)

            if (
                self.cfg.gcr.enabled
                and not basin_closed_this_chunk
                and (not self.cfg.gcr.enable_hierarchical_basins or num_basins == 1)
                and chunk_idx >= self.cfg.gcr.min_chunks_to_trigger
                and (chunk_idx - last_gcr_chunk) >= self.cfg.gcr.min_gap_chunks
            ):
                periodic_hit = (
                    last_gcr_chunk < 0
                    or (chunk_idx - last_gcr_chunk) >= self.cfg.gcr.interval_chunks
                )
                surprise_hit = self.cfg.gcr.use_surprise_trigger and (
                    surprise_ema >= float(self.cfg.gcr.surprise_thresh)
                )
                loop_hit = False
                if not periodic_hit and not surprise_hit and step.new_indices:
                    if self.cfg.sim3.enable_triplet_loop_check and len(step.new_indices) >= 3:
                        triplet_protos = [
                            self.adapter.get_frame_dino_prototype(step.new_indices[p])
                            for p in (0, len(step.new_indices) // 2, len(step.new_indices) - 1)
                        ]
                        loop_hit = bool(
                            self.anchor_mgr.detect_loop_anchors_triplet(
                                triplet_protos,
                                current_chunk_idx=chunk_idx,
                                min_chunk_gap=2,
                                cos_thresh=self.cfg.gcr.loop_cos_thresh,
                            )
                        )
                    else:
                        mid_new = step.new_indices[len(step.new_indices) // 2]
                        cur_proto = self.adapter.get_frame_dino_prototype(mid_new)
                        loop_hit = bool(
                            self.anchor_mgr.detect_loop_anchors(
                                cur_proto,
                                current_chunk_idx=chunk_idx,
                                min_chunk_gap=2,
                                cos_thresh=self.cfg.gcr.loop_cos_thresh,
                            )
                        )
                if periodic_hit or loop_hit or surprise_hit:
                    sub_span = int(self.cfg.gcr.max_submap_span_frames)
                    sub_start = max(0, prev_end - sub_span) if (sub_span > 0 and prev_end > sub_span) else 0
                    r_frames = self._select_gcr_keyframes(
                        chunk_keyframes,
                        self.cfg.gcr.max_keyframes,
                        committed_end=prev_end,
                        global_dyn=global_dyn,
                        global_conf=global_conf,
                        global_poses=global_poses,
                        images_cpu=images_cpu,
                        start_frame=sub_start,
                    )
                    gcr_res = self._run_bidirectional_gcr(
                        images_cpu=images_cpu,
                        recon_frames=r_frames,
                        committed_end=prev_end,
                        global_poses=global_poses,
                        global_local_pts=global_local_pts,
                        global_world_pts=global_world_pts,
                        global_conf=global_conf,
                        global_dyn=global_dyn,
                        chunk_keyframes=chunk_keyframes,
                        out_3d=out_3d,
                        ref_3d=ref_3d,
                        height=h,
                        width=w,
                        use_static_bank=use_static_bank,
                        origin_3d=origin_3d,
                        start_frame=sub_start,
                        frame_scales=frame_scales,
                    )
                    if gcr_res.get("applied", 0.0) > 0.5:
                        _sync_chunk_graph_after_gcr(gcr_res, prev_end)
                        last_gcr_chunk = chunk_idx
                        gcr_count += 1
                        if sub_start == 0:
                            final_gcr_applied = True
                    else:
                        if gcr_res.get("skipped_global_covis", 0.0) > 0.5:
                            gcr_skipped_global_covis += 1
                        if gcr_res.get("rejected_rpe_guard", 0.0) > 0.5:
                            gcr_rejected_rpe_guard += 1

            cursor = prev_end
            chunk_idx += 1

        if (
            self.cfg.gcr.enabled
            and self.cfg.gcr.final_pass
            and self.cfg.gcr.enable_hierarchical_basins
            and num_basins > 1
        ):
            rem_chunks = chunk_idx - basin_start_chunk
            if (
                rem_chunks >= int(self.cfg.gcr.basin_min_chunks)
                and t_len > max(basin_start_frame, basin_collar_end) + 1
            ):
                r_frames_last = _select_basin_keyframes(basin_start_frame, basin_collar_end, t_len)
                gcr_res_last = self._run_bidirectional_gcr(
                    images_cpu=images_cpu,
                    recon_frames=r_frames_last,
                    committed_end=t_len,
                    global_poses=global_poses,
                    global_local_pts=global_local_pts,
                    global_world_pts=global_world_pts,
                    global_conf=global_conf,
                    global_dyn=global_dyn,
                    chunk_keyframes=chunk_keyframes,
                    out_3d=out_3d,
                    ref_3d=ref_3d,
                    height=h,
                    width=w,
                    use_static_bank=use_static_bank,
                    origin_3d=origin_3d,
                    start_frame=basin_start_frame,
                    frame_scales=frame_scales,
                    collar_end=basin_collar_end,
                    is_multi_basin=True,
                )
                if gcr_res_last.get("applied", 0.0) > 0.5:
                    for k_in in range(basin_start_chunk, chunk_idx - 1):
                        reconsolidated_intra_edges.add(k_in)
                    _sync_chunk_graph_after_gcr(gcr_res_last, t_len)
                    gcr_count += 1
                    basin_gcr_applied += 1
                else:
                    if gcr_res_last.get("skipped_global_covis", 0.0) > 0.5:
                        gcr_skipped_global_covis += 1
                    if gcr_res_last.get("rejected_rpe_guard", 0.0) > 0.5:
                        gcr_rejected_rpe_guard += 1
        elif (
            self.cfg.gcr.enabled
            and self.cfg.gcr.final_pass
            and chunk_idx >= self.cfg.gcr.min_chunks_to_trigger
            and (chunk_idx - 1) > last_gcr_chunk
        ):
            sub_span = int(self.cfg.gcr.max_submap_span_frames)
            sub_start = max(0, t_len - sub_span) if (sub_span > 0 and t_len > sub_span) else 0
            r_frames = self._select_gcr_keyframes(
                chunk_keyframes,
                self.cfg.gcr.max_keyframes,
                committed_end=t_len,
                global_dyn=global_dyn,
                global_conf=global_conf,
                global_poses=global_poses,
                images_cpu=images_cpu,
                start_frame=sub_start,
            )
            gcr_res = self._run_bidirectional_gcr(
                images_cpu=images_cpu,
                recon_frames=r_frames,
                committed_end=t_len,
                global_poses=global_poses,
                global_local_pts=global_local_pts,
                global_world_pts=global_world_pts,
                global_conf=global_conf,
                global_dyn=global_dyn,
                chunk_keyframes=chunk_keyframes,
                out_3d=out_3d,
                ref_3d=ref_3d,
                height=h,
                width=w,
                use_static_bank=use_static_bank,
                origin_3d=origin_3d,
                start_frame=sub_start,
                frame_scales=frame_scales,
            )
            if gcr_res.get("applied", 0.0) > 0.5:
                _sync_chunk_graph_after_gcr(gcr_res, t_len)
                gcr_count += 1
                if sub_start == 0:
                    final_gcr_applied = True
            else:
                if gcr_res.get("skipped_global_covis", 0.0) > 0.5:
                    gcr_skipped_global_covis += 1
                if gcr_res.get("rejected_rpe_guard", 0.0) > 0.5:
                    gcr_rejected_rpe_guard += 1

        # 5. Global Sim(3) Pose-Graph Optimization over PCM-verified loop-closed chunks
        pg_stats: Dict[str, float] = {"init_cost": 0.0, "final_cost": 0.0, "iters": 0.0, "gnc_inlier_loops": 0.0}
        skip_pgo_for_gcr = bool(self.cfg.sim3.loop_skip_when_gcr_applied) and final_gcr_applied
        want_pgo = (
            (self.cfg.sim3.enable_pose_graph_opt or self.cfg.sim3.enable_loop_subwindow_pgo)
            and not skip_pgo_for_gcr
        )
        seq_edges = [e for e in pose_graph_edges if abs(e.dst - e.src) == 1]
        raw_loops = [e for e in pose_graph_edges if abs(e.dst - e.src) > 1]
        if skip_pgo_for_gcr:
            pgo_rejected_reason = "skipped_global_gcr"
            pcm_kept_edges = 0
        elif want_pgo and num_loop_edges > 0 and chunk_idx >= 3:
            ch_centers = [
                global_poses[chunk_keyframes[k], :3, 3].astype(np.float64)
                if k in chunk_keyframes and 0 <= chunk_keyframes[k] < t_len
                else np.asarray(chunk_sim3_init[k].translation, dtype=np.float64)
                for k in range(len(chunk_sim3_init))
            ]
            opt_nodes, kept_loops, pg_stats, pgo_safe, pgo_reason, pgo_safe_stats = self._solve_pcm_and_pgo(
                chunk_sim3_init=chunk_sim3_init,
                seq_edges=seq_edges,
                raw_loops=raw_loops,
                chunk_centers=ch_centers,
                min_req_loops=1,
            )
            pcm_kept_edges = len(kept_loops)
            loop_max_span_kept = int(pgo_safe_stats.get("max_span_kept", 0.0))
            pgo_rejected_reason = pgo_reason
            if pgo_safe and pcm_kept_edges > 0:
                if self.cfg.sim3.enable_loop_subwindow_pgo:
                    # Smooth ray-invariant trajectory warp anchored at every chunk keyframe (zero seam jumps)
                    pg_kfs: List[int] = []
                    pg_tgts: List[np.ndarray] = []
                    pg_scales: List[float] = []
                    for k in range(chunk_idx):
                        kf = chunk_keyframes.get(k)
                        if kf is None or not (0 <= kf < t_len):
                            continue
                        delta_k = opt_nodes[k].compose(chunk_sim3_init[k].inverse())
                        pg_kfs.append(int(kf))
                        pg_tgts.append(delta_k.apply_camera_poses(global_poses[kf]))
                        pg_scales.append(float(delta_k.scale))
                    if len(pg_kfs) >= 2:
                        new_poses, scales_pf, deltas_pf = warp_trajectory_to_keyframe_poses(
                            global_poses, pg_kfs, np.stack(pg_tgts, axis=0), pg_scales
                        )
                        global_poses[:] = new_poses.astype(np.float32)
                        for t in range(t_len):
                            dt = deltas_pf[t]
                            if frame_scales is not None:
                                frame_scales[t] *= float(scales_pf[t])
                            else:
                                global_local_pts[t] = (global_local_pts[t] * float(scales_pf[t])).astype(np.float32)
                            if out_3d is not None:
                                fin = np.isfinite(out_3d[:, t]).all(axis=-1)
                                if np.any(fin):
                                    out_3d[fin, t] = dt.apply_points(out_3d[fin, t]).astype(np.float32)
                            if ref_3d is not None:
                                rfin = np.isfinite(ref_3d[:, t]).all(axis=-1)
                                if np.any(rfin):
                                    ref_3d[rfin, t] = dt.apply_points(ref_3d[rfin, t]).astype(np.float32)
                            if origin_3d is not None:
                                ofin = np.isfinite(origin_3d[:, t]).all(axis=-1)
                                if np.any(ofin):
                                    origin_3d[ofin, t] = dt.apply_points(origin_3d[ofin, t]).astype(np.float32)
                        pgo_applied = True
                        pgo_rejected_reason = "ok"
                    else:
                        pgo_rejected_reason = "insufficient_keyframes"
                else:
                    for k in range(chunk_idx):
                        f_mask = chunk_frame_owner == k
                        if not np.any(f_mask):
                            continue
                        delta_k = opt_nodes[k].compose(chunk_sim3_init[k].inverse())
                        global_poses[f_mask] = delta_k.apply_camera_poses(global_poses[f_mask]).astype(np.float32)
                        global_world_pts[f_mask] = delta_k.apply_points(global_world_pts[f_mask]).astype(np.float32)
                        if frame_scales is not None:
                            frame_scales[f_mask] *= float(delta_k.scale)
                        else:
                            global_local_pts[f_mask] = (global_local_pts[f_mask] * float(delta_k.scale)).astype(np.float32)
                        if out_3d is not None:
                            out_3d[:, f_mask] = delta_k.apply_points(out_3d[:, f_mask]).astype(np.float32)
                        if ref_3d is not None:
                            ref_3d[:, f_mask] = delta_k.apply_points(ref_3d[:, f_mask]).astype(np.float32)
                        if origin_3d is not None:
                            origin_3d[:, f_mask] = delta_k.apply_points(origin_3d[:, f_mask]).astype(np.float32)
                    pgo_applied = True
                    pgo_rejected_reason = "ok"
        else:
            pcm_kept_edges = 0
            loop_max_span_kept = 0
            pgo_rejected_reason = "no_loops" if num_loop_edges == 0 else "pgo_disabled"

        # Materialize lazy per-frame scale multipliers once (avoids 10+ full memmap rewrites during GCR)
        if frame_scales is not None:
            for t in range(t_len):
                sf = float(frame_scales[t])
                if abs(sf - 1.0) > 1e-6:
                    global_local_pts[t] = (global_local_pts[t] * sf).astype(np.float32)
                    frame_scales[t] = 1.0

        # Anchor world coordinates to Camera Frame 0 (Identity) for consistent 3D tracking & Tier-2 SSM
        if origin_3d is not None:
            _, origin_3d, _, _ = canonicalize_world_to_frame0(
                global_poses.copy(), tracks_3d=origin_3d, ref_tracks_3d=None, world_pts=None
            )
        global_poses, out_3d, ref_3d, _ = canonicalize_world_to_frame0(
            global_poses,
            tracks_3d=out_3d,
            ref_tracks_3d=ref_3d,
            world_pts=None,
        )
        pre_tier2_vis = out_vis.copy() if out_vis is not None else None
        original_tier1_tracks = out_3d
        surface_stats = None
        if (self.cfg.tracker.use_target_surface_anchor and out_3d is not None
                and origin_3d is not None and ref_3d is not None):
            out_3d, surface_stats = select_surface_tracks(
                out_3d, origin_3d, ref_3d, query_frames, global_poses,
                global_local_pts, global_conf, self._estimate_pinhole_from_local_pts,
            )

        focal_stats = None
        if (
            self.cfg.tracker.stabilize_shared_focal
            and has_tracks
            and out_2d is not None
            and out_3d is not None
        ):
            out_3d, focal_stats = stabilize_tracks_shared_focal(
                tracks_2d=out_2d,
                tracks_3d=out_3d,
                camera_poses=global_poses,
                local_points=global_local_pts,
                dynamic_mask=global_dyn,
                confidence=global_conf,
                query_frames=query_frames,
                tau_motion=self.cfg.sim3.tau_motion,
            )

        # 6. Tier 2 Cross-Chunk Parallel-Scan 3D N2N SSM + Z-Buffer Refiner
        if (
            (self.cfg.tracker.po_static_visibility or (self.cfg.ssm_refiner.enabled and self.ssm_refiner is not None))
            and has_tracks
            and out_2d is not None
            and out_3d is not None
            and out_vis is not None
            and out_tconf is not None
        ):
            alt_anchor_3d = ref_3d
            # The frozen PO readout was fit on the unmodified Tier-1 candidate pair.
            feature_tracks = original_tier1_tracks if self.cfg.tracker.po_static_visibility else out_3d
            use_anchor_pair = self.cfg.tracker.po_static_visibility or self.cfg.ssm_refiner.use_propagated_zbuf
            if use_anchor_pair and origin_3d is not None and ref_3d is not None:
                # Provide the genuinely distinct alternative anchor whenever refresh overwrote out_3d
                diff_r = np.linalg.norm(
                    np.nan_to_num(ref_3d, nan=0.0) - np.nan_to_num(feature_tracks, nan=0.0), axis=-1
                )
                use_orig_as_alt = (diff_r < 1e-4) & np.isfinite(origin_3d).all(axis=-1)
                alt_anchor_3d = np.where(use_orig_as_alt[..., None], origin_3d, ref_3d)
            refined_tracks, out_vis = self._apply_tier2_refiner(
                out_2d=out_2d,
                out_3d=feature_tracks,
                ref_3d=alt_anchor_3d,
                out_vis=out_vis,
                out_tconf=out_tconf,
                global_poses=global_poses,
                global_local_pts=global_local_pts,
                global_conf=global_conf,
                seam_flags=seam_flags,
                query_frames=query_frames,
                dino_cos_origin=dino_cos_origin,
                dino_cos_refresh=dino_cos_refresh,
            )
            if not self.cfg.tracker.po_static_visibility:
                out_3d = refined_tracks

        elapsed = time.perf_counter() - t0
        extra: Dict[str, object] = {
            "num_loop_edges": num_loop_edges,
            "loop_edges_pcm_kept": pcm_kept_edges,
            "loop_max_span_kept": loop_max_span_kept,
            "online_pgo_triggers": online_pgo_triggers,
            "loop_candidates_tried": loop_candidates_tried,
            "loop_skipped_radius": loop_skipped_radius,
            "loop_rejected_patch_geo": loop_reject_stats["patch_geo"],
            "loop_rejected_neural": loop_reject_stats["neural"],
            "pgo_applied": bool(pgo_applied),
            "pgo_rejected_reason": pgo_rejected_reason,
            "max_pgo_rot_deg": float(pgo_safe_stats.get("max_pgo_rot_deg", 0.0)),
            "max_pgo_log_scale": float(pgo_safe_stats.get("max_pgo_log_scale", 0.0)),
            "max_seq_rot_deg": float(pgo_safe_stats.get("max_seq_rot_deg", 0.0)),
            "max_seq_log_scale": float(pgo_safe_stats.get("max_seq_log_scale", 0.0)),
            "gnc_inlier_loops": float(pg_stats.get("gnc_inlier_loops", 0.0)),
            "pg_init_cost": pg_stats["init_cost"],
            "pg_final_cost": pg_stats["final_cost"],
            "ttt_beta_mean": float(np.mean(ttt_betas)) if ttt_betas else 1.0,
            "gcr_triggers": gcr_count,
            "gcr_skipped_global_covis": gcr_skipped_global_covis,
            "gcr_rejected_rpe_guard": gcr_rejected_rpe_guard,
            "num_basins": num_basins,
            "basin_gcr_applied": basin_gcr_applied,
            "intra_basin_stiff_edges": len(reconsolidated_intra_edges),
            "latent_basin_resets": latent_basin_resets,
            "twopass_triggers": twopass_count,
            "final_surprise": surprise_ema,
            "seam_flags": seam_flags.copy(),
        }
        if has_tracks:
            if surface_stats is not None:
                extra["target_surface_anchor"] = surface_stats
            if focal_stats is not None:
                extra["focal_stabilizer"] = focal_stats
            if dino_cos_origin is not None:
                extra["dino_cos_origin"] = dino_cos_origin
            if dino_cos_refresh is not None:
                extra["dino_cos_refresh"] = dino_cos_refresh
            if ref_3d is not None:
                extra["ref_tracks_3d"] = ref_3d
            if origin_3d is not None:
                extra["origin_tracks_3d"] = origin_3d
            if pre_tier2_vis is not None:
                extra["raw_vis"] = pre_tier2_vis

        return Streaming4DOutput(
            camera_poses=global_poses,
            depths=global_local_pts[..., 2],
            local_points=global_local_pts,
            confidence=global_conf,
            dynamic_mask=global_dyn,
            metric_scale=global_mscale,
            tracks_2d=out_2d,
            tracks_3d=out_3d,
            visibility=out_vis,
            tracking_confidence=out_tconf,
            peak_vram_gib=_peak_vram_gib(),
            elapsed_sec=elapsed,
            fps=t_len / max(elapsed, 1e-6),
            num_chunks=chunk_idx,
            extra=extra,
        )

    @torch.inference_mode()
    def _apply_tier2_refiner(
        self,
        out_2d: np.ndarray,
        out_3d: np.ndarray,
        ref_3d: Optional[np.ndarray],
        out_vis: np.ndarray,
        out_tconf: np.ndarray,
        global_poses: np.ndarray,
        global_local_pts: np.ndarray,
        global_conf: np.ndarray,
        seam_flags: np.ndarray,
        query_frames: Optional[np.ndarray] = None,
        dino_cos_origin: Optional[np.ndarray] = None,
        dino_cos_refresh: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        # Build features on CPU so huge T x H x W dense point/conf maps never blow up GPU VRAM
        t2d_cpu = torch.from_numpy(np.nan_to_num(out_2d, nan=0.0))
        raw3d_clean = np.nan_to_num(out_3d, nan=0.0)
        t3d_cpu = torch.from_numpy(raw3d_clean)
        gconf_cpu = torch.from_numpy(global_conf)
        mconf_cpu = torch.from_numpy(out_tconf)
        vis_cpu = torch.from_numpy(out_vis)
        seam_cpu = torch.from_numpy(seam_flags)
        r3d_cpu = (
            torch.from_numpy(np.where(np.isfinite(ref_3d), ref_3d, raw3d_clean))
            if ref_3d is not None
            else None
        )
        do_cpu = (
            torch.from_numpy(np.where(np.isfinite(dino_cos_origin), dino_cos_origin, out_vis))
            if dino_cos_origin is not None
            else None
        )
        dr_cpu = (
            torch.from_numpy(np.where(np.isfinite(dino_cos_refresh), dino_cos_refresh, out_tconf))
            if dino_cos_refresh is not None
            else None
        )

        if self.cfg.tracker.po_static_visibility:
            channels = tracking_visibility_channels(
                torch.nan_to_num(t2d_cpu.float(), nan=0.0), torch.nan_to_num(t3d_cpu.float(), nan=0.0),
                mconf_cpu, gconf_cpu, vis_cpu, seam_cpu,
                r3d_cpu, do_cpu, dr_cpu,
            )
            visibility = po_static_visibility_from_channels(
                out_vis, raw3d_clean, *(channel.numpy() for channel in channels)
            )
            if self.ssm_refiner is None or not self.cfg.ssm_refiner.scale_invariant_v2:
                return out_3d, visibility
            # Phase 3 (Tier-2 v2): build strictly on top of calibrated Tier-1 po_static_visibility!
            vis_cpu = torch.from_numpy(visibility.astype(np.float32))

        feat_fn = (
            build_scale_invariant_tier2_features
            if self.cfg.ssm_refiner.scale_invariant_v2
            else build_tier2_refiner_features
        )
        feats_cpu = feat_fn(
            tracks_2d=t2d_cpu,
            tracks_3d=t3d_cpu,
            camera_poses=torch.from_numpy(global_poses),
            local_points=torch.from_numpy(global_local_pts),
            mot_conf=mconf_cpu,
            geo_conf_map=gconf_cpu,
            vis_prior=vis_cpu,
            seam_flags=seam_cpu,
            query_frames=torch.from_numpy(query_frames) if query_frames is not None else None,
            refresh_tracks_3d=r3d_cpu,
            dino_cos_origin=do_cpu,
            dino_cos_refresh=dr_cpu,
            metric_scale=1.0,
            use_propagated_zbuf=self.cfg.ssm_refiner.use_propagated_zbuf,
        )
        assert self.ssm_refiner is not None
        device = next(self.ssm_refiner.parameters()).device
        pred = self.ssm_refiner.forward_streaming(
            feats_cpu,
            t3d_cpu,
            refresh_tracks_3d=r3d_cpu,
            vis_prior=vis_cpu,
            chunk_size=256,
            device=device,
        )
        return (
            pred["refined_tracks_3d"].cpu().numpy(),
            pred["visibility"].cpu().numpy(),
        )
