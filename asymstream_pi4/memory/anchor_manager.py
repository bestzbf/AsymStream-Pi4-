"""Static coordinate anchors (FrameVGGT/OVGGT hybrid) and adaptive query refresh anchor management."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..config import TrackerConfig, WindowConfig


def is_frame_geometrically_degenerate(
    world_pts: Optional[np.ndarray],
    geo_conf: Optional[np.ndarray],
    dynamic_mask: Optional[np.ndarray],
    window_cfg: WindowConfig,
) -> bool:
    """FrameVGGT-inspired check rejecting flat/low-confidence/dynamic-dominated anchor candidates."""
    if world_pts is None:
        return False
    pts = np.asarray(world_pts, dtype=np.float64).reshape(-1, 3)
    valid = np.isfinite(pts).all(axis=1)
    if geo_conf is not None:
        conf = np.asarray(geo_conf, dtype=np.float64).reshape(-1)
        valid &= conf > 0.15
    if dynamic_mask is not None:
        dyn = np.asarray(dynamic_mask, dtype=np.float64).reshape(-1)
        valid &= dyn < 0.5

    valid_ratio = float(valid.mean()) if pts.shape[0] > 0 else 0.0
    if valid_ratio < 0.15 or int(valid.sum()) < 32:
        return True

    pts_v = pts[valid]
    if pts_v.shape[0] > 2048:
        step = max(1, pts_v.shape[0] // 2048)
        pts_s = pts_v[::step][:2048]
    else:
        pts_s = pts_v

    # Depth / radial extent span check (p90 - p10)
    radii = np.linalg.norm(pts_s - np.median(pts_s, axis=0, keepdims=True), axis=1)
    span = float(np.quantile(radii, 0.90) - np.quantile(radii, 0.10))
    if span < float(window_cfg.anchor_min_depth_span):
        return True

    # PCA planarity score s_min / s_max
    centered = pts_s - pts_s.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1, centered.shape[0])
    evals = np.linalg.eigvalsh(cov)
    s_max = max(float(evals[-1]), 1e-8)
    s_min = max(float(evals[0]), 0.0)
    planarity = s_min / s_max
    if planarity < float(window_cfg.anchor_min_planarity):
        return True

    return False


def compute_reprojection_coverage(
    anchor_world_pts: Optional[np.ndarray],
    cur_pose_c2w: np.ndarray,
    cur_local_pts: Optional[np.ndarray],
) -> float:
    """OVGGT-inspired 3D->2D reprojection coverage from anchor world points into current frustum."""
    if anchor_world_pts is None or len(anchor_world_pts) < 16 or cur_local_pts is None:
        return 1.0

    lpts = np.asarray(cur_local_pts, dtype=np.float64).reshape(-1, 3)
    valid_l = np.isfinite(lpts).all(axis=1) & (lpts[:, 2] > 1e-4)
    if valid_l.sum() < 16:
        return 1.0

    # Derive normalized camera frustum bounds directly from Pi4 predicted local points
    ray_x = lpts[valid_l, 0] / lpts[valid_l, 2]
    ray_y = lpts[valid_l, 1] / lpts[valid_l, 2]
    x_min, x_max = float(np.quantile(ray_x, 0.01)), float(np.quantile(ray_x, 0.99))
    y_min, y_max = float(np.quantile(ray_y, 0.01)), float(np.quantile(ray_y, 0.99))

    w2c = np.linalg.inv(np.asarray(cur_pose_c2w, dtype=np.float64))
    apts = np.asarray(anchor_world_pts, dtype=np.float64)
    cam_pts = (apts @ w2c[:3, :3].T) + w2c[:3, 3]
    z = cam_pts[:, 2]
    in_front = z > 1e-4
    if not np.any(in_front):
        return 0.0

    rx = np.zeros_like(z)
    ry = np.zeros_like(z)
    rx[in_front] = cam_pts[in_front, 0] / z[in_front]
    ry[in_front] = cam_pts[in_front, 1] / z[in_front]
    inside = in_front & (rx >= x_min) & (rx <= x_max) & (ry >= y_min) & (ry <= y_max)
    return float(inside.mean())


def _sample_static_world_points(
    world_pts: Optional[np.ndarray],
    dynamic_mask: Optional[np.ndarray],
    geo_conf: Optional[np.ndarray],
    max_samples: int = 512,
) -> Optional[np.ndarray]:
    if world_pts is None:
        return None
    pts = np.asarray(world_pts, dtype=np.float64).reshape(-1, 3)
    valid = np.isfinite(pts).all(axis=1)
    if dynamic_mask is not None:
        valid &= np.asarray(dynamic_mask, dtype=np.float64).reshape(-1) < 0.4
    if geo_conf is not None:
        valid &= np.asarray(geo_conf, dtype=np.float64).reshape(-1) > 0.2
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        return None
    if len(idx) > max_samples:
        sel = np.linspace(0, len(idx) - 1, max_samples, dtype=np.int64)
        idx = idx[sel]
    return pts[idx].astype(np.float32)


@dataclass
class QueryAnchorState:
    """Tracks origin, adaptive refresh anchor, and Track-On2 multi-template appearance pool."""

    query_frame: int
    origin_frame: int
    refresh_frame: int
    origin_tokens: Optional[torch.Tensor] = None  # [N_pts, C] DINOv3 normalized patch features
    refresh_score: float = 0.0
    last_visible_frame: int = 0
    active_point_indices: List[int] = field(default_factory=list)
    template_bank: List[torch.Tensor] = field(default_factory=list)

    def push_template(
        self,
        tokens: Optional[torch.Tensor],
        max_size: int = 6,
        max_sim_thresh: float = 0.92,
    ) -> bool:
        """Append diverse view appearance template (keeping slot 0 immutable as origin)."""
        if tokens is None or tokens.numel() == 0:
            return False
        norm_tok = F.normalize(tokens.detach().float().cpu(), dim=-1)
        if not self.template_bank:
            self.template_bank.append(norm_tok)
            return True

        sims = [(t * norm_tok).sum(dim=-1).mean().item() for t in self.template_bank]
        if max(sims) >= float(max_sim_thresh):
            return False
        if len(self.template_bank) >= max(2, int(max_size)):
            self.template_bank.pop(1)  # keep slot 0 (origin) immutable
        self.template_bank.append(norm_tok)
        return True

    def max_template_cosine(
        self,
        cur_tokens: Optional[torch.Tensor],
        subset_mask: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Compute per-point max cosine similarity across stored multi-view templates."""
        if cur_tokens is None or not self.template_bank:
            return None
        cur_n = F.normalize(cur_tokens.detach().float().cpu(), dim=-1)
        mask_t = torch.as_tensor(subset_mask, dtype=torch.bool) if subset_mask is not None else None

        best: Optional[torch.Tensor] = None
        for tmpl in self.template_bank:
            t_cur = tmpl[mask_t] if (mask_t is not None and tmpl.shape[0] == mask_t.shape[0]) else tmpl
            if t_cur.shape != cur_n.shape:
                continue
            sim = (t_cur * cur_n).sum(dim=-1)
            best = sim if best is None else torch.maximum(best, sim)
        if best is None:
            return None
        return best.numpy().astype(np.float32)


def compute_geometric_surprise(
    median_residual: float,
    scale: float,
    max_anchor_cos: float,
    prev_surprise: float = 0.0,
    momentum: float = 0.60,
) -> float:
    """Titans/VideoTitans-inspired EMA geometric surprise from residual, scale jump, and view novelty."""
    res_term = min(1.0, max(0.0, float(median_residual)) / 0.15)
    scale_term = min(1.0, abs(float(np.log(max(float(scale), 1e-6)))) / 0.25)
    nov_term = min(1.0, max(0.0, 1.0 - float(max_anchor_cos)) / 0.35)
    raw = 0.45 * res_term + 0.35 * scale_term + 0.20 * nov_term
    m = float(np.clip(momentum, 0.0, 0.99))
    return float(m * float(prev_surprise) + (1.0 - m) * raw)


class AnchorManager:
    """Maintains bounded static coordinate anchors M_stat (FrameVGGT + OVGGT) & query anchors M_dyn."""

    def __init__(self, window_cfg: WindowConfig, tracker_cfg: TrackerConfig):
        self.window_cfg = window_cfg
        self.tracker_cfg = tracker_cfg
        self.static_anchors: List[int] = []
        self.static_poses: Dict[int, np.ndarray] = {}
        self.static_scores: Dict[int, float] = {}
        self.static_prototypes: Dict[int, np.ndarray] = {}
        self.static_world_samples: Dict[int, np.ndarray] = {}
        self.static_chunk_idx: Dict[int, int] = {}
        self.chunk_place_frames: Dict[int, List[int]] = {}
        self.chunk_place_protos: Dict[int, List[np.ndarray]] = {}
        self.chunk_place_pyramids: Dict[int, List[np.ndarray]] = {}
        self.query_states: Dict[int, QueryAnchorState] = {}

    def reset(self) -> None:
        self.static_anchors.clear()
        self.static_poses.clear()
        self.static_scores.clear()
        self.static_prototypes.clear()
        self.static_world_samples.clear()
        self.static_chunk_idx.clear()
        self.chunk_place_frames.clear()
        self.chunk_place_protos.clear()
        self.chunk_place_pyramids.clear()
        self.query_states.clear()

    def register_queries(
        self,
        query_frames: Sequence[int],
        origin_dino_per_frame: Optional[Dict[int, torch.Tensor]] = None,
    ) -> None:
        """Register query start frames and optional DINOv3 patch descriptors."""
        unique_q = sorted(set(int(q) for q in query_frames))
        for q in unique_q:
            if q not in self.query_states:
                pts = [i for i, qf in enumerate(query_frames) if int(qf) == q]
                feat = origin_dino_per_frame.get(q) if origin_dino_per_frame else None
                self.query_states[q] = QueryAnchorState(
                    query_frame=q,
                    origin_frame=q,
                    refresh_frame=q,
                    origin_tokens=feat,
                    refresh_score=1.0,
                    last_visible_frame=q,
                    active_point_indices=pts,
                )

    def _anchor_pair_distance(self, f1: int, f2: int) -> float:
        """Combined FrameVGGT key-prototype cosine distance + pose baseline distance."""
        p1, p2 = self.static_poses[f1][:3, 3], self.static_poses[f2][:3, 3]
        pose_d = float(np.linalg.norm(p1 - p2)) / max(float(self.window_cfg.min_anchor_pose_gap), 1e-3)
        v1 = self.static_prototypes.get(f1)
        v2 = self.static_prototypes.get(f2)
        if v1 is not None and v2 is not None:
            cos_sim = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
            proto_d = (1.0 - cos_sim) / max(float(self.window_cfg.anchor_novelty_threshold), 1e-3)
            return 0.6 * proto_d + 0.4 * pose_d
        return pose_d

    def _farthest_first_prune(self, k_max: int) -> None:
        """FrameVGGT greedy farthest-first k-center selection keeping frame 0 immutable."""
        if len(self.static_anchors) <= k_max:
            return
        pool = list(self.static_anchors)
        selected: List[int] = [0] if 0 in pool else [pool[0]]
        remaining = [f for f in pool if f != selected[0]]

        while len(selected) < k_max and remaining:
            best_f = remaining[0]
            best_score = -1.0
            for cand in remaining:
                d_min = min(self._anchor_pair_distance(cand, sel) for sel in selected)
                # Slightly weight by geometric quality score to avoid keeping low-conf frames
                q_bonus = 0.1 * self.static_scores.get(cand, 1.0)
                score = d_min + q_bonus
                if score > best_score:
                    best_score = score
                    best_f = cand
            selected.append(best_f)
            remaining.remove(best_f)

        selected_set = set(selected)
        for drop in [f for f in pool if f not in selected_set]:
            self.static_poses.pop(drop, None)
            self.static_scores.pop(drop, None)
            self.static_prototypes.pop(drop, None)
            self.static_world_samples.pop(drop, None)
            self.static_chunk_idx.pop(drop, None)
        self.static_anchors = sorted(selected)

    def update_static_anchors(
        self,
        frame_indices: Sequence[int],
        poses_world: np.ndarray,
        dynamic_masks: Optional[np.ndarray] = None,
        geo_conf: Optional[np.ndarray] = None,
        *,
        world_points: Optional[np.ndarray] = None,
        local_points: Optional[np.ndarray] = None,
        frame_prototypes: Optional[Sequence[Optional[np.ndarray]]] = None,
        chunk_idx: int = 0,
    ) -> List[int]:
        """Select up to k_static low-dynamic, complementary static anchors (FrameVGGT + OVGGT)."""
        k_max = self.window_cfg.k_static
        if k_max <= 0:
            return []

        for local_i, t in enumerate(frame_indices):
            t = int(t)
            pose = np.asarray(poses_world[local_i], dtype=np.float64)
            dyn_m = dynamic_masks[local_i] if dynamic_masks is not None else None
            conf_m = geo_conf[local_i] if geo_conf is not None else None
            wpts_m = world_points[local_i] if world_points is not None else None
            lpts_m = local_points[local_i] if local_points is not None else None
            proto_m = frame_prototypes[local_i] if frame_prototypes is not None else None

            dyn_ratio = float(np.mean(dyn_m > 0.5)) if dyn_m is not None else 0.0
            conf_mean = float(np.mean(conf_m)) if conf_m is not None else 1.0
            score = max(0.0, 1.0 - dyn_ratio) * conf_mean

            if t == 0 and 0 not in self.static_anchors:
                self.static_anchors.append(0)
                self.static_poses[0] = pose
                self.static_scores[0] = score
                self.static_chunk_idx[0] = int(chunk_idx)
                if proto_m is not None:
                    self.static_prototypes[0] = proto_m
                samp = _sample_static_world_points(wpts_m, dyn_m, conf_m)
                if samp is not None:
                    self.static_world_samples[0] = samp
                continue

            if dyn_ratio > self.window_cfg.tau_static_frame:
                continue

            if is_frame_geometrically_degenerate(wpts_m, conf_m, dyn_m, self.window_cfg):
                continue

            min_pose_dist = min(
                (float(np.linalg.norm(pose[:3, 3] - p[:3, 3])) for p in self.static_poses.values()),
                default=float("inf"),
            )
            min_proto_dist = float("inf")
            if proto_m is not None and self.static_prototypes:
                min_proto_dist = min(
                    1.0 - float(np.clip(np.dot(proto_m, v), -1.0, 1.0))
                    for v in self.static_prototypes.values()
                )

            low_coverage = False
            if lpts_m is not None and self.static_anchors:
                last_anchor = max(self.static_anchors)
                a_pts = self.static_world_samples.get(last_anchor)
                if a_pts is not None:
                    cov = compute_reprojection_coverage(a_pts, pose, lpts_m)
                    low_coverage = cov < float(self.window_cfg.anchor_coverage_threshold)

            last_t = max(self.static_anchors) if self.static_anchors else -999999
            gap_triggered = (t - last_t) >= int(self.window_cfg.max_anchor_gap_frames)

            promote = (
                min_pose_dist >= self.window_cfg.min_anchor_pose_gap
                or (proto_m is not None and min_proto_dist >= self.window_cfg.anchor_novelty_threshold)
                or low_coverage
                or gap_triggered
            )
            if not promote:
                continue

            if t not in self.static_anchors:
                self.static_anchors.append(t)
                self.static_poses[t] = pose
                self.static_scores[t] = score
                self.static_chunk_idx[t] = int(chunk_idx)
                if proto_m is not None:
                    self.static_prototypes[t] = proto_m
                samp = _sample_static_world_points(wpts_m, dyn_m, conf_m)
                if samp is not None:
                    self.static_world_samples[t] = samp
                if len(self.static_anchors) > k_max:
                    self._farthest_first_prune(k_max)

        self.static_anchors.sort()
        return list(self.static_anchors)

    def detect_loop_anchors(
        self,
        frame_proto: Optional[np.ndarray],
        current_chunk_idx: int,
        min_chunk_gap: int = 2,
        cos_thresh: float = 0.80,
    ) -> List[Tuple[int, int, float]]:
        """Identify static anchors from earlier chunks whose DINOv3 prototype matches current view."""
        if frame_proto is None or not self.static_prototypes:
            return []
        hits: List[Tuple[int, int, float]] = []
        for anc_f in self.static_anchors:
            src_chunk = self.static_chunk_idx.get(anc_f, 0)
            if current_chunk_idx - src_chunk < min_chunk_gap:
                continue
            v = self.static_prototypes.get(anc_f)
            if v is None:
                continue
            cos_sim = float(np.clip(np.dot(frame_proto, v), -1.0, 1.0))
            if cos_sim >= cos_thresh:
                hits.append((anc_f, src_chunk, cos_sim))
        hits.sort(key=lambda x: -x[2])
        return hits

    def detect_loop_anchors_triplet(
        self,
        triplet_protos: Sequence[Optional[np.ndarray]],
        current_chunk_idx: int,
        min_chunk_gap: int = 2,
        cos_thresh: float = 0.80,
    ) -> List[Tuple[int, int, float]]:
        """SALAD sequence-consistent triplet loop verification across 3 consecutive keyframes."""
        valid_protos = [p for p in triplet_protos if p is not None]
        if not valid_protos or not self.static_prototypes:
            return []
        hits: List[Tuple[int, int, float]] = []
        min_member_thresh = max(0.0, float(cos_thresh) - 0.08)
        for anc_f in self.static_anchors:
            src_chunk = self.static_chunk_idx.get(anc_f, 0)
            if current_chunk_idx - src_chunk < min_chunk_gap:
                continue
            v = self.static_prototypes.get(anc_f)
            if v is None:
                continue
            sims = [float(np.clip(np.dot(p, v), -1.0, 1.0)) for p in valid_protos]
            mean_sim = float(np.mean(sims))
            min_sim = float(np.min(sims))
            if mean_sim >= cos_thresh and min_sim >= min_member_thresh:
                hits.append((anc_f, src_chunk, mean_sim))
        hits.sort(key=lambda x: -x[2])
        return hits

    def record_chunk_place(
        self,
        chunk_idx: int,
        frames: Sequence[int],
        protos: Sequence[Optional[np.ndarray]],
        pyramid_protos: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> None:
        """Archive lightweight 1D (+ optional 2x2 spatial pyramid) DINOv3 descriptors per chunk."""
        valid_f: List[int] = []
        valid_p: List[np.ndarray] = []
        valid_pyr: List[np.ndarray] = []
        has_pyr = pyramid_protos is not None and len(pyramid_protos) == len(protos)
        for idx_i, (f, p) in enumerate(zip(frames, protos)):
            if p is None:
                continue
            arr = np.asarray(p, dtype=np.float32).reshape(-1)
            nrm = float(np.linalg.norm(arr))
            if nrm > 1e-6:
                valid_f.append(int(f))
                valid_p.append((arr / nrm).astype(np.float32))
                if has_pyr and pyramid_protos is not None and pyramid_protos[idx_i] is not None:
                    pyr = np.asarray(pyramid_protos[idx_i], dtype=np.float32)
                    if pyr.shape[0] == 4:
                        pn = np.linalg.norm(pyr, axis=-1, keepdims=True).clip(min=1e-6)
                        valid_pyr.append((pyr / pn).astype(np.float16))
        if valid_p:
            self.chunk_place_frames[int(chunk_idx)] = valid_f
            self.chunk_place_protos[int(chunk_idx)] = valid_p
            if len(valid_pyr) == len(valid_p):
                self.chunk_place_pyramids[int(chunk_idx)] = valid_pyr

    @staticmethod
    def _pyramid_pair_sim(q_cur: np.ndarray, q_src: np.ndarray) -> float:
        """2x2 quadrant cosine similarity with horizontal pan tolerance (TL,TR,BL,BR)."""
        c = q_cur.astype(np.float32)
        s = q_src.astype(np.float32)
        direct = float(np.mean(np.sum(c * s, axis=-1)))
        # Horizontal shift: cur right half vs src left half, or cur left half vs src right half
        shift_rl = 0.5 * (float(np.dot(c[1], s[0])) + float(np.dot(c[3], s[2])))
        shift_lr = 0.5 * (float(np.dot(c[0], s[1])) + float(np.dot(c[2], s[3])))
        return max(direct, shift_rl, shift_lr)

    def retrieve_loop_chunks(
        self,
        cur_protos: Sequence[Optional[np.ndarray]],
        current_chunk_idx: int,
        min_chunk_gap: int = 6,
        cos_thresh: float = 0.78,
        max_hits: int = 1,
        use_max_sim: bool = False,
        cur_pyramids: Optional[Sequence[Optional[np.ndarray]]] = None,
        use_pyramid: bool = False,
        stratified: bool = False,
    ) -> List[Tuple[int, float]]:
        """Sequence-consistent retrieval over ALL historical chunks (with optional pyramid + long-span strata)."""
        valid_cur = []
        valid_cur_pyr = []
        has_cur_pyr = bool(use_pyramid and cur_pyramids is not None and len(cur_pyramids) == len(cur_protos))
        for idx_i, p in enumerate(cur_protos):
            if p is None:
                continue
            arr = np.asarray(p, dtype=np.float32).reshape(-1)
            nrm = float(np.linalg.norm(arr))
            if nrm > 1e-6:
                valid_cur.append(arr / nrm)
                if has_cur_pyr and cur_pyramids is not None and cur_pyramids[idx_i] is not None:
                    pyr = np.asarray(cur_pyramids[idx_i], dtype=np.float32)
                    if pyr.shape[0] == 4:
                        pn = np.linalg.norm(pyr, axis=-1, keepdims=True).clip(min=1e-6)
                        valid_cur_pyr.append(pyr / pn)
        if not valid_cur or not self.chunk_place_protos:
            return []

        cur_mat = np.stack(valid_cur, axis=0)  # [M_cur, C]
        can_use_pyr = has_cur_pyr and len(valid_cur_pyr) == len(valid_cur)
        min_member_thresh = max(0.0, float(cos_thresh) - 0.08)
        hits: List[Tuple[int, float]] = []
        for src_chunk, src_protos in self.chunk_place_protos.items():
            if current_chunk_idx - src_chunk < int(min_chunk_gap):
                continue
            src_mat = np.stack(src_protos, axis=0)  # [M_src, C]
            sim_mat = np.clip(cur_mat @ src_mat.T, -1.0, 1.0)
            src_pyrs = self.chunk_place_pyramids.get(src_chunk)
            if can_use_pyr and src_pyrs is not None and len(src_pyrs) == len(src_protos):
                pyr_mat = np.empty_like(sim_mat)
                for ii in range(len(valid_cur_pyr)):
                    for jj in range(len(src_pyrs)):
                        pyr_mat[ii, jj] = self._pyramid_pair_sim(valid_cur_pyr[ii], src_pyrs[jj])
                sim_mat = 0.5 * sim_mat + 0.5 * np.clip(pyr_mat, -1.0, 1.0)
            if use_max_sim:
                score = float(sim_mat.max())
                if score >= float(cos_thresh):
                    hits.append((int(src_chunk), score))
            else:
                best_per_cur = sim_mat.max(axis=1)
                mean_sim = float(best_per_cur.mean())
                min_sim = float(best_per_cur.min())
                if mean_sim >= float(cos_thresh) and min_sim >= min_member_thresh:
                    hits.append((int(src_chunk), mean_sim))
        hits.sort(key=lambda x: -x[1])
        cap = max(1, int(max_hits))
        if not stratified or cap < 2 or len(hits) <= cap:
            return hits[:cap]

        # Reserve up to half of slots (at least 1) for long-span historical matches so dense
        # recent loops cannot starve outer-loop closures on long walks.
        long_span_gap = max(24, int(current_chunk_idx) // 3)
        long_quota = max(1, cap // 2)
        long_hits = [h for h in hits if (int(current_chunk_idx) - h[0]) >= long_span_gap]
        if not long_hits:
            return hits[:cap]
        selected: List[Tuple[int, float]] = list(long_hits[:long_quota])
        sel_chunks = {h[0] for h in selected}
        for h in hits:
            if len(selected) >= cap:
                break
            if h[0] not in sel_chunks:
                selected.append(h)
                sel_chunks.add(h[0])
        selected.sort(key=lambda x: -x[1])
        return selected

    def select_covisible_static_anchors(
        self,
        cur_proto: Optional[np.ndarray],
        cur_pose: Optional[np.ndarray],
        cur_local_pts: Optional[np.ndarray],
        cos_thresh: float = 0.65,
        min_cov: float = 0.15,
    ) -> List[int]:
        """Return only static anchors genuinely co-visible with current chunk to avoid far-away window pollution."""
        if not self.static_anchors:
            return []
        cur_p_norm: Optional[np.ndarray] = None
        if cur_proto is not None:
            arr = np.asarray(cur_proto, dtype=np.float32).reshape(-1)
            nrm = float(np.linalg.norm(arr))
            if nrm > 1e-6:
                cur_p_norm = arr / nrm

        kept: List[int] = []
        for anc_f in self.static_anchors:
            ok = False
            v = self.static_prototypes.get(anc_f)
            if cur_p_norm is not None and v is not None:
                cos_sim = float(np.clip(np.dot(cur_p_norm, v), -1.0, 1.0))
                if cos_sim >= float(cos_thresh):
                    ok = True
            if not ok and cur_pose is not None and cur_local_pts is not None:
                a_pts = self.static_world_samples.get(anc_f)
                if a_pts is not None:
                    cov = compute_reprojection_coverage(a_pts, cur_pose, cur_local_pts)
                    if cov >= float(min_cov):
                        ok = True
            if ok:
                kept.append(anc_f)
        return kept

    def update_refresh_anchor(
        self,
        query_frame: int,
        candidate_frame: int,
        visibility_mean: float,
        track_conf_mean: float,
        origin_patch_feat: Optional[torch.Tensor] = None,
        candidate_patch_feat: Optional[torch.Tensor] = None,
    ) -> bool:
        """Update adaptive refresh anchor only when unoccluded and appearance is in safe cosine band."""
        if not self.tracker_cfg.use_refresh_anchor:
            return False
        state = self.query_states.get(int(query_frame))
        if state is None:
            return False

        if (
            visibility_mean < self.tracker_cfg.tau_vis
            or track_conf_mean < self.tracker_cfg.tau_conf
        ):
            return False

        if origin_patch_feat is not None and candidate_patch_feat is not None:
            o = F.normalize(origin_patch_feat.float().reshape(-1, origin_patch_feat.shape[-1]), dim=-1)
            c = F.normalize(candidate_patch_feat.float().reshape(-1, candidate_patch_feat.shape[-1]), dim=-1)
            cos_sim = float((o * c).sum(dim=-1).mean().item())
            if cos_sim < self.tracker_cfg.tau_cos_low or cos_sim > self.tracker_cfg.tau_cos_high:
                return False

        cand_score = 0.5 * visibility_mean + 0.5 * track_conf_mean
        if candidate_frame > state.refresh_frame and cand_score >= self.tracker_cfg.tau_conf:
            state.refresh_frame = int(candidate_frame)
            state.refresh_score = cand_score
            state.last_visible_frame = int(candidate_frame)
            return True
        return False

    def get_dynamic_anchor_frames(
        self,
        current_chunk_end: int,
        budget: Optional[int] = None,
    ) -> List[int]:
        """Return bounded M_dyn frame indices covering active query origin + refresh anchors."""
        k_dyn = self.window_cfg.k_dynamic if budget is None else budget
        if k_dyn <= 0 or not self.query_states:
            return []

        active = [
            st for st in self.query_states.values() if st.origin_frame <= current_chunk_end
        ]
        origins = [st.origin_frame for st in sorted(active, key=lambda s: s.origin_frame)]
        refreshes = [
            st.refresh_frame
            for st in sorted(active, key=lambda s: -s.refresh_frame)
            if st.refresh_frame != st.origin_frame
        ]
        selected: List[int] = []
        for f in origins + refreshes:
            if f not in selected:
                selected.append(f)
            if len(selected) >= k_dyn:
                break
        return sorted(selected)
