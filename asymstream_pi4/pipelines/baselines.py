"""Row 0, Row 1, and Row 2 baseline pipelines for direct ablation comparison."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..config import ExperimentConfig
from ..geometry.sim3_stitcher import DynamicMaskedSim3Stitcher, Sim3Transform, interpolate_poses_se3
from ..memory.window_scheduler import HybridWindowScheduler
from ..pi4_adapter import FrozenPi4Adapter
from .base import Streaming4DOutput, canonicalize_world_to_frame0


def _sample_dense_tracks(
    dense_2d: np.ndarray,  # [T, H, W, 2]
    dense_3d: np.ndarray,  # [T, H, W, 3]
    dense_vis: np.ndarray,  # [T, H, W]
    dense_conf: np.ndarray,  # [T, H, W]
    query_points_2d: np.ndarray,  # [N_q, 2]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bilinearly sample dense [T, H, W, ...] outputs at query pixels (x, y) -> [N_q, T, ...]."""
    t_len, h, w, _ = dense_2d.shape
    n_q = query_points_2d.shape[0]
    if n_q == 0:
        return (
            np.zeros((0, t_len, 2), dtype=np.float32),
            np.zeros((0, t_len, 3), dtype=np.float32),
            np.zeros((0, t_len), dtype=np.float32),
            np.zeros((0, t_len), dtype=np.float32),
        )
    gx = torch.from_numpy((query_points_2d[:, 0] + 0.5) * (2.0 / w) - 1.0).float()
    gy = torch.from_numpy((query_points_2d[:, 1] + 0.5) * (2.0 / h) - 1.0).float()
    grid = torch.stack((gx, gy), dim=-1).view(1, 1, n_q, 2).expand(t_len, -1, -1, -1)

    t2d = torch.from_numpy(dense_2d).permute(0, 3, 1, 2).float()
    t3d = torch.from_numpy(dense_3d).permute(0, 3, 1, 2).float()
    tvis = torch.from_numpy(dense_vis).unsqueeze(1).float()
    tconf = torch.from_numpy(dense_conf).unsqueeze(1).float()

    s2d = F.grid_sample(t2d, grid, align_corners=False)[:, :, 0, :].permute(2, 0, 1).numpy()
    s3d = F.grid_sample(t3d, grid, align_corners=False)[:, :, 0, :].permute(2, 0, 1).numpy()
    svis = F.grid_sample(tvis, grid, align_corners=False)[:, 0, 0, :].permute(1, 0).numpy()
    sconf = F.grid_sample(tconf, grid, align_corners=False)[:, 0, 0, :].permute(1, 0).numpy()
    return s2d, s3d, svis, sconf


def _sample_and_lift_sparse_tracks_gpu(
    dense_2d: torch.Tensor,          # [T, H_d, W_d, 2]
    dense_vis: torch.Tensor,         # [T, H_d, W_d]
    dense_conf: torch.Tensor,        # [T, H_d, W_d]
    local_points: torch.Tensor,      # [1, T, H, W, 3]
    camera_poses: torch.Tensor,      # [1, T, 4, 4]
    metric_scale: torch.Tensor,      # [1]
    query_points_2d: np.ndarray,     # [N_q, 2]
    sim3: Optional[Sim3Transform] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample sparse query coordinates on GPU first, then 3D-lift and Sim(3)-align only those [N_q, T] points."""
    t_len, h_d, w_d, _ = dense_2d.shape
    n_q = int(len(query_points_2d))
    if n_q == 0 or t_len == 0:
        return (
            np.zeros((n_q, t_len, 2), dtype=np.float32),
            np.zeros((n_q, t_len, 3), dtype=np.float32),
            np.zeros((n_q, t_len), dtype=np.float32),
            np.zeros((n_q, t_len), dtype=np.float32),
        )

    device = dense_2d.device
    q_t = torch.as_tensor(query_points_2d, device=device, dtype=torch.float32)
    gx = (q_t[:, 0] + 0.5) * (2.0 / w_d) - 1.0
    gy = (q_t[:, 1] + 0.5) * (2.0 / h_d) - 1.0
    grid_q = torch.stack((gx, gy), dim=-1).view(1, 1, n_q, 2).expand(t_len, -1, -1, -1)

    s2d_t = F.grid_sample(dense_2d.permute(0, 3, 1, 2).float(), grid_q, align_corners=False)[
        :, :, 0, :
    ].permute(0, 2, 1)  # [T, N_q, 2]
    svis_t = F.grid_sample(dense_vis.unsqueeze(1).float(), grid_q, align_corners=False)[:, 0, 0, :]
    sconf_t = F.grid_sample(dense_conf.unsqueeze(1).float(), grid_q, align_corners=False)[:, 0, 0, :]

    return _lift_sampled_tracks(s2d_t, svis_t, sconf_t, local_points, camera_poses, metric_scale, sim3)


def _lift_sampled_tracks(s2d_t, svis_t, sconf_t, local_points, camera_poses, metric_scale, sim3=None):
    """Lift sampled image coordinates and align them with the existing world-space convention."""
    _, _, lp_h, lp_w, _ = local_points.shape
    l_dev = local_points.device
    s2d_l = s2d_t.to(device=l_dev, dtype=local_points.dtype)
    l_gx = (s2d_l[..., 0] + 0.5) * (2.0 / lp_w) - 1.0
    l_gy = (s2d_l[..., 1] + 0.5) * (2.0 / lp_h) - 1.0
    l_grid = torch.stack((l_gx, l_gy), dim=-1).unsqueeze(1)  # [T, 1, N_q, 2]

    sampled_lp = F.grid_sample(
        local_points[0].permute(0, 3, 1, 2),
        l_grid,
        align_corners=False,
    )[:, :, 0, :].permute(0, 2, 1)  # [T, N_q, 3]
    c2w = camera_poses[0].to(device=l_dev, dtype=local_points.dtype)
    mscale = metric_scale.to(device=l_dev, dtype=local_points.dtype).view(1, 1, 1)
    world_t = (torch.einsum("tij,tnj->tni", c2w[:, :3, :3], sampled_lp) + c2w[:, None, :3, 3]) * mscale
    inside = (
        (s2d_l[..., 0] >= 0)
        & (s2d_l[..., 0] <= lp_w - 1)
        & (s2d_l[..., 1] >= 0)
        & (s2d_l[..., 1] <= lp_h - 1)
    )
    world_t = world_t.masked_fill(~inside[..., None], float("nan"))

    s2d_np = s2d_t.permute(1, 0, 2).cpu().numpy().astype(np.float32)
    s3d_np = world_t.permute(1, 0, 2).cpu().numpy().astype(np.float32)
    svis_np = svis_t.permute(1, 0).cpu().numpy().astype(np.float32)
    sconf_np = sconf_t.permute(1, 0).cpu().numpy().astype(np.float32)
    if sim3 is not None:
        s3d_np = sim3.apply_points(s3d_np).astype(np.float32)
    return s2d_np, s3d_np, svis_np, sconf_np


def _world_points_from_local(local_points: np.ndarray, c2w: np.ndarray, metric_scale: float) -> np.ndarray:
    rot = c2w[:, :3, :3]
    trans = c2w[:, :3, 3]
    world = np.einsum("tij,thwj->thwi", rot, local_points) + trans[:, None, None, :]
    return world * float(metric_scale)


def _reset_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_gib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024 ** 3))


class FullJointPi4Pipeline:
    """Row 0: Upstream Pi4 full-sequence joint forward pass."""

    def __init__(self, adapter: FrozenPi4Adapter, cfg: ExperimentConfig):
        self.adapter = adapter
        self.cfg = cfg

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

        try:
            imgs_gpu = images_cpu.unsqueeze(0).cuda()
            if query_frames is None or len(query_frames) == 0:
                pred = self.adapter.forward_exact_window(imgs_gpu, query_frame=None)
                local_pts = pred["local_points"][0].cpu().numpy()
                poses = pred["camera_poses"][0].cpu().numpy()
                mscale = float(pred["metric_scale"][0].item())
                poses[:, :3, 3] *= mscale
                poses, _, _, _ = canonicalize_world_to_frame0(poses)
                conf = pred["confidence"][0].cpu().numpy()
                dyn = np.zeros((t_len, h, w), dtype=np.float32)
                elapsed = time.perf_counter() - t0
                return Streaming4DOutput(
                    camera_poses=poses,
                    depths=local_pts[..., 2] * mscale,
                    local_points=local_pts * mscale,
                    confidence=conf,
                    dynamic_mask=dyn,
                    metric_scale=mscale,
                    peak_vram_gib=_peak_vram_gib(),
                    elapsed_sec=elapsed,
                    fps=t_len / max(elapsed, 1e-6),
                    num_chunks=1,
                )

            assert query_points_2d is not None
            unique_q = sorted(set(int(q) for q in query_frames))
            # Run geometry/motion once via first query, or per unique query if multiple query frames.
            n_q = len(query_frames)
            out_2d = np.full((n_q, t_len, 2), np.nan, dtype=np.float32)
            out_3d = np.full((n_q, t_len, 3), np.nan, dtype=np.float32)
            out_vis = np.zeros((n_q, t_len), dtype=np.float32)
            out_conf = np.zeros((n_q, t_len), dtype=np.float32)

            first_pred = None
            for qf in unique_q:
                pred = self.adapter.forward_exact_window(imgs_gpu, query_frame=int(qf))
                if first_pred is None:
                    first_pred = pred
                mask_q = np.asarray(query_frames) == qf
                s2d, s3d, svis, sconf = _sample_dense_tracks(
                    pred["tracks_2d"][0].cpu().numpy(),
                    pred["tracks_3d"][0].cpu().numpy(),
                    pred["visibility"][0].cpu().numpy(),
                    pred["tracking_confidence"][0].cpu().numpy(),
                    query_points_2d[mask_q],
                )
                out_2d[mask_q] = s2d
                out_3d[mask_q] = s3d
                out_vis[mask_q] = svis
                out_conf[mask_q] = sconf

            assert first_pred is not None
            local_pts = first_pred["local_points"][0].cpu().numpy()
            poses = first_pred["camera_poses"][0].cpu().numpy()
            mscale = float(first_pred["metric_scale"][0].item())
            poses[:, :3, 3] *= mscale
            poses, out_3d, _, _ = canonicalize_world_to_frame0(poses, tracks_3d=out_3d)
            conf = first_pred["confidence"][0].cpu().numpy()
            dyn = first_pred["dynamic_mask"][0].cpu().numpy()
            elapsed = time.perf_counter() - t0
            return Streaming4DOutput(
                camera_poses=poses,
                depths=local_pts[..., 2] * mscale,
                local_points=local_pts * mscale,
                confidence=conf,
                dynamic_mask=dyn,
                metric_scale=mscale,
                tracks_2d=out_2d,
                tracks_3d=out_3d,
                visibility=out_vis,
                tracking_confidence=out_conf,
                peak_vram_gib=_peak_vram_gib(),
                elapsed_sec=elapsed,
                fps=t_len / max(elapsed, 1e-6),
                num_chunks=1,
            )
        except torch.cuda.OutOfMemoryError:
            _reset_vram()
            elapsed = time.perf_counter() - t0
            return Streaming4DOutput(
                camera_poses=np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0),
                depths=np.zeros((t_len, h, w), dtype=np.float32),
                local_points=np.zeros((t_len, h, w, 3), dtype=np.float32),
                confidence=np.zeros((t_len, h, w), dtype=np.float32),
                dynamic_mask=np.zeros((t_len, h, w), dtype=np.float32),
                peak_vram_gib=_peak_vram_gib(),
                elapsed_sec=elapsed,
                fps=0.0,
                num_chunks=1,
                oom_triggered=True,
            )


class StrideSubsamplePi4Pipeline:
    """Row 1: Uniform temporal stride subsampling under safe frame cap + interpolation."""

    def __init__(self, adapter: FrozenPi4Adapter, cfg: ExperimentConfig, max_safe_frames: Optional[int] = None):
        self.adapter = adapter
        self.cfg = cfg
        self.max_safe_frames = int(
            max_safe_frames if max_safe_frames is not None else cfg.window.stride_max_frames
        )

    @torch.inference_mode()
    def run(
        self,
        images_cpu: torch.Tensor,
        query_points_2d: Optional[np.ndarray] = None,
        query_frames: Optional[np.ndarray] = None,
    ) -> Streaming4DOutput:
        t_len, _, h, w = images_cpu.shape
        stride = max(1, int(np.ceil(t_len / self.max_safe_frames)))
        sample_idx = np.arange(0, t_len, stride, dtype=np.int64)
        if sample_idx[-1] != t_len - 1:
            sample_idx = np.append(sample_idx, t_len - 1)

        _reset_vram()
        t0 = time.perf_counter()
        sub_imgs = images_cpu[sample_idx].unsqueeze(0).cuda()

        if query_frames is None or len(query_frames) == 0:
            pred = self.adapter.forward_exact_window(sub_imgs, query_frame=None)
            sub_local = pred["local_points"][0].cpu().numpy()
            sub_poses = pred["camera_poses"][0].cpu().numpy()
            mscale = float(pred["metric_scale"][0].item())
            sub_conf = pred["confidence"][0].cpu().numpy()
            poses = interpolate_poses_se3(sample_idx, sub_poses, t_len).astype(np.float32)
            # Nearest/linear temporal interpolation for dense geometry
            full_local = self._interp_temporal(sample_idx, sub_local * mscale, t_len)
            full_conf = self._interp_temporal(sample_idx, sub_conf, t_len)
            elapsed = time.perf_counter() - t0
            return Streaming4DOutput(
                camera_poses=poses,
                depths=full_local[..., 2],
                local_points=full_local,
                confidence=full_conf,
                dynamic_mask=np.zeros((t_len, h, w), dtype=np.float32),
                metric_scale=mscale,
                peak_vram_gib=_peak_vram_gib(),
                elapsed_sec=elapsed,
                fps=t_len / max(elapsed, 1e-6),
                num_chunks=1,
            )

        assert query_points_2d is not None
        # Map each query frame to nearest sampled frame index
        mapped_q = np.array([int(np.argmin(np.abs(sample_idx - q))) for q in query_frames], dtype=np.int64)
        unique_sub_q = sorted(set(mapped_q.tolist()))
        n_q = len(query_frames)
        sub_2d = np.zeros((n_q, len(sample_idx), 2), dtype=np.float32)
        sub_3d = np.zeros((n_q, len(sample_idx), 3), dtype=np.float32)
        sub_vis = np.zeros((n_q, len(sample_idx)), dtype=np.float32)
        sub_tconf = np.zeros((n_q, len(sample_idx)), dtype=np.float32)

        first_pred = None
        for sq in unique_sub_q:
            pred = self.adapter.forward_exact_window(sub_imgs, query_frame=int(sq))
            if first_pred is None:
                first_pred = pred
            mask_q = mapped_q == sq
            s2d, s3d, svis, sconf = _sample_dense_tracks(
                pred["tracks_2d"][0].cpu().numpy(),
                pred["tracks_3d"][0].cpu().numpy(),
                pred["visibility"][0].cpu().numpy(),
                pred["tracking_confidence"][0].cpu().numpy(),
                query_points_2d[mask_q],
            )
            sub_2d[mask_q] = s2d
            sub_3d[mask_q] = s3d
            sub_vis[mask_q] = svis
            sub_tconf[mask_q] = sconf

        assert first_pred is not None
        sub_local = first_pred["local_points"][0].cpu().numpy()
        sub_poses = first_pred["camera_poses"][0].cpu().numpy()
        mscale = float(first_pred["metric_scale"][0].item())
        sub_poses[:, :3, 3] *= mscale
        sub_conf = first_pred["confidence"][0].cpu().numpy()
        sub_dyn = first_pred["dynamic_mask"][0].cpu().numpy()

        poses = interpolate_poses_se3(sample_idx, sub_poses, t_len).astype(np.float32)
        full_local = self._interp_temporal(sample_idx, sub_local * mscale, t_len)
        full_conf = self._interp_temporal(sample_idx, sub_conf, t_len)
        full_dyn = self._interp_temporal(sample_idx, sub_dyn, t_len)

        t_grid = np.arange(t_len, dtype=np.float64)
        out_2d = np.stack(
            [
                np.column_stack(
                    [np.interp(t_grid, sample_idx, sub_2d[i, :, c]) for c in range(2)]
                )
                for i in range(n_q)
            ],
            axis=0,
        ).astype(np.float32)
        out_3d = np.stack(
            [
                np.column_stack(
                    [np.interp(t_grid, sample_idx, sub_3d[i, :, c]) for c in range(3)]
                )
                for i in range(n_q)
            ],
            axis=0,
        ).astype(np.float32)
        poses, out_3d, _, _ = canonicalize_world_to_frame0(poses, tracks_3d=out_3d)
        out_vis = np.stack(
            [np.interp(t_grid, sample_idx, sub_vis[i]) for i in range(n_q)], axis=0
        ).astype(np.float32)
        out_tconf = np.stack(
            [np.interp(t_grid, sample_idx, sub_tconf[i]) for i in range(n_q)], axis=0
        ).astype(np.float32)

        elapsed = time.perf_counter() - t0
        return Streaming4DOutput(
            camera_poses=poses,
            depths=full_local[..., 2],
            local_points=full_local,
            confidence=full_conf,
            dynamic_mask=full_dyn,
            metric_scale=mscale,
            tracks_2d=out_2d,
            tracks_3d=out_3d,
            visibility=out_vis,
            tracking_confidence=out_tconf,
            peak_vram_gib=_peak_vram_gib(),
            elapsed_sec=elapsed,
            fps=t_len / max(elapsed, 1e-6),
            num_chunks=1,
            extra={"stride": stride},
        )

    @staticmethod
    def _interp_temporal(sample_idx: np.ndarray, arr: np.ndarray, total_frames: int) -> np.ndarray:
        nearest = np.array([int(np.argmin(np.abs(sample_idx - t))) for t in range(total_frames)])
        return arr[nearest].astype(np.float32)


class NaiveChunkPi4Pipeline:
    """Row 2: Contiguous chunks + unmasked overlap Sim(3) + autoregressive endpoint re-querying."""

    def __init__(self, adapter: FrozenPi4Adapter, cfg: ExperimentConfig):
        self.adapter = adapter
        self.cfg = cfg
        self.scheduler = HybridWindowScheduler(cfg.window)
        # Force naive full-pixel overlap-only Sim(3)
        naive_sim3_cfg = type(cfg.sim3)(
            mode="naive_full_pixel",
            tau_motion=cfg.sim3.tau_motion,
            huber_delta=cfg.sim3.huber_delta,
            irls_iters=cfg.sim3.irls_iters,
            min_static_ratio=0.0,
            lambda_scale_prior=0.0,
            use_global_static_anchors=False,
        )
        self.stitcher = DynamicMaskedSim3Stitcher(naive_sim3_cfg)

    @torch.inference_mode()
    def run(
        self,
        images_cpu: torch.Tensor,
        query_points_2d: Optional[np.ndarray] = None,
        query_frames: Optional[np.ndarray] = None,
    ) -> Streaming4DOutput:
        t_len, _, h, w = images_cpu.shape
        _reset_vram()
        t0 = time.perf_counter()
        steps = self.scheduler.plan_contiguous_chunks(t_len)

        global_poses = np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0)
        global_local_pts = np.zeros((t_len, h, w, 3), dtype=np.float32)
        global_world_pts = np.zeros((t_len, h, w, 3), dtype=np.float32)
        global_conf = np.zeros((t_len, h, w), dtype=np.float32)
        global_dyn = np.zeros((t_len, h, w), dtype=np.float32)

        has_tracks = query_frames is not None and len(query_frames) > 0
        n_q = len(query_frames) if has_tracks else 0
        out_2d = np.full((n_q, t_len, 2), np.nan, dtype=np.float32) if has_tracks else None
        out_3d = np.full((n_q, t_len, 3), np.nan, dtype=np.float32) if has_tracks else None
        out_vis = np.zeros((n_q, t_len), dtype=np.float32) if has_tracks else None
        out_tconf = np.zeros((n_q, t_len), dtype=np.float32) if has_tracks else None

        # Autoregressive query coordinates carried over chunk boundaries (Point4D-style naive handoff)
        current_q_px: Optional[np.ndarray] = query_points_2d.copy() if query_points_2d is not None else None
        current_q_frame: Optional[np.ndarray] = query_frames.copy() if query_frames is not None else None

        for step in steps:
            g_idx = step.global_indices
            imgs_chunk = images_cpu[g_idx].unsqueeze(0).cuda()
            chunk_geo = self.adapter.run_geometry(self.adapter.normalize_images(imgs_chunk))
            local_pts = chunk_geo["local_points"][0].cpu().numpy()
            poses = chunk_geo["camera_poses"][0].cpu().numpy()
            mscale = float(chunk_geo["metric_scale"][0].item())
            conf = chunk_geo["confidence"][0].cpu().numpy()
            world_pts = _world_points_from_local(local_pts, poses, mscale)
            poses_scaled = poses.copy()
            poses_scaled[:, :3, 3] *= mscale

            if step.chunk_idx > 0 and step.overlap_indices:
                ov_local = [g_idx.index(i) for i in step.overlap_indices]
                sim3, _ = self.stitcher.align_chunk(
                    chunk_world_pts=world_pts[ov_local],
                    global_world_pts=global_world_pts[step.overlap_indices],
                    chunk_geo_conf=conf[ov_local],
                    global_geo_conf=global_conf[step.overlap_indices],
                )
                world_pts = sim3.apply_points(world_pts).astype(np.float32)
                poses_scaled = sim3.apply_camera_poses(poses_scaled).astype(np.float32)
                local_pts = local_pts * (mscale * float(sim3.scale))
            else:
                local_pts = local_pts * mscale

            for l_i, t_global in enumerate(g_idx):
                if t_global in step.new_indices or step.chunk_idx == 0:
                    global_poses[t_global] = poses_scaled[l_i]
                    global_local_pts[t_global] = local_pts[l_i]
                    global_world_pts[t_global] = world_pts[l_i]
                    global_conf[t_global] = conf[l_i]

            if has_tracks and current_q_frame is not None and current_q_px is not None:
                norm_imgs = self.adapter.normalize_images(imgs_chunk)
                motion_full = self.adapter.run_motion_decoder(
                    chunk_geo["initial"],
                    chunk_geo["geometry"],
                    chunk_geo["positions"],
                    frames=len(g_idx),
                    height=h,
                    width=w,
                )
                motion_sp = motion_full[:, 5:]
                dyn_chunk = self.adapter.run_motion_mask_cached(motion_sp, norm_imgs, g_idx).cpu().numpy()
                for l_i, t_global in enumerate(g_idx):
                    if t_global in step.new_indices or step.chunk_idx == 0:
                        global_dyn[t_global] = dyn_chunk[l_i]

                t_feats = self.adapter.extract_tracker_features_cached(motion_sp, norm_imgs, g_idx)
                active_mask = np.isin(current_q_frame, g_idx)
                unique_qf = sorted(set(int(q) for q in current_q_frame[active_mask]))
                for qf in unique_qf:
                    pts_mask = active_mask & (current_q_frame == qf)
                    if qf in g_idx and qf > g_idx[0]:
                        orig_g_idx = [t for t in g_idx if t >= qf]
                        orig_pos = [g_idx.index(t) for t in orig_g_idx]
                    else:
                        orig_g_idx = g_idx
                        orig_pos = list(range(len(g_idx)))

                    tr2d, vis, tconf = self.adapter.track_from_query_frame(
                        qf, t_feats[orig_pos], orig_g_idx
                    )
                    s2d, s3d, svis, sconf = _sample_and_lift_sparse_tracks_gpu(
                        tr2d,
                        vis,
                        tconf,
                        chunk_geo["local_points"][:, orig_pos],
                        chunk_geo["camera_poses"][:, orig_pos],
                        chunk_geo["metric_scale"],
                        current_q_px[pts_mask],
                        sim3=(sim3 if (step.chunk_idx > 0 and step.overlap_indices) else None),
                    )
                    assert out_2d is not None and out_3d is not None and out_vis is not None and out_tconf is not None
                    if step.chunk_idx == 0 and orig_g_idx[0] > g_idx[0]:
                        for t_pre in g_idx:
                            if t_pre < orig_g_idx[0]:
                                out_2d[pts_mask, t_pre] = current_q_px[pts_mask]
                                out_3d[pts_mask, t_pre] = s3d[:, 0]
                    for l_i, t_global in enumerate(orig_g_idx):
                        if t_global in step.new_indices or step.chunk_idx == 0:
                            out_2d[pts_mask, t_global] = s2d[:, l_i]
                            out_3d[pts_mask, t_global] = s3d[:, l_i]
                            out_vis[pts_mask, t_global] = svis[:, l_i]
                            out_tconf[pts_mask, t_global] = sconf[:, l_i]

                # Autoregressively hand off endpoint coordinates at the end of current chunk
                handoff_frame = step.new_indices[-1]
                next_handoff_start = handoff_frame + 1
                if next_handoff_start < t_len:
                    handoff_anchor = max(0, next_handoff_start - self.cfg.window.overlap)
                    for i in range(n_q):
                        if current_q_frame[i] <= handoff_anchor and np.isfinite(out_2d[i, handoff_anchor]).all():
                            current_q_px[i] = np.clip(out_2d[i, handoff_anchor], [0, 0], [w - 1, h - 1])
                            current_q_frame[i] = handoff_anchor

        global_poses, out_3d, _, _ = canonicalize_world_to_frame0(global_poses, tracks_3d=out_3d)
        elapsed = time.perf_counter() - t0
        return Streaming4DOutput(
            camera_poses=global_poses,
            depths=global_local_pts[..., 2],
            local_points=global_local_pts,
            confidence=global_conf,
            dynamic_mask=global_dyn,
            metric_scale=1.0,
            tracks_2d=out_2d,
            tracks_3d=out_3d,
            visibility=out_vis,
            tracking_confidence=out_tconf,
            peak_vram_gib=_peak_vram_gib(),
            elapsed_sec=elapsed,
            fps=t_len / max(elapsed, 1e-6),
            num_chunks=len(steps),
        )
