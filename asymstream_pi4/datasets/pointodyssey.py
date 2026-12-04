"""PointOdyssey v1.2 dataset loader (sample, val, test, train)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .base import BaseSequenceDataset, SequenceSample, load_rgb_frames_tensor, resize_depth_stack


class PointOdysseyDataset(BaseSequenceDataset):
    """Loads PointOdyssey sequences with RGB, depths, extrinsics, and 2D/3D tracks."""

    dataset_name = "pointodyssey"

    def __init__(
        self,
        root: str | Path,
        split: str = "test",
        max_size: int = 512,
        max_frames: Optional[int] = None,
        max_tracks: int = 256,
        query_mode: str = "first_frame",
        load_tracks: bool = True,
    ):
        super().__init__(root=root, max_size=max_size, max_frames=max_frames)
        self.split = split
        self.max_tracks = max_tracks
        self.query_mode = query_mode
        self.load_tracks = bool(load_tracks)
        self.seq_dirs = self._discover_sequences()

    def _discover_sequences(self) -> List[Path]:
        split_dir = self.root / self.split
        search_root = split_dir if split_dir.exists() else self.root
        if not search_root.exists():
            return []
        seqs = []
        for cand in sorted(search_root.iterdir()):
            if cand.is_dir() and (cand / "rgbs").is_dir() and (cand / "anno.npz").is_file():
                seqs.append(cand)
        return seqs

    def __len__(self) -> int:
        return len(self.seq_dirs)

    def __getitem__(self, idx: int) -> SequenceSample:
        seq_dir = self.seq_dirs[idx]
        rgb_files = sorted((seq_dir / "rgbs").glob("*.jpg")) + sorted((seq_dir / "rgbs").glob("*.png"))
        rgb_files = sorted(set(rgb_files))
        rgb_tensor, orig_hw, (sx, sy) = load_rgb_frames_tensor(
            rgb_files, max_size=self.max_size, max_frames=self.max_frames
        )
        t_len, _, h, w = rgb_tensor.shape

        anno = np.load(seq_dir / "anno.npz", allow_pickle=True)
        trajs_2d = trajs_3d = visibs = valids = q_frames = q_pts = None
        if self.load_tracks:
            raw_t2 = anno["trajs_2d"] if "trajs_2d" in anno else None
            raw_t3 = anno["trajs_3d"] if "trajs_3d" in anno else None
            raw_vis = anno["visibs"] if "visibs" in anno else None
            if (
                raw_t2 is not None
                and raw_t3 is not None
                and raw_vis is not None
                and getattr(raw_t2, "ndim", 0) >= 2
                and getattr(raw_t3, "ndim", 0) >= 2
                and getattr(raw_vis, "ndim", 0) >= 2
            ):
                trajs_2d = np.asarray(raw_t2[:t_len], dtype=np.float32)  # [T, N, 2]
                trajs_3d = np.asarray(raw_t3[:t_len], dtype=np.float32)  # [T, N, 3]
                visibs = np.asarray(raw_vis[:t_len], dtype=bool)
                raw_val = anno["valids"] if "valids" in anno else None
                valids = (
                    np.asarray(raw_val[:t_len], dtype=bool)
                    if (raw_val is not None and getattr(raw_val, "ndim", 0) >= 2)
                    else np.ones_like(visibs)
                )

                # Transpose to [N, T, ...]
                trajs_2d = np.transpose(trajs_2d, (1, 0, 2))
                trajs_3d = np.transpose(trajs_3d, (1, 0, 2))
                visibs = np.transpose(visibs, (1, 0))
                valids = np.transpose(valids, (1, 0))

                # Keep tracks valid & visible at frame 0 (first_frame) or earliest visible frame (query_first)
                if self.query_mode == "first_frame" and (visibs[:, 0] & valids[:, 0]).any():
                    valid_any = visibs[:, 0] & valids[:, 0]
                else:
                    valid_any = (visibs & valids).any(axis=1)
                keep_ids = np.where(valid_any)[0]
                if len(keep_ids) > self.max_tracks:
                    step = np.linspace(0, len(keep_ids) - 1, self.max_tracks, dtype=np.int64)
                    keep_ids = keep_ids[step]

                trajs_2d = trajs_2d[keep_ids].copy()
                trajs_2d[..., 0] *= sx
                trajs_2d[..., 1] *= sy
                trajs_3d = trajs_3d[keep_ids].copy()
                visibs = visibs[keep_ids]
                valids = valids[keep_ids]

                q_frames = (
                    np.zeros(len(keep_ids), dtype=np.int64)
                    if (self.query_mode == "first_frame" and (visibs[:, 0] & valids[:, 0]).all())
                    else np.argmax(visibs & valids, axis=1).astype(np.int64)
                )
                q_pts = trajs_2d[np.arange(len(keep_ids)), q_frames].astype(np.float32)

        extrinsics = None
        if "extrinsics" in anno:
            ext = np.asarray(anno["extrinsics"][:t_len], dtype=np.float32)
            # PointOdyssey stores world-to-cam [T, 4, 4]; canonicalize poses & 3D tracks to frame 0 camera world
            if ext.shape[-2:] == (3, 4):
                ext4 = np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0)
                ext4[:, :3, :4] = ext
                ext = ext4
            w2c0 = ext[0].astype(np.float64)
            c2w_raw = np.linalg.inv(ext.astype(np.float64))
            extrinsics = (w2c0[None] @ c2w_raw).astype(np.float32)
            if trajs_3d is not None:
                fin3d = np.isfinite(trajs_3d).all(axis=-1)
                trajs_3d_canon = np.full_like(trajs_3d, np.nan, dtype=np.float32)
                if np.any(fin3d):
                    pts_w = trajs_3d[fin3d].astype(np.float64)
                    trajs_3d_canon[fin3d] = ((pts_w @ w2c0[:3, :3].T) + w2c0[:3, 3]).astype(np.float32)
                trajs_3d = trajs_3d_canon

        intrinsics = None
        if "intrinsics" in anno:
            intr = np.asarray(anno["intrinsics"][:t_len], dtype=np.float32).copy()
            intr[..., 0, :] *= sx
            intr[..., 1, :] *= sy
            intrinsics = intr

        gt_depths = None
        depth_dir = seq_dir / "depths"
        if depth_dir.is_dir():
            depth_files = sorted(depth_dir.glob("*.png"))[:t_len]
            if len(depth_files) == t_len:
                d_list = []
                for dp in depth_files:
                    d16 = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
                    if d16 is not None:
                        d_list.append(d16.astype(np.float32) / 65535.0 * 1000.0)
                if len(d_list) == t_len:
                    gt_depths = resize_depth_stack(np.stack(d_list, axis=0), (h, w))

        return SequenceSample(
            seq_name=f"{self.split}/{seq_dir.name}",
            dataset_name=self.dataset_name,
            rgb_tensor=rgb_tensor,
            orig_hw=orig_hw,
            scale_xy=(sx, sy),
            intrinsics=intrinsics,
            gt_poses_c2w=extrinsics,
            gt_depths=gt_depths,
            query_points_2d=q_pts,
            query_frames=q_frames,
            gt_tracks_2d=trajs_2d,
            gt_tracks_3d=trajs_3d,
            gt_visibs=visibs,
            gt_valids=valids,
            meta={"split": self.split, "seq_dir": str(seq_dir)},
        )
