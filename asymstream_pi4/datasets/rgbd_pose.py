"""TUM RGB-D Dynamics and Bonn RGB-D Dynamic dataset loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .base import BaseSequenceDataset, SequenceSample, load_rgb_frames_tensor, resize_depth_stack


def _read_assoc_list(txt_path: Path) -> List[Tuple[float, str]]:
    items: List[Tuple[float, str]] = []
    with txt_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                items.append((float(parts[0]), parts[1]))
    return items


def _read_tum_gt(txt_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    ts_list, poses = [], []
    with txt_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals = [float(x) for x in line.split()]
            if len(vals) < 8:
                continue
            ts, tx, ty, tz, qx, qy, qz, qw = vals[:8]
            mat = np.eye(4, dtype=np.float32)
            mat[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix().astype(np.float32)
            mat[:3, 3] = np.array([tx, ty, tz], dtype=np.float32)
            ts_list.append(ts)
            poses.append(mat)
    return np.asarray(ts_list, dtype=np.float64), np.stack(poses, axis=0)


def _match_nearest(target_ts: float, sorted_ts: np.ndarray, max_diff: float = 0.03) -> Optional[int]:
    idx = int(np.searchsorted(sorted_ts, target_ts))
    best_i, best_d = None, max_diff
    for cand in (idx - 1, idx):
        if 0 <= cand < len(sorted_ts):
            d = abs(float(sorted_ts[cand]) - target_ts)
            if d < best_d:
                best_d = d
                best_i = cand
    return best_i


class _TUMFormatDataset(BaseSequenceDataset):
    """Shared reader for TUM RGB-D and Bonn RGB-D Dynamic sequences."""

    depth_scale_factor: float = 5000.0

    def __init__(
        self,
        root: str | Path,
        max_size: int = 512,
        max_frames: Optional[int] = None,
        seq_names: Optional[List[str]] = None,
    ):
        super().__init__(root=root, max_size=max_size, max_frames=max_frames)
        self.seq_names = seq_names
        self.seq_dirs = self._discover()

    def _discover(self) -> List[Path]:
        if not self.root.exists():
            return []
        seqs = []
        for cand in sorted(self.root.iterdir()):
            if not cand.is_dir():
                continue
            if self.seq_names and cand.name not in self.seq_names:
                continue
            if (cand / "rgb.txt").is_file() and (cand / "groundtruth.txt").is_file():
                seqs.append(cand)
        return seqs

    def __len__(self) -> int:
        return len(self.seq_dirs)

    def __getitem__(self, idx: int) -> SequenceSample:
        seq_dir = self.seq_dirs[idx]
        rgb_entries = _read_assoc_list(seq_dir / "rgb.txt")
        gt_ts, gt_poses = _read_tum_gt(seq_dir / "groundtruth.txt")

        depth_entries = _read_assoc_list(seq_dir / "depth.txt") if (seq_dir / "depth.txt").is_file() else []
        depth_ts = np.asarray([d[0] for d in depth_entries], dtype=np.float64) if depth_entries else None

        matched_rgb_paths: List[Path] = []
        matched_poses: List[np.ndarray] = []
        matched_depth_paths: List[Path] = []

        for r_ts, r_rel in rgb_entries:
            g_i = _match_nearest(r_ts, gt_ts, max_diff=0.05)
            if g_i is None:
                continue
            if depth_ts is not None:
                d_i = _match_nearest(r_ts, depth_ts, max_diff=0.05)
                if d_i is None:
                    continue
                matched_depth_paths.append(seq_dir / depth_entries[d_i][1])
            matched_rgb_paths.append(seq_dir / r_rel)
            matched_poses.append(gt_poses[g_i])
            if self.max_frames is not None and len(matched_rgb_paths) >= self.max_frames:
                break

        rgb_tensor, orig_hw, (sx, sy) = load_rgb_frames_tensor(
            matched_rgb_paths, max_size=self.max_size, max_frames=None
        )
        t_len, _, h, w = rgb_tensor.shape

        gt_depths = None
        if matched_depth_paths and len(matched_depth_paths) == t_len:
            d_stack = []
            for dp in matched_depth_paths:
                raw_d = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
                if raw_d is not None:
                    d_stack.append(raw_d.astype(np.float32) / self.depth_scale_factor)
            if len(d_stack) == t_len:
                gt_depths = resize_depth_stack(np.stack(d_stack, axis=0), (h, w))

        return SequenceSample(
            seq_name=seq_dir.name,
            dataset_name=self.dataset_name,
            rgb_tensor=rgb_tensor,
            orig_hw=orig_hw,
            scale_xy=(sx, sy),
            gt_poses_c2w=np.stack(matched_poses, axis=0),
            gt_depths=gt_depths,
            meta={"seq_dir": str(seq_dir)},
        )


class TUMDynamicsDataset(_TUMFormatDataset):
    """TUM RGB-D freiburg3_walking dynamic sequences."""

    dataset_name = "tum_dynamics"
    depth_scale_factor = 5000.0


class TUMLongDataset(_TUMFormatDataset):
    """TUM RGB-D ultra-long loop-closure sequences (>2,500 frames)."""

    dataset_name = "tum_long"
    depth_scale_factor = 5000.0


class BonnDynamicDataset(_TUMFormatDataset):
    """Bonn RGB-D Dynamic sequences."""

    dataset_name = "bonn"
    depth_scale_factor = 5000.0
