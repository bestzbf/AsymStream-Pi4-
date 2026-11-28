"""Long3D benchmark loader (2,128 - 9,545 frame continuous sequences from InfiniteVGGT)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

from .base import BaseSequenceDataset, SequenceSample, load_rgb_frames_tensor
from .rgbd_pose import _read_tum_gt


class Long3DDataset(BaseSequenceDataset):
    """Loads Long3D ultra-long sequences (Classroom, Dormitory, Library, Badminton, Academic)."""

    dataset_name = "long3d"

    def __init__(self, root: str | Path, max_size: int = 512, max_frames: Optional[int] = None):
        super().__init__(root=root, max_size=max_size, max_frames=max_frames)
        self.seq_dirs = self._discover()

    def _discover(self) -> List[Path]:
        if not self.root.exists():
            return []
        seqs = []
        for cand in sorted(self.root.iterdir()):
            if not cand.is_dir():
                continue
            if (cand / "rgb").is_dir() or (cand / "images").is_dir():
                seqs.append(cand)
        return seqs

    def __len__(self) -> int:
        return len(self.seq_dirs)

    def __getitem__(self, idx: int) -> SequenceSample:
        seq_dir = self.seq_dirs[idx]
        img_dir = seq_dir / "rgb" if (seq_dir / "rgb").is_dir() else seq_dir / "images"
        img_files = sorted(img_dir.glob("*.png")) + sorted(img_dir.glob("*.jpg"))
        img_files = sorted(set(img_files))
        rgb_tensor, orig_hw, (sx, sy) = load_rgb_frames_tensor(
            img_files, max_size=self.max_size, max_frames=self.max_frames
        )
        t_len = rgb_tensor.shape[0]

        gt_poses = None
        for cand_pose in ("poses.npy", "trajectory.npy", "groundtruth.txt", "poses.txt"):
            p = seq_dir / cand_pose
            if p.is_file():
                if p.suffix == ".npy":
                    gt_poses = np.load(p)[:t_len].astype(np.float32)
                else:
                    _, gt_poses = _read_tum_gt(p)
                    gt_poses = gt_poses[:t_len]
                break

        return SequenceSample(
            seq_name=seq_dir.name,
            dataset_name=self.dataset_name,
            rgb_tensor=rgb_tensor,
            orig_hw=orig_hw,
            scale_xy=(sx, sy),
            gt_poses_c2w=gt_poses,
            meta={"seq_dir": str(seq_dir)},
        )
