"""MPI Sintel dynamic subset loader (following MonST3R / PAGE-4D protocol)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .base import BaseSequenceDataset, SequenceSample, load_rgb_frames_tensor, resize_depth_stack

# Standard 14 dynamic Sintel sequences used in MonST3R / PAGE-4D evaluation
SINTEL_DYNAMIC_SEQUENCES = [
    "alley_1",
    "alley_2",
    "ambush_2",
    "ambush_4",
    "ambush_5",
    "ambush_6",
    "ambush_7",
    "bamboo_1",
    "bamboo_2",
    "bandage_1",
    "bandage_2",
    "cave_2",
    "cave_4",
    "market_2",
    "market_5",
    "market_6",
    "shaman_2",
    "shaman_3",
    "sleeping_1",
    "temple_2",
    "temple_3",
]


def _read_sintel_dpt(path: Path) -> np.ndarray:
    with path.open("rb") as fh:
        tag = struct.unpack("f", fh.read(4))[0]
        if tag != 202021.25:
            raise ValueError(f"Invalid Sintel .dpt tag {tag} in {path}")
        width, height = struct.unpack("ii", fh.read(8))
        data = np.fromfile(fh, dtype=np.float32, count=width * height)
    return data.reshape((height, width))


def _read_sintel_cam(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read Sintel .cam -> (intrinsic [3, 3], c2w [4, 4])."""
    with path.open("rb") as fh:
        tag = struct.unpack("f", fh.read(4))[0]
        if tag != 202021.25:
            raise ValueError(f"Invalid Sintel .cam tag {tag} in {path}")
        intr = np.fromfile(fh, dtype=np.float64, count=9).reshape(3, 3).astype(np.float32)
        ext_w2c = np.fromfile(fh, dtype=np.float64, count=12).reshape(3, 4).astype(np.float32)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :4] = ext_w2c
    return intr, np.linalg.inv(w2c)


class SintelDynamicDataset(BaseSequenceDataset):
    """Loads MPI Sintel dynamic training sequences (RGB + .dpt + .cam)."""

    dataset_name = "sintel"

    def __init__(
        self,
        root: str | Path,
        pass_name: str = "final",
        max_size: int = 512,
        max_frames: Optional[int] = None,
        seq_names: Optional[List[str]] = None,
    ):
        super().__init__(root=root, max_size=max_size, max_frames=max_frames)
        self.pass_name = pass_name
        self.seq_names = seq_names or SINTEL_DYNAMIC_SEQUENCES
        self.seqs = self._discover()

    def _discover(self) -> List[str]:
        img_root = self.root / "training" / self.pass_name
        if not img_root.exists():
            img_root = self.root / self.pass_name
        if not img_root.exists():
            return []
        found = []
        for name in self.seq_names:
            if (img_root / name).is_dir():
                found.append(name)
        return found

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> SequenceSample:
        seq_name = self.seqs[idx]
        base = self.root / "training" if (self.root / "training").is_dir() else self.root
        img_dir = base / self.pass_name / seq_name
        depth_dir = base / "depth" / seq_name
        cam_dir = base / "camdata_left" / seq_name

        img_files = sorted(img_dir.glob("*.png"))
        rgb_tensor, orig_hw, (sx, sy) = load_rgb_frames_tensor(
            img_files, max_size=self.max_size, max_frames=self.max_frames
        )
        t_len, _, h, w = rgb_tensor.shape

        gt_depths = None
        if depth_dir.is_dir():
            d_files = sorted(depth_dir.glob("*.dpt"))[:t_len]
            if len(d_files) == t_len:
                gt_depths = resize_depth_stack(
                    np.stack([_read_sintel_dpt(p) for p in d_files], axis=0), (h, w)
                )

        intrinsics, gt_poses = None, None
        if cam_dir.is_dir():
            c_files = sorted(cam_dir.glob("*.cam"))[:t_len]
            if len(c_files) == t_len:
                intrs, poses = zip(*[_read_sintel_cam(p) for p in c_files])
                intr_arr = np.stack(intrs, axis=0)
                intr_arr[:, 0, :] *= sx
                intr_arr[:, 1, :] *= sy
                intrinsics = intr_arr
                gt_poses = np.stack(poses, axis=0)

        return SequenceSample(
            seq_name=seq_name,
            dataset_name=self.dataset_name,
            rgb_tensor=rgb_tensor,
            orig_hw=orig_hw,
            scale_xy=(sx, sy),
            intrinsics=intrinsics,
            gt_poses_c2w=gt_poses,
            gt_depths=gt_depths,
            meta={"pass": self.pass_name},
        )
