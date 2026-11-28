"""Shared SequenceSample contract and image resizing utilities (divisible by 16)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch


@dataclass
class SequenceSample:
    """Unified evaluation sequence returned by all dataset loaders."""

    seq_name: str
    dataset_name: str
    rgb_tensor: torch.Tensor  # [T, 3, H, W] float32 in [0, 1], H & W multiples of 16
    orig_hw: Tuple[int, int]
    scale_xy: Tuple[float, float] = (1.0, 1.0)
    intrinsics: Optional[np.ndarray] = None  # [T, 3, 3] or [3, 3] scaled to resized (H, W)
    gt_poses_c2w: Optional[np.ndarray] = None  # [T, 4, 4] camera-to-world ground truth
    gt_depths: Optional[np.ndarray] = None  # [T, H, W] depth ground truth in meters
    query_points_2d: Optional[np.ndarray] = None  # [N_q, 2] (x, y) in resized pixel space
    query_frames: Optional[np.ndarray] = None  # [N_q] int frame index
    gt_tracks_2d: Optional[np.ndarray] = None  # [N_q, T, 2]
    gt_tracks_3d: Optional[np.ndarray] = None  # [N_q, T, 3]
    gt_visibs: Optional[np.ndarray] = None  # [N_q, T] bool
    gt_valids: Optional[np.ndarray] = None  # [N_q, T] bool
    meta: Dict[str, Any] = field(default_factory=dict)


def _resize_dim_16(height: int, width: int, max_size: int) -> Tuple[int, int]:
    scale = min(1.0, float(max_size) / max(height, width))
    new_h = max(16, int(round((height * scale) / 16.0) * 16))
    new_w = max(16, int(round((width * scale) / 16.0) * 16))
    return new_h, new_w


def load_rgb_frames_tensor(
    frame_paths: Sequence[Path],
    max_size: int = 512,
    max_frames: Optional[int] = None,
) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[float, float]]:
    """Load RGB image files into [T, 3, H, W] float32 in [0, 1] divisible by 16."""
    selected = list(frame_paths[:max_frames] if max_frames is not None else frame_paths)
    if not selected:
        raise ValueError("Empty frame_paths passed to load_rgb_frames_tensor")

    first = cv2.imread(str(selected[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise FileNotFoundError(f"Failed to read image: {selected[0]}")
    orig_h, orig_w = first.shape[:2]
    new_h, new_w = _resize_dim_16(orig_h, orig_w, max_size)
    sx = new_w / float(orig_w)
    sy = new_h / float(orig_h)

    buf = np.empty((len(selected), new_h, new_w, 3), dtype=np.uint8)
    for i, path in enumerate(selected):
        bgr = first if i == 0 else cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if (orig_h, orig_w) != (new_h, new_w):
            rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        buf[i] = rgb

    tensor = torch.from_numpy(buf).permute(0, 3, 1, 2).float().div_(255.0)
    return tensor, (orig_h, orig_w), (sx, sy)


def resize_depth_stack(depths: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Nearest-neighbor resize [T, H0, W0] depths to target (H, W) preserving metric values."""
    new_h, new_w = target_hw
    if depths.shape[1:] == (new_h, new_w):
        return depths.astype(np.float32)
    out = np.empty((depths.shape[0], new_h, new_w), dtype=np.float32)
    for i in range(depths.shape[0]):
        out[i] = cv2.resize(depths[i].astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return out


class BaseSequenceDataset:
    """Abstract dataset interface returning SequenceSample items."""

    dataset_name: str = "base"

    def __init__(self, root: str | Path, max_size: int = 512, max_frames: Optional[int] = None):
        self.root = Path(root)
        self.max_size = max_size
        self.max_frames = max_frames

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> SequenceSample:
        raise NotImplementedError

    def is_available(self) -> bool:
        return self.root.exists() and len(self) > 0
