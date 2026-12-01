"""Offline cached NPZ dataset supporting single or mixed supervised + real self-supervised caches."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def _parse_cache_dirs(cache_dir: str | Path | Sequence[str | Path]) -> List[Path]:
    if isinstance(cache_dir, (str, Path)):
        raw_parts = str(cache_dir).split(",") if isinstance(cache_dir, str) else [str(cache_dir)]
    else:
        raw_parts = []
        for item in cache_dir:
            raw_parts.extend(str(item).split(","))
    return [Path(p.strip()) for p in raw_parts if p and str(p).strip()]


class CachedTier2TrackDataset(Dataset):
    """Loads precomputed frozen-Pi4 chunk track features + GT/pseudo-GT from one or more .npz dirs.

    When `group_size` is set (e.g. 16), each sample returns a scene-coherent group of
    `group_size` tracks `[N_g, T, ...]` from the same sequence & window so Spatial3DNeighborhoodCoupler
    can train with true 3D k-NN cross-track interaction.
    """

    def __init__(
        self,
        cache_dir: str | Path | Sequence[str | Path],
        seq_len: int = 256,
        group_size: Optional[int] = None,
        align_gt_scale: bool = True,
        augment_periodic_roll: bool = False,
        aug_occl_prob: float = 0.40,
        aug_min_occl: int = 32,
        aug_max_occl: int = 128,
    ):
        self.cache_dirs: List[Path] = _parse_cache_dirs(cache_dir)
        self.cache_dir = self.cache_dirs[0] if self.cache_dirs else Path(".")
        self.seq_len = seq_len
        self.group_size = group_size
        self.align_gt_scale = bool(align_gt_scale)
        self.augment_periodic_roll = bool(augment_periodic_roll)
        self.aug_occl_prob = float(aug_occl_prob)
        self.aug_min_occl = int(aug_min_occl)
        self.aug_max_occl = int(aug_max_occl)
        self.files: List[Path] = []
        for d in self.cache_dirs:
            if d.exists():
                self.files.extend(sorted(d.glob("*.npz")))
        self._seq_scales: List[float] = []
        self._index: List[Tuple[int, int, int]] = []  # (file_idx, track_or_group_start, start_t)
        for f_i, fpath in enumerate(self.files):
            with np.load(fpath) as d:
                n_q, t_len = d["gt_3d"].shape[:2]
                scale = 1.0
                is_sup = float(d["is_supervised"]) if "is_supervised" in d else 1.0
                if self.align_gt_scale and is_sup > 0.5:
                    raw_arr = d["raw_3d"]
                    gt_arr = d["gt_3d"]
                    vis_mask = (
                        (d["gt_vis"] > 0.5)
                        & (d["valid"] > 0.5)
                        & np.isfinite(raw_arr).all(axis=-1)
                        & np.isfinite(gt_arr).all(axis=-1)
                    )
                    if np.any(vis_mask):
                        rn = np.linalg.norm(raw_arr[vis_mask], axis=-1)
                        gn = np.linalg.norm(gt_arr[vis_mask], axis=-1)
                        ok = (rn > 1e-3) & (gn > 1e-3)
                        if np.any(ok):
                            scale = float(np.clip(np.median(rn[ok]) / max(float(np.median(gn[ok])), 1e-6), 0.25, 4.0))
            self._seq_scales.append(scale)
            if n_q == 0 or t_len < 8:
                continue
            t_starts = (
                [0]
                if t_len <= seq_len
                else list(range(0, t_len - seq_len + 1, max(1, seq_len // 2)))
            )
            if group_size is None:
                for q in range(n_q):
                    for st in t_starts:
                        self._index.append((f_i, q, st))
            else:
                for q_st in range(0, max(1, n_q), group_size):
                    for st in t_starts:
                        self._index.append((f_i, q_st, st))

    @staticmethod
    def _right_pad_time(arr: np.ndarray, target_len: int, time_axis: int) -> np.ndarray:
        cur = arr.shape[time_axis]
        if cur >= target_len:
            return arr
        pads = [(0, 0)] * arr.ndim
        pads[time_axis] = (0, target_len - cur)
        return np.pad(arr, pads, mode="constant", constant_values=0.0)

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        f_i, q_i, st = self._index[idx]
        with np.load(self.files[f_i]) as d:
            n_q, t_len = d["gt_3d"].shape[:2]
            end = min(t_len, st + self.seq_len)
            if self.group_size is None:
                sl = q_i
            else:
                # Pad/wrap if last group in sequence has fewer than group_size tracks
                ids = np.arange(q_i, q_i + self.group_size) % n_q
                sl = ids

            feats = d["features"][sl, st:end].astype(np.float32)
            raw_3d = d["raw_3d"][sl, st:end].astype(np.float32)
            ref_3d = d["ref_3d"][sl, st:end].astype(np.float32) if "ref_3d" in d else raw_3d
            gt_3d = d["gt_3d"][sl, st:end].astype(np.float32)
            seq_scale = self._seq_scales[f_i]
            if seq_scale != 1.0:
                gt_3d = (gt_3d * seq_scale).astype(np.float32)
            gt_vis = d["gt_vis"][sl, st:end].astype(np.float32)
            valid = d["valid"][sl, st:end].astype(np.float32)
            seam = d["seam_mask"][st:end].astype(np.float32)
            if self.group_size is not None:
                seam = np.broadcast_to(seam[None, :], (self.group_size, end - st)).copy()
            if "gt_2d" in d:
                gt_2d = d["gt_2d"][sl, st:end].astype(np.float32)
            else:
                shape_2d = (self.group_size, end - st, 2) if self.group_size else (end - st, 2)
                gt_2d = np.zeros(shape_2d, dtype=np.float32)
            has_raw_vis = 1.0 if "raw_vis" in d else 0.0
            if "raw_vis" in d:
                raw_vis = d["raw_vis"][sl, st:end].astype(np.float32)
            else:
                raw_vis = feats[..., 6].copy()
            has_2d_proj = float(d["has_2d_proj"]) if "has_2d_proj" in d else 0.0
            if "camera_poses_w2c" in d and "intrinsics" in d and has_2d_proj > 0.5:
                w2c = d["camera_poses_w2c"][st:end].astype(np.float32).copy()
                if seq_scale != 1.0:
                    # Scale camera translation identically to gt_3d so 2D reprojection stays exact (<0.1 px)
                    w2c[:, :3, 3] *= float(seq_scale)
                intr = d["intrinsics"][st:end].astype(np.float32).copy()
            else:
                w2c = np.repeat(np.eye(4, dtype=np.float32)[None], end - st, axis=0)
                intr = np.repeat(np.eye(3, dtype=np.float32)[None], end - st, axis=0)
                has_2d_proj = 0.0
            is_sup = float(d["is_supervised"]) if "is_supervised" in d else 1.0

        t_sub = end - st
        if (
            self.augment_periodic_roll
            and t_sub >= self.aug_min_occl + 8
            and np.random.rand() < self.aug_occl_prob
        ):
            # TAPNext++-inspired synthetic long-occlusion & cross-chunk drift augmentation
            span_len = int(
                np.random.randint(self.aug_min_occl, min(self.aug_max_occl + 1, max(self.aug_min_occl + 1, t_sub - 4)))
            )
            t0 = int(np.random.randint(2, max(3, t_sub - span_len)))
            t1 = min(t_sub, t0 + span_len)
            drift = np.random.randn(3).astype(np.float32) * 0.25
            if feats.ndim == 3:
                sel_pts = np.random.rand(feats.shape[0]) < 0.5
                if not np.any(sel_pts):
                    sel_pts[0] = True
                raw_3d[sel_pts, t0:t1] += drift[None, None, :]
                ref_3d[sel_pts, t0:t1] += drift[None, None, :] * 0.8
                feats[sel_pts, t0:t1, 3] += 0.35  # Z-buffer occlusion cue
                feats[sel_pts, t0:t1, 4] *= 0.20  # mot_conf drop
                feats[sel_pts, t0:t1, 6] *= 0.30  # dino_cos_origin drop
            else:
                raw_3d[t0:t1] += drift[None, :]
                ref_3d[t0:t1] += drift[None, :] * 0.8
                feats[t0:t1, 3] += 0.35
                feats[t0:t1, 4] *= 0.20
                feats[t0:t1, 6] *= 0.30

        if t_sub < self.seq_len:
            t_ax = 1 if self.group_size is not None else 0
            feats = self._right_pad_time(feats, self.seq_len, t_ax)
            raw_3d = self._right_pad_time(raw_3d, self.seq_len, t_ax)
            ref_3d = self._right_pad_time(ref_3d, self.seq_len, t_ax)
            raw_vis = self._right_pad_time(raw_vis, self.seq_len, t_ax)
            gt_3d = self._right_pad_time(gt_3d, self.seq_len, t_ax)
            gt_vis = self._right_pad_time(gt_vis, self.seq_len, t_ax)
            valid = self._right_pad_time(valid, self.seq_len, t_ax)
            seam = self._right_pad_time(seam, self.seq_len, t_ax)
            gt_2d = self._right_pad_time(gt_2d, self.seq_len, t_ax)
            w2c = self._right_pad_time(w2c, self.seq_len, 0)
            intr = self._right_pad_time(intr, self.seq_len, 0)

        return {
            "features": torch.from_numpy(feats),
            "raw_3d": torch.from_numpy(raw_3d),
            "ref_3d": torch.from_numpy(ref_3d),
            "raw_vis": torch.from_numpy(raw_vis),
            "has_raw_vis": torch.tensor(has_raw_vis, dtype=torch.float32),
            "gt_3d": torch.from_numpy(gt_3d),
            "gt_vis": torch.from_numpy(gt_vis),
            "valid": torch.from_numpy(valid),
            "seam_mask": torch.from_numpy(seam),
            "gt_2d": torch.from_numpy(gt_2d),
            "camera_poses_w2c": torch.from_numpy(w2c),
            "intrinsics": torch.from_numpy(intr),
            "has_2d_proj": torch.tensor(has_2d_proj, dtype=torch.float32),
            "is_supervised": torch.tensor(is_sup, dtype=torch.float32),
        }
