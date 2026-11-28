"""Stereo4D real-world VR180-derived 4D point tracking dataset loader."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from .base import (
    BaseSequenceDataset,
    SequenceSample,
    _resize_dim_16,
    load_rgb_frames_tensor,
)
from .dynamic_replica import _canonicalize_tracks_and_poses, _to_nt_tracks


def _load_video_frames_tensor(
    video_path: Path,
    max_size: int = 512,
    max_frames: Optional[int] = None,
) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[float, float]]:
    """Decode MP4 clip into [T, 3, H, W] float32 in [0, 1] divisible by 16."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Failed to open video: {video_path}")
    frames_rgb: List[np.ndarray] = []
    orig_hw: Optional[Tuple[int, int]] = None
    target_hw: Optional[Tuple[int, int]] = None
    try:
        while True:
            if max_frames is not None and len(frames_rgb) >= max_frames:
                break
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if orig_hw is None:
                oh, ow = bgr.shape[:2]
                orig_hw = (oh, ow)
                target_hw = _resize_dim_16(oh, ow, max_size)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            assert target_hw is not None
            if orig_hw != target_hw:
                rgb = cv2.resize(rgb, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
            frames_rgb.append(rgb)
    finally:
        cap.release()

    if not frames_rgb or orig_hw is None or target_hw is None:
        raise ValueError(f"Decoded zero frames from {video_path}")
    arr = np.stack(frames_rgb, axis=0)
    sx = target_hw[1] / float(orig_hw[1])
    sy = target_hw[0] / float(orig_hw[0])
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)
    return tensor, orig_hw, (sx, sy)


def _project_3d_tracks_to_2d(
    trajs_3d_world: np.ndarray,  # [N, T, 3]
    c2w: np.ndarray,  # [T, 4, 4]
    intrinsics: np.ndarray,  # [T, 3, 3] or [3, 3]
    hw: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Project world-space 3D tracks into image pixels and compute frustum visibility."""
    n_q, t_len, _ = trajs_3d_world.shape
    h, w = hw
    w2c = np.linalg.inv(c2w.astype(np.float64))
    intr = intrinsics[None].repeat(t_len, axis=0) if intrinsics.ndim == 2 else intrinsics
    trajs_2d = np.full((n_q, t_len, 2), np.nan, dtype=np.float32)
    vis = np.zeros((n_q, t_len), dtype=bool)
    for t in range(t_len):
        pts = trajs_3d_world[:, t].astype(np.float64)
        fin = np.isfinite(pts).all(axis=-1)
        if not np.any(fin):
            continue
        cam = (pts[fin] @ w2c[t, :3, :3].T) + w2c[t, :3, 3]
        z = cam[:, 2]
        in_front = z > 0.05
        k = intr[t].astype(np.float64)
        uv = np.full((cam.shape[0], 2), np.nan, dtype=np.float32)
        if np.any(in_front):
            x_n = cam[in_front, 0] / z[in_front]
            y_n = cam[in_front, 1] / z[in_front]
            u = k[0, 0] * x_n + k[0, 2]
            v = k[1, 1] * y_n + k[1, 2]
            uv[in_front, 0] = u.astype(np.float32)
            uv[in_front, 1] = v.astype(np.float32)
            vis_sub = np.zeros(cam.shape[0], dtype=bool)
            vis_sub[in_front] = (u >= 0.0) & (u < float(w)) & (v >= 0.0) & (v < float(h))
            vis[fin, t] = vis_sub
        trajs_2d[fin, t] = uv
    return trajs_2d, vis


class Stereo4DDataset(BaseSequenceDataset):
    """Loads rectified Stereo4D perspective clips (MP4 or RGB frames + NPZ annotations)."""

    dataset_name = "stereo4d"

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        max_size: int = 512,
        max_frames: Optional[int] = None,
        max_tracks: int = 256,
        query_mode: str = "first_frame",
    ):
        super().__init__(root=root, max_size=max_size, max_frames=max_frames)
        self.split = split
        self.max_tracks = max_tracks
        self.query_mode = query_mode
        self.clips = self._discover_clips()

    def _discover_clips(self) -> List[Tuple[str, Path, Path]]:
        split_dir = self.root / self.split
        search_root = split_dir if split_dir.exists() else self.root
        if not search_root.exists():
            return []
        found: List[Tuple[str, Path, Path]] = []
        for entry in sorted(search_root.iterdir()):
            if entry.is_dir():
                if (entry / "rgbs").is_dir() and (entry / "trajs_3d.npy").is_file():
                    found.append((entry.name, entry / "rgbs", entry))
                    continue
                npz = entry / "anno.npz" if (entry / "anno.npz").is_file() else (entry / "metadata.npz")
                if not npz.is_file():
                    continue
                if (entry / "rgbs").is_dir():
                    found.append((entry.name, entry / "rgbs", npz))
                elif (entry / "video.mp4").is_file():
                    found.append((entry.name, entry / "video.mp4", npz))
            elif entry.is_file() and entry.suffix == ".mp4":
                npz = entry.with_suffix(".npz")
                if npz.is_file():
                    found.append((entry.stem, entry, npz))
        return found

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> SequenceSample:
        clip_name, visual_path, npz_path = self.clips[idx]
        if visual_path.is_dir():
            rgb_files = sorted(set(list(visual_path.glob("*.jpg")) + list(visual_path.glob("*.png"))))
            rgb_tensor, orig_hw, (sx, sy) = load_rgb_frames_tensor(
                rgb_files, max_size=self.max_size, max_frames=self.max_frames
            )
        else:
            rgb_tensor, orig_hw, (sx, sy) = _load_video_frames_tensor(
                visual_path, max_size=self.max_size, max_frames=self.max_frames
            )
        t_len, _, h, w = rgb_tensor.shape

        anno: Dict[str, np.ndarray] = {}
        if npz_path.is_dir():
            for fname, key in (
                ("trajs_3d.npy", "trajs_3d"),
                ("tracks_3d.npy", "tracks_3d"),
                ("trajs_2d.npy", "trajs_2d"),
                ("tracks_2d.npy", "tracks_2d"),
                ("visibilities.npy", "visibilities"),
                ("visibs.npy", "visibs"),
                ("valids.npy", "valids"),
                ("intrinsics.npy", "intrinsics"),
                ("extrinsics.npy", "extrinsics"),
                ("camera2world.npy", "camera2world"),
            ):
                fp = npz_path / fname
                if fp.is_file():
                    anno[key] = np.load(fp, allow_pickle=False)
            if "extrinsics" in anno and "is_c2w" not in anno:
                # Stereo4D VLBM layout stores World-to-Camera extrinsics
                anno["is_c2w"] = np.asarray(False)
        else:
            raw = np.load(npz_path, allow_pickle=True)
            anno = {k: raw[k] for k in raw.files}

        t3d_key = next((k for k in ("trajs_3d", "track_coordinates", "tracks_3d") if k in anno), None)
        if t3d_key is None:
            raise KeyError(f"Stereo4D clip {npz_path} missing trajs_3d/track_coordinates")
        trajs_3d_raw = _to_nt_tracks(np.asarray(anno[t3d_key], dtype=np.float32), t_len)

        intrinsics_raw: Optional[np.ndarray] = None
        if "intrinsics" in anno:
            intrinsics_raw = np.asarray(anno["intrinsics"][:t_len], dtype=np.float32)
        elif "fov_bounds" in anno or "fov_deg" in anno:
            fov_deg = float(np.asarray(anno.get("fov_deg", 60.0)).reshape(-1)[0])
            oh, ow = orig_hw
            f = 0.5 * ow / np.tan(np.deg2rad(fov_deg) * 0.5)
            intrinsics_raw = np.array(
                [[f, 0.0, 0.5 * ow], [0.0, f, 0.5 * oh], [0.0, 0.0, 1.0]], dtype=np.float32
            )
        else:
            oh, ow = orig_hw
            f = 0.5 * ow / np.tan(np.deg2rad(60.0) * 0.5)
            intrinsics_raw = np.array(
                [[f, 0.0, 0.5 * ow], [0.0, f, 0.5 * oh], [0.0, 0.0, 1.0]], dtype=np.float32
            )

        pose_c2w_raw: Optional[np.ndarray] = None
        is_c2w = True
        if "camera2world" in anno:
            pose_c2w_raw = np.asarray(anno["camera2world"][:t_len], dtype=np.float64)
        elif "extrinsics" in anno:
            pose_c2w_raw = np.asarray(anno["extrinsics"][:t_len], dtype=np.float64)
            is_c2w = bool(anno["is_c2w"]) if "is_c2w" in anno else False

        if pose_c2w_raw is not None and pose_c2w_raw.shape[-2:] == (3, 4):
            mats4 = np.repeat(np.eye(4, dtype=np.float64)[None], pose_c2w_raw.shape[0], axis=0)
            mats4[:, :3, :4] = pose_c2w_raw
            pose_c2w_raw = mats4

        pose_valid = (
            pose_c2w_raw is not None
            and pose_c2w_raw.shape[0] == t_len
            and np.isfinite(pose_c2w_raw).all()
            and abs(float(np.linalg.det(pose_c2w_raw[0, :3, :3]))) >= 1e-4
            and float(np.min(np.abs(np.linalg.det(pose_c2w_raw[:, :3, :3])))) >= 1e-6
        )
        if not pose_valid:
            pose_c2w_raw = None

        t2d_key = next((k for k in ("trajs_2d", "tracks_2d") if k in anno), None)
        if t2d_key is not None:
            trajs_2d = _to_nt_tracks(np.asarray(anno[t2d_key], dtype=np.float32), t_len).astype(np.float32, copy=True)
            trajs_2d[..., 0] *= sx
            trajs_2d[..., 1] *= sy
            proj_vis = None
        elif pose_c2w_raw is not None:
            c2w_for_proj = pose_c2w_raw if is_c2w else np.linalg.inv(pose_c2w_raw)
            intr_scaled = intrinsics_raw.copy()
            intr_scaled[..., 0, :] *= sx
            intr_scaled[..., 1, :] *= sy
            trajs_2d, proj_vis = _project_3d_tracks_to_2d(
                trajs_3d_raw, c2w_for_proj, intr_scaled, (h, w)
            )
        else:
            trajs_2d = np.zeros((trajs_3d_raw.shape[0], t_len, 2), dtype=np.float32)
            proj_vis = None

        vis_key = next((k for k in ("visibs", "visibility", "visibilities") if k in anno), None)
        val_key = next((k for k in ("valids", "valid") if k in anno), None)
        if vis_key is not None:
            visibs = _to_nt_tracks(np.asarray(anno[vis_key], dtype=np.float32) > 0.5, t_len)
        elif proj_vis is not None:
            visibs = proj_vis
        else:
            visibs = np.isfinite(trajs_3d_raw).all(axis=-1)

        # Mask zero-filled / invisible 3D coordinates as NaN BEFORE Sim(3)/canonicalization
        trajs_3d_raw = trajs_3d_raw.copy()
        trajs_3d_raw[~visibs] = np.nan
        if val_key is not None:
            valids = _to_nt_tracks(np.asarray(anno[val_key], dtype=np.float32) > 0.5, t_len)
        else:
            # Keep valids=True even on occluded frames so Tier-2 learns visibility across occlusions
            valids = np.ones_like(visibs, dtype=bool)

        if self.query_mode == "first_frame" and (visibs[:, 0] & valids[:, 0]).any():
            valid_any = visibs[:, 0] & valids[:, 0]
        else:
            valid_any = (visibs & valids).any(axis=1)
        keep_ids = np.where(valid_any)[0]
        if len(keep_ids) == 0:
            raise ValueError(f"Stereo4D clip {clip_name} has 0 valid tracks")
        if len(keep_ids) > self.max_tracks:
            sel = np.linspace(0, len(keep_ids) - 1, self.max_tracks, dtype=np.int64)
            keep_ids = keep_ids[sel]

        trajs_2d = trajs_2d[keep_ids].copy()
        trajs_3d = trajs_3d_raw[keep_ids].copy()
        visibs = visibs[keep_ids]
        valids = valids[keep_ids].copy()

        q_frames = (
            np.zeros(len(keep_ids), dtype=np.int64)
            if (self.query_mode == "first_frame" and (visibs[:, 0] & valids[:, 0]).all())
            else np.argmax(visibs & valids, axis=1).astype(np.int64)
        )
        for n_i, qf in enumerate(q_frames):
            if qf > 0:
                valids[n_i, :qf] = False
        q_pts = trajs_2d[np.arange(len(keep_ids)), q_frames].astype(np.float32)

        extrinsics = None
        if pose_c2w_raw is not None:
            extrinsics, trajs_3d = _canonicalize_tracks_and_poses(
                pose_c2w_raw, trajs_3d, is_c2w=is_c2w
            )

        intr_out = intrinsics_raw.copy()
        intr_out[..., 0, :] *= sx
        intr_out[..., 1, :] *= sy
        if intr_out.ndim == 2:
            intr_out = np.repeat(intr_out[None], t_len, axis=0)

        return SequenceSample(
            seq_name=f"{self.split}/{clip_name}",
            dataset_name=self.dataset_name,
            rgb_tensor=rgb_tensor,
            orig_hw=orig_hw,
            scale_xy=(sx, sy),
            intrinsics=intr_out.astype(np.float32),
            gt_poses_c2w=extrinsics,
            gt_depths=None,
            query_points_2d=q_pts,
            query_frames=q_frames,
            gt_tracks_2d=trajs_2d,
            gt_tracks_3d=trajs_3d,
            gt_visibs=visibs,
            gt_valids=valids,
            meta={"split": self.split, "npz_path": str(npz_path)},
        )
