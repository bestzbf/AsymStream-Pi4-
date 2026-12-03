"""TAPVid-3D (.npz) dataset loader supporting ADT, PStudio, DriveTrack & query_first/strided."""

from __future__ import annotations

import io
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

from .base import BaseSequenceDataset, SequenceSample, _resize_dim_16
from .tapvid3d_splits import TAPVID3D_MINIVAL_FILES


def _decode_tapvid_video(video_arr: np.ndarray, max_size: int, max_frames: Optional[int]) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[float, float]]:
    """Decode either uint8 [T, H, W, 3] or list/array of encoded JPEG bytes."""
    if video_arr.dtype == object or video_arr.ndim == 1:
        frames_rgb = []
        limit = len(video_arr) if max_frames is None else min(len(video_arr), max_frames)
        for i in range(limit):
            raw = np.frombuffer(video_arr[i], dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        vid = np.stack(frames_rgb, axis=0)
    else:
        vid = video_arr[:max_frames] if max_frames is not None else video_arr

    t_len, orig_h, orig_w, _ = vid.shape
    new_h, new_w = _resize_dim_16(orig_h, orig_w, max_size)
    sx = new_w / float(orig_w)
    sy = new_h / float(orig_h)
    if (orig_h, orig_w) != (new_h, new_w):
        resized = np.empty((t_len, new_h, new_w, 3), dtype=np.uint8)
        for i in range(t_len):
            resized[i] = cv2.resize(vid[i], (new_w, new_h), interpolation=cv2.INTER_AREA)
        vid = resized
    tensor = torch.from_numpy(vid.copy()).permute(0, 3, 1, 2).float().div_(255.0)
    return tensor, (orig_h, orig_w), (sx, sy)


class TAPVid3DDataset(BaseSequenceDataset):
    """Loads TAPVid-3D .npz files (ADT, PStudio, DriveTrack) with query_first/strided support."""

    dataset_name = "tapvid3d"

    def __init__(
        self,
        root: str | Path,
        subset: Optional[str] = None,  # None (all) | adt | pstudio | drivetrack
        query_mode: str = "query_first",  # query_first | strided
        stride_step: int = 15,
        max_size: int = 512,
        max_frames: Optional[int] = None,
        minival: bool = False,
        strict_minival: bool = True,
    ):
        super().__init__(root=root, max_size=max_size, max_frames=max_frames)
        self.subset = subset
        self.query_mode = query_mode
        self.stride_step = stride_step
        self.minival = minival
        self.strict_minival = strict_minival
        self.npz_files = self._discover_npz()

    def _discover_npz(self) -> List[Path]:
        if not self.root.exists():
            return []
        search_root = self.root / self.subset if self.subset else self.root
        if not search_root.exists():
            return []
        discovered = sorted(search_root.rglob("*.npz"))
        if not self.minival:
            return discovered
        if self.subset not in TAPVID3D_MINIVAL_FILES:
            raise ValueError(
                f"minival=True requires subset in {sorted(TAPVID3D_MINIVAL_FILES)}, got {self.subset!r}"
            )
        expected = TAPVID3D_MINIVAL_FILES[self.subset]
        by_name = {p.name: p for p in discovered}
        missing = [name for name in expected if name not in by_name]
        if missing and self.strict_minival:
            raise FileNotFoundError(
                f"Incomplete TAPVid-3D {self.subset} minival under {search_root}: "
                f"found {len(expected) - len(missing)}/{len(expected)} official clips "
                f"(missing e.g. {missing[:5]})"
            )
        return [by_name[name] for name in expected if name in by_name]

    def __len__(self) -> int:
        return len(self.npz_files)

    def __getitem__(self, idx: int) -> SequenceSample:
        npz_path = self.npz_files[idx]
        data = np.load(npz_path, allow_pickle=True)
        vid_key = "images_jpeg_bytes" if "images_jpeg_bytes" in data else "video"
        rgb_tensor, orig_hw, (sx, sy) = _decode_tapvid_video(
            data[vid_key], max_size=self.max_size, max_frames=self.max_frames
        )
        t_len = rgb_tensor.shape[0]

        # Official TAPVid-3D keys: tracks_XYZ [N, T, 3] or [T, N, 3], visibility [N, T] or [T, N], queries_xyt [N, 3]
        tracks_xyz = np.asarray(data["tracks_XYZ"], dtype=np.float32)
        vis = np.asarray(data["visibility"], dtype=bool)
        if tracks_xyz.shape[0] == t_len and tracks_xyz.shape[1] != t_len:
            tracks_xyz = np.transpose(tracks_xyz, (1, 0, 2))
            vis = np.transpose(vis, (1, 0))
        else:
            tracks_xyz = tracks_xyz[:, :t_len]
            vis = vis[:, :t_len]

        intr = None
        if "fx_fy_cx_cy" in data:
            fx, fy, cx, cy = [float(x) for x in data["fx_fy_cx_cy"]]
            k_mat = np.array(
                [[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
            intr = np.repeat(k_mat[None], t_len, axis=0)
        elif "intrinsics" in data:
            intr = np.asarray(data["intrinsics"][:t_len], dtype=np.float32).copy()
            intr[..., 0, :] *= sx
            intr[..., 1, :] *= sy

        # Recover 2D projections if not explicitly stored
        if "tracks_2d" in data:
            tracks_2d = np.asarray(data["tracks_2d"], dtype=np.float32)[:, :t_len].copy()
            tracks_2d[..., 0] *= sx
            tracks_2d[..., 1] *= sy
        elif intr is not None:
            z = np.clip(tracks_xyz[..., 2:3], 1e-4, None)
            u = intr[None, :, 0, 0] * (tracks_xyz[..., 0] / z[..., 0]) + intr[None, :, 0, 2]
            v = intr[None, :, 1, 1] * (tracks_xyz[..., 1] / z[..., 0]) + intr[None, :, 1, 2]
            tracks_2d = np.stack((u, v), axis=-1).astype(np.float32)
        else:
            tracks_2d = np.zeros((*tracks_xyz.shape[:2], 2), dtype=np.float32)

        if "queries_xyt" in data and self.query_mode == "query_first":
            qxyt = np.asarray(data["queries_xyt"], dtype=np.float32)
            q_frames = np.clip(qxyt[:, 2].astype(np.int64), 0, t_len - 1)
            q_pts = np.stack((qxyt[:, 0] * sx, qxyt[:, 1] * sy), axis=-1).astype(np.float32)
            out_3d, out_2d, out_vis = tracks_xyz, tracks_2d, vis
        elif self.query_mode == "strided":
            # Expand each trajectory across multiple strided visible query start frames
            q_pts_l, q_frames_l, o3d_l, o2d_l, ovis_l = [], [], [], [], []
            for n in range(tracks_xyz.shape[0]):
                vis_frames = np.where(vis[n])[0]
                if len(vis_frames) == 0:
                    continue
                chosen = vis_frames[:: max(1, self.stride_step)]
                for qf in chosen:
                    q_frames_l.append(int(qf))
                    q_pts_l.append(tracks_2d[n, qf])
                    o3d_l.append(tracks_xyz[n])
                    o2d_l.append(tracks_2d[n])
                    ovis_l.append(vis[n])
            q_frames = np.asarray(q_frames_l, dtype=np.int64)
            q_pts = np.asarray(q_pts_l, dtype=np.float32)
            out_3d = np.asarray(o3d_l, dtype=np.float32)
            out_2d = np.asarray(o2d_l, dtype=np.float32)
            out_vis = np.asarray(ovis_l, dtype=bool)
        else:
            q_frames = np.argmax(vis, axis=1).astype(np.int64)
            q_pts = tracks_2d[np.arange(tracks_2d.shape[0]), q_frames].astype(np.float32)
            out_3d, out_2d, out_vis = tracks_xyz, tracks_2d, vis

        gt_poses = None
        if "extrinsics" in data:
            gt_poses = np.asarray(data["extrinsics"][:t_len], dtype=np.float32)

        ds_tag = f"{self.dataset_name}_{self.subset or 'all'}"
        if self.minival:
            ds_tag = f"{ds_tag}_minival"
        return SequenceSample(
            seq_name=npz_path.relative_to(self.root).as_posix(),
            dataset_name=ds_tag,
            rgb_tensor=rgb_tensor,
            orig_hw=orig_hw,
            scale_xy=(sx, sy),
            intrinsics=intr,
            gt_poses_c2w=gt_poses,
            query_points_2d=q_pts,
            query_frames=q_frames,
            gt_tracks_2d=out_2d,
            gt_tracks_3d=out_3d,
            gt_visibs=out_vis,
            gt_valids=np.isfinite(out_3d).all(axis=-1),
            meta={"query_mode": self.query_mode, "path": str(npz_path)},
        )
