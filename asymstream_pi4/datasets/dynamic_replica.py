"""Dynamic Replica dataset loader (standardized NPZ and Meta dynamic_stereo layouts)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from .base import (
    BaseSequenceDataset,
    SequenceSample,
    _resize_dim_16,
    load_rgb_frames_tensor,
    resize_depth_stack,
)


def _canonicalize_tracks_and_poses(
    poses: np.ndarray,
    trajs_3d: np.ndarray,
    *,
    is_c2w: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Canonicalize poses and 3D tracks to Frame-0 camera world (gt_poses_c2w[0] == I)."""
    t_len = poses.shape[0]
    mats = np.asarray(poses[:t_len], dtype=np.float64)
    if mats.shape[-2:] == (3, 4):
        mats4 = np.repeat(np.eye(4, dtype=np.float64)[None], t_len, axis=0)
        mats4[:, :3, :4] = mats
        mats = mats4

    if is_c2w:
        c2w_raw = mats
        w2c0 = np.linalg.inv(c2w_raw[0])
    else:
        w2c0 = mats[0]
        c2w_raw = np.linalg.inv(mats)

    extrinsics_c2w = (w2c0[None] @ c2w_raw).astype(np.float32)
    extrinsics_c2w[0] = np.eye(4, dtype=np.float32)

    fin3d = np.isfinite(trajs_3d).all(axis=-1)
    trajs_3d_canon = np.full_like(trajs_3d, np.nan, dtype=np.float32)
    if np.any(fin3d):
        pts_w = trajs_3d[fin3d].astype(np.float64)
        trajs_3d_canon[fin3d] = ((pts_w @ w2c0[:3, :3].T) + w2c0[:3, 3]).astype(np.float32)
    return extrinsics_c2w, trajs_3d_canon


def _to_nt_tracks(arr: np.ndarray, t_len: int) -> np.ndarray:
    """Ensure track tensor has shape [N, T, ...], cropping temporal dimension to t_len."""
    if arr.ndim >= 2 and arr.shape[0] == t_len and arr.shape[1] != t_len:
        perm = (1, 0) + tuple(range(2, arr.ndim))
        return np.transpose(arr[:t_len], perm)
    if arr.ndim >= 2 and arr.shape[1] >= t_len and arr.shape[0] != t_len:
        return arr[:, :t_len]
    # Ambiguous N == T: assume [T, N, ...] matching PointOdyssey/TAP-Vid convention
    perm = (1, 0) + tuple(range(2, arr.ndim))
    return np.transpose(arr[:t_len], perm)


def _recover_w2c_from_3d_2d(
    pts_w: np.ndarray,
    uv: np.ndarray,
    max_reproj_err: float = 1.0,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Recover exact (K [3,3], w2c [4,4]) from >=16 non-degenerate 3D-2D correspondences via DLT."""
    fin = np.isfinite(pts_w).all(axis=-1) & np.isfinite(uv).all(axis=-1)
    idx = np.flatnonzero(fin)
    if len(idx) < 16:
        return None
    if len(idx) > 500:
        idx = idx[np.linspace(0, len(idx) - 1, 500, dtype=np.int64)]

    pw = pts_w[idx].astype(np.float64)
    p2 = uv[idx].astype(np.float64)

    rows = np.zeros((len(idx) * 2, 12), dtype=np.float64)
    rows[0::2, 0:3] = pw
    rows[0::2, 3] = 1.0
    rows[0::2, 8:11] = -p2[:, 0:1] * pw
    rows[0::2, 11] = -p2[:, 0]
    rows[1::2, 4:7] = pw
    rows[1::2, 7] = 1.0
    rows[1::2, 8:11] = -p2[:, 1:2] * pw
    rows[1::2, 11] = -p2[:, 1]

    try:
        _, _, vt = np.linalg.svd(rows, full_matrices=False)
        p_mat = vt[-1].reshape(3, 4)
        k_mat, r_mat, c_h, *_ = cv2.decomposeProjectionMatrix(p_mat)
    except Exception:
        return None

    if abs(float(k_mat[2, 2])) < 1e-8 or abs(float(c_h[3, 0])) < 1e-8:
        return None
    k_mat = k_mat / k_mat[2, 2]
    s_diag = np.sign(np.diag(k_mat))
    s_diag[s_diag == 0] = 1.0
    s_mat = np.diag(s_diag)
    k_mat = k_mat @ s_mat
    r_mat = s_mat @ r_mat
    if np.linalg.det(r_mat) < 0:
        r_mat = -r_mat
    cam_center = c_h[:3, 0] / c_h[3, 0]
    t_vec = -r_mat @ cam_center

    cam = (pw @ r_mat.T) + t_vec
    if float(np.median(cam[:, 2])) < 0:
        r_mat = -r_mat
        t_vec = -t_vec
        cam = -cam

    z = cam[:, 2:3]
    if float(np.min(z)) <= 1e-4:
        return None
    uv_hat = (k_mat @ cam.T).T
    uv_hat = uv_hat[:, :2] / uv_hat[:, 2:3]
    reproj_med = float(np.median(np.linalg.norm(uv_hat - p2, axis=-1)))
    if not np.isfinite(reproj_med) or reproj_med > max_reproj_err:
        return None

    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = r_mat
    w2c[:3, 3] = t_vec
    return k_mat.astype(np.float32), w2c


class DynamicReplicaDataset(BaseSequenceDataset):
    """Loads Dynamic Replica sequences from either NPZ or Meta dynamic_stereo directory layout."""

    dataset_name = "dynamic_replica"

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
        self.seq_dirs = self._discover_sequences()

    def _discover_sequences(self) -> List[Path]:
        split_dir = self.root / self.split
        search_root = split_dir if split_dir.exists() else self.root
        if not search_root.exists():
            return []
        seqs: List[Path] = []
        for cand in sorted(search_root.iterdir()):
            if not cand.is_dir() or cand.name.startswith("_"):
                continue
            if cand.name.endswith("_right") and (search_root / f"{cand.name[:-6]}_left").is_dir():
                continue
            has_img_dir = (
                (cand / "rgbs").is_dir()
                or (cand / "left" / "images").is_dir()
                or (cand / "images").is_dir()
            )
            has_npz = has_img_dir and (
                (cand / "anno.npz").is_file() or (cand / "trajectories.npz").is_file()
            )
            traj_dir = (
                (cand / "left" / "trajectories")
                if (cand / "left" / "trajectories").is_dir()
                else (cand / "trajectories")
            )
            has_traj_files = traj_dir.is_dir() and (
                any(traj_dir.glob("*.npz")) or any(traj_dir.glob("*.pth"))
            )
            has_meta_stereo = has_img_dir and (
                has_traj_files
                or (cand / "trajectories.pth").is_file()
                or (cand / "frame_annotations_left.jgz").is_file()
            )
            if has_npz or has_meta_stereo:
                seqs.append(cand)
        return seqs

    def __len__(self) -> int:
        return len(self.seq_dirs)

    @staticmethod
    def _to_numpy(val: Any) -> np.ndarray:
        if isinstance(val, torch.Tensor):
            return val.detach().cpu().numpy()
        return np.asarray(val)

    def _load_meta_stereo_annotations(
        self, seq_dir: Path, t_len: int, orig_hw: Tuple[int, int]
    ) -> Dict[str, Any]:
        traj_dir = (
            (seq_dir / "left" / "trajectories")
            if (seq_dir / "left" / "trajectories").is_dir()
            else (seq_dir / "trajectories")
        )
        traj_npz = sorted(traj_dir.glob("*.npz")) if traj_dir.is_dir() else []
        anno_dict: Dict[str, Any] = {}
        if traj_npz:
            td = np.load(traj_npz[0], allow_pickle=True)
            for k in td.files:
                anno_dict[k] = td[k]
        else:
            pth_files = sorted(traj_dir.glob("*.pth")) if traj_dir.is_dir() else []
            if not pth_files and (seq_dir / "trajectories.pth").is_file():
                pth_files = [seq_dir / "trajectories.pth"]
            if len(pth_files) == 1:
                obj = torch.load(pth_files[0], map_location="cpu", weights_only=False)
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if k == "img":
                            continue
                        arr = self._to_numpy(v)
                        if k in ("trajs_2d", "traj_2d", "verts_2d", "tracks_2d", "pts_2d") and arr.ndim >= 2 and arr.shape[-1] > 2:
                            arr = arr[..., :2]
                        anno_dict[k] = arr
            elif len(pth_files) >= t_len:
                list_3d: List[np.ndarray] = []
                list_2d: List[np.ndarray] = []
                list_vis: List[np.ndarray] = []
                list_val: List[np.ndarray] = []
                k3 = k2 = kv = ka = None
                for i, p in enumerate(pth_files[:t_len]):
                    f = torch.load(p, map_location="cpu", weights_only=False)
                    if not isinstance(f, dict):
                        break
                    if i == 0:
                        k3 = next((k for k in ("traj_3d_world", "trajs_3d", "traj_3d", "verts_3d", "tracks_3d", "verts", "pts_3d") if k in f), None)
                        k2 = next((k for k in ("trajs_2d", "traj_2d", "verts_2d", "tracks_2d", "pts_2d") if k in f), None)
                        kv = next((k for k in ("verts_inds_vis", "visibs", "visibility", "visibles") if k in f), None)
                        ka = next((k for k in ("valids", "valid") if k in f), None)
                    if k3 is not None and k3 in f:
                        list_3d.append(self._to_numpy(f[k3]).astype(np.float32, copy=False))
                    if k2 is not None and k2 in f:
                        a2 = self._to_numpy(f[k2]).astype(np.float32, copy=False)
                        if a2.ndim >= 2 and a2.shape[-1] > 2:
                            a2 = a2[..., :2]
                        list_2d.append(a2)
                    if kv is not None and kv in f:
                        av = self._to_numpy(f[kv])
                        if av.ndim == 2 and av.shape[-1] == 1:
                            av = av[..., 0]
                        list_vis.append(av)
                    if ka is not None and ka in f:
                        aa = self._to_numpy(f[ka])
                        if aa.ndim == 2 and aa.shape[-1] == 1:
                            aa = aa[..., 0]
                        list_val.append(aa)
                    del f

                if len(list_3d) == t_len:
                    anno_dict["trajs_3d"] = np.stack(list_3d, axis=0)
                if len(list_2d) == t_len:
                    anno_dict["trajs_2d"] = np.stack(list_2d, axis=0)
                if len(list_vis) == t_len:
                    anno_dict["visibs"] = np.stack(list_vis, axis=0)
                if len(list_val) == t_len:
                    anno_dict["valids"] = np.stack(list_val, axis=0)

        jgz_candidates = [
            seq_dir / "frame_annotations_left.jgz",
            seq_dir / f"frame_annotations_{self.split}.jgz",
            seq_dir.parent / f"frame_annotations_{self.split}.jgz",
            seq_dir.parent / "frame_annotations_left.jgz",
        ]
        jgz_path = next((p for p in jgz_candidates if p.is_file()), None)
        if jgz_path is not None:
            with gzip.open(jgz_path, "rt", encoding="utf-8") as fh:
                records = json.load(fh)
            if jgz_path.parent == seq_dir.parent and isinstance(records, list):
                exact = [r for r in records if r.get("sequence_name") == seq_dir.name]
                if not exact:
                    exact = [
                        r
                        for r in records
                        if r.get("sequence_name")
                        and (str(r.get("sequence_name")) in seq_dir.name or seq_dir.name in str(r.get("sequence_name")))
                    ]
                records = exact
            records = sorted(
                records,
                key=lambda r: int(r.get("frame_number", 0)) if isinstance(r, dict) else 0,
            )[:t_len]
            extrinsics = []
            intrinsics = []
            h0, w0 = orig_hw
            for rec in records:
                vp = rec.get("viewpoint", {})
                r_mat = np.asarray(vp.get("R", np.eye(3)), dtype=np.float64).reshape(3, 3)
                t_vec = np.asarray(vp.get("T", np.zeros(3)), dtype=np.float64).reshape(3)
                w2c = np.eye(4, dtype=np.float64)
                w2c[:3, :3] = r_mat
                w2c[:3, 3] = t_vec
                extrinsics.append(w2c)

                fl = vp.get("focal_length", [1.0, 1.0])
                pp = vp.get("principal_point", [0.0, 0.0])
                fx = float(fl[0]) * (w0 * 0.5) if abs(float(fl[0])) < 20.0 else float(fl[0])
                fy = float(fl[1] if len(fl) > 1 else fl[0]) * (h0 * 0.5) if abs(float(fl[0])) < 20.0 else float(fl[1])
                cx = (0.5 - 0.5 * float(pp[0])) * w0 if abs(float(pp[0])) <= 2.0 else float(pp[0])
                cy = (0.5 - 0.5 * float(pp[1])) * h0 if abs(float(pp[1])) <= 2.0 else float(pp[1])
                k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
                intrinsics.append(k_mat)

            if len(extrinsics) >= t_len and "extrinsics" not in anno_dict:
                anno_dict["extrinsics"] = np.stack(extrinsics[:t_len], axis=0)
            if len(intrinsics) >= t_len and "intrinsics" not in anno_dict:
                anno_dict["intrinsics"] = np.stack(intrinsics[:t_len], axis=0)

        if (
            "extrinsics" not in anno_dict
            and "camera2world" not in anno_dict
            and "poses_c2w" not in anno_dict
            and "trajs_3d" in anno_dict
            and "trajs_2d" in anno_dict
        ):
            h0, w0 = orig_hw
            pts0 = np.asarray(anno_dict["trajs_3d"][0], dtype=np.float64)
            uv0 = np.asarray(anno_dict["trajs_2d"][0, ..., :2], dtype=np.float64)
            in0 = (uv0[:, 0] >= 0.0) & (uv0[:, 0] < float(w0)) & (uv0[:, 1] >= 0.0) & (uv0[:, 1] < float(h0))
            if "visibs" in anno_dict:
                in0 = in0 & (np.asarray(anno_dict["visibs"][0], dtype=np.float32) > 0.5)
            rec = _recover_w2c_from_3d_2d(pts0[in0], uv0[in0])
            if rec is not None:
                k0, w2c0 = rec
                anno_dict["w2c_frame0"] = w2c0
                if "intrinsics" not in anno_dict:
                    anno_dict["intrinsics"] = np.repeat(k0[None], t_len, axis=0)

        return anno_dict

    def __getitem__(self, idx: int) -> SequenceSample:
        seq_dir = self.seq_dirs[idx]
        if (seq_dir / "rgbs").is_dir():
            img_dir = seq_dir / "rgbs"
        elif (seq_dir / "left" / "images").is_dir():
            img_dir = seq_dir / "left" / "images"
        else:
            img_dir = seq_dir / "images"
        rgb_files = sorted(set(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))))
        rgb_tensor, orig_hw, (sx, sy) = load_rgb_frames_tensor(
            rgb_files, max_size=self.max_size, max_frames=self.max_frames
        )
        t_len, _, h, w = rgb_tensor.shape

        npz_path = seq_dir / "anno.npz" if (seq_dir / "anno.npz").is_file() else (seq_dir / "trajectories.npz")
        if npz_path.is_file():
            raw = np.load(npz_path, allow_pickle=True)
            anno: Dict[str, Any] = {k: raw[k] for k in raw.files}
        else:
            anno = self._load_meta_stereo_annotations(seq_dir, t_len, orig_hw)

        # Resolve 2D / 3D trajectory keys
        t2d_key = next((k for k in ("trajs_2d", "traj_2d", "tracks_2d", "verts_2d", "pts_2d") if k in anno), None)
        t3d_key = next((k for k in ("traj_3d_world", "trajs_3d", "traj_3d", "tracks_3d", "verts_3d", "verts", "pts_3d") if k in anno), None)
        vis_key = next((k for k in ("verts_inds_vis", "visibs", "visibility", "visibles") if k in anno), None)
        val_key = next((k for k in ("valids", "valid") if k in anno), None)

        if t3d_key is None:
            raise KeyError(f"DynamicReplica sequence {seq_dir} missing 3D tracks in {list(anno.keys())}")
        trajs_3d = _to_nt_tracks(np.asarray(anno[t3d_key], dtype=np.float32), t_len)
        n_tracks = trajs_3d.shape[0]
        if t2d_key is not None:
            trajs_2d = _to_nt_tracks(np.asarray(anno[t2d_key], dtype=np.float32), t_len)
            if trajs_2d.shape[-1] > 2:
                trajs_2d = trajs_2d[..., :2]
            in_bounds = (
                (trajs_2d[..., 0] >= 0.0)
                & (trajs_2d[..., 0] < float(orig_hw[1]))
                & (trajs_2d[..., 1] >= 0.0)
                & (trajs_2d[..., 1] < float(orig_hw[0]))
            )
            trajs_2d = trajs_2d.copy()
            trajs_2d[..., 0] *= sx
            trajs_2d[..., 1] *= sy
        else:
            trajs_2d = None
            in_bounds = None

        if vis_key is not None:
            visibs = _to_nt_tracks(np.asarray(anno[vis_key], dtype=np.float32) > 0.5, t_len)
            if in_bounds is not None:
                visibs = visibs & in_bounds
        else:
            visibs = np.isfinite(trajs_3d).all(axis=-1)
            if in_bounds is not None:
                visibs = visibs & in_bounds
        valids = (
            _to_nt_tracks(np.asarray(anno[val_key], dtype=np.float32) > 0.5, t_len)
            if val_key
            else np.ones_like(visibs, dtype=bool)
        )

        intrinsics = None
        if "intrinsics" in anno:
            intr = np.asarray(anno["intrinsics"][:t_len], dtype=np.float32).copy()
            intr[..., 0, :] *= sx
            intr[..., 1, :] *= sy
            intrinsics = intr

        pose_raw = None
        is_c2w = True
        if "camera2world" in anno or "poses_c2w" in anno:
            ckey = "camera2world" if "camera2world" in anno else "poses_c2w"
            pose_raw = np.asarray(anno[ckey][:t_len])
            is_c2w = True
        elif "extrinsics" in anno:
            pose_raw = np.asarray(anno["extrinsics"][:t_len])
            is_c2w = bool(anno["is_c2w"]) if "is_c2w" in anno else False

        extrinsics = None
        if pose_raw is not None:
            extrinsics, trajs_3d = _canonicalize_tracks_and_poses(pose_raw, trajs_3d, is_c2w=is_c2w)
        elif "w2c_frame0" in anno:
            w2c0 = np.asarray(anno["w2c_frame0"], dtype=np.float64)
            fin3d = np.isfinite(trajs_3d).all(axis=-1)
            canon = np.full_like(trajs_3d, np.nan, dtype=np.float32)
            if np.any(fin3d):
                pts_w = trajs_3d[fin3d].astype(np.float64)
                canon[fin3d] = ((pts_w @ w2c0[:3, :3].T) + w2c0[:3, 3]).astype(np.float32)
            trajs_3d = canon

        if trajs_2d is None:
            if extrinsics is not None and intrinsics is not None:
                from .stereo4d import _project_3d_tracks_to_2d

                trajs_2d, proj_vis = _project_3d_tracks_to_2d(trajs_3d, extrinsics, intrinsics, (h, w))
                if vis_key is None:
                    visibs = proj_vis
            else:
                trajs_2d = np.zeros((n_tracks, t_len, 2), dtype=np.float32)

        if self.query_mode == "first_frame" and (visibs[:, 0] & valids[:, 0]).any():
            valid_any = visibs[:, 0] & valids[:, 0]
        else:
            valid_any = (visibs & valids).any(axis=1)
        keep_ids = np.where(valid_any)[0]
        if len(keep_ids) > self.max_tracks:
            sel = np.linspace(0, len(keep_ids) - 1, self.max_tracks, dtype=np.int64)
            keep_ids = keep_ids[sel]

        trajs_2d = trajs_2d[keep_ids].copy()
        trajs_3d = trajs_3d[keep_ids].copy()
        visibs = visibs[keep_ids]
        valids = valids[keep_ids]

        q_frames = (
            np.zeros(len(keep_ids), dtype=np.int64)
            if (self.query_mode == "first_frame" and (visibs[:, 0] & valids[:, 0]).all())
            else np.argmax(visibs & valids, axis=1).astype(np.int64)
        )
        q_pts = trajs_2d[np.arange(len(keep_ids)), q_frames].astype(np.float32)

        gt_depths = None
        depth_dir = seq_dir / "depths" if (seq_dir / "depths").is_dir() else (seq_dir / "left" / "depths")
        if depth_dir.is_dir():
            depth_files = sorted(set(list(depth_dir.glob("*.png")) + list(depth_dir.glob("*.npy"))))[:t_len]
            if len(depth_files) == t_len:
                d_list = []
                for dp in depth_files:
                    if dp.suffix == ".npy":
                        d_list.append(np.load(dp).astype(np.float32))
                    else:
                        d16 = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
                        if d16 is not None:
                            d_list.append(d16.astype(np.float32) / 1000.0)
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
