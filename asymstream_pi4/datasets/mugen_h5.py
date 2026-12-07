"""Multi-domain streaming clip dataset over pre-packed Mugen HDF5 + PointOdyssey train/val.

Supports:
  - /data7/mugen/{dl3dv, waymo, scannet, scannetpp, wildrgbd, vkitti}.h5
      Schema: <split>/<scene>/{images: (T,560,560,3) uint8, depths: (T,560,560) f32,
                               extrinsics: (T,4,4) f32 [w2c OpenCV!], intrinsics: (T,3,3) f32}
      CRITICAL:
        * All Mugen HDF5 `extrinsics` are world-to-camera (w2c) OpenCV -> inverted to c2w.
        * `waymo.h5` interleaves 5 cameras every frame (stride 5 gives a single continuous camera!).
        * `hm3d.h5` is truncated/corrupted on B200 and explicitly excluded.
  - /data5/d4rt_dataset/PointOdyssey/{train, val} (STRICTLY excluding `test`!)

All sampled clips pass strict pose finiteness, rotation-continuity (<= max_rot_deg/step),
non-teleport, and non-trivial motion spread checks before returning.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    import h5py
except ImportError:  # pragma: no cover
    h5py = None


@dataclass(frozen=True)
class DomainSpec:
    """Configuration for one multi-domain streaming video source."""

    name: str
    kind: str  # "mugen_h5" | "pointodyssey"
    path: str
    split: str = "train"
    weight: float = 1.0
    cam_stride: int = 1  # 5 for Waymo interleaved 5-camera streams
    temp_strides: Tuple[int, ...] = (1,)
    max_rot_deg: float = 25.0
    max_depth: float = 150.0


@dataclass
class StreamingClipSample:
    """One validated contiguous multi-chunk video clip ready for LatentAdapter v2 training."""

    domain: str
    scene_id: str
    rgb_tensor: torch.Tensor  # [L, 3, H, W] float32 in [0, 1]
    gt_poses_c2w: np.ndarray  # [L, 4, 4] float32, canonicalized to frame 0 = I
    gt_depths: Optional[np.ndarray]  # [L, H, W] float32 optical-axis depth (invalid <= 0 / NaN)
    chunks: List[List[int]]  # local index lists into [0, L), e.g., 4 chunks of 40 frames


def default_b200_train_domains(
    mugen_root: str = "/data7/mugen",
    pointodyssey_root: str = "/data5/d4rt_dataset/PointOdyssey",
) -> List[DomainSpec]:
    """Balanced real+synthetic multi-domain training mixture (ZERO test/benchmark leakage)."""
    mroot = Path(mugen_root)
    specs = [
        DomainSpec(
            name="dl3dv",
            kind="mugen_h5",
            path=str(mroot / "dl3dv.h5"),
            split="train",
            weight=0.35,
            cam_stride=1,
            temp_strides=(1,),
            max_rot_deg=25.0,
            max_depth=120.0,
        ),
        DomainSpec(
            name="waymo",
            kind="mugen_h5",
            path=str(mroot / "waymo.h5"),
            split="train",
            weight=0.15,
            cam_stride=5,
            temp_strides=(1,),
            max_rot_deg=20.0,
            max_depth=150.0,
        ),
        DomainSpec(
            name="scannet",
            kind="mugen_h5",
            path=str(mroot / "scannet.h5"),
            split="train",
            weight=0.12,
            cam_stride=1,
            temp_strides=(2,),
            max_rot_deg=20.0,
            max_depth=25.0,
        ),
        DomainSpec(
            name="scannetpp",
            kind="mugen_h5",
            path=str(mroot / "scannetpp.h5"),
            split="train",
            weight=0.08,
            cam_stride=1,
            temp_strides=(1,),
            max_rot_deg=22.0,
            max_depth=25.0,
        ),
        DomainSpec(
            name="wildrgbd",
            kind="mugen_h5",
            path=str(mroot / "wildrgbd.h5"),
            split="train",
            weight=0.12,
            cam_stride=1,
            temp_strides=(1,),
            max_rot_deg=20.0,
            max_depth=25.0,
        ),
        DomainSpec(
            name="vkitti",
            kind="mugen_h5",
            path=str(mroot / "vkitti.h5"),
            split="train",
            weight=0.06,
            cam_stride=1,
            temp_strides=(1,),
            max_rot_deg=20.0,
            max_depth=150.0,
        ),
        DomainSpec(
            name="pointodyssey",
            kind="pointodyssey",
            path=str(pointodyssey_root),
            split="train",
            weight=0.12,
            cam_stride=1,
            temp_strides=(1, 2),
            max_rot_deg=25.0,
            max_depth=150.0,
        ),
    ]
    return [s for s in specs if Path(s.path).exists()]


def default_b200_val_domains(
    mugen_root: str = "/data7/mugen",
    pointodyssey_root: str = "/data5/d4rt_dataset/PointOdyssey",
) -> List[DomainSpec]:
    """Held-out multi-domain validation splits (zero overlap with Oxford/TUM/Bonn/Sintel/PO-test/PStudio)."""
    mroot = Path(mugen_root)
    specs = [
        DomainSpec(
            name="waymo_val",
            kind="mugen_h5",
            path=str(mroot / "waymo.h5"),
            split="test",
            weight=1.0,
            cam_stride=5,
            temp_strides=(1,),
            max_rot_deg=20.0,
            max_depth=150.0,
        ),
        DomainSpec(
            name="scannet_val",
            kind="mugen_h5",
            path=str(mroot / "scannet.h5"),
            split="test",
            weight=1.0,
            cam_stride=1,
            temp_strides=(3,),
            max_rot_deg=20.0,
            max_depth=25.0,
        ),
        DomainSpec(
            name="scannetpp_val",
            kind="mugen_h5",
            path=str(mroot / "scannetpp.h5"),
            split="test",
            weight=1.0,
            cam_stride=1,
            temp_strides=(1,),
            max_rot_deg=22.0,
            max_depth=25.0,
        ),
        DomainSpec(
            name="pointodyssey_val",
            kind="pointodyssey",
            path=str(pointodyssey_root),
            split="val",
            weight=1.0,
            cam_stride=1,
            temp_strides=(1,),
            max_rot_deg=25.0,
            max_depth=150.0,
        ),
    ]
    return [s for s in specs if Path(s.path).exists()]


def build_streaming_chunk_indices(
    clip_len: int,
    num_chunks: int,
    chunk_new: int,
    overlap: int,
) -> List[List[int]]:
    """Construct exact overlapping chunk index lists [K x W] over local indices [0, clip_len)."""
    if clip_len <= overlap + chunk_new:
        return [list(range(clip_len))]
    chunks: List[List[int]] = []
    cur = 0
    for k in range(num_chunks):
        if k == 0:
            end = min(clip_len, cur + chunk_new + overlap)
            chunks.append(list(range(cur, end)))
            cur = end
        else:
            if cur >= clip_len:
                break
            ov_start = max(0, cur - overlap)
            end = min(clip_len, cur + chunk_new)
            chunks.append(list(range(ov_start, end)))
            cur = end
    return chunks


def invert_w2c_to_canonical_c2w(
    w2c: np.ndarray,
    max_rot_deg: float = 25.0,
    min_spread: float = 1e-3,
) -> Optional[np.ndarray]:
    """Invert OpenCV world-to-camera [L,4,4] to frame-0-canonical camera-to-world [L,4,4].

    Returns None if any pose is non-finite, non-SO(3), has a rotation discontinuity > max_rot_deg,
    has a massive translation teleport, or has near-zero camera motion (< min_spread).
    """
    arr = np.asarray(w2c, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4) or arr.shape[0] < 4:
        return None
    if not np.isfinite(arr).all():
        return None

    # Check bottom row and rotation orthogonality / determinant
    if float(np.max(np.abs(arr[:, 3, :] - np.array([0.0, 0.0, 0.0, 1.0])))) > 1e-3:
        return None
    rots = arr[:, :3, :3]
    dets = np.linalg.det(rots)
    if not np.all(np.abs(dets - 1.0) < 2e-2):
        return None

    try:
        c2w_raw = np.linalg.inv(arr)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(c2w_raw).all():
        return None

    # Canonicalize to frame 0 = Identity: c2w_canon[t] = w2c[0] @ c2w_raw[t]
    c2w = arr[0][None] @ c2w_raw
    c2w[:, 3, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    # Continuity checks: consecutive rotation & non-teleporting translation
    r_rel = np.einsum("tji,tjk->tik", c2w[:-1, :3, :3], c2w[1:, :3, :3])
    traces = np.trace(r_rel, axis1=1, axis2=2)
    angles_deg = np.degrees(np.arccos(np.clip((traces - 1.0) * 0.5, -1.0, 1.0)))
    if float(np.max(angles_deg)) > float(max_rot_deg):
        return None

    centers = c2w[:, :3, 3]
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    med_step = float(np.median(steps))
    if med_step > 1e-5 and float(np.max(steps)) > max(12.0 * med_step, 5.0 * float(np.quantile(steps, 0.95)) + 1e-2):
        return None

    spread = float(np.linalg.norm(centers - centers.mean(axis=0, keepdims=True), axis=-1).mean())
    if spread < float(min_spread):
        return None

    return c2w.astype(np.float32)


def crop_and_resize_rgbd(
    images_u8: np.ndarray,
    depths_f32: Optional[np.ndarray],
    target_hw: Tuple[int, int],
    rng: Optional[random.Random] = None,
    max_depth: float = 150.0,
) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
    """Aspect-preserving cover-crop + resize of RGB [L,H,W,3] uint8 and Depth [L,H,W] float32.

    Cropping + resizing preserves exact pinhole optical-axis Z-depth values without scale distortion.
    """
    th, tw = int(target_hw[0]), int(target_hw[1])
    _, src_h, src_w, _ = images_u8.shape
    target_ar = tw / float(th)
    src_ar = src_w / float(src_h)

    if abs(src_ar - target_ar) > 1e-3:
        if src_ar > target_ar:
            crop_h = src_h
            crop_w = max(16, int(round(src_h * target_ar)))
        else:
            crop_w = src_w
            crop_h = max(16, int(round(src_w / target_ar)))
        max_y = max(0, src_h - crop_h)
        max_x = max(0, src_w - crop_w)
        if rng is not None:
            y0 = rng.randint(0, max_y) if max_y > 0 else 0
            x0 = rng.randint(0, max_x) if max_x > 0 else 0
        else:
            y0 = max_y // 2
            x0 = max_x // 2
        images_u8 = images_u8[:, y0 : y0 + crop_h, x0 : x0 + crop_w, :]
        if depths_f32 is not None:
            depths_f32 = depths_f32[:, y0 : y0 + crop_h, x0 : x0 + crop_w]

    rgb_t = torch.from_numpy(np.ascontiguousarray(images_u8)).permute(0, 3, 1, 2).float().div_(255.0)
    if rgb_t.shape[-2:] != (th, tw):
        rgb_t = F.interpolate(rgb_t, size=(th, tw), mode="bilinear", align_corners=False)

    out_depths: Optional[np.ndarray] = None
    if depths_f32 is not None:
        d = np.asarray(depths_f32, dtype=np.float32)
        d = np.where(np.isfinite(d) & (d > 0.02) & (d < float(max_depth)), d, 0.0)
        if d.shape[-2:] != (th, tw):
            dt = torch.from_numpy(np.ascontiguousarray(d)).unsqueeze(1)
            dt = F.interpolate(dt, size=(th, tw), mode="nearest")
            d = dt[:, 0].numpy()
        out_depths = d.astype(np.float32)

    return rgb_t, out_depths


class MugenH5MultiDomainSampler:
    """Fast lazy-handle multi-domain streaming clip sampler for Phase 2 LatentAdapter v2."""

    def __init__(
        self,
        domains: Sequence[DomainSpec],
        num_chunks: int = 4,
        chunk_new: int = 32,
        overlap: int = 8,
        target_hw_choices: Sequence[Tuple[int, int]] = ((384, 512),),
        depth_samples_per_chunk: int = 4,
        strict_full_len: bool = False,
        seed: int = 42,
    ):
        if not domains:
            raise ValueError("MugenH5MultiDomainSampler requires at least one DomainSpec")
        self.domains = list(domains)
        self.num_chunks = int(num_chunks)
        self.chunk_new = int(chunk_new)
        self.overlap = int(overlap)
        self.clip_len = self.overlap + self.num_chunks * self.chunk_new
        self.target_hw_choices = list(target_hw_choices)
        self.depth_samples_per_chunk = int(depth_samples_per_chunk)
        self.strict_full_len = bool(strict_full_len)
        self.rng = random.Random(seed)

        self._h5_handles: Dict[str, "h5py.File"] = {}
        self._scene_index: Dict[str, List[str]] = {}
        self._po_dirs: Dict[str, List[Path]] = {}
        self._weights: List[float] = []

        for spec in self.domains:
            if spec.kind == "mugen_h5":
                if h5py is None:
                    raise ImportError("h5py is required to read Mugen HDF5 datasets")
                f = h5py.File(spec.path, "r")
                self._h5_handles[spec.name] = f
                grp = f[spec.split]
                keys = sorted(grp.keys())
                self._scene_index[spec.name] = keys
            elif spec.kind == "pointodyssey":
                split_dir = Path(spec.path) / spec.split
                if not split_dir.is_dir():
                    raise FileNotFoundError(f"PointOdyssey split directory not found: {split_dir}")
                dirs = [
                    p
                    for p in sorted(split_dir.iterdir())
                    if p.is_dir() and (p / "rgbs").is_dir() and (p / "anno.npz").is_file()
                ]
                self._po_dirs[spec.name] = dirs
                self._scene_index[spec.name] = [p.name for p in dirs]
            else:
                raise ValueError(f"Unsupported domain kind: {spec.kind}")
            self._weights.append(float(spec.weight))

    def close(self) -> None:
        for f in self._h5_handles.values():
            try:
                f.close()
            except Exception:
                pass
        self._h5_handles.clear()

    def domain_counts(self) -> Dict[str, int]:
        return {spec.name: len(self._scene_index[spec.name]) for spec in self.domains}

    def _load_mugen_clip(
        self,
        spec: DomainSpec,
        scene_id: str,
        target_hw: Tuple[int, int],
        rng: Optional[random.Random],
        deterministic: bool = False,
    ) -> Optional[StreamingClipSample]:
        grp = self._h5_handles[spec.name][spec.split][scene_id]
        total_raw = int(grp["extrinsics"].shape[0])
        cam_stride = max(1, int(spec.cam_stride))
        cam_offset = 0 if (deterministic or cam_stride == 1 or rng is None) else rng.randrange(cam_stride)
        avail_per_cam = (total_raw - cam_offset + cam_stride - 1) // cam_stride

        t_strides = list(spec.temp_strides)
        if deterministic or rng is None:
            t_stride = t_strides[0]
        else:
            t_stride = rng.choice(t_strides)

        # Fall back to temporal stride 1 if clip would not fit
        needed = (self.clip_len - 1) * t_stride + 1
        if avail_per_cam < needed:
            t_stride = 1
            needed = self.clip_len
        min_req = self.clip_len if self.strict_full_len else (self.overlap + self.chunk_new + 4)
        if avail_per_cam < min_req:
            return None

        eff_len = min(self.clip_len, (avail_per_cam - 1) // t_stride + 1)
        span = (eff_len - 1) * t_stride + 1
        max_start_cam = max(0, avail_per_cam - span)
        start_cam = (max_start_cam // 2) if (deterministic or rng is None) else rng.randint(0, max_start_cam)

        raw_start = cam_offset + start_cam * cam_stride
        raw_step = cam_stride * t_stride
        raw_stop = raw_start + eff_len * raw_step
        sl = slice(raw_start, raw_stop, raw_step)

        w2c = np.asarray(grp["extrinsics"][sl], dtype=np.float64)
        c2w = invert_w2c_to_canonical_c2w(w2c, max_rot_deg=spec.max_rot_deg)
        if c2w is None:
            return None

        chunks = build_streaming_chunk_indices(len(c2w), self.num_chunks, self.chunk_new, self.overlap)
        if len(chunks) < 2:
            return None

        imgs = np.asarray(grp["images"][sl], dtype=np.uint8)
        # Selective HDF5 depth read: fetch ONLY the ~20 supervised frames instead of all 136 float32 frames (6x less I/O!)
        depths: Optional[np.ndarray] = None
        if "depths" in grp and self.depth_samples_per_chunk > 0:
            needed_local: set[int] = set()
            for g_idx in chunks:
                w_len = len(g_idx)
                base_i = np.linspace(0, w_len - 1, min(self.depth_samples_per_chunk, w_len)).round().astype(int).tolist()
                for li in base_i:
                    needed_local.add(g_idx[li])
                tail_ov = max(0, w_len - max(1, self.overlap // 2))
                needed_local.add(g_idx[tail_ov])
            loc_sorted = sorted(needed_local)
            raw_ids = [raw_start + li * raw_step for li in loc_sorted]
            d_sub = np.asarray(grp["depths"][raw_ids], dtype=np.float32)
            depths = np.zeros((len(c2w), d_sub.shape[1], d_sub.shape[2]), dtype=np.float32)
            depths[loc_sorted] = d_sub
        elif "depths" in grp:
            depths = np.asarray(grp["depths"][sl], dtype=np.float32)

        rgb_t, depth_np = crop_and_resize_rgbd(
            imgs,
            depths,
            target_hw=target_hw,
            rng=(None if deterministic else rng),
            max_depth=spec.max_depth,
        )
        return StreamingClipSample(
            domain=spec.name,
            scene_id=f"{scene_id}@c{cam_offset}_s{t_stride}_f{start_cam}",
            rgb_tensor=rgb_t,
            gt_poses_c2w=c2w,
            gt_depths=depth_np,
            chunks=chunks,
        )

    def _load_pointodyssey_clip(
        self,
        spec: DomainSpec,
        seq_idx: int,
        target_hw: Tuple[int, int],
        rng: Optional[random.Random],
        deterministic: bool = False,
    ) -> Optional[StreamingClipSample]:
        seq_dir = self._po_dirs[spec.name][seq_idx]
        rgb_files = sorted(set(list((seq_dir / "rgbs").glob("*.jpg")) + list((seq_dir / "rgbs").glob("*.png"))))
        total = len(rgb_files)
        min_req = self.clip_len if self.strict_full_len else (self.overlap + self.chunk_new + 4)
        if total < min_req:
            return None

        t_stride = spec.temp_strides[0] if (deterministic or rng is None) else rng.choice(spec.temp_strides)
        needed = (self.clip_len - 1) * t_stride + 1
        if total < needed:
            t_stride = 1
        eff_len = min(self.clip_len, (total - 1) // t_stride + 1)
        span = (eff_len - 1) * t_stride + 1
        max_start = max(0, total - span)
        start = (max_start // 2) if (deterministic or rng is None) else rng.randint(0, max_start)
        frame_ids = [start + i * t_stride for i in range(eff_len)]

        anno = np.load(seq_dir / "anno.npz", allow_pickle=True)
        if "extrinsics" not in anno:
            return None
        ext_all = np.asarray(anno["extrinsics"], dtype=np.float64)
        if ext_all.shape[0] <= frame_ids[-1]:
            return None
        ext = ext_all[frame_ids]
        if ext.shape[-2:] == (3, 4):
            ext4 = np.repeat(np.eye(4, dtype=np.float64)[None], len(frame_ids), axis=0)
            ext4[:, :3, :4] = ext
            ext = ext4
        c2w = invert_w2c_to_canonical_c2w(ext, max_rot_deg=spec.max_rot_deg)
        if c2w is None:
            return None

        imgs = []
        for fid in frame_ids:
            bgr = cv2.imread(str(rgb_files[fid]), cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        imgs_np = np.stack(imgs, axis=0)

        depths_np = None
        depth_dir = seq_dir / "depths"
        if depth_dir.is_dir():
            depth_files = sorted(depth_dir.glob("*.png"))
            if len(depth_files) > frame_ids[-1]:
                d_list = []
                ok_d = True
                for fid in frame_ids:
                    d16 = cv2.imread(str(depth_files[fid]), cv2.IMREAD_UNCHANGED)
                    if d16 is None:
                        ok_d = False
                        break
                    d_list.append(d16.astype(np.float32) / 65535.0 * 1000.0)
                if ok_d:
                    depths_np = np.stack(d_list, axis=0)

        rgb_t, depth_out = crop_and_resize_rgbd(
            imgs_np,
            depths_np,
            target_hw=target_hw,
            rng=(None if deterministic else rng),
            max_depth=spec.max_depth,
        )
        chunks = build_streaming_chunk_indices(len(c2w), self.num_chunks, self.chunk_new, self.overlap)
        if len(chunks) < 2:
            return None
        return StreamingClipSample(
            domain=spec.name,
            scene_id=f"{seq_dir.name}@s{t_stride}_f{start}",
            rgb_tensor=rgb_t,
            gt_poses_c2w=c2w,
            gt_depths=depth_out,
            chunks=chunks,
        )

    def sample_train_clip(self, max_retries: int = 24) -> StreamingClipSample:
        """Draw one random validated multi-chunk clip according to domain weights."""
        for _ in range(max_retries):
            spec = self.rng.choices(self.domains, weights=self._weights, k=1)[0]
            target_hw = self.rng.choice(self.target_hw_choices)
            scenes = self._scene_index[spec.name]
            if not scenes:
                continue
            try:
                if spec.kind == "mugen_h5":
                    sid = self.rng.choice(scenes)
                    clip = self._load_mugen_clip(spec, sid, target_hw, rng=self.rng, deterministic=False)
                else:
                    sidx = self.rng.randrange(len(scenes))
                    clip = self._load_pointodyssey_clip(spec, sidx, target_hw, rng=self.rng, deterministic=False)
                if clip is not None:
                    return clip
            except Exception:
                continue
        raise RuntimeError(f"Failed to sample a valid multi-domain clip after {max_retries} retries")

    def build_fixed_val_clips(
        self,
        clips_per_domain: int = 8,
        target_hw: Tuple[int, int] = (384, 512),
    ) -> List[StreamingClipSample]:
        """Build a deterministic, fixed multi-domain validation suite."""
        val_clips: List[StreamingClipSample] = []
        for spec in self.domains:
            scenes = self._scene_index[spec.name]
            if not scenes:
                continue
            # Evenly stride across scene list so val covers diverse scenes
            cand_indices = (
                np.linspace(0, len(scenes) - 1, min(len(scenes), clips_per_domain * 4), dtype=int).tolist()
            )
            seen = set()
            added = 0
            for idx in cand_indices:
                if idx in seen:
                    continue
                seen.add(idx)
                try:
                    if spec.kind == "mugen_h5":
                        clip = self._load_mugen_clip(spec, scenes[idx], target_hw, rng=None, deterministic=True)
                    else:
                        clip = self._load_pointodyssey_clip(spec, idx, target_hw, rng=None, deterministic=True)
                except Exception:
                    clip = None
                if clip is not None:
                    val_clips.append(clip)
                    added += 1
                    if added >= clips_per_domain:
                        break
        return val_clips
