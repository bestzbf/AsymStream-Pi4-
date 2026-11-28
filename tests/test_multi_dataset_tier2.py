"""Unit tests for DynamicReplica, Stereo4D, multi-cache mixing, and Z-buffer + self-sup loss."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from asymstream_pi4.config import SSMRefinerConfig
from asymstream_pi4.datasets import CachedTier2TrackDataset, DynamicReplicaDataset, Stereo4DDataset
from asymstream_pi4.models import CrossChunkDualStateSSMRefiner, Tier2RefinerLoss


def _write_dummy_frames(dir_path: Path, count: int, hw: tuple[int, int] = (64, 80)) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    h, w = hw
    for i in range(count):
        img = np.full((h, w, 3), fill_value=(i * 15) % 255, dtype=np.uint8)
        cv2.imwrite(str(dir_path / f"{i:05d}.png"), img)


def test_dynamic_replica_loader_and_frame0_canon(tmp_path: Path):
    seq_dir = tmp_path / "train" / "seq_001"
    _write_dummy_frames(seq_dir / "rgbs", 6)

    # Synthetic w2c poses where frame 0 has non-identity origin
    ext = np.repeat(np.eye(4, dtype=np.float32)[None], 6, axis=0)
    ext[:, 0, 3] = 2.0
    ext[1:, 2, 3] = 0.5
    trajs_3d = np.array(
        [[[0.0, 0.0, 3.0]] * 4 for _ in range(6)],
        dtype=np.float32,
    )
    trajs_2d = np.full((6, 4, 2), 32.0, dtype=np.float32)
    visibs = np.ones((6, 4), dtype=bool)
    intr = np.repeat(np.diag([50.0, 50.0, 1.0]).astype(np.float32)[None], 6, axis=0)

    np.savez(
        seq_dir / "anno.npz",
        extrinsics=ext,
        trajs_3d=trajs_3d,
        trajs_2d=trajs_2d,
        visibs=visibs,
        intrinsics=intr,
    )

    ds = DynamicReplicaDataset(tmp_path, split="train", max_size=64, max_tracks=8)
    assert len(ds) == 1
    sample = ds[0]
    assert sample.dataset_name == "dynamic_replica"
    assert sample.gt_poses_c2w is not None
    assert np.allclose(sample.gt_poses_c2w[0], np.eye(4), atol=1e-5)
    assert sample.gt_tracks_3d is not None
    # Point at world x=0 shifted by w2c0 (+2.0 along x) -> x=2.0
    assert np.allclose(sample.gt_tracks_3d[0, 0], [2.0, 0.0, 3.0], atol=1e-4)


def test_stereo4d_loader_and_projection(tmp_path: Path):
    clip_dir = tmp_path / "train" / "clip_a"
    _write_dummy_frames(clip_dir / "rgbs", 5, hw=(64, 64))

    c2w = np.repeat(np.eye(4, dtype=np.float32)[None], 5, axis=0)
    c2w[:, 1, 3] = 1.5  # camera offset y=1.5 in world
    pts_w = np.tile(np.array([[0.0, 1.5, 4.0], [0.5, 1.5, 4.0]], dtype=np.float32), (5, 1, 1))
    intr = np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    np.savez(clip_dir / "metadata.npz", camera2world=c2w, track_coordinates=pts_w, intrinsics=intr)

    ds = Stereo4DDataset(tmp_path, split="train", max_size=64, max_tracks=8)
    assert len(ds) == 1
    sample = ds[0]
    assert sample.dataset_name == "stereo4d"
    assert sample.gt_poses_c2w is not None
    assert np.allclose(sample.gt_poses_c2w[0], np.eye(4), atol=1e-5)
    assert sample.gt_tracks_3d is not None
    # Point [0, 1.5, 4] relative to camera origin [0, 1.5, 0] -> [0, 0, 4]
    assert np.allclose(sample.gt_tracks_3d[0, 0], [0.0, 0.0, 4.0], atol=1e-4)
    assert sample.gt_visibs is not None and bool(sample.gt_visibs.all())


def test_multi_cache_dataset_and_zbuffer_selfsup_loss(tmp_path: Path):
    sup_dir = tmp_path / "sup"
    self_dir = tmp_path / "self"
    sup_dir.mkdir()
    self_dir.mkdir()

    def _save_cache(path: Path, is_sup: float):
        n, t = 8, 32
        np.savez_compressed(
            path,
            features=np.random.randn(n, t, 12).astype(np.float16),
            raw_3d=np.random.randn(n, t, 3).astype(np.float32),
            ref_3d=np.random.randn(n, t, 3).astype(np.float32),
            gt_3d=np.random.randn(n, t, 3).astype(np.float32),
            gt_2d=np.zeros((n, t, 2), dtype=np.float32),
            gt_vis=np.ones((n, t), dtype=np.float32),
            valid=np.ones((n, t), dtype=np.float32),
            seam_mask=np.zeros((t,), dtype=np.float32),
            is_supervised=np.float32(is_sup),
        )

    _save_cache(sup_dir / "a.npz", 1.0)
    _save_cache(self_dir / "b.npz", 0.0)

    mixed_ds = CachedTier2TrackDataset(f"{sup_dir},{self_dir}", seq_len=32, group_size=4)
    assert len(mixed_ds) == 4  # 2 groups per file * 2 files
    sups = [float(mixed_ds[i]["is_supervised"].item()) for i in range(len(mixed_ds))]
    assert 1.0 in sups and 0.0 in sups

    cfg = SSMRefinerConfig(
        enabled=True,
        hidden_dim=32,
        num_layers=1,
        state_dim=8,
        use_mamba_if_available=False,
        use_spatial_n2n=True,
        n2n_k_neighbors=4,
        num_virtual_tracks=4,
        loss_w_zbuf=0.15,
        lambda_selfsup=0.25,
    )
    model = CrossChunkDualStateSSMRefiner(cfg)
    criterion = Tier2RefinerLoss(cfg)

    b0 = mixed_ds[0]
    b1 = mixed_ds[2]
    feats = torch.stack([b0["features"], b1["features"]], dim=0)
    feats[:, 0, :10, 3] = 0.5  # strong behind-surface occlusion
    feats[:, 1, :10, 3] = 0.0  # strong on-surface
    raw3d = torch.stack([b0["raw_3d"], b1["raw_3d"]], dim=0)
    ref3d = torch.stack([b0["ref_3d"], b1["ref_3d"]], dim=0)
    gt3d = torch.stack([b0["gt_3d"], b1["gt_3d"]], dim=0)
    gtvis = torch.stack([b0["gt_vis"], b1["gt_vis"]], dim=0)
    valid = torch.stack([b0["valid"], b1["valid"]], dim=0)
    seam = torch.stack([b0["seam_mask"], b1["seam_mask"]], dim=0)
    sw = torch.tensor([1.0, 0.25], dtype=torch.float32)

    pred = model(feats, raw3d, refresh_tracks_3d=ref3d)
    loss, stats = criterion(
        pred,
        gt3d,
        gtvis,
        valid,
        seam_mask=seam,
        zbuf_diff=feats[..., 3],
        sample_weight=sw,
    )
    assert torch.isfinite(loss)
    assert stats["loss_zbuf"] > 0.0
    loss.backward()
    assert model.vis_head.weight.grad is not None and torch.isfinite(model.vis_head.weight.grad).all()
