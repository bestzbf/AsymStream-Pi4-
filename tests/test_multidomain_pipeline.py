"""Tests for multi-domain dataset loaders, variable-length cache padding, and selector."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from asymstream_pi4.config import SSMRefinerConfig
from asymstream_pi4.datasets import CachedTier2TrackDataset, DynamicReplicaDataset, Stereo4DDataset
from asymstream_pi4.memory import QueryAnchorState
from asymstream_pi4.models import (
    CrossChunkDualStateSSMRefiner,
    Spatial3DNeighborhoodCoupler,
    Tier2RefinerLoss,
    build_tier2_refiner_features,
)
from select_best_tier1 import select_best_tier1


def _write_dummy_images(folder: Path, num_frames: int, hw: tuple[int, int], ext: str, prefix: str = "frame") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    h, w = hw
    for i in range(num_frames):
        img = np.full((h, w, 3), fill_value=(i * 17) % 255, dtype=np.uint8)
        cv2.imwrite(str(folder / f"{prefix}_{i:05d}.{ext}"), img)


def test_stereo4d_vlbm_loader_and_invisible_masking(tmp_path: Path) -> None:
    clip_dir = tmp_path / "train" / "clip_0001"
    t_len, n_pts = 10, 6
    _write_dummy_images(clip_dir / "rgbs", t_len, (64, 64), "jpg", prefix="rgb")

    # W2C extrinsics where frame 0 has non-zero translation
    w2c = np.repeat(np.eye(4, dtype=np.float16)[None], t_len, axis=0)
    w2c[:, 0, 3] = np.float16(1.5)
    intr = np.repeat(
        np.array([[50.0, 0.0, 32.0], [0.0, 50.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float16)[None],
        t_len,
        axis=0,
    )
    trajs_3d = np.ones((t_len, n_pts, 3), dtype=np.float16)
    trajs_2d = np.full((t_len, n_pts, 2), 32.0, dtype=np.float16)
    vis = np.ones((t_len, n_pts), dtype=np.float16)
    # Mark track 0 invisible (and zero-filled in 3D) at t=3..5
    vis[3:6, 0] = np.float16(0.0)
    trajs_3d[3:6, 0, :] = np.float16(0.0)

    np.save(clip_dir / "extrinsics.npy", w2c)
    np.save(clip_dir / "intrinsics.npy", intr)
    np.save(clip_dir / "trajs_3d.npy", trajs_3d)
    np.save(clip_dir / "trajs_2d.npy", trajs_2d)
    np.save(clip_dir / "visibilities.npy", vis)

    ds = Stereo4DDataset(tmp_path, split="train", max_size=64, max_tracks=16)
    assert len(ds) == 1
    sample = ds[0]
    assert sample.gt_poses_c2w is not None
    assert np.allclose(sample.gt_poses_c2w[0], np.eye(4), atol=1e-5)
    assert sample.gt_tracks_3d is not None and sample.gt_visibs is not None and sample.gt_valids is not None
    # Invisible 3D coordinates must be masked to NaN before canonicalization (never shifted!)
    assert np.isnan(sample.gt_tracks_3d[0, 3:6]).all()
    assert not bool(sample.gt_visibs[0, 4])
    # Yet valids stays True on occluded frames >= query_frame so visibility loss gets supervised
    assert bool(sample.gt_valids[0, 4])


def test_dynamic_replica_flat_pth_and_right_dedup(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    left_dir = train_dir / "scene01_obj_source_left"
    right_dir = train_dir / "scene01_obj_source_right"
    t_len, n_pts = 8, 5

    _write_dummy_images(left_dir / "images", t_len, (64, 64), "png")
    _write_dummy_images(right_dir / "images", t_len, (64, 64), "png")

    (left_dir / "trajectories").mkdir(parents=True, exist_ok=True)
    (right_dir / "trajectories").mkdir(parents=True, exist_ok=True)
    for t in range(t_len):
        pts3 = torch.randn(n_pts, 3) + torch.tensor([0.0, 0.0, 3.0])
        pts2 = torch.full((n_pts, 2), 32.0)
        vis = torch.ones(n_pts, dtype=torch.bool)
        torch.save({"verts": pts3, "verts_2d": pts2, "visibility": vis}, left_dir / "trajectories" / f"{t:06d}.pth")
        torch.save({"verts": pts3, "verts_2d": pts2, "visibility": vis}, right_dir / "trajectories" / f"{t:06d}.pth")

    records = []
    for t in range(t_len):
        records.append(
            {
                "sequence_name": "scene01_obj_source_left",
                "frame_number": t,
                "viewpoint": {
                    "R": np.eye(3).tolist(),
                    "T": [0.1 * t, 0.0, 0.0],
                    "focal_length": [1.5, 1.5],
                    "principal_point": [0.0, 0.0],
                },
            }
        )
    with gzip.open(train_dir / "frame_annotations_train.jgz", "wt", encoding="utf-8") as fh:
        json.dump(records, fh)

    ds = DynamicReplicaDataset(tmp_path, split="train", max_size=64, max_tracks=16)
    assert len(ds) == 1
    assert ds[0].seq_name == "train/scene01_obj_source_left"
    assert ds[0].gt_tracks_3d is not None and ds[0].gt_tracks_3d.shape == (n_pts, t_len, 3)
    assert ds[0].gt_poses_c2w is not None and np.allclose(ds[0].gt_poses_c2w[0], np.eye(4), atol=1e-5)


def test_cached_tracks_variable_length_padding_and_deltanet_loss(tmp_path: Path) -> None:
    cache_dir = tmp_path / "mix"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, t_len, is_sup in [("short_sintel.npz", 48, 0.0), ("mid_s4d.npz", 150, 1.0), ("long_po.npz", 300, 1.0)]:
        n_q = 10
        rng = np.random.default_rng(7)
        np.savez_compressed(
            cache_dir / name,
            features=rng.standard_normal((n_q, t_len, 12)).astype(np.float16),
            raw_3d=rng.standard_normal((n_q, t_len, 3)).astype(np.float32),
            ref_3d=rng.standard_normal((n_q, t_len, 3)).astype(np.float32),
            gt_3d=rng.standard_normal((n_q, t_len, 3)).astype(np.float32),
            gt_2d=rng.uniform(0, 512, (n_q, t_len, 2)).astype(np.float32),
            gt_vis=np.ones((n_q, t_len), dtype=np.float32),
            valid=np.ones((n_q, t_len), dtype=np.float32),
            seam_mask=np.zeros(t_len, dtype=np.float32),
            is_supervised=np.float32(is_sup),
        )

    ds = CachedTier2TrackDataset(cache_dir, seq_len=256, group_size=8, augment_periodic_roll=True)
    assert len(ds) == 6  # 2 groups x 3 files
    # Alphabetical order: long_po (T=300), mid_s4d (T=150), short_sintel (T=48)
    assert torch.all(ds[0]["valid"][:, :] == 1.0)
    assert torch.all(ds[-1]["valid"][:, :48] == 1.0)
    assert torch.all(ds[-1]["valid"][:, 48:] == 0.0)

    loader = DataLoader(ds, batch_size=6, shuffle=False)
    batch = next(iter(loader))
    assert batch["features"].shape == (6, 8, 256, 12)
    assert batch["valid"].shape == (6, 8, 256)
    assert torch.all(batch["valid"][-1, :, 48:] == 0.0)
    assert torch.all(batch["valid"][-1, :, :48] == 1.0)

    for use_delta in (False, True):
        cfg = SSMRefinerConfig(
            enabled=True,
            hidden_dim=64,
            num_layers=2,
            use_mamba_if_available=False,
            use_spatial_n2n=True,
            n2n_k_neighbors=4,
            num_virtual_tracks=4,
            use_gated_deltanet=use_delta,
            deltanet_num_heads=4,
            deltanet_head_dim=16,
            enable_ego_allo_decoupling=use_delta,
        )
        model = CrossChunkDualStateSSMRefiner(cfg)
        crit = Tier2RefinerLoss(cfg)
        pred = model(batch["features"], batch["raw_3d"], refresh_tracks_3d=batch["ref_3d"])
        sw = torch.where(batch["is_supervised"] > 0.5, torch.ones(6), torch.full((6,), 0.25))
        loss, _ = crit(
            pred,
            batch["gt_3d"],
            batch["gt_vis"],
            batch["valid"],
            seam_mask=batch["seam_mask"],
            zbuf_diff=batch["features"][..., 3],
            sample_weight=sw,
        )
        assert torch.isfinite(loss)
        loss.backward()


def test_select_best_tier1_and_emit_row6c(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    for ds, sp in [("pointodyssey", "sample"), ("tum_dynamics", "test"), ("bonn", "test")]:
        (out_dir / ds).mkdir(parents=True, exist_ok=True)
        for name, aj, reapp, ate, rel in [
            ("row5_asymstream_tier1", 0.57, 0.50, 0.060, 0.067),
            ("row5b_asymstream_gcr", 0.59, 0.54, 0.055, 0.064),
            ("row5f_asymstream_wave3_trackon2", 0.64, 0.62, 0.045, 0.058),
        ]:
            payload = {
                "summary": [
                    {
                        "method": name,
                        "oom_rate": 0.0,
                        "aj_3d": aj,
                        "aj_3d_reapp": reapp,
                        "ate_rmse": ate,
                        "abs_rel": rel,
                    }
                ],
                "per_sequence": {},
            }
            (out_dir / ds / f"{name}_{ds}_{sp}_results.json").write_text(json.dumps(payload), encoding="utf-8")

    out_txt = tmp_path / "best_tier1_config.txt"
    out_yaml = tmp_path / "row6c_asymstream_best_tier1_deltanet.yaml"
    winner = select_best_tier1(out_dir, tmp_path, out_txt, out_yaml)
    assert winner == "row5f_asymstream_wave3_trackon2.yaml"
    assert out_txt.read_text(encoding="utf-8").strip() == "row5f_asymstream_wave3_trackon2.yaml"
    text = out_yaml.read_text(encoding="utf-8")
    assert "base: row5f_asymstream_wave3_trackon2.yaml" in text
    assert "use_gated_deltanet: true" in text


def test_m8_max_template_cosine_with_occluded_subset_mask() -> None:
    torch.manual_seed(0)
    state = QueryAnchorState(query_frame=0, origin_frame=0, refresh_frame=0, active_point_indices=[0, 1, 2, 3, 4])
    t0 = torch.randn(5, 32)
    t1 = torch.randn(5, 32)
    state.push_template(t0, max_size=4, max_sim_thresh=0.95)
    state.push_template(t1, max_size=4, max_sim_thresh=0.95)

    valid_ref = np.array([True, False, True, False, True], dtype=bool)
    cur_sub = torch.randn(3, 32)
    cos = state.max_template_cosine(cur_sub, subset_mask=valid_ref)
    assert cos is not None and cos.shape == (3,)

    # Exact manual check
    t0_sub = torch.nn.functional.normalize(t0[valid_ref], dim=-1)
    t1_sub = torch.nn.functional.normalize(t1[valid_ref], dim=-1)
    cur_n = torch.nn.functional.normalize(cur_sub, dim=-1)
    expected = torch.maximum((t0_sub * cur_n).sum(dim=-1), (t1_sub * cur_n).sum(dim=-1)).numpy()
    assert np.allclose(cos, expected, atol=1e-5)

    # Also verifies no crash if template_bank happens to contain differently sized tensor
    state.template_bank.append(torch.randn(4, 32))
    cos2 = state.max_template_cosine(cur_sub, subset_mask=valid_ref)
    assert cos2 is not None and np.allclose(cos2, expected, atol=1e-5)


def test_spatial_coupler_chunked_parity_and_long_horizon_cpu_features() -> None:
    torch.manual_seed(11)
    coupler = Spatial3DNeighborhoodCoupler(hidden_dim=32, k_neighbors=4, num_virtual=4, num_heads=4, dropout=0.0).eval()
    t_len, n_pts = 520, 16  # > chunk_bt=256
    h = torch.randn(1, n_pts, t_len, 32)
    xyz = torch.randn(1, n_pts, t_len, 3)
    vis = torch.rand(1, n_pts, t_len)

    with torch.no_grad():
        out_chunked = coupler(h, xyz, vis)
        # Compare directly against unchunked per-frame computation on first 300 frames vs chunk slice
        h_bt = h.permute(0, 2, 1, 3).reshape(t_len, n_pts, 32)
        xyz_bt = xyz.permute(0, 2, 1, 3).reshape(t_len, n_pts, 3)
        vis_bt = vis.permute(0, 2, 1).reshape(t_len, n_pts, 1).clamp(0.05, 1.0)
        out_direct = coupler._forward_bt_chunk(h_bt, xyz_bt, vis_bt).view(1, t_len, n_pts, 32).permute(0, 2, 1, 3)

    assert torch.allclose(out_chunked, out_direct, atol=1e-5, rtol=1e-5)

    # Simulate Tier-2 long-horizon feature construction purely on CPU tensors (N=32, T=600)
    t_long, n_q = 600, 32
    feats_cpu = build_tier2_refiner_features(
        tracks_2d=torch.rand(n_q, t_long, 2) * 32.0,
        tracks_3d=torch.randn(n_q, t_long, 3),
        camera_poses=torch.eye(4).unsqueeze(0).expand(t_long, -1, -1).clone(),
        local_points=torch.ones(t_long, 32, 32, 3),
        mot_conf=torch.ones(n_q, t_long),
        geo_conf_map=torch.ones(t_long, 32, 32),
        vis_prior=torch.ones(n_q, t_long),
        seam_flags=torch.zeros(t_long),
        query_frames=torch.zeros(n_q, dtype=torch.long),
    )
    assert feats_cpu.device.type == "cpu" and feats_cpu.shape == (n_q, t_long, 12)
    cfg = SSMRefinerConfig(enabled=True, hidden_dim=32, num_layers=1, use_mamba_if_available=False, use_spatial_n2n=True, n2n_k_neighbors=4, num_virtual_tracks=4)
    refiner = CrossChunkDualStateSSMRefiner(cfg).eval()
    with torch.no_grad():
        pred = refiner(feats_cpu, torch.randn(n_q, t_long, 3))
    assert pred["refined_tracks_3d"].shape == (n_q, t_long, 3)
    assert torch.isfinite(pred["refined_tracks_3d"]).all()
