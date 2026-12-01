"""Tests for high-VRAM configs, portable config resolution, external prediction eval, and table merger."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EB_DIR = ROOT / "experiments_benchmark"
SCRIPTS_DIR = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EB_DIR) not in sys.path:
    sys.path.insert(0, str(EB_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from asymstream_pi4.config import ExperimentConfig, _resolve_portable_path, load_config
from asymstream_pi4.datasets import SequenceSample
from asymstream_pi4.evaluation import camera_to_world_tracks
from eval_external_predictions import evaluate_external_sequence
from merge_multi_server_tables import merge_tables
from run_eval import build_dataset, evaluate_sample


def test_high_vram_configs_and_portable_path_remapping(tmp_path: Path) -> None:
    cfg_dir = EB_DIR / "configs_high_vram"
    yamls = sorted(cfg_dir.glob("*.yaml"))
    assert len(yamls) == 5
    for yml in yamls:
        cfg = load_config(yml)
        assert cfg.name == yml.stem
        assert "outputs_high_vram" in cfg.output_dir

    c_stride = load_config(cfg_dir / "row1_stride_240f_highvram.yaml")
    assert c_stride.window.stride_max_frames == 240

    # Cross-server remapping when a hardcoded dev prefix does not exist
    remapped = _resolve_portable_path(
        "/nonexistent_dev_root/project/checkpoints/pi4/model.safetensors",
        repo_root=tmp_path,
        dev_prefix="/nonexistent_dev_root/project",
    )
    assert remapped == str((tmp_path / "checkpoints/pi4/model.safetensors").resolve())


def test_eval_external_predictions_pose_depth_and_tracks(tmp_path: Path) -> None:
    t_len, h, w, n_q = 12, 32, 32, 6
    rgb = torch.zeros((t_len, 3, h, w), dtype=torch.float32)

    c2w_gt = np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0)
    c2w_gt[:, 0, 3] = np.linspace(0.0, 1.0, t_len, dtype=np.float32)
    w2c_gt = np.linalg.inv(c2w_gt).astype(np.float32)

    depths_gt = np.full((t_len, h, w), 2.5, dtype=np.float32)
    tr3d_gt = np.random.default_rng(3).normal(size=(n_q, t_len, 3)).astype(np.float32)
    tr3d_gt[..., 2] = np.abs(tr3d_gt[..., 2]) + 1.5
    tr2d_gt = np.full((n_q, t_len, 2), 16.0, dtype=np.float32)
    vis_gt = np.ones((n_q, t_len), dtype=bool)
    val_gt = np.ones((n_q, t_len), dtype=bool)
    qf = np.zeros(n_q, dtype=np.int64)

    sample = SequenceSample(
        seq_name="test/synth_seq",
        dataset_name="pointodyssey",
        rgb_tensor=rgb,
        orig_hw=(h, w),
        scale_xy=(1.0, 1.0),
        gt_poses_c2w=c2w_gt,
        gt_depths=depths_gt,
        query_points_2d=tr2d_gt[:, 0],
        query_frames=qf,
        gt_tracks_2d=tr2d_gt,
        gt_tracks_3d=tr3d_gt,
        gt_visibs=vis_gt,
        gt_valids=val_gt,
    )

    # Save external predictions in [T, N, 3] layout, W2C poses, and half-res depths
    pred_npz = tmp_path / "synth.npz"
    np.savez(
        pred_npz,
        extrinsics_w2c=w2c_gt,
        depths=np.full((t_len, h // 2, w // 2), 2.5, dtype=np.float32),
        tracks_3d=np.transpose(tr3d_gt, (1, 0, 2)),
        tracks_2d=np.transpose(tr2d_gt * 0.5, (1, 0, 2)),
        visibility=np.transpose(vis_gt.astype(np.float32), (1, 0)),
        pred_hw=np.array([h // 2, w // 2]),
        peak_vram_gib=np.float32(18.5),
        fps=np.float32(4.2),
        num_chunks=np.int32(1),
        oom=False,
    )

    metrics, eff = evaluate_external_sequence(sample, pred_npz, ExperimentConfig(name="ext_test"))
    assert not metrics["oom"]
    assert abs(eff.peak_vram_gib - 18.5) < 1e-4
    assert metrics["ate_rmse"] < 1e-4
    assert metrics["abs_rel"] < 1e-4
    assert metrics["aj_3d"] > 0.99
    assert metrics["mte_2d"] < 1e-3


def test_pointodyssey_camera_tracks_use_predicted_frame_zero(tmp_path: Path) -> None:
    from matched_baseline_adapters import project_camera_tracks

    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 3, axis=0)
    poses[:, 0, 3] = [10, 11, 12]
    camera_tracks = np.array([[[0, 0, 2], [1, 0, 2], [2, 0, 2]]], dtype=np.float32)
    world_tracks = camera_tracks.copy()
    world_tracks[0, :, 0] += [0, 1, 2]
    K = np.broadcast_to([[8, 0, 16], [0, 8, 12], [0, 0, 1]], (3, 3, 3))
    pixels = project_camera_tracks(camera_tracks, K)
    np.testing.assert_allclose(pixels, [[[16, 12], [20, 12], [24, 12]]])
    visibility = np.ones((1, 3), dtype=bool)
    sample = SequenceSample(
        seq_name="test/scene",
        dataset_name="pointodyssey",
        rgb_tensor=torch.zeros((3, 3, 32, 32), dtype=torch.float32),
        orig_hw=(32, 32),
        scale_xy=(1.0, 1.0),
        gt_tracks_2d=pixels,
        gt_tracks_3d=world_tracks,
        gt_visibs=visibility,
        gt_valids=visibility,
        query_frames=np.array([0]),
    )
    path = tmp_path / "pred.npz"
    outputs = dict(tracks_3d=camera_tracks, camera_poses=poses,
                   tracks_coord_frame="camera", visibility=visibility)
    np.savez(path, **outputs)
    metrics, _ = evaluate_external_sequence(sample, path, ExperimentConfig())
    assert metrics["aj_3d"] == 1
    assert "mte_2d" not in metrics

    np.savez(path, **outputs, tracks_2d=pixels)
    metrics, _ = evaluate_external_sequence(sample, path, ExperimentConfig())
    assert metrics["mte_2d"] == 0


def test_merge_multi_server_tables(tmp_path: Path) -> None:
    d1 = tmp_path / "srv1" / "bonn"
    d2 = tmp_path / "srv2" / "bonn"
    d1.mkdir(parents=True)
    d2.mkdir(parents=True)

    (d1 / "row5_asymstream_tier1_bonn_test_results.json").write_text(
        json.dumps(
            {
                "summary": [{"method": "row5_asymstream_tier1", "dataset": "bonn", "split": "test", "ate_rmse": 0.166}],
                "per_sequence": {f"s{i}": {} for i in range(8)},
            }
        ),
        encoding="utf-8",
    )
    (d2 / "lingbot_map2_bonn_test_results.json").write_text(
        json.dumps(
            {
                "summary": [{"method": "lingbot_map2", "dataset": "bonn", "split": "test", "ate_rmse": 0.120}],
                "per_sequence": {f"s{i}": {} for i in range(8)},
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "merged"
    written = merge_tables([tmp_path / "srv1", tmp_path / "srv2"], out_dir)
    assert "bonn_test_merged" in written
    md_text = (out_dir / "bonn_test_merged_table.md").read_text(encoding="utf-8")
    assert "row5_asymstream_tier1" in md_text
    assert "lingbot_map2" in md_text


def test_tum_long_dataset_discovery_and_build(tmp_path: Path) -> None:
    seq_dir = tmp_path / "tum_long" / "seq_a"
    (seq_dir / "rgb").mkdir(parents=True)
    (seq_dir / "depth").mkdir(parents=True)

    rgb_img = np.full((32, 32, 3), 128, dtype=np.uint8)
    depth_img = np.full((32, 32), 10000, dtype=np.uint16)  # 2.0m at 5000 scale
    for idx, ts in enumerate(("1.000", "1.033")):
        cv2.imwrite(str(seq_dir / "rgb" / f"{idx}.png"), rgb_img)
        cv2.imwrite(str(seq_dir / "depth" / f"{idx}.png"), depth_img)

    (seq_dir / "rgb.txt").write_text("1.000 rgb/0.png\n1.033 rgb/1.png\n", encoding="utf-8")
    (seq_dir / "depth.txt").write_text("1.000 depth/0.png\n1.033 depth/1.png\n", encoding="utf-8")
    (seq_dir / "groundtruth.txt").write_text(
        "1.000 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n1.033 0.2 0.0 0.0 0.0 0.0 0.0 1.0\n",
        encoding="utf-8",
    )

    cfg = ExperimentConfig()
    ds = build_dataset("tum_long", tmp_path, cfg, split="test")
    assert len(ds) == 1
    sample = ds[0]
    assert sample.dataset_name == "tum_long"
    assert sample.rgb_tensor.shape[0] == 2
    assert sample.gt_poses_c2w is not None and sample.gt_poses_c2w.shape == (2, 4, 4)
    assert sample.gt_depths is not None and np.allclose(sample.gt_depths, 2.0, atol=1e-3)


def test_tapvid3d_moving_camera_coordinate_conversion(tmp_path: Path) -> None:
    t_len, h, w, n_q = 12, 32, 32, 8
    rgb = torch.zeros((t_len, 3, h, w), dtype=torch.float32)

    angles = np.linspace(0.0, 0.9, t_len, dtype=np.float64)
    c2w = np.repeat(np.eye(4, dtype=np.float64)[None], t_len, axis=0)
    c2w[:, 0, 0] = np.cos(angles)
    c2w[:, 0, 2] = np.sin(angles)
    c2w[:, 2, 0] = -np.sin(angles)
    c2w[:, 2, 2] = np.cos(angles)
    c2w[:, :3, 3] = np.stack([1.2 * angles, -0.4 * angles, 0.3 * np.sin(angles)], axis=-1)
    c2w_f32 = c2w.astype(np.float32)

    rng = np.random.default_rng(11)
    tracks_world = rng.normal(scale=0.5, size=(n_q, t_len, 3)).astype(np.float64)
    tracks_world[..., 2] += 4.0
    from asymstream_pi4.evaluation import world_to_camera_tracks

    tracks_cam_gt = world_to_camera_tracks(tracks_world, c2w_f32).astype(np.float32)
    vis_gt = np.ones((n_q, t_len), dtype=bool)
    qf = np.zeros(n_q, dtype=np.int64)

    tapvid_sample = SequenceSample(
        seq_name="adt/moving_seq.npz",
        dataset_name="tapvid3d_adt",
        rgb_tensor=rgb,
        orig_hw=(h, w),
        scale_xy=(1.0, 1.0),
        gt_poses_c2w=c2w_f32,
        query_points_2d=np.full((n_q, 2), 16.0, dtype=np.float32),
        query_frames=qf,
        gt_tracks_3d=tracks_cam_gt,
        gt_visibs=vis_gt,
    )

    # 1. Internal evaluate_sample: world-frame prediction converted to per-frame camera space
    out_world = SimpleNamespace(
        oom_triggered=False,
        peak_vram_gib=2.0,
        fps=10.0,
        num_chunks=1,
        camera_poses=c2w_f32,
        depths=None,
        tracks_2d=None,
        tracks_3d=tracks_world.astype(np.float32),
        visibility=vis_gt.astype(np.float32),
    )
    m_cam = evaluate_sample(tapvid_sample, out_world, ExperimentConfig())
    assert m_cam["aj_3d"] > 0.99

    cfg_world = ExperimentConfig()
    cfg_world.eval.tapvid_coord_frame = "world"
    m_wrong = evaluate_sample(tapvid_sample, out_world, cfg_world)
    assert m_wrong["aj_3d"] < 0.5

    # 2. External evaluator: world tracks + poses, explicit camera tracks, and missing poses error
    npz_world = tmp_path / "ext_world.npz"
    np.savez(
        npz_world,
        camera_poses=c2w_f32,
        tracks_3d=tracks_world.astype(np.float32),
        visibility=vis_gt.astype(np.float32),
    )
    m_ext_w, _ = evaluate_external_sequence(tapvid_sample, npz_world, ExperimentConfig(), tracks_frame="world")
    assert m_ext_w["aj_3d"] > 0.99

    npz_cam = tmp_path / "ext_cam.npz"
    np.savez(
        npz_cam,
        camera_poses=c2w_f32,
        tracks_3d=tracks_cam_gt,
        tracks_coord_frame=np.array("camera"),
        visibility=vis_gt.astype(np.float32),
    )
    m_ext_c, _ = evaluate_external_sequence(tapvid_sample, npz_cam, ExperimentConfig(), tracks_frame="auto")
    assert m_ext_c["aj_3d"] > 0.99

    npz_no_pose = tmp_path / "ext_world_nopose.npz"
    np.savez(npz_no_pose, tracks_3d=tracks_world.astype(np.float32), visibility=vis_gt.astype(np.float32))
    with pytest.raises(ValueError, match="camera poses"):
        evaluate_external_sequence(tapvid_sample, npz_no_pose, ExperimentConfig(), tracks_frame="world")

    # 3. PointOdyssey accepts camera-frame external tracks when tracks_frame="camera" + poses are given
    po_sample = SequenceSample(
        seq_name="test/po_seq",
        dataset_name="pointodyssey",
        rgb_tensor=rgb,
        orig_hw=(h, w),
        scale_xy=(1.0, 1.0),
        gt_poses_c2w=c2w_f32,
        query_points_2d=np.full((n_q, 2), 16.0, dtype=np.float32),
        query_frames=qf,
        gt_tracks_2d=np.full((n_q, t_len, 2), 16.0, dtype=np.float32),
        gt_tracks_3d=tracks_world.astype(np.float32),
        gt_visibs=vis_gt,
        gt_valids=vis_gt,
    )
    assert np.allclose(camera_to_world_tracks(tracks_cam_gt, c2w_f32), tracks_world, atol=1e-4)
    m_po, _ = evaluate_external_sequence(po_sample, npz_cam, ExperimentConfig(), tracks_frame="camera")
    assert m_po["aj_3d"] > 0.99


def test_b200_external_priority_queue_and_pointodyssey_validation() -> None:
    from matched_baseline_adapters import ADAPTERS
    from run_matched_baseline import validate_prediction

    res_dir = EB_DIR / "results" / "b200_full_single_gpu_20261128"
    queue_cfg = json.loads((res_dir / "jobs_external_priority.json").read_text(encoding="utf-8"))
    coverage = json.loads((res_dir / "coverage.json").read_text(encoding="utf-8"))
    scopes = coverage["scopes"]

    jobs = queue_cfg["jobs"]
    assert len(jobs) > 0
    seen_pairs = set()
    p0_groups = set()
    p1_methods = set()
    for job in jobs:
        prio = job["priority"]
        group = job["group"]
        method = job["method"]
        assert prio in {"P0", "P1", "P2"}
        assert group in scopes
        assert method in ADAPTERS
        pair = (group, method)
        assert pair not in seen_pairs
        seen_pairs.add(pair)
        if prio == "P0":
            p0_groups.add(group)
        elif prio == "P1" and group == "pointodyssey_test":
            p1_methods.add(method)

    assert p0_groups == {"tum_dynamics", "bonn", "tum_long"}
    assert {"pi4-joint", "lingbot-map-v2-causal", "infinitevggt", "streamvggt", "cut3r", "page4d", "omega-tapip3d"}.issubset(p1_methods)

    # Validate PointOdyssey acceptance of (a) Pose+Depth-only and (b) Camera-frame Tracker outputs
    t_len, h, w, n_q = 6, 16, 16, 4
    c2w = np.repeat(np.eye(4, dtype=np.float32)[None], t_len, axis=0)
    po_sample = SequenceSample(
        seq_name="test/seq0",
        dataset_name="pointodyssey",
        rgb_tensor=torch.zeros((t_len, 3, h, w), dtype=torch.float32),
        orig_hw=(h, w),
        scale_xy=(1.0, 1.0),
        gt_poses_c2w=c2w,
        gt_depths=np.ones((t_len, h, w), dtype=np.float32),
        query_points_2d=np.zeros((n_q, 2), dtype=np.float32),
        query_frames=np.zeros(n_q, dtype=np.int64),
        gt_tracks_2d=np.zeros((n_q, t_len, 2), dtype=np.float32),
        gt_tracks_3d=np.ones((n_q, t_len, 3), dtype=np.float32),
        gt_visibs=np.ones((n_q, t_len), dtype=bool),
        gt_valids=np.ones((n_q, t_len), dtype=bool),
    )
    validate_prediction(
        po_sample,
        {"camera_poses": c2w, "depths": np.ones((t_len, h, w), dtype=np.float32)},
    )
    validate_prediction(
        po_sample,
        {
            "tracks_3d": np.ones((n_q, t_len, 3), dtype=np.float32),
            "visibility": np.ones((n_q, t_len), dtype=bool),
            "camera_poses": c2w,
            "tracks_coord_frame": "camera",
        },
    )
    with pytest.raises(ValueError, match="pose\\+depth or 3D tracking"):
        validate_prediction(po_sample, {})


def test_b200_sync_and_zero_duplication_contract(tmp_path: Path) -> None:
    from sync_b200_coverage_to_outputs import sync_coverage

    res_dir = EB_DIR / "results" / "b200_full_single_gpu_20261128"
    cov_path = res_dir / "coverage.json"
    cov = json.loads(cov_path.read_text(encoding="utf-8"))
    queue_cfg = json.loads((res_dir / "jobs_external_priority.json").read_text(encoding="utf-8"))

    queued_pairs = {(j["group"], j["method"]) for j in queue_cfg["jobs"]}
    # Strict zero-duplication: unique jobs, never repeats Sintel or pre-existing TAPVid-3D omega-tapip3d
    assert len(queued_pairs) == len(queue_cfg["jobs"])
    for j in queue_cfg["jobs"]:
        assert j["group"] != "sintel"
        if j["method"] == "asymstream-tier1":
            assert j["group"] in {"tapvid3d_adt", "tapvid3d_drivetrack"}
        if j["method"] == "omega-tapip3d":
            assert j["group"] == "pointodyssey_test"

    # Sync preserves pre-existing local RTX 3090 native JSONs while seeding missing PStudio/Sintel/TUM-Long
    native_dir = tmp_path / "outputs"
    ext_dir = tmp_path / "outputs_external"
    local_po = native_dir / "pointodyssey" / "row5_asymstream_tier1_pointodyssey_test_results.json"
    local_po.parent.mkdir(parents=True)
    sentinel = {
        "summary": [{"method": "row5_asymstream_tier1", "dataset": "pointodyssey", "split": "test", "sentinel": 1.0}],
        "per_sequence": {f"test/s{i}": {} for i in range(13)},
    }
    local_po.write_text(json.dumps(sentinel), encoding="utf-8")

    events = sync_coverage(cov_path, native_dir, ext_dir)
    assert any(act == "skip_existing_native" and p == local_po for act, p, _ in events)
    assert json.loads(local_po.read_text(encoding="utf-8"))["summary"][0]["sentinel"] == 1.0

    seeded_pstudio = native_dir / "tapvid3d_pstudio" / "row5_asymstream_tier1_tapvid3d_pstudio_test_results.json"
    seeded_sintel = native_dir / "sintel" / "row5_asymstream_tier1_sintel_test_results.json"
    assert seeded_pstudio.is_file() and len(json.loads(seeded_pstudio.read_text())["per_sequence"]) == 156
    assert seeded_sintel.is_file() and len(json.loads(seeded_sintel.read_text())["per_sequence"]) == 21
    assert (ext_dir / "sintel" / "lingbot-map-v2-causal_sintel_test_results.json").is_file()

    # Synced external + native JSONs merge cleanly
    merged = merge_tables([native_dir, ext_dir], tmp_path / "merged")
    assert "sintel_test_merged" in merged
    assert "tapvid3d_pstudio_test_merged" in merged


def test_strict_tier2_checkpoint_loading_provenance_and_b200_row5g_row6d_adapters(tmp_path: Path) -> None:
    import sys as _sys
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in _sys.path:
        _sys.path.insert(0, scripts_dir)
    from matched_baseline_adapters import ADAPTERS
    from run_eval import compute_run_provenance, load_tier2_refiner_strict

    # B200 adapter registry explicitly exposes row5g and row6d
    assert "asymstream-row5g" in ADAPTERS
    assert "asymstream-row6d" in ADAPTERS

    # Missing or None checkpoint must fail loud instead of running uninitialized weights
    cfg_none = load_config(ROOT / "configs/ablations/row6d_asymstream_gcr_ssm.yaml", overrides=["ssm_refiner.checkpoint=null"])
    with pytest.raises(ValueError, match="refusing to run an uninitialized"):
        load_tier2_refiner_strict(cfg_none, device="cpu")

    cfg_missing = load_config(
        ROOT / "configs/ablations/row6d_asymstream_gcr_ssm.yaml",
        overrides=[f"ssm_refiner.checkpoint={tmp_path / 'does_not_exist.pt'}"],
    )
    with pytest.raises(FileNotFoundError, match="not found"):
        load_tier2_refiner_strict(cfg_missing, device="cpu")

    # Provenance fingerprints include deterministic config_sha256 and tier2_checkpoint_sha256
    fake_ckpt = tmp_path / "tiny.pt"
    fake_ckpt.write_bytes(b"checkpoint-bytes-for-hash")
    cfg_ok = load_config(
        ROOT / "configs/ablations/row6d_asymstream_gcr_ssm.yaml",
        overrides=[f"ssm_refiner.checkpoint={fake_ckpt}"],
    )
    prov = compute_run_provenance(cfg_ok)
    assert len(prov["config_sha256"]) == 64
    assert len(prov["tier2_checkpoint_sha256"]) == 64
