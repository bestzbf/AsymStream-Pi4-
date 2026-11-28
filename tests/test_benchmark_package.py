"""Tests for high-VRAM configs, portable config resolution, external prediction eval, and table merger."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EB_DIR = ROOT / "experiments_benchmark"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EB_DIR) not in sys.path:
    sys.path.insert(0, str(EB_DIR))

from asymstream_pi4.config import ExperimentConfig, _resolve_portable_path, load_config
from asymstream_pi4.datasets import SequenceSample
from eval_external_predictions import evaluate_external_sequence
from merge_multi_server_tables import merge_tables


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
