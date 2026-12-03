"""Unit tests for sharded evaluation, exact summary merging, and atomic result saving."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from asymstream_pi4.config import load_config
from asymstream_pi4.evaluation import save_eval_results

ROOT = Path(__file__).resolve().parents[1]


def _load_run_eval():
    spec = importlib.util.spec_from_file_location("run_eval_mod", ROOT / "scripts" / "run_eval.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_merge_eval_shards_matches_single_run_and_cleans_up(tmp_path: Path):
    mod = _load_run_eval()
    cfg = load_config(ROOT / "configs" / "ablations" / "row5g_asymstream_pose_gcr.yaml")
    cfg.output_dir = str(tmp_path)

    all_seqs = {
        "pstudio/basketball_1.npz": {
            "seq": "pstudio/basketball_1.npz",
            "T": 150,
            "oom": False,
            "peak_vram_gib": 4.7,
            "fps": 1.2,
            "aj_3d": 0.72,
            "apd_3d": 0.86,
            "oa": 0.85,
            "official_post_query_aj_3d": 0.08,
        },
        "pstudio/boxes_1.npz": {
            "seq": "pstudio/boxes_1.npz",
            "T": 150,
            "oom": False,
            "peak_vram_gib": 5.1,
            "fps": 1.0,
            "aj_3d": 0.78,
            "apd_3d": 0.88,
            "oa": 0.89,
            "official_post_query_aj_3d": 0.06,
        },
        "pstudio/football_1.npz": {
            "seq": "pstudio/football_1.npz",
            "T": 150,
            "oom": False,
            "peak_vram_gib": 4.9,
            "fps": 1.4,
            "aj_3d": 0.75,
            "apd_3d": 0.87,
            "oa": 0.87,
            "official_post_query_aj_3d": 0.09,
        },
    }
    expected = mod.aggregate_eval_summary(all_seqs, cfg, "tapvid3d_pstudio", "test")

    ds_dir = tmp_path / "tapvid3d_pstudio"
    names = sorted(all_seqs)
    for shard_idx in range(2):
        sub = {names[i]: all_seqs[names[i]] for i in range(len(names)) if i % 2 == shard_idx}
        sub_sum = mod.aggregate_eval_summary(sub, cfg, "tapvid3d_pstudio", "test")
        save_eval_results(ds_dir, f"{cfg.name}_tapvid3d_pstudio_test_shard{shard_idx}of2", [sub_sum], sub)

    merged_path = mod.merge_eval_shards(
        tmp_path, cfg, "tapvid3d_pstudio", "test", num_shards=2, cleanup_shards=True
    )
    assert merged_path.is_file()
    payload = json.loads(merged_path.read_text(encoding="utf-8"))
    assert list(payload["per_sequence"].keys()) == names
    got = payload["summary"][0]
    for k, v in expected.items():
        if isinstance(v, float):
            assert got[k] == pytest.approx(v, abs=1e-9)
        else:
            assert got[k] == v

    # Shard artifacts cleaned up, no leftover atomic temp files
    assert not list(ds_dir.glob("*_shard*"))
    assert not list(ds_dir.glob("*.tmp"))


def test_merge_eval_shards_rejects_mismatched_config_or_overlap(tmp_path: Path):
    mod = _load_run_eval()
    cfg = load_config(ROOT / "configs" / "ablations" / "row5g_asymstream_pose_gcr.yaml")
    cfg_other = load_config(ROOT / "configs" / "ablations" / "row5g_focal_surface.yaml")
    ds_dir = tmp_path / "bonn"

    seq_a = {"a": {"seq": "a", "T": 100, "oom": False, "peak_vram_gib": 4.5, "fps": 2.0, "ate_rmse": 0.03}}
    seq_b = {"b": {"seq": "b", "T": 100, "oom": False, "peak_vram_gib": 4.6, "fps": 2.2, "ate_rmse": 0.04}}

    save_eval_results(ds_dir, f"{cfg.name}_bonn_test_shard0of2", [mod.aggregate_eval_summary(seq_a, cfg, "bonn", "test")], seq_a)
    save_eval_results(ds_dir, f"{cfg.name}_bonn_test_shard1of2", [mod.aggregate_eval_summary(seq_b, cfg_other, "bonn", "test")], seq_b)
    with pytest.raises(ValueError, match="Config SHA mismatch"):
        mod.merge_eval_shards(tmp_path, cfg, "bonn", "test", num_shards=2)

    save_eval_results(ds_dir, f"{cfg.name}_bonn_test_shard1of2", [mod.aggregate_eval_summary(seq_a, cfg, "bonn", "test")], seq_a)
    with pytest.raises(ValueError, match="Duplicate sequences"):
        mod.merge_eval_shards(tmp_path, cfg, "bonn", "test", num_shards=2)
