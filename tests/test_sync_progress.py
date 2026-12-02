"""Unit tests for multi-server GitHub milestone progress sync."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_sync_module():
    spec = importlib.util.spec_from_file_location(
        "sync_progress_to_github",
        ROOT / "scripts" / "sync_progress_to_github.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_milestone_fingerprint_ignores_minor_cache_ticks():
    mod = _load_sync_module()
    base_tier2 = {
        "state": "running",
        "completed_stages": ["sanity_cache"],
        "stereo4d_done": 124,
        "stereo4d_total": 293,
        "stereo4d_cache_progress": "124/293",
        "selection": None,
        "heldout_selected_arm": None,
        "pstudio_transfer_status": None,
    }
    tick_tier2 = dict(base_tier2, stereo4d_done=148, stereo4d_cache_progress="148/293")
    milestone_tier2 = dict(base_tier2, stereo4d_done=200, stereo4d_cache_progress="200/293")
    empty_5090 = {"gpu0": [], "gpu1": []}
    empty_3090 = {"completed": [], "pending": ["row3_masked_sim3:sintel"]}

    fp1, _ = mod.build_milestone_fingerprint(base_tier2, empty_5090, empty_3090)
    fp2, _ = mod.build_milestone_fingerprint(tick_tier2, empty_5090, empty_3090)
    fp3, _ = mod.build_milestone_fingerprint(milestone_tier2, empty_5090, empty_3090)
    assert fp1 == fp2
    assert fp1 != fp3

    with_5090 = {
        "gpu0": [
            {
                "dataset": "tapvid3d_pstudio",
                "file": "row5g_asymstream_pose_gcr_tapvid3d_pstudio_test_results.json",
                "run_name": "row5g_asymstream_pose_gcr",
                "num_sequences": 156,
                "metrics": {"aj_3d": 0.74, "official_post_query_aj_3d": 0.12},
                "sha256": "abcdef1234567890",
            }
        ],
        "gpu1": [],
    }
    fp4, label4 = mod.build_milestone_fingerprint(base_tier2, with_5090, empty_3090)
    assert fp4 != fp1
    assert "5090_done=1" in label4


def test_render_schedule_markdown_includes_disk_audit_and_results():
    mod = _load_sync_module()
    tier2 = {
        "state": "running",
        "stage": "full_cache_stereo4d_train",
        "completed_stages": ["sanity_cache"],
        "full_cache_train_npz": 300,
        "full_cache_val_npz": 100,
        "stereo4d_cache_progress": "140/293",
        "stereo4d_done": 140,
        "stereo4d_total": 293,
    }
    res_5090 = {
        "gpu0": [
            {
                "dataset": "bonn",
                "file": "row5g_mkgauge_bonn_test_results.json",
                "run_name": "row5g_mkgauge",
                "num_sequences": 8,
                "metrics": {"ate_rmse": 0.0365, "abs_rel": 0.0312, "max_peak_vram_gib": 5.9},
                "sha256": "1111222233334444",
            }
        ],
        "gpu1": [],
    }
    live_5090 = {
        "reachable": True,
        "gpus": ["0, 5950 MiB, 32607 MiB, 84 %"],
        "project_local_nvme_gib": 14.42,
        "local_nvme_breakdown_gib": {"/mnt/zbf": 2.01, "/home/v6-5090/.conda/envs/pi4_stream": 12.01},
        "local_nvme_budget_gib": 100,
        "within_100gib_budget": True,
        "root_avail_gib": 136,
        "gpu0_tail": ["[10/156] ok"],
        "gpu1_tail": ["[11/156] ok"],
    }
    light_3090 = {"completed": [], "pending": ["row3_masked_sim3:sintel"]}

    md = mod.render_schedule_markdown("2026-12-02T10:25:00Z", tier2, res_5090, live_5090, light_3090)
    assert "14.42 GiB" in md
    assert "PASS" in md
    assert "row5g_mkgauge" in md
    assert "0.0365" in md
