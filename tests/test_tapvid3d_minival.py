"""Unit tests for pinned official DeepMind TAPVid-3D minival split support."""

from __future__ import annotations

import importlib.util
from collections import Counter
from pathlib import Path

import pytest

from asymstream_pi4.config import load_config
from asymstream_pi4.datasets import TAPVid3DDataset
from asymstream_pi4.datasets.tapvid3d_splits import TAPVID3D_MINIVAL_FILES

ROOT = Path(__file__).resolve().parents[1]


def _load_run_eval():
    spec = importlib.util.spec_from_file_location("run_eval_minival_mod", ROOT / "scripts" / "run_eval.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_official_minival_lists_exact_counts_and_balance():
    assert set(TAPVID3D_MINIVAL_FILES) == {"adt", "drivetrack", "pstudio"}
    for domain, names in TAPVID3D_MINIVAL_FILES.items():
        assert len(names) == 50, f"{domain} should have 50 minival clips"
        assert len(set(names)) == 50, f"{domain} has duplicate minival filenames"

    cats = Counter(name.rsplit("_", 1)[0] for name in TAPVID3D_MINIVAL_FILES["pstudio"])
    assert set(cats) == {"basketball", "boxes", "football", "juggle", "softball", "tennis"}
    assert all(v >= 6 for v in cats.values())


def test_tapvid3d_dataset_minival_filter_and_strict_check(tmp_path: Path):
    pstudio_dir = tmp_path / "tapvid3d" / "pstudio"
    pstudio_dir.mkdir(parents=True)
    # Create all 50 official minival files + 10 non-minival extras
    for name in TAPVID3D_MINIVAL_FILES["pstudio"]:
        (pstudio_dir / name).write_bytes(b"")
    for extra in range(10):
        (pstudio_dir / f"extra_clip_{extra}.npz").write_bytes(b"")

    ds_full = TAPVid3DDataset(tmp_path / "tapvid3d", subset="pstudio", minival=False)
    ds_mini = TAPVid3DDataset(tmp_path / "tapvid3d", subset="pstudio", minival=True)
    assert len(ds_full) == 60
    assert len(ds_mini) == 50
    assert [p.name for p in ds_mini.npz_files] == list(TAPVID3D_MINIVAL_FILES["pstudio"])

    # Verify build_dataset routing in scripts/run_eval.py
    mod = _load_run_eval()
    cfg = load_config(ROOT / "configs" / "ablations" / "row5g_asymstream_pose_gcr.yaml")
    routed = mod.build_dataset("tapvid3d_pstudio_minival", tmp_path, cfg)
    assert isinstance(routed, TAPVid3DDataset)
    assert routed.minival is True
    assert routed.subset == "pstudio"
    assert len(routed) == 50

    # Strict mode must reject incomplete minival directories
    (pstudio_dir / TAPVID3D_MINIVAL_FILES["pstudio"][0]).unlink()
    with pytest.raises(FileNotFoundError, match="Incomplete TAPVid-3D pstudio minival"):
        TAPVid3DDataset(tmp_path / "tapvid3d", subset="pstudio", minival=True, strict_minival=True)
