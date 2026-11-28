#!/usr/bin/env python3
"""Verify RTX 3090 environment, Pi4 weights, and dataset directory readiness."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asymstream_pi4.datasets import (
    BonnDynamicDataset,
    Long3DDataset,
    PointOdysseyDataset,
    SintelDynamicDataset,
    TAPVid3DDataset,
    TUMDynamicsDataset,
)


def main() -> None:
    print("=== Hardware & Pi4 Checkpoint Check ===")
    try:
        import torch

        print(f"PyTorch: {torch.__version__} | CUDA avail: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            print(f"GPU 0: {props.name} ({props.total_memory / (1024 ** 3):.2f} GiB)")
    except Exception as exc:
        print(f"PyTorch check failed: {exc}")

    ckpt = ROOT / "checkpoints" / "pi4" / "model.safetensors"
    if ckpt.is_file():
        size_mb = ckpt.stat().st_size / (1024 * 1024)
        status = "READY" if ckpt.stat().st_size >= 1995000000 else "PARTIAL (still downloading)"
        print(f"Pi4 weights: {ckpt} ({size_mb:.2f} MB) -> {status}")
    else:
        print(f"Pi4 weights: MISSING ({ckpt})")

    print("\n=== Dataset Readiness Check ===")
    data_root = ROOT / "data"
    checks = [
        ("PointOdyssey sample", PointOdysseyDataset(data_root / "pointodyssey", split="sample")),
        ("PointOdyssey val", PointOdysseyDataset(data_root / "pointodyssey", split="val")),
        ("PointOdyssey test", PointOdysseyDataset(data_root / "pointodyssey", split="test")),
        ("PointOdyssey train", PointOdysseyDataset(data_root / "pointodyssey", split="train")),
        ("TAPVid-3D (all)", TAPVid3DDataset(data_root / "tapvid3d")),
        ("TUM RGB-D Dynamics", TUMDynamicsDataset(data_root / "tum_dynamics")),
        ("Bonn RGB-D Dynamic", BonnDynamicDataset(data_root / "bonn")),
        ("MPI Sintel Dynamic", SintelDynamicDataset(data_root / "sintel")),
        ("Long3D", Long3DDataset(data_root / "long3d")),
    ]
    for label, ds in checks:
        n = len(ds)
        state = f"READY ({n} sequences)" if n > 0 else f"EMPTY ({ds.root})"
        print(f"  - {label:22s}: {state}")


if __name__ == "__main__":
    main()
