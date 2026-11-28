"""Hardware efficiency & scaling metrics for single-RTX-3090 benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

from ..pipelines.base import Streaming4DOutput


@dataclass
class EfficiencySummary:
    mean_peak_vram_gib: float
    max_peak_vram_gib: float
    mean_fps: float
    oom_rate: float
    max_frames_succeeded: int


def summarize_efficiency(outputs: Iterable[Tuple[int, Streaming4DOutput]]) -> Dict[str, float]:
    items = list(outputs)
    if not items:
        return {
            "mean_peak_vram_gib": 0.0,
            "max_peak_vram_gib": 0.0,
            "mean_fps": 0.0,
            "oom_rate": 0.0,
            "max_frames_succeeded": 0,
        }
    vrams = [o.peak_vram_gib for _, o in items if not o.oom_triggered]
    fps_list = [o.fps for _, o in items if not o.oom_triggered]
    oom_count = sum(1 for _, o in items if o.oom_triggered)
    max_ok_t = max((t for t, o in items if not o.oom_triggered), default=0)
    return {
        "mean_peak_vram_gib": float(sum(vrams) / len(vrams)) if vrams else 0.0,
        "max_peak_vram_gib": float(max(vrams)) if vrams else 0.0,
        "mean_fps": float(sum(fps_list) / len(fps_list)) if fps_list else 0.0,
        "oom_rate": float(oom_count / len(items)),
        "max_frames_succeeded": int(max_ok_t),
    }
