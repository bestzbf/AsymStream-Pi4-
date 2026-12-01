"""Hybrid sliding-window scheduler ensuring |V_k| <= W_max <= 64."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

from ..config import WindowConfig


@dataclass(frozen=True)
class WindowStep:
    """Represents one bounded streaming forward chunk V_k."""

    chunk_idx: int
    global_indices: List[int]
    static_anchors: List[int]
    dynamic_anchors: List[int]
    overlap_indices: List[int]
    new_indices: List[int]

    @property
    def size(self) -> int:
        return len(self.global_indices)


class HybridWindowScheduler:
    """Produces bounded-size hybrid frame sets V_k = M_stat U M_dyn U O_k U C_k."""

    def __init__(self, cfg: WindowConfig):
        if cfg.w_max > 64:
            raise ValueError(f"Pi4 training context cap is 64; got w_max={cfg.w_max}")
        if cfg.chunk_new < 1:
            raise ValueError("chunk_new must be >= 1")
        self.cfg = cfg

    def build_step(
        self,
        chunk_idx: int,
        new_start: int,
        total_frames: int,
        static_anchors: Sequence[int] = (),
        dynamic_anchors: Sequence[int] = (),
        prev_end: Optional[int] = None,
    ) -> WindowStep:
        """Construct a single WindowStep enforcing |V_k| <= w_max."""
        if new_start >= total_frames:
            raise ValueError(f"new_start {new_start} >= total_frames {total_frames}")

        # Reserve slots for anchors and overlap first, then fit up to chunk_new frames.
        m_stat = sorted(set(int(i) for i in static_anchors if 0 <= int(i) < new_start))
        m_stat = m_stat[: self.cfg.k_static]

        m_dyn = sorted(
            set(int(i) for i in dynamic_anchors if 0 <= int(i) < new_start and i not in m_stat)
        )
        m_dyn = m_dyn[: self.cfg.k_dynamic]

        overlap: List[int] = []
        if chunk_idx > 0 and self.cfg.overlap > 0:
            ov_end = new_start if prev_end is None else min(prev_end, new_start)
            ov_start = max(0, ov_end - self.cfg.overlap)
            overlap = [i for i in range(ov_start, ov_end) if i not in m_stat and i not in m_dyn]

        anchor_union = set(m_stat) | set(m_dyn) | set(overlap)
        remaining = max(1, self.cfg.w_max - len(anchor_union))
        if (
            chunk_idx == 0
            and self.cfg.single_chunk_if_fits
            and total_frames <= self.cfg.w_max
            and not anchor_union
        ):
            step_new_count = total_frames
        else:
            step_new_count = min(self.cfg.chunk_new, remaining, total_frames - new_start)
        new_indices = list(range(new_start, new_start + step_new_count))

        global_indices = sorted(anchor_union | set(new_indices))
        if len(global_indices) > self.cfg.w_max:
            # Trim excess anchors (never drop frame 0 or overlap/new frames).
            trim_pool = [i for i in m_dyn if i not in overlap and i != 0]
            while len(global_indices) > self.cfg.w_max and trim_pool:
                drop = trim_pool.pop()
                m_dyn.remove(drop)
                global_indices = sorted(set(m_stat) | set(m_dyn) | set(overlap) | set(new_indices))

        return WindowStep(
            chunk_idx=chunk_idx,
            global_indices=global_indices,
            static_anchors=m_stat,
            dynamic_anchors=m_dyn,
            overlap_indices=overlap,
            new_indices=new_indices,
        )

    def plan_contiguous_chunks(self, total_frames: int) -> List[WindowStep]:
        """Static contiguous chunk plan (used by Row 2 / Row 3 baselines without dynamic anchors)."""
        steps: List[WindowStep] = []
        cursor = 0
        idx = 0
        while cursor < total_frames:
            step = self.build_step(
                chunk_idx=idx,
                new_start=cursor,
                total_frames=total_frames,
                static_anchors=[0] if idx > 0 and self.cfg.k_static > 0 else [],
            )
            steps.append(step)
            cursor = step.new_indices[-1] + 1
            idx += 1
        return steps
