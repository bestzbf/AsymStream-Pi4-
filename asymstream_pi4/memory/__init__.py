"""Streaming memory management: anchors, hybrid window scheduler, and dual-branch KV routing."""

from .anchor_manager import (
    AnchorManager,
    QueryAnchorState,
    compute_reprojection_coverage,
    is_frame_geometrically_degenerate,
)
from .asym_kv_routing import (
    QueryTokenBank,
    QueryTokenEntry,
    batched_otsu_threshold,
    compute_dynamic_keep_mask,
    compute_per_head_key_diversity,
    compute_static_saliency,
    estimate_zeroshot_qk_dynamic_prior,
    flash_sdpa_with_rank1_key_bias,
    select_per_head_static_kv_indices,
)
from .window_scheduler import HybridWindowScheduler, WindowStep

__all__ = [
    "AnchorManager",
    "QueryAnchorState",
    "compute_reprojection_coverage",
    "is_frame_geometrically_degenerate",
    "HybridWindowScheduler",
    "WindowStep",
    "QueryTokenBank",
    "QueryTokenEntry",
    "compute_static_saliency",
    "compute_per_head_key_diversity",
    "select_per_head_static_kv_indices",
    "batched_otsu_threshold",
    "estimate_zeroshot_qk_dynamic_prior",
    "flash_sdpa_with_rank1_key_bias",
    "compute_dynamic_keep_mask",
]
