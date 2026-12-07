"""Trainable lightweight models for Tier 2 post-chunk trajectory, N2N spatial, & occlusion calibration."""

from .latent_adapter import (
    LatentRecurrentCrossChunkAdapter,
    LatentStateReadBlock,
)
from .ssm_refiner import (
    BidirectionalDiagonalSSMBlock,
    CrossChunkDualStateSSMRefiner,
    GatedDeltaNetBlock,
    SelectiveDiagonalSSMBlock,
    Spatial3DNeighborhoodCoupler,
    Tier2RefinerLoss,
    build_scale_invariant_tier2_features,
    build_tier2_refiner_features,
    compute_propagated_zbuffer_depth_diff,
    compute_zbuffer_depth_diff,
    parallel_associative_scan,
)

__all__ = [
    "BidirectionalDiagonalSSMBlock",
    "CrossChunkDualStateSSMRefiner",
    "GatedDeltaNetBlock",
    "LatentRecurrentCrossChunkAdapter",
    "LatentStateReadBlock",
    "SelectiveDiagonalSSMBlock",
    "Spatial3DNeighborhoodCoupler",
    "Tier2RefinerLoss",
    "build_scale_invariant_tier2_features",
    "build_tier2_refiner_features",
    "compute_propagated_zbuffer_depth_diff",
    "compute_zbuffer_depth_diff",
    "parallel_associative_scan",
]
