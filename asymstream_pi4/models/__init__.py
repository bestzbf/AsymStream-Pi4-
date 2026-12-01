"""Trainable lightweight models for Tier 2 post-chunk trajectory, N2N spatial, & occlusion calibration."""

from .ssm_refiner import (
    CrossChunkDualStateSSMRefiner,
    GatedDeltaNetBlock,
    SelectiveDiagonalSSMBlock,
    Spatial3DNeighborhoodCoupler,
    Tier2RefinerLoss,
    build_tier2_refiner_features,
    compute_propagated_zbuffer_depth_diff,
    compute_zbuffer_depth_diff,
    parallel_associative_scan,
)

__all__ = [
    "CrossChunkDualStateSSMRefiner",
    "GatedDeltaNetBlock",
    "SelectiveDiagonalSSMBlock",
    "Spatial3DNeighborhoodCoupler",
    "Tier2RefinerLoss",
    "build_tier2_refiner_features",
    "compute_propagated_zbuffer_depth_diff",
    "compute_zbuffer_depth_diff",
    "parallel_associative_scan",
]
