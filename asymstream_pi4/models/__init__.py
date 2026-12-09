"""Trainable lightweight models for Tier 2 post-chunk trajectory, N2N spatial, & occlusion calibration."""

from .latent_adapter import (
    LatentRecurrentCrossChunkAdapter,
    LatentStateReadBlock,
)
from .neural_factor_net import (
    LOOP_GLOBAL_DIM,
    LOOP_SPATIAL_CHANNELS,
    LOOP_SPATIAL_HW,
    ODOM_FEAT_DIM,
    LoopPatchCrossVerifier,
    NeuralLoopFactorNet,
    OdomUncertaintyNet,
    load_neural_factor_net_strict,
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
    "LOOP_GLOBAL_DIM",
    "LOOP_SPATIAL_CHANNELS",
    "LOOP_SPATIAL_HW",
    "LatentRecurrentCrossChunkAdapter",
    "LatentStateReadBlock",
    "LoopPatchCrossVerifier",
    "NeuralLoopFactorNet",
    "ODOM_FEAT_DIM",
    "OdomUncertaintyNet",
    "SelectiveDiagonalSSMBlock",
    "Spatial3DNeighborhoodCoupler",
    "Tier2RefinerLoss",
    "build_scale_invariant_tier2_features",
    "build_tier2_refiner_features",
    "compute_propagated_zbuffer_depth_diff",
    "compute_zbuffer_depth_diff",
    "load_neural_factor_net_strict",
    "parallel_associative_scan",
]
