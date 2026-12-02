"""Frozen PointOdyssey visibility readout for native Row5g tracks."""

import numpy as np
from scipy.special import expit, logit


# portable_full_weights.json, SHA-256 6af9cc05c27fb4aea9d73cb769a8c44cc5a1c571de6677dd3af60f7808433905.
# Feature statistics, intercept and coefficients were fitted on 131 PointOdyssey train scenes.
_CENTER = np.array([
    0.5270272562943673, 0.6771927072719773, 0.5302205590983429, 0.6044829674984925,
    0.6930558956070411, 0.01972507156488427, 0.031837854962625936,
])
_SCALE = np.array([
    3.576371988306676, 0.3944451698705498, 0.32310130860116343, 0.22038031956027723,
    0.23672568725576912, 0.13905392161552618, 0.11635475004443188,
])
_INTERCEPT = 0.0535722309295457
_COEFFICIENTS = np.array([
    1.3796331587498596, 0.23903306158633925, 0.1304738878203423, 0.45954729697761604,
    0.04794580192257438, -0.025008645983428286, -0.07702333226022048,
])


def po_static_visibility(features: np.ndarray, prior: np.ndarray, raw_xyz: np.ndarray) -> np.ndarray:
    """Return one probability per [query, frame] from the native twelve-channel feature array."""
    return po_static_visibility_from_channels(
        prior, raw_xyz, features[..., 4], features[..., 5], features[..., 6],
        features[..., 7], features[..., 8], features[..., 9:12],
    )


def po_static_visibility_from_channels(prior, raw_xyz, motion, geometry, origin, refresh, seam, anchor_delta):
    """Evaluate the fitted seven inputs without assembling unused trajectory or z-buffer features."""
    prior_logit = logit(np.clip(prior.astype(np.float64, copy=False), 0.001, 0.999))
    radius = np.maximum(np.linalg.norm(raw_xyz, axis=-1), 0.5)
    disagreement = np.log1p(np.linalg.norm(anchor_delta.astype(np.float64, copy=False), axis=-1) / radius)
    signals = np.stack((prior_logit, motion, geometry, origin, refresh, seam, disagreement), axis=-1)
    if not np.isfinite(signals).all():
        raise ValueError("Nonfinite input to PO static visibility")
    standardized = np.clip((signals - _CENTER) / _SCALE, -8, 8)
    return expit(standardized @ _COEFFICIENTS + _INTERCEPT)
