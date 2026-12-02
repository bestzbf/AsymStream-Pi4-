from pathlib import Path

import numpy as np
from unittest import TestCase
from unittest.mock import patch
import torch

from asymstream_pi4.config import load_config
from asymstream_pi4.models.po_static_visibility import po_static_visibility
from asymstream_pi4.pipelines import streaming_pipeline


CONFIGS = Path(__file__).resolve().parents[1] / "configs/ablations"


class TestPOStaticVisibility(TestCase):
    def test_fixed_po_visibility_on_zero_prior_and_query_prefix(self):
        cfg = load_config(str(CONFIGS / "row5g_po_static_visibility.yaml"))
        assert not load_config(str(CONFIGS / "row5g_asymstream_pose_gcr.yaml")).tracker.po_static_visibility
        assert cfg.tracker.po_static_visibility and not cfg.ssm_refiner.enabled
        features = np.arange(48, dtype=np.float32).reshape(1, 4, 12) / 17
        prior = np.array([[0, .25, .5, 1]], dtype=np.float32)
        xyz = np.array([[[np.nan, 0, 0], [0, 0, .4], [1, 0, 3], [2, 0, 4]]], dtype=np.float32)

        visibility = po_static_visibility(features, prior, np.nan_to_num(xyz))
        # Frozen fitting implementation output, including two positions before the query.
        expected = [[0.011475344660092457, 0.4983227069536597, 0.9474630934609636, 0.9995403856875573]]
        np.testing.assert_allclose(visibility, expected, rtol=1e-14, atol=1e-15)
        features[..., 3] = np.nan  # The trained readout does not use the surface residual.
        np.testing.assert_array_equal(visibility, po_static_visibility(features, prior, np.nan_to_num(xyz)))
        cfg.ssm_refiner.enabled = True
        with self.assertRaisesRegex(ValueError, "Tier-1"):
            streaming_pipeline.AsymStreamPi4Pipeline(None, cfg)

    def test_sparse_observations_match_dense_surface_reference(self):
        cfg = load_config(str(CONFIGS / "row5g_po_static_visibility.yaml"))
        pipe = streaming_pipeline.AsymStreamPi4Pipeline(None, cfg)
        rng = np.random.default_rng(19)
        n, t, h, w = 3, 6, 9, 11
        xy = rng.uniform(-2, 14, (n, t, 2)).astype("f")
        xyz = rng.normal(0, 1, (n, t, 3)).astype("f")
        ref = xyz + rng.uniform(-.3, .3, xyz.shape).astype("f")
        xy[0, 0, 0] = xyz[1, 1, 1] = ref[2, 2, 2] = np.nan
        prior, motion, origin, refresh = rng.random((4, n, t), dtype=np.float32)
        origin[0, 2] = refresh[1, 1] = motion[1, 2] = np.nan
        geo = rng.random((t, h, w), dtype=np.float32)
        seam = np.array([0, 0, 0, 1, 0, 1], dtype=np.float32)
        poses = np.tile(np.eye(4, dtype=np.float32), (t, 1, 1))
        y, x = np.mgrid[:h, :w]
        points = np.tile(np.stack((x, y, 1 + x + y), axis=-1).astype("f"), (t, 1, 1, 1))
        q = np.array([0, 2, 5])
        clean = np.nan_to_num(xyz)
        for alternate, origin_signal, refresh_signal in [(None, None, None), (ref, origin, refresh)]:
            as_t = torch.from_numpy
            def finite_or(array, fallback):
                return as_t(np.where(np.isfinite(array), array, fallback)) if array is not None else None

            features = streaming_pipeline.build_tier2_refiner_features(
                as_t(np.nan_to_num(xy)), as_t(clean), as_t(poses), as_t(points), as_t(motion),
                as_t(geo), as_t(prior), as_t(seam), as_t(q), finite_or(alternate, clean),
                finite_or(origin_signal, prior), finite_or(refresh_signal, motion), use_propagated_zbuf=True,
            )
            expected = po_static_visibility(features.numpy(), prior, clean)
            with patch.object(streaming_pipeline, "build_tier2_refiner_features", side_effect=AssertionError):
                returned, actual = pipe._apply_tier2_refiner(
                    xy, xyz, alternate, prior, motion, None, None, geo, seam, q, origin_signal, refresh_signal,
                )
            assert returned is xyz
            np.testing.assert_array_equal(actual, expected)
