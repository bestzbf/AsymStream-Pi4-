from pathlib import Path

import numpy as np

from asymstream_pi4.config import load_config
from asymstream_pi4.geometry.target_surface import prefer_alternate, select_surface_tracks, surface_residuals


def test_only_supported_post_query_points_switch_in_world_coordinates():
    intrinsics = (10., 10., 8., 6.)
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = 3.
    pointmaps = np.zeros((3, 13, 17, 3), dtype=np.float32)
    pointmaps[..., 2] = 2.
    confidence = np.ones(pointmaps.shape[:-1], dtype=np.float32)
    raw = np.tile([3., 0., 2.5], (4, 3, 1))
    better = np.tile([3., 0., 2.], (4, 3, 1))
    raw[2, :, 0] = 20.     # The current hypothesis has no on-screen witness.
    better[3, :, 2] = -1.  # The proposed replacement is behind the camera.
    origin, refresh = raw.copy(), better.copy()
    origin[1], refresh[1] = better[1], raw[1]  # Refresh originally won this track.
    output, stats = select_surface_tracks(
        raw, origin, refresh, [0, 1, 0, 0], poses, pointmaps, confidence, lambda _: intrinsics,
    )
    expected = raw.copy()
    expected[0, 1:] = better[0, 1:]
    expected[1, 2] = better[1, 2]
    np.testing.assert_array_equal(output, expected)
    assert stats == {"supported": 3, "switched": 3}
    np.testing.assert_array_equal(raw[0, :, 2], 2.5)


def test_each_anchor_samples_its_own_surface_and_invalid_neighbors_abstain():
    depth = np.ones((17, 17)) * 2
    depth[:, 11:] = 4
    confidence = np.ones_like(depth)
    points = np.array([[0., 0., 2.5], [1.6, 0., 4.], [0., 0., -1.]])
    args = (points, np.eye(4), (10., 10., 8., 8.), depth, confidence)
    errors = surface_residuals(*args)
    np.testing.assert_allclose(errors, [.25, 0., np.inf])
    assert prefer_alternate(errors[:1], errors[1:2]).item()
    depth[8, 14] = np.nan
    assert not prefer_alternate(errors[:1], surface_residuals(*args)[1:2]).item()


def test_target_surface_is_opt_in():
    configs = Path(__file__).resolve().parents[1] / "configs" / "ablations"
    assert not load_config(configs / "row5g_asymstream_pose_gcr.yaml").tracker.use_target_surface_anchor
    assert load_config(configs / "row5g_target_surface.yaml").tracker.use_target_surface_anchor
