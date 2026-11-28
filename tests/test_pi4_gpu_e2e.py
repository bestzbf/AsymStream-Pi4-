"""Real RTX 3090 GPU end-to-end equivalence and streaming validation for Pi4 weights."""

from pathlib import Path

import numpy as np
import pytest
import torch

from asymstream_pi4.config import load_config
from asymstream_pi4.models import CrossChunkDualStateSSMRefiner
from asymstream_pi4.pi4_adapter import FrozenPi4Adapter
from asymstream_pi4.pipelines import (
    AsymStreamPi4Pipeline,
    NaiveChunkPi4Pipeline,
)

WEIGHTS = Path("/home/zbf/Desktop/codecode/checkpoints/pi4/model.safetensors")
ROOT = Path("/home/zbf/Desktop/codecode")


def _weights_ready() -> bool:
    return WEIGHTS.is_file() and WEIGHTS.stat().st_size >= 1995000000


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _weights_ready(),
    reason="Requires CUDA GPU and completed model.safetensors (~2.0 GB)",
)
def test_frozen_adapter_matches_upstream_pi4_and_streams_cleanly():
    from pi4 import Pi4

    model = Pi4.from_pretrained(str(WEIGHTS)).cuda().eval()
    cfg_row0 = load_config(ROOT / "configs/ablations/row0_full_joint.yaml")
    adapter_exact = FrozenPi4Adapter(model, cfg_row0.asym_kv)

    # 1. Numerical equivalence check on short sequence (T=8, 128x192)
    torch.manual_seed(0)
    imgs = torch.rand(1, 8, 3, 128, 192, device="cuda")
    ref = adapter_exact.forward_exact_window(imgs, query_frame=0)
    norm = adapter_exact.normalize_images(imgs)
    geo = adapter_exact.run_geometry(norm)
    assert torch.allclose(ref["camera_poses"], geo["camera_poses"], atol=1e-4)
    assert torch.allclose(ref["local_points"], geo["local_points"], atol=3e-3)
    assert float((ref["local_points"] - geo["local_points"]).abs().mean().item()) < 1e-4

    # 1b. Static-weighted CameraHead pooling parity when dynamic_mask=0, geo_conf=1
    _, t_len, _, h_img, w_img = imgs.shape
    zeros_dyn = torch.zeros((t_len, h_img, w_img), device="cuda")
    ones_conf = torch.ones((t_len, h_img, w_img), device="cuda")
    poses_unif = adapter_exact.refine_camera_poses_static_weighted(
        geo["geometry"], geo["positions"], zeros_dyn, ones_conf, gamma=2.0
    )
    assert torch.allclose(poses_unif, geo["camera_poses"][0], atol=1e-5)

    # Masking half the frame shifts static-weighted pose cleanly (finite & valid SO(3))
    half_dyn = zeros_dyn.clone()
    half_dyn[:, : h_img // 2, :] = 0.95
    poses_masked = adapter_exact.refine_camera_poses_static_weighted(
        geo["geometry"], geo["positions"], half_dyn, ones_conf, gamma=2.0
    )
    assert torch.isfinite(poses_masked).all()
    assert not torch.allclose(poses_masked, poses_unif, atol=1e-5)

    # 2. Streaming E2E check across Row 2, Row 4, Row 5, Row 6 on T=36 frames (256x384, w_max=20)
    imgs_cpu = torch.rand(36, 3, 256, 384)
    q_pts = np.array([[64.0, 64.0], [192.0, 128.0], [280.0, 180.0]], dtype=np.float32)
    q_frames = np.array([0, 0, 18], dtype=np.int64)

    for cfg_file in (
        "configs/ablations/row2_naive_chunk.yaml",
        "configs/ablations/row4_hybrid_window.yaml",
        "configs/ablations/row5_asymstream_tier1.yaml",
        "configs/ablations/row6_asymstream_tier2.yaml",
    ):
        cfg = load_config(
            ROOT / cfg_file,
            overrides=[
                "window.w_max=20",
                "window.k_static=2",
                "window.k_dynamic=2",
                "window.overlap=4",
                "window.chunk_new=10",
            ],
        )
        adp = FrozenPi4Adapter(model, cfg.asym_kv)
        ssm = CrossChunkDualStateSSMRefiner(cfg.ssm_refiner).cuda().eval() if cfg.ssm_refiner.enabled else None
        pipe = (
            NaiveChunkPi4Pipeline(adp, cfg)
            if cfg.method == "naive_chunk"
            else AsymStreamPi4Pipeline(adp, cfg, ssm_refiner=ssm)
        )
        out = pipe.run(imgs_cpu, query_points_2d=q_pts, query_frames=q_frames)
        assert not out.oom_triggered
        assert np.isfinite(out.camera_poses).all()
        assert np.isfinite(out.depths).all()
        assert out.tracks_3d is not None and out.tracks_3d.shape == (3, 36, 3)
        assert out.peak_vram_gib < 12.0
