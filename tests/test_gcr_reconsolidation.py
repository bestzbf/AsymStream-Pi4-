"""Unit tests for LingBot-Map-inspired GCR reconsolidation and StaticTrajectoryBank."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from asymstream_pi4.config import ExperimentConfig, load_config
from asymstream_pi4.geometry.sim3_stitcher import Sim3Transform, interpolate_sim3_keyframes
from asymstream_pi4.memory.asym_kv_routing import StaticTrajectoryBank
from asymstream_pi4.pi4_adapter import FrozenPi4Adapter, _routed_global_block_forward
from asymstream_pi4.pipelines import AsymStreamPi4Pipeline


class _TinyAttn(nn.Module):
    def __init__(self, dim: int = 32, heads: int = 2):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.q_norm = nn.LayerNorm(dim // heads)
        self.k_norm = nn.LayerNorm(dim // heads)
        self.proj = nn.Linear(dim, dim)


class _TinyGlobalBlock(nn.Module):
    def __init__(self, dim: int = 32, heads: int = 2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _TinyAttn(dim=dim, heads=heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.residual_scales = None


def test_interpolate_sim3_keyframes_geodesic():
    rot0 = np.eye(3, dtype=np.float64)
    theta = np.deg2rad(90.0)
    rot1 = np.array(
        [[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    tf0 = Sim3Transform(scale=1.0, rotation=rot0, translation=np.zeros(3))
    tf1 = Sim3Transform(scale=4.0, rotation=rot1, translation=np.array([1.0, 2.0, 0.0]))

    seq = interpolate_sim3_keyframes(total_frames=12, keyframe_indices=[2, 10], keyframe_deltas=[tf0, tf1])
    assert len(seq) == 12
    assert np.isclose(seq[0].scale, 1.0, atol=1e-6)
    assert np.isclose(seq[2].scale, 1.0, atol=1e-6)
    assert np.isclose(seq[10].scale, 4.0, atol=1e-5)
    assert np.isclose(seq[11].scale, 4.0, atol=1e-5)
    # Geodesic midpoint of log-scale between 1.0 and 4.0 at t=6 is sqrt(1 * 4) = 2.0
    assert np.isclose(seq[6].scale, 2.0, atol=1e-5)
    # Endpoint point mapping matches tf1 exactly
    p = np.array([[1.0, -0.5, 2.0]])
    assert np.allclose(seq[10].apply_points(p), tf1.apply_points(p), atol=1e-5)


def test_static_trajectory_bank_selection_overwrite_and_gather():
    bank = StaticTrajectoryBank(tokens_per_frame=4, max_tokens=8)
    grid_hw = (4, 4)
    n_patch = 16
    dim = 32
    dyn = torch.zeros(4, 4)
    dyn[:2, :] = 0.95  # top half highly dynamic
    conf = torch.ones(4, 4)

    hidden0 = torch.randn(5 + n_patch, dim)
    bank.store_frame(0, hidden0, dyn, conf, grid_hw)
    bank.store_frame(10, torch.randn(5 + n_patch, dim), dyn, conf, grid_hw)
    bank.store_frame(20, torch.randn(5 + n_patch, dim), dyn, conf, grid_hw)

    # max_tokens=8 -> frame 0 preserved + latest frame 20 preserved, frame 10 evicted
    assert 0 in bank.entries
    assert 20 in bank.entries
    assert 10 not in bank.entries

    # Overwrite frame 20 cleanly during GCR reconsolidation
    new_hidden20 = torch.full((5 + n_patch, dim), 3.0)
    bank.store_frame(20, new_hidden20, dyn, conf, grid_hw)
    assert len(bank.entries) == 2

    gathered = bank.gather_tokens(active_frames_in_window={0}, device=torch.device("cpu"), dtype=torch.float32)
    assert gathered is not None
    assert gathered.shape == (1, 4, dim)
    assert torch.allclose(gathered, torch.full((1, 4, dim), 3.0), atol=1e-2)


def test_routed_global_block_with_bank_kv_and_bias():
    torch.manual_seed(0)
    blk = _TinyGlobalBlock(dim=32, heads=2)
    feats = torch.randn(1, 10, 32)
    k_bank = torch.randn(1, 2, 4, 16)
    v_bank = torch.randn(1, 2, 4, 16)

    out, _, _, _ = _routed_global_block_forward(
        blk,
        feats,
        bank_kv=(k_bank, v_bank),
        bank_logit_bias=-0.5,
    )
    assert out.shape == (1, 10, 32)
    assert torch.isfinite(out).all()


def test_select_gcr_keyframes_and_ablation_configs():
    cfg_t1 = load_config("/home/zbf/Desktop/codecode/configs/ablations/row5_asymstream_tier1.yaml")
    assert cfg_t1.gcr.enabled is False
    assert cfg_t1.asym_kv.inject_static_trajectory_bank is False

    cfg_gcr = load_config("/home/zbf/Desktop/codecode/configs/ablations/row5b_asymstream_gcr.yaml")
    assert cfg_gcr.gcr.enabled is True
    assert cfg_gcr.asym_kv.inject_static_trajectory_bank is False

    cfg_bank = load_config("/home/zbf/Desktop/codecode/configs/ablations/row5c_asymstream_gcr_trajbank.yaml")
    assert cfg_bank.gcr.enabled is True
    assert cfg_bank.asym_kv.inject_static_trajectory_bank is True

    # Verify _select_gcr_keyframes keeps 0, static_anchors, latest chunk kf, and caps at max_k
    pipe = AsymStreamPi4Pipeline(FrozenPi4Adapter(nn.Identity(), cfg_gcr.asym_kv), cfg_gcr)
    pipe.anchor_mgr.static_anchors = [0, 88, 176, 308]
    chunk_kfs = {k: k * 44 for k in range(15)}  # 0, 44, ..., 616
    sel = pipe._select_gcr_keyframes(chunk_kfs, max_k=8)
    assert len(sel) <= 8
    assert 0 in sel
    assert 616 in sel
    for sa in pipe.anchor_mgr.static_anchors:
        assert sa in sel
    assert sel == sorted(set(sel))


def test_row5g_pose_gcr_and_single_chunk_fast_path():
    from asymstream_pi4.config import WindowConfig
    from asymstream_pi4.memory import HybridWindowScheduler

    # Short videos (T <= w_max, e.g. Sintel T=50) run in a single chunk with zero artificial seam
    sched = HybridWindowScheduler(WindowConfig(w_max=64, chunk_new=44, overlap=8, single_chunk_if_fits=True))
    steps_50 = sched.plan_contiguous_chunks(50)
    assert len(steps_50) == 1
    assert steps_50[0].global_indices == list(range(50))

    steps_80 = sched.plan_contiguous_chunks(80)
    assert len(steps_80) == 2
    assert all(s.size <= 64 for s in steps_80)

    # Upgraded row5g & row6d configs enable Pose-Anchored GCR & clean Sim(3) while row5 stays legacy
    cfg_t1 = load_config("/home/zbf/Desktop/codecode/configs/ablations/row5_asymstream_tier1.yaml")
    assert cfg_t1.gcr.use_pose_anchored_gcr is False
    assert cfg_t1.sim3.inverse_depth_weighting is False

    cfg_5g = load_config("/home/zbf/Desktop/codecode/configs/ablations/row5g_asymstream_pose_gcr.yaml")
    assert cfg_5g.gcr.enabled is True
    assert cfg_5g.gcr.use_pose_anchored_gcr is True
    assert cfg_5g.gcr.dense_uniform_keyframes is True
    assert cfg_5g.gcr.max_keyframes == 60
    assert cfg_5g.sim3.lambda_scale_prior == 0.0
    assert cfg_5g.sim3.inverse_depth_weighting is True
    assert cfg_5g.sim3.pose_consistency_weight > 0.0
    assert cfg_5g.sim3.blend_overlap_poses is True
    assert cfg_5g.sim3.align_overlap_only is True

    cfg_6d = load_config("/home/zbf/Desktop/codecode/configs/ablations/row6d_asymstream_gcr_ssm.yaml")
    assert cfg_6d.gcr.use_pose_anchored_gcr is True
    assert cfg_6d.ssm_refiner.enabled is True
    assert cfg_6d.ssm_refiner.use_gated_deltanet is False

    # Dense uniform GCR keyframe selection covers [0, committed_end - 1] evenly up to max_k
    pipe = AsymStreamPi4Pipeline(FrozenPi4Adapter(nn.Identity(), cfg_5g.asym_kv), cfg_5g)
    sel = pipe._select_gcr_keyframes({0: 0, 1: 44}, max_k=60, committed_end=450)
    assert len(sel) == 60
    assert sel[0] == 0 and sel[-1] == 449
    assert sel == sorted(set(sel))

    # Quality-aware bin selection avoids heavily dynamic frames and preserves static anchors
    t_end = 100
    dyn_q = np.zeros((t_end, 4, 4), dtype=np.float32)
    conf_q = np.ones((t_end, 4, 4), dtype=np.float32)
    # Mark even frames heavily dynamic so interior bins prefer odd clean static frames
    dyn_q[2:98:2] = 0.95
    pipe.anchor_mgr.static_anchors = [0, 30, 70]
    sel_q = pipe._select_gcr_keyframes(
        {0: 0, 1: 44}, max_k=12, committed_end=t_end, global_dyn=dyn_q, global_conf=conf_q
    )
    assert len(sel_q) <= 12
    assert 0 in sel_q and 99 in sel_q and 30 in sel_q and 70 in sel_q
    non_must = [f for f in sel_q if f not in {0, 30, 70, 99}]
    assert all(f % 2 == 1 for f in non_must)

    # Geometric acceptance check: accepts clean scaled geometry, rejects corrupted geometry
    rng = np.random.default_rng(7)
    cur_loc = rng.uniform(-1.0, 1.0, size=(16, 16, 3)).astype(np.float32)
    cur_loc[..., 2] = rng.uniform(1.5, 4.0, size=(16, 16)).astype(np.float32)
    tgt_clean = cur_loc * 1.25
    tgt_bad = cur_loc.copy()
    tgt_bad[..., 0] += 3.5  # severely corrupted lateral geometry
    dm = np.zeros((16, 16), dtype=np.float32)
    cm = np.ones((16, 16), dtype=np.float32)
    s_ok, sr_ok, res_ok = AsymStreamPi4Pipeline._verify_pose_gcr_keyframe(tgt_clean, cur_loc, dm, cm, cm)
    s_bad, _, res_bad = AsymStreamPi4Pipeline._verify_pose_gcr_keyframe(tgt_bad, cur_loc, dm, cm, cm)
    assert s_ok is not None and abs(s_ok - 1.25) < 1e-4 and sr_ok == 1.0 and res_ok < 1e-4
    assert s_bad is not None and res_bad > 0.50


def test_gcr_cross_frame_verifier_rejects_5deg_yaw_with_clean_local_pts():
    h, w = 64, 64
    fx, fy, cx, cy = 64.0, 64.0, (w - 1) * 0.5, (h - 1) * 0.5
    ys, xs = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    rays = np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs)], axis=-1)

    # Render exact camera-frame pointmaps of a strongly sloped static plane n^T P_w = d
    plane_n = np.array([-1.4, 0.3, 1.0], dtype=np.float64)
    plane_d = 4.0

    def render_plane(pose_c2w: np.ndarray) -> np.ndarray:
        r_mat = pose_c2w[:3, :3]
        t_vec = pose_c2w[:3, 3]
        world_dirs = np.einsum("ij,hwj->hwi", r_mat, rays)
        denom = np.einsum("i,hwi->hw", plane_n, world_dirs)
        s = (plane_d - float(np.dot(plane_n, t_vec))) / np.maximum(denom, 1e-6)
        return (rays * s[..., None]).astype(np.float32)

    pose_a = np.eye(4, dtype=np.float64)
    pose_b_true = np.eye(4, dtype=np.float64)
    pose_b_true[:3, 3] = np.array([0.20, 0.0, 0.0])

    # 5 deg yaw bias on pose_b while keeping local_b clean and unchanged
    theta = np.deg2rad(5.0)
    r_yaw = np.array(
        [[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]],
        dtype=np.float64,
    )
    pose_b_yaw5 = pose_b_true.copy()
    pose_b_yaw5[:3, :3] = r_yaw

    local_a = render_plane(pose_a)
    local_b = render_plane(pose_b_true)
    dyn = np.zeros((h, w), dtype=np.float32)
    conf = np.ones((h, w), dtype=np.float32)

    # Single-frame local verifier cannot see a global yaw error when local_b is clean
    s_loc, _, res_loc = AsymStreamPi4Pipeline._verify_pose_gcr_keyframe(local_b, local_b, dyn, conf, conf)
    assert s_loc is not None and res_loc < 1e-6

    # Synthetic L2-normalized world-anchored DINOv3 patch sampler
    def make_world_dino_sampler(pose_c2w: np.ndarray, local_pts: np.ndarray):
        def _sample(xy: np.ndarray) -> torch.Tensor:
            ux = np.clip(np.round(xy[:, 0]).astype(np.int64), 0, w - 1)
            vy = np.clip(np.round(xy[:, 1]).astype(np.int64), 0, h - 1)
            p_cam = local_pts[vy, ux].astype(np.float64)
            p_w = (p_cam @ pose_c2w[:3, :3].T) + pose_c2w[:3, 3]
            ang_x = p_w[:, 0] * 4.5
            ang_y = p_w[:, 1] * 4.5
            feat = np.stack(
                [np.sin(ang_x), np.cos(ang_x), np.sin(ang_y), np.cos(ang_y)], axis=-1
            ).astype(np.float32)
            feat /= np.maximum(np.linalg.norm(feat, axis=-1, keepdims=True), 1e-6)
            return torch.from_numpy(feat)

        return _sample

    intr_est = AsymStreamPi4Pipeline._estimate_pinhole_from_local_pts(local_b)
    assert abs(intr_est[0] - fx) < 1e-2 and abs(intr_est[1] - fy) < 1e-2

    dino_a = make_world_dino_sampler(pose_a, local_a)
    dino_b = make_world_dino_sampler(pose_b_true, local_b)
    z_ok, cos_ok, n_ok = AsymStreamPi4Pipeline._verify_cross_frame_static_pair(
        pose_a, pose_b_true, local_a, local_b, dyn, dyn, conf, conf, intr_est,
        dino_sampler_a=dino_a, dino_sampler_b=dino_b,
    )
    z_bad, cos_bad, n_bad = AsymStreamPi4Pipeline._verify_cross_frame_static_pair(
        pose_a, pose_b_yaw5, local_a, local_b, dyn, dyn, conf, conf, intr_est,
        dino_sampler_a=dino_a, dino_sampler_b=dino_b,
    )
    assert n_ok >= 32 and z_ok < 0.02 and cos_ok is not None and cos_ok > 0.97
    assert n_bad >= 16 and z_bad > 0.12 and cos_bad is not None and cos_bad < 0.70
    assert (z_bad > max(0.20, z_ok * 1.35 + 0.04)) or (cos_bad < cos_ok - 0.08 and cos_bad < 0.72)
