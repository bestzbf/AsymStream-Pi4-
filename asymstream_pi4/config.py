"""Typed configuration dataclasses and YAML loader for AsymStream-Pi4."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, get_type_hints

import yaml


@dataclass
class WindowConfig:
    """Configuration for the temporal hybrid window scheduler."""

    w_max: int = 64
    k_static: int = 4
    k_dynamic: int = 6
    overlap: int = 8
    chunk_new: int = 40
    max_size: int = 512
    stride_max_frames: int = 120
    tau_static_frame: float = 0.35
    min_anchor_pose_gap: float = 0.15
    anchor_coverage_threshold: float = 0.40
    max_anchor_gap_frames: int = 80
    anchor_min_planarity: float = 0.015
    anchor_min_depth_span: float = 0.08
    anchor_novelty_threshold: float = 0.12
    single_chunk_if_fits: bool = True
    covis_gated_static_anchors: bool = False
    anchor_inject_cos_thresh: float = 0.65
    anchor_inject_min_cov: float = 0.15


@dataclass
class AsymKVConfig:
    """Configuration for Dual-Branch Asymmetric KV/Token Routing."""

    enabled: bool = False
    geo_keep_ratio: float = 1.0
    geo_gamma: float = 2.0
    geo_sigma: float = 1.0
    geo_conf_floor: float = 0.05
    geo_spatial_alpha: float = 0.30
    geo_saliency_weight: float = 0.55
    geo_per_head_selection: bool = True
    geo_soft_bias_enabled: bool = True
    geo_dyn_bias_lambda: float = 1.5
    geo_soft_bias_zero_mean: bool = True
    geo_soft_bias_start_loop: int = 2
    geo_soft_bias_end_loop: int = 9
    enable_zeroshot_qk_prior: bool = False
    use_static_camera_pooling: bool = False
    cam_pool_gamma: float = 2.0
    ttt_gate_temperature: float = 4.0
    mot_keep_ratio: float = 0.45
    mot_dyn_threshold: float = 0.25
    query_patch_radius: int = 1
    max_query_bank_tokens: int = 1024
    inject_query_bank: bool = True
    cache_dino_tokens: bool = True
    cache_tracker_features: bool = True
    tracker_window_on_gpu: bool = False
    tracker_window_views: bool = False
    sparse_origin_readout: bool = False
    cache_motion_mask: bool = True
    inject_static_trajectory_bank: bool = False
    static_bank_tokens_per_frame: int = 16
    static_bank_max_tokens: int = 512
    static_bank_start_loop: int = 8
    static_bank_end_loop: int = 13
    static_bank_logit_bias: float = -0.5
    static_bank_include_registers: bool = False
    enable_fastvggt_token_merge: bool = False
    fastvggt_merge_ratio: float = 0.40
    fastvggt_start_loop: int = 3
    fastvggt_end_loop: int = 12
    fastvggt_salient_keep_ratio: float = 0.35
    enable_high_dyn_twopass: bool = False
    high_dyn_twopass_thresh: float = 0.20
    point_head_batch_size: int = 1


@dataclass
class Sim3Config:
    """Configuration for Dynamic-Masked Dual-Anchor Sim(3) stitching."""

    mode: str = "masked_dual_anchor"  # "naive_full_pixel" | "masked_dual_anchor"
    tau_motion: float = 0.35
    huber_delta: float = 0.05
    irls_iters: int = 5
    min_static_ratio: float = 0.12
    lambda_scale_prior: float = 0.25
    use_global_static_anchors: bool = True
    blend_overlap: bool = True
    anchor_max_inlier_residual: float = 0.15
    enable_pose_graph_opt: bool = False
    loop_min_chunk_gap: int = 2
    loop_proto_cos_thresh: float = 0.80
    loop_max_median_residual: float = 0.06
    loop_max_scale_log_diff: float = 0.08
    loop_edge_weight: float = 0.25
    pose_graph_max_iters: int = 15
    enable_salad_scale_anchor: bool = False
    salad_scale_weight: float = 0.50
    salad_min_static_ratio: float = 0.20
    enable_triplet_loop_check: bool = False
    inverse_depth_weighting: bool = False
    scale_normalized_inv_depth: bool = False
    pose_consistency_weight: float = 0.0
    blend_overlap_poses: bool = False
    align_overlap_only: bool = False
    enable_loop_subwindow_pgo: bool = False
    loop_subwindow_half_frames: int = 16
    loop_subwindow_min_chunk_gap: int = 6
    loop_subwindow_cos_thresh: float = 0.78
    loop_subwindow_max_residual: float = 0.15
    loop_subwindow_max_scale_log_diff: float = 0.45
    loop_subwindow_edge_weight: float = 0.80
    loop_max_candidates_per_chunk: int = 1
    loop_max_total_edges: int = 24
    loop_subwindow_cooldown_chunks: int = 3
    loop_use_relative_residual: bool = False
    loop_subwindow_max_rel_residual: float = 0.10
    loop_subwindow_min_cross_covis: int = 32
    loop_subwindow_max_cross_z_err: float = 0.22
    loop_max_shift_path_ratio: float = 0.45
    loop_spatial_radius_ratio: float = 0.0
    loop_max_odom_heading_deg: float = 0.0
    loop_max_corr_rot_deg: float = 0.0
    loop_use_max_proto_sim: bool = False
    enable_pcm_loop_filter: bool = False
    pcm_min_clique_size: int = 2
    pcm_scale_invariant_arc: bool = False
    pcm_max_rot_deg: float = 12.0
    pcm_rot_drift_per_100m: float = 0.0
    pcm_max_scale_log: float = 0.15
    pcm_scale_drift_per_100m: float = 0.0
    pcm_max_trans_ratio: float = 0.15
    pcm_max_trans_floor: float = 2.5
    pcm_trans_floor_steps: float = 0.25
    loop_require_regime2: bool = False
    loop_skip_when_gcr_applied: bool = False
    enable_online_incremental_pgo: bool = False
    online_pgo_min_new_loops: int = 6
    online_pgo_min_chunk_gap: int = 20
    pose_graph_huber_delta: float = 0.05
    pose_graph_normalize_trans: bool = False
    # Track 1: Fine-grained visual-geometric patch verification + Cascaded Span-Weighted PCM + GNC-TLS
    loop_enable_patch_reproj_verify: bool = False
    loop_patch_reproj_min_cos: float = 0.42
    loop_patch_reproj_min_cos_p75: float = 0.0
    loop_patch_reproj_min_inlier_frac: float = 0.25
    loop_patch_min_lowe_margin: float = 0.03
    loop_patch_min_lowe_p75: float = 0.0
    loop_patch_min_spatial_spread: float = 0.15
    loop_use_spatial_pyramid_retrieval: bool = False
    loop_stratified_candidate_selection: bool = False
    loop_adaptive_rot_base_deg: float = 25.0
    loop_adaptive_rot_per_10chunks: float = 2.5
    loop_adaptive_rot_cap_deg: float = 85.0
    loop_adaptive_scale_per_10chunks: float = 0.0
    loop_adaptive_scale_cap: float = 1.80
    loop_wide_heading_deg: float = 140.0
    loop_wide_heading_min_patch_cos: float = 0.52
    pcm_span_weighted: bool = False
    pcm_span_weight_beta: float = 0.75
    enable_cascaded_pcm_pgo: bool = False
    pose_graph_robust_kernel: str = "huber"  # "huber" | "gnc_tls"
    pose_graph_gnc_cbar: float = 0.12
    pose_graph_gnc_stages: int = 8
    pgo_seq_distortion_guard: bool = False
    pgo_max_seq_rot_deg: float = 6.0
    pgo_max_seq_log_scale: float = 0.12
    # Track 2: Frozen-Pi4-preserving Sim(3)-invariant NeuralLoopFactorNet
    neural_factor_enabled: bool = False
    neural_factor_checkpoint: Optional[str] = None
    neural_factor_soft_fusion: bool = False
    neural_factor_quality_alpha: float = 0.50
    neural_factor_prob_thresh: float = 0.55
    neural_factor_use_odom_cov: bool = True
    neural_factor_use_loop_cov: bool = True
    neural_factor_weight_clamp: float = 1.2
    neural_factor_odom_clamp: float = 0.25


@dataclass
class TrackerConfig:
    """Configuration for multi-anchor tracking & refresh anchors."""

    use_refresh_anchor: bool = True
    tau_vis: float = 0.55
    tau_conf: float = 0.45
    tau_cos_low: float = 0.50
    tau_cos_high: float = 1.01
    max_queries_per_chunk: int = 8
    naive_requery_mode: bool = False
    enable_multi_template_memory: bool = False
    template_bank_size: int = 6
    template_min_novelty_cos: float = 0.92
    enable_zbuf_candidate_rerank: bool = False
    zbuf_rerank_tau: float = 0.15
    use_target_surface_anchor: bool = False
    po_static_visibility: bool = False
    stabilize_shared_focal: bool = False


@dataclass
class SSMRefinerConfig:
    """Configuration for Tier 2 Cross-Chunk Dual-State SSM + Z-Buffer Refiner."""

    enabled: bool = False
    checkpoint: Optional[str] = None
    hidden_dim: int = 128
    num_layers: int = 3
    state_dim: int = 32
    dropout: float = 0.1
    use_mamba_if_available: bool = True
    use_spatial_n2n: bool = True
    n2n_k_neighbors: int = 8
    num_virtual_tracks: int = 16
    causal: bool = True
    zbuffer_tau: float = 0.05
    lr: float = 3e-4
    weight_decay: float = 1e-4
    epochs: int = 20
    batch_size: int = 16
    seam_window: int = 3
    loss_w_3d: float = 1.0
    loss_w_2d: float = 0.2
    loss_w_vis: float = 0.5
    loss_w_seam: float = 0.25
    loss_w_zbuf: float = 0.15
    lambda_selfsup: float = 0.25
    use_gated_deltanet: bool = False
    deltanet_num_heads: int = 4
    deltanet_head_dim: int = 16
    enable_ego_allo_decoupling: bool = False
    use_propagated_zbuf: bool = False
    # Phase 3 (Tier-2 v2): strictly dimensionless scale-invariant bidirectional 4D refiner
    scale_invariant_v2: bool = False
    bidirectional: bool = False
    stream_overlap: int = 64
    vis_res_max: float = 3.0
    vis_res_temp: float = 1.0
    vis_prior_bias: float = 0.0
    delta_res_max: float = 0.25
    zbuf_rel_tau: float = 0.04
    reapp_loss_weight: float = 2.5


@dataclass
class EvalConfig:
    """Evaluation settings and alignment protocols."""

    pose_alignment: str = "sim3_full_seq"
    depth_alignment: str = "scale_only_seq"
    tapvid_alignment: str = "median"  # median | mean | per_trajectory | local_neighborhood | unaligned
    tapvid_coord_frame: str = "camera"  # world | camera
    tapvid_query_mode: str = "query_first"  # query_first | strided
    min_long_occlusion_frames: int = 64
    survival_px_threshold: float = 50.0


@dataclass
class GCRConfig:
    """LingBot-Map 2.0-inspired training-free Periodic Bidirectional Geometric Context Reconsolidation."""

    enabled: bool = False
    interval_chunks: int = 6
    min_chunks_to_trigger: int = 3
    min_gap_chunks: int = 2
    max_keyframes: int = 24
    loop_cos_thresh: float = 0.82
    final_pass: bool = True
    max_residual: float = 0.25
    max_scale_log_diff: float = 0.35
    update_tracks_3d: bool = True
    use_surprise_trigger: bool = False
    surprise_momentum: float = 0.60
    surprise_thresh: float = 0.22
    use_pose_anchored_gcr: bool = False
    dense_uniform_keyframes: bool = False
    multi_keyframe_gauge: bool = False
    use_motion_kcenter_keyframes: bool = False
    max_submap_span_frames: int = 0
    reject_low_covis_pairs: bool = False
    pair_covis_cos_thresh: float = 0.72
    lazy_local_point_scaling: bool = False
    require_global_covis: bool = False
    require_3d_covis_only: bool = False
    global_covis_cos_thresh: float = 0.72
    global_covis_min_3d_pts: int = 24
    max_endpoint_dist_depth_ratio: float = 0.0
    max_submap_diag_depth_ratio: float = 0.0
    min_chain_covis_ratio: float = 0.0
    verify_local_rpe_guard: bool = False
    enable_hierarchical_basins: bool = False
    basin_min_chunks: int = 3
    basin_max_chunks: int = 8
    basin_overlap_frames: int = 12
    basin_collar_max_rel_residual: float = 0.08
    basin_collar_max_rot_deg: float = 2.0
    basin_max_med_rot_jump_deg: float = 4.0
    basin_max_med_step_log_err: float = 0.10
    basin_preserve_arc_scale: bool = True
    basin_intra_edge_weight: float = 2.0
    basin_exit_confirm_chunks: int = 2


@dataclass
class LatentAdapterConfig:
    """Route B / Phase 2: Trainable O(1)-VRAM Basin-Conditioned Latent Recurrent Cross-Chunk Adapter."""

    enabled: bool = False
    checkpoint: Optional[str] = None
    num_slots: int = 64
    mem_dim: int = 256
    num_heads: int = 8
    start_loop: int = 12
    end_loop: int = 15
    dropout: float = 0.0
    update_static_gamma: float = 2.0
    residual_scale_max: float = 0.5
    spatial_grid_pool: int = 1  # 1 = global patch mean; 2 = 2x2 static-weighted spatial quadrants + register
    skip_first_chunk: bool = False  # True in v2: chunk 0 (and post-reset chunk 0) is untouched frozen Pi4
    reset_on_basin_close: bool = False  # True in v2: reset/decay latent state on Level-1 basin boundary exit
    basin_reset_blend: float = 1.0  # 1.0 = full clean reset to init_state; <1.0 = convex blend toward init_state


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    name: str = "row5_asymstream_tier1"
    method: str = "asymstream"  # full_joint | stride_subsample | naive_chunk | asymstream
    weights_path: str = "/home/zbf/Desktop/codecode/checkpoints/pi4/model.safetensors"
    device: str = "cuda"
    stride: int = 1
    max_frames: Optional[int] = None
    seed: int = 42
    output_dir: str = "/home/zbf/Desktop/codecode/outputs"
    window: WindowConfig = field(default_factory=WindowConfig)
    asym_kv: AsymKVConfig = field(default_factory=AsymKVConfig)
    sim3: Sim3Config = field(default_factory=Sim3Config)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    ssm_refiner: SSMRefinerConfig = field(default_factory=SSMRefinerConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    gcr: GCRConfig = field(default_factory=GCRConfig)
    latent_adapter: LatentAdapterConfig = field(default_factory=LatentAdapterConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _merge_dicts(merged[k], v)
        else:
            merged[k] = v
    return merged


def _dict_to_dataclass(cls: Any, data: Dict[str, Any]) -> Any:
    if not is_dataclass(cls):
        return data
    type_hints = get_type_hints(cls)
    valid_fields = {f.name: type_hints.get(f.name, f.type) for f in fields(cls)}
    kwargs: Dict[str, Any] = {}
    for name, f_type in valid_fields.items():
        if name not in data:
            continue
        val = data[name]
        if isinstance(val, dict) and is_dataclass(f_type):
            kwargs[name] = _dict_to_dataclass(f_type, val)
        else:
            kwargs[name] = val
    return cls(**kwargs)


def _load_yaml_recursive(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    base_rel = raw.pop("base", None)
    if base_rel is None:
        return raw
    base_path = Path(base_rel)
    if not base_path.is_absolute():
        base_path = (path.parent / base_path).resolve()
    base_dict = _load_yaml_recursive(base_path)
    return _merge_dicts(base_dict, raw)


def _apply_dotted_overrides(cfg_dict: Dict[str, Any], overrides: List[str]) -> Dict[str, Any]:
    out = dict(cfg_dict)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        key_path, raw_val = item.split("=", 1)
        parsed_val = yaml.safe_load(raw_val)
        cur = out
        parts = key_path.split(".")
        for part in parts[:-1]:
            if part not in cur or not isinstance(cur[part], dict):
                cur[part] = {}
            cur = cur[part]
        cur[parts[-1]] = parsed_val
    return out


_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEV_REPO_PREFIX = "/home/zbf/Desktop/codecode"


def _resolve_portable_path(
    raw_path: Optional[str],
    repo_root: Optional[Path] = None,
    dev_prefix: str = _DEV_REPO_PREFIX,
) -> Optional[str]:
    """Resolve relative or hardcoded dev-machine paths cleanly across servers."""
    if raw_path is None or not str(raw_path).strip():
        return raw_path
    root = (repo_root or _REPO_ROOT).resolve()
    s = str(raw_path)
    prefix = dev_prefix.rstrip("/")
    if s == prefix:
        return s if Path(prefix).exists() else str(root)
    if s.startswith(prefix + "/"):
        if not Path(prefix).exists():
            return str((root / s[len(prefix) + 1 :]).resolve())
        return s
    p = Path(s)
    if not p.is_absolute():
        return str((root / p).resolve())
    return s


def load_config(path: str | Path, overrides: Optional[List[str]] = None) -> ExperimentConfig:
    """Load ExperimentConfig from YAML with optional `base` inheritance and CLI overrides."""
    raw = _load_yaml_recursive(Path(path).resolve())
    if overrides:
        raw = _apply_dotted_overrides(raw, overrides)
    cfg = _dict_to_dataclass(ExperimentConfig, raw)
    cfg.weights_path = _resolve_portable_path(cfg.weights_path) or cfg.weights_path
    cfg.output_dir = _resolve_portable_path(cfg.output_dir) or cfg.output_dir
    cfg.ssm_refiner.checkpoint = _resolve_portable_path(cfg.ssm_refiner.checkpoint)
    cfg.latent_adapter.checkpoint = _resolve_portable_path(cfg.latent_adapter.checkpoint)
    cfg.sim3.neural_factor_checkpoint = _resolve_portable_path(cfg.sim3.neural_factor_checkpoint)
    return cfg
