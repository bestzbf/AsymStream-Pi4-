"""RGB-only adapters for the project benchmark's pose, depth and track contracts."""

from functools import partial
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from asymstream_pi4.evaluation import world_to_camera_tracks


def stack_c2w(w2c):
    shape = (*w2c.shape[:-2], 4, 4)
    homog = torch.eye(4, device=w2c.device, dtype=torch.float32).expand(shape).clone()
    homog[..., :3, :4] = w2c.float()
    return torch.linalg.inv(homog)


def pose_depth(poses, depth, hw):
    depth = depth.reshape(len(poses), *depth.shape[-2:]).float()
    if depth.shape[-2:] != hw:
        depth = F.interpolate(depth[:, None], size=hw, mode="bilinear", align_corners=False)[:, 0]
    return dict(camera_poses=poses.float().cpu().numpy(), depths=depth.cpu().numpy())


def project_camera_tracks(tracks, intrinsics):
    """Project [N,T,3] camera tracks onto the prepared input image grid."""
    homogeneous = np.einsum("tij,ntj->nti", intrinsics, tracks)
    z = homogeneous[..., 2:3]
    xy = np.full(tracks.shape[:-1] + (2,), np.nan, dtype=np.float32)
    valid = np.isfinite(homogeneous).all(axis=-1, keepdims=True) & (z > 0)
    np.divide(homogeneous[..., :2], z, out=xy, where=valid)
    return xy


def pi4_joint(root, _):
    sys.path[:0] = [str(root / "sources/pi4"), str(root / "sources/flex_gemm")]
    from pi4 import Pi4

    model = Pi4.from_pretrained(root / "weights/pi4/model.safetensors").cuda().eval()

    def infer(rgb, query_xy, query_t):
        if query_xy is not None:
            raise ValueError("Select the Pi4 pose and depth adapter on a geometry dataset")
        out = model(rgb[None].cuda())
        return pose_depth(out["camera_poses"][0], out["local_points"][0, ..., 2], rgb.shape[-2:])

    return infer, "Official Pi4 joint inference"


def omega_tracker(which):
    def build(root, library):
        if library is None:
            raise ValueError("These tracker adapters require --mvmc-root")
        bench = library.resolve() / "snapshot/data6/benchmarks"
        sys.path[:0] = [str(bench / "code/released_baselines_v2_20261027"),
                       str(library / "runtime/tracker-py310")]
        from multicamera4rc.benchmarks.tapvid_mv import ReleasedPixelInputs
        from multicamera4rc.benchmarks.tracker_baselines import (
            CoTracker3GeometryBaseline, TAPIP3DGeometryBaseline, VGGTCommonReconstructor,
        )

        tracker_class = {"tapip3d": TAPIP3DGeometryBaseline, "cotracker3": CoTracker3GeometryBaseline}[which]
        # The TAPIP3D repository has a top-level training namespace. Load it
        # before the similarly named VGGT-Omega training package can resolve.
        tracker = tracker_class(bench, device="cuda")
        geometry = VGGTCommonReconstructor(bench, device="cuda", variant="VGGT-Omega-1B-512")

        def infer(rgb, query_xy, query_t):
            if query_xy is None:
                raise ValueError("Sparse tracking requires pixel queries")
            q = np.column_stack((query_xy, query_t, np.zeros(len(query_t), np.float32))).astype(np.float32)
            src = ReleasedPixelInputs(rgb.mul(255).round().to(torch.uint8)[None], torch.from_numpy(q), (0,))
            geo = geometry.predict(src)
            out = tracker.predict(src, geo)
            world = np.asarray(out.tracks_world).transpose(1, 0, 2)
            camera = world_to_camera_tracks(world, out.predicted_c2w[0]).astype(np.float32)
            visibility = np.asarray(out.metadata["query_view_visibility"], dtype=bool).T
            return dict(
                tracks_2d=project_camera_tracks(camera, geo.K[0]),
                tracks_3d=camera,
                visibility=visibility,
                camera_poses=np.asarray(out.predicted_c2w[0], dtype=np.float32),
                tracks_coord_frame="camera",
            )

        return infer, f"VGGT-Omega-1B-512 full-clip predicted geometry + {which} native tracking"

    return build


def patch14_rgb(rgb):
    hw = tuple(round(size / 14) * 14 for size in rgb.shape[-2:])
    return F.interpolate(rgb.cuda(), size=hw, mode="bilinear", align_corners=False)


def record_cache_eviction(evict, counts, key, value, budget, anchor_tokens):
    pruned = evict(key, value, budget, anchor_tokens)
    counts["cache_eviction_calls"] += 1
    counts["cache_tokens_removed"] += key.shape[-2] - pruned[0].shape[-2]
    return pruned


def streaming_vggt(which):
    def build(root, _):
        sys.path.insert(0, str(root / "sources" / which / "src"))
        from streamvggt.models.streamvggt import StreamVGGT
        from streamvggt.utils.pose_enc import pose_encoding_to_extri_intri

        kw = {"total_budget": 1_200_000} if which == "infinitevggt" else {}
        model = StreamVGGT(**kw)
        state = torch.load(root / "weights/streamvggt/checkpoints.pth", map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state, strict=True)
        del state
        model.cuda().eval()
        cache_counts = {}
        if which == "infinitevggt":
            for block in model.aggregator.global_blocks:
                attn = block.attn
                attn.eviction = partial(record_cache_eviction, attn.eviction, cache_counts)

        def infer(rgb, query_xy, query_t):
            if which == "infinitevggt":
                cache_counts.update(cache_eviction_calls=0, cache_tokens_removed=0)
                model.aggregator.last_scores.zero_()
                for block in model.aggregator.global_blocks:
                    block.attn._reset_cache_state()
            images = patch14_rgb(rgb)
            frames = [{"img": frame.unsqueeze(0)} for frame in images]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.inference(frames)
            enc = torch.stack([x["camera_pose"].float() for x in out.ress], dim=1)
            extrinsics, _ = pose_encoding_to_extri_intri(enc, images.shape[-2:])
            depth = torch.cat([x["depth"].float() for x in out.ress], dim=0)[..., 0]
            return pose_depth(stack_c2w(extrinsics)[0], depth, rgb.shape[-2:]) | cache_counts

        return infer, f"{which} official causal inference; same StreamVGGT release weights"

    return build


def build_tier1_pipeline(root, config=None, *, pi4_source=None, tracker_window_on_gpu=False):
    pi4_source = pi4_source or root / "sources/pi4"
    sys.path[:0] = [str(pi4_source), str(root / "sources/flex_gemm")]
    from asymstream_pi4.config import load_config
    from run_eval import build_pipeline

    if config is None:
        repo = Path(__file__).resolve().parents[1]
        config = load_config(repo / "configs/ablations/row5_asymstream_tier1.yaml")
    config.weights_path = str(root / "weights/pi4/model.safetensors")
    config.asym_kv.tracker_window_on_gpu = tracker_window_on_gpu
    return build_pipeline(config)


def asymstream_from_config(config_rel: str, note: str):
    def build(root, _, *, config=None, pi4_source=None, tracker_window_on_gpu=False):
        from asymstream_pi4.config import load_config

        cfg = config
        if cfg is None:
            repo = Path(__file__).resolve().parents[1]
            cfg = load_config(repo / config_rel)
        pipe = build_tier1_pipeline(
            root, cfg, pi4_source=pi4_source, tracker_window_on_gpu=tracker_window_on_gpu
        )

        def infer(rgb, query_xy, query_t):
            out = pipe.run(rgb, query_points_2d=query_xy, query_frames=query_t)
            if out.oom_triggered:
                raise torch.OutOfMemoryError("AsymStream-Pi4 reported an OOM")
            if query_xy is None:
                return dict(camera_poses=out.camera_poses, depths=out.depths)
            camera = world_to_camera_tracks(out.tracks_3d, out.camera_poses).astype(np.float32)
            return dict(
                tracks_3d=camera,
                visibility=np.asarray(out.visibility) >= 0.5,
                tracks_coord_frame="camera",
            )

        return infer, note

    return build


def asymstream_tier1(root, _, *, config=None, pi4_source=None, tracker_window_on_gpu=False):
    return asymstream_from_config(
        "configs/ablations/row5_asymstream_tier1.yaml",
        "AsymStream-Pi4 row5 Tier-1; frozen Pi4 weights",
    )(root, _, config=config, pi4_source=pi4_source, tracker_window_on_gpu=tracker_window_on_gpu)


def cut3r(root, _):
    import argparse
    from collections import defaultdict
    from typing import Any
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.dictconfig import DictConfig
    from omegaconf.nodes import AnyNode
    sys.path[:0] = [str(root / "sources/cut3r"), str(root / "sources/cut3r/src"), str(root / "runtime/cut3r")]
    from dust3r.inference import inference_recurrent
    from dust3r.model import ARCroco3DStereo
    from dust3r.utils.camera import pose_encoding_to_camera

    with torch.serialization.safe_globals([argparse.Namespace, dict, Any, defaultdict,
                                          ContainerMetadata, Metadata, DictConfig, AnyNode]):
        model = ARCroco3DStereo.from_pretrained(str(root / "weights/cut3r/cut3r_512_dpt_4_64.pth")).cuda().eval()

    def infer(rgb, query_xy, query_t):
        height, width = rgb.shape[-2:]
        views = []
        for i, frame in enumerate(rgb):
            views.append({
                "img": frame.unsqueeze(0) * 2 - 1,
                "ray_map": torch.full((1, 6, height, width), float("nan")),
                "true_shape": torch.tensor([[height, width]], dtype=torch.int32),
                "idx": i, "instance": str(i), "camera_pose": torch.eye(4)[None],
                "img_mask": torch.tensor([True]), "ray_mask": torch.tensor([False]),
                "update": torch.tensor([True]), "reset": torch.tensor([False])
            })
        out, _ = inference_recurrent(views, model, "cuda", verbose=False)
        depth = torch.cat([row["pts3d_in_self_view"][..., 2] for row in out["pred"]])
        poses = torch.cat([pose_encoding_to_camera(row["camera_pose"].float()) for row in out["pred"]])
        return pose_depth(poses, depth, (height, width))

    return infer, "CUT3R 512 DPT; one recurrent RGB pass"


def page4d(root, _):
    import argparse
    sys.path.insert(0, str(root / "sources/page4d/model"))
    from page.models.vggt import VGGT
    from page.utils.pose_enc import pose_encoding_to_extri_intri

    model = VGGT(mask_hold_start=0, mask_hold_end=0)
    weight = root / "weights/page4d/checkpoint_nomask.pt"
    with torch.serialization.safe_globals([argparse.Namespace]):
        ckpt = torch.load(weight, map_location="cpu", weights_only=True, mmap=True)
    keys = model.load_state_dict(ckpt["model"], strict=False)
    if any(not k.startswith(("aggregator.mask", "track_head.")) for k in keys.missing_keys):
        raise ValueError(f"PAGE-4D required model weights missing: {keys.missing_keys}")
    del ckpt
    model.cuda().eval()

    def infer(rgb, query_xy, query_t):
        images = patch14_rgb(rgb)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(images)
        extrinsics, _ = pose_encoding_to_extri_intri(out["pose_enc"].float(), images.shape[-2:])
        return pose_depth(stack_c2w(extrinsics)[0], out["depth"][0, ..., 0], rgb.shape[-2:])

    return infer, "PAGE-4D author-recommended no-inference-mask checkpoint"


def spatialtracker(root, library):
    import json
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if library is None:
        raise ValueError("SpatialTrackerV2 requires --mvmc-root")
    bench = library.resolve() / "snapshot/data6/benchmarks"
    harness = str(bench / "code/released_baselines_v2_20261027")
    sys.path[:0] = [harness, str(library / "runtime/tracker-py310")]
    from multicamera4rc.benchmarks.tapvid_mv import ReleasedPixelInputs
    from multicamera4rc.benchmarks.tracker_baselines import VGGTCommonReconstructor

    geom_model = VGGTCommonReconstructor(bench, device="cuda", variant="VGGT-Omega-1B-512")
    for name in tuple(sys.modules):
        if name == "models" or name.startswith("models."):
            del sys.modules[name]
    sys.path.remove(harness)
    sys.path[:0] = [str(root / "sources/spatialtracker-v2-offline"),
                   str(root / "runtime/spatial"), str(root / "runtime/spatial-v2-extras"), str(root / "runtime/spatial-py")]
    from models.SpaTrackV2.models.predictor import Predictor
    from safetensors.torch import load_file

    weights = root / "weights/spatialtracker-v2-offline"
    tracker = Predictor(**json.loads((weights / "config.json").read_bytes()))
    tracker.load_state_dict(load_file(weights / "model.safetensors"), strict=True)
    tracker.eval().cuda()
    sdpa = torch.backends.cuda.sdp_kernel

    def safe_sdp(enable_flash=True, enable_math=True, enable_mem_efficient=True, enable_cudnn=False):
        return sdpa(enable_flash=enable_flash, enable_math=enable_math,
                    enable_mem_efficient=enable_mem_efficient, enable_cudnn=False)

    torch.backends.cuda.sdp_kernel = safe_sdp

    def infer(rgb, query_xy, query_t):
        video = rgb.mul(255).round().to(torch.uint8)
        frames, _, h, w = video.shape
        q = np.column_stack((query_xy, query_t, np.zeros(len(query_t)))).astype(np.float32)
        src = ReleasedPixelInputs(video[None], torch.from_numpy(q), (0,))
        geo = geom_model.predict(src)
        depth, intr, extr = (torch.from_numpy(x[0].copy()) for x in (geo.depth, geo.K, geo.c2w))
        queries = torch.from_numpy(q[:, [2, 0, 1]].copy())
        grid = torch.stack((2 * (queries[:, 1] + .5) / w - 1, 2 * (queries[:, 2] + .5) / h - 1), -1)
        anchors = F.grid_sample(depth[queries[:, 0].long(), None], grid[:, None, None],
                                mode="bilinear", padding_mode="border", align_corners=False).reshape(-1, 1)
        q4 = torch.cat((queries, anchors), dim=1).numpy()

        def pass_direction(reverse):
            query = q4.copy()
            if reverse:
                query[:, 0] = frames - 1 - query[:, 0]
            inputs = [video.float(), depth, intr, extr]
            if reverse:
                inputs = [x.flip(0) for x in inputs]
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ret = tracker.forward(inputs[0], depth=inputs[1], intrs=inputs[2], extrs=inputs[3],
                                          queries=query[:, :3].copy(), queries_3d=query, fps=1, full_point=False,
                                          iters_track=4, query_no_BA=True, fixed_cam=True, stage=1,
                                          support_frame=frames - 1, replace_ratio=1.0)
            return ret[4][..., :3].float().cpu().numpy(), ret[6][..., 0].float().cpu().numpy()

        camera, vis = pass_direction(False)
        if (query_t > 0).any():
            backwards, backwards_vis = pass_direction(True)
            before = np.arange(frames)[:, None] < query_t[None]
            camera = np.where(before[..., None], backwards[::-1], camera)
            vis = np.where(before, backwards_vis[::-1], vis)
        camera = camera.transpose(1, 0, 2)
        return dict(
            tracks_2d=project_camera_tracks(camera, geo.K[0]),
            tracks_3d=camera,
            visibility=vis.T > .5,
            camera_poses=np.asarray(geo.c2w[0], dtype=np.float32),
            tracks_coord_frame="camera",
        )

    return infer, "VGGT-Omega-1B-512 predicted geometry + SpatialTrackerV2 Offline, bidirectional"


def lingbot_map2(root, _):
    import os

    ninja_bin = root / "runtime/ninja-bin/bin"
    if (ninja_bin / "ninja").is_file():
        os.environ["PATH"] = os.pathsep.join([str(ninja_bin), os.environ["PATH"]])
    sys.path[:0] = [str(root / "sources/lingbot-map-v2"), str(root / "runtime/lingbot")]
    from lingbot_map2 import load_model
    from lingbot_map2.utils.load_fn import uniform_keyframe_ids

    weights = root / "weights/lingbot-map-v2"
    model = load_model(weights / "model_weights.pt", config=weights / "config.json", compile=False)

    def infer(rgb, query_xy, query_t):
        model.height, model.width = map(int, rgb.shape[-2:])
        persistent = set(uniform_keyframe_ids(len(rgb), prefix=model.config.scale_frames))
        depths, poses = [], []
        with model.create_stream(output_device="cpu") as stream:
            for i, frame in enumerate(rgb):
                pred = stream.online(frame, persistent=i in persistent)
                if pred is not None:
                    poses.append(pred["poses_c2w"])
                    depths.append(pred["depth"][..., 0])
        return dict(camera_poses=np.concatenate(poses), depths=np.concatenate(depths))

    return infer, "LingBot-Map 2.0 Base Streaming (causal), Uniform320, eager"


def monst3r(root, _):
    import os

    source = root / "sources/monst3r"
    os.chdir(source)  # Upstream's optical flow and SAM2 weight paths are repo-relative.
    torch.hub.set_dir(str(root / "runtime/monst3r/torch/hub"))
    sys.path[:0] = [str(source), str(source / "third_party/sam2"), str(root / "runtime/monst3r")]
    from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
    from dust3r.image_pairs import make_pairs
    from dust3r.inference import inference
    from dust3r.model import AsymmetricCroCo3DStereo

    model = AsymmetricCroCo3DStereo.from_pretrained(str(root / "weights/monst3r")).cuda().eval()

    def infer(rgb, query_xy, query_t):
        h, w = rgb.shape[-2:]
        views = [{"img": frame.unsqueeze(0) * 2 - 1, "true_shape": np.int32([[h, w]]),
                  "idx": i, "instance": str(i)} for i, frame in enumerate(rgb)]
        pairs = make_pairs(views, scene_graph="swinstride-5-noncyclic", prefilter=None, symmetrize=True)
        output = inference(pairs, model, "cuda", batch_size=4, verbose=False)
        with torch.enable_grad():
            scene = global_aligner(output, device="cuda", mode=GlobalAlignerMode.PointCloudOptimizer,
                                   verbose=False, shared_focal=True, temporal_smoothing_weight=.01,
                                   translation_weight=1.0, flow_loss_weight=.01, flow_loss_start_epoch=.1,
                                   flow_loss_thre=25, use_self_mask=True, num_total_iter=300)
            scene.compute_global_alignment(init="mst", niter=300, schedule="linear", lr=.01)
        return pose_depth(scene.get_im_poses().detach(), torch.stack(scene.get_depthmaps()).detach(), (h, w))

    return infer, "MonST3R with upstream SEA-RAFT/SAM2 and 300-iteration global alignment"


def stable3r_adapter(memory_mode="full", mid_mem=16, sparse_mem=4, anchor_gap=50):
    def build(root, _):
        sys.path[:0] = [str(root / "sources/stable3r")]
        from stable3r.models.inference import MemoryConfig, infer as stable3r_infer
        from stable3r.models.loader import load_stable3r

        weights = root / "weights/stable3r"
        if not weights.exists():
            weights = root / "weights/Stable3R"
        model = load_stable3r(weights, device="cuda", backend="reference")
        mem_cfg = (
            MemoryConfig(mid_mem=int(mid_mem), sparse_mem=int(sparse_mem), anchor_gap_G=int(anchor_gap))
            if memory_mode == "bounded"
            else None
        )

        def infer(rgb, query_xy, query_t):
            if query_xy is not None:
                raise ValueError("Stable3R is a geometry-only adapter (no point tracking head)")
            h, w = map(int, rgb.shape[-2:])
            h14 = max(14, (h // 14) * 14)
            w14 = max(14, (w // 14) * 14)
            frames = rgb
            if (h14, w14) != (h, w):
                frames = F.interpolate(rgb.float(), size=(h14, w14), mode="bilinear", align_corners=False)
            out = stable3r_infer(
                model,
                frames,
                memory_mode=memory_mode,
                memory=mem_cfg,
                return_stacked=True,
                autocast_dtype=torch.bfloat16,
            )
            return pose_depth(out["camera_poses"][0], out["local_points"][0, ..., 2], (h, w))

        desc = (
            f"Stable3R (NeurIPS 2026, Pi3 lookahead) bounded memory mid={mid_mem}, sparse={sparse_mem}, gap={anchor_gap}"
            if memory_mode == "bounded"
            else "Stable3R (NeurIPS 2026, Pi3 lookahead) full-memory streaming reference backend"
        )
        return infer, desc

    return build


ADAPTERS = {
    "pi4-joint": pi4_joint,
    "asymstream-tier1": asymstream_tier1,
    "asymstream-row5g": asymstream_from_config(
        "configs/ablations/row5g_asymstream_pose_gcr.yaml",
        "AsymStream-Pi4 row5g Pose-Anchored GCR + clean Sim(3); frozen Pi4 weights",
    ),
    "asymstream-row5g-no-gcr": asymstream_from_config(
        "configs/ablations/row5g_no_gcr.yaml",
        "AsymStream-Pi4 row5g clean Sim(3) control with GCR disabled; frozen Pi4 weights",
    ),
    "asymstream-row5h": asymstream_from_config(
        "configs/ablations/row5h_asymstream_pose_gcr_v2.yaml",
        "AsymStream-Pi4 row5h multi-keyframe gauge + motion/k-center GCR; frozen Pi4 weights",
    ),
    "asymstream-row5i": asymstream_from_config(
        "configs/ablations/row5i_long_horizon_loop_pgo.yaml",
        "AsymStream-Pi4 row5i hierarchical co-visible submap GCR + Pi4 loop-subwindow Sim(3) PGO + batched point_head",
    ),
    "asymstream-row5j": asymstream_from_config(
        "configs/ablations/row5j_3d_covis_pcm_pgo.yaml",
        "AsymStream-Pi4 row5j 3D-frustum-only co-visibility GCR gate + odometry-radius & PCM cycle-consistent Sim(3) loop PGO",
    ),
    "asymstream-row7a": asymstream_from_config(
        "configs/ablations/row7a_latent_adapter_no_gcr.yaml",
        "AsymStream-Pi4 Route B row7a O(1) LatentRecurrentCrossChunkAdapter + clean Sim(3) (GCR OFF)",
    ),
    "asymstream-row7b": asymstream_from_config(
        "configs/ablations/row7b_latent_adapter_plus_row5i.yaml",
        "AsymStream-Pi4 Route A+B row7b O(1) LatentRecurrentCrossChunkAdapter + Row 5i Loop-Subwindow PGO",
    ),
    "asymstream-row6d": asymstream_from_config(
        "configs/ablations/row6d_asymstream_gcr_ssm.yaml",
        "AsymStream-Pi4 row6d Pose-Anchored GCR + O(1) Tier-2 SSM refiner",
    ),
    "asymstream-row6e": asymstream_from_config(
        "configs/ablations/row6e_asymstream_gcr_ssm_v2.yaml",
        "AsymStream-Pi4 row6e Pose-Anchored GCR + Tier-2 v2 (propagated Z-buf, 2D reproj, unified vis_prior)",
    ),
    "stable3r-full": stable3r_adapter("full"),
    "stable3r-bounded": stable3r_adapter("bounded", mid_mem=16, sparse_mem=4, anchor_gap=50),
    "streamvggt": streaming_vggt("streamvggt"),
    "infinitevggt": streaming_vggt("infinitevggt"),
    "cut3r": cut3r,
    "page4d": page4d,
    "omega-tapip3d": omega_tracker("tapip3d"),
    "omega-cotracker3": omega_tracker("cotracker3"),
    "omega-spatialtrackerv2": spatialtracker,
    "lingbot-map-v2-causal": lingbot_map2,
    "monst3r": monst3r,
}
