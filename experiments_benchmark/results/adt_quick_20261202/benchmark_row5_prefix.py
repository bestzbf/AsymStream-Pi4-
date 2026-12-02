"""Time a single matched B200 trial on the first development-panel recording."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "experiments_benchmark")]
from compat.b200_fast_tracker import fast_tracker
from matched_baseline_adapters import build_tier1_pipeline
from run_full_benchmark import dataset_names, sample_identity
from run_eval import build_dataset
from asymstream_pi4.config import load_config
from asymstream_pi4.evaluation import compute_tapvid3d_metrics, world_to_camera_tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("control", "views", "sparse"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--pi4-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="A new JSON file for this trial")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output filename for each trial")
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    cfg = load_config(REPO / "configs/ablations/row5_asymstream_tier1.yaml")
    cfg.window.max_size = 512
    cfg.max_frames = None
    cfg.asym_kv.tracker_window_views = args.mode in ("views", "sparse")
    cfg.asym_kv.sparse_origin_readout = args.mode == "sparse"
    ref = json.loads((HERE / "panel.json").read_text())["members"][0]
    dataset = build_dataset("tapvid3d_adt", args.data_root, cfg, split="test")
    sample = dataset[dataset_names(dataset).index(ref["seq"])]
    identity = sample_identity(sample)
    for key in ("seq", "input_hw", "input_sha256", "gt_sha256"):
        if identity[key] != ref[key]:
            raise ValueError(f"Frozen input mismatch: {key}")
    frames = 64
    eligible = np.unique(sample.query_frames[(sample.query_frames >= 0) & (sample.query_frames < frames)])
    origins = eligible[np.linspace(0, len(eligible) - 1, min(8, len(eligible)), dtype=int)]
    keep = np.isin(sample.query_frames, origins)
    rgb, xy, qt = sample.rgb_tensor[:frames], sample.query_points_2d[keep], sample.query_frames[keep]
    torch.manual_seed(0)
    np.random.seed(0)
    pipe = build_tier1_pipeline(args.asset_root, cfg, pi4_source=args.pi4_source, tracker_window_on_gpu=True)
    with fast_tracker(pipe, temporal_chunk=1024), torch.inference_mode():
        pipe.run(rgb[:8], query_points_2d=xy[:1], query_frames=np.array([0], dtype=qt.dtype))
        torch.manual_seed(0)
        np.random.seed(0)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.monotonic()
        output = pipe.run(rgb, query_points_2d=xy, query_frames=qt)
        torch.cuda.synchronize()
        seconds = time.monotonic() - begin
    if output.oom_triggered:
        raise RuntimeError("OOM in the development-prefix trial")
    pred = world_to_camera_tracks(output.tracks_3d, output.camera_poses)
    scores = compute_tapvid3d_metrics(pred, np.asarray(output.visibility) >= .5, sample.gt_tracks_3d[keep, :frames],
                                     sample.gt_visibs[keep, :frames], qt, alignment=cfg.eval.tapvid_alignment)
    report = dict(mode=args.mode, input=identity, frames=frames, queries=len(qt), origins=origins.tolist(),
                  query_sha256=hashlib.sha256(xy.tobytes() + qt.tobytes()).hexdigest(),
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__), seconds=seconds,
                  peak_gib=torch.cuda.max_memory_allocated()/2**30,
                  scores={k:float(v) for k,v in scores.items() if np.isscalar(v) and np.isfinite(v)})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as dest:
        json.dump(report, dest, indent=2, allow_nan=False)
        dest.write("\n")
    print(f"{args.mode}: {seconds:.3f} s, {report['peak_gib']:.3f} GiB")


if __name__ == "__main__":
    main()
