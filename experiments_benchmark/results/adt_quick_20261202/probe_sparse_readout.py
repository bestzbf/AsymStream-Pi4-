"""Compare a sparse convex readout with the archived Row 5 head on synthetic tensors."""

import argparse
import ast
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F


HEAD_SHA = "dfda96ed7c220d52e32e6a263d8c50e5eb6417e3afe38a020a9fee82ace96a91"


def load_dense_reference(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != HEAD_SHA:
        raise ValueError("Expected the archived tracking head")
    funcs = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "convex_upsample"]
    if len(funcs) != 1:
        raise ValueError("Missing convex_upsample reference")
    scope = {"torch": torch, "F": F}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"), scope)
    return scope["convex_upsample"]


def dense_readout(reference, flow, info, weights, xy):
    offsets, logits = reference(flow, info, weights)
    steps, _, high, wide = offsets.shape
    y, x = torch.meshgrid(torch.arange(high, device=xy.device), torch.arange(wide, device=xy.device), indexing="ij")
    coords = (offsets - offsets[:1]) + torch.stack((x, y))
    maps = torch.cat((coords, logits.sigmoid()), dim=1)
    grid = (xy + 0.5) * xy.new_tensor([2 / wide, 2 / high]) - 1
    return F.grid_sample(maps, grid[None, None].expand(steps, -1, -1, -1), align_corners=False)[:, :, 0, :]


def sparse_readout(flow, info, weights, xy):
    frames, _, h, w = flow.shape
    dims = xy.new_tensor([2 * w, 2 * h])
    # Match grid_sample's pixel-center convention, including border interpolation.
    normalized = (xy + 0.5) * (2 / dims) - 1
    positions = ((normalized + 1) * dims - 1) / 2
    floor = positions.floor()
    frac = positions - floor
    corners = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], device=xy.device)
    pixels = floor.long()[:, None, :] + corners
    x, y = pixels.unbind(-1)
    pixel_valid = (x >= 0) & (x < 2 * w) & (y >= 0) & (y < 2 * h)
    cx, cy = x.clamp(0, 2 * w - 1) // 2, y.clamp(0, 2 * h - 1) // 2
    idx = torch.arange(9, device=xy.device)
    nx, ny = cx[..., None] + idx % 3 - 1, cy[..., None] + idx // 3 - 1
    neighbor_valid = (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h)
    neighbor_ids = ny.clamp(0, h - 1) * w + nx.clamp(0, w - 1)
    subpixel = 2 * (y % 2) + x % 2
    channel_ids = idx * 4 + subpixel[..., None]
    mask = weights.flatten(2).transpose(1, 2)[:, (cy * w + cx)[..., None], channel_ids].softmax(-1)
    blend = (neighbor_valid * mask)[:, None]

    def evaluate(values):
        neighbors = values.flatten(2)[:, :, neighbor_ids]
        return (blend * neighbors).sum(-1)

    # The reference displacement is predicted independently for every output pixel.
    delta = evaluate(flow) * 2
    coords = delta - delta[:1] + pixels.permute(2, 0, 1)
    samples = torch.cat((coords, evaluate(info).sigmoid()), dim=1)
    interpolation = torch.where(corners.bool(), frac[:, None], 1 - frac[:, None]).prod(-1)
    return (samples * (interpolation * pixel_valid)).sum(-1).reshape(frames, 4, len(xy))


def run(reference, shape, points, repeats, device):
    frames, h, w = shape
    flow = torch.randn(frames, 2, h, w, device=device)
    info = torch.randn_like(flow) * 3
    weights = torch.randn(frames, 36, h, w, device=device)
    coords = torch.rand(points, 2, device=device) * flow.new_tensor([w * 2 - 1, h * 2 - 1])
    edge = flow.new_tensor([[0, 0], [-0.25, 2.125], [w * 2 - 0.75, h * 2 - 1], [w * 2, h * 2], [1.5, 1.25], [1.5, 1.25]])
    edge_count = min(points - 1, len(edge))
    coords[:edge_count] = edge[:edge_count]
    funcs = [lambda: dense_readout(reference, flow, info, weights, coords), lambda: sparse_readout(flow, info, weights, coords)]
    control, candidate = [fn() for fn in funcs]
    torch.testing.assert_close(control[:, :2], candidate[:, :2], rtol=0, atol=1.3e-4)
    torch.testing.assert_close(control[:, 2:], candidate[:, 2:], rtol=0, atol=2e-6)
    changed = (control[:, 2].ge(0.5) != candidate[:, 2].ge(0.5)).sum().item()
    if changed:
        raise ValueError(f"The readout changed {changed} binary visibility decisions")
    times = [[], []]
    for i in range(repeats):
        for k in (i % 2, 1 - i % 2):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            funcs[k]()
            if device == "cuda":
                torch.cuda.synchronize()
            times[k].append((time.perf_counter() - start) * 1000)
    return {
        "shape": list(shape),
        "queries": points,
        "coordinate_max_error_px": (control[:, :2] - candidate[:, :2]).abs().max().item(),
        "score_max_error": (control[:, 2:] - candidate[:, 2:]).abs().max().item(),
        "visibility_decisions_changed": changed,
        "dense_ms": statistics.median(times[0]),
        "sparse_ms": statistics.median(times[1]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head_source", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.manual_seed(195500)
    torch.set_num_threads(1)
    dense = load_dense_reference(args.head_source)
    with torch.inference_mode():
        cases = [((1, 13, 19), 7), ((4, 65, 81), 32), ((3, 256, 256), 3), ((3, 256, 256), 16)]
        results = [run(dense, shape, points, 9, args.device) for shape, points in cases]
    print(json.dumps({"device": args.device, "dtype": "float32", "torch": torch.__version__, "seed": 195500,
                      "scope": "Synthetic readout only, with precomputed low-resolution flow, information and weights; excludes encoder, all five refinement iterations and weight prediction.",
                      "tracking_head_sha256": HEAD_SHA, "results": results}, indent=2))
