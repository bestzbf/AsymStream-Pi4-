"""Check every prediction field, host stack and edge-image slice against upstream."""

import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(a, b, counts):
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype
        assert a.device == b.device and a.requires_grad == b.requires_grad
        aa = a.detach().contiguous().view(torch.uint8)
        bb = b.detach().contiguous().view(torch.uint8)
        assert torch.equal(aa, bb)
        counts["tensor_fields"] += 1
        counts["bytes_compared"] += aa.numel()
    elif isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b)
        for k in a:
            compare(a[k], b[k], counts)
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b):
            compare(x, y, counts)
    else:
        assert type(a) is type(b) and a == b
        counts["metadata_values"] += 1


def is_filebacked(tensor):
    addr = tensor.data_ptr()
    for record in Path("/proc/self/maps").read_text().splitlines():
        if "monst3r-host-" in record:
            lo, hi = (int(x, 16) for x in record.split()[0].split("-"))
            if lo <= addr < hi:
                return True
    return False


def stack_from_source(path):
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ("_ravel_hw", "ParameterStack")]
    assert len(functions) == 2
    scope = {"torch": torch, "nn": torch.nn}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    return scope["ParameterStack"]


class ToyStereo(torch.nn.Module):
    def forward(self, left, right):
        def pred(view, key):
            x = view["img"].permute(0, 2, 3, 1).contiguous()
            return {key: x * 0.75 + 0.125, "conf": torch.linalg.vector_norm(x, dim=-1)}
        return pred(left, "pts3d"), pred(right, "pts3d_in_other_view")


def pair_batch(real=None):
    shapes = [(8, 10), (8, 10), (8, 10), (8, 10), (8, 10)]
    gen = torch.Generator().manual_seed(4387)
    imgs = [torch.rand((1, 3, h, w), generator=gen) for h, w in shapes] if real is None else real
    views = [{"img": im, "true_shape": np.int32([im.shape[-2:]]),
              "idx": i, "instance": str(i)} for i, im in enumerate(imgs)]
    order = [(0, 1), (1, 0), (2, 4), (4, 2), (0, 3), (3, 0), (1, 4)]
    return [(views[i], views[j]) for i, j in order]


def cpu_check(original, overlay):
    os.chdir(overlay)
    sys.path[:0] = [str(overlay), str(overlay / "third_party/sam2"), str(overlay.parents[1] / "runtime/monst3r")]
    from dust3r.monst3r_host_storage import flow_image_batches
    native = load(original / "dust3r/inference.py", "native_monst3r_inference")
    spooled = load(overlay / "dust3r/inference.py", "spooled_monst3r_inference")
    model = ToyStereo()
    counts = {"tensor_fields": 0, "bytes_compared": 0, "metadata_values": 0}
    pairs = pair_batch()
    baseline = native.inference(pairs, model, "cpu", batch_size=4, verbose=False)
    actual = spooled.inference(pairs, model, "cpu", batch_size=4, verbose=False)
    compare(baseline, actual, counts)
    assert is_filebacked(actual["pred1"]["pts3d"])
    mixed = dict(pairs[0][0], img=torch.ones(1, 3, 7, 11), true_shape=np.int32([[7, 11]]))
    mixed_pairs = pairs + [(mixed, pairs[0][1])]
    compare(native.inference(mixed_pairs, model, "cpu", batch_size=4, verbose=False),
            spooled.inference(mixed_pairs, model, "cpu", batch_size=4, verbose=False), counts)
    native_stack = stack_from_source(original / "dust3r/cloud_opt/optimizer.py")
    spooled_stack = stack_from_source(overlay / "dust3r/cloud_opt/optimizer.py")
    for dtype in (torch.float32, torch.float64):
        for requires in (False, True):
            items = {k: torch.arange(6, dtype=dtype).view(2, 3).add(i).requires_grad_(requires)
                     for i, k in enumerate(("x", "a", "b"))}
            for fill in (0, 6, 9):
                for param in (True, False):
                    args = (items, ["b", "x", "a"], param, fill)
                    orig, candidate = native_stack(*args), spooled_stack(*args)
                    assert type(orig) is type(candidate)
                    compare(orig, candidate, counts)
                    if dtype == torch.float32:
                        assert is_filebacked(candidate)
    images = [np.arange(60, dtype=np.float32).reshape(4, 5, 3) + x for x in range(5)]
    left = torch.tensor([4, 0, 4, 1, 2, 3, 4])
    right = torch.tensor([3, 2, 1, 1, 4, 2, 0])
    edge_batches = flow_image_batches(images, left, right)
    for index, group in zip((left, right), edge_batches):
        expected = np.stack(images)[index]
        assert len(group) == len(expected)
        for query in (slice(0, 3), slice(3, 6), slice(6, 7), slice(0, 0), 2):
            assert np.array_equal(group[query], expected[query])
    return {**counts, "uniform_pairs": 7, "mixed_pairs": 8, "stack_variants": 24,
            "flow_checks": 10, "file_backing_verified": True}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("original", type=Path)
    ap.add_argument("overlay", type=Path)
    ap.add_argument("--receipt", type=Path)
    args = ap.parse_args()
    os.environ["MONST3R_HOST_MAP_MIN_BYTES"] = "1"
    torch.set_num_threads(1)
    receipt = args.receipt.resolve() if args.receipt is not None else None
    result = cpu_check(args.original.resolve(), args.overlay.resolve())
    result["torch"] = str(torch.__version__)
    result["helper_sha256"] = hashlib.sha256((Path.cwd() / "dust3r/monst3r_host_storage.py").read_bytes()).hexdigest()
    data = json.dumps(result, indent=2) + "\n"
    print(data, end="")
    if receipt is not None:
        receipt.write_text(data)
