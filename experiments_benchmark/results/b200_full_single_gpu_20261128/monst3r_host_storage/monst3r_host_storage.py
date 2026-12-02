"""File-backed host storage for the frozen MonST3R evaluator on Linux."""

import errno
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

DEFAULT_MIN_BYTES = 64 * 1024 * 1024


def _map_min_bytes():
    return int(os.environ.get("MONST3R_HOST_MAP_MIN_BYTES", DEFAULT_MIN_BYTES))


def _empty_host(shape, dtype):
    count = math.prod(shape)
    nbytes = count * torch.empty((), dtype=dtype).element_size()
    if not count or nbytes < _map_min_bytes():
        return torch.empty(shape, dtype=dtype, device="cpu")
    scratch = Path(os.environ.get("MONST3R_HOST_SCRATCH", tempfile.gettempdir()))
    fd, path = tempfile.mkstemp(dir=scratch, prefix="monst3r-host-")
    try:
        try:
            os.posix_fallocate(fd, 0, nbytes)
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP):
                raise
            os.ftruncate(fd, nbytes)
        return torch.from_file(path, shared=True, size=count, dtype=dtype).view(shape)
    finally:
        os.close(fd)
        # Linux keeps the mapped file alive until the last tensor releases it.
        os.unlink(path)


def _leaves(value, path=()):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, path + (key,))
    else:
        yield path, value


class PairOutputs:
    """Concatenate native per-pair CPU predictions in the original batch order."""

    def __init__(self, pairs, collate):
        self.pairs = pairs
        self.collate = collate
        self.offset = 0
        self.columns = {}

    def append(self, batch):
        size = len(batch["view1"]["idx"])
        end = self.offset + size
        if size < 1 or end > self.pairs:
            raise ValueError("Unexpected MonST3R pair batch length")
        leaves = dict(_leaves(batch))
        if self.offset and leaves.keys() != self.columns.keys():
            raise ValueError("The keys in a MonST3R output batch changed")
        for path, value in leaves.items():
            if isinstance(value, np.ndarray):
                value = torch.from_numpy(value)
            if torch.is_tensor(value):
                if value.device.type != "cpu" or not value.ndim or value.shape[0] != size:
                    raise ValueError(f"Invalid batch dimension or device for {path}")
                shape = (self.pairs, *value.shape[1:])
                if not self.offset:
                    self.columns[path] = _empty_host(shape, value.dtype)
                dest = self.columns[path]
                if not torch.is_tensor(dest) or tuple(dest.shape) != shape or dest.dtype != value.dtype:
                    raise ValueError(f"The tensor shape or dtype changed for {path}")
                dest[self.offset:end].copy_(value)
            else:
                if not self.offset:
                    self.columns[path] = []
                self.columns[path].append(value)
        self.offset = end

    def finish(self):
        if self.offset != self.pairs:
            raise ValueError("Incomplete MonST3R pair outputs")
        result = {}
        for path, column in self.columns.items():
            node = result
            for key in path[:-1]:
                node = node.setdefault(key, {})
            node[path[-1]] = column if torch.is_tensor(column) else self.collate(column)
        return result


def stack_for_parameter_stack(tensors):
    """The caller detaches this stack before optionally registering a parameter."""
    first = tensors[0]
    size = len(tensors) * first.numel() * first.element_size()
    if first.device.type != "cpu" or size < _map_min_bytes():
        return torch.stack(list(tensors))
    if any(t.device != first.device or t.shape != first.shape or t.dtype != first.dtype for t in tensors):
        return torch.stack(list(tensors))
    output = _empty_host((len(tensors), *first.shape), first.dtype)
    with torch.no_grad():
        return torch.stack(list(tensors), out=output)


class _EdgeImages:
    def __init__(self, frames, indices):
        self.frames = frames
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.frames[self.indices[index]]


def flow_image_batches(images, edge_i, edge_j):
    """Gather exactly the ordered images used by each native SEA-RAFT batch."""
    frames = np.stack(images)
    return [_EdgeImages(frames, edge_i), _EdgeImages(frames, edge_j)]
