from types import SimpleNamespace
from unittest.mock import patch
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from asymstream_pi4.models.sparse_track_readout import SparseTrackReadout
from asymstream_pi4.pi4_adapter import FrozenPi4Adapter
from asymstream_pi4.pipelines.streaming_pipeline import _frame_selector


def test_frame_selector_preserves_gaps_order_and_tensor_aliases():
    tensor = torch.arange(48).reshape(2, 6, 4)
    for ids in ([0, 1, 2, 3, 4, 5], [3, 4, 5], [4], [0, 3, 4, 5], [3, 1], [2, 2], []):
        selected = tensor[:, _frame_selector(ids)]
        assert torch.equal(selected, tensor[:, ids])
        if ids in ([0, 1, 2, 3, 4, 5], [3, 4, 5], [4]):
            assert selected.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()


def test_permuted_and_cached_reference_frames_keep_their_outputs():
    class Head(torch.nn.Module):
        def forward(self, features):
            self.input_storage = features.untyped_storage().data_ptr()
            offset = features - features[:, :1]
            return offset, offset + 1, offset - 1

    head = Head()
    model = torch.nn.Module()
    model.register_parameter("anchor", torch.nn.Parameter(torch.zeros(1)))
    model.tracker = SimpleNamespace(head=head)
    features = torch.arange(10.0).reshape(5, 2)[:, :1]
    adapter = SimpleNamespace(model=model, tracker_feat_cache={42: torch.tensor([9.0])})
    ids = [2, 4, 6, 8, 10]
    with patch("torch.autocast", return_value=nullcontext()):
        for query in [2, 6, 42]:
            values = FrozenPi4Adapter.track_from_query_frame(adapter, query, features, ids)
            anchor = features[ids.index(query)] if query in ids else adapter.tracker_feat_cache[query]
            truth = features - anchor
            for got, expected in zip(values, (truth, (truth + 1).sigmoid(), (truth - 1).sigmoid())):
                torch.testing.assert_close(got, expected, rtol=0, atol=0)
            if query == ids[0]:
                assert head.input_storage == features.untyped_storage().data_ptr()


def test_sparse_readout_keeps_the_first_reference_across_frame_batches():
    generator = torch.Generator().manual_seed(136)
    frames, h, w = 11, 9, 13
    flow = torch.randn(frames, 2, h, w, generator=generator)
    info = torch.randn(frames, 2, h, w, generator=generator)
    weights = torch.randn(frames, 36, h, w, generator=generator)
    xy = torch.tensor([[3.4, 5.1], [3.4, 5.1], [0., 0.], [-.45, 3.], [25.5, 17.4], [30.1, 27.]])
    mask = weights.reshape(frames, 1, 9, 2, 2, h, w).softmax(dim=2)

    def upsample(values):
        neighborhoods = F.unfold(values, 3, padding=1).reshape(frames, 2, 9, 1, 1, h, w)
        return (mask * neighborhoods).sum(2).permute(0, 1, 4, 2, 5, 3).reshape(frames, 2, 2*h, 2*w)

    fy, fx = torch.meshgrid(torch.arange(2*h), torch.arange(2*w), indexing="ij")
    offset = upsample(2 * flow)
    maps = torch.cat((offset - offset[:1] + torch.stack((fx, fy)), upsample(info).sigmoid()), dim=1)
    grid = (xy + .5) * xy.new_tensor([1 / w, 1 / h]) - 1
    dense = F.grid_sample(maps, grid[None, None].expand(frames, -1, -1, -1), align_corners=False)[:, :, 0, :]
    readout = SparseTrackReadout(xy, h, w)
    result = torch.cat([readout(flow[:8], info[:8], weights[:8]), readout(flow[8:], info[8:], weights[8:])])
    torch.testing.assert_close(result, dense, rtol=0, atol=1e-5)
    assert torch.equal(result[:, 2] >= 0.5, dense[:, 2] >= 0.5)
