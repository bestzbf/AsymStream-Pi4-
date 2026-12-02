"""Sample the Pi4 tracking head at source pixels after its last refinement."""
import torch


class SparseTrackReadout:
    """Read one anchor's query coordinates, visibility and confidence over consecutive frame batches."""

    def __init__(self, xy, height, width):
        dims = xy.new_tensor([2 * width, 2 * height])
        normalized = (xy + 0.5) * (2 / dims) - 1
        pos = ((normalized + 1) * dims - 1) / 2
        floor = pos.floor()
        frac = pos - floor
        corners = xy.new_tensor([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=torch.long)
        pixels = floor.long()[:, None] + corners
        x, y = pixels.unbind(-1)
        valid = (x >= 0) & (x < 2 * width) & (y >= 0) & (y < 2 * height)
        cx = x.clamp(0, 2 * width - 1) // 2
        cy = y.clamp(0, 2 * height - 1) // 2
        kernel = torch.arange(9, device=xy.device)
        nx = cx[..., None] + kernel % 3 - 1
        ny = cy[..., None] + kernel // 3 - 1
        self.neighbor_valid = (nx >= 0) & (nx < width) & (ny >= 0) & (ny < height)
        self.neighbor_ids = ny.clamp(0, height - 1) * width + nx.clamp(0, width - 1)
        self.centers = (cy * width + cx)[..., None]
        self.weight_channels = 4 * kernel + (2 * (y % 2) + x % 2)[..., None]
        self.pixels = pixels.permute(2, 0, 1)
        self.interpolation = torch.where(corners.bool(), frac[:, None], 1 - frac[:, None]).prod(-1) * valid
        self.reference = None

    def __call__(self, flow, information, weights):
        logits = weights.flatten(2).transpose(1, 2)[:, self.centers, self.weight_channels]
        blend = (logits.softmax(-1) * self.neighbor_valid)[:, None]
        delta = (flow.flatten(2)[:, :, self.neighbor_ids] * blend).sum(-1) * 2
        if self.reference is None:
            self.reference = delta[:1].clone()
        coordinates = delta - self.reference + self.pixels
        information = (information.flatten(2)[:, :, self.neighbor_ids] * blend).sum(-1)
        # The dense sampler interpolates probabilities after the per-pixel sigmoid.
        channels = torch.cat((coordinates, information.sigmoid()), dim=1)
        return (channels * self.interpolation).sum(-1)
