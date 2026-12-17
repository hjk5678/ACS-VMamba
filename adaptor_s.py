"""Multi-scale spatial residual adapter for merged SS2D features."""
import torch
from torch import nn


class AdaptorS(nn.Module):
    """Apply Y + gamma * PW(cat(DW_d(Y))) in NCHW or NHWC layout."""

    def __init__(self, channels: int, gamma_init: float = 1e-3):
        super().__init__()
        if type(channels) is not int or channels < 1:
            raise ValueError("channels must be a positive integer.")
        self.branches = nn.ModuleList([
            nn.Conv2d(channels, channels, 3, padding=d, dilation=d,
                      groups=channels, bias=False)
            for d in (1, 2, 3)
        ])
        self.fuse = nn.Conv2d(3 * channels, channels, 1, bias=False)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), gamma_init))

    def forward(self, y, channel_first=True):
        if y.ndim != 4:
            raise ValueError("AdaptorS expects a four-dimensional spatial tensor.")
        x = y if channel_first else y.permute(0, 3, 1, 2).contiguous()
        delta = self.fuse(torch.cat([branch(x) for branch in self.branches], dim=1))
        # Keep the merged scan's dtype for the original output normalization.
        out = x + (self.gamma * delta).to(x.dtype)
        return out if channel_first else out.permute(0, 2, 3, 1).contiguous()
