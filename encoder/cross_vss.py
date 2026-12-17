"""Paired standard VSS blocks with soft exchange of four aligned scan paths."""
import math

import torch
from torch import nn
from vmamba import VSSBlock, cross_scan_fn


class DualVSSBlock(nn.Module):
    def __init__(self, channels, mode, drop_path=0., d_state=16, mlp_ratio=4.,
                 dropout=0., use_adaptor_s=True, soft_cross_init=.5, post_norm=False):
        super().__init__()
        if mode not in ("self", "cross"):
            raise ValueError("mode must be self or cross.")
        if not math.isfinite(soft_cross_init) or not 0 < soft_cross_init < 1:
            raise ValueError("soft_cross_init must be finite and strictly between 0 and 1.")
        self.mode = mode
        options = dict(hidden_dim=channels, channel_first=True, ssm_d_state=d_state,
                       ssm_ratio=2., forward_type="v2", drop_path=drop_path,
                       mlp_ratio=mlp_ratio, ssm_drop_rate=dropout,
                       mlp_drop_rate=dropout, use_adaptor_s=use_adaptor_s,
                       post_norm=post_norm)
        self.branch_a = VSSBlock(**options)
        self.branch_b = VSSBlock(**options)
        if mode == "cross":
            self.soft_cross_directions = (1, 2, 3, 4)
            logit = math.log(soft_cross_init / (1 - soft_cross_init))
            self.cross_logits_a = nn.Parameter(torch.full((4,), logit))
            self.cross_logits_b = nn.Parameter(torch.full((4,), logit))

    def route_paths(self, a, b):
        if a.shape != b.shape or a.ndim != 4 or a.shape[1] != 4:
            raise ValueError("Expected matching four-direction [B,4,C,L] tensors.")
        alpha = self.cross_logits_a.sigmoid().to(a.dtype).view(1,4,1,1)
        beta = self.cross_logits_b.sigmoid().to(b.dtype).view(1,4,1,1)
        return (1-alpha)*a+alpha*b, (1-beta)*b+beta*a

    def forward(self, a, b):
        if a.shape != b.shape:
            raise ValueError("Paired VSS features must have matching shapes.")
        if self.mode == "self":
            return self.branch_a(a), self.branch_b(b)
        block_a, block_b = self.branch_a, self.branch_b
        x_a, z_a = block_a.op.prepare_v2(a if block_a.post_norm else block_a.norm(a))
        x_b, z_b = block_b.op.prepare_v2(b if block_b.post_norm else block_b.norm(b))
        paths_a = cross_scan_fn(x_a, in_channel_first=True, out_channel_first=True, scans=0)
        paths_b = cross_scan_fn(x_b, in_channel_first=True, out_channel_first=True, scans=0)
        paths_a, paths_b = self.route_paths(paths_a, paths_b)
        out_a = block_a.op.finish_v2(block_a.op.forward_core(x_a, routed_paths=paths_a), z_a)
        out_b = block_b.op.finish_v2(block_b.op.forward_core(x_b, routed_paths=paths_b), z_b)
        return block_a.forward_from_ssm(a, out_a), block_b.forward_from_ssm(b, out_b)
