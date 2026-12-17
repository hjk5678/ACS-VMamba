"""CrossIncidenceHypergraph — Scheme A v1: incidence mixing before HGNN."""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .hypergraph import KNNHypergraph, HypergraphConv


def _pair(value, name):
    pair = (value, value) if isinstance(value, int) else tuple(value)
    if len(pair) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in pair):
        raise ValueError(f'{name} must be a positive integer or pair of positive integers.')
    return pair


class CrossIncidenceHypergraph(nn.Module):
    """Return two gamma-scaled increments, never adding the input features.

    Both a and b are coefficients of H_A (not opposite-source fractions).
    """

    VERSION = 'Scheme A v1'

    def __init__(self, channels_a: int, channels_b: int | None = None,
                 hidden_dim: int | Sequence[int] | None = None,
                 node_grid: int | Sequence[int] = 16, k: int = 8,
                 alpha: float = 0.7, eps: float = 1e-6,
                 init_a: float = 0.8, init_b: float = 0.2,
                 gamma_init: float = 0.01, exchange_mode: str = 'soft'):
        super().__init__()
        channels_b = channels_a if channels_b is None else channels_b
        self.channels = _pair((channels_a, channels_b), 'channels')
        self.hidden = (_pair(hidden_dim, 'hidden_dim') if hidden_dim is not None else
                       tuple(max(1, min(64, c // 2)) for c in self.channels))
        self.node_grid = _pair(node_grid, 'node_grid')
        if exchange_mode != "soft":
            raise ValueError("ACIH requires soft exchange.")
        if any(not math.isfinite(p) or not 0 < p < 1 for p in (init_a, init_b)):
            raise ValueError('init_a/init_b must be finite and strictly between 0 and 1.')
        if not math.isfinite(gamma_init):
            raise ValueError('gamma_init must be finite.')
        self.exchange_mode = exchange_mode
        self.reduce_a = nn.Conv2d(channels_a, self.hidden[0], 1)
        self.reduce_b = nn.Conv2d(channels_b, self.hidden[1], 1)
        self.builder_a = KNNHypergraph(k, alpha, eps)
        self.builder_b = KNNHypergraph(k, alpha, eps)
        self.hgconv_a = HypergraphConv(self.hidden[0], eps)
        self.hgconv_b = HypergraphConv(self.hidden[1], eps)
        self.restore_a = nn.Conv2d(self.hidden[0], channels_a, 1, bias=False)
        self.restore_b = nn.Conv2d(self.hidden[1], channels_b, 1, bias=False)
        self.logit_a = nn.Parameter(torch.tensor(math.log(init_a / (1 - init_a)), dtype=torch.float32))
        self.logit_b = nn.Parameter(torch.tensor(math.log(init_b / (1 - init_b)), dtype=torch.float32))
        self.gamma_a = nn.Parameter(torch.tensor(float(gamma_init)))
        self.gamma_b = nn.Parameter(torch.tensor(float(gamma_init)))
        # Detached training diagnostics only; not checkpoint/model state.
        self.register_buffer('_topology_sums', torch.zeros(3, dtype=torch.float64), persistent=False)
        self._monitor_topology = False

    def reset_topology_statistics(self):
        self._topology_sums.zero_()
        self._monitor_topology = True

    @torch.no_grad()
    def _observe_topologies(self, ha, hb):
        count = ha.shape[1]
        # Remove shared center incidences from overlap statistics. H is binary.
        intersection = (ha * hb).sum((1, 2)) - count
        union = ((ha + hb) > 0).float().sum((1, 2)) - count
        distance = torch.where(union > 0, 1 - intersection / union.clamp_min(1), torch.zeros_like(union))
        disagreement = (ha - hb).abs().sum((1, 2)) / max(1, count * (count - 1))
        self._topology_sums.add_(torch.stack((ha.new_tensor(ha.shape[0]), distance.sum(), disagreement.sum())).double())

    @torch.no_grad()
    def collect_topology_statistics(self, distributed=False):
        self._monitor_topology = False
        totals = self._topology_sums.clone()
        if distributed:
            torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
        samples, jaccard, disagreement = totals.cpu().tolist()
        return {'sample_count': int(samples),
                'jaccard_distance_offdiag': jaccard / max(1, samples),
                'disagreement_offdiag': disagreement / max(1, samples)}

    def topology_weights(self):
        return self.logit_a.float().sigmoid(), self.logit_b.float().sigmoid()

    @staticmethod
    def _conv_fp32(layer, feature):
        return F.conv2d(feature.float(), layer.weight.float(),
                        layer.bias.float() if layer.bias is not None else None)

    def forward(self, feature_a, feature_b, return_topology=False):
        for feature, channels in zip((feature_a, feature_b), self.channels):
            if (feature.ndim != 4 or feature.shape[1] != channels or
                    min(feature.shape[0], *feature.shape[-2:]) < 1 or not feature.is_floating_point()):
                raise ValueError(f'Expected floating [B,{channels},H,W] with B,H,W > 0.')
        if (feature_a.device != feature_b.device or feature_a.shape[0] != feature_b.shape[0]
                or feature_a.shape[-2:] != feature_b.shape[-2:]):
            raise ValueError('Sources must have matching devices, batch sizes and spatial grids.')
        batch, _, height, width = feature_a.shape
        gh, gw = min(height, self.node_grid[0]), min(width, self.node_grid[1])
        # Mixing must be outside the KNN builders' no_grad scopes. All graph
        # arithmetic and projections use FP32, including under outer AMP.
        with torch.autocast(device_type=feature_a.device.type, enabled=False):
            nodes_a = F.adaptive_avg_pool2d(self._conv_fp32(self.reduce_a, feature_a), (gh, gw)).flatten(2).transpose(1, 2)
            nodes_b = F.adaptive_avg_pool2d(self._conv_fp32(self.reduce_b, feature_b), (gh, gw)).flatten(2).transpose(1, 2)
            yy, xx = torch.meshgrid(
                (torch.arange(gh, device=feature_a.device, dtype=torch.float32) + .5) / gh,
                (torch.arange(gw, device=feature_a.device, dtype=torch.float32) + .5) / gw,
                indexing='ij')
            positions = torch.stack((xx, yy), dim=-1).reshape(-1, 2)
            ha = self.builder_a(nodes_a, positions)
            hb = self.builder_b(nodes_b, positions)
            if self.training and self._monitor_topology:
                self._observe_topologies(ha, hb)
            a, b = self.topology_weights()
            mixed_a = a * ha + (1 - a) * hb
            mixed_b = b * ha + (1 - b) * hb
            # Existing HGConv recomputes degrees from EACH mixed H. No explicit G.
            ya = self.hgconv_a(nodes_a, mixed_a)
            yb = self.hgconv_b(nodes_b, mixed_b)
            spatial_a = (self.gamma_a.float() * ya).transpose(1, 2).reshape(batch, self.hidden[0], gh, gw)
            spatial_b = (self.gamma_b.float() * yb).transpose(1, 2).reshape(batch, self.hidden[1], gh, gw)
            spatial_a = F.interpolate(spatial_a, (height, width), mode='bilinear', align_corners=False)
            spatial_b = F.interpolate(spatial_b, (height, width), mode='bilinear', align_corners=False)
            delta_a = self._conv_fp32(self.restore_a, spatial_a)
            delta_b = self._conv_fp32(self.restore_b, spatial_b)
        # Keep FP32 increments for the surrounding residual/fusion under AMP.
        if return_topology:
            return delta_a, delta_b, dict(H_A=ha, H_B=hb, mixed_H_A=mixed_a, mixed_H_B=mixed_b,
                                         a=a, b=b, node_grid=(gh, gw), positions=positions)
        return delta_a, delta_b
