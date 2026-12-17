"""Residual topology enhancement followed by the original MLFM fusion."""
import torch

from decoder.cross_incidence_hypergraph import CrossIncidenceHypergraph
from .mlfm import MLFM


class CrossIncidenceMLFM(MLFM):
    def __init__(self, channels_a, channels_b=None, out_channels=None, **options):
        super().__init__(channels_a, channels_b, out_channels)
        self.cross_incidence = CrossIncidenceHypergraph(channels_a, channels_b, **options)

    def forward(self, feature_a, feature_b):
        delta_a, delta_b = self.cross_incidence(feature_a, feature_b)
        with torch.autocast(device_type=feature_a.device.type, enabled=False):
            return super().forward(feature_a.float() + delta_a, feature_b.float() + delta_b)
