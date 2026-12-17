"""Four-stage dual-modal VMamba-style hierarchical encoder."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from .layers import PatchEmbed, PatchMerging
from .mlfm import MLFM
from .cross_incidence_mlfm import CrossIncidenceMLFM
from .cross_vss import DualVSSBlock


class DualScanStage(nn.Module):
    """One independent Self block followed by one four-direction Cross block."""

    def __init__(self, channels, rates, **options):
        super().__init__()
        self.block_modes = ("self", "cross")
        self.blocks = nn.ModuleList([
            DualVSSBlock(channels, mode, drop_path=rate, **options)
            for mode, rate in zip(self.block_modes, rates)
        ])

    def forward(self, feature_a, feature_b):
        for block in self.blocks:
            feature_a, feature_b = block(feature_a, feature_b)
        return feature_a, feature_b


class DualModalVMambaEncoder(nn.Module):
    def __init__(
        self,
        in_channels_a: int = 3,
        in_channels_b: int = 1,
        dims: Sequence[int] = (96, 192, 384, 768),
        depths: Sequence[int] = (2, 2, 2, 2),
        d_state: int = 16,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        drop_path_rate: float = 0.2,
        scan_backend: str | None = None,
        fusion_mode: str = "mlfm",
        stage_modes: Sequence[str] = ("cross",) * 4,
        cross_mode: str = "soft",
        soft_cross_init: float = 0.5,
        cross_frequency: str = "once_per_stage",
        soft_cross_all_paths: bool = True,
        cross_incidence_options: dict | None = None,
        encoder_type: str = "cross_vss",
        use_adaptor_s: bool = True,
        cross_position: str = "last",
    ) -> None:
        super().__init__()
        self.dims = tuple(dims)
        self.depths = tuple(depths)
        self.stage_modes = tuple(stage_modes)
        if len(self.dims) != 4 or self.depths != (2, 2, 2, 2):
            raise ValueError("ACS-VMamba requires four stages of two VSS blocks each.")
        if (encoder_type != "cross_vss" or not use_adaptor_s or scan_backend is not None
                or self.stage_modes != ("cross",) * 4 or cross_mode != "soft"
                or cross_position != "last" or cross_frequency != "once_per_stage"
                or not soft_cross_all_paths or fusion_mode != "mlfm"):
            raise ValueError("Expected Self -> Cross with Adaptor-S, automatic scan and MLFM.")
        self.encoder_type = encoder_type
        self.cross_mode = cross_mode
        self.cross_frequency = cross_frequency
        self.fusion_mode = fusion_mode
        self.cross_hypergraph_version = "Scheme A v1"

        self.patch_embed_a = PatchEmbed(in_channels_a, self.dims[0])
        self.patch_embed_b = PatchEmbed(in_channels_b, self.dims[0])
        self.downsamples_a = nn.ModuleList(
            [PatchMerging(self.dims[index], self.dims[index + 1]) for index in range(3)]
        )
        self.downsamples_b = nn.ModuleList(
            [PatchMerging(self.dims[index], self.dims[index + 1]) for index in range(3)]
        )

        total_depth = sum(self.depths)
        drop_path_rates = torch.linspace(0, drop_path_rate, total_depth).tolist()
        self.stages = nn.ModuleList()
        for index, channels in enumerate(self.dims):
            self.stages.append(DualScanStage(
                channels, drop_path_rates[2 * index:2 * index + 2],
                d_state=d_state, mlp_ratio=mlp_ratio, dropout=dropout,
                use_adaptor_s=use_adaptor_s, soft_cross_init=soft_cross_init,
            ))

        options = dict(cross_incidence_options or {})
        if tuple(options.pop("stages", (3, 4))) != (3, 4):
            raise ValueError("ACIH is applied to stages 3 and 4.")
        options.setdefault("hidden_dim", 64)
        # Preserve the baseline initialization order for seeded training runs.
        self.fusions = nn.ModuleList([MLFM(c, c, c) for c in self.dims])
        for index in (2, 3):
            c = self.dims[index]
            self.fusions[index] = CrossIncidenceMLFM(c, c, c, **options)

    def cross_incidence_weights(self) -> Dict[str, Dict[str, float]]:
        result = {}
        for index, fusion in enumerate(self.fusions, 1):
            if hasattr(fusion, 'cross_incidence'):
                hg = fusion.cross_incidence
                a, b = hg.topology_weights()
                result[f'stage{index}'] = {
                    name: float(value.detach().cpu()) for name, value in
                    (('a', a), ('b', b), ('gamma_A', hg.gamma_a), ('gamma_B', hg.gamma_b),
                     ('logit_a', hg.logit_a), ('logit_b', hg.logit_b))}
        return result

    def reset_cross_incidence_statistics(self):
        for fusion in self.fusions:
            if hasattr(fusion, 'cross_incidence'):
                fusion.cross_incidence.reset_topology_statistics()

    def collect_cross_incidence_statistics(self, distributed=False):
        return {f'stage{index}': fusion.cross_incidence.collect_topology_statistics(distributed)
                for index, fusion in enumerate(self.fusions, 1) if hasattr(fusion, 'cross_incidence')}

    def soft_cross_weights(self) -> Dict[str, List[float]]:
        """Detached exchange fractions; labels provided by soft_cross_weight_labels."""
        weights = {}
        for stage_index, stage in enumerate(self.stages, 1):
            for block_index, block in enumerate(stage.blocks, 1):
                if hasattr(block, "cross_logits_a"):
                    weights[f"stage{stage_index}.block{block_index}"] = torch.cat(
                        (block.cross_logits_a, block.cross_logits_b)
                    ).detach().sigmoid().cpu().tolist()
        return weights

    def soft_cross_weight_labels(self) -> Dict[str, List[str]]:
        """Match soft_cross_weights order: destination A first, then B."""
        return {
            f"stage{stage_index}.block{block_index}": [
                f"{branch}{direction}"
                for branch in ("A", "B") for direction in block.soft_cross_directions
            ]
            for stage_index, stage in enumerate(self.stages, 1)
            for block_index, block in enumerate(stage.blocks, 1)
            if hasattr(block, "cross_logits_a")
        }

    def forward(
        self,
        modality_a: torch.Tensor,
        modality_b: torch.Tensor,
        return_modal_features: bool = False,
    ) -> List[torch.Tensor] | Tuple[List[torch.Tensor], Dict[str, List[torch.Tensor]]]:
        if modality_a.shape[0] != modality_b.shape[0]:
            raise ValueError("A and B must have the same batch size.")
        if modality_a.shape[-2:] != modality_b.shape[-2:]:
            raise ValueError("A and B must have the same spatial resolution.")

        feature_a = self.patch_embed_a(modality_a)
        feature_b = self.patch_embed_b(modality_b)
        fused_features: List[torch.Tensor] = []
        features_a: List[torch.Tensor] = []
        features_b: List[torch.Tensor] = []

        for stage_index, (stage, fusion) in enumerate(zip(self.stages, self.fusions)):
            if stage_index > 0:
                feature_a = self.downsamples_a[stage_index - 1](feature_a)
                feature_b = self.downsamples_b[stage_index - 1](feature_b)
            feature_a, feature_b = stage(feature_a, feature_b)
            fused_features.append(fusion(feature_a, feature_b))
            features_a.append(feature_a)
            features_b.append(feature_b)

        if return_modal_features:
            return fused_features, {"a": features_a, "b": features_b}
        return fused_features
