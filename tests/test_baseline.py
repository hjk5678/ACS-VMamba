"""CPU regression checks for the released ACS-VMamba architecture."""
from pathlib import Path
import unittest

import torch
import yaml

from adaptor_s import AdaptorS
from decoder.rhdb import RHDBBlock
from encoder.cross_incidence_mlfm import CrossIncidenceMLFM
from losses import build_segmentation_loss
from model import build_model


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class BaselineTests(unittest.TestCase):
    def test_dataset_configs(self):
        datasets = set()
        for path in CONFIGS.glob("train_*.yaml"):
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            options = config["model"]
            datasets.add((options["num_classes"], options["in_channels_b"]))
            self.assertEqual(options["dims"], [96, 192, 384, 768])
            self.assertEqual(len(config["class_names"]), options["num_classes"])
            build_segmentation_loss(**config["loss"])
            # Reduce only channel widths to keep this check inexpensive on CPU.
            model = build_model(**dict(options, dims=[8, 16, 32, 64]))
            for stage in model.encoder.stages:
                self.assertEqual([block.mode for block in stage.blocks], ["self", "cross"])
            weights = model.encoder.soft_cross_weights()
            self.assertEqual(list(weights.values()), [[0.5] * 8] * 4)
            self.assertEqual(sum(isinstance(m, AdaptorS) for m in model.modules()), 16)
            self.assertEqual([isinstance(m, CrossIncidenceMLFM) for m in model.encoder.fusions],
                             [False, False, True, True])
            self.assertIsInstance(model.decoder.decoder1, RHDBBlock)
            self.assertIsInstance(model.decoder.decoder2, RHDBBlock)
            for stage in (model.decoder.decoder3, model.decoder.decoder4):
                self.assertEqual(len(stage.refine.blocks), 3)
        self.assertEqual(datasets, {(2, 1), (5, 1), (9, 3)})

    def test_forward_backward_and_reload(self):
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(min(4, previous))
        model = build_model(dims=[8, 16, 32, 64], drop_path_rate=0.0)
        inputs = torch.randn(2, 3, 32, 64), torch.randn(2, 1, 32, 64)
        output = model(*inputs, return_features=True)
        self.assertEqual(output["logits"].shape, (2, 5, 32, 64))
        self.assertEqual(len(output["fused"]), 4)
        output["logits"].square().mean().backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
        clone = build_model(dims=[8, 16, 32, 64])
        clone.load_state_dict(model.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(clone.eval()(*inputs), model.eval()(*inputs))
