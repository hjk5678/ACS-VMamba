"""Validate profiling aggregation and input sizing without a CUDA runtime."""

import argparse
import ast
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import MagicMock, Mock, patch


ROOT = Path(__file__).resolve().parents[1]


class ModelProfilingTests(unittest.TestCase):
    def setUp(self):
        tree = ast.parse((ROOT / "tools/profile_model.py").read_text(encoding="utf-8"))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in ("summarize_replicas", "resolve_input_size", "parse_args")]
        self.namespace = {"Path": Path, "argparse": argparse, "__doc__": "profiling"}
        exec(compile(ast.Module(body=functions, type_ignores=[]), "profile_model.py", "exec"), self.namespace)

    def replicas(self, times):
        return [{"elapsed_seconds": elapsed, "peak_bytes": (rank + 1) * 1_000_000,
                 "base_bytes": 500_000, "reserved_bytes": (rank + 2) * 1_000_000}
                for rank, elapsed in enumerate(times)]

    def test_four_gpu_throughput_uses_slowest_replica(self):
        report = self.namespace["summarize_replicas"](self.replicas([1, 2, 4, 8]), 2, 100)
        self.assertEqual(report["global_batch_size"], 8)
        self.assertEqual(report["world_size"], 4)
        self.assertEqual(report["fps"], 100)
        self.assertEqual(report["ms_per_global_batch"], 80)
        self.assertEqual(report["ms_per_pair"], 10)

    def test_memory_reports_maximum_and_sum_separately(self):
        report = self.namespace["summarize_replicas"](self.replicas([2, 2, 2, 2]), 2, 100)
        self.assertEqual(report["memory_mb"], 4)
        self.assertEqual(report["memory_total_mb"], 10)
        self.assertEqual(report["forward_increment_mb"], 3.5)
        self.assertEqual(report["reserved_mb"], 5)

    def test_single_gpu_aggregation(self):
        report = self.namespace["summarize_replicas"](self.replicas([2]), 2, 100)
        self.assertEqual(report["fps"], 100)
        self.assertEqual(report["global_batch_size"], 2)
        self.assertEqual(report["memory_mb"], report["memory_total_mb"])

    def test_invalid_measurement(self):
        for replicas, batch, iterations in (([], 2, 100), (self.replicas([0]), 2, 100),
                                            (self.replicas([1]), 0, 100),
                                            (self.replicas([1]), 2, 0)):
            with self.subTest(batch=batch, iterations=iterations), self.assertRaises(ValueError):
                self.namespace["summarize_replicas"](replicas, batch, iterations)

    def test_explicit_size_needs_no_dataset(self):
        self.assertEqual(self.namespace["resolve_input_size"]({}, "test", 512, 640),
                         (512, 640, {"mode": "explicit"}))
        for height, width in ((512, None), (None, 640), (0, 640)):
            with self.assertRaises(ValueError):
                self.namespace["resolve_input_size"]({}, "test", height, width)

    def test_dataset_size_uses_split_specific_modalities(self):
        dataset = ModuleType("data.dataset")
        dataset.read_manifest = Mock(return_value=["sample"])
        dataset.resolve_sample = Mock(side_effect=lambda directory, *_: directory / "sample.png")
        package = ModuleType("data")
        package.__path__ = []
        images = [MagicMock(), MagicMock()]
        for image in images:
            image.__enter__.return_value.size = (640, 512)
        config = {"data": {"split_dir": "splits", "rgb_dir": "train/RGB", "sar_dir": "train/TIR",
                           "test_rgb_dir": "test/RGB", "test_sar_dir": "test/TIR"}}
        with patch.dict(sys.modules, {"data": package, "data.dataset": dataset}), \
             patch("PIL.Image.open", side_effect=images):
            height, width, source = self.namespace["resolve_input_size"](config, "test")
        self.assertEqual((height, width), (512, 640))
        self.assertEqual(source["sample_id"], "sample")
        dataset.read_manifest.assert_called_once_with(Path("splits/test.txt"))
        self.assertEqual(dataset.resolve_sample.call_args_list[0].args[0], Path("test/RGB"))
        self.assertEqual(dataset.resolve_sample.call_args_list[1].args[0], Path("test/TIR"))

    def test_paired_size_mismatch_fails(self):
        dataset = ModuleType("data.dataset")
        dataset.read_manifest = Mock(return_value=["sample"])
        dataset.resolve_sample = Mock(return_value=Path("sample.png"))
        package = ModuleType("data")
        package.__path__ = []
        images = [MagicMock(), MagicMock()]
        images[0].__enter__.return_value.size = (640, 512)
        images[1].__enter__.return_value.size = (320, 256)
        config = {"data": {"split_dir": "splits", "rgb_dir": "RGB", "sar_dir": "TIR"}}
        with patch.dict(sys.modules, {"data": package, "data.dataset": dataset}), \
             patch("PIL.Image.open", side_effect=images), self.assertRaisesRegex(ValueError, "sizes differ"):
            self.namespace["resolve_input_size"](config, "test")

    def test_cli_per_gpu_batch_and_size_validation(self):
        with patch.object(sys, "argv", ["profile_model.py", "--batch-size", "2"]):
            args = self.namespace["parse_args"]()
        self.assertEqual(args.batch_size, 2)
        self.assertIsNone(args.height)
        for arguments in (("--height", "512"), ("--batch-size", "0"),
                          ("--checkpoint", "file.pt", "--random-weights")):
            with self.subTest(arguments=arguments), patch.object(sys, "argv", ["profile_model.py", *arguments]), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.namespace["parse_args"]()


if __name__ == "__main__":
    unittest.main()
