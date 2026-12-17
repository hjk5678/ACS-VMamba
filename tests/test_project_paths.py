"""Path switching checks that run without CUDA or PyTorch."""

import ast
import copy
import os
from pathlib import Path, PurePosixPath
import unittest
from unittest.mock import patch

import yaml

import project_paths


ROOT = Path(__file__).resolve().parents[1]


class ProjectPathsTests(unittest.TestCase):
    def test_auto_data_layouts(self):
        for project, data in (
            ("/opt/data/private/HJK/ACMMamba", "/opt/data/private/HJK/data"),
            ("/data/BUAS/HJK/ACMMamba", "/data/BUAS/HJK/ACMMamba/data"),
            ("/workspace/ACMMamba", "/workspace/ACMMamba/data"),
        ):
            with self.subTest(project=project), patch.dict(os.environ, {}, clear=True), patch.object(
                project_paths, "get_project_root", return_value=PurePosixPath(project)
            ):
                self.assertEqual(project_paths.get_data_root().as_posix(), data)

    def test_environment_overrides(self):
        project, data = ROOT / "custom project", ROOT / "custom data"
        with patch.dict(os.environ, {
            "ACMMAMBA_PROJECT_ROOT": str(project),
            "ACMMAMBA_DATA_ROOT": str(data),
        }, clear=True):
            self.assertEqual(project_paths.get_project_root(), project.resolve())
            self.assertEqual(project_paths.get_data_root(), data.resolve())

    def test_default_project_is_code_location(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(project_paths.get_project_root(), ROOT)

    def test_all_configs_on_both_servers(self):
        for project, data in (
            ("/opt/data/private/HJK/ACMMamba", "/opt/data/private/HJK/data"),
            ("/data/BUAS/HJK/ACMMamba", "/data/BUAS/HJK/ACMMamba/data"),
        ):
            with patch.object(project_paths, "get_project_root", return_value=PurePosixPath(project)), patch.object(
                project_paths, "get_data_root", return_value=PurePosixPath(data)
            ):
                for path in ROOT.joinpath("configs").rglob("*.yaml"):
                    with self.subTest(server=project, config=path.name):
                        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
                        before = copy.deepcopy(raw)
                        resolved = project_paths.resolve_config_paths(raw)
                        self.assertEqual(raw, before)
                        for key in ("log_dir", "checkpoint_dir"):
                            self.assertTrue(resolved[key].startswith(project + "/"))
                        for key, value in resolved["data"].items():
                            if key.endswith("_dir"):
                                self.assertTrue(value.startswith(data + "/"))
                        for key in ("model", "train", "optimizer", "loss"):
                            self.assertEqual(resolved[key], raw[key])

    def test_explicit_paths_and_nested_values_are_preserved(self):
        raw = {"resume": "/archive/model.pt", "items": [None, 3, True, "${DATA_ROOT}/test"]}
        resolved = project_paths.resolve_config_paths(raw)
        self.assertEqual(resolved["resume"], raw["resume"])
        self.assertEqual(resolved["items"][:3], raw["items"][:3])
        self.assertEqual(resolved["items"][3], str(project_paths.get_data_root()) + "/test")

    def test_runtime_config_readers_expand_paths(self):
        # Execute the real lightweight loader functions without importing GPU modules.
        for name in ("train.py", "infer.py"):
            with self.subTest(entrypoint=name):
                tree = ast.parse(ROOT.joinpath(name).read_text(encoding="utf-8"))
                loader = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "load_config")
                loader.returns = None
                for arg in loader.args.args:
                    arg.annotation = None
                namespace = {"yaml": yaml, "resolve_config_paths": project_paths.resolve_config_paths}
                exec(compile(ast.Module(body=[loader], type_ignores=[]), name, "exec"), namespace)
                result = namespace["load_config"](ROOT / "configs/train_kust4k_soft4_self_cross_vss_adaptors_2222_cihg34_mlfm_rhdb2_100e.yaml")
                self.assertNotIn("${", result["data"]["rgb_dir"])
                self.assertNotIn("${", result["log_dir"])


if __name__ == "__main__":
    unittest.main()
