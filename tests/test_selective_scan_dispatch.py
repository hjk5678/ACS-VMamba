"""Exercise the actual scan dispatch functions without CUDA or PyTorch imports."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


SOURCE = Path(__file__).resolve().parents[1] / "vmamba.py"


class SelectiveScanDispatchTests(unittest.TestCase):
    def setUp(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in ("_select_scan_backend", "selective_scan_fn")]
        for function in functions:
            function.returns = None
            for argument in function.args.args:
                argument.annotation = None
        self.cuda_scan, self.torch_scan = Mock(), Mock()
        self.namespace = {
            "WITH_SELECTIVESCAN_OFLEX": True,
            "WITH_SELECTIVESCAN_MAMBA": False,
            "SelectiveScanCuda": SimpleNamespace(apply=self.cuda_scan),
            "selective_scan_torch": self.torch_scan,
        }
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), "exec"), self.namespace)
        self.select = self.namespace["_select_scan_backend"]

    def test_auto_backend_matrix(self):
        for oflex in (False, True):
            for mamba in (False, True):
                self.namespace.update(WITH_SELECTIVESCAN_OFLEX=oflex, WITH_SELECTIVESCAN_MAMBA=mamba)
                with self.subTest(oflex=oflex, mamba=mamba):
                    expected = "oflex" if oflex else "mamba" if mamba else "torch"
                    self.assertEqual(self.select(None, True), expected)
                    self.assertEqual(self.select(None, False), "torch")

    def test_explicit_backend_respects_choice(self):
        self.namespace["WITH_SELECTIVESCAN_MAMBA"] = True
        for backend in ("torch", "oflex", "mamba"):
            self.assertEqual(self.select(backend, True), backend)

    def test_explicit_missing_extension_is_not_silently_ignored(self):
        with self.assertRaisesRegex(RuntimeError, "selective_scan_cuda"):
            self.select("mamba", True)
        self.namespace["WITH_SELECTIVESCAN_OFLEX"] = False
        with self.assertRaisesRegex(RuntimeError, "selective_scan_cuda_oflex"):
            self.select("oflex", True)

    def test_explicit_cuda_backend_rejects_cpu(self):
        for backend in ("mamba", "oflex"):
            with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
                self.select(backend, False)

    def test_invalid_backend(self):
        with self.assertRaises(ValueError):
            self.select("typo", True)

    def test_oflex_only_install_dispatches_to_cuda_and_preserves_arguments(self):
        values = (SimpleNamespace(is_cuda=True),) + tuple(object() for _ in range(6))
        result = self.namespace["selective_scan_fn"](*values, delta_softplus=False, oflex=False)
        self.assertIs(result, self.cuda_scan.return_value)
        self.cuda_scan.assert_called_once_with(*values, False, False, "oflex")
        self.torch_scan.assert_not_called()

    def test_cpu_and_explicit_torch_dispatch(self):
        for is_cuda, backend in ((False, None), (True, "torch")):
            with self.subTest(is_cuda=is_cuda, backend=backend):
                self.torch_scan.reset_mock()
                self.namespace["selective_scan_fn"](SimpleNamespace(is_cuda=is_cuda), 1, 2, 3, 4, backend=backend)
                self.assertEqual(self.torch_scan.call_args.args[-1], "torch")
        self.cuda_scan.assert_not_called()


if __name__ == "__main__":
    unittest.main()
