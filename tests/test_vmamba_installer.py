"""Exercise source safety and installer control flow without building CUDA code."""

import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("vmamba_installer", ROOT / "tools/install_vmamba.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class VmambaInstallerTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "tmp"
        scratch.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="vmamba_install_test_", dir=scratch)
        self.root = Path(self.temporary.name).resolve()
        # TemporaryDirectory's recursive cleanup is restricted to the workspace.
        self.root.relative_to(ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.source = self.root / "kernels/selective_scan"
        self.cache = self.root / "cache/VMamba"

    def make_source(self, source):
        (source / "csrc").mkdir(parents=True)
        (source / "setup.py").write_text("# setup\n", encoding="utf-8")
        (source / "csrc/kernel.cu").write_text("// kernel\n", encoding="utf-8")

    def test_local_source_is_reused_without_git(self):
        self.make_source(self.source)
        run = Mock()
        installer.acquire_source(self.source, self.cache, "main", installer.OFFICIAL_REPOSITORY, run)
        run.assert_not_called()

    def test_incomplete_existing_source_is_never_overwritten(self):
        self.source.mkdir(parents=True)
        sentinel = self.source / "user_file.txt"
        sentinel.write_text("keep me", encoding="utf-8")
        run = Mock()
        with self.assertRaisesRegex(RuntimeError, "will not be overwritten"):
            installer.acquire_source(self.source, self.cache, "main", installer.OFFICIAL_REPOSITORY, run)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep me")
        run.assert_not_called()

    def test_no_download_reports_missing_source(self):
        run = Mock()
        with self.assertRaisesRegex(RuntimeError, "Kernel source missing"):
            installer.acquire_source(self.source, self.cache, "main", installer.OFFICIAL_REPOSITORY,
                                     run, no_download=True)
        run.assert_not_called()
        self.assertFalse(self.source.exists())

    def test_download_records_commit_and_preserves_license(self):
        commands = []

        def run(command):
            commands.append(command)
            if command[1] == "clone":
                (self.cache / ".git").mkdir(parents=True)
                self.make_source(self.cache / "kernels/selective_scan")
                (self.cache / "LICENSE").write_text("upstream license", encoding="utf-8")
            return "a" * 40 + "\n" if "rev-parse" in command else ""

        with patch.object(installer.shutil, "which", return_value="git"):
            installer.acquire_source(self.source, self.cache, "fixed-revision",
                                     installer.OFFICIAL_REPOSITORY, run)
        self.assertTrue((self.source / "csrc/kernel.cu").is_file())
        self.assertEqual((self.source / "VMamba_LICENSE").read_text(), "upstream license")
        self.assertEqual((self.source / ".vmamba-upstream-commit").read_text().strip(), "a" * 40)
        self.assertTrue(any(command[-1] == "fixed-revision" and "fetch" in command for command in commands))

    def test_fingerprint_tracks_source_but_not_build_products(self):
        self.make_source(self.source)
        before = installer.source_fingerprint(self.source)
        (self.source / "build").mkdir()
        (self.source / "build/generated.cpp").write_text("generated", encoding="utf-8")
        self.assertEqual(before, installer.source_fingerprint(self.source))
        (self.source / "csrc/kernel.cu").write_text("// changed\n", encoding="utf-8")
        self.assertNotEqual(before, installer.source_fingerprint(self.source))

    def test_complete_pipeline_uses_target_python_and_checks_kernel(self):
        self.make_source(self.source)
        cuda = self.root / "cuda"
        (cuda / "bin").mkdir(parents=True)
        (cuda / "bin/nvcc").write_text("fake nvcc", encoding="utf-8")
        commands = []
        environments = []

        class Process:
            def __init__(self, command, **kwargs):
                commands.append(command)
                environments.append(kwargs["env"].copy())
                output = ""
                if "-c" in command and "print(CUDA_HOME or '')" in command[-1]:
                    output = str(cuda) + "\n"
                elif "-c" in command and "extension=kernel.__file__" in command[-1]:
                    output = json.dumps({"python": "target-python", "extension": "kernel.so"}) + "\n"
                self.stdout = io.StringIO(output)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.stdout.close()

            def wait(self):
                return 0

        args = installer.parse_args(["--python", "target-python", "--source", str(self.source), "--jobs", "3"])
        with patch.object(installer, "ROOT", self.root), \
             patch.object(installer.platform, "system", return_value="Linux"), \
             patch.object(installer.shutil, "which", side_effect=lambda program: program), \
             patch.object(installer.subprocess, "Popen", Process), redirect_stdout(io.StringIO()):
            installer.install(args)
        builds = [command for command in commands if "--force-reinstall" in command]
        self.assertEqual(len(builds), 1)
        self.assertEqual(builds[0][0], "target-python")
        self.assertIn("--no-deps", builds[0])
        self.assertIn("--no-build-isolation", builds[0])
        self.assertTrue(any(command[-1] == "--kernel-only" for command in commands))
        self.assertTrue(all(env["MAX_JOBS"] == "3" for env in environments))
        self.assertTrue(all(env["PIP_INDEX_URL"] == args.index_url for env in environments))
        reports = list((self.root / "logs").glob("vmamba_build_*.json"))
        self.assertEqual(len(reports), 1)
        report = json.loads(reports[0].read_text(encoding="utf-8"))
        self.assertEqual(report["kernel_forward_backward_check"], "passed")
        self.assertEqual(report["source_sha256"], installer.source_fingerprint(self.source))

    def test_failed_preflight_does_not_install_dependencies(self):
        commands = []

        class FailedProcess:
            def __init__(self, command, **kwargs):
                commands.append(command)
                self.stdout = io.StringIO("CUDA unavailable\n")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.stdout.close()

            def wait(self):
                return 1

        args = installer.parse_args(["--source", str(self.source)])
        with patch.object(installer, "ROOT", self.root), \
             patch.object(installer.platform, "system", return_value="Linux"), \
             patch.object(installer.shutil, "which", return_value="python"), \
             patch.object(installer.subprocess, "Popen", FailedProcess), \
             redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "Command failed"):
            installer.install(args)
        self.assertEqual(len(commands), 1)
        self.assertNotIn("pip", commands[0])
        self.assertFalse(list((self.root / "logs").glob("vmamba_build_*.json")))

    def test_non_linux_fails_before_any_process(self):
        with patch.object(installer.platform, "system", return_value="Windows"), \
             patch.object(installer.subprocess, "Popen") as process, \
             self.assertRaisesRegex(RuntimeError, "Run on Linux"):
            installer.install(installer.parse_args([]))
        process.assert_not_called()


if __name__ == "__main__":
    unittest.main()
