"""Build the official VMamba oflex kernel in an existing CUDA PyTorch environment."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_REPOSITORY = "https://github.com/MzeroMiko/VMamba.git"
MIRROR = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"


def source_fingerprint(source):
    """Hash source paths and contents, excluding generated build products."""
    digest = hashlib.sha256()
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if any(part in {"build", "dist", ".git", "__pycache__"} or part.endswith(".egg-info")
               for part in relative.parts):
            continue
        if path.is_file() and path.suffix in {".py", ".cu", ".cuh", ".cpp", ".h", ".hpp"}:
            digest.update(relative.as_posix().encode("utf-8") + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def acquire_source(source, cache, revision, repository, run, no_download=False):
    if source.exists():
        if not (source / "setup.py").is_file() or not (source / "csrc").is_dir():
            raise RuntimeError(f"Incomplete kernel source: {source}; setup.py and csrc/ are required. "
                               "Existing files will not be overwritten.")
        return
    if no_download:
        raise RuntimeError(f"Kernel source missing: {source}. Supply --source /path/to/selective_scan.")
    if not shutil.which("git"):
        raise RuntimeError("git is required to fetch missing source; alternatively supply --source.")
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", repository, str(cache)])
    if not (cache / ".git").is_dir():
        raise RuntimeError(f"Source cache is not a Git checkout: {cache}")
    # Fetch an explicit ref so the recorded commit can be reused for reproduction.
    run(["git", "-C", str(cache), "fetch", "--depth", "1", "origin", revision])
    run(["git", "-C", str(cache), "sparse-checkout", "set", "kernels/selective_scan"])
    run(["git", "-C", str(cache), "checkout", "--detach", "FETCH_HEAD"])
    upstream = cache / "kernels/selective_scan"
    if not (upstream / "setup.py").is_file() or not (upstream / "csrc").is_dir():
        raise RuntimeError(f"Selected VMamba revision lacks the expected kernel source: {revision}")
    source.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(upstream, source)
    for name in ("LICENSE", "LICENSE.txt", "LICENSE.md"):
        if (cache / name).is_file():
            shutil.copy2(cache / name, source / ("VMamba_" + name))
    commit = run(["git", "-C", str(cache), "rev-parse", "HEAD"]).strip().splitlines()[-1]
    (source / ".vmamba-upstream-commit").write_text(commit + "\n", encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=os.environ.get("PYTHON_BIN", sys.executable),
                        help="Target environment's Python; default: current interpreter.")
    parser.add_argument("--source", type=Path, default=Path(os.environ.get(
        "ACMMAMBA_SCAN_SOURCE", str(ROOT / "kernels/selective_scan"))))
    parser.add_argument("--jobs", type=int, default=os.environ.get("MAX_JOBS", "2"))
    parser.add_argument("--index-url", default=os.environ.get("ACMMAMBA_PYPI_INDEX_URL", MIRROR))
    parser.add_argument("--ref", default=os.environ.get("VMAMBA_REF", "main"),
                        help="Official Git commit/tag/branch used only when local source is missing.")
    parser.add_argument("--no-download", action="store_true", help="Require existing local source.")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs / MAX_JOBS must be positive.")
    return args


def install(args):
    if platform.system() != "Linux":
        raise RuntimeError("Run on Linux in a CUDA GPU session, after activating the PyTorch environment.")
    interpreter = shutil.which(args.python)
    if not interpreter:
        raise RuntimeError(f"Python executable not found: {args.python}")
    source = args.source.expanduser().resolve()
    env = dict(os.environ, PYTHONNOUSERSITE="1", MAX_JOBS=str(args.jobs), PIP_INDEX_URL=args.index_url)
    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    identifier = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    log_path = log_dir / f"install_vmamba_{identifier}.log"
    report_path = log_dir / f"vmamba_build_{identifier}.json"
    print(f"Build log: {log_path}", flush=True)
    with log_path.open("x", encoding="utf-8") as log:
        def run(command):
            display = subprocess.list2cmdline([str(arg) for arg in command])
            print(f"\n$ {display}", flush=True)
            log.write(f"\n$ {display}\n")
            log.flush()
            output = []
            with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                  errors="replace", bufsize=1) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                    output.append(line)
                code = process.wait()
            if code:
                raise RuntimeError(f"Command failed (exit {code}). See {log_path}")
            return "".join(output)

        # Do not silently install/replace PyTorch or change system CUDA/drivers.
        run([interpreter, "-c", "import sys,torch; print('Python:',sys.executable); "
             "print('PyTorch:',torch.__version__,'CUDA:',torch.version.cuda); "
             "assert torch.version.cuda and torch.cuda.is_available(), 'CUDA-enabled PyTorch and a visible GPU are required'; "
             "print('GPU:',torch.cuda.get_device_name(0))"])
        compiler = env.get("CXX", "g++")
        if not shutil.which(compiler):
            raise RuntimeError(f"C++ compiler not found: {compiler}. Install g++ or set CXX.")
        compiler_version = run([compiler, "--version"]).strip()
        run([interpreter, "-m", "pip", "install", "setuptools", "wheel", "packaging", "ninja", "einops",
             "--index-url", args.index_url])
        detected = run([interpreter, "-c", "from torch.utils.cpp_extension import CUDA_HOME; print(CUDA_HOME or '')"])
        cuda_home = Path(detected.strip().splitlines()[-1]) if detected.strip() else None
        if cuda_home is None or not (cuda_home / "bin/nvcc").is_file():
            raise RuntimeError("CUDA Toolkit/nvcc not found. Set CUDA_HOME=/path/to/cuda and rerun.")
        env["CUDA_HOME"] = str(cuda_home)
        env["PATH"] = str(cuda_home / "bin") + os.pathsep + env.get("PATH", "")
        nvcc_version = run([str(cuda_home / "bin/nvcc"), "--version"]).strip()
        # Fail early on a major CUDA mismatch rather than building against the wrong runtime.
        run([interpreter, "-c", "import re,subprocess,torch; from torch.utils.cpp_extension import CUDA_HOME; "
             "version=re.search(r'release (\\d+\\.\\d+)',subprocess.check_output([CUDA_HOME+'/bin/nvcc','--version'],text=True)).group(1); "
             "assert version.split('.')[0]==torch.version.cuda.split('.')[0], 'CUDA toolkit/PyTorch major versions differ'; "
             "print('Toolkit:',version,'PyTorch runtime:',torch.version.cuda)"])
        cache_root = Path(env.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
        cache = cache_root / "acmmamba/VMamba"
        acquire_source(source, cache, args.ref, OFFICIAL_REPOSITORY, run, args.no_download)
        fingerprint = source_fingerprint(source)
        run([interpreter, "-m", "pip", "install", "--verbose", "--no-build-isolation", "--no-deps",
             "--no-cache-dir", "--force-reinstall", str(source)])
        # This check only imports torch + the extension, not timm/fvcore/model code.
        run([interpreter, str(ROOT / "tools/check_selective_scan.py"), "--kernel-only"])
        metadata = run([interpreter, "-c", "import json,sys,torch,selective_scan_cuda_oflex as kernel; "
                        "from importlib.metadata import version; "
                        "print(json.dumps(dict(python=sys.executable,python_version=sys.version,torch=torch.__version__,"
                        "torch_cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),"
                        "gpu_capability=torch.cuda.get_device_capability(0),extension=kernel.__file__,"
                        "cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI),"
                        "build_dependencies={name:version(name) for name in ('setuptools','wheel','packaging','ninja','einops')})))"])
        report = json.loads(metadata.strip().splitlines()[-1])
        commit_path = source / ".vmamba-upstream-commit"
        report.update(source=str(source), source_sha256=fingerprint, max_jobs=args.jobs,
                      cuda_home=str(cuda_home), nvcc_version=nvcc_version, compiler_version=compiler_version,
                      upstream_commit=commit_path.read_text(encoding="utf-8").strip() if commit_path.is_file() else None,
                      index_url=args.index_url, log=str(log_path), kernel_forward_backward_check="passed")
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nVMamba oflex installation and forward/backward verification succeeded.\n"
              f"Environment: {interpreter}\nBuild report: {report_path}\nBuild log: {log_path}", flush=True)


def main():
    args = parse_args()
    try:
        install(args)
    except (RuntimeError, OSError) as error:
        raise SystemExit(f"VMamba installation failed: {error}") from error


if __name__ == "__main__":
    main()
