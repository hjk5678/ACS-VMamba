#!/usr/bin/env bash
# Run on the Linux GPU server; installs into a Conda prefix under .venvs.
if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
    echo "Usage: bash tools/setup_server_env.sh (do not source this file)" >&2
    return 2
fi
set -euo pipefail

if [[ $# -ne 0 ]]; then
    echo "Usage: bash tools/setup_server_env.sh" >&2
    echo "Overrides: ACMMAMBA_CONDA_ROOT, ACMMAMBA_ENV_PREFIX, ACMMAMBA_CONDA_CHANNEL," >&2
    echo "ACMMAMBA_PYPI_INDEX_URL, ACMMAMBA_TORCH_INDEX_URL, ACMMAMBA_SCAN_SOURCE, CUDA_HOME, MAX_JOBS" >&2
    exit 2
fi

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export ACMMAMBA_CONDA_ROOT="${ACMMAMBA_CONDA_ROOT:-/opt/data/private/HJK/tools/miniconda3}"
export ACMMAMBA_ENV_PREFIX="${ACMMAMBA_ENV_PREFIX:-/opt/data/private/HJK/.venvs/acmmamba}"
SELECTIVE_SCAN_SOURCE="${ACMMAMBA_SCAN_SOURCE:-${PROJECT_ROOT}/kernels/selective_scan}"
export PYTHONNOUSERSITE=1
export MAX_JOBS="${MAX_JOBS:-4}"
# Prefer domestic mirrors; each source can be overridden explicitly.
CONDA_CHANNEL="${ACMMAMBA_CONDA_CHANNEL:-https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge}"
export PIP_INDEX_URL="${ACMMAMBA_PYPI_INDEX_URL:-https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple}"
TORCH_INDEX_URL="${ACMMAMBA_TORCH_INDEX_URL:-https://mirror.sjtu.edu.cn/pytorch-wheels/cu126/}"

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "Run this script on the Linux GPU server." >&2
    exit 1
fi
if [[ ! -x "${ACMMAMBA_CONDA_ROOT}/bin/conda" || ! -f "${ACMMAMBA_CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
    echo "Miniconda not found: ${ACMMAMBA_CONDA_ROOT}" >&2
    exit 1
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="${CUDA_HOME}/bin:${PATH}"
fi
for program in g++ nvcc; do
    if ! command -v "${program}" >/dev/null 2>&1; then
        echo "Required command not found: ${program}. Load the CUDA toolkit/compiler first." >&2
        exit 1
    fi
done
nvcc --version

if [[ ! -d "${ACMMAMBA_ENV_PREFIX}" ]]; then
    mkdir -p "$(dirname -- "${ACMMAMBA_ENV_PREFIX}")"
    "${ACMMAMBA_CONDA_ROOT}/bin/conda" create --prefix "${ACMMAMBA_ENV_PREFIX}" \
        --override-channels -c "${CONDA_CHANNEL}" python=3.10 pip -y
elif [[ ! -f "${ACMMAMBA_ENV_PREFIX}/conda-meta/history" || ! -x "${ACMMAMBA_ENV_PREFIX}/bin/python" ]]; then
    echo "Target directory exists but is not a Conda environment: ${ACMMAMBA_ENV_PREFIX}" >&2
    exit 1
fi

source "${PROJECT_ROOT}/tools/activate_env.sh"
python - <<'PY'
import sys
if sys.version_info[:2] != (3, 10):
    raise SystemExit(f"Expected Python 3.10 in the target environment, got {sys.version}")
print("Python:", sys.executable)
PY

python -m pip install --upgrade pip
# Build metadata for CUDA extensions imports torch, packaging and wheel.
python -m pip install setuptools wheel packaging ninja einops
python -m pip install torch==2.6.0+cu126 torchvision==0.21.0+cu126 \
    --index-url "${TORCH_INDEX_URL}" --extra-index-url "${PIP_INDEX_URL}"
python - <<'PY'
import torch
from torch.utils.cpp_extension import CUDA_HOME
print("PyTorch:", torch.__version__, "CUDA runtime:", torch.version.cuda)
print("CUDA toolkit:", CUDA_HOME)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Run in a GPU session with a compatible NVIDIA driver.")
if CUDA_HOME is None:
    raise SystemExit("CUDA toolkit not found. Set CUDA_HOME to the toolkit directory and rerun.")
print("GPU:", torch.cuda.get_device_name(0))
x = torch.randn(32, 32, device="cuda")
(x @ x).sum().item()
PY
# The official local selective-scan extension replaces the mamba-ssm dependency.
python -m pip install --no-build-isolation -r "${PROJECT_ROOT}/requirements.txt"

# Share the portable operator installer with all other reproduction environments.
bash "${PROJECT_ROOT}/tools/install_vmamba.sh" --source "${SELECTIVE_SCAN_SOURCE}"
python -m pip check
python - <<'PY'
import torch
import selective_scan_cuda_oflex
import train
print("CUDA scan imports and training entrypoint: OK")
print("GPU:", torch.cuda.get_device_name(0))
PY
python tools/check_selective_scan.py
python project_paths.py
mkdir -p "${PROJECT_ROOT}/logs"
python -m pip freeze > "${PROJECT_ROOT}/logs/server_requirements.txt"
printf 'SOURCE=%s\n' "${SELECTIVE_SCAN_SOURCE}" > "${PROJECT_ROOT}/logs/selective_scan_source.txt"
sha256sum "${SELECTIVE_SCAN_SOURCE}/setup.py" >> "${PROJECT_ROOT}/logs/selective_scan_source.txt"
printf '\nEnvironment ready. Activate in your terminal with:\nsource "%s/tools/activate_env.sh"\n' "${PROJECT_ROOT}"
