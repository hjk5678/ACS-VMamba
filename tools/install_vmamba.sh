#!/usr/bin/env bash
# Compile into the caller's Python environment, from any working directory.
if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
    echo "Usage: bash tools/install_vmamba.sh [options] (do not source this file)" >&2
    return 2
fi
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON_BIN:-python}" "${SCRIPT_DIR}/install_vmamba.py" "$@"
