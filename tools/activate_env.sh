#!/usr/bin/env bash
# Source this file to activate the environment in the current terminal.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    echo "Usage: source tools/activate_env.sh" >&2
    exit 2
fi

acmmamba_activate_env() {
    local conda_root env_prefix script_dir
    conda_root="${ACMMAMBA_CONDA_ROOT:-/opt/data/private/HJK/tools/miniconda3}"
    env_prefix="${ACMMAMBA_ENV_PREFIX:-/opt/data/private/HJK/.venvs/acmmamba}"
    script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || return
    if [[ ! -f "${conda_root}/etc/profile.d/conda.sh" ]]; then
        echo "Conda initialization script not found: ${conda_root}/etc/profile.d/conda.sh" >&2
        return 1
    fi
    if [[ ! -f "${env_prefix}/conda-meta/history" || ! -x "${env_prefix}/bin/python" ]]; then
        echo "Environment not found: ${env_prefix}. Run bash tools/setup_server_env.sh first." >&2
        return 1
    fi
    source "${conda_root}/etc/profile.d/conda.sh" || return
    conda activate "${env_prefix}" || return
    cd -- "${script_dir}/.." || return
    export ACMMAMBA_PROJECT_ROOT="$PWD"
    export PYTHONNOUSERSITE=1
    export PYTHON_BIN="${CONDA_PREFIX}/bin/python"
    local data_root
    data_root="$("${PYTHON_BIN}" -c 'from project_paths import get_data_root; print(get_data_root())')" || return
    export ACMMAMBA_DATA_ROOT="${data_root}"
    printf 'PROJECT_ROOT=%s\nDATA_ROOT=%s\n' "${ACMMAMBA_PROJECT_ROOT}" "${ACMMAMBA_DATA_ROOT}"
    printf 'CONDA_PREFIX=%s\nPYTHON_BIN=%s\n' "${CONDA_PREFIX}" "${PYTHON_BIN}"
}

if acmmamba_activate_env "$@"; then
    unset -f acmmamba_activate_env
else
    unset -f acmmamba_activate_env
    return 1
fi
