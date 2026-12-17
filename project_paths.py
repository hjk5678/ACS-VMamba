"""Shared server paths; importing this module does not require PyTorch."""

from __future__ import annotations

import os
from pathlib import Path


def get_project_root() -> Path:
    configured = os.environ.get("ACMMAMBA_PROJECT_ROOT")
    return Path(configured).expanduser().resolve() if configured else Path(__file__).resolve().parent


def get_data_root() -> Path:
    configured = os.environ.get("ACMMAMBA_DATA_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    project = get_project_root()
    if project.as_posix() == "/opt/data/private/HJK/ACMMamba":
        return project.parent / "data"
    return project / "data"


def resolve_config_paths(value):
    """Expand the two project tokens, preserving explicit paths and other values."""
    roots = {
        "${PROJECT_ROOT}": str(get_project_root()),
        "${DATA_ROOT}": str(get_data_root()),
    }

    def resolve(item):
        if isinstance(item, dict):
            return {key: resolve(child) for key, child in item.items()}
        if isinstance(item, list):
            return [resolve(child) for child in item]
        if isinstance(item, str):
            for token, root in roots.items():
                item = item.replace(token, root)
        return item

    return resolve(value)


if __name__ == "__main__":
    print(f"PROJECT_ROOT={get_project_root()}")
    print(f"DATA_ROOT={get_data_root()}")
