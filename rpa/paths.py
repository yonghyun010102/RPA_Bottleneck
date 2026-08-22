"""Locate checkout resources and writable output paths after installation."""

from __future__ import annotations

import os
import site
import sys
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1]
INSTALLED_RESOURCE_ROOT = Path(sys.prefix) / "share" / "rpa"
USER_RESOURCE_ROOT = Path(site.getuserbase()) / "share" / "rpa"


def resource_root() -> Path:
    """Return the source checkout or installed shared-data directory."""

    override = os.environ.get("RPA_RESOURCE_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    if (SOURCE_ROOT / "configs" / "default.json").is_file():
        return SOURCE_ROOT
    for candidate in (INSTALLED_RESOURCE_ROOT, USER_RESOURCE_ROOT):
        if (candidate / "configs" / "default.json").is_file():
            return candidate
    return SOURCE_ROOT


def default_outputs_root() -> Path:
    """Return a writable default while preserving checkout-local outputs."""

    override = os.environ.get("RPA_OUTPUTS_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    root = resource_root()
    if root == SOURCE_ROOT:
        return root / "outputs"
    return Path.cwd() / "outputs"
