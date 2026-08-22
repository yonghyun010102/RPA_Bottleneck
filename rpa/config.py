"""Configuration loading and strict role override parsing."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .paths import resource_root

PROJECT_ROOT = resource_root()
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.json"


@dataclass(frozen=True)
class RoleConfig:
    """Backend selection for one model role."""

    backend: str
    model: str
    device: str = "auto"

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> RoleConfig:
        """Validate and construct one role configuration mapping."""

        backend = str(value.get("backend", ""))
        if backend not in {"gpu", "openrouter"}:
            raise ValueError(f"unsupported backend {backend!r}")
        model = str(value.get("model", "")).strip()
        if not model:
            raise ValueError("model ID cannot be empty")
        return cls(backend=backend, model=model, device=str(value.get("device", "auto")))


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load the repository default configuration or a compatible JSON file."""

    source = path or DEFAULT_CONFIG_PATH
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("roles"), dict):
        raise ValueError(f"invalid RPA configuration: {source}")
    return value


def parse_assignment(value: str, option: str) -> tuple[str, str]:
    """Parse one ``ROLE=VALUE`` command-line assignment."""

    role, separator, selected = value.partition("=")
    if not separator or not role.strip() or not selected.strip():
        raise ValueError(f"{option} expects ROLE=VALUE, got {value!r}")
    return role.strip(), selected.strip()


def apply_role_overrides(
    config: Mapping[str, Any],
    *,
    allowed_roles: Iterable[str],
    backends: Iterable[str] = (),
    models: Iterable[str] = (),
    devices: Iterable[str] = (),
) -> dict[str, Any]:
    """Apply validated CLI role overrides without mutating the input mapping."""

    updated = copy.deepcopy(dict(config))
    roles = updated.setdefault("roles", {})
    allowed = set(allowed_roles)
    for option, assignments, field in (
        ("--backend", backends, "backend"),
        ("--model", models, "model"),
        ("--device", devices, "device"),
    ):
        for assignment in assignments:
            role, value = parse_assignment(assignment, option)
            if role not in allowed:
                valid = ", ".join(sorted(allowed))
                raise ValueError(f"role {role!r} is not valid here; expected: {valid}")
            if role not in roles:
                raise ValueError(f"role {role!r} has no default configuration")
            if field == "backend" and value not in {"gpu", "openrouter"}:
                raise ValueError(f"unsupported backend {value!r} for role {role!r}")
            roles[role][field] = value
    for role in allowed:
        if role in roles:
            RoleConfig.from_mapping(roles[role])
    return updated


def role_config(config: Mapping[str, Any], role: str) -> RoleConfig:
    """Return one validated role configuration."""

    roles = config.get("roles", {})
    if not isinstance(roles, Mapping) or role not in roles:
        raise KeyError(f"missing role configuration: {role}")
    value = roles[role]
    if not isinstance(value, Mapping):
        raise ValueError(f"invalid role configuration: {role}")
    return RoleConfig.from_mapping(value)
