"""Parsing helpers for assigning benchmark roles to model backends."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .base import BackendConfigurationError, BackendKind

_ROLE_PATTERN = re.compile(r"^[a-z][a-z0-9_-]*$")
_BACKEND_ALIASES: Mapping[str, BackendKind] = {
    "gpu": "gpu",
    "openrouter": "openrouter",
    "api": "openrouter",
}


@dataclass(frozen=True)
class BackendSpec:
    """A backend kind paired with an exact provider model identifier."""

    kind: BackendKind
    model: str


@dataclass(frozen=True)
class RoleSpec:
    """A concrete backend assignment for one benchmark role."""

    role: str
    backend: BackendSpec


def parse_backend_spec(value: str) -> BackendSpec:
    """Parse ``BACKEND:MODEL`` (for example, ``gpu:org/model``)."""

    if not isinstance(value, str) or ":" not in value:
        raise BackendConfigurationError("Backend specifications must use the form BACKEND:MODEL.")
    raw_kind, model = value.split(":", 1)
    kind = _BACKEND_ALIASES.get(raw_kind.strip().lower())
    model = model.strip()
    if kind is None:
        choices = ", ".join(sorted(_BACKEND_ALIASES))
        raise BackendConfigurationError(
            f"Unknown backend {raw_kind.strip()!r}; choose one of: {choices}."
        )
    if not model:
        raise BackendConfigurationError("A model identifier must not be empty.")
    return BackendSpec(kind=kind, model=model)


def parse_role_spec(value: str) -> RoleSpec:
    """Parse ``ROLE=BACKEND:MODEL`` into a typed assignment."""

    if not isinstance(value, str) or "=" not in value:
        raise BackendConfigurationError("Role specifications must use the form ROLE=BACKEND:MODEL.")
    raw_role, raw_backend = value.split("=", 1)
    role = raw_role.strip().lower()
    if not _ROLE_PATTERN.fullmatch(role):
        raise BackendConfigurationError(
            "Role names must start with a letter and contain only lowercase "
            "letters, digits, '_' or '-'."
        )
    return RoleSpec(role=role, backend=parse_backend_spec(raw_backend.strip()))


def parse_role_specs(
    values: Iterable[str],
    *,
    defaults: Mapping[str, BackendSpec] | None = None,
) -> dict[str, BackendSpec]:
    """Apply unique CLI role overrides to an optional defaults mapping."""

    result: dict[str, BackendSpec] = dict(defaults or {})
    seen = set()
    for value in values:
        parsed = parse_role_spec(value)
        if parsed.role in seen:
            raise BackendConfigurationError(f"Role {parsed.role!r} was specified more than once.")
        seen.add(parsed.role)
        result[parsed.role] = parsed.backend
    return result


def default_role_specs(models: Mapping[str, str]) -> dict[str, BackendSpec]:
    """Build the paper's default assignment: actor on GPU, all others on API."""

    result: dict[str, BackendSpec] = {}
    for raw_role, raw_model in models.items():
        role = raw_role.strip().lower()
        if not _ROLE_PATTERN.fullmatch(role):
            raise BackendConfigurationError(f"Invalid role name {raw_role!r}.")
        model = raw_model.strip()
        if not model:
            raise BackendConfigurationError(
                f"Model identifier for role {role!r} must not be empty."
            )
        kind: BackendKind = "gpu" if role == "actor" else "openrouter"
        result[role] = BackendSpec(kind=kind, model=model)
    return result
