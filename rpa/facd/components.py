"""FACD component parsing and backend compatibility validation."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

from .errors import FACDConfigurationError


class FACDComponent(str, Enum):
    """Individually selectable FACD components."""

    FILTER = "filter"
    PADDING = "padding"
    CONTRAST = "contrast"


_COMPONENT_ORDER = (
    FACDComponent.FILTER,
    FACDComponent.PADDING,
    FACDComponent.CONTRAST,
)


@dataclass(frozen=True)
class FACDComponents:
    """Normalized component selection.

    ``preset`` records whether the user explicitly requested ``none`` or
    ``full``.  This lets validation enforce the paper's fixed ``alpha=1`` for
    the final full configuration while still permitting controlled ablations.
    """

    selected: frozenset[FACDComponent]
    preset: str | None = None

    @property
    def use_filter(self) -> bool:
        """Return whether profile filtering is enabled."""

        return FACDComponent.FILTER in self.selected

    @property
    def use_padding(self) -> bool:
        """Return whether robust-field padding is enabled."""

        return FACDComponent.PADDING in self.selected

    @property
    def use_contrast(self) -> bool:
        """Return whether contrastive logit decoding is enabled."""

        return FACDComponent.CONTRAST in self.selected

    @property
    def names(self) -> tuple[str, ...]:
        """Return selected component names in pipeline order."""

        return tuple(item.value for item in _COMPONENT_ORDER if item in self.selected)

    @property
    def is_full(self) -> bool:
        """Return whether all three algorithmic components are enabled."""

        return self.selected == frozenset(_COMPONENT_ORDER)


def parse_components(
    value: str | Iterable[str | FACDComponent] | FACDComponents,
) -> FACDComponents:
    """Parse ``none``, ``full``, or comma/plus separated component names."""

    if isinstance(value, FACDComponents):
        _validate_dependencies(value)
        return value
    if isinstance(value, str):
        raw_values = [part for part in re.split(r"[,+]", value) if part.strip()]
    else:
        raw_values = list(value)
    if not raw_values:
        raise FACDConfigurationError("At least one FACD component is required.")

    names = []
    for raw in raw_values:
        name = raw.value if isinstance(raw, FACDComponent) else str(raw)
        normalized = name.strip().lower()
        if not normalized:
            raise FACDConfigurationError("FACD component names must not be empty.")
        names.append(normalized)

    unique_names = set(names)
    if "none" in unique_names:
        if len(unique_names) != 1:
            raise FACDConfigurationError("'none' cannot be combined with components.")
        return FACDComponents(frozenset(), preset="none")
    if "full" in unique_names:
        if len(unique_names) != 1:
            raise FACDConfigurationError("'full' cannot be combined with components.")
        return FACDComponents(frozenset(_COMPONENT_ORDER), preset="full")

    allowed = {component.value: component for component in _COMPONENT_ORDER}
    unknown = sorted(unique_names - set(allowed))
    if unknown:
        choices = "none, filter, padding, contrast, full"
        raise FACDConfigurationError(
            f"Unknown FACD component(s): {', '.join(unknown)}. Choose from {choices}."
        )
    parsed = FACDComponents(frozenset(allowed[name] for name in unique_names))
    _validate_dependencies(parsed)
    return parsed


def _validate_dependencies(components: FACDComponents) -> None:
    if components.use_padding and not components.use_filter:
        raise FACDConfigurationError("The padding component requires filter.")
    if components.use_contrast and not components.use_filter:
        raise FACDConfigurationError("The contrast component requires filter.")


def validate_components(
    components: str | Iterable[str | FACDComponent] | FACDComponents,
    *,
    actor_backend: str,
    alpha: float = 1.0,
) -> FACDComponents:
    """Validate a component selection for a GPU or OpenRouter actor.

    OpenRouter exposes generated text but not per-token logits, so it may use
    profile filtering and padding but never contrastive decoding.
    """

    parsed = parse_components(components)
    backend = actor_backend.strip().lower()
    if backend == "api":
        backend = "openrouter"
    if backend not in {"gpu", "openrouter"}:
        raise FACDConfigurationError(
            "actor_backend must be 'gpu', 'openrouter', or the 'api' alias."
        )
    if not math.isfinite(alpha) or alpha < 0:
        raise FACDConfigurationError("alpha must be a finite non-negative number.")
    if parsed.preset == "full" and alpha != 1.0:
        raise FACDConfigurationError("The 'full' FACD preset fixes alpha at 1.0.")
    if backend == "openrouter" and parsed.use_contrast:
        raise FACDConfigurationError(
            "OpenRouter actors support only filter and padding components; "
            "contrastive decoding requires a GPU logits backend."
        )
    return parsed


@dataclass(frozen=True)
class FACDConfig:
    """Validated runtime configuration for the FACD pipeline."""

    components: FACDComponents
    actor_backend: str
    alpha: float = 1.0

    @classmethod
    def from_values(
        cls,
        components: str | Iterable[str | FACDComponent] | FACDComponents,
        *,
        actor_backend: str,
        alpha: float = 1.0,
    ) -> FACDConfig:
        """Parse and validate CLI-friendly values in one operation."""

        normalized = validate_components(components, actor_backend=actor_backend, alpha=alpha)
        backend = actor_backend.strip().lower()
        if backend == "api":
            backend = "openrouter"
        return cls(components=normalized, actor_backend=backend, alpha=float(alpha))
