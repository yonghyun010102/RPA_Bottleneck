"""Adapter from typed backends to the benchmark runner's callable contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .base import BackendConfigurationError, ChatBackend


class ModelCallable(Protocol):
    """Callable shape shared by the CoSER and PersonaGym runners."""

    def __call__(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        seed: int | None = None,
        response_format: str | Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        actor_options: Mapping[str, Any] | None = None,
    ) -> str:
        """Return one model response without mutating ``messages``."""


@dataclass(frozen=True)
class BackendModelCallable:
    """Expose a bound backend through the benchmark callable signature.

    ``metadata`` is intentionally not sent to a provider, retained, or included
    in exceptions.  Only the FACD actor adapter consumes ``actor_options``;
    ordinary helper and judge callables reject it explicitly.
    """

    backend: ChatBackend
    default_max_tokens: int = 512

    def __post_init__(self) -> None:
        if self.default_max_tokens <= 0:
            raise BackendConfigurationError("default_max_tokens must be positive.")

    def __call__(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        seed: int | None = None,
        response_format: str | Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        actor_options: Mapping[str, Any] | None = None,
    ) -> str:
        del metadata  # Internal benchmark metadata must never reach a provider.
        if actor_options is not None:
            raise BackendConfigurationError(
                "actor_options may be consumed only by a FACD actor callable."
            )
        bound_model = bound_model_id(self.backend)
        if model is not None and model != bound_model:
            raise BackendConfigurationError("A model callable cannot override its bound model.")
        token_limit = self.default_max_tokens if max_tokens is None else max_tokens
        normalized_format = normalize_response_format(response_format)
        if getattr(self.backend, "kind", None) == "openrouter":
            chat_kwargs: dict[str, Any] = {
                "max_tokens": token_limit,
                "temperature": temperature,
                "response_format": normalized_format,
                "metadata": None,
            }
            if seed is not None:
                chat_kwargs["seed"] = seed
            return self.backend.chat(  # type: ignore[call-arg]
                messages,
                **chat_kwargs,
            )
        # The benchmark parser performs strict JSON validation and retries for
        # local models, so the normalized JSON format is an advisory hint here.
        local_kwargs: dict[str, Any] = {
            "max_tokens": token_limit,
            "temperature": temperature,
        }
        if seed is not None:
            local_kwargs["seed"] = seed
        return self.backend.chat(messages, **local_kwargs)


def as_model_callable(
    backend: ChatBackend, *, default_max_tokens: int = 512
) -> BackendModelCallable:
    """Wrap a typed backend in the benchmark runner's callable interface."""

    return BackendModelCallable(backend=backend, default_max_tokens=default_max_tokens)


def bound_model_id(backend: ChatBackend) -> str | None:
    """Return a backend's public model ID without confusing it with a model object."""

    model_name = getattr(backend, "model_name", None)
    if isinstance(model_name, str):
        return model_name
    model = getattr(backend, "model", None)
    return model if isinstance(model, str) else None


def normalize_response_format(
    value: str | Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    """Normalize the benchmark's ``"json"`` shorthand.

    Mapping forms follow the OpenAI API contract.  Unknown string shorthands are
    rejected so an intended structured response is never silently downgraded.
    """

    if value is None:
        return None
    if isinstance(value, str):
        if value.strip().lower() == "json":
            return {"type": "json_object"}
        raise BackendConfigurationError("The only supported response_format string is 'json'.")
    if not isinstance(value, Mapping):
        raise BackendConfigurationError("response_format must be 'json', a mapping, or None.")
    format_type = value.get("type")
    if format_type not in {"json_object", "json_schema", "text"}:
        raise BackendConfigurationError("Unsupported response_format mapping type.")
    return dict(value)
