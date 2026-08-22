"""Bounded OpenRouter chat and embedding requests."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from .base import (
    BackendAuthenticationError,
    BackendConfigurationError,
    BackendRequestError,
    normalize_messages,
)

_T = TypeVar("_T")


@dataclass(frozen=True)
class RetryPolicy:
    """Timeout policy for one OpenRouter transport attempt.

    Structured-output validation in :mod:`benchmarks.protocols` owns the
    end-to-end retry budget.  Keeping the transport layer to exactly one
    attempt prevents nested retries from multiplying one logical model call.
    """

    max_attempts: int = 1
    timeout_seconds: float = 120.0
    initial_backoff_seconds: float = 0.5
    max_backoff_seconds: float = 4.0

    def __post_init__(self) -> None:
        if self.max_attempts != 1:
            raise BackendConfigurationError(
                "OpenRouter transport max_attempts must be 1; the protocol layer owns retries."
            )
        if self.timeout_seconds <= 0:
            raise BackendConfigurationError("timeout_seconds must be positive.")
        if self.initial_backoff_seconds < 0:
            raise BackendConfigurationError("initial_backoff_seconds must be non-negative.")
        if self.max_backoff_seconds < self.initial_backoff_seconds:
            raise BackendConfigurationError(
                "max_backoff_seconds must be at least initial_backoff_seconds."
            )


class OpenRouterBackend:
    """OpenRouter client using only ``OPENROUTER_API_KEY`` for credentials.

    The backend binds one exact chat model and one optional embedding model.
    Provider fallback is explicitly disabled, and exceptions expose only their
    class names so request payloads or credentials cannot leak into logs.
    """

    kind = "openrouter"
    supports_logits = False

    def __init__(
        self,
        model: str,
        *,
        embedding_model: str | None = None,
        retry_policy: RetryPolicy | None = None,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not model.strip():
            raise BackendConfigurationError("model must not be empty.")
        if embedding_model is not None and not embedding_model.strip():
            raise BackendConfigurationError("embedding_model must not be empty.")
        self.model = model
        self.embedding_model = embedding_model
        self.retry_policy = retry_policy or RetryPolicy()
        self._sleep = sleep
        if client is None:
            api_key = os.environ.get("OPENROUTER_API_KEY")
            if not api_key:
                raise BackendConfigurationError(
                    "OPENROUTER_API_KEY is required for the OpenRouter backend."
                )
            try:
                from openai import OpenAI

                client = OpenAI(
                    base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
                    api_key=api_key,
                    timeout=self.retry_policy.timeout_seconds,
                    max_retries=0,
                )
            except Exception as exc:  # pragma: no cover - dependency dependent
                raise BackendConfigurationError(
                    f"Could not initialize the OpenRouter client ({type(exc).__name__})."
                ) from None
        self._client = client

    def __repr__(self) -> str:
        return f"OpenRouterBackend(model={self.model!r}, embedding_model={self.embedding_model!r})"

    def _request(self, operation: str, call: Callable[[], _T]) -> _T:
        last_exception: Exception | None = None
        delay = self.retry_policy.initial_backoff_seconds
        for attempt in range(1, self.retry_policy.max_attempts + 1):
            try:
                return call()
            except Exception as exc:  # Provider exception classes vary by SDK version.
                status_code = getattr(exc, "status_code", None)
                if status_code is None:
                    status_code = getattr(getattr(exc, "response", None), "status_code", None)
                if status_code in {401, 403}:
                    raise BackendAuthenticationError(
                        f"OpenRouter authentication failed (HTTP {status_code}); "
                        "revoke or replace OPENROUTER_API_KEY."
                    ) from None
                last_exception = exc
                if attempt < self.retry_policy.max_attempts:
                    self._sleep(delay)
                    delay = min(delay * 2, self.retry_policy.max_backoff_seconds)
        assert last_exception is not None
        raise BackendRequestError(
            f"OpenRouter {operation} failed after "
            f"{self.retry_policy.max_attempts} attempt(s) "
            f"({type(last_exception).__name__})."
        ) from None

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Request one exact-model chat completion with provider fallback disabled."""

        if max_tokens <= 0:
            raise BackendConfigurationError("max_tokens must be positive.")
        if temperature < 0:
            raise BackendConfigurationError("temperature must be non-negative.")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise BackendConfigurationError("seed must be an integer when supplied.")
        normalized = normalize_messages(messages)

        def request() -> Any:
            request_options: dict[str, Any] = {
                "model": self.model,
                "messages": list(normalized),
                "max_tokens": max_tokens,
                "temperature": temperature,
                "timeout": self.retry_policy.timeout_seconds,
                "extra_body": {"provider": {"allow_fallbacks": False}},
            }
            if response_format is not None:
                request_options["response_format"] = dict(response_format)
            if metadata is not None:
                request_options["metadata"] = dict(metadata)
            if seed is not None:
                request_options["seed"] = seed
            return self._client.chat.completions.create(**request_options)

        response = self._request("chat request", request)
        try:
            content = response.choices[0].message.content
        except Exception:
            raise BackendRequestError("OpenRouter returned a malformed chat response.") from None
        if not isinstance(content, str):
            raise BackendRequestError("OpenRouter chat response did not contain text content.")
        return content

    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        """Embed non-empty text inputs while preserving provider response order."""

        if self.embedding_model is None:
            raise BackendConfigurationError(
                "An embedding_model is required before requesting embeddings."
            )
        values = tuple(texts)
        if not values or any(not isinstance(value, str) or not value for value in values):
            raise BackendConfigurationError("texts must contain at least one non-empty string.")

        def request() -> Any:
            return self._client.embeddings.create(
                model=self.embedding_model,
                input=list(values),
                timeout=self.retry_policy.timeout_seconds,
                extra_body={"provider": {"allow_fallbacks": False}},
            )

        response = self._request("embedding request", request)
        try:
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors = tuple(tuple(float(number) for number in item.embedding) for item in ordered)
        except Exception:
            raise BackendRequestError(
                "OpenRouter returned a malformed embedding response."
            ) from None
        if len(vectors) != len(values):
            raise BackendRequestError("OpenRouter returned an unexpected number of embeddings.")
        return vectors
