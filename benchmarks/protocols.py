"""Small, backend-agnostic protocols and reliable JSONL helpers.

No API client is imported here.  A caller injects a callable implemented by
the shared backend package, or a deterministic fake in tests.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

from rpa.backends.base import (
    BackendAuthenticationError,
    BackendConfigurationError,
    BackendRequestError,
)

Message = dict[str, str]
JsonObject = dict[str, Any]
T = TypeVar("T")


class TextGenerator(Protocol):
    """Generate text from OpenAI-style messages.

    ``actor_options`` is intentionally optional.  Benchmark code supplies it
    only for a CoSER character-actor call, which is the sole place where FACD
    is permitted.
    """

    def __call__(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        seed: int | None = None,
        response_format: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        actor_options: Mapping[str, Any] | None = None,
    ) -> str:
        """Return generated text."""


@dataclass(frozen=True)
class CallError:
    """A serializable record of one failed model or parsing attempt."""

    attempt: int
    error_type: str
    message: str

    def as_dict(self) -> JsonObject:
        """Return a JSON-serializable error record."""

        return {
            "attempt": self.attempt,
            "error_type": self.error_type,
            "message": self.message,
        }


@dataclass(frozen=True)
class TextCallResult:
    """Validated text-generation outcome with bounded-attempt diagnostics."""

    text: str | None
    errors: tuple[CallError, ...] = ()

    @property
    def ok(self) -> bool:
        """Return whether the text call produced a valid result."""

        return self.text is not None


@dataclass(frozen=True)
class JsonCallResult:
    """Validated structured-generation outcome with bounded-attempt diagnostics."""

    value: Any | None
    errors: tuple[CallError, ...] = ()
    raw_text: str | None = None

    @property
    def ok(self) -> bool:
        """Return whether the structured call produced a valid result."""

        return self.value is not None


_SECRET_PATTERNS = (
    re.compile(r"sk-(?:or-)?[A-Za-z0-9_-]{12,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/-]{12,}"),
    re.compile(r"(?i)(api[_ -]?key\s*[=:]\s*)\S+"),
)


def safe_error_message(error: BaseException | str, *, limit: int = 500) -> str:
    """Redact credential-shaped substrings before persisting an error."""

    message = str(error).replace("\n", " ").strip()
    for pattern in _SECRET_PATTERNS:
        message = pattern.sub("[REDACTED]", message)
    return message[:limit]


def _attempt_count(max_attempts: int) -> range:
    if not 1 <= max_attempts <= 5:
        raise ValueError("max_attempts must be between 1 and 5")
    return range(1, max_attempts + 1)


def _generator_kwargs(
    *,
    model: str | None,
    temperature: float,
    max_tokens: int | None,
    seed: int | None,
    response_format: str | None,
    metadata: Mapping[str, Any] | None,
    actor_options: Mapping[str, Any] | None,
) -> JsonObject:
    kwargs: JsonObject = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": response_format,
        "metadata": metadata,
    }
    # Older injected callables may not accept a seed keyword.  Preserve their
    # compatibility unless a caller explicitly requests provider seeding.
    if seed is not None:
        kwargs["seed"] = seed
    # Do not even expose this keyword to non-CoSER-actor calls.  Tests enforce
    # the boundary so FACD cannot accidentally reach a judge or helper model.
    if actor_options is not None:
        kwargs["actor_options"] = actor_options
    return kwargs


def _attempt_seeds(
    seed: int | Sequence[int] | None,
    *,
    max_attempts: int,
) -> tuple[int | None, ...]:
    """Normalize a fixed seed or an exact deterministic retry schedule."""

    if seed is None:
        return (None,) * max_attempts
    if isinstance(seed, bool):
        raise ValueError("seed must be an integer or a sequence of integers")
    if isinstance(seed, int):
        return (seed,) * max_attempts
    if isinstance(seed, (str, bytes)) or not isinstance(seed, Sequence):
        raise ValueError("seed must be an integer or a sequence of integers")
    seeds = tuple(seed)
    if len(seeds) != max_attempts:
        raise ValueError("a seed sequence must contain exactly max_attempts values")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in seeds):
        raise ValueError("every seed sequence value must be an integer")
    return seeds


def call_text(
    generator: TextGenerator,
    messages: Sequence[Mapping[str, str]],
    *,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    seed: int | Sequence[int] | None = None,
    metadata: Mapping[str, Any] | None = None,
    actor_options: Mapping[str, Any] | None = None,
    max_attempts: int = 5,
) -> TextCallResult:
    """Call a text model with bounded retries and persistable errors."""

    errors: list[CallError] = []
    attempt_range = _attempt_count(max_attempts)
    attempt_seeds = _attempt_seeds(seed, max_attempts=max_attempts)
    for attempt, attempt_seed in zip(attempt_range, attempt_seeds, strict=True):
        kwargs = _generator_kwargs(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=attempt_seed,
            response_format=None,
            metadata=metadata,
            actor_options=actor_options,
        )
        try:
            response = generator(messages, **kwargs)
            if not isinstance(response, str) or not response.strip():
                raise ValueError("model returned empty or non-text output")
            return TextCallResult(response.strip(), tuple(errors))
        except (BackendAuthenticationError, BackendConfigurationError):
            raise
        except BackendRequestError as error:
            errors.append(CallError(attempt, type(error).__name__, safe_error_message(error)))
            if attempt == max_attempts:
                raise BackendRequestError(
                    f"Remote model request failed after {max_attempts} total attempt(s)."
                ) from None
        except Exception as error:  # Model adapters intentionally define their own errors.
            errors.append(CallError(attempt, type(error).__name__, safe_error_message(error)))
    return TextCallResult(None, tuple(errors))


def extract_json_value(text: str) -> Any:
    """Extract the first JSON value, tolerating prose and fenced responses."""

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for index, character in enumerate(cleaned):
            if character not in "[{":
                continue
            try:
                value, _ = decoder.raw_decode(cleaned[index:])
                return value
            except json.JSONDecodeError:
                continue
    raise ValueError("response does not contain valid JSON")


def call_json(
    generator: TextGenerator,
    messages: Sequence[Mapping[str, str]],
    parser: Callable[[Any], T],
    *,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    metadata: Mapping[str, Any] | None = None,
    max_attempts: int = 5,
) -> JsonCallResult:
    """Generate, extract, and validate structured output in at most five calls."""

    errors: list[CallError] = []
    kwargs = _generator_kwargs(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=None,
        response_format="json",
        metadata=metadata,
        actor_options=None,
    )
    raw_text: str | None = None
    for attempt in _attempt_count(max_attempts):
        try:
            response = generator(messages, **kwargs)
            if not isinstance(response, str) or not response.strip():
                raise ValueError("model returned empty or non-text output")
            raw_text = response.strip()
            value = parser(extract_json_value(raw_text))
            return JsonCallResult(value, tuple(errors), raw_text)
        except (BackendAuthenticationError, BackendConfigurationError):
            raise
        except BackendRequestError as error:
            errors.append(CallError(attempt, type(error).__name__, safe_error_message(error)))
            if attempt == max_attempts:
                raise BackendRequestError(
                    f"Remote model request failed after {max_attempts} total attempt(s)."
                ) from None
        except Exception as error:
            errors.append(CallError(attempt, type(error).__name__, safe_error_message(error)))
    return JsonCallResult(None, tuple(errors), raw_text)


def error_dicts(errors: Iterable[CallError], *, stage: str) -> list[JsonObject]:
    """Attach a stage name to reusable call error records."""

    return [{"stage": stage, **error.as_dict()} for error in errors]


def iter_jsonl(path: str | Path) -> Iterable[JsonObject]:
    """Yield JSON objects from a JSONL file with useful line diagnostics."""

    jsonl_path = Path(path)
    if not jsonl_path.exists():
        return
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSONL at {jsonl_path}:{line_number}: {error.msg}"
                ) from error
            if not isinstance(value, dict):
                raise ValueError(f"Expected a JSON object at {jsonl_path}:{line_number}")
            yield value


def append_jsonl(path: str | Path, record: Mapping[str, Any]) -> None:
    """Append one durable UTF-8 JSONL record."""

    jsonl_path = Path(path)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write(encoded + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def successful_keys(
    path: str | Path,
    key: Callable[[Mapping[str, Any]], Any],
) -> set[Any]:
    """Return keys whose latest JSONL record has ``status == 'ok'``."""

    latest: dict[Any, bool] = {}
    for record in iter_jsonl(path):
        latest[key(record)] = record.get("status") == "ok"
    return {record_key for record_key, ok in latest.items() if ok}


def slug(value: Any) -> str:
    """Create a stable, filesystem-safe identifier fragment."""

    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).strip())
    return normalized.strip("-_").lower() or "unknown"


def conditions_with_defaults(
    conditions: Mapping[str, Any] | None,
    *,
    facd: Any = "baseline",
) -> JsonObject:
    """Normalize the four conditions consumed by the shared eval package."""

    result: JsonObject = dict(conditions or {})
    result.setdefault("familiarity", "unknown")
    result.setdefault("disposition", "unknown")
    result.setdefault("structure", "unknown")
    result["facd"] = facd
    return result
