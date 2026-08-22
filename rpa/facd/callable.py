"""Benchmark callable that applies FACD only to actor requests."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypedDict

from rpa.backends import (
    BackendConfigurationError,
    BackendModelCallable,
    ChatBackend,
    ChatMessage,
    bound_model_id,
    normalize_messages,
    normalize_response_format,
)

from .components import validate_components
from .decoder import DualBranchPrompt, decode_shared_prefix
from .errors import FACDConfigurationError
from .profiles import ProfileTransform

PROFILE_MARKER = "Your profile:\n"


class FACDActorOptions(TypedDict, total=False):
    """Per-request FACD options accepted by :class:`FACDActorCallable`."""

    components: Any
    alpha: float
    classifier_model: str
    minimum_non_pa_fields: int
    negative_profile: Mapping[str, Any] | ProfileTransform
    filtered_profile: Mapping[str, Any] | ProfileTransform
    negative_profiles: Mapping[str, Mapping[str, Any] | ProfileTransform]


_ACTOR_OPTION_KEYS = frozenset(
    {
        "components",
        "alpha",
        "classifier_model",
        "minimum_non_pa_fields",
        "negative_profile",
        "filtered_profile",
        "negative_profiles",
    }
)


def replace_actor_profile(
    messages: Sequence[Mapping[str, str]],
    negative_profile: Mapping[str, Any],
    *,
    marker: str = PROFILE_MARKER,
) -> tuple[ChatMessage, ...]:
    """Replace only the terminal profile JSON in one actor system message.

    The prefix before the JSON, trailing whitespace, and every other message are
    copied byte-for-byte.  This makes positive and negative branches differ only
    in the intended profile object.
    """

    normalized = normalize_messages(messages)
    candidates = [
        index
        for index, message in enumerate(normalized)
        if message["role"] == "system" and marker in message["content"]
    ]
    if len(candidates) != 1:
        raise FACDConfigurationError(
            "Actor messages must contain exactly one system profile marker."
        )
    index = candidates[0]
    content = normalized[index]["content"]
    prefix, separator, payload = content.rpartition(marker)
    if not separator:
        raise FACDConfigurationError("Actor profile marker was not found.")

    leading_length = len(payload) - len(payload.lstrip())
    leading = payload[:leading_length]
    json_payload = payload[leading_length:]
    try:
        _, end = json.JSONDecoder().raw_decode(json_payload)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise FACDConfigurationError(
            "The actor system prompt does not end with valid profile JSON."
        ) from exc
    trailing = json_payload[end:]
    if trailing.strip():
        raise FACDConfigurationError(
            "The actor system prompt must end immediately after profile JSON."
        )
    replacement = json.dumps(negative_profile, ensure_ascii=False, indent=2)
    updated = [ChatMessage(**message) for message in normalized]
    updated[index] = ChatMessage(
        role="system",
        content=prefix + separator + leading + replacement + trailing,
    )
    return tuple(updated)


def _profile_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, ProfileTransform):
        return value.profile
    if not isinstance(value, Mapping):
        raise FACDConfigurationError("A FACD negative profile must be a mapping.")
    return value


def _select_negative_profile(
    actor_options: Mapping[str, Any], metadata: Mapping[str, Any] | None
) -> Mapping[str, Any]:
    provided = [
        key
        for key in ("negative_profile", "filtered_profile", "negative_profiles")
        if key in actor_options
    ]
    if len(provided) != 1:
        raise FACDConfigurationError(
            "FACD actor options must supply exactly one negative profile source."
        )
    key = provided[0]
    if key != "negative_profiles":
        return _profile_mapping(actor_options[key])

    profiles = actor_options[key]
    if not isinstance(profiles, Mapping):
        raise FACDConfigurationError("negative_profiles must be a mapping.")
    if metadata is None or "profile_id" not in metadata:
        raise FACDConfigurationError(
            "metadata.profile_id is required for per-profile FACD mappings."
        )
    profile_id = metadata["profile_id"]
    if profile_id in profiles:
        return _profile_mapping(profiles[profile_id])
    text_id = str(profile_id)
    if text_id in profiles:
        return _profile_mapping(profiles[text_id])
    raise FACDConfigurationError("No negative profile matches metadata.profile_id.")


@dataclass(frozen=True)
class FACDActorCallable:
    """Consume FACD ``actor_options`` through the benchmark callable contract."""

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
        normalized_format = normalize_response_format(response_format)
        ordinary = BackendModelCallable(self.backend, default_max_tokens=self.default_max_tokens)
        if actor_options is None:
            return ordinary(
                messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                response_format=normalized_format,
                metadata=metadata,
            )

        unknown = sorted(set(actor_options) - _ACTOR_OPTION_KEYS)
        if unknown:
            raise FACDConfigurationError(
                f"Unsupported FACD actor option key(s): {', '.join(unknown)}."
            )
        components = actor_options.get("components", "full")
        alpha = float(actor_options.get("alpha", 1.0))
        parsed = validate_components(
            components,
            actor_backend=str(getattr(self.backend, "kind", "")),
            alpha=alpha,
        )
        if not parsed.selected:
            return ordinary(
                messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                response_format=normalized_format,
                metadata=metadata,
            )

        negative_profile = _select_negative_profile(actor_options, metadata)
        negative_messages = replace_actor_profile(messages, negative_profile)
        if not parsed.use_contrast:
            return ordinary(
                negative_messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                response_format=normalized_format,
                metadata=metadata,
            )

        if model is not None:
            bound_model = bound_model_id(self.backend)
            if model != bound_model:
                raise BackendConfigurationError(
                    "A FACD actor callable cannot override its bound model."
                )
        if temperature != 0.0:
            raise FACDConfigurationError(
                "FACD contrastive decoding is greedy and requires temperature=0."
            )
        positive_messages = normalize_messages(messages)
        if positive_messages[0]["role"] != "system":
            raise FACDConfigurationError("FACD actor messages must begin with a system prompt.")
        # replace_actor_profile changes only the system profile JSON, so these
        # tails must remain exactly equal before decoder construction.
        if positive_messages[1:] != negative_messages[1:]:
            raise FACDConfigurationError(
                "FACD branch histories diverged outside the profile system prompt."
            )
        prompt = DualBranchPrompt(
            positive_system=positive_messages[0]["content"],
            negative_system=negative_messages[0]["content"],
            shared_messages=positive_messages[1:],
        )
        token_limit = self.default_max_tokens if max_tokens is None else max_tokens
        return decode_shared_prefix(
            self.backend, prompt, alpha=alpha, max_new_tokens=token_limit
        ).text


def as_facd_actor_callable(
    backend: ChatBackend, *, default_max_tokens: int = 512
) -> FACDActorCallable:
    """Bind a GPU or OpenRouter actor backend to the FACD request contract."""

    return FACDActorCallable(backend=backend, default_max_tokens=default_max_tokens)
