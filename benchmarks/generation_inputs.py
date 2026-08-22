"""Versioned fingerprints for benchmark generation-stage inputs.

Paired-unit fingerprints deliberately describe only the stimulus shared across
experimental conditions.  Generation resume needs a separate, stricter cache
boundary that also includes the concrete profile representation, model labels,
prompt contract, and decoding configuration.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any

from benchmarks.pairing import deterministic_fingerprint

GENERATION_INPUT_FINGERPRINT_SCHEMA = "rpa.generation-input.v1"
RESPONSE_ARTIFACT_FINGERPRINT_SCHEMA = "rpa.response-artifact.v1"
COSER_RESPONSE_ARTIFACT_NAMESPACE = "coser.run.response"
PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE = "personagym.run.response"


def generation_input_fingerprint(namespace: str, payload: Mapping[str, Any]) -> str:
    """Hash one JSON-compatible generation boundary with a versioned schema."""

    return deterministic_fingerprint(
        schema=GENERATION_INPUT_FINGERPRINT_SCHEMA,
        namespace=namespace,
        payload=payload,
    )


def semantic_json_value(value: Any, *, context: str = "value") -> Any:
    """Convert semantic configuration to strict, deterministic JSON values.

    Dataclasses such as FACD ``ProfileTransform`` are expanded field by field.
    Runtime objects (for example a loaded classifier or model) are rejected
    instead of being represented by an unstable ``repr`` containing an address.
    Mapping insertion order is not treated as semantic here; prompt builders
    separately bind their rendered message text when key order affects a prompt.
    """

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{context} contains a non-finite float")
        return value
    if isinstance(value, Enum):
        return semantic_json_value(value.value, context=context)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: semantic_json_value(
                getattr(value, field.name),
                context=f"{context}.{field.name}",
            )
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for raw_key, item in value.items():
            if not isinstance(raw_key, str):
                raise TypeError(f"{context} contains a non-string mapping key")
            normalized[raw_key] = semantic_json_value(item, context=f"{context}.{raw_key}")
        return normalized
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [
            semantic_json_value(item, context=f"{context}[{index}]")
            for index, item in enumerate(value)
        ]
    if isinstance(value, (set, frozenset)):
        normalized_items = [semantic_json_value(item, context=f"{context}[]") for item in value]
        return sorted(
            normalized_items,
            key=lambda item: json.dumps(
                item,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
    raise TypeError(
        f"{context} contains non-serializable runtime object {type(value).__name__}; "
        "generation fingerprints accept semantic configuration only"
    )


def validate_stored_generation_input_fingerprint(
    record: Mapping[str, Any],
    expected: str,
    *,
    context: str,
) -> None:
    """Reject a successful generation row whose current inputs are stale."""

    stored = record.get("generation_input_fingerprint")
    if not isinstance(stored, str) or not stored.strip():
        raise ValueError(f"{context} is missing a non-empty generation_input_fingerprint")
    if stored != expected:
        raise ValueError(
            f"{context} generation_input_fingerprint does not match its current "
            "prepared profile, prompt, model, or decoding inputs"
        )


def response_artifact_fingerprint(
    namespace: str,
    record: Mapping[str, Any],
) -> str:
    """Hash a complete persisted response row except for this digest itself."""

    payload = {
        key: semantic_json_value(value, context=f"response_artifact.{key}")
        for key, value in record.items()
        if key != "response_artifact_fingerprint"
    }
    return deterministic_fingerprint(
        schema=RESPONSE_ARTIFACT_FINGERPRINT_SCHEMA,
        namespace=namespace,
        payload=payload,
    )


def validate_stored_response_artifact_fingerprint(
    record: Mapping[str, Any],
    *,
    namespace: str,
    context: str,
) -> None:
    """Reject incomplete provenance or any edit to a successful response row."""

    generation_fingerprint = record.get("generation_input_fingerprint")
    if not isinstance(generation_fingerprint, str) or not generation_fingerprint.strip():
        raise ValueError(f"{context} is missing a non-empty generation_input_fingerprint")
    stored = record.get("response_artifact_fingerprint")
    if not isinstance(stored, str) or not stored.strip():
        raise ValueError(f"{context} is missing a non-empty response_artifact_fingerprint")
    expected = response_artifact_fingerprint(namespace, record)
    if stored != expected:
        raise ValueError(
            f"{context} response_artifact_fingerprint does not match its complete "
            "persisted response content"
        )


__all__ = [
    "COSER_RESPONSE_ARTIFACT_NAMESPACE",
    "GENERATION_INPUT_FINGERPRINT_SCHEMA",
    "PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE",
    "RESPONSE_ARTIFACT_FINGERPRINT_SCHEMA",
    "generation_input_fingerprint",
    "response_artifact_fingerprint",
    "semantic_json_value",
    "validate_stored_generation_input_fingerprint",
    "validate_stored_response_artifact_fingerprint",
]
