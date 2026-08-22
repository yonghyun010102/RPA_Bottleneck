"""Deterministic fingerprints for score-stage inputs and persisted outputs.

Paired-unit fingerprints intentionally omit generated responses: their job is
to prove that experimental conditions used the same stimulus.  Score resume
needs stricter boundaries.  The helpers here protect both the exact inputs
consumed by a judge and every field of a successful score row while leaving
paired-unit semantics unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from benchmarks.pairing import deterministic_fingerprint

SCORE_INPUT_FINGERPRINT_SCHEMA = "rpa.score-input.v1"
SCORE_ARTIFACT_FINGERPRINT_SCHEMA = "rpa.score-artifact.v1"
COSER_SCORE_ARTIFACT_NAMESPACE = "coser.score"
PERSONAGYM_SCORE_ARTIFACT_NAMESPACE = "personagym.score"


def score_input_fingerprint(namespace: str, payload: Mapping[str, Any]) -> str:
    """Fingerprint one JSON-compatible judge input without mutating it."""

    return deterministic_fingerprint(
        schema=SCORE_INPUT_FINGERPRINT_SCHEMA,
        namespace=namespace,
        payload=payload,
    )


def aggregate_score_input_fingerprint(
    namespace: str,
    components: Sequence[tuple[str, str]],
    *,
    context: Mapping[str, Any] | None = None,
) -> str:
    """Fingerprint an aggregate and bind its ordered component input hashes."""

    if not components:
        raise ValueError("score aggregate requires at least one component fingerprint")
    normalized: list[dict[str, str]] = []
    labels: set[str] = set()
    for label, fingerprint in components:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("score aggregate component labels must be non-empty strings")
        if label in labels:
            raise ValueError(f"duplicate score aggregate component label: {label!r}")
        if not isinstance(fingerprint, str) or not fingerprint.startswith("sha256:"):
            raise ValueError(
                f"score aggregate component {label!r} has an invalid input fingerprint"
            )
        labels.add(label)
        normalized.append(
            {
                "label": label,
                "score_input_fingerprint": fingerprint,
            }
        )
    return score_input_fingerprint(
        namespace,
        {
            "components": normalized,
            "context": dict(context or {}),
        },
    )


def validate_stored_score_input_fingerprint(
    record: Mapping[str, Any],
    expected: str,
    *,
    context: str,
) -> None:
    """Reject a successful score row whose judge inputs are missing or stale."""

    stored = record.get("score_input_fingerprint")
    if not isinstance(stored, str) or not stored.strip():
        raise ValueError(f"{context} is missing a non-empty score_input_fingerprint")
    if stored != expected:
        raise ValueError(
            f"{context} score_input_fingerprint does not match its current judge inputs"
        )


def score_artifact_fingerprint(namespace: str, record: Mapping[str, Any]) -> str:
    """Fingerprint a complete score row while excluding its own digest field.

    Score-input fingerprints prove which prompts and source responses a judge
    consumed.  This separate boundary also binds the judge output, derived
    score, aggregation details, provenance metadata, and status so a resumable
    partial JSONL cache cannot silently accept an edited successful row.
    """

    payload = {key: value for key, value in record.items() if key != "score_artifact_fingerprint"}
    return deterministic_fingerprint(
        schema=SCORE_ARTIFACT_FINGERPRINT_SCHEMA,
        namespace=namespace,
        payload=payload,
    )


def validate_stored_score_artifact_fingerprint(
    record: Mapping[str, Any],
    *,
    namespace: str,
    context: str,
) -> None:
    """Reject a successful score row whose complete persisted output changed."""

    stored = record.get("score_artifact_fingerprint")
    if not isinstance(stored, str) or not stored.strip():
        raise ValueError(f"{context} is missing a non-empty score_artifact_fingerprint")
    expected = score_artifact_fingerprint(namespace, record)
    if stored != expected:
        raise ValueError(
            f"{context} score_artifact_fingerprint does not match its complete score output"
        )


__all__ = [
    "COSER_SCORE_ARTIFACT_NAMESPACE",
    "PERSONAGYM_SCORE_ARTIFACT_NAMESPACE",
    "SCORE_ARTIFACT_FINGERPRINT_SCHEMA",
    "SCORE_INPUT_FINGERPRINT_SCHEMA",
    "aggregate_score_input_fingerprint",
    "score_artifact_fingerprint",
    "score_input_fingerprint",
    "validate_stored_score_artifact_fingerprint",
    "validate_stored_score_input_fingerprint",
]
