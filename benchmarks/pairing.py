"""Deterministic fingerprints for paired benchmark experimental units.

``pair_id`` identifies the intended slot across experimental conditions.  It
does not, by itself, prove that both rows used the same scenario or question.
The helpers in this module hash the immutable stimulus and stable profile
identity so paired statistics can verify that intended pairs are real pairs.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

PAIR_FINGERPRINT_SCHEMA = "rpa.paired-unit.v1"


def deterministic_fingerprint(
    *,
    schema: str,
    namespace: str,
    payload: Mapping[str, Any],
) -> str:
    """Hash a JSON-compatible stage input with a versioned canonical encoding.

    Callers must use a schema and namespace that describe the semantic boundary
    being protected.  Keeping those values in the hash prevents two stages
    with structurally identical payloads from accidentally sharing cache keys.
    """

    if not schema.strip():
        raise ValueError("fingerprint schema must be non-empty")
    if not namespace.strip():
        raise ValueError("fingerprint namespace must be non-empty")
    envelope = {
        "schema": schema,
        "namespace": namespace,
        "payload": payload,
    }
    encoded = json.dumps(
        envelope,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"paired unit requires a non-empty {field}")
    return value


def _fingerprint(namespace: str, payload: Mapping[str, Any]) -> str:
    """Hash a JSON-compatible payload using a versioned canonical encoding."""

    return deterministic_fingerprint(
        schema=PAIR_FINGERPRINT_SCHEMA,
        namespace=namespace,
        payload=payload,
    )


def validate_stored_fingerprint(
    record: Mapping[str, Any],
    expected: str,
    *,
    context: str,
    required: bool = True,
) -> None:
    """Reject a missing or stale fingerprint at an artifact boundary."""

    stored = record.get("pair_fingerprint")
    if stored is None and not required:
        return
    if not isinstance(stored, str) or not stored.strip():
        raise ValueError(f"{context} is missing a non-empty pair_fingerprint")
    if stored != expected:
        raise ValueError(
            f"{context} pair_fingerprint does not match its scenario/profile/question inputs"
        )


def coser_pair_fingerprint(record: Mapping[str, Any]) -> str:
    """Fingerprint one CoSER session's exact scenario and stable actor slots."""

    base_group_id = _required_text(record.get("base_group_id"), "base_group_id")
    scenario = _required_text(record.get("scenario"), "scenario")
    scenario_index = record.get("scenario_index")
    if (
        not isinstance(scenario_index, int)
        or isinstance(scenario_index, bool)
        or scenario_index < 0
    ):
        raise ValueError("paired CoSER unit requires a non-negative integer scenario_index")
    actors = record.get("actors")
    if not isinstance(actors, Sequence) or isinstance(actors, (str, bytes)) or len(actors) != 3:
        raise ValueError("paired CoSER unit requires exactly three ordered actors")
    base_profile_ids: list[str] = []
    for slot, actor in enumerate(actors):
        if not isinstance(actor, Mapping):
            raise ValueError(f"paired CoSER actor slot {slot} must be an object")
        base_profile_ids.append(
            _required_text(actor.get("base_profile_id"), f"actors[{slot}].base_profile_id")
        )
    return _fingerprint(
        "coser.session",
        {
            "base_group_id": base_group_id,
            "scenario_index": scenario_index,
            # Preserve the generated text byte-for-byte at the Unicode string
            # level.  Even whitespace-only edits mean the prompts differed.
            "scenario": scenario,
            "actor_base_profile_ids": base_profile_ids,
        },
    )


def personagym_response_pair_fingerprint(
    interview: Mapping[str, Any],
    task: str,
    item: Mapping[str, Any],
) -> str:
    """Fingerprint one exact PersonaGym profile/task/question response unit."""

    return _fingerprint(
        "personagym.response",
        {
            "base_profile_id": _required_text(interview.get("base_profile_id"), "base_profile_id"),
            "task": _required_text(task, "task"),
            "question_id": _required_text(item.get("question_id"), "question_id"),
            "question": _required_text(item.get("question"), "question"),
        },
    )


def personagym_task_pair_fingerprint(
    interview: Mapping[str, Any],
    task: str,
    items: Sequence[Mapping[str, Any]],
) -> str:
    """Fingerprint the ordered question set underlying one task mean."""

    if not items:
        raise ValueError("paired PersonaGym task unit requires at least one question")
    fingerprints = [personagym_response_pair_fingerprint(interview, task, item) for item in items]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError(f"PersonaGym task {task!r} contains duplicate paired question units")
    return _fingerprint(
        "personagym.task-mean",
        {
            "base_profile_id": _required_text(interview.get("base_profile_id"), "base_profile_id"),
            "task": _required_text(task, "task"),
            "response_pair_fingerprints": fingerprints,
        },
    )


def personagym_profile_pair_fingerprint(
    interview: Mapping[str, Any],
    tasks: Sequence[str],
) -> str:
    """Fingerprint every ordered task/question unit underlying PersonaScore."""

    raw_tasks = interview.get("tasks")
    if not isinstance(raw_tasks, Mapping):
        raise ValueError("paired PersonaGym profile unit requires a tasks object")
    task_units: list[dict[str, str]] = []
    for task in tasks:
        raw_items = raw_tasks.get(task)
        if (
            not isinstance(raw_items, Sequence)
            or isinstance(raw_items, (str, bytes))
            or not raw_items
            or not all(isinstance(item, Mapping) for item in raw_items)
        ):
            raise ValueError(f"paired PersonaGym profile unit has no valid items for {task!r}")
        task_units.append(
            {
                "task": task,
                "pair_fingerprint": personagym_task_pair_fingerprint(
                    interview,
                    task,
                    raw_items,
                ),
            }
        )
    return _fingerprint(
        "personagym.profile-mean",
        {
            "base_profile_id": _required_text(interview.get("base_profile_id"), "base_profile_id"),
            "task_units": task_units,
        },
    )


__all__ = [
    "PAIR_FINGERPRINT_SCHEMA",
    "coser_pair_fingerprint",
    "deterministic_fingerprint",
    "personagym_profile_pair_fingerprint",
    "personagym_response_pair_fingerprint",
    "personagym_task_pair_fingerprint",
    "validate_stored_fingerprint",
]
