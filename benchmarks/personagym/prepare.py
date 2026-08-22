"""Create a self-contained PersonaGym profile snapshot without model calls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.generation_inputs import (
    generation_input_fingerprint,
    semantic_json_value,
    validate_stored_generation_input_fingerprint,
)
from benchmarks.manifest import CanonicalProfile, load_profiles, profile_name
from benchmarks.protocols import JsonObject, append_jsonl, iter_jsonl, slug


@dataclass(frozen=True)
class PersonaGymPrepareSummary:
    """Counts from one resumable profile-selection pass."""

    selected: int
    written: int
    skipped: int


def _condition_tag(conditions: Mapping[str, Any]) -> str:
    return slug(
        "-".join(
            f"{axis}-{conditions.get(axis, 'unknown')}"
            for axis in ("familiarity", "disposition", "structure")
        )
    )


def _sample_id(profile: CanonicalProfile) -> str:
    return f"personagym:{slug(profile.profile_id)}:{_condition_tag(profile.conditions)}"


def _select_profiles(
    profiles: Mapping[str, CanonicalProfile],
    *,
    profile_ids: Sequence[str] | None,
    limit: int | None,
) -> list[CanonicalProfile]:
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive when supplied")
    if isinstance(profile_ids, (str, bytes)):
        raise TypeError("profile_ids must be a sequence of profile IDs, not a string")

    if profile_ids is None:
        selected = list(profiles.values())
    else:
        requested: list[str] = []
        for raw_profile_id in profile_ids:
            profile_id = str(raw_profile_id).strip()
            if not profile_id:
                raise ValueError("profile_ids cannot contain an empty ID")
            if profile_id in requested:
                raise ValueError(f"Duplicate requested profile_id: {profile_id!r}")
            requested.append(profile_id)
        unknown = [profile_id for profile_id in requested if profile_id not in profiles]
        if unknown:
            raise ValueError(f"Unknown profile_ids: {unknown}")
        requested_set = set(requested)
        # Manifest order is canonical.  Filtering never makes output depend on
        # CLI argument ordering, and applying a limit remains deterministic.
        selected = [
            profile for profile_id, profile in profiles.items() if profile_id in requested_set
        ]

    return selected[:limit] if limit is not None else selected


def _completed_profiles(path: str | Path) -> dict[str, JsonObject]:
    """Return latest successful prepared rows for strict resume validation."""

    latest: dict[str, JsonObject] = {}
    for line_number, record in enumerate(iter_jsonl(path), 1):
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"PersonaGym prepared line {line_number} has no sample_id")
        latest[sample_id] = record
    return {
        sample_id: record for sample_id, record in latest.items() if record.get("status") == "ok"
    }


def _prepare_fingerprint(
    record: Mapping[str, Any],
    selection: Mapping[str, Any],
) -> str:
    """Fingerprint one prepared row without recursively hashing its digest.

    Recomputing this value from a persisted row catches manual or accidental
    changes to the self-contained profile snapshot before it can be accepted as
    a resume cache hit.
    """

    prepared_record = {
        key: value for key, value in record.items() if key != "generation_input_fingerprint"
    }
    return generation_input_fingerprint(
        "personagym.prepare.profile",
        {
            "selection": semantic_json_value(
                selection,
                context="PersonaGym prepare selection",
            ),
            "prepared_record": semantic_json_value(
                prepared_record,
                context="PersonaGym prepared record",
            ),
        },
    )


def prepare_personagym(
    profile_manifest: str | Path,
    output_path: str | Path,
    *,
    profile_ids: Sequence[str] | None = None,
    limit: int | None = None,
    profile_root: str | Path | None = None,
) -> PersonaGymPrepareSummary:
    """Select profiles and persist a resumable, self-contained JSONL snapshot.

    Preparation intentionally performs no model or API calls.  PersonaGym's
    setting and question generation remain dynamic in :func:`run_personagym`.
    The selected records contain inline profile objects, so later stages do not
    depend on the original per-profile files.

    ``profile_ids`` acts as a filter while retaining canonical manifest order;
    ``limit`` is applied after that filter.
    """

    profiles = load_profiles(profile_manifest, profile_root=profile_root)
    selected = _select_profiles(profiles, profile_ids=profile_ids, limit=limit)
    if not selected:
        raise ValueError("PersonaGym profile selection is empty")
    completed = _completed_profiles(output_path)
    selection = {
        "requested_profile_ids": list(profile_ids) if profile_ids is not None else None,
        "selected_profile_ids": [profile.profile_id for profile in selected],
        "limit": limit,
    }
    expected_sample_ids = {_sample_id(profile) for profile in selected}
    stale_completed = sorted(set(completed) - expected_sample_ids)
    if stale_completed:
        raise ValueError(
            "PersonaGym prepare resume selection collision: successful output rows "
            f"are absent from the current profile selection: {stale_completed}"
        )
    planned: list[tuple[JsonObject, str]] = []
    for profile in selected:
        sample_id = _sample_id(profile)
        record: JsonObject = {
            "schema_version": 1,
            "benchmark": "personagym",
            "artifact": "prepared_profile",
            "sample_id": sample_id,
            "pair_id": f"personagym:{slug(profile.base_profile_id)}",
            "profile_id": profile.profile_id,
            "base_profile_id": profile.base_profile_id,
            "name": profile_name(profile),
            # Copy both mappings to keep the snapshot independent of loader
            # objects while preserving every canonical field and condition.
            "profile": dict(profile.profile),
            "conditions": dict(profile.conditions),
            "status": "ok",
        }
        prepare_fingerprint = _prepare_fingerprint(record, selection)
        planned.append((record, prepare_fingerprint))

    # Validate every cache hit before appending any missing row.  A stale row
    # must therefore leave the output byte-for-byte unchanged, even for a
    # partially completed preparation artifact.
    skipped = 0
    for record, prepare_fingerprint in planned:
        sample_id = str(record["sample_id"])
        previous = completed.get(sample_id)
        if previous is not None:
            validate_stored_generation_input_fingerprint(
                previous,
                _prepare_fingerprint(previous, selection),
                context=f"stored prepared PersonaGym profile {sample_id!r}",
            )
            validate_stored_generation_input_fingerprint(
                previous,
                prepare_fingerprint,
                context=f"resume candidate PersonaGym profile {sample_id!r}",
            )
            skipped += 1

    written = 0
    for record, prepare_fingerprint in planned:
        sample_id = str(record["sample_id"])
        if sample_id in completed:
            continue
        record["generation_input_fingerprint"] = prepare_fingerprint
        append_jsonl(output_path, record)
        written += 1

    return PersonaGymPrepareSummary(len(selected), written, skipped)
