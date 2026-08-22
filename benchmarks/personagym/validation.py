"""Validate prepared PersonaGym profile snapshots before generation."""

from __future__ import annotations

from pathlib import Path

from benchmarks.manifest import CanonicalProfile, load_profiles, validate_profile_snapshot
from benchmarks.protocols import JsonObject, iter_jsonl, slug

from .prepare import _sample_id


def validate_personagym_prepared(
    prepared_path: str | Path,
    canonical_manifest: str | Path,
    *,
    canonical_profile_root: str | Path | None = None,
) -> list[JsonObject]:
    """Bind every successful prepared profile to the selected manifest.

    Stable and base IDs, exact profile JSON, display name, axis conditions,
    sample ID, and pair ID are checked for the complete artifact before any
    setting, question, or actor helper can run.  A prepared subset is valid;
    every row in that subset must still be an exact canonical snapshot.
    """

    canonical_profiles = load_profiles(
        canonical_manifest,
        profile_root=canonical_profile_root,
    )
    prepared: list[JsonObject] = []
    sample_ids: set[str] = set()
    profile_ids: set[str] = set()
    for line_number, record in enumerate(iter_jsonl(prepared_path), 1):
        if record.get("status") != "ok":
            continue
        context = f"successful prepared PersonaGym line {line_number}"
        if record.get("benchmark") != "personagym":
            raise ValueError(f"{context} is not a PersonaGym artifact")
        if record.get("artifact") != "prepared_profile":
            raise ValueError(f"{context} is not a prepared_profile artifact")
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError(f"{context} requires a non-empty sample_id")
        if sample_id in sample_ids:
            raise ValueError(f"Prepared PersonaGym input repeats sample_id {sample_id!r}")
        sample_ids.add(sample_id)
        context = f"prepared PersonaGym sample {sample_id!r}"

        profile_id = record.get("profile_id")
        if not isinstance(profile_id, str) or not profile_id.strip():
            raise ValueError(f"{context} requires a non-empty profile_id")
        if profile_id in profile_ids:
            raise ValueError(f"Prepared PersonaGym input repeats profile_id {profile_id!r}")
        profile_ids.add(profile_id)
        expected = canonical_profiles.get(profile_id)
        if expected is None:
            raise ValueError(f"{context} profile_id is absent from the selected profile manifest")
        validate_profile_snapshot(record, expected, context=context)

        expected_sample_id = _sample_id(expected)
        if sample_id != expected_sample_id:
            raise ValueError(
                f"{context} sample_id does not match its profile identity and axis conditions"
            )
        expected_pair_id = f"personagym:{slug(expected.base_profile_id)}"
        if record.get("pair_id") != expected_pair_id:
            raise ValueError(f"{context} pair_id does not match its base_profile_id")
        prepared.append(record)

    return prepared


def profiles_from_validated_prepared(
    records: list[JsonObject],
) -> dict[str, CanonicalProfile]:
    """Convert already validated successful snapshots into run profiles."""

    return {
        str(record["profile_id"]): CanonicalProfile(
            profile_id=str(record["profile_id"]),
            base_profile_id=str(record["base_profile_id"]),
            profile=dict(record["profile"]),
            conditions=dict(record["conditions"]),
            metadata={
                key: value for key, value in record.items() if key not in {"profile", "conditions"}
            },
        )
        for record in records
    }


__all__ = ["profiles_from_validated_prepared", "validate_personagym_prepared"]
