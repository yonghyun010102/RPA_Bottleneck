"""Reuse prepared CoSER scenarios with another profile-axis manifest.

This module deliberately has no model-backend dependency.  It makes paired
axis experiments reproducible by changing only the character profiles while
retaining each prepared scenario, pair identifier, and actor-slot order.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.generation_inputs import (
    generation_input_fingerprint,
    semantic_json_value,
)
from benchmarks.manifest import (
    CanonicalGroup,
    CanonicalProfile,
    load_groups,
    load_profiles,
    profile_name,
)
from benchmarks.pairing import coser_pair_fingerprint, validate_stored_fingerprint
from benchmarks.protocols import JsonObject, append_jsonl, iter_jsonl, slug

from .prepare import _condition_tag, _normalize_scenario_text, _sample_conditions


@dataclass(frozen=True)
class RebindSummary:
    """Counts from one credential-free prepared-scenario rebind."""

    groups: int
    written: int
    skipped: int


def _required_text(record: Mapping[str, Any], key: str, *, context: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} requires a non-empty {key!r}")
    return value


def _latest_records(path: str | Path) -> list[JsonObject]:
    """Return the latest record per sample ID while retaining first-seen order."""

    order: list[str] = []
    latest: dict[str, JsonObject] = {}
    for line_number, record in enumerate(iter_jsonl(path), 1):
        sample_id = _required_text(record, "sample_id", context=f"source line {line_number}")
        if sample_id not in latest:
            order.append(sample_id)
        latest[sample_id] = record
    return [latest[sample_id] for sample_id in order]


def _profiles_by_base_id(
    profiles: Mapping[str, CanonicalProfile],
) -> dict[str, CanonicalProfile]:
    by_base_id: dict[str, CanonicalProfile] = {}
    duplicates: dict[str, list[str]] = {}
    for profile in profiles.values():
        previous = by_base_id.get(profile.base_profile_id)
        if previous is None:
            by_base_id[profile.base_profile_id] = profile
            continue
        duplicates.setdefault(profile.base_profile_id, [previous.profile_id]).append(
            profile.profile_id
        )
    if duplicates:
        details = ", ".join(
            f"{base_id}={profile_ids}" for base_id, profile_ids in sorted(duplicates.items())
        )
        raise ValueError(f"Profile manifest has ambiguous base_profile_id values: {details}")
    return by_base_id


def _rebound_actors(
    source: Mapping[str, Any],
    profiles_by_base_id: Mapping[str, CanonicalProfile],
) -> list[JsonObject]:
    raw_actors = source.get("actors")
    if (
        not isinstance(raw_actors, Sequence)
        or isinstance(raw_actors, (str, bytes))
        or len(raw_actors) != 3
    ):
        raise ValueError(
            f"Prepared sample {source.get('sample_id')!r} must contain exactly three actors"
        )

    actors: list[JsonObject] = []
    missing: list[str] = []
    for slot, raw_actor in enumerate(raw_actors):
        if not isinstance(raw_actor, Mapping):
            raise ValueError(
                f"Prepared sample {source.get('sample_id')!r} actor slot {slot} is not an object"
            )
        source_profile_id = _required_text(
            raw_actor,
            "profile_id",
            context=f"prepared sample {source.get('sample_id')!r} actor slot {slot}",
        )
        raw_base_id = raw_actor.get("base_profile_id") or source_profile_id
        base_profile_id = str(raw_base_id).strip()
        if not base_profile_id:
            raise ValueError(
                f"Prepared sample {source.get('sample_id')!r} actor slot {slot} "
                "has an empty base_profile_id"
            )
        profile = profiles_by_base_id.get(base_profile_id)
        if profile is None:
            missing.append(base_profile_id)
            continue
        actors.append(
            {
                "profile_id": profile.profile_id,
                "base_profile_id": profile.base_profile_id,
                "name": profile_name(profile),
                "profile": copy.deepcopy(profile.profile),
                "conditions": copy.deepcopy(profile.conditions),
            }
        )
    if missing:
        raise ValueError(
            f"Prepared sample {source.get('sample_id')!r} has no replacement profiles "
            f"for base_profile_id values: {missing}"
        )
    return actors


def _rebind_record(
    source: Mapping[str, Any],
    profiles_by_base_id: Mapping[str, CanonicalProfile],
) -> JsonObject:
    sample_id = _required_text(source, "sample_id", context="prepared CoSER record")
    _required_text(source, "pair_id", context=f"prepared sample {sample_id!r}")
    group_id = _required_text(source, "group_id", context=f"prepared sample {sample_id!r}")
    base_group_id = _required_text(
        source, "base_group_id", context=f"prepared sample {sample_id!r}"
    )
    scenario = source.get("scenario")
    if not isinstance(scenario, str) or not scenario.strip():
        raise ValueError(f"Prepared sample {sample_id!r} has no reusable scenario")
    scenario_index = source.get("scenario_index")
    if (
        not isinstance(scenario_index, int)
        or isinstance(scenario_index, bool)
        or scenario_index < 0
    ):
        raise ValueError(f"Prepared sample {sample_id!r} has an invalid scenario_index")

    source_fingerprint = coser_pair_fingerprint(source)
    validate_stored_fingerprint(
        source,
        source_fingerprint,
        context=f"prepared sample {sample_id!r}",
        # This permits one-time migration of older local prepared artifacts.
        # Every rebound output is fingerprinted below, and later boundaries
        # require the value to be present and correct.
        required=False,
    )

    actors = _rebound_actors(source, profiles_by_base_id)
    source_conditions = source.get("conditions")
    if source_conditions is not None and not isinstance(source_conditions, Mapping):
        raise ValueError(f"Prepared sample {sample_id!r} conditions must be an object")
    group = CanonicalGroup(
        group_id=group_id,
        base_group_id=base_group_id,
        profile_ids=tuple(actor["profile_id"] for actor in actors),
        conditions=dict(source_conditions or {}),
    )
    conditions = _sample_conditions(group, actors)
    rebound_sample_id = f"coser:{slug(group_id)}:{_condition_tag(conditions)}:{scenario_index + 1}"

    # Copying the record preserves the exact scenario text, plot summary,
    # requested style, generated model provenance, and pair ID.  The source
    # generation fingerprint belongs to the original scenario-generation
    # request, however, so retain it under an explicit provenance name instead
    # of presenting it as a digest of the rebound actor profiles.
    rebound = copy.deepcopy(dict(source))
    source_generation_fingerprint = rebound.pop("generation_input_fingerprint", None)
    rebound.update(
        {
            "sample_id": rebound_sample_id,
            "actors": actors,
            "conditions": conditions,
            "rebound_from_sample_id": sample_id,
            "status": "ok",
        }
    )
    rebound_fingerprint = coser_pair_fingerprint(rebound)
    if rebound_fingerprint != source_fingerprint:
        raise ValueError(
            f"Prepared sample {sample_id!r} changed its paired CoSER unit during rebind"
        )
    rebound["pair_fingerprint"] = rebound_fingerprint
    rebound["source_generation_input_fingerprint"] = source_generation_fingerprint
    rebound["generation_input_fingerprint"] = generation_input_fingerprint(
        "coser.prepare.rebind",
        {
            "source": {
                "sample_id": sample_id,
                "pair_id": rebound["pair_id"],
                "pair_fingerprint": source_fingerprint,
                "generation_input_fingerprint": source_generation_fingerprint,
            },
            "target": {
                "sample_id": rebound_sample_id,
                "actors": semantic_json_value(actors, context="rebound.actors"),
                "conditions": semantic_json_value(
                    conditions,
                    context="rebound.conditions",
                ),
            },
        },
    )
    return rebound


def _latest_output_by_id(path: str | Path) -> dict[str, JsonObject]:
    latest: dict[str, JsonObject] = {}
    for line_number, record in enumerate(iter_jsonl(path), 1):
        sample_id = _required_text(record, "sample_id", context=f"output line {line_number}")
        latest[sample_id] = record
    return latest


def _select_source_records(
    records: Sequence[JsonObject],
    *,
    expected_mode: str | None,
    group_mapping: str | Path | None,
    group_limit: int | None,
    scenarios_per_group: int | None,
) -> list[JsonObject]:
    """Validate reuse provenance and apply explicit group/scenario limits."""

    if expected_mode is not None and expected_mode not in {"corrected", "legacy"}:
        raise ValueError("expected_mode must be 'corrected' or 'legacy'")
    if group_limit is not None and group_limit < 1:
        raise ValueError("group_limit must be positive when supplied")
    if scenarios_per_group is not None and not 1 <= scenarios_per_group <= 3:
        raise ValueError("scenarios_per_group must be between 1 and 3")

    source_group_order: list[str] = []
    for record in records:
        group_id = _required_text(record, "group_id", context="prepared CoSER source")
        if group_id not in source_group_order:
            source_group_order.append(group_id)
        if expected_mode is not None and record.get("prepare_mode") != expected_mode:
            raise ValueError(
                f"Prepared sample {record.get('sample_id')!r} uses mode "
                f"{record.get('prepare_mode')!r}, not requested {expected_mode!r}"
            )

    groups_by_id: dict[str, CanonicalGroup] = {}
    mapping_order: list[str] = []
    if group_mapping is not None:
        groups = load_groups(group_mapping)
        groups_by_id = {group.group_id: group for group in groups}
        mapping_order = [group.group_id for group in groups]
        unknown = sorted(set(source_group_order) - set(groups_by_id))
        if unknown:
            raise ValueError(
                f"Prepared source groups are absent from the selected mapping: {unknown}"
            )
        for record in records:
            group_id = str(record["group_id"])
            raw_actors = record.get("actors")
            if not isinstance(raw_actors, Sequence) or isinstance(raw_actors, (str, bytes)):
                raise ValueError(f"Prepared sample {record.get('sample_id')!r} has invalid actors")
            actor_base_ids = tuple(
                str(actor.get("base_profile_id") or actor.get("profile_id") or "")
                if isinstance(actor, Mapping)
                else ""
                for actor in raw_actors
            )
            expected_ids = groups_by_id[group_id].profile_ids
            if actor_base_ids != expected_ids:
                raise ValueError(
                    f"Prepared sample {record.get('sample_id')!r} actor slots do not match "
                    f"the selected group mapping for {group_id!r}"
                )

    if group_limit is None:
        selected_group_ids = source_group_order
    elif mapping_order:
        selected_group_ids = mapping_order[:group_limit]
        missing_groups = [
            group_id for group_id in selected_group_ids if group_id not in source_group_order
        ]
        if missing_groups:
            raise ValueError(
                "Prepared source does not contain every group selected by --group-limit: "
                f"{missing_groups}"
            )
    else:
        selected_group_ids = source_group_order[:group_limit]

    selected_set = set(selected_group_ids)
    selected = [record for record in records if str(record["group_id"]) in selected_set]
    if scenarios_per_group is not None:
        filtered: list[JsonObject] = []
        for group_id in selected_group_ids:
            by_index: dict[int, JsonObject] = {}
            for record in selected:
                if str(record["group_id"]) != group_id:
                    continue
                index = record.get("scenario_index")
                if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                    raise ValueError(
                        f"Prepared sample {record.get('sample_id')!r} has an invalid scenario_index"
                    )
                if index in by_index:
                    raise ValueError(
                        f"Prepared source repeats scenario_index {index} for group {group_id!r}"
                    )
                by_index[index] = record
            missing = [index for index in range(scenarios_per_group) if index not in by_index]
            if missing:
                raise ValueError(
                    f"Prepared source group {group_id!r} lacks requested "
                    f"scenario indices: {missing}"
                )
            filtered.extend(by_index[index] for index in range(scenarios_per_group))
        selected = filtered
    if not selected:
        raise ValueError("No prepared CoSER samples remain after applying reuse selectors")
    normalized_by_group: dict[str, dict[str, str]] = {}
    for record in selected:
        if record.get("status") != "ok":
            continue
        group_id = str(record["group_id"])
        scenario = _required_text(
            record,
            "scenario",
            context=f"prepared sample {record.get('sample_id')!r}",
        )
        normalized = _normalize_scenario_text(scenario)
        seen = normalized_by_group.setdefault(group_id, {})
        prior = seen.get(normalized)
        if prior is not None:
            raise ValueError(
                f"Prepared source scenarios {prior!r} and {record.get('sample_id')!r} "
                f"are duplicates within group {group_id!r} after case/whitespace normalization"
            )
        seen[normalized] = str(record.get("sample_id"))
    return selected


def rebind_prepared_coser(
    source_prepared: str | Path,
    profile_manifest: str | Path,
    output_path: str | Path,
    *,
    profile_root: str | Path | None = None,
    expected_mode: str | None = None,
    group_mapping: str | Path | None = None,
    group_limit: int | None = None,
    scenarios_per_group: int | None = None,
) -> RebindSummary:
    """Bind existing CoSER scenarios to profiles from another axis manifest.

    Actor slots are resolved by ``base_profile_id`` and retain their original
    order, including intentional duplicate slots in a legacy mapping.  Scenario
    text and ``pair_id`` values are copied byte-for-byte as Python strings.  New
    sample IDs are derived from the source group, target conditions, and source
    scenario index using the same rule as :func:`prepare_coser`.

    Calling this function again with the same inputs resumes without appending
    duplicates.  If an existing successful sample has the same ID but different
    content, a collision error is raised instead of silently accepting stale
    data.
    """

    source_path = Path(source_prepared)
    target_path = Path(output_path)
    if source_path.resolve() == target_path.resolve():
        raise ValueError("source_prepared and output_path must be different files")
    if not source_path.is_file():
        raise FileNotFoundError(f"Prepared CoSER source does not exist: {source_path}")

    source_records = _latest_records(source_path)
    if not source_records:
        raise ValueError(f"Prepared CoSER source is empty: {source_path}")
    source_records = _select_source_records(
        source_records,
        expected_mode=expected_mode,
        group_mapping=group_mapping,
        group_limit=group_limit,
        scenarios_per_group=scenarios_per_group,
    )
    failed_sources = [
        str(record["sample_id"]) for record in source_records if record.get("status") != "ok"
    ]
    if failed_sources:
        raise ValueError(
            "Cannot rebind unsuccessful prepared samples: " + ", ".join(failed_sources)
        )

    profiles = load_profiles(profile_manifest, profile_root=profile_root)
    profiles_by_base_id = _profiles_by_base_id(profiles)
    existing = _latest_output_by_id(target_path)
    emitted_ids: dict[str, str] = {}
    planned: list[JsonObject] = []
    group_ids: set[str] = set()

    for source in source_records:
        rebound = _rebind_record(source, profiles_by_base_id)
        rebound_id = str(rebound["sample_id"])
        source_id = str(source["sample_id"])
        previous_source = emitted_ids.get(rebound_id)
        if previous_source is not None:
            raise ValueError(
                f"Rebound sample ID collision {rebound_id!r} for source samples "
                f"{previous_source!r} and {source_id!r}"
            )
        emitted_ids[rebound_id] = source_id
        group_ids.add(str(rebound["group_id"]))
        planned.append(rebound)

    successful_existing = {
        sample_id for sample_id, record in existing.items() if record.get("status") == "ok"
    }
    stale_existing = sorted(successful_existing - set(emitted_ids))
    if stale_existing:
        raise ValueError(
            "CoSER rebind resume selection collision: successful output rows are "
            f"absent from the current source selection: {stale_existing}"
        )

    # Validate every successful resume candidate before appending any new row.
    # A collision late in the selection therefore cannot leave a partial run.
    for rebound in planned:
        rebound_id = str(rebound["sample_id"])
        prior = existing.get(rebound_id)
        if prior is not None and prior.get("status") == "ok":
            if prior != rebound:
                raise ValueError(
                    f"Resume collision for {rebound_id!r}: existing successful record "
                    "does not match the requested source scenario and profile manifest"
                )

    written = skipped = 0
    for rebound in planned:
        rebound_id = str(rebound["sample_id"])
        prior = existing.get(rebound_id)
        if prior is not None and prior.get("status") == "ok":
            skipped += 1
        else:
            append_jsonl(target_path, rebound)
            written += 1

    return RebindSummary(groups=len(group_ids), written=written, skipped=skipped)


__all__ = ["RebindSummary", "rebind_prepared_coser"]
