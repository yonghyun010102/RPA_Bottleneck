"""Validate prepared CoSER artifacts against their selected manifests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmarks.manifest import (
    CanonicalGroup,
    CanonicalProfile,
    load_groups,
    load_profiles,
    validate_profile_snapshot,
)
from benchmarks.pairing import coser_pair_fingerprint, validate_stored_fingerprint
from benchmarks.protocols import JsonObject, iter_jsonl, slug

from .prepare import _condition_tag, _sample_conditions
from .prompts import SCENARIO_STYLES


def _required_text(value: Any, field: str, *, context: str) -> str:
    """Return one required non-empty text field or fail with context."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} requires a non-empty {field}")
    return value


def _profiles_by_base_id(
    profiles: Mapping[str, CanonicalProfile],
) -> dict[str, CanonicalProfile]:
    """Index a selected axis manifest by stable source profile identity."""

    by_base_id: dict[str, CanonicalProfile] = {}
    duplicates: dict[str, list[str]] = {}
    for profile in profiles.values():
        prior = by_base_id.get(profile.base_profile_id)
        if prior is None:
            by_base_id[profile.base_profile_id] = profile
            continue
        duplicates.setdefault(profile.base_profile_id, [prior.profile_id]).append(
            profile.profile_id
        )
    if duplicates:
        details = ", ".join(
            f"{base_id}={profile_ids}" for base_id, profile_ids in sorted(duplicates.items())
        )
        raise ValueError(
            f"Selected CoSER profile manifest has ambiguous base_profile_id values: {details}"
        )
    return by_base_id


def _validate_actor_shape(
    actor: Mapping[str, Any],
    *,
    slot: int,
    context: str,
) -> None:
    """Validate fields needed even when no canonical manifest is supplied."""

    _required_text(actor.get("profile_id"), "profile_id", context=context)
    _required_text(actor.get("base_profile_id"), "base_profile_id", context=context)
    _required_text(actor.get("name"), "name", context=context)
    if not isinstance(actor.get("profile"), Mapping):
        raise ValueError(f"{context} requires an object profile body")
    if not isinstance(actor.get("conditions"), Mapping):
        raise ValueError(f"{context} requires an object conditions field")
    speaker_id = actor.get("speaker_id")
    if speaker_id is not None and speaker_id != f"actor-{slot + 1}":
        raise ValueError(
            f"{context} speaker_id {speaker_id!r} does not match ordered slot {slot + 1}"
        )


def _resolve_expected_actors(
    actors: Sequence[Mapping[str, Any]],
    *,
    profiles: Mapping[str, CanonicalProfile] | None,
    profiles_by_base_id: Mapping[str, CanonicalProfile] | None,
    group: CanonicalGroup | None,
    context: str,
) -> list[CanonicalProfile] | None:
    """Resolve each actor slot to the exact selected manifest profile."""

    if group is not None:
        if len(group.profile_ids) != 3:
            raise ValueError(
                f"Selected CoSER group {group.group_id!r} has {len(group.profile_ids)} "
                "profile slots; expected exactly 3"
            )
        actor_base_ids = tuple(str(actor.get("base_profile_id", "")) for actor in actors)
        if actor_base_ids != group.profile_ids:
            raise ValueError(
                f"{context} actor base_profile_id slots do not match the selected "
                f"group mapping for {group.group_id!r}"
            )
        if profiles_by_base_id is None:
            return None
        missing = [base_id for base_id in group.profile_ids if base_id not in profiles_by_base_id]
        if missing:
            raise ValueError(
                f"{context} group slots have no selected manifest profiles for "
                f"base_profile_id values: {missing}"
            )
        return [profiles_by_base_id[base_id] for base_id in group.profile_ids]

    if profiles is None:
        return None
    expected: list[CanonicalProfile] = []
    for slot, actor in enumerate(actors):
        profile_id = str(actor.get("profile_id", ""))
        profile = profiles.get(profile_id)
        if profile is None:
            raise ValueError(
                f"{context} actor slot {slot + 1} references profile_id "
                f"{profile_id!r}, which is absent from the selected profile manifest"
            )
        expected.append(profile)
    return expected


def validate_coser_prepared(
    prepared_path: str | Path,
    *,
    profile_manifest: str | Path | None = None,
    group_mapping: str | Path | None = None,
    dataset_version: str | None = None,
    profile_root: str | Path | None = None,
) -> list[JsonObject]:
    """Validate all successful CoSER rows atomically before simulation.

    When the canonical profile manifest and group mapping are supplied, every
    embedded actor must exactly match the selected axis profile and its stable
    group slot.  The validator also recomputes session conditions, sample IDs,
    pair IDs, and paired-unit fingerprints.  It returns the validated rows so
    :func:`run_coser` can avoid reading a different artifact after validation.
    """

    if dataset_version is not None and dataset_version not in {"corrected", "legacy"}:
        raise ValueError("dataset_version must be 'corrected' or 'legacy'")
    if group_mapping is not None and profile_manifest is None:
        # Slot identity remains useful without bodies, but accepting this
        # combination would make callers believe the full boundary was bound.
        raise ValueError("group_mapping validation requires profile_manifest")

    profiles = (
        load_profiles(profile_manifest, profile_root=profile_root)
        if profile_manifest is not None
        else None
    )
    profiles_by_base_id = _profiles_by_base_id(profiles) if profiles is not None else None
    groups = load_groups(group_mapping) if group_mapping is not None else []
    groups_by_id = {group.group_id: group for group in groups}
    if len(groups_by_id) != len(groups):
        raise ValueError("Selected CoSER group mapping contains duplicate group IDs")
    if dataset_version == "corrected":
        corrected_slots = [profile_id for group in groups for profile_id in group.profile_ids]
        if len(corrected_slots) != len(set(corrected_slots)):
            raise ValueError(
                "Corrected CoSER group mapping must use every profile slot at most once"
            )

    prepared: list[JsonObject] = []
    sample_ids: set[str] = set()
    group_slots: set[tuple[str, int]] = set()
    for line_number, sample in enumerate(iter_jsonl(prepared_path), 1):
        if sample.get("status") != "ok":
            continue
        context = f"successful prepared CoSER line {line_number}"
        if sample.get("benchmark") != "coser":
            raise ValueError(f"{context} is not a CoSER artifact")
        sample_id = _required_text(sample.get("sample_id"), "sample_id", context=context)
        if sample_id in sample_ids:
            raise ValueError(f"Prepared CoSER input repeats sample_id {sample_id!r}")
        sample_ids.add(sample_id)
        context = f"prepared CoSER sample {sample_id!r}"

        group_id = _required_text(sample.get("group_id"), "group_id", context=context)
        base_group_id = _required_text(
            sample.get("base_group_id"), "base_group_id", context=context
        )
        scenario = _required_text(sample.get("scenario"), "scenario", context=context)
        del scenario  # Validation is intentionally byte-preserving, not normalizing.
        scenario_index = sample.get("scenario_index")
        if (
            not isinstance(scenario_index, int)
            or isinstance(scenario_index, bool)
            or not 0 <= scenario_index < len(SCENARIO_STYLES)
        ):
            raise ValueError(f"{context} has an invalid scenario_index")
        group_slot = (group_id, scenario_index)
        if group_slot in group_slots:
            raise ValueError(
                f"Prepared CoSER input repeats scenario_index {scenario_index} "
                f"for group {group_id!r}"
            )
        group_slots.add(group_slot)

        prepare_mode = sample.get("prepare_mode")
        if prepare_mode not in {"corrected", "legacy"}:
            raise ValueError(f"{context} has invalid prepare_mode {prepare_mode!r}")
        if dataset_version is not None and prepare_mode != dataset_version:
            raise ValueError(
                f"{context} uses prepare_mode {prepare_mode!r}, not selected "
                f"dataset_version {dataset_version!r}"
            )
        expected_requested_type = tuple(SCENARIO_STYLES)[scenario_index]
        if sample.get("requested_scenario_type") != expected_requested_type:
            raise ValueError(f"{context} requested_scenario_type does not match scenario_index")
        scenario_type = sample.get("scenario_type")
        allowed_scenario_types = (
            {expected_requested_type}
            if prepare_mode == "corrected"
            else {expected_requested_type, "conflict"}
        )
        if scenario_type not in allowed_scenario_types:
            raise ValueError(f"{context} has a scenario_type inconsistent with prepare_mode")

        raw_actors = sample.get("actors")
        if (
            not isinstance(raw_actors, Sequence)
            or isinstance(raw_actors, (str, bytes))
            or len(raw_actors) != 3
            or not all(isinstance(actor, Mapping) for actor in raw_actors)
        ):
            raise ValueError(f"{context} must contain exactly three actor objects")
        actors = list(raw_actors)
        for slot, actor in enumerate(actors):
            _validate_actor_shape(
                actor,
                slot=slot,
                context=f"{context} actor slot {slot + 1}",
            )

        group = groups_by_id.get(group_id) if groups else None
        if groups and group is None:
            raise ValueError(
                f"{context} references group_id {group_id!r}, which is absent from "
                "the selected group mapping"
            )
        if group is not None and base_group_id != group.base_group_id:
            raise ValueError(f"{context} base_group_id does not match the selected group mapping")
        expected_actors = _resolve_expected_actors(
            actors,
            profiles=profiles,
            profiles_by_base_id=profiles_by_base_id,
            group=group,
            context=context,
        )
        if expected_actors is not None:
            for slot, (actor, expected_profile) in enumerate(
                zip(actors, expected_actors, strict=True),
                1,
            ):
                validate_profile_snapshot(
                    actor,
                    expected_profile,
                    context=f"{context} actor slot {slot}",
                )

        if group is not None:
            expected_conditions = _sample_conditions(group, actors)
        else:
            raw_conditions = sample.get("conditions")
            if not isinstance(raw_conditions, Mapping):
                raise ValueError(f"{context} requires an object conditions field")
            expected_conditions = dict(raw_conditions)
        if sample.get("conditions") != expected_conditions:
            raise ValueError(
                f"{context} session conditions do not match its selected group/profile axes"
            )

        expected_sample_id = (
            f"coser:{slug(group_id)}:{_condition_tag(expected_conditions)}:{scenario_index + 1}"
        )
        if sample_id != expected_sample_id:
            raise ValueError(
                f"{context} sample_id does not match its group, conditions, and scenario slot"
            )
        expected_pair_id = f"coser:{slug(base_group_id)}:{scenario_index + 1}"
        if sample.get("pair_id") != expected_pair_id:
            raise ValueError(f"{context} pair_id does not match its base group and scenario slot")
        pair_fingerprint = coser_pair_fingerprint(sample)
        validate_stored_fingerprint(sample, pair_fingerprint, context=context)
        prepared.append(sample)

    return prepared


__all__ = ["validate_coser_prepared"]
