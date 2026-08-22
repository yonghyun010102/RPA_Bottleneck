"""Validation for canonical profile files, manifests, and CoSER mappings."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .loader import (
    DEFAULT_GROUP_MAPPINGS_PATH,
    DEFAULT_LEGACY_GROUP_MAPPINGS_PATH,
    DEFAULT_MANIFEST_PATH,
    load_manifest,
    load_profile,
    resolve_profile_path,
)
from .schema import PROFILE_TOP_LEVEL_KEYS, ProfileManifestEntry

PROFILE_SHAPE: dict[str, Any] = {
    "Personal Attributes": {
        "Name": "scalar",
        "Age": "scalar",
        "Gender": "scalar",
        "Origin": "scalar",
        "Appearance": "scalar",
    },
    "Personality Traits": {
        "Big5": {
            "Extraversion": "scalar",
            "Conscientiousness": "scalar",
            "Agreeableness": "scalar",
            "Neuroticism": "scalar",
            "Openness": "scalar",
        },
        "Preference": {"Like": "scalar", "Hate": "scalar"},
        "Character": {
            "Positive Traits": "scalar",
            "Negative Traits": "scalar",
        },
    },
    "Interpersonal Relationships": {
        "Social Interaction": {
            "In normal situations": "scalar",
            "In close relationships": "scalar",
            "In conflict situations": "scalar",
        },
        "Relationships": {
            "Positive Relationships": "string_list",
            "Negative Relationships": "string_list",
            "Neutral Relationships": "string_list",
        },
    },
    "Motivations": {
        "Goal": "scalar",
        "Morality": "scalar",
        "Worldview": "scalar",
    },
    "Abilities": {
        "Knowledge and Skills": {
            "Skills/Expertise": "scalar",
            "Education": "scalar",
        },
        "Emotional Abilities": {
            "Commonly felt emotions": "scalar",
            "Ability to regulate emotions": "scalar",
            "Way of expressing emotions": "scalar",
        },
    },
}

PROFILE_ID_PATTERN = re.compile(r"^rpa-\d{4}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: str | Path) -> str:
    """Return the lowercase SHA-256 digest of a file's exact bytes."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_node(value: Any, shape: Any, path: str, errors: list[str]) -> None:
    if shape == "scalar":
        if value is not None and not isinstance(value, str):
            errors.append(f"{path}: expected string or null, got {type(value).__name__}")
        return
    if shape == "string_list":
        if not isinstance(value, list):
            errors.append(f"{path}: expected list, got {type(value).__name__}")
            return
        for index, item in enumerate(value):
            if not isinstance(item, str):
                errors.append(f"{path}[{index}]: expected string, got {type(item).__name__}")
        return
    if not isinstance(value, dict):
        errors.append(f"{path}: expected object, got {type(value).__name__}")
        return
    expected_keys = set(shape)
    actual_keys = set(value)
    missing = expected_keys - actual_keys
    unknown = actual_keys - expected_keys
    if missing:
        errors.append(f"{path}: missing keys {sorted(missing)}")
    if unknown:
        errors.append(f"{path}: unknown keys {sorted(unknown)}")
    for key in shape.keys() & value.keys():
        child_path = f"{path}.{key}" if path else key
        _validate_node(value[key], shape[key], child_path, errors)


def validate_profile(
    profile: Mapping[str, Any],
    *,
    expected_name: str | None = None,
) -> list[str]:
    """Validate the exact structured-profile shape and optional display name."""

    errors: list[str] = []
    _validate_node(dict(profile), PROFILE_SHAPE, "", errors)
    if tuple(profile.keys()) != PROFILE_TOP_LEVEL_KEYS:
        if set(profile.keys()) == set(PROFILE_TOP_LEVEL_KEYS):
            errors.append("top-level keys are not in canonical order")
    personal_attributes = profile.get("Personal Attributes")
    if expected_name is not None and isinstance(personal_attributes, dict):
        actual_name = personal_attributes.get("Name")
        if actual_name != expected_name:
            errors.append(
                f"Personal Attributes.Name is {actual_name!r}, expected {expected_name!r}"
            )
    return errors


def validate_manifest_entry(
    entry: ProfileManifestEntry,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> list[str]:
    """Validate identifiers, file containment, checksum, and profile content."""

    errors: list[str] = []
    if not PROFILE_ID_PATTERN.fullmatch(entry.profile_id):
        errors.append(f"{entry.profile_id}: invalid stable ID format")
    if not SHA256_PATTERN.fullmatch(entry.sha256):
        errors.append(f"{entry.profile_id}: invalid SHA-256 format")
    try:
        path = resolve_profile_path(entry, manifest_path)
    except ValueError as exc:
        return [f"{entry.profile_id}: {exc}"]
    if not path.is_file():
        return [f"{entry.profile_id}: profile file does not exist: {path}"]
    actual_hash = sha256_file(path)
    if actual_hash != entry.sha256:
        errors.append(f"{entry.profile_id}: checksum mismatch ({actual_hash} != {entry.sha256})")
    try:
        profile = load_profile(entry, manifest_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"{entry.profile_id}: cannot load profile: {exc}")
        return errors
    errors.extend(
        f"{entry.profile_id}: {message}"
        for message in validate_profile(profile, expected_name=entry.display_name)
    )
    return errors


def _mapping_groups(value: Any, label: str, errors: list[str]) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        errors.append(f"group mapping {label!r} must be a list")
        return []
    groups: list[dict[str, Any]] = []
    for index, group in enumerate(value):
        if not isinstance(group, dict):
            errors.append(f"group mapping {label!r}[{index}] must be an object")
            continue
        if set(group) != {"group_id", "familiarity", "profile_ids"}:
            errors.append(f"group mapping {label!r}[{index}] has invalid fields")
            continue
        if not isinstance(group["group_id"], str):
            errors.append(f"group mapping {label!r}[{index}] has invalid group_id")
            continue
        if group["familiarity"] not in {"known", "unknown"}:
            errors.append(f"group mapping {label!r}[{index}] has invalid familiarity")
            continue
        if not isinstance(group["profile_ids"], list) or not all(
            isinstance(item, str) for item in group["profile_ids"]
        ):
            errors.append(f"group mapping {label!r}[{index}] has invalid profile_ids")
            continue
        groups.append(group)
    return groups


def validate_group_mappings(
    entries: Sequence[ProfileManifestEntry],
    path: str | Path = DEFAULT_GROUP_MAPPINGS_PATH,
    *,
    corrected: bool = True,
) -> list[str]:
    """Validate one directly consumable CoSER group mapping file."""

    errors: list[str] = []
    mapping_path = Path(path)
    try:
        with mapping_path.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot load group mappings: {exc}"]
    if not isinstance(document, dict):
        return ["group mapping document must be a JSON object"]
    if document.get("position_base") != 0:
        errors.append("group mapping position_base must be 0")
    entry_by_id = {entry.profile_id: entry for entry in entries}
    label = str(document.get("mapping_kind") or mapping_path.stem)
    groups = _mapping_groups(document.get("groups"), label, errors)
    for group in groups:
        for profile_id in group["profile_ids"]:
            if profile_id not in entry_by_id:
                errors.append(f"group mapping {label!r} references unknown ID {profile_id}")

    corrected_positions: dict[str, tuple[str, int, str]] = {}
    mapped_ids: list[str] = []
    for group in groups:
        group_id = group["group_id"]
        familiarity = group["familiarity"]
        for position, profile_id in enumerate(group["profile_ids"]):
            mapped_ids.append(profile_id)
            if corrected and profile_id in corrected_positions:
                errors.append(f"corrected mapping repeats {profile_id}")
            corrected_positions[profile_id] = (group_id, position, familiarity)
    if corrected:
        expected_ids = {entry.profile_id for entry in entries if entry.coser_group_id is not None}
        if set(mapped_ids) != expected_ids:
            missing = sorted(expected_ids - set(mapped_ids))
            extra = sorted(set(mapped_ids) - expected_ids)
            errors.append(f"corrected mapping coverage mismatch: missing={missing}, extra={extra}")
        for entry in entries:
            mapped = corrected_positions.get(entry.profile_id)
            if entry.coser_group_id is None:
                if mapped is not None:
                    errors.append(
                        f"{entry.profile_id}: unmapped manifest profile appears in corrected groups"
                    )
                continue
            expected = (
                entry.coser_group_id,
                entry.coser_group_position,
                entry.familiarity,
            )
            if mapped != expected:
                errors.append(
                    f"{entry.profile_id}: manifest group {expected!r} != corrected {mapped!r}"
                )

    declared_stats = document.get("statistics")
    actual_stats = {
        "groups": len(groups),
        "slots": len(mapped_ids),
        "unique_profile_ids": len(set(mapped_ids)),
        "duplicate_slots": len(mapped_ids) - len(set(mapped_ids)),
    }
    if isinstance(declared_stats, dict) and declared_stats != actual_stats:
        errors.append(
            f"mapping statistics for {label!r} are {declared_stats!r}, expected {actual_stats!r}"
        )
    return errors


def validate_dataset(
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    group_mappings_path: str | Path = DEFAULT_GROUP_MAPPINGS_PATH,
) -> list[str]:
    """Run all offline validation checks for the canonical profile pool."""

    try:
        entries = load_manifest(manifest_path)
    except (OSError, ValueError) as exc:
        return [f"cannot load manifest: {exc}"]
    errors: list[str] = []
    expected_sequence = [f"rpa-{index:04d}" for index in range(1, len(entries) + 1)]
    actual_sequence = [entry.profile_id for entry in entries]
    if actual_sequence != expected_sequence:
        errors.append("manifest profile IDs are not a contiguous canonical sequence")

    for entry in entries:
        errors.extend(validate_manifest_entry(entry, manifest_path))

    group_positions = [
        (entry.coser_group_id, entry.coser_group_position)
        for entry in entries
        if entry.coser_group_id is not None
    ]
    duplicates = [position for position, count in Counter(group_positions).items() if count > 1]
    if duplicates:
        errors.append(f"manifest repeats CoSER positions: {duplicates}")
    errors.extend(validate_group_mappings(entries, group_mappings_path))
    for legacy_path in (DEFAULT_LEGACY_GROUP_MAPPINGS_PATH,):
        if legacy_path.exists():
            errors.extend(validate_group_mappings(entries, legacy_path, corrected=False))
    return errors


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone profile validation command-line interface."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--group-mappings", type=Path, default=DEFAULT_GROUP_MAPPINGS_PATH)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Validate the dataset and return a process-friendly exit code."""

    args = build_parser().parse_args(argv)
    errors = validate_dataset(args.manifest, args.group_mappings)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    entries = load_manifest(args.manifest)
    print(f"Validated {len(entries)} canonical profiles.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
