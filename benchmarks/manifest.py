"""Readers for the canonical profile manifest and CoSER group mapping."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .protocols import JsonObject, iter_jsonl


@dataclass(frozen=True)
class CanonicalProfile:
    """One stable profile identity, body, axis conditions, and provenance row."""

    profile_id: str
    base_profile_id: str
    profile: JsonObject
    conditions: JsonObject = field(default_factory=dict)
    metadata: JsonObject = field(default_factory=dict)


@dataclass(frozen=True)
class CanonicalGroup:
    """One ordered CoSER actor group with stable identity and conditions."""

    group_id: str
    base_group_id: str
    profile_ids: tuple[str, ...]
    conditions: JsonObject = field(default_factory=dict)
    summary: str = ""
    metadata: JsonObject = field(default_factory=dict)


def _read_records(path: Path, collection_key: str) -> list[Any]:
    if path.suffix.lower() == ".jsonl":
        return list(iter_jsonl(path))
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if isinstance(value, list):
        return value
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object or list in {path}")
    if collection_key in value:
        records = value[collection_key]
        if not isinstance(records, list):
            raise ValueError(f"{collection_key!r} must be a list in {path}")
        return records
    # A compact mapping such as {profile_id: {...}} or {group_id: [...]}.
    return [{"_mapping_key": key, "_mapping_value": item} for key, item in value.items()]


def _axis_conditions(record: Mapping[str, Any]) -> JsonObject:
    conditions = dict(record.get("conditions") or {})
    for axis in ("familiarity", "disposition", "structure", "facd"):
        if axis in record and axis not in conditions:
            conditions[axis] = record[axis]
    return conditions


def _load_profile_data(
    record: Mapping[str, Any],
    *,
    manifest_dir: Path,
    profile_root: Path | None,
) -> JsonObject:
    inline = record.get("profile")
    if isinstance(inline, dict):
        return dict(inline)
    inline = record.get("data")
    if isinstance(inline, dict):
        return dict(inline)
    if "Personal Attributes" in record:
        return {
            key: value
            for key, value in record.items()
            if not key.startswith("_")
            and key
            not in {
                "profile_id",
                "id",
                "base_profile_id",
                "conditions",
                "familiarity",
                "disposition",
                "structure",
                "facd",
            }
        }
    raw_path = (
        record.get("profile_path")
        or record.get("path")
        or record.get("file")
        or (inline if isinstance(inline, str) else None)
    )
    if not raw_path:
        raise ValueError("profile record needs inline profile data or a profile path")
    profile_path = Path(str(raw_path))
    if profile_path.is_absolute():
        raise ValueError("profile paths must be relative to the selected profile root")
    root = (profile_root if profile_root is not None else manifest_dir).resolve()
    profile_path = (root / profile_path).resolve()
    try:
        profile_path.relative_to(root)
    except ValueError as exc:
        raise ValueError("profile path escapes the selected profile root") from exc
    content = profile_path.read_bytes()
    expected_sha256 = record.get("sha256")
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or not re.fullmatch(
            r"[0-9a-fA-F]{64}", expected_sha256
        ):
            raise ValueError(f"Invalid SHA-256 checksum for profile {profile_path}")
        actual_sha256 = hashlib.sha256(content).hexdigest()
        if actual_sha256 != expected_sha256.lower():
            raise ValueError(f"SHA-256 mismatch for profile {profile_path}")
    try:
        value = json.loads(content.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError(f"Profile is not valid UTF-8: {profile_path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Profile must be a JSON object: {profile_path}")
    return value


def load_profiles(
    manifest_path: str | Path,
    *,
    profile_root: str | Path | None = None,
) -> dict[str, CanonicalProfile]:
    """Load canonical profiles from JSON or JSONL.

    Supported records use ``profile_id``/``id``, optional
    ``base_profile_id``, ``conditions``, and either inline ``profile`` data or
    ``profile_path``/``path``.  Relative profile paths are resolved from the
    manifest directory unless ``profile_root`` is supplied.
    """

    path = Path(manifest_path)
    root = Path(profile_root) if profile_root is not None else None
    result: dict[str, CanonicalProfile] = {}
    for raw_record in _read_records(path, "profiles"):
        if not isinstance(raw_record, dict):
            raise ValueError(f"Profile entries must be objects in {path}")
        record = dict(raw_record)
        if "_mapping_key" in record:
            mapping_value = record.pop("_mapping_value")
            mapping_key = str(record.pop("_mapping_key"))
            if not isinstance(mapping_value, dict):
                raise ValueError(f"Profile mapping value must be an object: {mapping_key}")
            record = {"profile_id": mapping_key, **mapping_value}
        profile_id = str(record.get("profile_id") or record.get("id") or "").strip()
        if not profile_id:
            raise ValueError(f"Profile record is missing profile_id in {path}")
        if profile_id in result:
            raise ValueError(f"Duplicate profile_id {profile_id!r} in {path}")
        profile = _load_profile_data(record, manifest_dir=path.parent, profile_root=root)
        base_profile_id = str(record.get("base_profile_id") or profile_id)
        excluded = {
            "profile",
            "data",
            "profile_path",
            "path",
            "file",
            "conditions",
        }
        metadata = {key: value for key, value in record.items() if key not in excluded}
        conditions = _axis_conditions(record)
        # Canonical pool profiles use the structured five-area schema.  Rewrite
        # manifests override this field explicitly for the structure axis.
        conditions.setdefault("structure", "structured")
        result[profile_id] = CanonicalProfile(
            profile_id=profile_id,
            base_profile_id=base_profile_id,
            profile=profile,
            conditions=conditions,
            metadata=metadata,
        )
    return result


def _member_ids(value: Any) -> list[str]:
    if isinstance(value, list):
        members: list[str] = []
        for item in value:
            if isinstance(item, str):
                members.append(item)
            elif isinstance(item, dict):
                member = item.get("profile_id") or item.get("id") or item.get("name")
                if member:
                    members.append(str(member))
            else:
                raise ValueError("Group members must be strings or objects")
        return members
    raise ValueError("Group profile_ids/members must be a list")


def load_groups(group_path: str | Path) -> list[CanonicalGroup]:
    """Load a group mapping from JSON or JSONL.

    Both one-record-per-group and one-record-per-membership representations are
    accepted.  Compact ``{group_id: [profile_ids...]}`` JSON is also supported.
    """

    path = Path(group_path)
    raw_records = _read_records(path, "groups")
    accumulated: dict[str, JsonObject] = {}
    order: list[str] = []
    for raw in raw_records:
        if not isinstance(raw, dict):
            raise ValueError(f"Group entries must be objects in {path}")
        record = dict(raw)
        if "_mapping_key" in record:
            mapping_key = str(record.pop("_mapping_key"))
            mapping_value = record.pop("_mapping_value")
            if isinstance(mapping_value, list):
                record = {"group_id": mapping_key, "profile_ids": mapping_value}
            elif isinstance(mapping_value, dict):
                record = {"group_id": mapping_key, **mapping_value}
            else:
                raise ValueError(f"Invalid group mapping value for {mapping_key!r}")
        group_id = str(
            record.get("group_id") or record.get("work_id") or record.get("id") or ""
        ).strip()
        if not group_id:
            raise ValueError(f"Group record is missing group_id in {path}")
        if group_id not in accumulated:
            order.append(group_id)
            accumulated[group_id] = {
                "profile_ids": [],
                "base_group_id": record.get("base_group_id") or group_id,
                "conditions": _axis_conditions(record),
                "summary": record.get("summary") or record.get("plot_summary") or "",
                "metadata": {},
            }
        target = accumulated[group_id]
        members_value = (
            record.get("profile_ids")
            or record.get("members")
            or record.get("profiles")
            or record.get("character_ids")
        )
        if members_value is not None:
            target["profile_ids"].extend(_member_ids(members_value))
        else:
            member = record.get("profile_id") or record.get("member_id")
            if member:
                target["profile_ids"].append(str(member))
        excluded = {
            "profile_ids",
            "members",
            "profiles",
            "character_ids",
            "profile_id",
            "member_id",
            "conditions",
            "summary",
            "plot_summary",
        }
        target["metadata"].update(
            {key: value for key, value in record.items() if key not in excluded}
        )

    groups: list[CanonicalGroup] = []
    for group_id in order:
        value = accumulated[group_id]
        # Slot order and duplicates are part of the legacy CoSER protocol.
        # Its 204 slots intentionally contain only 200 unique profile IDs.
        members = tuple(value["profile_ids"])
        if not members:
            raise ValueError(f"Group {group_id!r} has no profile IDs")
        groups.append(
            CanonicalGroup(
                group_id=group_id,
                base_group_id=str(value["base_group_id"]),
                profile_ids=members,
                conditions=dict(value["conditions"]),
                summary=str(value["summary"]),
                metadata=dict(value["metadata"]),
            )
        )
    return groups


def profile_name(profile: CanonicalProfile) -> str:
    """Return the schema name, falling back to the stable profile ID."""

    attributes = profile.profile.get("Personal Attributes")
    if isinstance(attributes, Mapping):
        name = attributes.get("Name")
        if isinstance(name, str) and name.strip():
            return name.strip()
    direct_name = profile.profile.get("Name")
    if isinstance(direct_name, str) and direct_name.strip():
        return direct_name.strip()
    metadata_name = profile.metadata.get("display_name") or profile.metadata.get("name")
    if isinstance(metadata_name, str) and metadata_name.strip():
        return metadata_name.strip()
    return profile.profile_id


def validate_profile_snapshot(
    snapshot: Mapping[str, Any],
    expected: CanonicalProfile,
    *,
    context: str,
) -> None:
    """Require an embedded profile snapshot to equal its manifest record.

    Benchmark preparation deliberately embeds complete profiles so later
    stages remain self-contained.  Self-containment must not let a manually
    edited prepared artifact silently replace the selected manifest, however.
    This boundary check binds stable identity, display name, exact profile
    body, and every axis condition before a model can consume the snapshot.
    """

    if not isinstance(snapshot, Mapping):
        raise ValueError(f"{context} must be an object")
    expected_values = {
        "profile_id": expected.profile_id,
        "base_profile_id": expected.base_profile_id,
        "name": profile_name(expected),
    }
    for field_name, expected_value in expected_values.items():
        actual = snapshot.get(field_name)
        if not isinstance(actual, str) or not actual.strip():
            raise ValueError(f"{context} requires a non-empty {field_name}")
        if actual != expected_value:
            raise ValueError(f"{context} {field_name} does not match the selected profile manifest")

    profile_body = snapshot.get("profile")
    if not isinstance(profile_body, Mapping):
        raise ValueError(f"{context} requires an object profile body")
    if dict(profile_body) != expected.profile:
        raise ValueError(f"{context} profile body does not match the selected profile manifest")

    conditions = snapshot.get("conditions")
    if not isinstance(conditions, Mapping):
        raise ValueError(f"{context} requires an object conditions field")
    if dict(conditions) != expected.conditions:
        raise ValueError(f"{context} axis conditions do not match the selected profile manifest")
