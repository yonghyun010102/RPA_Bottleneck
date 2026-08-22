"""Load canonical profiles without relying on the legacy directory layout."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from rpa.paths import resource_root

from .schema import Disposition, Familiarity, JsonObject, ProfileManifestEntry

REPOSITORY_ROOT = resource_root()
DEFAULT_MANIFEST_PATH = REPOSITORY_ROOT / "data" / "profiles" / "manifest.jsonl"
DEFAULT_GROUP_MAPPINGS_PATH = REPOSITORY_ROOT / "data" / "profiles" / "coser_groups_corrected.json"
DEFAULT_LEGACY_GROUP_MAPPINGS_PATH = (
    REPOSITORY_ROOT / "data" / "profiles" / "coser_groups_legacy.json"
)


def load_manifest(path: str | Path = DEFAULT_MANIFEST_PATH) -> list[ProfileManifestEntry]:
    """Load a JSON Lines manifest and reject duplicate stable identifiers."""

    manifest_path = Path(path)
    entries: list[ProfileManifestEntry] = []
    seen_ids: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                raw_entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {manifest_path} at line {line_number}: {exc}"
                ) from exc
            if not isinstance(raw_entry, dict):
                raise ValueError(f"Manifest line {line_number} must contain a JSON object")
            try:
                entry = ProfileManifestEntry.from_mapping(raw_entry)
            except ValueError as exc:
                raise ValueError(f"Invalid manifest line {line_number}: {exc}") from exc
            if entry.profile_id in seen_ids:
                raise ValueError(f"Duplicate profile_id: {entry.profile_id}")
            seen_ids.add(entry.profile_id)
            entries.append(entry)
    return entries


def resolve_profile_path(
    entry: ProfileManifestEntry,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> Path:
    """Resolve and contain a profile path below the manifest directory."""

    relative_path = Path(entry.file)
    if relative_path.is_absolute():
        raise ValueError(f"Profile path must be relative: {entry.file}")
    data_root = Path(manifest_path).resolve().parent
    resolved = (data_root / relative_path).resolve()
    try:
        resolved.relative_to(data_root)
    except ValueError as exc:
        raise ValueError(f"Profile path escapes the data directory: {entry.file}") from exc
    return resolved


def load_profile(
    entry: ProfileManifestEntry,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> JsonObject:
    """Load one structured profile referenced by a manifest entry."""

    path = resolve_profile_path(entry, manifest_path)
    content = path.read_bytes()
    actual_sha256 = hashlib.sha256(content).hexdigest()
    if actual_sha256 != entry.sha256:
        raise ValueError(f"Profile checksum mismatch for {entry.profile_id}: {path}")
    try:
        value: Any = json.loads(content.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError(f"Profile is not valid UTF-8: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Profile must be a JSON object: {path}")
    return value


def select_entries(
    entries: Iterable[ProfileManifestEntry],
    *,
    familiarity: Familiarity | None = None,
    disposition: Disposition | None = None,
    coser_group_id: str | None = None,
    profile_ids: Iterable[str] | None = None,
) -> list[ProfileManifestEntry]:
    """Filter entries along canonical axes while retaining manifest order."""

    selected_ids = set(profile_ids) if profile_ids is not None else None
    return [
        entry
        for entry in entries
        if (familiarity is None or entry.familiarity == familiarity)
        and (disposition is None or entry.disposition == disposition)
        and (coser_group_id is None or entry.coser_group_id == coser_group_id)
        and (selected_ids is None or entry.profile_id in selected_ids)
    ]


def iter_profiles(
    entries: Iterable[ProfileManifestEntry] | None = None,
    *,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    familiarity: Familiarity | None = None,
    disposition: Disposition | None = None,
    coser_group_id: str | None = None,
    profile_ids: Iterable[str] | None = None,
) -> Iterator[tuple[ProfileManifestEntry, JsonObject]]:
    """Yield selected manifest entries together with their profile objects."""

    catalog = list(entries) if entries is not None else load_manifest(manifest_path)
    for entry in select_entries(
        catalog,
        familiarity=familiarity,
        disposition=disposition,
        coser_group_id=coser_group_id,
        profile_ids=profile_ids,
    ):
        yield entry, load_profile(entry, manifest_path)
