"""Typed schema objects for the canonical RPA profile catalog."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, cast

Familiarity = Literal["known", "unknown"]
Disposition = Literal["moral", "immoral"]
JsonObject: TypeAlias = dict[str, Any]

FAMILIARITIES: tuple[Familiarity, ...] = ("known", "unknown")
DISPOSITIONS: tuple[Disposition, ...] = ("moral", "immoral")

PROFILE_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "Personal Attributes",
    "Personality Traits",
    "Interpersonal Relationships",
    "Motivations",
    "Abilities",
)


@dataclass(frozen=True, slots=True)
class ProfileManifestEntry:
    """One immutable row in ``data/profiles/manifest.jsonl``.

    ``file`` is a relative path resolved from the directory containing the manifest.
    CoSER positions are zero-based and refer to the corrected group mapping.
    """

    profile_id: str
    display_name: str
    file: str
    familiarity: Familiarity
    disposition: Disposition
    coser_group_id: str | None
    coser_group_position: int | None
    legacy_filename: str
    sha256: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ProfileManifestEntry:
        """Parse a manifest row and reject missing or ill-typed fields."""

        expected = {
            "profile_id",
            "display_name",
            "file",
            "familiarity",
            "disposition",
            "coser_group_id",
            "coser_group_position",
            "legacy_filename",
            "sha256",
        }
        unknown = set(value) - expected
        missing = expected - set(value)
        if missing or unknown:
            details: list[str] = []
            if missing:
                details.append(f"missing={sorted(missing)}")
            if unknown:
                details.append(f"unknown={sorted(unknown)}")
            raise ValueError("Invalid manifest fields: " + ", ".join(details))

        string_fields = (
            "profile_id",
            "display_name",
            "file",
            "legacy_filename",
            "sha256",
        )
        for field_name in string_fields:
            if not isinstance(value[field_name], str) or not value[field_name]:
                raise ValueError(f"{field_name} must be a non-empty string")

        familiarity = value["familiarity"]
        disposition = value["disposition"]
        if familiarity not in FAMILIARITIES:
            raise ValueError(f"Unsupported familiarity: {familiarity!r}")
        if disposition not in DISPOSITIONS:
            raise ValueError(f"Unsupported disposition: {disposition!r}")

        group_id = value["coser_group_id"]
        group_position = value["coser_group_position"]
        if group_id is not None and not isinstance(group_id, str):
            raise ValueError("coser_group_id must be a string or null")
        if group_position is not None and (
            not isinstance(group_position, int) or isinstance(group_position, bool)
        ):
            raise ValueError("coser_group_position must be an integer or null")
        if (group_id is None) != (group_position is None):
            raise ValueError("CoSER group id and position must both be set or both be null")
        if group_position is not None and group_position < 0:
            raise ValueError("coser_group_position must be non-negative")

        return cls(
            profile_id=value["profile_id"],
            display_name=value["display_name"],
            file=value["file"],
            familiarity=cast(Familiarity, familiarity),
            disposition=cast(Disposition, disposition),
            coser_group_id=group_id,
            coser_group_position=group_position,
            legacy_filename=value["legacy_filename"],
            sha256=value["sha256"],
        )

    def to_mapping(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping in canonical field order."""

        return {
            "profile_id": self.profile_id,
            "display_name": self.display_name,
            "file": self.file,
            "familiarity": self.familiarity,
            "disposition": self.disposition,
            "coser_group_id": self.coser_group_id,
            "coser_group_position": self.coser_group_position,
            "legacy_filename": self.legacy_filename,
            "sha256": self.sha256,
        }
