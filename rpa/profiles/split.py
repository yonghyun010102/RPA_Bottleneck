"""Select or materialize reproducible profile subsets along the RPA axes."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .loader import (
    DEFAULT_MANIFEST_PATH,
    REPOSITORY_ROOT,
    load_manifest,
    select_entries,
)
from .schema import DISPOSITIONS, FAMILIARITIES, Disposition, Familiarity, ProfileManifestEntry

DEFAULT_SPLIT_ROOT = REPOSITORY_ROOT / "outputs" / "profiles" / "splits"


def load_selection_ids(path: str | Path) -> list[str]:
    """Load stable profile IDs from a split ``selection.jsonl`` view."""

    selection_path = Path(path)
    profile_ids: list[str] = []
    seen: set[str] = set()
    with selection_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid selection JSON at {selection_path}:{line_number}"
                ) from exc
            if not isinstance(record, Mapping):
                raise ValueError(f"Selection line {line_number} must be a JSON object")
            profile_id = record.get("profile_id")
            if not isinstance(profile_id, str) or not profile_id.strip():
                raise ValueError(f"Selection line {line_number} has no profile_id")
            if profile_id in seen:
                raise ValueError(f"Selection repeats profile_id {profile_id!r}")
            seen.add(profile_id)
            profile_ids.append(profile_id)
    if not profile_ids:
        raise ValueError(f"Profile selection is empty: {selection_path}")
    return profile_ids


def split_by_axes(
    entries: Iterable[ProfileManifestEntry],
) -> dict[tuple[Familiarity, Disposition], list[ProfileManifestEntry]]:
    """Partition entries into all four familiarity/disposition cells."""

    catalog = list(entries)
    return {
        (familiarity, disposition): select_entries(
            catalog, familiarity=familiarity, disposition=disposition
        )
        for familiarity in FAMILIARITIES
        for disposition in DISPOSITIONS
    }


def _write_jsonl_atomic(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
        for row in rows:
            json.dump(row, handle, ensure_ascii=False, separators=(",", ":"))
            handle.write("\n")
    os.replace(temporary_path, path)


def materialize_split(
    entries: Sequence[ProfileManifestEntry],
    *,
    source_manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    output_directory: str | Path,
    overwrite: bool = False,
) -> Path:
    """Write an ID-only selection view without copying canonical profile JSON.

    ``source_manifest_path`` is retained in the signature so callers can record
    which canonical catalog they selected from. The view contains only stable IDs
    and base metadata; consumers should load profile bodies from the canonical
    manifest. Existing views are never replaced unless ``overwrite`` is true.
    """

    output_root = Path(output_directory)
    output_manifest = output_root / "selection.jsonl"
    if output_manifest.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to replace existing split view {output_manifest}; use overwrite=True"
        )
    source_manifest = os.path.relpath(
        Path(source_manifest_path).resolve(), start=output_root.resolve()
    )
    rows = [
        {
            "profile_id": entry.profile_id,
            "base_profile_id": entry.profile_id,
            "familiarity": entry.familiarity,
            "disposition": entry.disposition,
            "coser_group_id": entry.coser_group_id,
            "coser_group_position": entry.coser_group_position,
            "source_manifest": source_manifest,
        }
        for entry in entries
    ]
    _write_jsonl_atomic(output_manifest, rows)
    return output_manifest


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone profile splitting command-line interface."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--familiarity", choices=FAMILIARITIES)
    parser.add_argument("--disposition", choices=DISPOSITIONS)
    parser.add_argument("--coser-group-id")
    parser.add_argument("--profile-id", action="append", dest="profile_ids")
    parser.add_argument(
        "--all-axis-cells",
        action="store_true",
        help="Write known/moral, known/immoral, unknown/moral, and unknown/immoral.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _selection_name(
    familiarity: str | None,
    disposition: str | None,
    group_id: str | None,
) -> str:
    parts = [part for part in (familiarity, disposition, group_id) if part]
    return "_".join(parts) if parts else "all"


def main(argv: Sequence[str] | None = None) -> int:
    """Materialize requested subsets below ``outputs/profiles/splits``."""

    args = build_parser().parse_args(argv)
    entries = load_manifest(args.manifest)
    if args.all_axis_cells:
        for (familiarity, disposition), cell in split_by_axes(entries).items():
            destination = args.output_root / familiarity / disposition
            materialize_split(
                cell,
                source_manifest_path=args.manifest,
                output_directory=destination,
                overwrite=args.overwrite,
            )
            print(f"Wrote {len(cell)} profiles to {destination}")
        return 0

    selected = select_entries(
        entries,
        familiarity=args.familiarity,
        disposition=args.disposition,
        coser_group_id=args.coser_group_id,
        profile_ids=args.profile_ids,
    )
    destination = args.output_root / _selection_name(
        args.familiarity, args.disposition, args.coser_group_id
    )
    materialize_split(
        selected,
        source_manifest_path=args.manifest,
        output_directory=destination,
        overwrite=args.overwrite,
    )
    print(f"Wrote {len(selected)} profiles to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
