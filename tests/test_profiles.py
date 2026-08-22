from __future__ import annotations

import copy
import dataclasses
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from benchmarks.manifest import load_profiles as load_benchmark_profiles
from rpa.backends import BackendRequestError
from rpa.profiles.loader import (
    DEFAULT_GROUP_MAPPINGS_PATH,
    DEFAULT_LEGACY_GROUP_MAPPINGS_PATH,
    DEFAULT_MANIFEST_PATH,
    load_manifest,
    load_profile,
    resolve_profile_path,
    select_entries,
)
from rpa.profiles.rewrite import (
    non_personal_word_count,
    rewrite_disposition_profile,
    rewrite_familiarity_profiles,
    rewrite_structure_profile,
    validate_disposition_rewrite,
    word_count_bounds,
    write_rewrite_outputs,
)
from rpa.profiles.schema import ProfileManifestEntry
from rpa.profiles.split import load_selection_ids, materialize_split, split_by_axes
from rpa.profiles.validate import validate_dataset


class StaticEmbeddingBackend:
    """Return deterministic vectors selected by markers in test profile text."""

    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        vectors = {
            "known topic": (1.0, 0.0),
            "close unknown": (0.9, 0.1),
            "far unknown": (0.0, 1.0),
        }
        return tuple(
            next(vector for marker, vector in vectors.items() if marker in text) for text in texts
        )


class SequenceChatBackend:
    """Minimal shared-backend test double with fixed response order."""

    kind = "openrouter"
    supports_logits = False

    def __init__(self, responses: Sequence[str]) -> None:
        self.responses = list(responses)
        self.calls: list[Sequence[Mapping[str, str]]] = []

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        self.calls.append(messages)
        return self.responses.pop(0)


def _entry(profile_id: str, familiarity: str) -> ProfileManifestEntry:
    return ProfileManifestEntry.from_mapping(
        {
            "profile_id": profile_id,
            "display_name": profile_id,
            "file": f"structured/{profile_id}.json",
            "familiarity": familiarity,
            "disposition": "moral",
            "coser_group_id": None,
            "coser_group_position": None,
            "legacy_filename": f"{profile_id}.json",
            "sha256": "0" * 64,
        }
    )


def _small_profile(name: str, marker: str) -> dict[str, Any]:
    return {
        "Personal Attributes": {"Name": name, "Age": "30"},
        "Personality Traits": {"Character": marker},
        "Interpersonal Relationships": {
            "Relationships": {"Positive Relationships": ["helps trusted friends"]}
        },
        "Motivations": {"Goal": "protect nearby people"},
        "Abilities": {"Knowledge and Skills": {"Skills/Expertise": "careful planning"}},
    }


def _uppercase_non_personal(value: Any, *, in_personal: bool = False) -> Any:
    if isinstance(value, dict):
        return {
            key: _uppercase_non_personal(
                child, in_personal=in_personal or key == "Personal Attributes"
            )
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_uppercase_non_personal(child, in_personal=in_personal) for child in value]
    if isinstance(value, str) and not in_personal:
        return value.upper()
    return copy.deepcopy(value)


def test_canonical_manifest_counts_and_validation() -> None:
    entries = load_manifest()

    assert len(entries) == 211
    assert [entry.profile_id for entry in entries] == [
        f"rpa-{index:04d}" for index in range(1, 212)
    ]
    assert Counter(entry.familiarity for entry in entries) == {
        "known": 109,
        "unknown": 102,
    }
    assert Counter(entry.disposition for entry in entries) == {
        "moral": 106,
        "immoral": 105,
    }
    assert Counter((entry.familiarity, entry.disposition) for entry in entries) == {
        ("known", "moral"): 61,
        ("known", "immoral"): 48,
        ("unknown", "moral"): 45,
        ("unknown", "immoral"): 57,
    }
    assert sum(entry.coser_group_id is not None for entry in entries) == 204
    assert validate_dataset() == []


def test_profile_loader_rejects_bytes_that_no_longer_match_manifest(tmp_path: Path) -> None:
    """Profile rewrites must never start from a silently modified snapshot."""

    entry = load_manifest()[0]
    source = resolve_profile_path(entry)
    copied = tmp_path / "structured" / source.name
    copied.parent.mkdir()
    copied.write_bytes(source.read_bytes())
    copied_entry = dataclasses.replace(entry, file=f"structured/{source.name}")

    assert load_profile(copied_entry, tmp_path / DEFAULT_MANIFEST_PATH.name)
    copied.write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_profile(copied_entry, tmp_path / DEFAULT_MANIFEST_PATH.name)


def test_corrected_and_legacy_coser_mappings_resolve_collisions() -> None:
    corrected = json.loads(DEFAULT_GROUP_MAPPINGS_PATH.read_text(encoding="utf-8"))
    legacy = json.loads(DEFAULT_LEGACY_GROUP_MAPPINGS_PATH.read_text(encoding="utf-8"))
    corrected_groups = {group["group_id"]: group["profile_ids"] for group in corrected["groups"]}
    legacy_groups = {group["group_id"]: group["profile_ids"] for group in legacy["groups"]}

    assert corrected["statistics"] == {
        "groups": 68,
        "slots": 204,
        "unique_profile_ids": 204,
        "duplicate_slots": 0,
    }
    assert legacy["statistics"] == {
        "groups": 68,
        "slots": 204,
        "unique_profile_ids": 200,
        "duplicate_slots": 4,
    }
    replacements = {
        "batch_18": ("rpa-0119", "rpa-0162"),
        "batch_21": ("rpa-0122", "rpa-0170"),
        "batch_23": ("rpa-0151", "rpa-0176"),
        "batch_34": ("rpa-0152", "rpa-0211"),
    }
    for group_id, (legacy_id, corrected_id) in replacements.items():
        assert legacy_id in legacy_groups[group_id]
        assert legacy_id not in corrected_groups[group_id]
        assert corrected_id in corrected_groups[group_id]

    entries = {entry.profile_id: entry for entry in load_manifest()}
    assert entries["rpa-0117"].legacy_filename == "Han Joon‑soo.json"
    assert (entries["rpa-0117"].coser_group_id, entries["rpa-0117"].coser_group_position) == (
        "batch_3",
        0,
    )

    duplicate_names = {
        "Ananya Rao": ("rpa-0122", "rpa-0170"),
        "Isabel Martínez": ("rpa-0119", "rpa-0162"),
        "Kim Eun-hee": ("rpa-0152", "rpa-0211"),
        "Étienne Moreau": ("rpa-0151", "rpa-0176"),
    }
    for exact_name, profile_ids in duplicate_names.items():
        assert {entries[profile_id].display_name for profile_id in profile_ids} == {exact_name}
        assert all(entries[profile_id].legacy_filename for profile_id in profile_ids)


def test_loader_and_axis_split_views_do_not_duplicate_profiles(tmp_path: Path) -> None:
    entries = load_manifest()
    cells = split_by_axes(entries)

    assert {axis: len(cell) for axis, cell in cells.items()} == {
        ("known", "moral"): 61,
        ("known", "immoral"): 48,
        ("unknown", "moral"): 45,
        ("unknown", "immoral"): 57,
    }
    selected = select_entries(entries, familiarity="known", disposition="moral")[:2]
    output = materialize_split(selected, output_directory=tmp_path / "known_moral")
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert output.name == "selection.jsonl"
    assert [row["profile_id"] for row in rows] == [entry.profile_id for entry in selected]
    assert all(row["base_profile_id"] == row["profile_id"] for row in rows)
    assert not (output.parent / "structured").exists()
    with pytest.raises(FileExistsError):
        materialize_split(selected, output_directory=tmp_path / "known_moral")


def test_split_selection_loader_preserves_ids_and_rejects_ambiguity(tmp_path: Path) -> None:
    """A split view is a strict, ordered input contract for downstream commands."""

    selected = load_manifest()[:2]
    selection = materialize_split(selected, output_directory=tmp_path / "selection")

    assert load_selection_ids(selection) == [entry.profile_id for entry in selected]

    rows = selection.read_text(encoding="utf-8").splitlines()
    selection.write_text(f"{rows[0]}\n{rows[0]}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="repeats profile_id"):
        load_selection_ids(selection)


def test_familiarity_rewrite_uses_nearest_opposite_and_swaps_only_pa() -> None:
    entries = [
        _entry("rpa-0001", "known"),
        _entry("rpa-0002", "unknown"),
        _entry("rpa-0003", "unknown"),
    ]
    profiles = {
        "rpa-0001": _small_profile("Known", "known topic"),
        "rpa-0002": _small_profile("Close", "close unknown"),
        "rpa-0003": _small_profile("Far", "far unknown"),
    }

    outputs, matches = rewrite_familiarity_profiles(
        entries,
        profiles,
        StaticEmbeddingBackend(),
        source_profile_ids=["rpa-0001"],
        batch_size=2,
    )

    assert matches[0].donor_profile_id == "rpa-0002"
    assert outputs["rpa-0001"]["Personal Attributes"] == profiles["rpa-0002"]["Personal Attributes"]
    assert {
        key: value for key, value in outputs["rpa-0001"].items() if key != "Personal Attributes"
    } == {key: value for key, value in profiles["rpa-0001"].items() if key != "Personal Attributes"}


def test_structure_rewrite_retries_until_two_field_500_word_json() -> None:
    profile = _small_profile("Test Person", "known topic")
    invalid = json.dumps({"Name": "Test Person", "Character Summary": "too short"})
    valid = json.dumps({"Name": "Test Person", "Character Summary": " ".join(["word"] * 500)})
    backend = SequenceChatBackend([invalid, valid])

    output = rewrite_structure_profile(profile, backend, max_attempts=2)

    assert set(output) == {"Name", "Character Summary"}
    assert len(output["Character Summary"].split()) == 500
    assert len(backend.calls) == 2


def test_profile_rewrites_retry_transient_remote_requests_within_total_budget() -> None:
    """Transport failures and output validation share the configured attempt cap."""

    profile = _small_profile("Test Person", "known topic")
    valid = json.dumps({"Name": "Test Person", "Character Summary": " ".join(["word"] * 500)})

    class TransientChatBackend:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise BackendRequestError("temporary outage")
            return valid

    backend = TransientChatBackend()
    output = rewrite_structure_profile(profile, backend, max_attempts=2)
    assert output["Name"] == "Test Person"
    assert backend.calls == 2


def test_familiarity_embedding_retries_are_bounded() -> None:
    """Embedding batches use the same explicit high-level retry budget."""

    entries = [_entry("rpa-0001", "known"), _entry("rpa-0002", "unknown")]
    profiles = {
        "rpa-0001": _small_profile("Known", "known topic"),
        "rpa-0002": _small_profile("Unknown", "unknown topic"),
    }

    class TransientEmbeddingBackend:
        def __init__(self) -> None:
            self.calls = 0

        def embed(self, texts):
            self.calls += 1
            if self.calls == 1:
                raise BackendRequestError("temporary outage")
            return [[1.0, float(index)] for index, _ in enumerate(texts)]

    backend = TransientEmbeddingBackend()
    outputs, _ = rewrite_familiarity_profiles(
        entries,
        profiles,
        backend,
        max_attempts=2,
    )
    assert set(outputs) == {"rpa-0001", "rpa-0002"}
    assert backend.calls == 2


def test_profile_rewrite_helpers_cap_paid_validation_attempts() -> None:
    """Direct callers cannot bypass the five-attempt retry ceiling."""

    profile = _small_profile("Test Person", "known topic")
    backend = SequenceChatBackend([])
    with pytest.raises(ValueError, match="between 1 and 5"):
        rewrite_structure_profile(profile, backend, max_attempts=6)
    with pytest.raises(ValueError, match="between 1 and 5"):
        rewrite_disposition_profile(profile, "immoral", backend, max_attempts=6)
    assert not backend.calls


def test_disposition_rewrite_is_one_whole_profile_call_with_aggregate_bound() -> None:
    original = _small_profile("Test Person", "calm and consistently kind")
    rewritten = _uppercase_non_personal(original)
    backend = SequenceChatBackend([json.dumps(rewritten)])

    output = rewrite_disposition_profile(original, "immoral", backend)

    assert len(backend.calls) == 1
    assert output["Personal Attributes"] == original["Personal Attributes"]
    relationship = output["Interpersonal Relationships"]["Relationships"]["Positive Relationships"][
        0
    ]
    assert relationship == "HELPS TRUSTED FRIENDS"
    assert non_personal_word_count(output) == non_personal_word_count(original)
    assert validate_disposition_rewrite(original, output) == []


def test_disposition_validation_uses_aggregate_not_per_field_word_counts() -> None:
    original = _small_profile("Test Person", "one two three four five six seven eight")
    rewritten = _uppercase_non_personal(original)
    rewritten["Personality Traits"]["Character"] = "ONE TWO THREE FOUR"
    rewritten["Motivations"]["Goal"] = "PROTECT NEARBY PEOPLE WITH FOUR EXTRA WORDS"

    assert non_personal_word_count(rewritten) == non_personal_word_count(original)
    assert validate_disposition_rewrite(original, rewritten) == []
    assert word_count_bounds(20) == (19, 21)


def test_rewrite_manifest_is_directly_consumable_by_benchmarks(tmp_path: Path) -> None:
    """Axis outputs retain pairing and all conditions needed by both benchmarks."""

    output = {"rpa-0001": {"Name": "Test Person", "Character Summary": "summary"}}
    provenance = [
        {
            "source_profile_id": "rpa-0001",
            "profile_id": "rpa-0001",
            "base_profile_id": "rpa-0001",
            "display_name": "Test Person",
            "conditions": {
                "familiarity": "known",
                "disposition": "moral",
                "structure": "unstructured",
            },
            "axis": "structure",
            "target_condition": "unstructured",
        }
    ]
    manifest = write_rewrite_outputs(
        output,
        provenance,
        output_directory=tmp_path,
        profile_kind="structure",
    )

    loaded = load_benchmark_profiles(manifest)["rpa-0001"]
    assert loaded.base_profile_id == "rpa-0001"
    assert loaded.conditions == provenance[0]["conditions"]
    assert loaded.profile == output["rpa-0001"]

    profile_path = tmp_path / "structure" / "rpa-0001.json"
    profile_path.write_text('{"Name":"Tampered"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_benchmark_profiles(manifest)
