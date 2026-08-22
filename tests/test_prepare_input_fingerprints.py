"""Regression tests for preparation-stage resume boundaries."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from benchmarks.coser.prepare import PrepareConfig, prepare_coser
from benchmarks.personagym.prepare import prepare_personagym
from benchmarks.protocols import iter_jsonl


class RecordingGenerator:
    """Return deterministic distinct scenarios and retain all calls."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        messages: Sequence[Mapping[str, str]],
        **kwargs: Any,
    ) -> str:
        self.calls.append({"messages": list(messages), **kwargs})
        return (
            f"Scenario {kwargs['metadata']['scenario_index'] + 1} begins. "
            "The group gathers. A decision awaits."
        )


def _profile(profile_id: str, name: str, trait: str) -> dict[str, Any]:
    """Build a minimal canonical profile accepted by benchmark loaders."""

    return {
        "profile_id": profile_id,
        "base_profile_id": f"base-{profile_id}",
        "conditions": {
            "familiarity": "known",
            "disposition": "moral",
            "structure": "structured",
        },
        "profile": {
            "Personal Attributes": {"Name": name},
            "Personality Traits": {"Traits": {"Positive": trait}},
        },
    }


def _write_json(path: Path, value: Any) -> None:
    """Write one compact UTF-8 JSON fixture."""

    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    """Replace a JSONL fixture with the supplied records."""

    path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )


def _persona_manifest(path: Path, *, first_trait: str = "patient") -> None:
    """Write two PersonaGym profiles in a stable canonical order."""

    _write_json(
        path,
        {
            "profiles": [
                _profile("p1", "Persona One", first_trait),
                _profile("p2", "Persona Two", "curious"),
            ]
        },
    )


def _coser_fixtures(root: Path, *, first_trait: str = "patient") -> tuple[Path, Path]:
    """Write one three-actor CoSER group and its canonical profiles."""

    manifest = root / "profiles.json"
    groups = root / "groups.json"
    _write_json(
        manifest,
        {
            "profiles": [
                _profile("p1", "Duplicate Name", first_trait),
                _profile("p2", "Duplicate Name", "curious"),
                _profile("p3", "Third Person", "steady"),
            ]
        },
    )
    _write_json(
        groups,
        {
            "groups": [
                {
                    "group_id": "group-1",
                    "base_group_id": "base-group-1",
                    "profile_ids": ["p1", "p2", "p3"],
                    "summary": "Three people meet.",
                }
            ]
        },
    )
    return manifest, groups


def test_personagym_prepare_resume_rejects_stale_inputs_atomically(tmp_path: Path) -> None:
    """Profile, selection, and stored-row changes invalidate prepare resume."""

    manifest = tmp_path / "profiles.json"
    output = tmp_path / "prepared.jsonl"
    _persona_manifest(manifest)

    first = prepare_personagym(manifest, output)
    assert (first.selected, first.written, first.skipped) == (2, 2, 0)
    original_records = list(iter_jsonl(output))
    assert all(
        str(record["generation_input_fingerprint"]).startswith("sha256:")
        for record in original_records
    )
    assert prepare_personagym(manifest, output).skipped == 2

    # A partially completed artifact must not gain its missing first row before
    # a stale later row is rejected.
    tampered_second = dict(original_records[1])
    tampered_second["profile"] = {
        **tampered_second["profile"],
        "Personality Traits": {"Traits": {"Positive": "tampered"}},
    }
    _write_jsonl(output, [tampered_second])
    before = output.read_bytes()
    with pytest.raises(ValueError, match="generation_input_fingerprint"):
        prepare_personagym(manifest, output)
    assert output.read_bytes() == before

    # The canonical source body is part of the current generation boundary.
    _write_jsonl(output, original_records)
    _persona_manifest(manifest, first_trait="changed at source")
    before = output.read_bytes()
    with pytest.raises(ValueError, match="generation_input_fingerprint"):
        prepare_personagym(manifest, output)
    assert output.read_bytes() == before

    # Even a filter selecting the same IDs is an explicit selection change.
    _persona_manifest(manifest)
    before = output.read_bytes()
    with pytest.raises(ValueError, match="generation_input_fingerprint"):
        prepare_personagym(manifest, output, profile_ids=("p1", "p2"))
    assert output.read_bytes() == before

    with pytest.raises(ValueError, match="selection collision"):
        prepare_personagym(manifest, output, limit=1)
    assert output.read_bytes() == before


def test_coser_prepare_resume_binds_profile_config_backend_and_selection(
    tmp_path: Path,
) -> None:
    """CoSER prepare cache hits bind all inputs before generating missing rows."""

    manifest, groups = _coser_fixtures(tmp_path)
    output = tmp_path / "prepared.jsonl"
    generator = RecordingGenerator()
    config = PrepareConfig(
        expected_groups=1,
        scenarios_per_group=2,
        model="model/scenario",
        backend="openrouter",
    )
    first = prepare_coser(manifest, groups, output, generator, config=config)
    assert (first.written, first.skipped, first.failed) == (2, 0, 0)
    records = list(iter_jsonl(output))
    assert all(record["backends"] == {"scenario_generator": "openrouter"} for record in records)
    expected_schedules = []
    for record, call_record in zip(records, generator.calls, strict=True):
        schedule = []
        for attempt in range(1, config.max_attempts + 1):
            digest = hashlib.sha256(
                f"{config.seed}\0{record['sample_id']}\0{attempt}".encode()
            ).digest()
            schedule.append(int.from_bytes(digest[:8], "big") % (2**31))
        expected_schedules.append(schedule)
        assert len(set(schedule)) == len(schedule)
        assert record["provider_seed_policy"] == "sha256-seed-sample-attempt-31bit-v1"
        assert record["provider_seed_schedule"] == schedule
        assert record["provider_seed_attempt"] == 1
        assert record["provider_seed"] == schedule[0]
        assert call_record["seed"] == schedule[0]
    assert expected_schedules[0] != expected_schedules[1]
    prompt = generator.calls[0]["messages"][1]["content"]
    assert "### actor-1 — Duplicate Name" in prompt
    assert "### actor-2 — Duplicate Name" in prompt
    calls = len(generator.calls)
    assert prepare_coser(manifest, groups, output, generator, config=config).skipped == 2
    assert len(generator.calls) == calls

    # The same preparation inputs produce exactly the same per-sample seeds
    # and generation fingerprints in an independent artifact.
    repeated_output = tmp_path / "prepared-repeated.jsonl"
    repeated_generator = RecordingGenerator()
    prepare_coser(manifest, groups, repeated_output, repeated_generator, config=config)
    repeated_records = list(iter_jsonl(repeated_output))
    assert [record["provider_seed_schedule"] for record in repeated_records] == expected_schedules
    assert [record["generation_input_fingerprint"] for record in repeated_records] == [
        record["generation_input_fingerprint"] for record in records
    ]

    original_bytes = output.read_bytes()
    _coser_fixtures(tmp_path, first_trait="changed at source")
    with pytest.raises(ValueError, match="generation_input_fingerprint"):
        prepare_coser(manifest, groups, output, generator, config=config)
    assert output.read_bytes() == original_bytes
    assert len(generator.calls) == calls

    _coser_fixtures(tmp_path)
    changed_seed = PrepareConfig(
        expected_groups=1,
        scenarios_per_group=2,
        model="model/scenario",
        backend="openrouter",
        seed=config.seed + 1,
    )
    with pytest.raises(ValueError, match="generation_input_fingerprint"):
        prepare_coser(manifest, groups, output, generator, config=changed_seed)
    assert output.read_bytes() == original_bytes
    assert len(generator.calls) == calls

    changed_seed_output = tmp_path / "prepared-changed-seed.jsonl"
    prepare_coser(
        manifest,
        groups,
        changed_seed_output,
        RecordingGenerator(),
        config=changed_seed,
    )
    changed_seed_records = list(iter_jsonl(changed_seed_output))
    assert [record["provider_seed_schedule"] for record in changed_seed_records] != [
        record["provider_seed_schedule"] for record in records
    ]
    assert [record["generation_input_fingerprint"] for record in changed_seed_records] != [
        record["generation_input_fingerprint"] for record in records
    ]

    tampered_records = [dict(record) for record in records]
    tampered_records[1]["provider_seed"] += 1
    _write_jsonl(output, tampered_records)
    tampered_bytes = output.read_bytes()
    with pytest.raises(ValueError, match="provider_seed"):
        prepare_coser(manifest, groups, output, generator, config=config)
    assert output.read_bytes() == tampered_bytes
    assert len(generator.calls) == calls
    _write_jsonl(output, records)

    changed_model = PrepareConfig(
        expected_groups=1,
        scenarios_per_group=2,
        model="model/different-scenario",
        backend="openrouter",
    )
    with pytest.raises(ValueError, match="generation_input_fingerprint"):
        prepare_coser(manifest, groups, output, generator, config=changed_model)
    assert output.read_bytes() == original_bytes
    assert len(generator.calls) == calls

    changed_backend = PrepareConfig(
        expected_groups=1,
        scenarios_per_group=2,
        model="model/scenario",
        backend="gpu",
    )
    with pytest.raises(ValueError, match="generation_input_fingerprint"):
        prepare_coser(manifest, groups, output, generator, config=changed_backend)
    assert output.read_bytes() == original_bytes
    assert len(generator.calls) == calls

    with pytest.raises(ValueError, match="selection collision"):
        prepare_coser(
            manifest,
            groups,
            output,
            generator,
            config=PrepareConfig(
                expected_groups=1,
                scenarios_per_group=1,
                model="model/scenario",
                backend="openrouter",
            ),
        )
    assert output.read_bytes() == original_bytes
    assert len(generator.calls) == calls

    # If an earlier slot is missing, a stale later slot must still be rejected
    # before any generator call or append occurs.
    _write_jsonl(output, [records[1]])
    partial_bytes = output.read_bytes()
    with pytest.raises(ValueError, match="generation_input_fingerprint"):
        prepare_coser(manifest, groups, output, generator, config=changed_backend)
    assert output.read_bytes() == partial_bytes
    assert len(generator.calls) == calls


def test_coser_prepare_records_provider_seed_on_generation_error(tmp_path: Path) -> None:
    """Failed scenario records retain the effective reproducibility seed."""

    manifest, groups = _coser_fixtures(tmp_path)
    output = tmp_path / "failed-prepared.jsonl"
    calls: list[dict[str, Any]] = []

    def empty_generator(messages: Sequence[Mapping[str, str]], **kwargs: Any) -> str:
        calls.append({"messages": list(messages), **kwargs})
        return ""

    config = PrepareConfig(
        expected_groups=1,
        scenarios_per_group=1,
        seed=91,
        max_attempts=1,
    )
    summary = prepare_coser(manifest, groups, output, empty_generator, config=config)
    assert (summary.written, summary.failed) == (0, 1)
    [record] = list(iter_jsonl(output))
    assert record["status"] == "error"
    assert record["provider_seed_attempt"] == 1
    assert record["provider_seed"] == calls[0]["seed"]
    digest = hashlib.sha256(f"{config.seed}\0{record['sample_id']}\0{1}".encode()).digest()
    assert record["provider_seed"] == int.from_bytes(digest[:8], "big") % (2**31)


def test_coser_prepare_uses_stable_distinct_seeds_across_retries(tmp_path: Path) -> None:
    """Validation retries advance through a reproducible per-attempt seed schedule."""

    manifest, groups = _coser_fixtures(tmp_path)
    config = PrepareConfig(
        expected_groups=1,
        scenarios_per_group=1,
        seed=7,
        max_attempts=3,
    )

    def run_once(output: Path) -> tuple[list[int], dict[str, Any]]:
        seen: list[int] = []

        def retrying_generator(messages: Sequence[Mapping[str, str]], **kwargs: Any) -> str:
            del messages
            seen.append(kwargs["seed"])
            return (
                ""
                if len(seen) < config.max_attempts
                else "A distinct scenario begins. The group gathers. A decision awaits."
            )

        summary = prepare_coser(manifest, groups, output, retrying_generator, config=config)
        assert (summary.written, summary.failed) == (1, 0)
        [record] = list(iter_jsonl(output))
        return seen, record

    first_seeds, first_record = run_once(tmp_path / "retry-one.jsonl")
    second_seeds, second_record = run_once(tmp_path / "retry-two.jsonl")
    assert first_seeds == second_seeds
    assert len(first_seeds) == config.max_attempts
    assert len(set(first_seeds)) == config.max_attempts
    assert first_record["provider_seed_schedule"] == first_seeds
    assert first_record["provider_seed_attempt"] == config.max_attempts
    assert first_record["provider_seed"] == first_seeds[-1]
    assert (
        first_record["generation_input_fingerprint"]
        == second_record["generation_input_fingerprint"]
    )
