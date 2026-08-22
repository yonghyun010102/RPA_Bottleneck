"""Protocol-identity checks for credential-free CoSER scenario reuse."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.coser import rebind_prepared_coser


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    profiles = tmp_path / "profiles.json"
    groups = tmp_path / "groups.json"
    source = tmp_path / "prepared.jsonl"
    profile_rows = []
    actors = []
    for index in range(1, 4):
        profile_id = f"p{index}"
        profile = {"Personal Attributes": {"Name": f"Person {index}"}}
        profile_rows.append(
            {
                "profile_id": profile_id,
                "base_profile_id": profile_id,
                "conditions": {
                    "familiarity": "known",
                    "disposition": "moral",
                    "structure": "structured",
                },
                "profile": profile,
            }
        )
        actors.append(
            {
                "profile_id": profile_id,
                "base_profile_id": profile_id,
                "name": f"Person {index}",
                "conditions": profile_rows[-1]["conditions"],
                "profile": profile,
            }
        )
    _write_json(profiles, {"profiles": profile_rows})
    _write_json(groups, {"groups": [{"group_id": "g1", "profile_ids": ["p1", "p2", "p3"]}]})
    record = {
        "sample_id": "coser:g1:source:1",
        "pair_id": "coser:g1:1",
        "group_id": "g1",
        "base_group_id": "g1",
        "scenario_index": 0,
        "scenario": "A shared scenario.",
        "actors": actors,
        "conditions": {
            "familiarity": "known",
            "disposition": "moral",
            "structure": "structured",
        },
        "prepare_mode": "corrected",
        "status": "ok",
    }
    source.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    return profiles, groups, source


def test_rebind_validates_mode_mapping_and_applies_scenario_count(tmp_path: Path) -> None:
    """Reuse selectors must describe the source records they actually emit."""

    profiles, groups, source = _fixture(tmp_path)
    output = tmp_path / "rebound.jsonl"
    summary = rebind_prepared_coser(
        source,
        profiles,
        output,
        expected_mode="corrected",
        group_mapping=groups,
        group_limit=1,
        scenarios_per_group=1,
    )
    assert (summary.groups, summary.written) == (1, 1)
    rebound = json.loads(output.read_text(encoding="utf-8"))
    assert rebound["source_generation_input_fingerprint"] is None
    assert rebound["generation_input_fingerprint"].startswith("sha256:")

    with pytest.raises(ValueError, match="not requested 'legacy'"):
        rebind_prepared_coser(
            source,
            profiles,
            tmp_path / "wrong-mode.jsonl",
            expected_mode="legacy",
        )
    with pytest.raises(ValueError, match="lacks requested scenario indices"):
        rebind_prepared_coser(
            source,
            profiles,
            tmp_path / "too-many.jsonl",
            scenarios_per_group=2,
        )


def test_rebind_rejects_stale_success_after_scenario_selection_shrinks(
    tmp_path: Path,
) -> None:
    """A resumed output cannot retain a successful scenario outside the selection."""

    profiles, groups, source = _fixture(tmp_path)
    first = json.loads(source.read_text(encoding="utf-8"))
    second = dict(first)
    second.update(
        {
            "sample_id": "coser:g1:source:2",
            "pair_id": "coser:g1:2",
            "scenario_index": 1,
            "scenario": "A second distinct shared scenario.",
        }
    )
    source.write_text(
        json.dumps(first, ensure_ascii=False)
        + "\n"
        + json.dumps(second, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "rebound.jsonl"
    rebind_prepared_coser(
        source,
        profiles,
        output,
        group_mapping=groups,
        scenarios_per_group=2,
    )
    before = output.read_bytes()

    with pytest.raises(ValueError, match="resume selection collision"):
        rebind_prepared_coser(
            source,
            profiles,
            output,
            group_mapping=groups,
            scenarios_per_group=1,
        )
    assert output.read_bytes() == before


def test_rebind_rejects_actor_slots_that_disagree_with_mapping(tmp_path: Path) -> None:
    """A mapping flag must constrain source membership instead of being decorative."""

    profiles, groups, source = _fixture(tmp_path)
    document = json.loads(groups.read_text(encoding="utf-8"))
    document["groups"][0]["profile_ids"] = ["p2", "p1", "p3"]
    _write_json(groups, document)
    with pytest.raises(ValueError, match="actor slots do not match"):
        rebind_prepared_coser(
            source,
            profiles,
            tmp_path / "wrong-slots.jsonl",
            group_mapping=groups,
        )


def test_rebind_rejects_duplicate_scenarios_within_group(tmp_path: Path) -> None:
    """Old prepared artifacts cannot bypass the three-distinct-scenarios rule."""

    profiles, groups, source = _fixture(tmp_path)
    first = json.loads(source.read_text(encoding="utf-8"))
    second = dict(first)
    second.update(
        {
            "sample_id": "coser:g1:source:2",
            "pair_id": "coser:g1:2",
            "scenario_index": 1,
            "scenario": "  a SHARED   scenario. ",
        }
    )
    source.write_text(
        json.dumps(first, ensure_ascii=False)
        + "\n"
        + json.dumps(second, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicates within group"):
        rebind_prepared_coser(
            source,
            profiles,
            tmp_path / "duplicates.jsonl",
            group_mapping=groups,
            scenarios_per_group=2,
        )
