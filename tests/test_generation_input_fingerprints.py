"""Regression tests for generation resume fingerprints and speaker identity."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from benchmarks.coser.run import CoSERRunConfig, run_coser
from benchmarks.generation_inputs import semantic_json_value
from benchmarks.pairing import coser_pair_fingerprint
from benchmarks.personagym.run import PersonaGymRunConfig, run_personagym
from benchmarks.personagym.tasks import SETTINGS, TASKS
from benchmarks.protocols import iter_jsonl
from rpa.facd.profiles import ProfileTransform


class RecordingGenerator:
    """Return deterministic text while preserving exact model-call arguments."""

    def __init__(self, response: str | Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        messages: Sequence[Mapping[str, str]],
        **kwargs: Any,
    ) -> str:
        self.calls.append({"messages": list(messages), **kwargs})
        if callable(self.response):
            return str(self.response(messages=messages, **kwargs))
        return str(self.response)


def _profile(profile_id: str, name: str, trait: str) -> dict[str, Any]:
    return {
        "profile_id": profile_id,
        "base_profile_id": f"base-{profile_id}",
        "name": name,
        "profile": {
            "Personal Attributes": {"Name": name},
            "Personality Traits": {"Character": {"Positive Traits": trait}},
        },
        "conditions": {
            "familiarity": "known",
            "disposition": "moral",
            "structure": "structured",
        },
    }


def _coser_sample() -> dict[str, Any]:
    actors = [
        _profile("p1", "Duplicate Name", "patient"),
        _profile("p2", "Duplicate Name", "curious"),
        _profile("p3", "Third Person", "steady"),
    ]
    sample: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": "coser",
        "sample_id": "coser:group:condition:1",
        "pair_id": "coser:base-group:1",
        "group_id": "group",
        "base_group_id": "base-group",
        "scenario_index": 0,
        "scenario_type": "normal",
        "scenario": "All three people meet in a quiet library.",
        "actors": actors,
        "conditions": {
            "familiarity": "known",
            "disposition": "moral",
            "structure": "structured",
            "facd": "baseline",
        },
        "status": "ok",
    }
    sample["pair_fingerprint"] = coser_pair_fingerprint(sample)
    return sample


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _coser_config(**overrides: Any) -> CoSERRunConfig:
    values: dict[str, Any] = {
        "actor_model": "models/shared-id",
        "nsp_model": "models/nsp",
        "environment_model": "models/environment",
        "actor_backend": "gpu",
        "nsp_backend": "openrouter",
        "environment_backend": "openrouter",
        "max_turns": 2,
        "min_turns": 2,
    }
    values.update(overrides)
    return CoSERRunConfig(**values)


def test_coser_uses_stable_speaker_ids_with_duplicate_display_names(tmp_path: Path) -> None:
    """Duplicate names never participate in lookup or next-speaker identity."""

    prepared = tmp_path / "prepared.jsonl"
    output = tmp_path / "responses.jsonl"
    _write_jsonl(prepared, [_coser_sample()])
    actor = RecordingGenerator("actor reply")
    nsp = RecordingGenerator('{"next_speaker":"actor-2"}')
    environment = RecordingGenerator("environment reply")

    summary = run_coser(
        prepared,
        output,
        actor=actor,
        nsp=nsp,
        environment=environment,
        config=_coser_config(),
        actor_options={"components": "none"},
    )
    assert summary.written == 1
    response = next(iter(iter_jsonl(output)))
    assert response["generation_input_fingerprint"].startswith("sha256:")
    assert response["generation_config"] == {
        "max_turns": 2,
        "min_turns": 2,
        "actor_max_tokens": 512,
        "helper_max_tokens": 256,
        "temperature": 0.0,
        "max_attempts": 5,
        "include_thoughts": False,
    }
    assert [actor_row["speaker_id"] for actor_row in response["actors"]] == [
        "actor-1",
        "actor-2",
        "actor-3",
    ]
    assert [turn["speaker_id"] for turn in response["turns"]] == ["actor-1", "actor-2"]
    assert [turn["speaker"] for turn in response["turns"]] == [
        "Duplicate Name",
        "Duplicate Name",
    ]
    assert response["turns"][0]["next_speaker_id"] == "actor-2"
    assert actor.calls[0]["metadata"]["profile_id"] == "p1"
    assert actor.calls[1]["metadata"]["profile_id"] == "p2"
    assert "Duplicate Name [actor-1]" in actor.calls[1]["messages"][1]["content"]
    nsp_prompt = "\n".join(message["content"] for message in nsp.calls[0]["messages"])
    assert "actor-1: Duplicate Name" in nsp_prompt
    assert "actor-2: Duplicate Name" in nsp_prompt


def test_coser_resume_rejects_stale_profile_config_and_facd_transform(tmp_path: Path) -> None:
    """Same sample/pair IDs cannot hide changed generation inputs."""

    sample = _coser_sample()
    prepared = tmp_path / "prepared.jsonl"
    output = tmp_path / "responses.jsonl"
    _write_jsonl(prepared, [sample])
    actor = RecordingGenerator("reply")
    inert = RecordingGenerator('{"next_speaker":"actor-2"}')
    transforms = {
        actor_row["profile_id"]: ProfileTransform(
            profile=dict(actor_row["profile"]),
            removed_paths=(),
            padded_paths=(),
            non_pa_nonempty_fields=1,
        )
        for actor_row in sample["actors"]
    }
    options = {
        "components": "filter",
        "alpha": 1.0,
        "negative_profiles": transforms,
    }
    one_turn = _coser_config(max_turns=1, min_turns=1)
    assert (
        run_coser(
            prepared,
            output,
            actor=actor,
            nsp=inert,
            environment=inert,
            config=one_turn,
            actor_options=options,
        ).written
        == 1
    )
    calls = len(actor.calls)
    assert (
        run_coser(
            prepared,
            output,
            actor=actor,
            nsp=inert,
            environment=inert,
            config=one_turn,
            actor_options=options,
        ).skipped
        == 1
    )
    assert len(actor.calls) == calls

    changed_sample = _coser_sample()
    changed_sample["actors"][0]["profile"]["Personality Traits"]["Character"]["Positive Traits"] = (
        "changed"
    )
    _write_jsonl(prepared, [changed_sample])
    with pytest.raises(ValueError, match="generation_input_fingerprint"):
        run_coser(
            prepared,
            output,
            actor=actor,
            nsp=inert,
            environment=inert,
            config=one_turn,
            actor_options=options,
        )

    _write_jsonl(prepared, [sample])
    with pytest.raises(ValueError, match="generation_input_fingerprint"):
        run_coser(
            prepared,
            output,
            actor=actor,
            nsp=inert,
            environment=inert,
            config=_coser_config(max_turns=1, min_turns=1, actor_backend="openrouter"),
            actor_options=options,
        )

    changed_transforms = dict(transforms)
    changed_transforms["p1"] = ProfileTransform(
        profile={"Personal Attributes": {"Name": "Different branch"}},
        removed_paths=(),
        padded_paths=(),
        non_pa_nonempty_fields=0,
    )
    with pytest.raises(ValueError, match="generation_input_fingerprint"):
        run_coser(
            prepared,
            output,
            actor=actor,
            nsp=inert,
            environment=inert,
            config=one_turn,
            actor_options={**options, "negative_profiles": changed_transforms},
        )


def _personagym_manifest(path: Path, *, trait: str = "patient") -> None:
    profile = _profile("p1", "Persona One", trait)
    path.write_text(json.dumps({"profiles": [profile]}, ensure_ascii=False), encoding="utf-8")


def _personagym_config(**overrides: Any) -> PersonaGymRunConfig:
    values: dict[str, Any] = {
        "actor_model": "models/shared-id",
        "settings_model": "models/settings",
        "question_model": "models/questions",
        "actor_backend": "gpu",
        "settings_backend": "openrouter",
        "question_backend": "openrouter",
        "questions_per_task": 1,
        "settings_limit": 1,
        "limit": 1,
    }
    values.update(overrides)
    return PersonaGymRunConfig(**values)


def test_personagym_resume_binds_profile_config_settings_and_questions(tmp_path: Path) -> None:
    """Dynamic interview resume validates both helper and actor boundaries."""

    manifest = tmp_path / "profiles.json"
    output = tmp_path / "responses.jsonl"
    _personagym_manifest(manifest)
    setting = RecordingGenerator(json.dumps({"settings": [SETTINGS[0]]}))
    question = RecordingGenerator(
        lambda **kwargs: json.dumps({"questions": [f"Question for {kwargs['metadata']['task']}?"]})
    )
    actor = RecordingGenerator("answer")
    config = _personagym_config()
    summary = run_personagym(
        manifest,
        output,
        setting_selector=setting,
        question_generator=question,
        actor=actor,
        config=config,
    )
    assert summary.written == 1
    response = next(iter(iter_jsonl(output)))
    assert response["generation_input_fingerprint"].startswith("sha256:")
    assert response["backends"] == {
        "actor": "gpu",
        "settings": "openrouter",
        "questions": "openrouter",
    }
    assert response["generation_config"]["selection"] == {"limit": 1}
    assert response["generation_config"]["question_generation"]["questions_per_task"] == 1
    call_counts = (len(setting.calls), len(question.calls), len(actor.calls))
    assert (
        run_personagym(
            manifest,
            output,
            setting_selector=setting,
            question_generator=question,
            actor=actor,
            config=config,
        ).skipped
        == 1
    )
    assert call_counts == (len(setting.calls), len(question.calls), len(actor.calls))

    _personagym_manifest(manifest, trait="stale profile body")
    with pytest.raises(ValueError, match="generation_input_fingerprint"):
        run_personagym(
            manifest,
            output,
            setting_selector=setting,
            question_generator=question,
            actor=actor,
            config=config,
        )

    _personagym_manifest(manifest)
    with pytest.raises(ValueError, match="generation_input_fingerprint"):
        run_personagym(
            manifest,
            output,
            setting_selector=setting,
            question_generator=question,
            actor=actor,
            config=_personagym_config(actor_backend="openrouter"),
        )

    response["settings"] = [SETTINGS[1]]
    _write_jsonl(output, [response])
    with pytest.raises(ValueError, match="generation_input_fingerprint"):
        run_personagym(
            manifest,
            output,
            setting_selector=setting,
            question_generator=question,
            actor=actor,
            config=config,
        )


def test_generation_semantic_values_reject_runtime_objects() -> None:
    """Fingerprints never encode classifiers through unstable object reprs."""

    transform = ProfileTransform(
        profile={"Personal Attributes": {"Name": "A"}},
        removed_paths=(("Personality Traits", "Trait"),),
        padded_paths=(),
        non_pa_nonempty_fields=0,
    )
    normalized = semantic_json_value(transform, context="transform")
    assert normalized["profile"]["Personal Attributes"]["Name"] == "A"
    with pytest.raises(TypeError, match="non-serializable runtime object"):
        semantic_json_value(object(), context="classifier")

    assert set(TASKS)  # This fixture intentionally follows all five official tasks.


def test_resume_rejects_success_rows_outside_current_selection(tmp_path: Path) -> None:
    """Shrinking a run cannot leave stale successful rows for later scoring."""

    manifest = tmp_path / "profiles.json"
    manifest.write_text(
        json.dumps(
            {
                "profiles": [
                    _profile("p1", "Persona One", "patient"),
                    _profile("p2", "Persona Two", "curious"),
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    output = tmp_path / "responses.jsonl"
    setting = RecordingGenerator(json.dumps({"settings": [SETTINGS[0]]}))
    question = RecordingGenerator(
        lambda **kwargs: json.dumps({"questions": [f"Question for {kwargs['metadata']['task']}?"]})
    )
    actor = RecordingGenerator("answer")
    assert (
        run_personagym(
            manifest,
            output,
            setting_selector=setting,
            question_generator=question,
            actor=actor,
            config=_personagym_config(limit=2),
        ).written
        == 2
    )
    with pytest.raises(ValueError, match="resume selection collision"):
        run_personagym(
            manifest,
            output,
            setting_selector=setting,
            question_generator=question,
            actor=actor,
            config=_personagym_config(limit=1),
        )

    prepared = tmp_path / "coser-prepared.jsonl"
    simulations = tmp_path / "coser-responses.jsonl"
    _write_jsonl(prepared, [_coser_sample()])
    inert = RecordingGenerator('{"next_speaker":"actor-2"}')
    run_coser(
        prepared,
        simulations,
        actor=RecordingGenerator("reply"),
        nsp=inert,
        environment=inert,
        config=_coser_config(max_turns=1, min_turns=1),
        actor_options={"components": "none"},
    )
    prepared.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="resume selection collision"):
        run_coser(
            prepared,
            simulations,
            actor=RecordingGenerator("reply"),
            nsp=inert,
            environment=inert,
            config=_coser_config(max_turns=1, min_turns=1),
            actor_options={"components": "none"},
        )
