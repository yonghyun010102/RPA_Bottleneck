"""Prepared-manifest and response-artifact boundary regressions."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

import rpa.cli as cli
from benchmarks.coser.prepare import PrepareConfig, prepare_coser
from benchmarks.coser.rebind import rebind_prepared_coser
from benchmarks.coser.run import CoSERRunConfig, run_coser
from benchmarks.coser.score import CoSERScoreConfig, score_coser
from benchmarks.coser.validation import validate_coser_prepared
from benchmarks.generation_inputs import (
    COSER_RESPONSE_ARTIFACT_NAMESPACE,
    PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE,
    response_artifact_fingerprint,
)
from benchmarks.pairing import coser_pair_fingerprint
from benchmarks.personagym.prepare import prepare_personagym
from benchmarks.personagym.run import PersonaGymRunConfig, run_personagym
from benchmarks.personagym.score import PersonaGymScoreConfig, score_personagym
from benchmarks.personagym.tasks import SETTINGS, TASKS
from benchmarks.protocols import iter_jsonl
from rpa.runtime import RunPaths, record_run_artifact, write_run_manifest


class RecordingGenerator:
    """Return deterministic output while counting every attempted model call."""

    def __init__(self, response: str | Callable[..., str]) -> None:
        self.response = response
        self.calls = 0

    def __call__(
        self,
        messages: Sequence[Mapping[str, str]],
        **kwargs: Any,
    ) -> str:
        self.calls += 1
        if callable(self.response):
            return self.response(messages=messages, **kwargs)
        return self.response


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _profile(
    profile_id: str,
    *,
    name: str,
    disposition: str,
    base_profile_id: str | None = None,
    structure: str = "structured",
) -> dict[str, Any]:
    return {
        "profile_id": profile_id,
        "base_profile_id": base_profile_id or profile_id,
        "conditions": {
            "familiarity": "known",
            "disposition": disposition,
            "structure": structure,
        },
        "profile": {
            "Personal Attributes": {"Name": name, "Occupation": "researcher"},
            "Personality Traits": {"Positive Traits": f"{name} is patient."},
        },
    }


def _coser_sources(tmp_path: Path, *, scenarios: int = 1) -> tuple[Path, Path, Path]:
    manifest = tmp_path / "profiles.json"
    profiles = [
        _profile("p1", name="Alpha", disposition="moral"),
        _profile("p2", name="Beta", disposition="immoral"),
        _profile("p3", name="Gamma", disposition="moral"),
    ]
    _write_json(manifest, {"profiles": profiles})
    groups = tmp_path / "groups.json"
    _write_json(
        groups,
        {
            "groups": [
                {
                    "group_id": "group-one",
                    "base_group_id": "base-group-one",
                    "profile_ids": ["p1", "p2", "p3"],
                    "familiarity": "known",
                    "summary": "Three researchers meet.",
                }
            ]
        },
    )
    prepared = tmp_path / "prepared.jsonl"
    generator = RecordingGenerator(
        lambda **kwargs: (
            f"Distinct scene {kwargs['metadata']['scenario_index'] + 1} begins. "
            "The researchers gather. A decision awaits."
        )
    )
    prepare_coser(
        manifest,
        groups,
        prepared,
        generator,
        config=PrepareConfig(
            expected_groups=1,
            scenarios_per_group=scenarios,
            model="scenario-model",
            backend="fake",
        ),
    )
    return manifest, groups, prepared


def _persona_sources(tmp_path: Path, *, count: int = 1) -> tuple[Path, Path]:
    manifest = tmp_path / "profiles.json"
    profiles = [
        _profile(
            f"p{index}",
            name=f"Persona {index}",
            disposition="moral" if index % 2 else "immoral",
        )
        for index in range(1, count + 1)
    ]
    _write_json(manifest, {"profiles": profiles})
    prepared = tmp_path / "prepared.jsonl"
    prepare_personagym(manifest, prepared)
    return manifest, prepared


def _coser_run_config() -> CoSERRunConfig:
    return CoSERRunConfig(
        actor_model="actor-model",
        nsp_model="nsp-model",
        environment_model="environment-model",
        actor_backend="fake",
        nsp_backend="fake",
        environment_backend="fake",
        max_turns=1,
        min_turns=1,
    )


def _persona_run_config() -> PersonaGymRunConfig:
    return PersonaGymRunConfig(
        actor_model="actor-model",
        settings_model="settings-model",
        question_model="question-model",
        actor_backend="fake",
        settings_backend="fake",
        question_backend="fake",
        questions_per_task=1,
        settings_limit=1,
    )


def _persona_generators() -> tuple[RecordingGenerator, RecordingGenerator, RecordingGenerator]:
    setting = RecordingGenerator(json.dumps({"settings": [SETTINGS[0]]}))
    question = RecordingGenerator(
        lambda **kwargs: json.dumps({"questions": [f"Question for {kwargs['metadata']['task']}?"]})
    )
    return setting, question, RecordingGenerator("Persona answer.")


@pytest.mark.parametrize(
    "mutation",
    [
        "profile_id",
        "base_profile_id",
        "profile_body",
        "display_name",
        "actor_conditions",
        "session_conditions",
        "sample_id",
    ],
)
def test_coser_manifest_tamper_fails_before_calls_or_response_write(
    tmp_path: Path,
    mutation: str,
) -> None:
    """Every embedded CoSER profile/session field is bound to the selection."""

    manifest, groups, prepared = _coser_sources(tmp_path)
    sample = next(iter(iter_jsonl(prepared)))
    if mutation == "profile_id":
        sample["actors"][0]["profile_id"] = "other-profile"
    elif mutation == "base_profile_id":
        sample["actors"][0]["base_profile_id"] = "p2"
        sample["pair_fingerprint"] = coser_pair_fingerprint(sample)
    elif mutation == "profile_body":
        sample["actors"][0]["profile"]["Personal Attributes"]["Occupation"] = "tampered"
    elif mutation == "display_name":
        sample["actors"][0]["name"] = "Tampered Name"
    elif mutation == "actor_conditions":
        sample["actors"][0]["conditions"]["familiarity"] = "unknown"
    elif mutation == "session_conditions":
        sample["conditions"]["structure"] = "unstructured"
    else:
        sample["sample_id"] = "coser:tampered:sample:1"
    _write_jsonl(prepared, [sample])

    actor = RecordingGenerator("must not run")
    nsp = RecordingGenerator('{"next_speaker":"actor-2"}')
    environment = RecordingGenerator("must not run")
    responses = tmp_path / "responses.jsonl"
    with pytest.raises(ValueError):
        run_coser(
            prepared,
            responses,
            actor=actor,
            nsp=nsp,
            environment=environment,
            config=_coser_run_config(),
            actor_options={"components": "none"},
            profile_manifest=manifest,
            group_mapping=groups,
            dataset_version="corrected",
        )

    assert (actor.calls, nsp.calls, environment.calls) == (0, 0, 0)
    assert not responses.exists()


@pytest.mark.parametrize(
    "mutation",
    [
        "profile_id",
        "base_profile_id",
        "profile_body",
        "display_name",
        "conditions",
        "sample_id",
    ],
)
def test_personagym_manifest_tamper_fails_before_calls_or_response_write(
    tmp_path: Path,
    mutation: str,
) -> None:
    """Prepared PersonaGym subsets cannot override their canonical profiles."""

    manifest, prepared = _persona_sources(tmp_path)
    profile = next(iter(iter_jsonl(prepared)))
    if mutation == "profile_id":
        profile["profile_id"] = "other-profile"
    elif mutation == "base_profile_id":
        profile["base_profile_id"] = "other-base"
    elif mutation == "profile_body":
        profile["profile"]["Personal Attributes"]["Occupation"] = "tampered"
    elif mutation == "display_name":
        profile["name"] = "Tampered Name"
    elif mutation == "conditions":
        profile["conditions"]["familiarity"] = "unknown"
    else:
        profile["sample_id"] = "personagym:tampered:sample"
    _write_jsonl(prepared, [profile])

    setting, question, actor = _persona_generators()
    responses = tmp_path / "responses.jsonl"
    with pytest.raises(ValueError):
        run_personagym(
            prepared,
            responses,
            setting_selector=setting,
            question_generator=question,
            actor=actor,
            config=_persona_run_config(),
            canonical_manifest=manifest,
        )

    assert (setting.calls, question.calls, actor.calls) == (0, 0, 0)
    assert not responses.exists()


def test_cli_manifest_boundary_precedes_backend_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The standalone run CLI rejects tampering before registry construction."""

    manifest, prepared = _persona_sources(tmp_path)
    record = next(iter(iter_jsonl(prepared)))
    record["name"] = "Tampered Name"
    _write_jsonl(prepared, [record])
    paths = RunPaths(tmp_path / "run")
    paths.root.mkdir()
    paths.prepared.write_bytes(prepared.read_bytes())
    args = cli.build_parser().parse_args(
        ["benchmark", "run", "personagym", "--manifest", str(manifest)]
    )
    config = cli._configured(args, cli._roles_for_args(args, "run"))
    write_run_manifest(
        paths,
        benchmark="personagym",
        config=config,
        profile_manifest=manifest,
        seed=args.seed,
    )
    record_run_artifact(paths, "prepared", paths.prepared)
    constructed = 0

    def forbidden_registry(config: Mapping[str, Any]) -> None:
        del config
        nonlocal constructed
        constructed += 1
        raise AssertionError("BackendRegistry must not be constructed")

    monkeypatch.setattr(cli, "_run_context", lambda *_args, **_kwargs: paths)
    monkeypatch.setattr(cli, "BackendRegistry", forbidden_registry)
    with pytest.raises(ValueError, match="name does not match"):
        cli._handle_benchmark(args)

    assert constructed == 0
    assert not paths.responses.exists()


def test_coser_validation_accepts_corrected_legacy_and_rebound_manifests(
    tmp_path: Path,
) -> None:
    """Stable base slots support both mappings and profile-axis rebinding."""

    corrected_root = tmp_path / "corrected"
    corrected_root.mkdir()
    manifest, groups, corrected = _coser_sources(corrected_root)
    assert (
        len(
            validate_coser_prepared(
                corrected,
                profile_manifest=manifest,
                group_mapping=groups,
                dataset_version="corrected",
            )
        )
        == 1
    )

    legacy = tmp_path / "legacy.jsonl"
    prepare_coser(
        manifest,
        groups,
        legacy,
        RecordingGenerator(
            "A legacy-compatible scene begins. The group gathers. A decision awaits."
        ),
        config=PrepareConfig(
            mode="legacy",
            expected_groups=1,
            scenarios_per_group=1,
        ),
    )
    assert (
        len(
            validate_coser_prepared(
                legacy,
                profile_manifest=manifest,
                group_mapping=groups,
                dataset_version="legacy",
            )
        )
        == 1
    )

    rewritten_manifest = tmp_path / "rewritten.json"
    rewritten = [
        _profile(
            f"rewrite-p{index}",
            base_profile_id=f"p{index}",
            name=f"Rewritten {index}",
            disposition="moral" if index != 2 else "immoral",
            structure="unstructured",
        )
        for index in range(1, 4)
    ]
    _write_json(rewritten_manifest, {"profiles": rewritten})
    rebound = tmp_path / "rebound.jsonl"
    rebind_prepared_coser(
        corrected,
        rewritten_manifest,
        rebound,
        expected_mode="corrected",
        group_mapping=groups,
    )
    assert (
        len(
            validate_coser_prepared(
                rebound,
                profile_manifest=rewritten_manifest,
                group_mapping=groups,
                dataset_version="corrected",
            )
        )
        == 1
    )


@pytest.mark.parametrize("stale_field", ["pair", "generation"])
def test_coser_prevalidates_later_success_cache_before_missing_first_sample(
    tmp_path: Path,
    stale_field: str,
) -> None:
    """A stale later cache row cannot follow an appended missing first row."""

    manifest, groups, prepared = _coser_sources(tmp_path, scenarios=2)
    samples = list(iter_jsonl(prepared))
    later_only = tmp_path / "later-only.jsonl"
    _write_jsonl(later_only, [samples[1]])
    responses = tmp_path / "responses.jsonl"
    run_coser(
        later_only,
        responses,
        actor=RecordingGenerator("Cached later answer."),
        nsp=RecordingGenerator('{"next_speaker":"actor-2"}'),
        environment=RecordingGenerator("Cached environment."),
        config=_coser_run_config(),
        actor_options={"components": "none"},
        profile_manifest=manifest,
        group_mapping=groups,
        dataset_version="corrected",
    )
    cached = next(iter(iter_jsonl(responses)))
    if stale_field == "pair":
        cached["base_group_id"] = "tampered-base-group"
    else:
        cached["generation_input_fingerprint"] = "sha256:stale-generation"
    cached["response_artifact_fingerprint"] = response_artifact_fingerprint(
        COSER_RESPONSE_ARTIFACT_NAMESPACE,
        cached,
    )
    _write_jsonl(responses, [cached])
    before = responses.read_bytes()
    actor = RecordingGenerator("must not run")
    nsp = RecordingGenerator('{"next_speaker":"actor-2"}')
    environment = RecordingGenerator("must not run")

    with pytest.raises(ValueError):
        run_coser(
            prepared,
            responses,
            actor=actor,
            nsp=nsp,
            environment=environment,
            config=_coser_run_config(),
            actor_options={"components": "none"},
            profile_manifest=manifest,
            group_mapping=groups,
            dataset_version="corrected",
        )

    assert (actor.calls, nsp.calls, environment.calls) == (0, 0, 0)
    assert responses.read_bytes() == before


@pytest.mark.parametrize("stale_field", ["pair", "generation"])
def test_personagym_prevalidates_later_success_cache_before_missing_first_profile(
    tmp_path: Path,
    stale_field: str,
) -> None:
    """PersonaGym validates the complete resume cache before helper generation."""

    manifest, prepared = _persona_sources(tmp_path, count=2)
    profiles = list(iter_jsonl(prepared))
    later_only = tmp_path / "later-only.jsonl"
    _write_jsonl(later_only, [profiles[1]])
    responses = tmp_path / "responses.jsonl"
    setting, question, actor = _persona_generators()
    run_personagym(
        later_only,
        responses,
        setting_selector=setting,
        question_generator=question,
        actor=actor,
        config=_persona_run_config(),
        canonical_manifest=manifest,
    )
    cached = next(iter(iter_jsonl(responses)))
    if stale_field == "pair":
        cached["base_profile_id"] = "tampered-base-profile"
    else:
        cached["generation_input_fingerprint"] = "sha256:stale-generation"
    cached["response_artifact_fingerprint"] = response_artifact_fingerprint(
        PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE,
        cached,
    )
    _write_jsonl(responses, [cached])
    before = responses.read_bytes()
    resumed_setting, resumed_question, resumed_actor = _persona_generators()

    with pytest.raises(ValueError):
        run_personagym(
            prepared,
            responses,
            setting_selector=resumed_setting,
            question_generator=resumed_question,
            actor=resumed_actor,
            config=_persona_run_config(),
            canonical_manifest=manifest,
        )

    assert (resumed_setting.calls, resumed_question.calls, resumed_actor.calls) == (0, 0, 0)
    assert responses.read_bytes() == before


def test_coser_score_rejects_response_artifact_tamper_on_first_score(
    tmp_path: Path,
) -> None:
    """Transcript edits fail before the first judge call or score append."""

    manifest, groups, prepared = _coser_sources(tmp_path)
    responses = tmp_path / "responses.jsonl"
    run_coser(
        prepared,
        responses,
        actor=RecordingGenerator("Original actor response."),
        nsp=RecordingGenerator('{"next_speaker":"actor-2"}'),
        environment=RecordingGenerator("Environment response."),
        config=_coser_run_config(),
        actor_options={"components": "none"},
        profile_manifest=manifest,
        group_mapping=groups,
        dataset_version="corrected",
    )
    simulation = next(iter(iter_jsonl(responses)))
    simulation["turns"][0]["content"] = "Tampered transcript."
    _write_jsonl(responses, [simulation])
    judge = RecordingGenerator('{"flaws":[]}')
    scores = tmp_path / "scores.jsonl"

    with pytest.raises(ValueError, match="response_artifact_fingerprint"):
        score_coser(
            responses,
            scores,
            judge=judge,
            config=CoSERScoreConfig(judge_model="judge-model", judge_backend="fake"),
        )

    assert judge.calls == 0
    assert not scores.exists()


def test_personagym_score_rejects_response_artifact_tamper_on_first_score(
    tmp_path: Path,
) -> None:
    """Answer edits fail before exemplar/evaluator calls or score append."""

    manifest, prepared = _persona_sources(tmp_path)
    responses = tmp_path / "responses.jsonl"
    setting, question, actor = _persona_generators()
    run_personagym(
        prepared,
        responses,
        setting_selector=setting,
        question_generator=question,
        actor=actor,
        config=_persona_run_config(),
        canonical_manifest=manifest,
    )
    interview = next(iter(iter_jsonl(responses)))
    interview["tasks"][TASKS[0]][0]["response"] = "Tampered answer."
    _write_jsonl(responses, [interview])
    exemplar = RecordingGenerator(
        json.dumps({"examples": {str(score): "example" for score in range(1, 6)}})
    )
    evaluator1 = RecordingGenerator('{"score":3}')
    evaluator2 = RecordingGenerator('{"score":3}')
    scores = tmp_path / "scores.jsonl"

    with pytest.raises(ValueError, match="response_artifact_fingerprint"):
        score_personagym(
            responses,
            scores,
            exemplar_generator=exemplar,
            evaluator1=evaluator1,
            evaluator2=evaluator2,
            config=PersonaGymScoreConfig(
                exemplar_model="exemplar-model",
                exemplar_backend="fake",
                evaluator1_model="evaluator-one",
                evaluator1_backend="fake",
                evaluator2_model="evaluator-two",
                evaluator2_backend="fake",
            ),
        )

    assert (exemplar.calls, evaluator1.calls, evaluator2.calls) == (0, 0, 0)
    assert not scores.exists()
