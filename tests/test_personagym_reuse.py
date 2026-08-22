"""Exact-stimulus and CLI contracts for PersonaGym question reuse."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

import rpa.cli as cli
from benchmarks.pairing import (
    personagym_profile_pair_fingerprint,
    personagym_response_pair_fingerprint,
)
from benchmarks.personagym import prepare_personagym, reuse_personagym_questions
from benchmarks.personagym.run import PersonaGymRunConfig, run_personagym
from benchmarks.personagym.tasks import SETTINGS, TASKS
from benchmarks.protocols import iter_jsonl
from rpa.config import role_config
from rpa.runtime import file_sha256, record_run_artifact


class RecordingGenerator:
    """Return deterministic text while retaining every prompt boundary."""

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


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        json.dumps({"profiles": rows}, ensure_ascii=False),
        encoding="utf-8",
    )


def _profile(
    profile_id: str,
    base_profile_id: str,
    *,
    structure: str,
) -> dict[str, Any]:
    if structure == "structured":
        profile = {
            "Personal Attributes": {"Name": f"Source {base_profile_id}"},
            "Personality Traits": {"Traits": {"Positive": "careful"}},
        }
    else:
        profile = {
            "Name": f"Target {base_profile_id}",
            "Character Summary": "The same persona rendered as an exact narrative profile.",
        }
    return {
        "profile_id": profile_id,
        "base_profile_id": base_profile_id,
        "conditions": {
            "familiarity": "known",
            "disposition": "moral",
            "structure": structure,
        },
        "profile": profile,
    }


def _make_source(tmp_path: Path, *, settings_count: int = 2) -> tuple[Path, Path]:
    manifest = tmp_path / "source-profiles.json"
    _write_manifest(manifest, [_profile("source-p1", "base-p1", structure="structured")])
    source = tmp_path / "source-responses.jsonl"
    setting = RecordingGenerator(
        json.dumps({"settings": list(SETTINGS[:settings_count])}, ensure_ascii=False)
    )
    questions = RecordingGenerator(
        lambda **kwargs: json.dumps(
            {"questions": [f"  Exact question for {kwargs['metadata']['task']}?  "]},
            ensure_ascii=False,
        )
    )
    summary = run_personagym(
        manifest,
        source,
        setting_selector=setting,
        question_generator=questions,
        actor=RecordingGenerator("Original source answer."),
        config=PersonaGymRunConfig(
            actor_model="source/actor",
            settings_model="source/setting",
            question_model="source/question",
            questions_per_task=1,
            settings_limit=settings_count,
        ),
    )
    assert summary.written == 1
    return manifest, source


def _read_one(path: Path) -> dict[str, Any]:
    records = list(iter_jsonl(path))
    assert len(records) == 1
    return records[0]


def test_reuse_preserves_exact_stimuli_regenerates_actor_and_resumes(tmp_path: Path) -> None:
    """Only the profile and answers may differ across a paired structure run."""

    _, source_path = _make_source(tmp_path)
    source = _read_one(source_path)
    target_manifest = tmp_path / "target-profiles.json"
    _write_manifest(
        target_manifest,
        [_profile("target-p1", "base-p1", structure="unstructured")],
    )
    output = tmp_path / "target-responses.jsonl"
    actor = RecordingGenerator("Regenerated target answer.")
    config = PersonaGymRunConfig(
        actor_model="target/actor",
        questions_per_task=1,
        settings_limit=2,
    )

    summary = reuse_personagym_questions(
        source_path,
        target_manifest,
        output,
        actor=actor,
        config=config,
    )
    assert (summary.written, summary.skipped, summary.failed) == (1, 0, 0)
    target = _read_one(output)
    assert target["profile_id"] == "target-p1"
    assert target["base_profile_id"] == source["base_profile_id"]
    assert target["profile"] != source["profile"]
    assert target["settings"] == source["settings"]
    assert target["pair_id"] == source["pair_id"]
    assert target["pair_fingerprint"] == source["pair_fingerprint"]
    assert target["pair_fingerprint"] == personagym_profile_pair_fingerprint(target, TASKS)
    assert target["input_fingerprint"].startswith("sha256:")
    assert target["generation_input_fingerprint"] == target["input_fingerprint"]
    assert target["response_artifact_fingerprint"].startswith("sha256:")
    assert target["generation_config"] == source["generation_config"]
    assert target["question_source"]["sample_id"] == source["sample_id"]
    assert target["models"] == {
        "actor": "target/actor",
        "settings": "source/setting",
        "questions": "source/question",
    }

    for task in TASKS:
        source_item = source["tasks"][task][0]
        target_item = target["tasks"][task][0]
        assert target_item["question_id"] == source_item["question_id"]
        assert target_item["question"] == source_item["question"]
        assert target_item["response"] == "Regenerated target answer."
        assert target_item["response"] != source_item["response"]
        assert target_item["pair_fingerprint"] == source_item["pair_fingerprint"]
        assert target_item["pair_fingerprint"] == personagym_response_pair_fingerprint(
            target,
            task,
            target_item,
        )
        assert target_item["input_fingerprint"].startswith("sha256:")
    assert len(actor.calls) == len(TASKS)
    assert all(call["metadata"]["stage"] == "run.actor.reuse_questions" for call in actor.calls)
    assert all("Target base-p1" in call["messages"][0]["content"] for call in actor.calls)

    calls_before_resume = len(actor.calls)
    resumed = reuse_personagym_questions(
        source_path,
        target_manifest,
        output,
        actor=actor,
        config=config,
    )
    assert (resumed.written, resumed.skipped) == (0, 1)
    assert len(actor.calls) == calls_before_resume

    with pytest.raises(ValueError, match="Resume collision"):
        reuse_personagym_questions(
            source_path,
            target_manifest,
            output,
            actor=actor,
            config=PersonaGymRunConfig(
                actor_model="different/actor",
                questions_per_task=1,
                settings_limit=2,
            ),
        )
    assert len(actor.calls) == calls_before_resume

    target["tasks"][TASKS[0]][0]["response"] = "Tampered reused answer."
    output.write_text(json.dumps(target, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="response_artifact_fingerprint"):
        reuse_personagym_questions(
            source_path,
            target_manifest,
            output,
            actor=actor,
            config=config,
        )
    assert len(actor.calls) == calls_before_resume


def test_reuse_limit_selects_target_order_and_requires_every_base_id(tmp_path: Path) -> None:
    """A profile limit is applied to targets before exact base-ID matching."""

    _, source = _make_source(tmp_path)
    target_manifest = tmp_path / "two-targets.json"
    _write_manifest(
        target_manifest,
        [
            _profile("target-p1", "base-p1", structure="unstructured"),
            _profile("target-p2", "base-p2", structure="unstructured"),
        ],
    )
    limited = reuse_personagym_questions(
        source,
        target_manifest,
        tmp_path / "limited.jsonl",
        actor=RecordingGenerator("answer"),
        config=PersonaGymRunConfig(
            actor_model="target/actor",
            questions_per_task=1,
            settings_limit=2,
            limit=1,
        ),
    )
    assert limited.written == 1

    with pytest.raises(ValueError, match="base_profile_id values.*base-p2"):
        reuse_personagym_questions(
            source,
            target_manifest,
            tmp_path / "unlimited.jsonl",
            actor=RecordingGenerator("answer"),
            config=PersonaGymRunConfig(
                actor_model="target/actor",
                questions_per_task=1,
                settings_limit=2,
            ),
        )


def test_reuse_rejects_stale_success_after_target_selection_shrinks(tmp_path: Path) -> None:
    """A smaller target limit cannot leave an older successful interview in place."""

    source_manifest = tmp_path / "two-source-profiles.json"
    _write_manifest(
        source_manifest,
        [
            _profile("source-p1", "base-p1", structure="structured"),
            _profile("source-p2", "base-p2", structure="structured"),
        ],
    )
    source = tmp_path / "two-source-responses.jsonl"
    run_personagym(
        source_manifest,
        source,
        setting_selector=RecordingGenerator(
            json.dumps({"settings": list(SETTINGS[:2])}, ensure_ascii=False)
        ),
        question_generator=RecordingGenerator(
            lambda **kwargs: json.dumps(
                {"questions": [f"Exact question for {kwargs['metadata']['task']}?"]},
                ensure_ascii=False,
            )
        ),
        actor=RecordingGenerator("Original answer."),
        config=PersonaGymRunConfig(
            actor_model="source/actor",
            settings_model="source/setting",
            question_model="source/question",
            questions_per_task=1,
            settings_limit=2,
        ),
    )
    target_manifest = tmp_path / "two-target-profiles.json"
    _write_manifest(
        target_manifest,
        [
            _profile("target-p1", "base-p1", structure="unstructured"),
            _profile("target-p2", "base-p2", structure="unstructured"),
        ],
    )
    output = tmp_path / "target-responses.jsonl"
    common = {
        "actor_model": "target/actor",
        "questions_per_task": 1,
        "settings_limit": 2,
    }
    initial_actor = RecordingGenerator("Regenerated answer.")
    initial = reuse_personagym_questions(
        source,
        target_manifest,
        output,
        actor=initial_actor,
        config=PersonaGymRunConfig(**common),
    )
    assert initial.written == 2
    before = output.read_bytes()
    resumed_actor = RecordingGenerator("must not be called")

    with pytest.raises(ValueError, match="selection collision"):
        reuse_personagym_questions(
            source,
            target_manifest,
            output,
            actor=resumed_actor,
            config=PersonaGymRunConfig(**common, limit=1),
        )
    assert not resumed_actor.calls
    assert output.read_bytes() == before


def test_reuse_rejects_ambiguous_target_and_source_base_ids(tmp_path: Path) -> None:
    """Pair matching must never guess between duplicate stable identities."""

    _, source_path = _make_source(tmp_path)
    duplicate_targets = tmp_path / "duplicate-targets.json"
    _write_manifest(
        duplicate_targets,
        [
            _profile("target-a", "base-p1", structure="unstructured"),
            _profile("target-b", "base-p1", structure="unstructured"),
        ],
    )
    with pytest.raises(ValueError, match="ambiguous base_profile_id"):
        reuse_personagym_questions(
            source_path,
            duplicate_targets,
            tmp_path / "ambiguous-target-output.jsonl",
            actor=RecordingGenerator("answer"),
            config=PersonaGymRunConfig(questions_per_task=1, settings_limit=2),
        )

    source = _read_one(source_path)
    duplicate_source = dict(source)
    duplicate_source["sample_id"] = "personagym:duplicate-source"
    with source_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(duplicate_source, ensure_ascii=False) + "\n")
    target = tmp_path / "target.json"
    _write_manifest(target, [_profile("target-p1", "base-p1", structure="unstructured")])
    with pytest.raises(ValueError, match="multiple interviews"):
        reuse_personagym_questions(
            source_path,
            target,
            tmp_path / "ambiguous-source-output.jsonl",
            actor=RecordingGenerator("answer"),
            config=PersonaGymRunConfig(questions_per_task=1, settings_limit=2),
        )


@pytest.mark.parametrize("failure", ["status", "tasks", "count", "settings"])
def test_reuse_rejects_unsuccessful_or_incomplete_sources(
    tmp_path: Path,
    failure: str,
) -> None:
    """A source must be a complete successful interview for all five tasks."""

    _, source_path = _make_source(tmp_path)
    source = _read_one(source_path)
    if failure == "status":
        source["status"] = "error"
        expected = "unsuccessful"
    elif failure == "tasks":
        del source["tasks"][TASKS[-1]]
        expected = "task set is incomplete"
    elif failure == "count":
        expected = "expected exactly 2"
    else:
        source["settings"].append(source["settings"][0])
        expected = "repeats setting"
    source_path.write_text(json.dumps(source, ensure_ascii=False) + "\n", encoding="utf-8")
    target = tmp_path / "target.json"
    _write_manifest(target, [_profile("target-p1", "base-p1", structure="unstructured")])
    config = PersonaGymRunConfig(
        questions_per_task=2 if failure == "count" else 1,
        settings_limit=3 if failure == "settings" else 2,
    )
    with pytest.raises(ValueError, match=expected):
        reuse_personagym_questions(
            source_path,
            target,
            tmp_path / "invalid-output.jsonl",
            actor=RecordingGenerator("answer"),
            config=config,
        )


def test_personagym_reuse_cli_scope_and_manifest_provenance(tmp_path: Path) -> None:
    """Reuse mode exposes only the actor role and binds source content identity."""

    source = tmp_path / "source.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    manifest = tmp_path / "profiles.jsonl"
    manifest.write_text("{}\n", encoding="utf-8")
    args = cli.build_parser().parse_args(
        [
            "benchmark",
            "run",
            "personagym",
            "--manifest",
            str(manifest),
            "--outputs-root",
            str(tmp_path / "outputs"),
            "--run-id",
            "question-reuse",
            "--reuse-questions-from",
            str(source),
            "--model",
            "actor=test/actor",
        ]
    )
    assert cli._roles_for_args(args, "run") == frozenset({"actor"})
    config = cli._configured(args, cli._roles_for_args(args, "run"))
    assert role_config(config, "actor").model == "test/actor"
    paths = cli._run_context(args, config)
    run_manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    binding = run_manifest["stage_bindings"]["run"]
    assert set(binding["roles"]) == {"actor"}
    assert binding["config"]["question_reuse"]["source_sha256"] == file_sha256(source)
    assert binding["config"]["question_reuse"]["source"].endswith("source.jsonl")

    pipeline = cli.build_parser().parse_args(
        ["pipeline", "personagym", "--reuse-questions-from", str(source)]
    )
    assert cli._roles_for_args(pipeline, None) == frozenset(
        {
            "actor",
            "personagym_example",
            "personagym_evaluator_1",
            "personagym_evaluator_2",
        }
    )
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(
            ["benchmark", "prepare", "personagym", "--reuse-questions-from", str(source)]
        )

    invalid_helper_override = cli.build_parser().parse_args(
        [
            "benchmark",
            "run",
            "personagym",
            "--reuse-questions-from",
            str(source),
            "--model",
            "personagym_question=unused/question-model",
        ]
    )
    with pytest.raises(ValueError, match="role 'personagym_question' is not valid here"):
        cli._configured(
            invalid_helper_override,
            cli._roles_for_args(invalid_helper_override, "run"),
        )


def test_personagym_reuse_cli_run_calls_only_actor(tmp_path: Path) -> None:
    """The integrated run stage must not construct setting or question helpers."""

    _, source = _make_source(tmp_path)
    target_manifest = tmp_path / "target.json"
    _write_manifest(target_manifest, [_profile("target-p1", "base-p1", structure="unstructured")])
    args = cli.build_parser().parse_args(
        [
            "benchmark",
            "run",
            "personagym",
            "--manifest",
            str(target_manifest),
            "--outputs-root",
            str(tmp_path / "outputs"),
            "--run-id",
            "actor-only-reuse",
            "--reuse-questions-from",
            str(source),
            "--questions-per-rubric",
            "1",
            "--settings-limit",
            "2",
            "--model",
            "actor=test/actor",
        ]
    )
    config = cli._configured(args, cli._roles_for_args(args, "run"))
    paths = cli._run_context(args, config)
    prepare_personagym(target_manifest, paths.prepared)
    record_run_artifact(paths, "prepared", paths.prepared)

    actor = RecordingGenerator("CLI-regenerated answer.")

    class ActorOnlyRegistry:
        def __init__(self) -> None:
            self.roles: list[str] = []

        def callable(self, role: str, **_: Any) -> RecordingGenerator:
            self.roles.append(role)
            if role != "actor":
                raise AssertionError(f"unexpected helper model construction: {role}")
            return actor

    registry = ActorOnlyRegistry()
    summary = cli._run_stage(args, config, paths, registry)  # type: ignore[arg-type]
    assert summary.written == 1
    assert registry.roles == ["actor"]
    assert len(actor.calls) == len(TASKS)
    run_manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert run_manifest["stages"]["run"]["reuse_questions_sha256"] == file_sha256(source)


def test_personagym_reuse_cli_fails_before_run_creation_for_missing_source(
    tmp_path: Path,
) -> None:
    """A misspelled source path must fail before any output directory exists."""

    outputs = tmp_path / "outputs"
    with pytest.raises(SystemExit):
        cli.main(
            [
                "benchmark",
                "run",
                "personagym",
                "--outputs-root",
                str(outputs),
                "--reuse-questions-from",
                str(tmp_path / "missing.jsonl"),
            ]
        )
    assert not outputs.exists()
