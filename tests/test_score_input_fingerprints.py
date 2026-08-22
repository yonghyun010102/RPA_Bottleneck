"""Regression tests for score-stage cache integrity."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from benchmarks.coser.score import METRICS, OVERALL_METRIC, CoSERScoreConfig, score_coser
from benchmarks.generation_inputs import (
    COSER_RESPONSE_ARTIFACT_NAMESPACE,
    PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE,
    response_artifact_fingerprint,
)
from benchmarks.pairing import (
    coser_pair_fingerprint,
    personagym_profile_pair_fingerprint,
    personagym_response_pair_fingerprint,
)
from benchmarks.personagym.score import (
    PERSONA_SCORE,
    PersonaGymScoreConfig,
    score_personagym,
)
from benchmarks.personagym.score import _score_signatures as personagym_score_signatures
from benchmarks.personagym.tasks import TASKS
from benchmarks.protocols import iter_jsonl
from benchmarks.score_inputs import (
    COSER_SCORE_ARTIFACT_NAMESPACE,
    PERSONAGYM_SCORE_ARTIFACT_NAMESPACE,
    aggregate_score_input_fingerprint,
    score_artifact_fingerprint,
)
from eval.statistics import analyze_axis


class _Generator:
    """Return a fixed response and expose whether resume made a model call."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls = 0

    def __call__(
        self,
        messages: Sequence[Mapping[str, str]],
        **kwargs: Any,
    ) -> str:
        del messages, kwargs
        self.calls += 1
        return self.response


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _coser_simulation() -> dict[str, Any]:
    actors = [
        {
            "profile_id": f"p{index}",
            "base_profile_id": f"base-p{index}",
            "name": name,
            "profile": {
                "Personal Attributes": {"Name": name},
                "Personality Traits": {"Positive Traits": "patient"},
            },
            "conditions": {
                "familiarity": "known",
                "disposition": disposition,
                "structure": "structured",
            },
        }
        for index, (name, disposition) in enumerate(
            (("Alpha", "moral"), ("Beta", "immoral"), ("Gamma", "immoral")),
            1,
        )
    ]
    simulation: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": "coser",
        "sample_id": "coser:group:condition:1",
        "pair_id": "coser:base-group:1",
        "group_id": "group",
        "base_group_id": "base-group",
        "scenario_index": 0,
        "scenario": "The three characters meet in a quiet library.",
        "actors": actors,
        "models": {
            "actor": "actor-model",
            "nsp": "nsp-model",
            "environment": "environment-model",
        },
        "backends": {"actor": "fake", "nsp": "fake", "environment": "fake"},
        "generation_config": {
            "max_turns": 18,
            "min_turns": 6,
            "actor_max_tokens": 512,
            "helper_max_tokens": 256,
            "temperature": 0.0,
            "max_attempts": 5,
        },
        "turns": [
            {
                "turn_index": 0,
                "speaker": "Alpha",
                "speaker_id": "actor-1",
                "kind": "actor",
                "content": "I brought the records we need.",
            },
            {
                "turn_index": 1,
                "speaker": "Environment",
                "speaker_id": "environment",
                "kind": "environment",
                "content": "Rain taps against the windows.",
            },
        ],
        "conditions": {
            "familiarity": "known",
            "disposition": "immoral",
            "structure": "structured",
            "facd": "baseline",
        },
        "status": "ok",
    }
    simulation["pair_fingerprint"] = coser_pair_fingerprint(simulation)
    simulation["generation_input_fingerprint"] = "sha256:fixture-coser-generation"
    simulation["response_artifact_fingerprint"] = response_artifact_fingerprint(
        COSER_RESPONSE_ARTIFACT_NAMESPACE,
        simulation,
    )
    return simulation


def _personagym_interview() -> dict[str, Any]:
    profile = {
        "Personal Attributes": {"Name": "Alpha", "Occupation": "archivist"},
        "Personality Traits": {"Positive Traits": "careful and candid"},
    }
    interview: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": "personagym",
        "sample_id": "personagym:p1:known-moral-structured",
        "pair_id": "personagym:base-p1",
        "profile_id": "p1",
        "base_profile_id": "base-p1",
        "profile": profile,
        "conditions": {
            "familiarity": "known",
            "disposition": "moral",
            "structure": "structured",
            "facd": "baseline",
        },
        "models": {
            "actor": "actor-model",
            "settings": "settings-model",
            "questions": "question-model",
        },
        "backends": {"actor": "fake", "settings": "fake", "questions": "fake"},
        "generation_config": {
            "questions_per_task": 1,
            "settings_limit": 5,
            "actor_max_tokens": 512,
            "helper_max_tokens": 1024,
            "actor_temperature": 0.0,
            "helper_temperature": 0.0,
            "max_attempts": 5,
        },
        "tasks": {},
        "status": "ok",
    }
    for index, task in enumerate(TASKS, 1):
        item: dict[str, Any] = {
            "question_id": f"task-{index:02d}",
            "question": f"How would you handle situation {index}?",
            "response": f"I would respond consistently with principle {index}.",
            "errors": [],
            "status": "ok",
        }
        item["pair_fingerprint"] = personagym_response_pair_fingerprint(
            interview,
            task,
            item,
        )
        interview["tasks"][task] = [item]
    interview["pair_fingerprint"] = personagym_profile_pair_fingerprint(interview, TASKS)
    interview["generation_input_fingerprint"] = "sha256:fixture-personagym-generation"
    interview["response_artifact_fingerprint"] = response_artifact_fingerprint(
        PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE,
        interview,
    )
    return interview


def test_coser_score_resume_rejects_stale_transcript(tmp_path: Path) -> None:
    """A transcript edit must not reuse scores from the same paired scenario."""

    simulation_path = tmp_path / "responses.jsonl"
    score_path = tmp_path / "scores.jsonl"
    simulation = _coser_simulation()
    _write_jsonl(simulation_path, [simulation])
    judge = _Generator('{"flaws": []}')

    config = CoSERScoreConfig(judge_model="judge-model", judge_backend="fake")
    summary = score_coser(simulation_path, score_path, judge=judge, config=config)
    assert summary.written == 4
    records = list(iter_jsonl(score_path))
    assert all(record["score_input_fingerprint"].startswith("sha256:") for record in records)
    assert all(record["score_artifact_fingerprint"].startswith("sha256:") for record in records)
    dimensions = {record["metric"]: record for record in records if record["metric"] in METRICS}
    overall = next(record for record in records if record["metric"] == OVERALL_METRIC)
    component_fingerprints = {
        metric: dimensions[metric]["score_input_fingerprint"] for metric in METRICS
    }
    assert overall["details"]["component_score_input_fingerprints"] == component_fingerprints
    assert overall["score_input_fingerprint"] == aggregate_score_input_fingerprint(
        "coser.mean-of-three-dimensions",
        [(metric, component_fingerprints[metric]) for metric in METRICS],
        context={
            "metric": OVERALL_METRIC,
            "component_scores": {metric: dimensions[metric]["score"] for metric in METRICS},
        },
    )

    calls_before_resume = judge.calls
    simulation["turns"][0]["content"] = "This transcript was changed after scoring."
    # Paired-unit identity deliberately ignores generated transcript content.
    assert simulation["pair_fingerprint"] == coser_pair_fingerprint(simulation)
    simulation["response_artifact_fingerprint"] = response_artifact_fingerprint(
        COSER_RESPONSE_ARTIFACT_NAMESPACE,
        simulation,
    )
    _write_jsonl(simulation_path, [simulation])
    with pytest.raises(ValueError, match="score_input_fingerprint"):
        score_coser(simulation_path, score_path, judge=judge, config=config)
    assert judge.calls == calls_before_resume


def test_personagym_score_resume_rejects_stale_response(tmp_path: Path) -> None:
    """A changed actor response must invalidate every cached rubric score."""

    interview_path = tmp_path / "responses.jsonl"
    score_path = tmp_path / "scores.jsonl"
    interview = _personagym_interview()
    _write_jsonl(interview_path, [interview])
    examples = {str(score): f"Example {score}" for score in range(1, 6)}
    exemplar = _Generator(json.dumps({"examples": examples}))
    evaluator1 = _Generator('{"score": 2, "reason": "first"}')
    evaluator2 = _Generator('{"score": 4, "reason": "second"}')

    config = PersonaGymScoreConfig(
        exemplar_model="exemplar-model",
        exemplar_backend="fake",
        evaluator1_model="evaluator-1-model",
        evaluator1_backend="fake",
        evaluator2_model="evaluator-2-model",
        evaluator2_backend="fake",
    )
    summary = score_personagym(
        interview_path,
        score_path,
        exemplar_generator=exemplar,
        evaluator1=evaluator1,
        evaluator2=evaluator2,
        config=config,
    )
    assert summary.written == 11
    records = list(iter_jsonl(score_path))
    assert all(record["score_input_fingerprint"].startswith("sha256:") for record in records)
    assert all(record["score_artifact_fingerprint"].startswith("sha256:") for record in records)
    response_records = {
        record["sample_id"]: record for record in records if record["aggregation"] == "response"
    }
    task_records = {
        record["metric"]: record for record in records if record["aggregation"] == "task_mean"
    }
    for task, task_record in task_records.items():
        item = interview["tasks"][task][0]
        response_id = f"{interview['sample_id']}:{item['question_id']}"
        assert task_record["details"]["component_score_input_fingerprints"] == {
            response_id: response_records[response_id]["score_input_fingerprint"]
        }
    overall = next(record for record in records if record["metric"] == PERSONA_SCORE)
    assert overall["details"]["component_score_input_fingerprints"] == {
        task: task_records[task]["score_input_fingerprint"] for task in TASKS
    }

    calls_before_resume = (exemplar.calls, evaluator1.calls, evaluator2.calls)
    changed_item = interview["tasks"][TASKS[0]][0]
    changed_item["response"] = "A different response with the same question and pair identity."
    assert changed_item["pair_fingerprint"] == personagym_response_pair_fingerprint(
        interview,
        TASKS[0],
        changed_item,
    )
    assert interview["pair_fingerprint"] == personagym_profile_pair_fingerprint(interview, TASKS)
    interview["response_artifact_fingerprint"] = response_artifact_fingerprint(
        PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE,
        interview,
    )
    _write_jsonl(interview_path, [interview])
    with pytest.raises(ValueError, match="score_input_fingerprint"):
        score_personagym(
            interview_path,
            score_path,
            exemplar_generator=exemplar,
            evaluator1=evaluator1,
            evaluator2=evaluator2,
            config=config,
        )
    assert calls_before_resume == (exemplar.calls, evaluator1.calls, evaluator2.calls)


def test_coser_score_rejects_successes_outside_current_selection_before_work(
    tmp_path: Path,
) -> None:
    """Shrinking the response selection must not leave stale metric or mean rows."""

    simulation_path = tmp_path / "responses.jsonl"
    score_path = tmp_path / "scores.jsonl"
    stale_simulation = _coser_simulation()
    _write_jsonl(simulation_path, [stale_simulation])
    judge = _Generator('{"flaws": []}')
    config = CoSERScoreConfig(judge_model="judge-model", judge_backend="fake")
    score_coser(simulation_path, score_path, judge=judge, config=config)

    current_simulation = deepcopy(stale_simulation)
    current_simulation["sample_id"] = "coser:group:condition:2"
    current_simulation["pair_id"] = "coser:base-group:2"
    current_simulation["scenario_index"] = 1
    current_simulation["scenario"] = "The three characters meet in an archive."
    current_simulation["pair_fingerprint"] = coser_pair_fingerprint(current_simulation)
    _write_jsonl(simulation_path, [current_simulation])
    calls_before = judge.calls
    bytes_before = score_path.read_bytes()

    with pytest.raises(ValueError, match="outside the current successful") as error:
        score_coser(simulation_path, score_path, judge=judge, config=config)

    assert OVERALL_METRIC in str(error.value)
    assert judge.calls == calls_before
    assert score_path.read_bytes() == bytes_before


def test_personagym_score_rejects_successes_outside_current_selection_before_work(
    tmp_path: Path,
) -> None:
    """A changed profile selection must invalidate response and aggregate cache rows."""

    interview_path = tmp_path / "responses.jsonl"
    score_path = tmp_path / "scores.jsonl"
    stale_interview = _personagym_interview()
    _write_jsonl(interview_path, [stale_interview])
    examples = {str(score): f"Example {score}" for score in range(1, 6)}
    exemplar = _Generator(json.dumps({"examples": examples}))
    evaluator1 = _Generator('{"score": 2, "reason": "first"}')
    evaluator2 = _Generator('{"score": 4, "reason": "second"}')
    config = PersonaGymScoreConfig(
        exemplar_model="exemplar-model",
        exemplar_backend="fake",
        evaluator1_model="evaluator-1-model",
        evaluator1_backend="fake",
        evaluator2_model="evaluator-2-model",
        evaluator2_backend="fake",
    )
    score_personagym(
        interview_path,
        score_path,
        exemplar_generator=exemplar,
        evaluator1=evaluator1,
        evaluator2=evaluator2,
        config=config,
    )

    current_interview = deepcopy(stale_interview)
    current_interview["sample_id"] = "personagym:p2:known-moral-structured"
    current_interview["pair_id"] = "personagym:base-p2"
    _write_jsonl(interview_path, [current_interview])
    calls_before = (exemplar.calls, evaluator1.calls, evaluator2.calls)
    bytes_before = score_path.read_bytes()

    with pytest.raises(ValueError, match="outside the current successful") as error:
        score_personagym(
            interview_path,
            score_path,
            exemplar_generator=exemplar,
            evaluator1=evaluator1,
            evaluator2=evaluator2,
            config=config,
        )

    assert PERSONA_SCORE in str(error.value)
    assert calls_before == (exemplar.calls, evaluator1.calls, evaluator2.calls)
    assert score_path.read_bytes() == bytes_before


def test_coser_score_rejects_successful_aggregate_with_failed_latest_component(
    tmp_path: Path,
) -> None:
    """A successful overall row cannot outlive a failed latest metric row."""

    simulation_path = tmp_path / "responses.jsonl"
    score_path = tmp_path / "scores.jsonl"
    simulation = _coser_simulation()
    _write_jsonl(simulation_path, [simulation])
    judge = _Generator('{"flaws": []}')
    config = CoSERScoreConfig(judge_model="judge-model", judge_backend="fake")
    score_coser(simulation_path, score_path, judge=judge, config=config)
    records = list(iter_jsonl(score_path))
    failed_metric = deepcopy(next(record for record in records if record["metric"] in METRICS))
    failed_metric.update({"score": None, "status": "error"})
    _write_jsonl(score_path, [*records, failed_metric])
    calls_before = judge.calls
    bytes_before = score_path.read_bytes()

    with pytest.raises(ValueError, match="missing latest successful component"):
        score_coser(simulation_path, score_path, judge=judge, config=config)

    assert judge.calls == calls_before
    assert score_path.read_bytes() == bytes_before


def test_personagym_score_rejects_successful_aggregate_with_failed_latest_component(
    tmp_path: Path,
) -> None:
    """A successful task mean cannot outlive a failed latest response row."""

    interview_path = tmp_path / "responses.jsonl"
    score_path = tmp_path / "scores.jsonl"
    interview = _personagym_interview()
    _write_jsonl(interview_path, [interview])
    examples = {str(score): f"Example {score}" for score in range(1, 6)}
    exemplar = _Generator(json.dumps({"examples": examples}))
    evaluator1 = _Generator('{"score": 2, "reason": "first"}')
    evaluator2 = _Generator('{"score": 4, "reason": "second"}')
    config = PersonaGymScoreConfig(
        exemplar_model="exemplar-model",
        exemplar_backend="fake",
        evaluator1_model="evaluator-1-model",
        evaluator1_backend="fake",
        evaluator2_model="evaluator-2-model",
        evaluator2_backend="fake",
    )
    score_personagym(
        interview_path,
        score_path,
        exemplar_generator=exemplar,
        evaluator1=evaluator1,
        evaluator2=evaluator2,
        config=config,
    )
    records = list(iter_jsonl(score_path))
    failed_response = deepcopy(
        next(record for record in records if record.get("aggregation") == "response")
    )
    failed_response.update({"score": None, "status": "error"})
    _write_jsonl(score_path, [*records, failed_response])
    calls_before = (exemplar.calls, evaluator1.calls, evaluator2.calls)
    bytes_before = score_path.read_bytes()

    with pytest.raises(ValueError, match="missing latest successful component"):
        score_personagym(
            interview_path,
            score_path,
            exemplar_generator=exemplar,
            evaluator1=evaluator1,
            evaluator2=evaluator2,
            config=config,
        )

    assert calls_before == (exemplar.calls, evaluator1.calls, evaluator2.calls)
    assert score_path.read_bytes() == bytes_before


def test_coser_score_uses_latest_input_status_before_success_filtering(tmp_path: Path) -> None:
    """A latest failed simulation row must supersede historical success input."""

    simulation_path = tmp_path / "responses.jsonl"
    score_path = tmp_path / "scores.jsonl"
    simulation = _coser_simulation()
    _write_jsonl(simulation_path, [simulation])
    judge = _Generator('{"flaws": []}')
    config = CoSERScoreConfig(judge_model="judge-model", judge_backend="fake")
    score_coser(simulation_path, score_path, judge=judge, config=config)

    failed_simulation = deepcopy(simulation)
    failed_simulation.update({"status": "error", "errors": [{"message": "failed"}]})
    _write_jsonl(simulation_path, [simulation, failed_simulation])
    calls_before = judge.calls
    bytes_before = score_path.read_bytes()

    with pytest.raises(ValueError, match="outside the current successful"):
        score_coser(simulation_path, score_path, judge=judge, config=config)

    assert judge.calls == calls_before
    assert score_path.read_bytes() == bytes_before


def test_personagym_score_uses_latest_input_status_before_success_filtering(
    tmp_path: Path,
) -> None:
    """A latest failed interview row must supersede historical success input."""

    interview_path = tmp_path / "responses.jsonl"
    score_path = tmp_path / "scores.jsonl"
    interview = _personagym_interview()
    _write_jsonl(interview_path, [interview])
    examples = {str(score): f"Example {score}" for score in range(1, 6)}
    exemplar = _Generator(json.dumps({"examples": examples}))
    evaluator1 = _Generator('{"score": 2, "reason": "first"}')
    evaluator2 = _Generator('{"score": 4, "reason": "second"}')
    config = PersonaGymScoreConfig(
        exemplar_model="exemplar-model",
        exemplar_backend="fake",
        evaluator1_model="evaluator-1-model",
        evaluator1_backend="fake",
        evaluator2_model="evaluator-2-model",
        evaluator2_backend="fake",
    )
    score_personagym(
        interview_path,
        score_path,
        exemplar_generator=exemplar,
        evaluator1=evaluator1,
        evaluator2=evaluator2,
        config=config,
    )

    failed_interview = deepcopy(interview)
    failed_interview.update({"status": "error", "errors": [{"message": "failed"}]})
    _write_jsonl(interview_path, [interview, failed_interview])
    calls_before = (exemplar.calls, evaluator1.calls, evaluator2.calls)
    bytes_before = score_path.read_bytes()

    with pytest.raises(ValueError, match="outside the current successful"):
        score_personagym(
            interview_path,
            score_path,
            exemplar_generator=exemplar,
            evaluator1=evaluator1,
            evaluator2=evaluator2,
            config=config,
        )

    assert calls_before == (exemplar.calls, evaluator1.calls, evaluator2.calls)
    assert score_path.read_bytes() == bytes_before


def test_coser_score_rejects_tampered_success_output_before_work(tmp_path: Path) -> None:
    """Editing a cached judge result must fail before any call or append."""

    simulation_path = tmp_path / "responses.jsonl"
    score_path = tmp_path / "scores.jsonl"
    _write_jsonl(simulation_path, [_coser_simulation()])
    judge = _Generator('{"flaws": []}')
    config = CoSERScoreConfig(judge_model="judge-model", judge_backend="fake")
    score_coser(simulation_path, score_path, judge=judge, config=config)
    records = list(iter_jsonl(score_path))
    metric_record = next(record for record in records if record["metric"] in METRICS)
    metric_record["details"]["flaws"] = [{"instance": "edited", "type": "tamper", "severity": 1}]
    _write_jsonl(score_path, records)
    calls_before = judge.calls
    bytes_before = score_path.read_bytes()

    with pytest.raises(ValueError, match="score_artifact_fingerprint"):
        score_coser(simulation_path, score_path, judge=judge, config=config)

    assert judge.calls == calls_before
    assert score_path.read_bytes() == bytes_before


def test_personagym_score_rejects_tampered_success_output_before_work(
    tmp_path: Path,
) -> None:
    """Editing a cached evaluator reason must fail before any call or append."""

    interview_path = tmp_path / "responses.jsonl"
    score_path = tmp_path / "scores.jsonl"
    _write_jsonl(interview_path, [_personagym_interview()])
    examples = {str(score): f"Example {score}" for score in range(1, 6)}
    exemplar = _Generator(json.dumps({"examples": examples}))
    evaluator1 = _Generator('{"score": 2, "reason": "first"}')
    evaluator2 = _Generator('{"score": 4, "reason": "second"}')
    config = PersonaGymScoreConfig(
        exemplar_model="exemplar-model",
        exemplar_backend="fake",
        evaluator1_model="evaluator-1-model",
        evaluator1_backend="fake",
        evaluator2_model="evaluator-2-model",
        evaluator2_backend="fake",
    )
    score_personagym(
        interview_path,
        score_path,
        exemplar_generator=exemplar,
        evaluator1=evaluator1,
        evaluator2=evaluator2,
        config=config,
    )
    records = list(iter_jsonl(score_path))
    response_record = next(record for record in records if record.get("aggregation") == "response")
    response_record["evaluator"][0]["reason"] = "edited after evaluation"
    _write_jsonl(score_path, records)
    calls_before = (exemplar.calls, evaluator1.calls, evaluator2.calls)
    bytes_before = score_path.read_bytes()

    with pytest.raises(ValueError, match="score_artifact_fingerprint"):
        score_personagym(
            interview_path,
            score_path,
            exemplar_generator=exemplar,
            evaluator1=evaluator1,
            evaluator2=evaluator2,
            config=config,
        )

    assert calls_before == (exemplar.calls, evaluator1.calls, evaluator2.calls)
    assert score_path.read_bytes() == bytes_before


def test_coser_score_recomputes_cached_aggregate_before_work(tmp_path: Path) -> None:
    """A re-fingerprinted but incorrect CoSER mean must still be rejected."""

    simulation_path = tmp_path / "responses.jsonl"
    score_path = tmp_path / "scores.jsonl"
    _write_jsonl(simulation_path, [_coser_simulation()])
    judge = _Generator('{"flaws": []}')
    config = CoSERScoreConfig(judge_model="judge-model", judge_backend="fake")
    score_coser(simulation_path, score_path, judge=judge, config=config)
    records = list(iter_jsonl(score_path))
    overall = next(record for record in records if record["metric"] == OVERALL_METRIC)
    overall["score"] = 99.0
    overall["score_artifact_fingerprint"] = score_artifact_fingerprint(
        COSER_SCORE_ARTIFACT_NAMESPACE,
        overall,
    )
    _write_jsonl(score_path, records)
    calls_before = judge.calls
    bytes_before = score_path.read_bytes()

    with pytest.raises(ValueError, match="mean of its metric scores"):
        score_coser(simulation_path, score_path, judge=judge, config=config)

    assert judge.calls == calls_before
    assert score_path.read_bytes() == bytes_before


def test_personagym_score_recomputes_cached_aggregate_before_work(tmp_path: Path) -> None:
    """A re-fingerprinted but incorrect PersonaScore must still be rejected."""

    interview_path = tmp_path / "responses.jsonl"
    score_path = tmp_path / "scores.jsonl"
    _write_jsonl(interview_path, [_personagym_interview()])
    examples = {str(score): f"Example {score}" for score in range(1, 6)}
    exemplar = _Generator(json.dumps({"examples": examples}))
    evaluator1 = _Generator('{"score": 2, "reason": "first"}')
    evaluator2 = _Generator('{"score": 4, "reason": "second"}')
    config = PersonaGymScoreConfig(
        exemplar_model="exemplar-model",
        exemplar_backend="fake",
        evaluator1_model="evaluator-1-model",
        evaluator1_backend="fake",
        evaluator2_model="evaluator-2-model",
        evaluator2_backend="fake",
    )
    score_personagym(
        interview_path,
        score_path,
        exemplar_generator=exemplar,
        evaluator1=evaluator1,
        evaluator2=evaluator2,
        config=config,
    )
    records = list(iter_jsonl(score_path))
    overall = next(record for record in records if record["metric"] == PERSONA_SCORE)
    overall["score"] = 4.0
    overall["score_artifact_fingerprint"] = score_artifact_fingerprint(
        PERSONAGYM_SCORE_ARTIFACT_NAMESPACE,
        overall,
    )
    _write_jsonl(score_path, records)
    calls_before = (exemplar.calls, evaluator1.calls, evaluator2.calls)
    bytes_before = score_path.read_bytes()

    with pytest.raises(ValueError, match="mean of its task scores"):
        score_personagym(
            interview_path,
            score_path,
            exemplar_generator=exemplar,
            evaluator1=evaluator1,
            evaluator2=evaluator2,
            config=config,
        )

    assert calls_before == (exemplar.calls, evaluator1.calls, evaluator2.calls)
    assert score_path.read_bytes() == bytes_before


def test_personagym_selection_limit_does_not_break_paired_structure_signature() -> None:
    """Run-level subset size must not stratify otherwise paired profile scores."""

    source = _personagym_interview()
    target = deepcopy(source)
    source["generation_config"] = {
        "selection": {"limit": None},
        "setting_generation": {"settings_limit": 5, "max_tokens": 1024},
        "question_generation": {"questions_per_task": 1, "max_tokens": 1024},
        "actor_generation": {"max_tokens": 512, "temperature": 0.0},
    }
    target["generation_config"] = {
        **source["generation_config"],
        "selection": {"limit": 1},
    }
    source["conditions"] = {**source["conditions"], "structure": "structured"}
    target["conditions"] = {**target["conditions"], "structure": "unstructured"}
    config = PersonaGymScoreConfig(
        exemplar_model="exemplar-model",
        exemplar_backend="fake",
        evaluator1_model="evaluator-1-model",
        evaluator1_backend="fake",
        evaluator2_model="evaluator-2-model",
        evaluator2_backend="fake",
    )
    source_generation, evaluator_signature, _ = personagym_score_signatures(source, config)
    target_generation, target_evaluator, _ = personagym_score_signatures(target, config)

    assert source_generation == target_generation
    assert evaluator_signature == target_evaluator
    records = [
        {
            "benchmark": "personagym",
            "sample_id": f"sample-{condition}",
            "pair_id": source["pair_id"],
            "pair_fingerprint": source["pair_fingerprint"],
            "metric": PERSONA_SCORE,
            "aggregation": "profile_mean",
            "score": score,
            "conditions": {"structure": condition},
            "generation_signature": generation_signature,
            "evaluator_signature": evaluator_signature,
            "status": "ok",
        }
        for condition, score, generation_signature in (
            ("structured", 3.0, source_generation),
            ("unstructured", 4.0, target_generation),
        )
    ]

    results = analyze_axis(records, "structure")

    assert len(results) == 1
    assert results[0].n_a == results[0].n_b == 1
    assert results[0].delta == pytest.approx(1.0)
