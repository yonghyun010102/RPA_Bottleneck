"""Exemplar-conditioned, two-evaluator PersonaGym scoring."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.generation_inputs import (
    PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE,
    validate_stored_response_artifact_fingerprint,
)
from benchmarks.pairing import (
    personagym_profile_pair_fingerprint,
    personagym_response_pair_fingerprint,
    personagym_task_pair_fingerprint,
    validate_stored_fingerprint,
)
from benchmarks.protocols import (
    JsonObject,
    TextGenerator,
    append_jsonl,
    call_json,
    conditions_with_defaults,
    error_dicts,
    iter_jsonl,
)
from benchmarks.score_inputs import (
    PERSONAGYM_SCORE_ARTIFACT_NAMESPACE,
    aggregate_score_input_fingerprint,
    score_artifact_fingerprint,
    score_input_fingerprint,
    validate_stored_score_artifact_fingerprint,
    validate_stored_score_input_fingerprint,
)

from .prompts import evaluator_messages, exemplar_messages
from .rubrics import RUBRICS
from .tasks import TASKS

PERSONA_SCORE = "PersonaScore"


def _response_metric(task: str) -> str:
    """Keep response-level diagnostics distinct from profile-level task means."""

    return f"{task}::response"


@dataclass(frozen=True)
class PersonaGymScoreConfig:
    """Exact evaluator labels and bounded generation settings for scoring."""

    exemplar_model: str | None = None
    exemplar_backend: str | None = None
    evaluator1_model: str | None = None
    evaluator1_backend: str | None = None
    evaluator2_model: str | None = None
    evaluator2_backend: str | None = None
    max_tokens: int = 1_024
    max_attempts: int = 5

    def __post_init__(self) -> None:
        if not 1 <= self.max_attempts <= 5:
            raise ValueError("max_attempts must be between 1 and 5")


@dataclass(frozen=True)
class PersonaGymScoreSummary:
    """Counts from one resumable PersonaGym scoring pass."""

    written: int
    skipped: int
    failed: int


def _examples_parser(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError("exemplar output must be a JSON object")
    examples = value.get("examples", value)
    if not isinstance(examples, Mapping):
        raise ValueError("exemplar output needs an examples object")
    normalized: dict[str, str] = {}
    for score in range(1, 6):
        example = examples.get(str(score), examples.get(score))
        if not isinstance(example, str) or not example.strip():
            raise ValueError(f"missing response example for score {score}")
        normalized[str(score)] = example.strip()
    return normalized


def _evaluation_parser(value: Any) -> JsonObject:
    if not isinstance(value, Mapping):
        raise ValueError("evaluator output must be a JSON object")
    score = value.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError("evaluator score must be numeric")
    if int(score) != score or not 1 <= int(score) <= 5:
        raise ValueError("evaluator score must be an integer from 1 to 5")
    return {"score": int(score), "reason": str(value.get("reason", ""))}


def _response_key(record: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    return (
        record.get("sample_id"),
        record.get("metric"),
        record.get("aggregation", "response"),
    )


def _latest_successful_interviews(interview_path: str | Path) -> list[JsonObject]:
    """Select each sample's latest row, then retain only successful interviews."""

    latest: dict[str, JsonObject] = {}
    for interview in iter_jsonl(interview_path):
        sample_id = interview.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError("PersonaGym interview row requires a non-empty sample_id")
        latest[sample_id] = interview
    return [interview for interview in latest.values() if interview.get("status") == "ok"]


def _latest_successful_score_records(
    output_path: str | Path,
) -> dict[tuple[Any, Any, Any], JsonObject]:
    """Return latest successful score rows while leaving failures retryable."""

    latest: dict[tuple[Any, Any, Any], JsonObject] = {}
    for record in iter_jsonl(output_path):
        latest[_response_key(record)] = record

    successful: dict[tuple[Any, Any, Any], JsonObject] = {}
    for key, record in latest.items():
        if record.get("status") != "ok":
            continue
        context = f"successful PersonaGym score row {key!r}"
        validate_stored_score_artifact_fingerprint(
            record,
            namespace=PERSONAGYM_SCORE_ARTIFACT_NAMESPACE,
            context=context,
        )
        _validated_score_value(record, context=context)
        successful[key] = record
    return successful


def _validated_score_value(record: Mapping[str, Any], *, context: str) -> float:
    """Return one finite PersonaGym score in the protocol's 1--5 range."""

    score = record.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"{context} has a non-numeric score")
    value = float(score)
    if not math.isfinite(value) or not 1.0 <= value <= 5.0:
        raise ValueError(f"{context} score must be finite and between 1 and 5")
    return value


def _validate_response_record(record: Mapping[str, Any], *, context: str) -> None:
    """Validate that a response score is the mean of two valid evaluator rows."""

    raw_evaluators = record.get("evaluator")
    if (
        not isinstance(raw_evaluators, Sequence)
        or isinstance(raw_evaluators, (str, bytes))
        or len(raw_evaluators) != 2
    ):
        raise ValueError(f"{context} requires exactly two evaluator rows")
    evaluator_scores: list[float] = []
    evaluator_ids: list[str] = []
    for evaluator in raw_evaluators:
        if not isinstance(evaluator, Mapping) or evaluator.get("status") != "ok":
            raise ValueError(f"{context} requires two successful evaluator rows")
        evaluator_id = evaluator.get("id")
        if not isinstance(evaluator_id, str):
            raise ValueError(f"{context} evaluator row is missing its id")
        score = evaluator.get("score")
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
            or int(score) != score
            or not 1 <= int(score) <= 5
        ):
            raise ValueError(f"{context} evaluator score must be an integer from 1 to 5")
        evaluator_ids.append(evaluator_id)
        evaluator_scores.append(float(score))
    if evaluator_ids != ["evaluator1", "evaluator2"]:
        raise ValueError(f"{context} evaluator rows must be evaluator1 then evaluator2")
    expected = sum(evaluator_scores) / 2
    actual = _validated_score_value(record, context=context)
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{context} score does not equal the two-evaluator mean")


def _validate_task_aggregate_record(
    record: Mapping[str, Any],
    *,
    component_scores: Sequence[float],
    component_input_fingerprints: Sequence[tuple[str, str]],
    context: str,
) -> None:
    """Recompute and validate one cached PersonaGym rubric mean."""

    expected = sum(component_scores) / len(component_scores)
    actual = _validated_score_value(record, context=context)
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{context} score does not equal the mean of its response scores")
    details = record.get("details")
    if not isinstance(details, Mapping):
        raise ValueError(f"{context} is missing aggregate details")
    if details.get("response_count") != len(component_scores):
        raise ValueError(f"{context} response_count does not match its response rows")
    expected_fingerprints = dict(component_input_fingerprints)
    if details.get("component_score_input_fingerprints") != expected_fingerprints:
        raise ValueError(
            f"{context} component_score_input_fingerprints do not match its response rows"
        )


def _validate_profile_aggregate_record(
    record: Mapping[str, Any],
    *,
    task_means: Mapping[str, float],
    task_input_fingerprints: Mapping[str, str],
    context: str,
) -> None:
    """Recompute and validate one cached five-rubric PersonaScore row."""

    expected = sum(task_means.values()) / len(TASKS)
    actual = _validated_score_value(record, context=context)
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{context} score does not equal the mean of its task scores")
    details = record.get("details")
    if not isinstance(details, Mapping):
        raise ValueError(f"{context} is missing aggregate details")
    if details.get("task_scores") != dict(task_means):
        raise ValueError(f"{context} task_scores do not match its rubric rows")
    if details.get("component_score_input_fingerprints") != dict(task_input_fingerprints):
        raise ValueError(
            f"{context} component_score_input_fingerprints do not match its rubric rows"
        )


def _attach_score_artifact_fingerprint(record: JsonObject) -> JsonObject:
    """Bind every field of a successful PersonaGym score row before appending it."""

    if record.get("status") == "ok":
        record["score_artifact_fingerprint"] = score_artifact_fingerprint(
            PERSONAGYM_SCORE_ARTIFACT_NAMESPACE,
            record,
        )
    return record


def _required_model(value: Any, role: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"PersonaGym scoring requires a non-empty {role} model ID")
    return value.strip()


def _required_backend(value: Any, role: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"PersonaGym scoring requires a non-empty {role} backend label")
    return value.strip().lower()


def _shared_generation_config(record: Mapping[str, Any]) -> JsonObject:
    """Return per-profile generation settings used to stratify analysis.

    The run-level ``selection`` block controls how many profiles were chosen;
    it does not change any selected profile's prompts or decoding.  Excluding
    it lets a full source run and a smaller question-reuse treatment remain a
    valid paired comparison while the response artifact and generation-input
    fingerprints continue to bind the original selection metadata.
    """

    value = record.get("generation_config")
    if not isinstance(value, Mapping) or not value:
        raise ValueError("PersonaGym interview is missing its shared generation_config")
    forbidden = {
        "conditions",
        "facd",
        "facd_alpha",
        "facd_components",
        "familiarity",
        "disposition",
        "structure",
    }
    present = sorted(forbidden & {str(key).lower() for key in value})
    if present:
        raise ValueError(
            "PersonaGym generation_config must exclude treatment/axis fields: " + ", ".join(present)
        )
    return {key: item for key, item in value.items() if str(key).lower() != "selection"}


def _score_signatures(
    interview: Mapping[str, Any],
    config: PersonaGymScoreConfig,
) -> tuple[JsonObject, JsonObject, JsonObject]:
    """Build stable generation/evaluator signatures and display metadata."""

    raw_models = interview.get("models")
    if not isinstance(raw_models, Mapping):
        raise ValueError("PersonaGym interview is missing its models object")
    raw_backends = interview.get("backends")
    if not isinstance(raw_backends, Mapping):
        raise ValueError("PersonaGym interview is missing its backends object")
    actor_model = _required_model(raw_models.get("actor"), "actor")
    settings_model = _required_model(raw_models.get("settings"), "settings")
    question_model = _required_model(raw_models.get("questions"), "question")
    exemplar_model = _required_model(config.exemplar_model, "exemplar")
    evaluator1_model = _required_model(config.evaluator1_model, "evaluator1")
    evaluator2_model = _required_model(config.evaluator2_model, "evaluator2")
    actor_backend = _required_backend(raw_backends.get("actor"), "actor")
    settings_backend = _required_backend(raw_backends.get("settings"), "settings")
    question_backend = _required_backend(raw_backends.get("questions"), "question")
    exemplar_backend = _required_backend(config.exemplar_backend, "exemplar")
    evaluator1_backend = _required_backend(config.evaluator1_backend, "evaluator1")
    evaluator2_backend = _required_backend(config.evaluator2_backend, "evaluator2")
    generation_config = _shared_generation_config(interview)
    generation_signature: JsonObject = {
        "protocol": "personagym.dynamic.v1",
        "actor_model": actor_model,
        "actor_backend": actor_backend,
        "settings_model": settings_model,
        "settings_backend": settings_backend,
        "question_model": question_model,
        "question_backend": question_backend,
        "generation_config": generation_config,
    }
    evaluator_signature: JsonObject = {
        "protocol": "personagym.two-evaluator-mean.v1",
        "exemplar_model": exemplar_model,
        "exemplar_backend": exemplar_backend,
        "evaluator1_model": evaluator1_model,
        "evaluator1_backend": evaluator1_backend,
        "evaluator2_model": evaluator2_model,
        "evaluator2_backend": evaluator2_backend,
        "temperature": 0.0,
        "max_tokens": config.max_tokens,
        "max_attempts": config.max_attempts,
    }
    model_metadata: JsonObject = {
        "actor": actor_model,
        "settings": settings_model,
        "questions": question_model,
        "exemplar": exemplar_model,
        "evaluator1": evaluator1_model,
        "evaluator2": evaluator2_model,
        "backends": {
            "actor": actor_backend,
            "settings": settings_backend,
            "questions": question_backend,
            "exemplar": exemplar_backend,
            "evaluator1": evaluator1_backend,
            "evaluator2": evaluator2_backend,
        },
    }
    return generation_signature, evaluator_signature, model_metadata


def _validate_score_signatures(
    record: Mapping[str, Any],
    generation_signature: Mapping[str, Any],
    evaluator_signature: Mapping[str, Any],
    *,
    context: str,
) -> None:
    """Prevent score resume across different actor or evaluator models."""

    if record.get("generation_signature") != generation_signature:
        raise ValueError(f"{context} generation_signature does not match the current run")
    if record.get("evaluator_signature") != evaluator_signature:
        raise ValueError(f"{context} evaluator_signature does not match the current scorer")


def _response_score_input_fingerprint(
    interview: Mapping[str, Any],
    task: str,
    item: Mapping[str, Any],
    *,
    conditions: Mapping[str, Any],
    examples: Mapping[str, str] | None,
    config: PersonaGymScoreConfig,
) -> str:
    """Bind the complete persona, task, question, and generated response."""

    question = str(item["question"])
    response = str(item["response"])
    return score_input_fingerprint(
        "personagym.response-evaluation",
        {
            "profile": interview["profile"],
            "conditions": conditions,
            "task": task,
            "rubric": RUBRICS[task],
            "question_id": item["question_id"],
            "question": question,
            "response": response,
            # Preserve both the source-side calibration request and the exact
            # generated examples subsequently supplied to each evaluator.
            "exemplar_messages": exemplar_messages(
                persona=interview["profile"],
                task=task,
                question=question,
            ),
            "calibration_examples": examples,
            "evaluator_messages": (
                evaluator_messages(
                    persona=interview["profile"],
                    task=task,
                    question=question,
                    response=response,
                    examples=examples,
                )
                if examples is not None
                else None
            ),
            "scorer": {
                "exemplar_model": config.exemplar_model,
                "exemplar_backend": config.exemplar_backend,
                "evaluator1_model": config.evaluator1_model,
                "evaluator1_backend": config.evaluator1_backend,
                "evaluator2_model": config.evaluator2_model,
                "evaluator2_backend": config.evaluator2_backend,
                "temperature": 0.0,
                "max_tokens": config.max_tokens,
                "max_attempts": config.max_attempts,
            },
        },
    )


def _preflight_score_cache(
    interviews: Sequence[Mapping[str, Any]],
    existing_records: Mapping[tuple[Any, Any, Any], JsonObject],
    config: PersonaGymScoreConfig,
) -> None:
    """Validate the complete score cache before an evaluator call or append."""

    interviews_by_id: dict[str, Mapping[str, Any]] = {}
    allowed_keys: set[tuple[Any, Any, Any]] = set()
    for interview in interviews:
        sample_id = interview.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError("successful PersonaGym interview requires a non-empty sample_id")
        if sample_id in interviews_by_id:
            raise ValueError(f"duplicate successful PersonaGym interview sample_id: {sample_id!r}")
        interviews_by_id[sample_id] = interview
        raw_tasks = interview.get("tasks")
        if not isinstance(raw_tasks, Mapping):
            raise ValueError(f"PersonaGym interview {sample_id!r} requires a tasks object")
        for task in TASKS:
            allowed_keys.add((sample_id, task, "task_mean"))
            raw_items = raw_tasks.get(task)
            if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
                raise ValueError(
                    f"PersonaGym interview {sample_id!r} requires a sequence for {task!r}"
                )
            for item in raw_items:
                if not isinstance(item, Mapping):
                    raise ValueError(
                        f"PersonaGym interview {sample_id!r}/{task} contains a non-object item"
                    )
                if item.get("status") != "ok":
                    continue
                response_sample_id = f"{sample_id}:{item['question_id']}"
                allowed_keys.add((response_sample_id, _response_metric(task), "response"))
        allowed_keys.add((sample_id, PERSONA_SCORE, "profile_mean"))

    stale_keys = set(existing_records) - allowed_keys
    if stale_keys:
        rendered = ", ".join(sorted(repr(key) for key in stale_keys))
        raise ValueError(
            "PersonaGym scores contain successful rows outside the current successful "
            f"interview selection: {rendered}"
        )

    for sample_id, interview in interviews_by_id.items():
        validate_stored_response_artifact_fingerprint(
            interview,
            namespace=PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE,
            context=f"PersonaGym interview {sample_id!r}",
        )
        profile_pair_fingerprint = personagym_profile_pair_fingerprint(interview, TASKS)
        validate_stored_fingerprint(
            interview,
            profile_pair_fingerprint,
            context=f"PersonaGym interview {sample_id!r}",
        )
        conditions = conditions_with_defaults(interview.get("conditions"), facd="baseline")
        generation_signature, evaluator_signature, _ = _score_signatures(interview, config)
        raw_tasks = interview["tasks"]
        task_pair_fingerprints: dict[str, str] = {}
        task_input_fingerprints: dict[str, str] = {}
        task_means: dict[str, float] = {}

        for task in TASKS:
            task_items = raw_tasks[task]
            task_pair_fingerprints[task] = personagym_task_pair_fingerprint(
                interview,
                task,
                task_items,
            )
            component_keys: list[tuple[Any, Any, Any]] = []
            component_fingerprints: list[tuple[str, str]] = []
            component_scores: list[float] = []
            for item in task_items:
                response_sample_id = f"{sample_id}:{item['question_id']}"
                key = (response_sample_id, _response_metric(task), "response")
                component_keys.append(key)
                if item.get("status") != "ok":
                    continue
                response_pair_fingerprint = personagym_response_pair_fingerprint(
                    interview,
                    task,
                    item,
                )
                validate_stored_fingerprint(
                    item,
                    response_pair_fingerprint,
                    context=f"PersonaGym response {response_sample_id!r}",
                )
                record = existing_records.get(key)
                if record is None:
                    continue
                validate_stored_fingerprint(
                    record,
                    response_pair_fingerprint,
                    context=f"resumed PersonaGym score {response_sample_id!r}",
                )
                details = record.get("details")
                if not isinstance(details, Mapping) or not isinstance(
                    details.get("examples"), Mapping
                ):
                    raise ValueError(
                        f"resumed PersonaGym score {response_sample_id!r} "
                        "is missing its calibration examples"
                    )
                response_input_fingerprint = _response_score_input_fingerprint(
                    interview,
                    task,
                    item,
                    conditions=conditions,
                    examples=details["examples"],
                    config=config,
                )
                validate_stored_score_input_fingerprint(
                    record,
                    response_input_fingerprint,
                    context=f"resumed PersonaGym score {response_sample_id!r}",
                )
                _validate_score_signatures(
                    record,
                    generation_signature,
                    evaluator_signature,
                    context=f"resumed PersonaGym score {response_sample_id!r}",
                )
                _validate_response_record(
                    record,
                    context=f"resumed PersonaGym score {response_sample_id!r}",
                )
                component_fingerprints.append((response_sample_id, response_input_fingerprint))
                component_scores.append(float(record["score"]))

            aggregate_key = (sample_id, task, "task_mean")
            aggregate_record = existing_records.get(aggregate_key)
            if aggregate_record is None:
                continue
            missing_components = [key for key in component_keys if key not in existing_records]
            if missing_components:
                rendered = ", ".join(repr(key) for key in missing_components)
                raise ValueError(
                    f"successful PersonaGym aggregate {sample_id!r}/{task} is missing "
                    f"latest successful component rows: {rendered}"
                )
            task_input_fingerprint = aggregate_score_input_fingerprint(
                "personagym.task-mean",
                component_fingerprints,
                context={
                    "task": task,
                    "component_scores": component_scores,
                },
            )
            task_input_fingerprints[task] = task_input_fingerprint
            task_means[task] = sum(component_scores) / len(component_scores)
            validate_stored_fingerprint(
                aggregate_record,
                task_pair_fingerprints[task],
                context=f"resumed PersonaGym task score {sample_id!r}/{task}",
            )
            validate_stored_score_input_fingerprint(
                aggregate_record,
                task_input_fingerprint,
                context=f"resumed PersonaGym task score {sample_id!r}/{task}",
            )
            _validate_score_signatures(
                aggregate_record,
                generation_signature,
                evaluator_signature,
                context=f"resumed PersonaGym task score {sample_id!r}/{task}",
            )
            _validate_task_aggregate_record(
                aggregate_record,
                component_scores=component_scores,
                component_input_fingerprints=component_fingerprints,
                context=f"resumed PersonaGym task score {sample_id!r}/{task}",
            )

        overall_key = (sample_id, PERSONA_SCORE, "profile_mean")
        overall_record = existing_records.get(overall_key)
        if overall_record is None:
            continue
        required_task_keys = [(sample_id, task, "task_mean") for task in TASKS]
        missing_tasks = [key for key in required_task_keys if key not in existing_records]
        if missing_tasks:
            rendered = ", ".join(repr(key) for key in missing_tasks)
            raise ValueError(
                f"successful PersonaGym aggregate {sample_id!r}/{PERSONA_SCORE} is missing "
                f"latest successful component rows: {rendered}"
            )
        profile_input_fingerprint = aggregate_score_input_fingerprint(
            "personagym.profile-mean",
            [(task, task_input_fingerprints[task]) for task in TASKS],
            context={
                "metric": PERSONA_SCORE,
                "component_scores": task_means,
            },
        )
        validate_stored_fingerprint(
            overall_record,
            profile_pair_fingerprint,
            context=f"resumed PersonaGym score {sample_id!r}/{PERSONA_SCORE}",
        )
        validate_stored_score_input_fingerprint(
            overall_record,
            profile_input_fingerprint,
            context=f"resumed PersonaGym score {sample_id!r}/{PERSONA_SCORE}",
        )
        _validate_score_signatures(
            overall_record,
            generation_signature,
            evaluator_signature,
            context=f"resumed PersonaGym score {sample_id!r}/{PERSONA_SCORE}",
        )
        _validate_profile_aggregate_record(
            overall_record,
            task_means=task_means,
            task_input_fingerprints=task_input_fingerprints,
            context=f"resumed PersonaGym score {sample_id!r}/{PERSONA_SCORE}",
        )


def _score_response(
    *,
    interview: Mapping[str, Any],
    task: str,
    item: Mapping[str, Any],
    exemplar_generator: TextGenerator,
    evaluator1: TextGenerator,
    evaluator2: TextGenerator,
    config: PersonaGymScoreConfig,
) -> JsonObject:
    profile_sample_id = str(interview["sample_id"])
    question_id = str(item["question_id"])
    response_sample_id = f"{profile_sample_id}:{question_id}"
    pair_id = f"{interview['pair_id']}:{question_id}"
    pair_fingerprint = personagym_response_pair_fingerprint(interview, task, item)
    validate_stored_fingerprint(
        item,
        pair_fingerprint,
        context=f"PersonaGym response {response_sample_id!r}",
    )
    conditions = conditions_with_defaults(interview.get("conditions"), facd="baseline")
    common_metadata = {
        "benchmark": "personagym",
        "sample_id": response_sample_id,
        "profile_id": interview.get("profile_id"),
        "task": task,
        "question_id": question_id,
    }
    examples_call = call_json(
        exemplar_generator,
        exemplar_messages(persona=interview["profile"], task=task, question=str(item["question"])),
        _examples_parser,
        model=config.exemplar_model,
        temperature=0.0,
        max_tokens=config.max_tokens,
        metadata={**common_metadata, "stage": "score.exemplars"},
        max_attempts=config.max_attempts,
    )
    errors = error_dicts(examples_call.errors, stage="score.exemplars")
    evaluator_records: list[JsonObject] = []
    if examples_call.ok:
        messages = evaluator_messages(
            persona=interview["profile"],
            task=task,
            question=str(item["question"]),
            response=str(item["response"]),
            examples=examples_call.value,
        )
        for evaluator_id, evaluator, model in (
            ("evaluator1", evaluator1, config.evaluator1_model),
            ("evaluator2", evaluator2, config.evaluator2_model),
        ):
            call = call_json(
                evaluator,
                messages,
                _evaluation_parser,
                model=model,
                temperature=0.0,
                max_tokens=config.max_tokens,
                metadata={
                    **common_metadata,
                    "stage": "score.evaluate",
                    "evaluator_id": evaluator_id,
                },
                max_attempts=config.max_attempts,
            )
            evaluator_errors = error_dicts(call.errors, stage=f"score.{evaluator_id}")
            errors.extend(evaluator_errors)
            evaluator_records.append(
                {
                    "id": evaluator_id,
                    "model": model,
                    "score": call.value["score"] if call.ok else None,
                    "reason": call.value["reason"] if call.ok else "",
                    "errors": evaluator_errors,
                    "status": "ok" if call.ok else "error",
                }
            )
    scores = [record["score"] for record in evaluator_records if record["status"] == "ok"]
    ok = examples_call.ok and len(scores) == 2
    examples = examples_call.value if examples_call.ok else None
    score_input_fingerprint_value = _response_score_input_fingerprint(
        interview,
        task,
        item,
        conditions=conditions,
        examples=examples,
        config=config,
    )
    generation_signature, evaluator_signature, model_metadata = _score_signatures(
        interview,
        config,
    )
    record: JsonObject = {
        "schema_version": 1,
        "benchmark": "personagym",
        "sample_id": response_sample_id,
        "pair_id": pair_id,
        "pair_fingerprint": pair_fingerprint,
        "score_input_fingerprint": score_input_fingerprint_value,
        "generation_signature": generation_signature,
        "evaluator_signature": evaluator_signature,
        "profile_sample_id": profile_sample_id,
        "profile_id": interview.get("profile_id"),
        "question_id": question_id,
        "task": task,
        "metric": _response_metric(task),
        "aggregation": "response",
        "score": sum(scores) / 2 if ok else None,
        "conditions": conditions,
        "evaluator": evaluator_records,
        "model": model_metadata,
        "details": {
            "question": item["question"],
            "response": item["response"],
            "examples": examples,
        },
        "errors": errors,
        "status": "ok" if ok else "error",
    }
    return _attach_score_artifact_fingerprint(record)


def score_personagym(
    interview_path: str | Path,
    output_path: str | Path,
    *,
    exemplar_generator: TextGenerator,
    evaluator1: TextGenerator,
    evaluator2: TextGenerator,
    config: PersonaGymScoreConfig | None = None,
) -> PersonaGymScoreSummary:
    """Score every response with independent evaluators and average their scores."""

    config = config or PersonaGymScoreConfig()
    interviews = _latest_successful_interviews(interview_path)
    existing_records = _latest_successful_score_records(output_path)
    _preflight_score_cache(interviews, existing_records, config)
    completed = set(existing_records)
    existing_scores = {key: float(record["score"]) for key, record in existing_records.items()}
    written = skipped = failed = 0

    for interview in interviews:
        profile_pair_fingerprint = personagym_profile_pair_fingerprint(interview, TASKS)
        validate_stored_fingerprint(
            interview,
            profile_pair_fingerprint,
            context=f"PersonaGym interview {interview.get('sample_id')!r}",
        )
        conditions = conditions_with_defaults(interview.get("conditions"), facd="baseline")
        generation_signature, evaluator_signature, model_metadata = _score_signatures(
            interview,
            config,
        )
        task_scores: dict[str, list[float]] = defaultdict(list)
        task_pair_fingerprints: dict[str, str] = {}
        task_score_input_components: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for task in TASKS:
            task_items = (interview.get("tasks") or {}).get(task, [])
            task_pair_fingerprints[task] = personagym_task_pair_fingerprint(
                interview,
                task,
                task_items,
            )
            for item in task_items:
                if item.get("status") != "ok":
                    continue
                response_sample_id = f"{interview['sample_id']}:{item['question_id']}"
                response_pair_fingerprint = personagym_response_pair_fingerprint(
                    interview,
                    task,
                    item,
                )
                validate_stored_fingerprint(
                    item,
                    response_pair_fingerprint,
                    context=f"PersonaGym response {response_sample_id!r}",
                )
                key = (response_sample_id, _response_metric(task), "response")
                if key in completed:
                    validate_stored_fingerprint(
                        existing_records[key],
                        response_pair_fingerprint,
                        context=f"resumed PersonaGym score {response_sample_id!r}",
                    )
                    details = existing_records[key].get("details")
                    if not isinstance(details, Mapping) or not isinstance(
                        details.get("examples"), Mapping
                    ):
                        raise ValueError(
                            f"resumed PersonaGym score {response_sample_id!r} "
                            "is missing its calibration examples"
                        )
                    response_score_input_fingerprint = _response_score_input_fingerprint(
                        interview,
                        task,
                        item,
                        conditions=conditions,
                        examples=details["examples"],
                        config=config,
                    )
                    validate_stored_score_input_fingerprint(
                        existing_records[key],
                        response_score_input_fingerprint,
                        context=f"resumed PersonaGym score {response_sample_id!r}",
                    )
                    _validate_score_signatures(
                        existing_records[key],
                        generation_signature,
                        evaluator_signature,
                        context=f"resumed PersonaGym score {response_sample_id!r}",
                    )
                    task_score_input_components[task].append(
                        (response_sample_id, response_score_input_fingerprint)
                    )
                    task_scores[task].append(existing_scores[key])
                    skipped += 1
                    continue
                record = _score_response(
                    interview=interview,
                    task=task,
                    item=item,
                    exemplar_generator=exemplar_generator,
                    evaluator1=evaluator1,
                    evaluator2=evaluator2,
                    config=config,
                )
                append_jsonl(output_path, record)
                task_score_input_components[task].append(
                    (response_sample_id, str(record["score_input_fingerprint"]))
                )
                if record["status"] == "ok":
                    task_scores[task].append(float(record["score"]))
                    written += 1
                else:
                    failed += 1

        # Aggregates can be completed after a resumed response-level run.
        expected = sum(len((interview.get("tasks") or {}).get(task, [])) for task in TASKS)
        available = sum(len(values) for values in task_scores.values())
        if available != expected or not all(task_scores.get(task) for task in TASKS):
            continue
        task_means = {task: sum(values) / len(values) for task, values in task_scores.items()}
        task_score_input_fingerprints = {
            task: aggregate_score_input_fingerprint(
                "personagym.task-mean",
                task_score_input_components[task],
                context={
                    "task": task,
                    "component_scores": task_scores[task],
                },
            )
            for task in TASKS
        }
        profile_score_input_fingerprint = aggregate_score_input_fingerprint(
            "personagym.profile-mean",
            [(task, task_score_input_fingerprints[task]) for task in TASKS],
            context={
                "metric": PERSONA_SCORE,
                "component_scores": task_means,
            },
        )
        for task, score in task_means.items():
            aggregate_key = (interview["sample_id"], task, "task_mean")
            if aggregate_key in completed:
                validate_stored_fingerprint(
                    existing_records[aggregate_key],
                    task_pair_fingerprints[task],
                    context=(f"resumed PersonaGym task score {interview['sample_id']!r}/{task}"),
                )
                validate_stored_score_input_fingerprint(
                    existing_records[aggregate_key],
                    task_score_input_fingerprints[task],
                    context=(f"resumed PersonaGym task score {interview['sample_id']!r}/{task}"),
                )
                _validate_score_signatures(
                    existing_records[aggregate_key],
                    generation_signature,
                    evaluator_signature,
                    context=f"resumed PersonaGym task score {interview['sample_id']!r}/{task}",
                )
                skipped += 1
                continue
            task_record: JsonObject = {
                "schema_version": 1,
                "benchmark": "personagym",
                "sample_id": interview["sample_id"],
                "pair_id": interview["pair_id"],
                "pair_fingerprint": task_pair_fingerprints[task],
                "score_input_fingerprint": task_score_input_fingerprints[task],
                "generation_signature": generation_signature,
                "evaluator_signature": evaluator_signature,
                "profile_id": interview.get("profile_id"),
                "metric": task,
                "aggregation": "task_mean",
                "score": score,
                "conditions": conditions,
                "evaluator": {"id": "two_evaluator_mean"},
                "model": model_metadata,
                "details": {
                    "response_count": len(task_scores[task]),
                    "component_score_input_fingerprints": dict(task_score_input_components[task]),
                },
                "errors": [],
                "status": "ok",
            }
            append_jsonl(
                output_path,
                _attach_score_artifact_fingerprint(task_record),
            )
            written += 1
        overall_key = (interview["sample_id"], PERSONA_SCORE, "profile_mean")
        if overall_key in completed:
            validate_stored_fingerprint(
                existing_records[overall_key],
                profile_pair_fingerprint,
                context=f"resumed PersonaGym score {interview['sample_id']!r}/{PERSONA_SCORE}",
            )
            validate_stored_score_input_fingerprint(
                existing_records[overall_key],
                profile_score_input_fingerprint,
                context=f"resumed PersonaGym score {interview['sample_id']!r}/{PERSONA_SCORE}",
            )
            _validate_score_signatures(
                existing_records[overall_key],
                generation_signature,
                evaluator_signature,
                context=f"resumed PersonaGym score {interview['sample_id']!r}/{PERSONA_SCORE}",
            )
            skipped += 1
            continue
        profile_record: JsonObject = {
            "schema_version": 1,
            "benchmark": "personagym",
            "sample_id": interview["sample_id"],
            "pair_id": interview["pair_id"],
            "pair_fingerprint": profile_pair_fingerprint,
            "score_input_fingerprint": profile_score_input_fingerprint,
            "generation_signature": generation_signature,
            "evaluator_signature": evaluator_signature,
            "profile_id": interview.get("profile_id"),
            "metric": PERSONA_SCORE,
            "aggregation": "profile_mean",
            "score": sum(task_means.values()) / len(TASKS),
            "conditions": conditions,
            "evaluator": {"id": "two_evaluator_mean"},
            "model": model_metadata,
            "details": {
                "task_scores": task_means,
                "component_score_input_fingerprints": task_score_input_fingerprints,
            },
            "errors": [],
            "status": "ok",
        }
        append_jsonl(
            output_path,
            _attach_score_artifact_fingerprint(profile_record),
        )
        written += 1

    return PersonaGymScoreSummary(written, skipped, failed)
