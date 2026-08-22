"""Penalty-based CoSER scoring with eval-ready JSONL records."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.generation_inputs import (
    COSER_RESPONSE_ARTIFACT_NAMESPACE,
    validate_stored_response_artifact_fingerprint,
)
from benchmarks.pairing import coser_pair_fingerprint, validate_stored_fingerprint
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
    COSER_SCORE_ARTIFACT_NAMESPACE,
    aggregate_score_input_fingerprint,
    score_artifact_fingerprint,
    score_input_fingerprint,
    validate_stored_score_artifact_fingerprint,
    validate_stored_score_input_fingerprint,
)

from .prompts import DIMENSION_CRITERIA, critic_messages
from .trajectory import remove_inner_thoughts, validate_trajectory_record

METRICS = tuple(DIMENSION_CRITERIA)
OVERALL_METRIC = "CoSERScore"


@dataclass(frozen=True)
class CoSERScoreConfig:
    """Penalty-critic retry, length correction, and severity settings."""

    judge_model: str | None = None
    judge_backend: str | None = None
    max_tokens: int = 1_024
    max_attempts: int = 5
    length_credit_per_actor_turn: float = 0.3
    severity_scale: float = 5.0

    def __post_init__(self) -> None:
        if not 1 <= self.max_attempts <= 5:
            raise ValueError("max_attempts must be between 1 and 5")


@dataclass(frozen=True)
class CoSERScoreSummary:
    """Counts from one resumable CoSER scoring pass."""

    written: int
    skipped: int
    failed: int


def _critique_parser(metric: str) -> Callable[[Any], JsonObject]:
    def parse(value: Any) -> JsonObject:
        if not isinstance(value, Mapping):
            raise ValueError("critic output must be a JSON object")
        payload: Any = value.get(metric, value)
        if not isinstance(payload, Mapping):
            raise ValueError(f"critic output for {metric} must be an object")
        flaws = payload.get("flaws")
        if not isinstance(flaws, list):
            raise ValueError("critic output needs a flaws list")
        normalized: list[JsonObject] = []
        for flaw in flaws:
            if not isinstance(flaw, Mapping):
                raise ValueError("every flaw must be an object")
            severity = flaw.get("severity")
            if isinstance(severity, bool) or not isinstance(severity, (int, float)):
                raise ValueError("flaw severity must be numeric")
            if int(severity) != severity or not 1 <= int(severity) <= 5:
                raise ValueError("flaw severity must be an integer from 1 to 5")
            normalized.append(
                {
                    "instance": str(flaw.get("instance", "")),
                    "type": str(flaw.get("type", "unspecified")),
                    "severity": int(severity),
                }
            )
        return {"metric": metric, "flaws": normalized}

    return parse


def _score(
    flaws: list[Mapping[str, Any]], actor_turns: int, config: CoSERScoreConfig
) -> tuple[float, int]:
    severity = sum(int(flaw["severity"]) for flaw in flaws)
    adjusted_penalty = severity - config.length_credit_per_actor_turn * actor_turns
    value = 100.0 - adjusted_penalty * config.severity_scale
    return max(0.0, min(100.0, value)), severity


def _transcript(turns: list[Any]) -> str:
    """Render duplicate display names with their stable session speaker IDs."""

    rendered: list[str] = []
    for turn in turns:
        speaker = str(turn["speaker"])
        speaker_id = turn.get("speaker_id")
        label = (
            f"{speaker} [{speaker_id}]"
            if isinstance(speaker_id, str) and speaker_id.strip()
            else speaker
        )
        # Match the historical judge view: inline private thoughts are stored
        # in the full trajectory but never exposed to the evaluator.
        rendered.append(f"{label}: {remove_inner_thoughts(str(turn['content']))}")
    return "\n\n".join(rendered)


def _record_key(record: Mapping[str, Any]) -> tuple[Any, Any]:
    return record.get("sample_id"), record.get("metric")


def _latest_successful_simulations(simulation_path: str | Path) -> list[JsonObject]:
    """Select each sample's latest row, then retain only successful simulations."""

    latest: dict[str, JsonObject] = {}
    for simulation in iter_jsonl(simulation_path):
        sample_id = simulation.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError("CoSER simulation row requires a non-empty sample_id")
        latest[sample_id] = simulation
    return [simulation for simulation in latest.values() if simulation.get("status") == "ok"]


def _latest_successful_score_records(
    output_path: str | Path,
) -> dict[tuple[Any, Any], JsonObject]:
    """Return latest successful score rows while leaving failures retryable."""

    latest: dict[tuple[Any, Any], JsonObject] = {}
    for record in iter_jsonl(output_path):
        latest[_record_key(record)] = record

    successful: dict[tuple[Any, Any], JsonObject] = {}
    for key, record in latest.items():
        if record.get("status") != "ok":
            continue
        context = f"successful CoSER score row {key!r}"
        validate_stored_score_artifact_fingerprint(
            record,
            namespace=COSER_SCORE_ARTIFACT_NAMESPACE,
            context=context,
        )
        _validated_score_value(record, context=context)
        successful[key] = record
    return successful


def _validated_score_value(record: Mapping[str, Any], *, context: str) -> float:
    """Return one finite CoSER score in the protocol's 0--100 range."""

    score = record.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"{context} has a non-numeric score")
    value = float(score)
    if not math.isfinite(value) or not 0.0 <= value <= 100.0:
        raise ValueError(f"{context} score must be finite and between 0 and 100")
    return value


def _validate_overall_record(
    record: Mapping[str, Any],
    *,
    metric_scores: Mapping[str, float],
    metric_input_fingerprints: Mapping[str, str],
    context: str,
) -> None:
    """Recompute and validate a cached mean-of-three aggregate row."""

    expected_score = sum(metric_scores.values()) / len(METRICS)
    actual_score = _validated_score_value(record, context=context)
    if not math.isclose(actual_score, expected_score, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{context} score does not equal the mean of its metric scores")
    details = record.get("details")
    if not isinstance(details, Mapping):
        raise ValueError(f"{context} is missing aggregate details")
    if details.get("component_scores") != dict(metric_scores):
        raise ValueError(f"{context} component_scores do not match its metric rows")
    if details.get("component_score_input_fingerprints") != dict(metric_input_fingerprints):
        raise ValueError(
            f"{context} component_score_input_fingerprints do not match its metric rows"
        )


def _attach_score_artifact_fingerprint(record: JsonObject) -> JsonObject:
    """Bind every field of a successful CoSER score row before appending it."""

    if record.get("status") == "ok":
        record["score_artifact_fingerprint"] = score_artifact_fingerprint(
            COSER_SCORE_ARTIFACT_NAMESPACE,
            record,
        )
    return record


def _preflight_score_cache(
    simulations: Sequence[Mapping[str, Any]],
    existing_records: Mapping[tuple[Any, Any], JsonObject],
    config: CoSERScoreConfig,
) -> None:
    """Validate the complete score cache before a judge call or file append."""

    simulations_by_id: dict[str, Mapping[str, Any]] = {}
    allowed_keys: set[tuple[Any, Any]] = set()
    for simulation in simulations:
        sample_id = str(simulation["sample_id"])
        if sample_id in simulations_by_id:
            raise ValueError(f"duplicate successful CoSER simulation sample_id: {sample_id!r}")
        simulations_by_id[sample_id] = simulation
        allowed_keys.update((sample_id, metric) for metric in (*METRICS, OVERALL_METRIC))

    stale_keys = set(existing_records) - allowed_keys
    if stale_keys:
        rendered = ", ".join(sorted(repr(key) for key in stale_keys))
        raise ValueError(
            "CoSER scores contain successful rows outside the current successful "
            f"simulation selection: {rendered}"
        )

    for sample_id, simulation in simulations_by_id.items():
        validate_stored_response_artifact_fingerprint(
            simulation,
            namespace=COSER_RESPONSE_ARTIFACT_NAMESPACE,
            context=f"CoSER simulation {sample_id!r}",
        )
        if simulation.get("schema_version") == 2:
            validate_trajectory_record(simulation)
        pair_fingerprint = coser_pair_fingerprint(simulation)
        validate_stored_fingerprint(
            simulation,
            pair_fingerprint,
            context=f"CoSER simulation {sample_id!r}",
        )
        turns = simulation.get("turns") or []
        transcript = _transcript(turns)
        conditions = conditions_with_defaults(
            simulation.get("conditions"),
            facd=(simulation.get("conditions") or {}).get("facd", "baseline"),
        )
        generation_signature, evaluator_signature, _ = _score_signatures(simulation, config)
        metric_input_fingerprints = {
            metric: _metric_score_input_fingerprint(
                simulation,
                metric,
                turns=turns,
                transcript=transcript,
                conditions=conditions,
                config=config,
            )
            for metric in METRICS
        }

        for metric in METRICS:
            key = (sample_id, metric)
            record = existing_records.get(key)
            if record is None:
                continue
            validate_stored_fingerprint(
                record,
                pair_fingerprint,
                context=f"resumed CoSER score {sample_id!r}/{metric}",
            )
            validate_stored_score_input_fingerprint(
                record,
                metric_input_fingerprints[metric],
                context=f"resumed CoSER score {sample_id!r}/{metric}",
            )
            _validate_score_signatures(
                record,
                generation_signature,
                evaluator_signature,
                context=f"resumed CoSER score {sample_id!r}/{metric}",
            )

        overall_key = (sample_id, OVERALL_METRIC)
        overall_record = existing_records.get(overall_key)
        if overall_record is None:
            continue
        missing_metrics = [
            metric for metric in METRICS if (sample_id, metric) not in existing_records
        ]
        if missing_metrics:
            raise ValueError(
                f"successful CoSER aggregate {sample_id!r}/{OVERALL_METRIC} is missing "
                "latest successful component rows: " + ", ".join(missing_metrics)
            )
        metric_scores = {
            metric: float(existing_records[(sample_id, metric)]["score"]) for metric in METRICS
        }
        overall_input_fingerprint = aggregate_score_input_fingerprint(
            "coser.mean-of-three-dimensions",
            [(metric, metric_input_fingerprints[metric]) for metric in METRICS],
            context={
                "metric": OVERALL_METRIC,
                "component_scores": metric_scores,
            },
        )
        validate_stored_fingerprint(
            overall_record,
            pair_fingerprint,
            context=f"resumed CoSER score {sample_id!r}/{OVERALL_METRIC}",
        )
        validate_stored_score_input_fingerprint(
            overall_record,
            overall_input_fingerprint,
            context=f"resumed CoSER score {sample_id!r}/{OVERALL_METRIC}",
        )
        _validate_score_signatures(
            overall_record,
            generation_signature,
            evaluator_signature,
            context=f"resumed CoSER score {sample_id!r}/{OVERALL_METRIC}",
        )
        _validate_overall_record(
            overall_record,
            metric_scores=metric_scores,
            metric_input_fingerprints=metric_input_fingerprints,
            context=f"resumed CoSER score {sample_id!r}/{OVERALL_METRIC}",
        )


def _required_model(value: Any, role: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"CoSER scoring requires a non-empty {role} model ID")
    return value.strip()


def _required_backend(value: Any, role: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"CoSER scoring requires a non-empty {role} backend label")
    return value.strip().lower()


def _shared_generation_config(record: Mapping[str, Any]) -> JsonObject:
    """Return treatment-free generation settings used to stratify analysis."""

    value = record.get("generation_config")
    if not isinstance(value, Mapping) or not value:
        raise ValueError("CoSER simulation is missing its shared generation_config")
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
            "CoSER generation_config must exclude treatment/axis fields: " + ", ".join(present)
        )
    return dict(value)


def _score_signatures(
    simulation: Mapping[str, Any],
    config: CoSERScoreConfig,
) -> tuple[JsonObject, JsonObject, JsonObject]:
    """Build stable generation/evaluator signatures and display metadata."""

    raw_models = simulation.get("models")
    if not isinstance(raw_models, Mapping):
        raise ValueError("CoSER simulation is missing its models object")
    raw_backends = simulation.get("backends")
    if not isinstance(raw_backends, Mapping):
        raise ValueError("CoSER simulation is missing its backends object")
    actor_model = _required_model(raw_models.get("actor"), "actor")
    nsp_model = _required_model(raw_models.get("nsp"), "NSP")
    environment_model = _required_model(raw_models.get("environment"), "environment")
    judge_model = _required_model(config.judge_model, "judge")
    actor_backend = _required_backend(raw_backends.get("actor"), "actor")
    nsp_backend = _required_backend(raw_backends.get("nsp"), "NSP")
    environment_backend = _required_backend(raw_backends.get("environment"), "environment")
    judge_backend = _required_backend(config.judge_backend, "judge")
    generation_config = _shared_generation_config(simulation)
    generation_signature: JsonObject = {
        "protocol": "coser.gca.v1",
        "actor_model": actor_model,
        "actor_backend": actor_backend,
        "nsp_model": nsp_model,
        "nsp_backend": nsp_backend,
        "environment_model": environment_model,
        "environment_backend": environment_backend,
        "generation_config": generation_config,
    }
    evaluator_signature: JsonObject = {
        "protocol": "coser.penalty-critic.v1",
        "judge_model": judge_model,
        "judge_backend": judge_backend,
        "temperature": 0.0,
        "max_tokens": config.max_tokens,
        "max_attempts": config.max_attempts,
        "length_credit_per_actor_turn": config.length_credit_per_actor_turn,
        "severity_scale": config.severity_scale,
    }
    model_metadata: JsonObject = {
        "actor": actor_model,
        "nsp": nsp_model,
        "environment": environment_model,
        "judge": judge_model,
        "backends": {
            "actor": actor_backend,
            "nsp": nsp_backend,
            "environment": environment_backend,
            "judge": judge_backend,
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
    """Prevent score resume across different generation or judge models."""

    if record.get("generation_signature") != generation_signature:
        raise ValueError(f"{context} generation_signature does not match the current run")
    if record.get("evaluator_signature") != evaluator_signature:
        raise ValueError(f"{context} evaluator_signature does not match the current scorer")


def _metric_score_input_fingerprint(
    simulation: Mapping[str, Any],
    metric: str,
    *,
    turns: list[Any],
    transcript: str,
    conditions: Mapping[str, Any],
    config: CoSERScoreConfig,
) -> str:
    """Bind every source value used by the metric prompt or score formula."""

    return score_input_fingerprint(
        "coser.penalty-critic",
        {
            "metric": metric,
            "criteria": DIMENSION_CRITERIA[metric],
            "group_id": simulation["group_id"],
            "scenario": simulation["scenario"],
            # Actor records contain the complete profile and per-profile axis
            # conditions.  Stable IDs alone are not sufficient for score reuse.
            "actors": simulation["actors"],
            # Preserve the exact turn records as well as the rendered text.  The
            # turn kind controls the length correction while speaker/content
            # determine the critic transcript.
            "turns": turns,
            "transcript": transcript,
            "conditions": conditions,
            "judge_messages": critic_messages(
                metric=metric,
                group_id=str(simulation["group_id"]),
                scenario=str(simulation["scenario"]),
                actors=simulation["actors"],
                transcript=transcript,
            ),
            "score_formula": {
                "length_credit_per_actor_turn": config.length_credit_per_actor_turn,
                "severity_scale": config.severity_scale,
            },
            "scorer": {
                "judge_model": config.judge_model,
                "judge_backend": config.judge_backend,
                "temperature": 0.0,
                "max_tokens": config.max_tokens,
                "max_attempts": config.max_attempts,
            },
        },
    )


def score_coser(
    simulation_path: str | Path,
    output_path: str | Path,
    *,
    judge: TextGenerator,
    config: CoSERScoreConfig | None = None,
) -> CoSERScoreSummary:
    """Score successful simulations and emit one row per metric plus an average."""

    config = config or CoSERScoreConfig()
    simulations = _latest_successful_simulations(simulation_path)
    existing_records = _latest_successful_score_records(output_path)
    _preflight_score_cache(simulations, existing_records, config)
    completed = set(existing_records)
    existing_scores = {key: float(record["score"]) for key, record in existing_records.items()}
    written = skipped = failed = 0

    for simulation in simulations:
        sample_id = str(simulation["sample_id"])
        pair_id = str(simulation["pair_id"])
        pair_fingerprint = coser_pair_fingerprint(simulation)
        validate_stored_fingerprint(
            simulation,
            pair_fingerprint,
            context=f"CoSER simulation {sample_id!r}",
        )
        turns = simulation.get("turns") or []
        transcript = _transcript(turns)
        actor_turns = sum(turn.get("kind") == "actor" for turn in turns)
        conditions = conditions_with_defaults(
            simulation.get("conditions"),
            facd=(simulation.get("conditions") or {}).get("facd", "baseline"),
        )
        generation_signature, evaluator_signature, model_metadata = _score_signatures(
            simulation,
            config,
        )
        metric_scores: dict[str, float] = {}
        metric_input_fingerprints = {
            metric: _metric_score_input_fingerprint(
                simulation,
                metric,
                turns=turns,
                transcript=transcript,
                conditions=conditions,
                config=config,
            )
            for metric in METRICS
        }

        for metric in METRICS:
            key = (sample_id, metric)
            score_input_fingerprint_value = metric_input_fingerprints[metric]
            if key in completed:
                validate_stored_fingerprint(
                    existing_records[key],
                    pair_fingerprint,
                    context=f"resumed CoSER score {sample_id!r}/{metric}",
                )
                validate_stored_score_input_fingerprint(
                    existing_records[key],
                    score_input_fingerprint_value,
                    context=f"resumed CoSER score {sample_id!r}/{metric}",
                )
                _validate_score_signatures(
                    existing_records[key],
                    generation_signature,
                    evaluator_signature,
                    context=f"resumed CoSER score {sample_id!r}/{metric}",
                )
                metric_scores[metric] = existing_scores[key]
                skipped += 1
                continue
            call = call_json(
                judge,
                critic_messages(
                    metric=metric,
                    group_id=str(simulation["group_id"]),
                    scenario=str(simulation["scenario"]),
                    actors=simulation["actors"],
                    transcript=transcript,
                ),
                _critique_parser(metric),
                model=config.judge_model,
                temperature=0.0,
                max_tokens=config.max_tokens,
                metadata={
                    "benchmark": "coser",
                    "stage": "score.penalty_critic",
                    "sample_id": sample_id,
                    "metric": metric,
                },
                max_attempts=config.max_attempts,
            )
            errors = error_dicts(call.errors, stage="score.penalty_critic")
            if call.ok:
                flaws = call.value["flaws"]
                score, severity = _score(flaws, actor_turns, config)
                metric_scores[metric] = score
                status = "ok"
                details: JsonObject = {
                    "flaws": flaws,
                    "severity_total": severity,
                    "actor_turns": actor_turns,
                    "length_credit": config.length_credit_per_actor_turn,
                }
                written += 1
            else:
                score = None
                status = "error"
                details = {"flaws": [], "actor_turns": actor_turns}
                failed += 1
            record: JsonObject = {
                "schema_version": 1,
                "benchmark": "coser",
                "sample_id": sample_id,
                "pair_id": pair_id,
                "pair_fingerprint": pair_fingerprint,
                "score_input_fingerprint": score_input_fingerprint_value,
                "generation_signature": generation_signature,
                "evaluator_signature": evaluator_signature,
                "metric": metric,
                "score": score,
                "conditions": conditions,
                "evaluator": {
                    "id": "penalty_critic",
                    "method": "severity_deduction_with_length_correction",
                },
                "model": model_metadata,
                "details": details,
                "errors": errors,
                "status": status,
            }
            append_jsonl(output_path, _attach_score_artifact_fingerprint(record))

        overall_input_fingerprint = aggregate_score_input_fingerprint(
            "coser.mean-of-three-dimensions",
            [(metric, metric_input_fingerprints[metric]) for metric in METRICS],
            context={
                "metric": OVERALL_METRIC,
                "component_scores": metric_scores,
            },
        )
        overall_key = (sample_id, OVERALL_METRIC)
        if overall_key in completed:
            validate_stored_fingerprint(
                existing_records[overall_key],
                pair_fingerprint,
                context=f"resumed CoSER score {sample_id!r}/{OVERALL_METRIC}",
            )
            validate_stored_score_input_fingerprint(
                existing_records[overall_key],
                overall_input_fingerprint,
                context=f"resumed CoSER score {sample_id!r}/{OVERALL_METRIC}",
            )
            _validate_score_signatures(
                existing_records[overall_key],
                generation_signature,
                evaluator_signature,
                context=f"resumed CoSER score {sample_id!r}/{OVERALL_METRIC}",
            )
            skipped += 1
        elif len(metric_scores) == len(METRICS):
            overall = sum(metric_scores.values()) / len(metric_scores)
            overall_record: JsonObject = {
                "schema_version": 1,
                "benchmark": "coser",
                "sample_id": sample_id,
                "pair_id": pair_id,
                "pair_fingerprint": pair_fingerprint,
                "score_input_fingerprint": overall_input_fingerprint,
                "generation_signature": generation_signature,
                "evaluator_signature": evaluator_signature,
                "metric": OVERALL_METRIC,
                "score": overall,
                "conditions": conditions,
                "evaluator": {
                    "id": "penalty_critic",
                    "method": "mean_of_three_dimensions",
                },
                "model": model_metadata,
                "details": {
                    "component_scores": metric_scores,
                    "component_score_input_fingerprints": metric_input_fingerprints,
                },
                "errors": [],
                "status": "ok",
            }
            append_jsonl(
                output_path,
                _attach_score_artifact_fingerprint(overall_record),
            )
            written += 1

    return CoSERScoreSummary(written, skipped, failed)
