from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.score_inputs import (
    COSER_SCORE_ARTIFACT_NAMESPACE,
    PERSONAGYM_SCORE_ARTIFACT_NAMESPACE,
    score_artifact_fingerprint,
)
from eval.statistics import analyze_axis, load_score_jsonl, significance_marker


def _signed(
    record: dict[str, object],
    *,
    actor_model: str = "actor-a",
    actor_backend: str = "gpu",
    evaluator_model: str = "judge-a",
    benchmark: str = "coser",
    generation_config: dict[str, object] | None = None,
) -> dict[str, object]:
    """Attach the scientific provenance required by normalized score rows."""

    payload = dict(record)
    if benchmark == "personagym":
        payload.setdefault("aggregation", "profile_mean")
    return {
        "benchmark": benchmark,
        "generation_signature": {
            "protocol": f"{benchmark}.generation.v1",
            "actor_model": actor_model,
            "actor_backend": actor_backend,
            "generation_config": generation_config or {"max_turns": 18},
        },
        "evaluator_signature": {
            "protocol": f"{benchmark}.evaluation.v1",
            "evaluator_model": evaluator_model,
        },
        **payload,
    }


def _artifact_signed(record: dict[str, object]) -> dict[str, object]:
    """Attach the benchmark-specific full-row fingerprint required at eval I/O."""

    payload = dict(record)
    namespace = (
        PERSONAGYM_SCORE_ARTIFACT_NAMESPACE
        if payload.get("benchmark") == "personagym"
        else COSER_SCORE_ARTIFACT_NAMESPACE
    )
    payload["score_artifact_fingerprint"] = score_artifact_fingerprint(namespace, payload)
    return payload


def test_independent_axis_uses_expected_condition_order() -> None:
    records = [
        _signed({"metric": "score", "score": 4.0, "conditions": {"familiarity": "known"}}),
        _signed({"metric": "score", "score": 5.0, "conditions": {"familiarity": "known"}}),
        _signed({"metric": "score", "score": 2.0, "conditions": {"familiarity": "unknown"}}),
        _signed({"metric": "score", "score": 3.0, "conditions": {"familiarity": "unknown"}}),
    ]

    result = analyze_axis(records, "familiarity")[0]

    assert result.condition_a == "known"
    assert result.condition_b == "unknown"
    assert result.delta == pytest.approx(-2.0)
    assert result.test == "mannwhitneyu"


def test_paired_axis_matches_by_pair_id_instead_of_row_order() -> None:
    records = [
        _signed(
            {
                "pair_id": "b",
                "pair_fingerprint": "fingerprint-b",
                "metric": "score",
                "score": 2,
                "conditions": {"facd": "baseline"},
            }
        ),
        _signed(
            {
                "pair_id": "a",
                "pair_fingerprint": "fingerprint-a",
                "metric": "score",
                "score": 1,
                "conditions": {"facd": "baseline"},
            }
        ),
        _signed(
            {
                "pair_id": "a",
                "pair_fingerprint": "fingerprint-a",
                "metric": "score",
                "score": 3,
                "conditions": {"facd": "full"},
            }
        ),
        _signed(
            {
                "pair_id": "b",
                "pair_fingerprint": "fingerprint-b",
                "metric": "score",
                "score": 4,
                "conditions": {"facd": "full"},
            }
        ),
    ]

    result = analyze_axis(records, "facd")[0]

    assert result.n_a == result.n_b == 2
    assert result.delta == pytest.approx(2.0)
    assert result.test == "wilcoxon"


def test_paired_axis_rejects_duplicate_pair_ids() -> None:
    records = [
        _signed(
            {
                "pair_id": "a",
                "pair_fingerprint": "same",
                "metric": "score",
                "score": 1,
                "conditions": {"structure": "structured"},
            }
        ),
        _signed(
            {
                "pair_id": "a",
                "pair_fingerprint": "same",
                "metric": "score",
                "score": 2,
                "conditions": {"structure": "structured"},
            }
        ),
        _signed(
            {
                "pair_id": "a",
                "pair_fingerprint": "same",
                "metric": "score",
                "score": 3,
                "conditions": {"structure": "unstructured"},
            }
        ),
    ]

    with pytest.raises(ValueError, match="duplicate pair_id"):
        analyze_axis(records, "structure")


def test_paired_axis_rejects_missing_fingerprint() -> None:
    records = [
        _signed(
            {
                "pair_id": "a",
                "metric": "score",
                "score": 1,
                "conditions": {"facd": "baseline"},
            }
        ),
        _signed(
            {
                "pair_id": "a",
                "pair_fingerprint": "unit-a",
                "metric": "score",
                "score": 2,
                "conditions": {"facd": "full"},
            }
        ),
    ]

    with pytest.raises(ValueError, match="missing a non-empty pair_fingerprint"):
        analyze_axis(records, "facd")


def test_paired_axis_rejects_different_stimulus_fingerprints() -> None:
    records = [
        _signed(
            {
                "pair_id": "a",
                "pair_fingerprint": "scenario-one",
                "metric": "score",
                "score": 1,
                "conditions": {"structure": "structured"},
            }
        ),
        _signed(
            {
                "pair_id": "a",
                "pair_fingerprint": "scenario-two",
                "metric": "score",
                "score": 2,
                "conditions": {"structure": "unstructured"},
            }
        ),
    ]

    with pytest.raises(ValueError, match="pair_fingerprint mismatch"):
        analyze_axis(records, "structure")


def test_independent_axis_stratifies_actor_models() -> None:
    records = [
        _signed(
            {"metric": "score", "score": 5, "conditions": {"familiarity": "known"}},
            actor_model="actor-a",
        ),
        _signed(
            {"metric": "score", "score": 1, "conditions": {"familiarity": "unknown"}},
            actor_model="actor-a",
        ),
        _signed(
            {"metric": "score", "score": 3, "conditions": {"familiarity": "known"}},
            actor_model="actor-b",
        ),
        _signed(
            {"metric": "score", "score": 2, "conditions": {"familiarity": "unknown"}},
            actor_model="actor-b",
        ),
    ]

    results = analyze_axis(records, "familiarity")

    assert [result.actor_model for result in results] == ["actor-a", "actor-b"]
    assert [result.delta for result in results] == pytest.approx([-4.0, -1.0])
    assert all(result.benchmark == "coser" for result in results)


def test_independent_axis_stratifies_same_model_across_backends() -> None:
    records = []
    for backend, known, unknown in (("gpu", 5, 1), ("openrouter", 4, 2)):
        records.extend(
            [
                _signed(
                    {"metric": "score", "score": known, "conditions": {"familiarity": "known"}},
                    actor_model="same/model-id",
                    actor_backend=backend,
                ),
                _signed(
                    {
                        "metric": "score",
                        "score": unknown,
                        "conditions": {"familiarity": "unknown"},
                    },
                    actor_model="same/model-id",
                    actor_backend=backend,
                ),
            ]
        )

    results = analyze_axis(records, "familiarity")

    assert len(results) == 2
    assert {result.delta for result in results} == {-4.0, -2.0}
    assert {"gpu", "openrouter"} == {
        "openrouter" if '"actor_backend":"openrouter"' in result.model_signature else "gpu"
        for result in results
    }


def test_independent_axis_stratifies_shared_generation_config() -> None:
    records = []
    for max_turns, known, unknown in ((12, 5, 1), (18, 4, 2)):
        records.extend(
            [
                _signed(
                    {"metric": "score", "score": known, "conditions": {"familiarity": "known"}},
                    generation_config={"max_turns": max_turns, "temperature": 0.0},
                ),
                _signed(
                    {
                        "metric": "score",
                        "score": unknown,
                        "conditions": {"familiarity": "unknown"},
                    },
                    generation_config={"max_turns": max_turns, "temperature": 0.0},
                ),
            ]
        )

    results = analyze_axis(records, "familiarity")

    assert len(results) == 2
    assert {result.delta for result in results} == {-4.0, -2.0}
    assert all("max_turns" in result.model_signature for result in results)


def test_personagym_statistics_stratify_settings_limit() -> None:
    records = []
    for settings_limit, known, unknown in ((3, 5, 1), (5, 4, 2)):
        records.extend(
            [
                _signed(
                    {
                        "metric": "PersonaScore",
                        "score": known,
                        "conditions": {"familiarity": "known"},
                    },
                    benchmark="personagym",
                    generation_config={
                        "settings_limit": settings_limit,
                        "questions_per_task": 10,
                    },
                ),
                _signed(
                    {
                        "metric": "PersonaScore",
                        "score": unknown,
                        "conditions": {"familiarity": "unknown"},
                    },
                    benchmark="personagym",
                    generation_config={
                        "settings_limit": settings_limit,
                        "questions_per_task": 10,
                    },
                ),
            ]
        )

    results = analyze_axis(records, "familiarity")

    assert len(results) == 2
    assert {result.delta for result in results} == {-4.0, -2.0}
    assert all("settings_limit" in result.model_signature for result in results)


def test_personagym_statistics_exclude_question_level_pseudoreplication() -> None:
    """Ten diagnostics per profile never become ten independent observations."""

    records = []
    for condition, profile_prefix, task_scores in (
        ("known", "known", (4.0, 5.0)),
        ("unknown", "unknown", (2.0, 3.0)),
    ):
        for profile_index, task_score in enumerate(task_scores, 1):
            for question_index in range(10):
                records.append(
                    _signed(
                        {
                            "sample_id": f"{profile_prefix}-{profile_index}-q{question_index}",
                            "metric": "Consistency::response",
                            "aggregation": "response",
                            "score": task_score,
                            "conditions": {"familiarity": condition},
                        },
                        benchmark="personagym",
                    )
                )
            records.append(
                _signed(
                    {
                        "sample_id": f"{profile_prefix}-{profile_index}",
                        "metric": "Consistency",
                        "aggregation": "task_mean",
                        "score": task_score,
                        "conditions": {"familiarity": condition},
                    },
                    benchmark="personagym",
                )
            )

    results = analyze_axis(records, "familiarity")

    assert [result.metric for result in results] == ["Consistency"]
    assert results[0].n_a == results[0].n_b == 2


def test_score_loader_uses_latest_rows_per_file_and_preserves_paired_runs(
    tmp_path: Path,
) -> None:
    """Append retries collapse locally without collapsing separate treatments."""

    baseline = _artifact_signed(
        _signed(
            {
                "sample_id": "shared-sample",
                "pair_id": "shared-pair",
                "pair_fingerprint": "shared-fingerprint",
                "metric": "score",
                "score": 1.0,
                "conditions": {"facd": "baseline"},
                "status": "ok",
            }
        )
    )
    failed = {**baseline, "score": None, "status": "error"}

    stale_path = tmp_path / "success-then-error.jsonl"
    stale_path.write_text(
        "".join(json.dumps(row) + "\n" for row in (baseline, failed)),
        encoding="utf-8",
    )
    assert load_score_jsonl([stale_path]) == []
    assert analyze_axis([baseline, failed], "facd") == []

    retry_path = tmp_path / "error-then-success.jsonl"
    retry_path.write_text(
        "".join(json.dumps(row) + "\n" for row in (failed, baseline)),
        encoding="utf-8",
    )
    assert load_score_jsonl([retry_path]) == [baseline]

    baseline_path = tmp_path / "baseline.jsonl"
    baseline_path.write_text(json.dumps(baseline) + "\n", encoding="utf-8")
    full = _artifact_signed(
        {
            **baseline,
            "score": 3.0,
            "conditions": {"facd": "full"},
        }
    )
    full_path = tmp_path / "full.jsonl"
    full_path.write_text(json.dumps(full) + "\n", encoding="utf-8")
    paired = load_score_jsonl([baseline_path, full_path])

    assert len(paired) == 2
    result = analyze_axis(paired, "facd")[0]
    assert result.n_a == result.n_b == 1
    assert result.delta == pytest.approx(2.0)


def test_score_loader_rejects_tampered_latest_success(tmp_path: Path) -> None:
    """Standalone eval must not trust an edited successful score artifact."""

    record = _artifact_signed(
        _signed(
            {
                "sample_id": "sample-a",
                "metric": "score",
                "score": 50.0,
                "conditions": {"familiarity": "known"},
                "status": "ok",
            }
        )
    )
    record["score"] = 51.0
    path = tmp_path / "tampered.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="score_artifact_fingerprint"):
        load_score_jsonl([path])


@pytest.mark.parametrize(
    ("benchmark", "score"),
    (("coser", -1.0), ("personagym", 6.0)),
)
def test_score_loader_enforces_benchmark_score_range(
    tmp_path: Path,
    benchmark: str,
    score: float,
) -> None:
    """A valid digest cannot make an out-of-protocol score eligible for eval."""

    record = _artifact_signed(
        _signed(
            {
                "sample_id": f"{benchmark}-sample",
                "metric": "score",
                "score": score,
                "conditions": {"familiarity": "known"},
                "status": "ok",
            },
            benchmark=benchmark,
        )
    )
    path = tmp_path / f"{benchmark}.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="score must be finite and between"):
        load_score_jsonl([path])


def test_independent_axis_stratifies_evaluator_signatures() -> None:
    records = []
    for evaluator, known, unknown in (("judge-a", 5, 1), ("judge-b", 4, 2)):
        records.extend(
            [
                _signed(
                    {"metric": "score", "score": known, "conditions": {"disposition": "moral"}},
                    evaluator_model=evaluator,
                ),
                _signed(
                    {
                        "metric": "score",
                        "score": unknown,
                        "conditions": {"disposition": "immoral"},
                    },
                    evaluator_model=evaluator,
                ),
            ]
        )

    results = analyze_axis(records, "disposition")

    assert len(results) == 2
    assert {result.delta for result in results} == {-4.0, -2.0}
    assert all("evaluator_model" in result.evaluator_signature for result in results)


def test_independent_axis_stratifies_benchmarks() -> None:
    records = []
    for benchmark, known, unknown in (("coser", 90, 70), ("personagym", 5, 4)):
        records.extend(
            [
                _signed(
                    {"metric": "score", "score": known, "conditions": {"familiarity": "known"}},
                    benchmark=benchmark,
                ),
                _signed(
                    {
                        "metric": "score",
                        "score": unknown,
                        "conditions": {"familiarity": "unknown"},
                    },
                    benchmark=benchmark,
                ),
            ]
        )

    results = analyze_axis(records, "familiarity")

    assert [(result.benchmark, result.delta) for result in results] == [
        ("coser", -20.0),
        ("personagym", -1.0),
    ]


def test_paired_axis_rejects_cross_model_signature_pair() -> None:
    records = [
        _signed(
            {
                "pair_id": "same-unit",
                "pair_fingerprint": "same-fingerprint",
                "metric": "score",
                "score": 1,
                "conditions": {"facd": "baseline"},
            },
            actor_model="actor-a",
        ),
        _signed(
            {
                "pair_id": "same-unit",
                "pair_fingerprint": "same-fingerprint",
                "metric": "score",
                "score": 2,
                "conditions": {"facd": "full"},
            },
            actor_model="actor-b",
        ),
    ]

    with pytest.raises(ValueError, match="model/evaluator signature mismatch"):
        analyze_axis(records, "facd")


def test_paired_axis_emits_one_result_per_complete_actor_signature() -> None:
    records = []
    for actor_model, baseline, full in (("actor-a", 1, 3), ("actor-b", 4, 5)):
        records.extend(
            [
                _signed(
                    {
                        "pair_id": "same-unit",
                        "pair_fingerprint": "same-fingerprint",
                        "metric": "score",
                        "score": baseline,
                        "conditions": {"facd": "baseline"},
                    },
                    actor_model=actor_model,
                ),
                _signed(
                    {
                        "pair_id": "same-unit",
                        "pair_fingerprint": "same-fingerprint",
                        "metric": "score",
                        "score": full,
                        "conditions": {"facd": "full"},
                    },
                    actor_model=actor_model,
                ),
            ]
        )

    results = analyze_axis(records, "facd")

    assert [result.actor_model for result in results] == ["actor-a", "actor-b"]
    assert [result.delta for result in results] == pytest.approx([2.0, 1.0])


@pytest.mark.parametrize(
    ("p_value", "expected"),
    [(0.2, "-"), (0.049, "*"), (0.009, "**"), (0.0009, "***")],
)
def test_significance_markers(p_value: float, expected: str) -> None:
    assert significance_marker(p_value) == expected
