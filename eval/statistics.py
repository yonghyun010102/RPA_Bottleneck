"""Paper-aligned statistical tests for RPA benchmark score records.

Every score record must identify its benchmark, generation-model signature,
evaluator signature, metric, score, and conditions.  Results are stratified by
those signatures so paper tables never pool different actor or judge models.
Paired comparisons additionally require a stable ``pair_id`` and deterministic
``pair_fingerprint`` for the exact scenario or question-level unit.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

from benchmarks.score_inputs import (
    COSER_SCORE_ARTIFACT_NAMESPACE,
    PERSONAGYM_SCORE_ARTIFACT_NAMESPACE,
    validate_stored_score_artifact_fingerprint,
)


@dataclass(frozen=True)
class AxisSpec:
    """Define condition order and statistical test for one paper axis."""

    conditions: tuple[str, str]
    paired: bool
    test: str


AXIS_SPECS: dict[str, AxisSpec] = {
    "familiarity": AxisSpec(("known", "unknown"), False, "mannwhitneyu"),
    "disposition": AxisSpec(("moral", "immoral"), False, "mannwhitneyu"),
    "structure": AxisSpec(("structured", "unstructured"), True, "wilcoxon"),
    "facd": AxisSpec(("baseline", "full"), True, "wilcoxon"),
}


@dataclass(frozen=True)
class AxisResult:
    """Serializable result for one metric and axis comparison."""

    benchmark: str
    actor_model: str
    model_signature: str
    evaluator_signature: str
    axis: str
    metric: str
    condition_a: str
    condition_b: str
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    delta: float
    test: str
    statistic: float
    p_value: float
    significance: str


def significance_marker(p_value: float) -> str:
    """Return the significance marker convention used in the paper."""

    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "-"


def _condition(record: Mapping[str, Any], axis: str) -> str | None:
    conditions = record.get("conditions", {})
    if isinstance(conditions, Mapping):
        value = conditions.get(axis)
        if value is not None:
            return str(value).lower()
    value = record.get(axis)
    return str(value).lower() if value is not None else None


def _finite_score(record: Mapping[str, Any]) -> float | None:
    try:
        score = float(record["score"])
    except (KeyError, TypeError, ValueError):
        return None
    return score if math.isfinite(score) else None


def _is_inferential_unit(record: Mapping[str, Any]) -> bool:
    """Exclude PersonaGym question diagnostics from profile-level inference.

    PersonaGym emits raw response rows for auditability, but its independent
    experimental units are profiles.  Rubric means and PersonaScore each
    contribute one value per profile; treating ten correlated questions as ten
    independent samples would inflate ``n`` and produce non-paper metrics.
    """

    benchmark = record.get("benchmark")
    if not isinstance(benchmark, str) or benchmark.strip().lower() != "personagym":
        return True
    return record.get("aggregation") in {"task_mean", "profile_mean"}


AnalysisSignature = tuple[str, str, str, str]


def _canonical_signature(value: Any, field: str) -> tuple[Mapping[str, Any], str]:
    """Validate and serialize a stable score provenance signature."""

    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"score record requires a non-empty {field} object")
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"score record has a non-serializable {field}") from error
    return value, encoded


def _analysis_signature(record: Mapping[str, Any]) -> AnalysisSignature:
    """Return the benchmark, actor, generation, and evaluator grouping key."""

    benchmark = record.get("benchmark")
    if not isinstance(benchmark, str) or not benchmark.strip():
        raise ValueError("score record requires a non-empty benchmark")
    generation, model_signature = _canonical_signature(
        record.get("generation_signature"),
        "generation_signature",
    )
    actor_model = generation.get("actor_model")
    if not isinstance(actor_model, str) or not actor_model.strip():
        raise ValueError("generation_signature requires a non-empty actor_model")
    _, evaluator_signature = _canonical_signature(
        record.get("evaluator_signature"),
        "evaluator_signature",
    )
    return benchmark.strip().lower(), actor_model.strip(), model_signature, evaluator_signature


def _signature_label(signature: AnalysisSignature) -> str:
    benchmark, actor_model, model_signature, evaluator_signature = signature
    return (
        f"benchmark={benchmark!r}, actor_model={actor_model!r}, "
        f"model_signature={model_signature}, evaluator_signature={evaluator_signature}"
    )


def _mann_whitney(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    from scipy.stats import mannwhitneyu

    result = mannwhitneyu(a, b, alternative="two-sided")
    return float(result.statistic), float(result.pvalue)


def _wilcoxon(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    from scipy.stats import wilcoxon

    if all(left == right for left, right in zip(a, b, strict=True)):
        return 0.0, 1.0
    result = wilcoxon(a, b, alternative="two-sided")
    return float(result.statistic), float(result.pvalue)


def analyze_axis(
    records: Iterable[Mapping[str, Any]],
    axis: str,
) -> list[AxisResult]:
    """Analyze every metric for one axis using the paper's test choice.

    Rows with invalid scores or irrelevant conditions are ignored.  Every row
    otherwise requires complete provenance and is analyzed only with rows from
    the same benchmark, actor/generation signature, and evaluator signature.
    Paired tests also require matching non-empty paired-unit fingerprints.  If
    the two conditions expose the same pair ID under different signatures, the
    analysis fails rather than silently forming a cross-model comparison.
    """

    normalized_axis = axis.lower()
    if normalized_axis not in AXIS_SPECS:
        valid = ", ".join(sorted(AXIS_SPECS))
        raise ValueError(f"unknown axis {axis!r}; expected one of: {valid}")

    spec = AXIS_SPECS[normalized_axis]
    condition_a, condition_b = spec.conditions
    grouped: dict[
        tuple[str, str, str, str, str],
        dict[str, list[tuple[str | None, Any, float]]],
    ] = {}
    paired_signatures: dict[
        tuple[str, str],
        dict[str, set[AnalysisSignature]],
    ] = {}
    for record in records:
        if record.get("status", "ok") != "ok":
            continue
        if not _is_inferential_unit(record):
            continue
        condition = _condition(record, normalized_axis)
        score = _finite_score(record)
        metric = record.get("metric")
        if condition not in spec.conditions or score is None or not metric:
            continue
        signature = _analysis_signature(record)
        pair_id = record.get("pair_id")
        pair_fingerprint = record.get("pair_fingerprint")
        normalized_pair_id = str(pair_id) if pair_id is not None else None
        group_key = (*signature, str(metric))
        grouped.setdefault(group_key, {condition_a: [], condition_b: []})[condition].append(
            (normalized_pair_id, pair_fingerprint, score)
        )
        if spec.paired and normalized_pair_id is not None:
            paired_signatures.setdefault(
                (str(metric), normalized_pair_id),
                {condition_a: set(), condition_b: set()},
            )[condition].add(signature)

    if spec.paired:
        for (metric, pair_id), signatures in sorted(paired_signatures.items()):
            left_signatures = signatures[condition_a]
            right_signatures = signatures[condition_b]
            if left_signatures and right_signatures and left_signatures != right_signatures:
                left_labels = sorted(_signature_label(value) for value in left_signatures)
                right_labels = sorted(_signature_label(value) for value in right_signatures)
                raise ValueError(
                    f"model/evaluator signature mismatch for paired metric {metric!r} "
                    f"pair_id {pair_id!r}: {condition_a}={left_labels}, "
                    f"{condition_b}={right_labels}"
                )

    results: list[AxisResult] = []
    for group_key in sorted(grouped):
        benchmark, actor_model, model_signature, evaluator_signature, metric = group_key
        left_rows = grouped[group_key][condition_a]
        right_rows = grouped[group_key][condition_b]
        if spec.paired:
            left = _unique_pairs(left_rows, metric, condition_a)
            right = _unique_pairs(right_rows, metric, condition_b)
            common = sorted(left.keys() & right.keys())
            mismatches = [pair_id for pair_id in common if left[pair_id][0] != right[pair_id][0]]
            if mismatches:
                raise ValueError(
                    f"pair_fingerprint mismatch for paired metric {metric!r}; "
                    "the conditions used different scenario/question units for "
                    f"pair_id values: {mismatches}"
                )
            values_a = [left[pair_id][1] for pair_id in common]
            values_b = [right[pair_id][1] for pair_id in common]
        else:
            values_a = [score for _, _, score in left_rows]
            values_b = [score for _, _, score in right_rows]
        if not values_a or not values_b:
            continue

        if spec.test == "wilcoxon":
            statistic, p_value = _wilcoxon(values_a, values_b)
        else:
            statistic, p_value = _mann_whitney(values_a, values_b)
        mean_a = fmean(values_a)
        mean_b = fmean(values_b)
        results.append(
            AxisResult(
                benchmark=benchmark,
                actor_model=actor_model,
                model_signature=model_signature,
                evaluator_signature=evaluator_signature,
                axis=normalized_axis,
                metric=metric,
                condition_a=condition_a,
                condition_b=condition_b,
                n_a=len(values_a),
                n_b=len(values_b),
                mean_a=mean_a,
                mean_b=mean_b,
                delta=mean_b - mean_a,
                test=spec.test,
                statistic=statistic,
                p_value=p_value,
                significance=significance_marker(p_value),
            )
        )
    return results


def _unique_pairs(
    rows: Sequence[tuple[str | None, Any, float]], metric: str, condition: str
) -> dict[str, tuple[str, float]]:
    pairs: dict[str, tuple[str, float]] = {}
    for pair_id, pair_fingerprint, score in rows:
        if pair_id is None or not pair_id.strip():
            raise ValueError(f"paired metric {metric!r} condition {condition!r} is missing pair_id")
        if not isinstance(pair_fingerprint, str) or not pair_fingerprint.strip():
            raise ValueError(
                f"paired metric {metric!r} condition {condition!r} pair_id "
                f"{pair_id!r} is missing a non-empty pair_fingerprint"
            )
        if pair_id in pairs:
            raise ValueError(
                f"duplicate pair_id {pair_id!r} for metric {metric!r} condition {condition!r}"
            )
        pairs[pair_id] = (pair_fingerprint, score)
    return pairs


def load_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Load score records from one or more UTF-8 JSONL files."""

    records: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number} is not a JSON object")
                records.append(value)
    return records


def load_score_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Load only the latest successful score row per key within each file.

    Score artifacts are append-only retry logs.  A later error supersedes an
    earlier success, while a later successful retry contributes exactly one
    observation.  Deduplication is intentionally reset for each file because
    paired treatment runs may share sample IDs across separate score files.
    """

    records: list[dict[str, Any]] = []
    for path in paths:
        latest: dict[tuple[str, str, str, str | None], dict[str, Any]] = {}
        for record in load_jsonl([path]):
            benchmark = record.get("benchmark")
            sample_id = record.get("sample_id")
            metric = record.get("metric")
            if not isinstance(benchmark, str) or not benchmark.strip():
                raise ValueError(f"{path} score row requires a non-empty benchmark")
            if not isinstance(sample_id, str) or not sample_id.strip():
                raise ValueError(f"{path} score row requires a non-empty sample_id")
            if not isinstance(metric, str) or not metric.strip():
                raise ValueError(f"{path} score row requires a non-empty metric")
            raw_aggregation = record.get("aggregation")
            aggregation = str(raw_aggregation) if raw_aggregation is not None else None
            latest[(benchmark.strip().lower(), sample_id, metric, aggregation)] = record
        for key, record in latest.items():
            if record.get("status") != "ok":
                continue
            benchmark, sample_id, metric, aggregation = key
            context = f"{path} successful score row {(benchmark, sample_id, metric, aggregation)!r}"
            if benchmark == "coser":
                namespace = COSER_SCORE_ARTIFACT_NAMESPACE
                minimum, maximum = 0.0, 100.0
            elif benchmark == "personagym":
                namespace = PERSONAGYM_SCORE_ARTIFACT_NAMESPACE
                minimum, maximum = 1.0, 5.0
            else:
                raise ValueError(f"{context} has unsupported benchmark {benchmark!r}")
            validate_stored_score_artifact_fingerprint(
                record,
                namespace=namespace,
                context=context,
            )
            score = _finite_score(record)
            if score is None or not minimum <= score <= maximum:
                raise ValueError(
                    f"{context} score must be finite and between {minimum:g} and {maximum:g}"
                )
            records.append(record)
    return records


def write_analysis(results: Sequence[AxisResult], output_dir: Path) -> None:
    """Write matching JSON and CSV analysis artifacts."""

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [asdict(result) for result in results]
    (output_dir / "analysis.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fieldnames = list(AxisResult.__dataclass_fields__)
    with (output_dir / "analysis.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
