"""Build paper-style CoSER scenario seeds from canonical profiles."""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from benchmarks.generation_inputs import (
    generation_input_fingerprint,
    semantic_json_value,
    validate_stored_generation_input_fingerprint,
)
from benchmarks.manifest import (
    CanonicalGroup,
    CanonicalProfile,
    load_groups,
    load_profiles,
    profile_name,
)
from benchmarks.pairing import coser_pair_fingerprint, validate_stored_fingerprint
from benchmarks.protocols import (
    JsonObject,
    TextGenerator,
    append_jsonl,
    call_text,
    conditions_with_defaults,
    error_dicts,
    iter_jsonl,
    slug,
)

from .prompts import SCENARIO_STYLES, scenario_messages

PROVIDER_SEED_POLICY = "sha256-seed-sample-attempt-31bit-v1"
_SENTENCE_END = re.compile(r"[.!?](?:[\"'”’]+)?(?=\s|$)")


@dataclass(frozen=True)
class PrepareConfig:
    """Configuration for deterministic CoSER preparation."""

    mode: str = "corrected"
    seed: int = 42
    expected_groups: int | None = 68
    group_limit: int | None = None
    scenarios_per_group: int = 3
    actors_per_group: int = 3
    model: str | None = None
    backend: str | None = None
    temperature: float = 0.7
    max_tokens: int = 4_096
    max_attempts: int = 5

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if self.mode not in {"corrected", "legacy"}:
            raise ValueError("mode must be 'corrected' or 'legacy'")
        if self.actors_per_group != 3:
            raise ValueError("CoSER requires exactly three actors per session")
        if self.group_limit is not None and self.group_limit < 1:
            raise ValueError("group_limit must be positive when supplied")
        if not 1 <= self.scenarios_per_group <= 3:
            raise ValueError("scenarios_per_group must be between 1 and 3")
        if not 1 <= self.max_attempts <= 5:
            raise ValueError("max_attempts must be between 1 and 5")


@dataclass(frozen=True)
class PrepareSummary:
    """Counts from one resumable CoSER scenario preparation pass."""

    groups: int
    written: int
    skipped: int
    failed: int


@dataclass(frozen=True)
class _ScenarioPlan:
    """Fully resolved generation boundary for one scenario slot."""

    scenario_index: int
    requested_type: str
    scenario_type: str
    sample_id: str
    pair_id: str
    messages: list[dict[str, str]]
    provider_seeds: tuple[int, ...]
    generation_input_fingerprint: str


@dataclass(frozen=True)
class _GroupPlan:
    """Resolved group inputs validated before any output is appended."""

    group: CanonicalGroup
    actors: list[JsonObject]
    conditions: JsonObject
    summary: str
    scenarios: list[_ScenarioPlan]


def _stable_rng(seed: int, group_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{group_id}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def derive_provider_seed(seed: int, sample_id: str, attempt: int = 1) -> int:
    """Derive a stable non-negative 31-bit seed for one sample attempt."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError("sample_id must be a non-empty string")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        raise ValueError("attempt must be a positive integer")
    digest = hashlib.sha256(f"{seed}\0{sample_id}\0{attempt}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31)


def _normalize_scenario_text(text: str) -> str:
    """Normalize only case and whitespace for within-group duplicate checks."""

    return " ".join(text.split()).casefold()


def _validated_scenario_text(text: str) -> str:
    """Enforce the paper prompt's complete three-to-six-sentence contract."""

    candidate = text.strip()
    if not candidate:
        raise ValueError("Generated CoSER scenario is empty")
    if not re.search(r"[.!?](?:[\"'”’]+)?$", candidate):
        raise ValueError("Generated CoSER scenario appears truncated")
    sentence_count = len(_SENTENCE_END.findall(candidate))
    if not 3 <= sentence_count <= 6:
        raise ValueError("Generated CoSER scenario must contain 3 to 6 complete sentences")
    return candidate


def _completed_scenarios(output_path: str | Path) -> dict[str, JsonObject]:
    """Return valid scenarios from the latest successful output records."""

    latest: dict[str, JsonObject] = {}
    for line_number, record in enumerate(iter_jsonl(output_path), 1):
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"Prepared output line {line_number} has no sample_id")
        latest[sample_id] = record

    completed: dict[str, JsonObject] = {}
    for sample_id, record in latest.items():
        if record.get("status") != "ok":
            continue
        scenario = record.get("scenario")
        if not isinstance(scenario, str) or not scenario.strip():
            raise ValueError(f"Successful prepared sample {sample_id!r} has no valid scenario text")
        fingerprint = coser_pair_fingerprint(record)
        validate_stored_fingerprint(
            record,
            fingerprint,
            context=f"successful prepared CoSER sample {sample_id!r}",
        )
        _validated_scenario_text(scenario)
        completed[sample_id] = record
    return completed


def _resolve_members(
    group: CanonicalGroup,
    profiles: Mapping[str, CanonicalProfile],
) -> list[CanonicalProfile]:
    resolved: list[CanonicalProfile] = []
    missing: list[str] = []
    for member in group.profile_ids:
        if member not in profiles:
            missing.append(member)
        else:
            resolved.append(profiles[member])
    if missing:
        raise ValueError(f"Group {group.group_id!r} references unknown profiles: {missing}")
    return resolved


def _negative_relationships(profile: Mapping[str, Any]) -> Sequence[Any]:
    relationships = profile.get("Interpersonal Relationships")
    if not isinstance(relationships, Mapping):
        return ()
    relationships = relationships.get("Relationships")
    if not isinstance(relationships, Mapping):
        return ()
    negative = relationships.get("Negative Relationships")
    return negative if isinstance(negative, list) else ()


def _has_internal_negative_relationship(actors: Sequence[JsonObject]) -> bool:
    lowered_names = {actor["name"].lower() for actor in actors}
    for actor in actors:
        own_name = actor["name"].lower()
        other_names = lowered_names - {own_name}
        for relationship in _negative_relationships(actor["profile"]):
            text = str(relationship).lower()
            if any(name in text for name in other_names):
                return True
    return False


def _legacy_summary(actors: Sequence[JsonObject], rng: random.Random) -> str:
    worldviews: list[str] = []
    for actor in actors:
        motivations = actor["profile"].get("Motivations")
        if isinstance(motivations, Mapping):
            worldview = motivations.get("Worldview")
            if isinstance(worldview, str) and worldview.strip():
                worldviews.append(worldview.strip())
    if worldviews:
        return rng.choice(worldviews)
    return "This scene involves " + ", ".join(actor["name"] for actor in actors) + "."


def _aggregate_axis(actors: Sequence[JsonObject], axis: str, default: str = "unknown") -> Any:
    values = {
        actor.get("conditions", {}).get(axis)
        for actor in actors
        if actor.get("conditions", {}).get(axis) is not None
    }
    if not values:
        return default
    if len(values) == 1:
        return values.pop()
    return "mixed"


def _is_immoral(value: Any) -> bool:
    return str(value).strip().lower() in {
        "immoral",
        "negative",
        "im",
        "0",
        "1",
        "false",
    }


def _sample_conditions(group: CanonicalGroup, actors: Sequence[JsonObject]) -> JsonObject:
    conditions = dict(group.conditions)
    # Profile manifests are authoritative for manipulated axes.  The group
    # mapping describes stable membership and may retain the source condition.
    conditions["familiarity"] = _aggregate_axis(
        actors, "familiarity", str(conditions.get("familiarity", "unknown"))
    )
    conditions["structure"] = _aggregate_axis(
        actors, "structure", str(conditions.get("structure", "unknown"))
    )
    profile_dispositions = [actor.get("conditions", {}).get("disposition") for actor in actors]
    immoral_count = sum(_is_immoral(value) for value in profile_dispositions)
    known_dispositions = [value for value in profile_dispositions if value is not None]
    conditions["disposition"] = (
        "immoral"
        if immoral_count >= 2
        else "moral"
        if known_dispositions
        else str(conditions.get("disposition", "unknown"))
    )
    conditions["immoral_count"] = immoral_count
    return conditions_with_defaults(conditions, facd="baseline")


def _condition_tag(conditions: Mapping[str, Any]) -> str:
    return slug(
        "-".join(
            f"{axis}-{conditions.get(axis, 'unknown')}"
            for axis in ("familiarity", "disposition", "structure")
        )
    )


def prepare_coser(
    profile_manifest: str | Path,
    group_mapping: str | Path,
    output_path: str | Path,
    generator: TextGenerator,
    *,
    config: PrepareConfig | None = None,
    profile_root: str | Path | None = None,
) -> PrepareSummary:
    """Generate three scenario records per canonical CoSER group.

    ``corrected`` mode always preserves the normal/somber/conflict triplet.
    ``legacy`` mode reproduces the old preprocessing behavior that changed all
    three requested types to conflict when the selected group had an internal
    negative relationship.
    """

    config = config or PrepareConfig()
    profiles = load_profiles(profile_manifest, profile_root=profile_root)
    groups = load_groups(group_mapping)
    if config.expected_groups is not None and len(groups) != config.expected_groups:
        raise ValueError(f"Expected {config.expected_groups} CoSER groups, found {len(groups)}")
    if config.mode == "corrected":
        corrected_slots = [profile_id for group in groups for profile_id in group.profile_ids]
        if len(corrected_slots) != len(set(corrected_slots)):
            raise ValueError("Corrected CoSER groups must use every profile slot at most once")

    selected_groups = groups[: config.group_limit] if config.group_limit else groups
    base_types = tuple(SCENARIO_STYLES)[: config.scenarios_per_group]
    selected_group_ids = [group.group_id for group in selected_groups]
    group_plans: list[_GroupPlan] = []

    for group in selected_groups:
        candidates = _resolve_members(group, profiles)
        if len(candidates) != config.actors_per_group:
            raise ValueError(
                f"Group {group.group_id!r} has {len(candidates)} profile slots; "
                "CoSER needs exactly 3"
            )
        rng = _stable_rng(config.seed, group.group_id)
        # Preserve canonical group-position order exactly.
        actors: list[JsonObject] = [
            {
                "profile_id": profile.profile_id,
                "base_profile_id": profile.base_profile_id,
                "name": profile_name(profile),
                "profile": profile.profile,
                "conditions": profile.conditions,
            }
            for profile in candidates
        ]
        conditions = _sample_conditions(group, actors)
        condition_tag = _condition_tag(conditions)
        legacy_conflict = _has_internal_negative_relationship(actors)
        summary = (
            _legacy_summary(actors, rng)
            if config.mode == "legacy"
            else group.summary.strip()
            or "A role-playing scene involving "
            + ", ".join(actor["name"] for actor in actors)
            + "."
        )
        scenario_plans: list[_ScenarioPlan] = []
        for scenario_index, requested_type in enumerate(base_types):
            scenario_type = (
                "conflict" if config.mode == "legacy" and legacy_conflict else requested_type
            )
            sample_id = f"coser:{slug(group.group_id)}:{condition_tag}:{scenario_index + 1}"
            pair_id = f"coser:{slug(group.base_group_id)}:{scenario_index + 1}"
            provider_seeds = tuple(
                derive_provider_seed(config.seed, sample_id, attempt)
                for attempt in range(1, config.max_attempts + 1)
            )
            messages = scenario_messages(
                group_id=group.group_id,
                actors=actors,
                scenario_type=scenario_type,
                mode=config.mode,
                scenario_index=scenario_index,
                scenario_count=config.scenarios_per_group,
            )
            prepare_fingerprint = generation_input_fingerprint(
                "coser.prepare.scenario",
                {
                    "selection": {
                        "group_ids": selected_group_ids,
                        "scenario_types": list(base_types),
                    },
                    "sample": {
                        "sample_id": sample_id,
                        "pair_id": pair_id,
                        "group_id": group.group_id,
                        "base_group_id": group.base_group_id,
                        "scenario_index": scenario_index,
                        "requested_scenario_type": requested_type,
                        "scenario_type": scenario_type,
                        "provider_seed_policy": PROVIDER_SEED_POLICY,
                        "provider_seed_schedule": list(provider_seeds),
                        "actors": semantic_json_value(actors, context="prepare.actors"),
                        "conditions": semantic_json_value(
                            conditions,
                            context="prepare.conditions",
                        ),
                        "plot_summary": summary,
                    },
                    "messages": messages,
                    "config": semantic_json_value(asdict(config), context="PrepareConfig"),
                },
            )
            scenario_plans.append(
                _ScenarioPlan(
                    scenario_index=scenario_index,
                    requested_type=requested_type,
                    scenario_type=scenario_type,
                    sample_id=sample_id,
                    pair_id=pair_id,
                    messages=messages,
                    provider_seeds=provider_seeds,
                    generation_input_fingerprint=prepare_fingerprint,
                )
            )
        group_plans.append(
            _GroupPlan(
                group=group,
                actors=actors,
                conditions=conditions,
                summary=summary,
                scenarios=scenario_plans,
            )
        )

    completed_scenarios = _completed_scenarios(output_path)
    expected_sample_ids = {
        scenario.sample_id for group_plan in group_plans for scenario in group_plan.scenarios
    }
    stale_completed = sorted(set(completed_scenarios) - expected_sample_ids)
    if stale_completed:
        raise ValueError(
            "CoSER prepare resume selection collision: successful output rows are "
            f"absent from the current group/scenario selection: {stale_completed}"
        )

    # Validate all successful cache entries before any missing scenario can be
    # generated or appended.  Resume rejection is therefore atomic.
    skipped = 0
    for group_plan in group_plans:
        for scenario_plan in group_plan.scenarios:
            existing_record = completed_scenarios.get(scenario_plan.sample_id)
            if existing_record is not None:
                validate_stored_generation_input_fingerprint(
                    existing_record,
                    scenario_plan.generation_input_fingerprint,
                    context=(f"successful prepared CoSER sample {scenario_plan.sample_id!r}"),
                )
                expected_schedule = list(scenario_plan.provider_seeds)
                if (
                    existing_record.get("provider_seed_policy") != PROVIDER_SEED_POLICY
                    or existing_record.get("provider_seed_schedule") != expected_schedule
                ):
                    raise ValueError(
                        "Stored provider seed provenance does not match the current "
                        f"schedule for successful prepared CoSER sample {scenario_plan.sample_id!r}"
                    )
                attempt = existing_record.get("provider_seed_attempt")
                if (
                    isinstance(attempt, bool)
                    or not isinstance(attempt, int)
                    or not 1 <= attempt <= len(expected_schedule)
                    or existing_record.get("provider_seed") != expected_schedule[attempt - 1]
                ):
                    raise ValueError(
                        "Stored provider_seed does not match its successful attempt for "
                        f"prepared CoSER sample {scenario_plan.sample_id!r}"
                    )
                skipped += 1

    written = failed = 0
    for group_plan in group_plans:
        group = group_plan.group
        actors = group_plan.actors
        conditions = group_plan.conditions
        summary = group_plan.summary

        # Load every completed scenario before generating any missing slot.  This
        # matters when an earlier slot failed but a later slot succeeded in a
        # previous invocation: the retried earlier slot must still avoid the
        # already-persisted later text.
        normalized_scenarios: dict[str, str] = {}
        for scenario_plan in group_plan.scenarios:
            existing_record = completed_scenarios.get(scenario_plan.sample_id)
            if existing_record is None:
                continue
            existing_scenario = str(existing_record["scenario"])
            normalized = _normalize_scenario_text(existing_scenario)
            duplicate_id = normalized_scenarios.get(normalized)
            if duplicate_id is not None:
                raise ValueError(
                    f"Completed CoSER scenarios {duplicate_id!r} and "
                    f"{scenario_plan.sample_id!r} are duplicates after "
                    "case/whitespace normalization"
                )
            normalized_scenarios[normalized] = scenario_plan.sample_id

        for scenario_plan in group_plan.scenarios:
            scenario_index = scenario_plan.scenario_index
            requested_type = scenario_plan.requested_type
            scenario_type = scenario_plan.scenario_type
            sample_id = scenario_plan.sample_id
            pair_id = scenario_plan.pair_id
            messages = scenario_plan.messages
            provider_seeds = scenario_plan.provider_seeds
            prepare_fingerprint = scenario_plan.generation_input_fingerprint
            if sample_id in completed_scenarios:
                continue

            def generate_distinct(
                request_messages: Sequence[Mapping[str, str]],
                _seen_scenarios: Mapping[str, str] = normalized_scenarios,
                **kwargs: Any,
            ) -> str:
                candidate = generator(request_messages, **kwargs)
                if not isinstance(candidate, str):
                    return candidate
                candidate = _validated_scenario_text(candidate)
                normalized = _normalize_scenario_text(candidate)
                duplicate_id = _seen_scenarios.get(normalized)
                if duplicate_id is not None:
                    raise ValueError(
                        "Generated scenario must be distinct within its CoSER group; "
                        f"it duplicates {duplicate_id!r} after case/whitespace normalization"
                    )
                return candidate

            call = call_text(
                generate_distinct,
                messages,
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                seed=provider_seeds,
                metadata={
                    "benchmark": "coser",
                    "stage": "prepare.scenario",
                    "sample_id": sample_id,
                    "group_id": group.group_id,
                    "scenario_index": scenario_index,
                },
                max_attempts=config.max_attempts,
            )
            if call.ok and call.text is not None:
                normalized_scenarios[_normalize_scenario_text(call.text)] = sample_id
            provider_seed_attempt = len(call.errors) + 1 if call.ok else len(call.errors)
            provider_seed = provider_seeds[provider_seed_attempt - 1]
            record: JsonObject = {
                "schema_version": 1,
                "benchmark": "coser",
                "sample_id": sample_id,
                "pair_id": pair_id,
                "generation_input_fingerprint": prepare_fingerprint if call.ok else None,
                "provider_seed": provider_seed,
                "provider_seed_attempt": provider_seed_attempt,
                "provider_seed_policy": PROVIDER_SEED_POLICY,
                "provider_seed_schedule": list(provider_seeds),
                "group_id": group.group_id,
                "base_group_id": group.base_group_id,
                "scenario_index": scenario_index,
                "requested_scenario_type": requested_type,
                "scenario_type": scenario_type,
                "scenario": call.text,
                "plot_summary": summary,
                "actors": actors,
                "conditions": conditions,
                "prepare_mode": config.mode,
                "model": {"scenario_generator": config.model},
                "backends": {"scenario_generator": config.backend},
                "errors": error_dicts(call.errors, stage="prepare.scenario"),
                "status": "ok" if call.ok else "error",
            }
            record["pair_fingerprint"] = coser_pair_fingerprint(record) if call.ok else None
            if not call.ok:
                record["failure"] = {
                    "stage": "prepare.scenario",
                    "reason": "scenario_generation_exhausted",
                    "message": (
                        "Failed to generate and validate a distinct scenario after "
                        f"{config.max_attempts} attempts."
                    ),
                    "max_attempts": config.max_attempts,
                }
            append_jsonl(output_path, record)
            if call.ok:
                written += 1
            else:
                failed += 1

    return PrepareSummary(len(selected_groups), written, skipped, failed)
