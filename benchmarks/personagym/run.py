"""Run dynamic PersonaGym interviews with injected model callables."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from benchmarks.generation_inputs import (
    PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE,
    generation_input_fingerprint,
    response_artifact_fingerprint,
    semantic_json_value,
    validate_stored_generation_input_fingerprint,
    validate_stored_response_artifact_fingerprint,
)
from benchmarks.manifest import CanonicalProfile, load_profiles, profile_name
from benchmarks.pairing import (
    personagym_profile_pair_fingerprint,
    personagym_response_pair_fingerprint,
    validate_stored_fingerprint,
)
from benchmarks.protocols import (
    JsonObject,
    TextGenerator,
    append_jsonl,
    call_json,
    call_text,
    conditions_with_defaults,
    error_dicts,
    iter_jsonl,
    slug,
)

from .prompts import actor_messages, question_messages, setting_messages
from .tasks import SETTINGS, TASKS
from .validation import profiles_from_validated_prepared, validate_personagym_prepared


@dataclass(frozen=True)
class PersonaGymRunConfig:
    """Dynamic interview limits and exact model labels for PersonaGym."""

    actor_model: str | None = None
    settings_model: str | None = None
    question_model: str | None = None
    actor_backend: str | None = None
    settings_backend: str | None = None
    question_backend: str | None = None
    questions_per_task: int = 10
    settings_limit: int = 5
    limit: int | None = None
    actor_max_tokens: int = 512
    helper_max_tokens: int = 1_024
    actor_temperature: float = 0.0
    helper_temperature: float = 0.0
    max_attempts: int = 5

    def __post_init__(self) -> None:
        if self.questions_per_task < 1:
            raise ValueError("questions_per_task must be positive")
        if not 1 <= self.settings_limit <= len(SETTINGS):
            raise ValueError("settings_limit is outside the standardized pool")
        if self.limit is not None and self.limit < 1:
            raise ValueError("limit must be positive when supplied")
        if not 1 <= self.max_attempts <= 5:
            raise ValueError("max_attempts must be between 1 and 5")


@dataclass(frozen=True)
class PersonaGymRunSummary:
    """Counts from one resumable PersonaGym interview pass."""

    written: int
    skipped: int
    failed: int


def _generation_config(config: PersonaGymRunConfig) -> JsonObject:
    """Return the treatment-independent dynamic interview configuration."""

    return {
        "selection": {"limit": config.limit},
        "setting_generation": {
            "settings_limit": config.settings_limit,
            "max_tokens": config.helper_max_tokens,
            "temperature": config.helper_temperature,
            "max_attempts": config.max_attempts,
        },
        "question_generation": {
            "questions_per_task": config.questions_per_task,
            "max_tokens": config.helper_max_tokens,
            "temperature": config.helper_temperature,
            "max_attempts": config.max_attempts,
        },
        "actor_generation": {
            "max_tokens": config.actor_max_tokens,
            "temperature": config.actor_temperature,
            "max_attempts": config.max_attempts,
        },
    }


def _settings_parser(limit: int) -> Callable[[Any], list[str]]:
    allowed = set(SETTINGS)

    def parse(value: Any) -> list[str]:
        if not isinstance(value, Mapping) or not isinstance(value.get("settings"), list):
            raise ValueError("setting selector needs a JSON settings list")
        selected: list[str] = []
        for item in value["settings"]:
            if not isinstance(item, str) or item not in allowed:
                raise ValueError(f"unknown PersonaGym setting: {item!r}")
            if item not in selected:
                selected.append(item)
        if not selected:
            raise ValueError("setting selector returned no settings")
        return selected[:limit]

    return parse


def _questions_parser(count: int) -> Callable[[Any], list[str]]:
    def parse(value: Any) -> list[str]:
        if not isinstance(value, Mapping) or not isinstance(value.get("questions"), list):
            raise ValueError("question generator needs a JSON questions list")
        questions: list[str] = []
        for item in value["questions"]:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("questions must be non-empty strings")
            normalized = item.strip()
            if normalized not in questions:
                questions.append(normalized)
        if len(questions) < count:
            raise ValueError(f"expected {count} distinct questions, got {len(questions)}")
        return questions[:count]

    return parse


def _condition_tag(conditions: Mapping[str, Any]) -> str:
    return slug(
        "-".join(
            f"{axis}-{conditions.get(axis, 'unknown')}"
            for axis in ("familiarity", "disposition", "structure")
        )
    )


def _personagym_generation_input_fingerprint(
    profile: CanonicalProfile,
    config: PersonaGymRunConfig,
    interview: Mapping[str, Any],
) -> str:
    """Bind one dynamic interview's profile, config, and exact prompt boundary."""

    if interview.get("question_source") is not None:
        raise ValueError(
            "Normal PersonaGym resume cannot consume a question-reuse output; "
            "use reuse_personagym_questions instead"
        )
    raw_settings = interview.get("settings")
    if not isinstance(raw_settings, list) or not all(
        isinstance(setting, str) and setting for setting in raw_settings
    ):
        raise ValueError("Successful PersonaGym interview has no valid settings list")
    settings = list(raw_settings)
    raw_tasks = interview.get("tasks")
    if not isinstance(raw_tasks, Mapping):
        raise ValueError("Successful PersonaGym interview has no tasks object")

    task_boundaries: list[JsonObject] = []
    for task in TASKS:
        raw_items = raw_tasks.get(task)
        if not isinstance(raw_items, list) or len(raw_items) != config.questions_per_task:
            raise ValueError(
                f"Successful PersonaGym interview needs exactly "
                f"{config.questions_per_task} items for {task!r}"
            )
        items: list[JsonObject] = []
        for index, item in enumerate(raw_items):
            if not isinstance(item, Mapping):
                raise ValueError(f"PersonaGym {task!r} item {index} is not an object")
            question_id = item.get("question_id")
            question = item.get("question")
            if not isinstance(question_id, str) or not question_id:
                raise ValueError(f"PersonaGym {task!r} item {index} has no question_id")
            if not isinstance(question, str) or not question:
                raise ValueError(f"PersonaGym {task!r} item {index} has no question")
            items.append(
                {
                    "question_id": question_id,
                    "question": question,
                    "actor_messages": actor_messages(
                        persona=profile.profile,
                        question=question,
                    ),
                }
            )
        task_boundaries.append(
            {
                "task": task,
                "question_messages": question_messages(
                    persona=profile.profile,
                    settings=settings,
                    task=task,
                    count=config.questions_per_task,
                ),
                "items": items,
            }
        )

    return generation_input_fingerprint(
        "personagym.run.interview",
        {
            "prepared_profile": {
                "profile_id": profile.profile_id,
                "base_profile_id": profile.base_profile_id,
                "profile": semantic_json_value(profile.profile, context="prepared.profile"),
                "conditions": semantic_json_value(
                    profile.conditions,
                    context="prepared.conditions",
                ),
            },
            "config": semantic_json_value(asdict(config), context="PersonaGymRunConfig"),
            "prompt_boundary": {
                "setting_messages": setting_messages(
                    persona=profile.profile,
                    settings_limit=config.settings_limit,
                ),
                "selected_settings": settings,
                "tasks": task_boundaries,
            },
            # Bind the persisted copy too.  This catches manual edits to a
            # successful response row even when the prepared profile is intact.
            "persisted_snapshot": {
                "profile_id": interview.get("profile_id"),
                "base_profile_id": interview.get("base_profile_id"),
                "profile": semantic_json_value(
                    interview.get("profile"),
                    context="interview.profile",
                ),
                "conditions": semantic_json_value(
                    interview.get("conditions"),
                    context="interview.conditions",
                ),
                "models": semantic_json_value(
                    interview.get("models"),
                    context="interview.models",
                ),
                "backends": semantic_json_value(
                    interview.get("backends"),
                    context="interview.backends",
                ),
                "generation_config": semantic_json_value(
                    interview.get("generation_config"),
                    context="interview.generation_config",
                ),
            },
        },
    )


def _completed_interviews(path: str | Path) -> dict[str, JsonObject]:
    """Return successful interviews after validating their exact question set."""

    latest: dict[str, JsonObject] = {}
    for line_number, record in enumerate(iter_jsonl(path), 1):
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"PersonaGym response line {line_number} has no sample_id")
        latest[sample_id] = record

    completed: dict[str, JsonObject] = {}
    for sample_id, record in latest.items():
        if record.get("status") != "ok":
            continue
        for task in TASKS:
            for item in (record.get("tasks") or {}).get(task, []):
                expected = personagym_response_pair_fingerprint(record, task, item)
                validate_stored_fingerprint(
                    item,
                    expected,
                    context=(
                        f"successful PersonaGym response {sample_id!r}/"
                        f"{task}/{item.get('question_id')!r}"
                    ),
                )
        expected_profile = personagym_profile_pair_fingerprint(record, TASKS)
        validate_stored_fingerprint(
            record,
            expected_profile,
            context=f"successful PersonaGym interview {sample_id!r}",
        )
        completed[sample_id] = record
    return completed


def _run_one_profile(
    profile: CanonicalProfile,
    *,
    setting_selector: TextGenerator,
    question_generator: TextGenerator,
    actor: TextGenerator,
    config: PersonaGymRunConfig,
) -> JsonObject:
    conditions = conditions_with_defaults(profile.conditions, facd="baseline")
    sample_id = f"personagym:{slug(profile.profile_id)}:{_condition_tag(conditions)}"
    pair_id = f"personagym:{slug(profile.base_profile_id)}"
    errors: list[JsonObject] = []
    setting_call = call_json(
        setting_selector,
        setting_messages(persona=profile.profile, settings_limit=config.settings_limit),
        _settings_parser(config.settings_limit),
        model=config.settings_model,
        temperature=config.helper_temperature,
        max_tokens=config.helper_max_tokens,
        metadata={
            "benchmark": "personagym",
            "stage": "run.select_settings",
            "sample_id": sample_id,
            "profile_id": profile.profile_id,
        },
        max_attempts=config.max_attempts,
    )
    errors.extend(error_dicts(setting_call.errors, stage="run.select_settings"))
    tasks: JsonObject = {}
    if not setting_call.ok:
        return {
            "schema_version": 1,
            "benchmark": "personagym",
            "sample_id": sample_id,
            "pair_id": pair_id,
            "pair_fingerprint": None,
            "generation_input_fingerprint": None,
            "profile_id": profile.profile_id,
            "base_profile_id": profile.base_profile_id,
            "name": profile_name(profile),
            "profile": profile.profile,
            "conditions": conditions,
            "settings": [],
            "tasks": tasks,
            "models": {
                "actor": config.actor_model,
                "settings": config.settings_model,
                "questions": config.question_model,
            },
            "backends": {
                "actor": config.actor_backend,
                "settings": config.settings_backend,
                "questions": config.question_backend,
            },
            "generation_config": _generation_config(config),
            "errors": errors,
            "status": "error",
        }

    selected_settings = list(setting_call.value)
    complete = True
    for task in TASKS:
        question_call = call_json(
            question_generator,
            question_messages(
                persona=profile.profile,
                settings=selected_settings,
                task=task,
                count=config.questions_per_task,
            ),
            _questions_parser(config.questions_per_task),
            model=config.question_model,
            temperature=config.helper_temperature,
            max_tokens=config.helper_max_tokens,
            metadata={
                "benchmark": "personagym",
                "stage": "run.generate_questions",
                "sample_id": sample_id,
                "profile_id": profile.profile_id,
                "task": task,
            },
            max_attempts=config.max_attempts,
        )
        errors.extend(error_dicts(question_call.errors, stage=f"run.generate_questions:{task}"))
        task_items: list[JsonObject] = []
        tasks[task] = task_items
        if not question_call.ok:
            complete = False
            continue
        for index, question in enumerate(question_call.value, 1):
            question_id = f"{slug(task)}-{index:02d}"
            answer_call = call_text(
                actor,
                actor_messages(persona=profile.profile, question=question),
                model=config.actor_model,
                temperature=config.actor_temperature,
                max_tokens=config.actor_max_tokens,
                metadata={
                    "benchmark": "personagym",
                    "stage": "run.actor",
                    "sample_id": sample_id,
                    "profile_id": profile.profile_id,
                    "task": task,
                    "question_id": question_id,
                },
                # PersonaGym intentionally has no actor_options/FACD path.
                max_attempts=config.max_attempts,
            )
            item_errors = error_dicts(answer_call.errors, stage=f"run.actor:{task}:{question_id}")
            errors.extend(item_errors)
            item: JsonObject = {
                "question_id": question_id,
                "question": question,
                "response": answer_call.text,
                "errors": item_errors,
                "status": "ok" if answer_call.ok else "error",
            }
            item["pair_fingerprint"] = personagym_response_pair_fingerprint(
                {"base_profile_id": profile.base_profile_id},
                task,
                item,
            )
            task_items.append(item)
            complete = complete and answer_call.ok

    record: JsonObject = {
        "schema_version": 1,
        "benchmark": "personagym",
        "sample_id": sample_id,
        "pair_id": pair_id,
        "profile_id": profile.profile_id,
        "base_profile_id": profile.base_profile_id,
        "name": profile_name(profile),
        "profile": profile.profile,
        "conditions": conditions,
        "settings": selected_settings,
        "tasks": tasks,
        "models": {
            "actor": config.actor_model,
            "settings": config.settings_model,
            "questions": config.question_model,
        },
        "backends": {
            "actor": config.actor_backend,
            "settings": config.settings_backend,
            "questions": config.question_backend,
        },
        "generation_config": _generation_config(config),
        "errors": errors,
        "status": "ok" if complete else "error",
    }
    record["pair_fingerprint"] = (
        personagym_profile_pair_fingerprint(record, TASKS) if complete else None
    )
    record["generation_input_fingerprint"] = (
        _personagym_generation_input_fingerprint(profile, config, record) if complete else None
    )
    record["response_artifact_fingerprint"] = (
        response_artifact_fingerprint(PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE, record)
        if complete
        else None
    )
    return record


def run_personagym(
    profile_manifest: str | Path,
    output_path: str | Path,
    *,
    setting_selector: TextGenerator,
    question_generator: TextGenerator,
    actor: TextGenerator,
    config: PersonaGymRunConfig | None = None,
    profile_root: str | Path | None = None,
    canonical_manifest: str | Path | None = None,
    canonical_profile_root: str | Path | None = None,
) -> PersonaGymRunSummary:
    """Generate dynamic interviews; no static benchmark or FACD path exists.

    ``canonical_manifest`` is optional for backward-compatible library use.
    When supplied, every successful prepared row is matched to its exact
    selected canonical profile before any helper or actor call.
    """

    config = config or PersonaGymRunConfig()
    if canonical_manifest is not None:
        profiles = profiles_from_validated_prepared(
            validate_personagym_prepared(
                profile_manifest,
                canonical_manifest,
                canonical_profile_root=canonical_profile_root,
            )
        )
    else:
        profiles = load_profiles(profile_manifest, profile_root=profile_root)
    completed = _completed_interviews(output_path)
    ordered_profiles = list(profiles.values())
    if config.limit is not None:
        ordered_profiles = ordered_profiles[: config.limit]
    selected_sample_ids = [
        f"personagym:{slug(profile.profile_id)}:"
        f"{_condition_tag(conditions_with_defaults(profile.conditions, facd='baseline'))}"
        for profile in ordered_profiles
    ]
    if len(selected_sample_ids) != len(set(selected_sample_ids)):
        raise ValueError("Selected PersonaGym profiles produce duplicate sample IDs")
    stale_completed = sorted(set(completed) - set(selected_sample_ids))
    if stale_completed:
        raise ValueError(
            "PersonaGym resume selection collision: successful output rows are absent "
            f"from the current profile selection: {stale_completed}"
        )
    planned: list[tuple[CanonicalProfile, str]] = []
    for profile in ordered_profiles:
        conditions = conditions_with_defaults(profile.conditions, facd="baseline")
        sample_id = f"personagym:{slug(profile.profile_id)}:{_condition_tag(conditions)}"
        planned.append((profile, sample_id))
        previous = completed.get(sample_id)
        if previous is not None:
            expected_generation_fingerprint = _personagym_generation_input_fingerprint(
                profile,
                config,
                previous,
            )
            validate_stored_generation_input_fingerprint(
                previous,
                expected_generation_fingerprint,
                context=f"PersonaGym resume candidate {sample_id!r}",
            )
            validate_stored_response_artifact_fingerprint(
                previous,
                namespace=PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE,
                context=f"successful PersonaGym interview {sample_id!r}",
            )

    written = skipped = failed = 0
    for profile, sample_id in planned:
        if sample_id in completed:
            skipped += 1
            continue
        record = _run_one_profile(
            profile,
            setting_selector=setting_selector,
            question_generator=question_generator,
            actor=actor,
            config=config,
        )
        append_jsonl(output_path, record)
        if record["status"] == "ok":
            written += 1
        else:
            failed += 1
    return PersonaGymRunSummary(written, skipped, failed)
