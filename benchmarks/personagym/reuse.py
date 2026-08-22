"""Reuse exact PersonaGym stimuli while regenerating target-profile answers.

Structure-axis comparisons must change the profile representation without also
changing the interview.  This module therefore treats a successful interview
JSONL file as an immutable stimulus source: settings, task order, questions,
and question IDs are validated and copied exactly, while every actor response
is generated again from the target profile.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmarks.generation_inputs import (
    PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE,
    response_artifact_fingerprint,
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
    call_text,
    conditions_with_defaults,
    error_dicts,
    iter_jsonl,
    slug,
)

from .prompts import actor_messages
from .run import PersonaGymRunConfig, PersonaGymRunSummary, _condition_tag, _generation_config
from .tasks import SETTINGS, TASKS
from .validation import profiles_from_validated_prepared, validate_personagym_prepared

REUSE_INPUT_FINGERPRINT_SCHEMA = "rpa.personagym-reuse-input.v1"


def _required_text(value: Any, field: str, *, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} requires a non-empty {field}")
    return value


def _fingerprint(payload: Mapping[str, Any]) -> str:
    envelope = {
        "schema": REUSE_INPUT_FINGERPRINT_SCHEMA,
        "payload": payload,
    }
    encoded = json.dumps(
        envelope,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _actor_input_fingerprint(
    profile: CanonicalProfile,
    *,
    task: str,
    question_id: str,
    question: str,
    config: PersonaGymRunConfig,
) -> str:
    """Fingerprint every value that determines one regenerated actor prompt."""

    return _fingerprint(
        {
            "unit": "actor-response",
            "profile_id": profile.profile_id,
            "base_profile_id": profile.base_profile_id,
            "profile": profile.profile,
            "conditions": conditions_with_defaults(profile.conditions, facd="baseline"),
            "task": task,
            "question_id": question_id,
            "question": question,
            "actor_model": config.actor_model,
            "actor_backend": config.actor_backend,
            "actor_temperature": config.actor_temperature,
            "actor_max_tokens": config.actor_max_tokens,
        }
    )


def _interview_input_fingerprint(
    profile: CanonicalProfile,
    *,
    settings: Sequence[str],
    task_inputs: Mapping[str, Sequence[Mapping[str, Any]]],
    generation_config: Mapping[str, Any],
    config: PersonaGymRunConfig,
) -> str:
    """Fingerprint the ordered target profile and complete reused interview."""

    return _fingerprint(
        {
            "unit": "interview",
            "profile_id": profile.profile_id,
            "base_profile_id": profile.base_profile_id,
            "profile": profile.profile,
            "conditions": conditions_with_defaults(profile.conditions, facd="baseline"),
            "settings": list(settings),
            "generation_config": generation_config,
            "tasks": [
                {
                    "task": task,
                    "items": [
                        {
                            "question_id": item["question_id"],
                            "question": item["question"],
                            "input_fingerprint": item["input_fingerprint"],
                        }
                        for item in task_inputs[task]
                    ],
                }
                for task in TASKS
            ],
            "actor_model": config.actor_model,
            "actor_backend": config.actor_backend,
            "actor_temperature": config.actor_temperature,
            "actor_max_tokens": config.actor_max_tokens,
            "max_attempts": config.max_attempts,
        }
    )


def _latest_records(path: Path, *, label: str) -> list[JsonObject]:
    order: list[str] = []
    latest: dict[str, JsonObject] = {}
    for line_number, record in enumerate(iter_jsonl(path), 1):
        sample_id = _required_text(
            record.get("sample_id"),
            "sample_id",
            context=f"{label} line {line_number}",
        )
        if sample_id not in latest:
            order.append(sample_id)
        latest[sample_id] = record
    return [latest[sample_id] for sample_id in order]


def _profiles_by_base_id(
    profiles: Mapping[str, CanonicalProfile],
) -> dict[str, CanonicalProfile]:
    by_base_id: dict[str, CanonicalProfile] = {}
    duplicates: dict[str, list[str]] = {}
    for profile in profiles.values():
        base_profile_id = _required_text(
            profile.base_profile_id,
            "base_profile_id",
            context=f"target profile {profile.profile_id!r}",
        )
        previous = by_base_id.get(base_profile_id)
        if previous is None:
            by_base_id[base_profile_id] = profile
            continue
        duplicates.setdefault(base_profile_id, [previous.profile_id]).append(profile.profile_id)
    if duplicates:
        details = ", ".join(
            f"{base_id}={profile_ids}" for base_id, profile_ids in sorted(duplicates.items())
        )
        raise ValueError(f"Target profile manifest has ambiguous base_profile_id values: {details}")
    return by_base_id


def _validate_settings(source: Mapping[str, Any], *, settings_limit: int) -> list[str]:
    raw_settings = source.get("settings")
    if (
        not isinstance(raw_settings, Sequence)
        or isinstance(raw_settings, (str, bytes))
        or not raw_settings
    ):
        raise ValueError(f"Source interview {source.get('sample_id')!r} has no reusable settings")
    settings: list[str] = []
    allowed = set(SETTINGS)
    for raw_setting in raw_settings:
        setting = _required_text(
            raw_setting,
            "setting",
            context=f"source interview {source.get('sample_id')!r}",
        )
        if setting not in allowed:
            raise ValueError(
                f"Source interview {source.get('sample_id')!r} has unknown setting {setting!r}"
            )
        if setting in settings:
            raise ValueError(
                f"Source interview {source.get('sample_id')!r} repeats setting {setting!r}"
            )
        settings.append(setting)
    if len(settings) > settings_limit:
        raise ValueError(
            f"Source interview {source.get('sample_id')!r} has {len(settings)} settings, "
            f"exceeding the requested settings_limit={settings_limit}"
        )
    return settings


def _validate_questions(
    source: Mapping[str, Any],
    *,
    questions_per_task: int,
) -> dict[str, list[JsonObject]]:
    raw_tasks = source.get("tasks")
    if not isinstance(raw_tasks, Mapping):
        raise ValueError(f"Source interview {source.get('sample_id')!r} has no tasks object")
    if set(raw_tasks) != set(TASKS):
        missing = sorted(set(TASKS) - set(raw_tasks))
        extra = sorted(set(raw_tasks) - set(TASKS))
        raise ValueError(
            f"Source interview {source.get('sample_id')!r} task set is incomplete "
            f"or non-standard (missing={missing}, extra={extra})"
        )

    tasks: dict[str, list[JsonObject]] = {}
    all_question_ids: set[str] = set()
    for task in TASKS:
        raw_items = raw_tasks[task]
        if (
            not isinstance(raw_items, Sequence)
            or isinstance(raw_items, (str, bytes))
            or len(raw_items) != questions_per_task
        ):
            count = len(raw_items) if isinstance(raw_items, Sequence) else "invalid"
            raise ValueError(
                f"Source interview {source.get('sample_id')!r}/{task} has {count} "
                f"questions; expected exactly {questions_per_task}"
            )
        items: list[JsonObject] = []
        task_questions: set[str] = set()
        for index, raw_item in enumerate(raw_items, 1):
            if not isinstance(raw_item, Mapping):
                raise ValueError(
                    f"Source interview {source.get('sample_id')!r}/{task} item {index} "
                    "is not an object"
                )
            if raw_item.get("status") != "ok":
                raise ValueError(
                    f"Source interview {source.get('sample_id')!r}/{task} item {index} "
                    "is not successful"
                )
            question_id = _required_text(
                raw_item.get("question_id"),
                "question_id",
                context=f"source interview {source.get('sample_id')!r}/{task} item {index}",
            )
            question = _required_text(
                raw_item.get("question"),
                "question",
                context=f"source interview {source.get('sample_id')!r}/{task} item {index}",
            )
            _required_text(
                raw_item.get("response"),
                "response",
                context=f"source interview {source.get('sample_id')!r}/{task} item {index}",
            )
            if question_id in all_question_ids:
                raise ValueError(
                    f"Source interview {source.get('sample_id')!r} repeats question_id "
                    f"{question_id!r}"
                )
            if question in task_questions:
                raise ValueError(
                    f"Source interview {source.get('sample_id')!r}/{task} repeats a question"
                )
            all_question_ids.add(question_id)
            task_questions.add(question)
            expected = personagym_response_pair_fingerprint(source, task, raw_item)
            validate_stored_fingerprint(
                raw_item,
                expected,
                context=(
                    f"source PersonaGym response {source.get('sample_id')!r}/{task}/{question_id}"
                ),
            )
            items.append({"question_id": question_id, "question": question})
        tasks[task] = items

    expected_profile = personagym_profile_pair_fingerprint(source, TASKS)
    validate_stored_fingerprint(
        source,
        expected_profile,
        context=f"source PersonaGym interview {source.get('sample_id')!r}",
    )
    return tasks


def _source_by_base_id(
    records: Sequence[JsonObject],
    *,
    selected_base_ids: set[str],
    config: PersonaGymRunConfig,
) -> dict[str, tuple[JsonObject, list[str], dict[str, list[JsonObject]]]]:
    selected: dict[str, tuple[JsonObject, list[str], dict[str, list[JsonObject]]]] = {}
    for source in records:
        base_profile_id = _required_text(
            source.get("base_profile_id"),
            "base_profile_id",
            context=f"source interview {source.get('sample_id')!r}",
        )
        if base_profile_id not in selected_base_ids:
            continue
        if base_profile_id in selected:
            raise ValueError(
                f"Question source has multiple interviews for base_profile_id {base_profile_id!r}"
            )
        if source.get("benchmark") != "personagym":
            raise ValueError(
                f"Source interview {source.get('sample_id')!r} is not a PersonaGym artifact"
            )
        if source.get("status") != "ok":
            raise ValueError(
                f"Cannot reuse unsuccessful source interview {source.get('sample_id')!r}"
            )
        expected_pair_id = f"personagym:{slug(base_profile_id)}"
        if source.get("pair_id") != expected_pair_id:
            raise ValueError(
                f"Source interview {source.get('sample_id')!r} pair_id does not match "
                f"base_profile_id {base_profile_id!r}"
            )
        settings = _validate_settings(source, settings_limit=config.settings_limit)
        tasks = _validate_questions(source, questions_per_task=config.questions_per_task)
        validate_stored_response_artifact_fingerprint(
            source,
            namespace=PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE,
            context=f"source PersonaGym interview {source.get('sample_id')!r}",
        )
        selected[base_profile_id] = (source, settings, tasks)

    missing = sorted(selected_base_ids - set(selected))
    if missing:
        raise ValueError(
            "Question source has no successful interview for target base_profile_id values: "
            f"{missing}"
        )
    return selected


def _task_inputs(
    profile: CanonicalProfile,
    source_tasks: Mapping[str, Sequence[Mapping[str, Any]]],
    config: PersonaGymRunConfig,
) -> dict[str, list[JsonObject]]:
    return {
        task: [
            {
                "question_id": item["question_id"],
                "question": item["question"],
                "input_fingerprint": _actor_input_fingerprint(
                    profile,
                    task=task,
                    question_id=str(item["question_id"]),
                    question=str(item["question"]),
                    config=config,
                ),
            }
            for item in source_tasks[task]
        ]
        for task in TASKS
    }


def _validate_resume_record(
    record: Mapping[str, Any],
    *,
    sample_id: str,
    expected_input_fingerprint: str,
) -> None:
    if record.get("input_fingerprint") != expected_input_fingerprint:
        raise ValueError(
            f"Resume collision for {sample_id!r}: existing successful interview "
            "does not match the target profile, reused questions, or actor configuration"
        )
    generation_fingerprint = record.get("generation_input_fingerprint")
    if generation_fingerprint is not None and generation_fingerprint != expected_input_fingerprint:
        raise ValueError(
            f"Resume collision for {sample_id!r}: generation_input_fingerprint "
            "does not match the preserved reuse input_fingerprint"
        )
    for task in TASKS:
        for item in (record.get("tasks") or {}).get(task, []):
            expected = personagym_response_pair_fingerprint(record, task, item)
            validate_stored_fingerprint(
                item,
                expected,
                context=f"resumed PersonaGym response {sample_id!r}/{task}",
            )
    expected_profile = personagym_profile_pair_fingerprint(record, TASKS)
    validate_stored_fingerprint(
        record,
        expected_profile,
        context=f"resumed PersonaGym interview {sample_id!r}",
    )
    validate_stored_response_artifact_fingerprint(
        record,
        namespace=PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE,
        context=f"resumed PersonaGym interview {sample_id!r}",
    )


def _reuse_generation_config(
    source: Mapping[str, Any],
    config: PersonaGymRunConfig,
) -> JsonObject:
    """Combine source helper settings with the target actor configuration."""

    raw_source = source.get("generation_config")
    if not isinstance(raw_source, Mapping):
        raise ValueError(f"Source interview {source.get('sample_id')!r} has no generation_config")
    source_setting = raw_source.get("setting_generation")
    source_question = raw_source.get("question_generation")
    if not isinstance(source_setting, Mapping) or not isinstance(source_question, Mapping):
        raise ValueError(
            f"Source interview {source.get('sample_id')!r} has incomplete helper generation_config"
        )
    target = _generation_config(config)
    return {
        "selection": dict(target["selection"]),
        "setting_generation": dict(source_setting),
        "question_generation": dict(source_question),
        "actor_generation": dict(target["actor_generation"]),
    }


def _reuse_one(
    profile: CanonicalProfile,
    source: Mapping[str, Any],
    settings: Sequence[str],
    task_inputs: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    actor: TextGenerator,
    config: PersonaGymRunConfig,
) -> JsonObject:
    conditions = conditions_with_defaults(profile.conditions, facd="baseline")
    sample_id = f"personagym:{slug(profile.profile_id)}:{_condition_tag(conditions)}"
    pair_id = f"personagym:{slug(profile.base_profile_id)}"
    tasks: JsonObject = {}
    errors: list[JsonObject] = []
    complete = True

    for task in TASKS:
        task_items: list[JsonObject] = []
        tasks[task] = task_items
        for item_input in task_inputs[task]:
            question_id = str(item_input["question_id"])
            question = str(item_input["question"])
            answer_call = call_text(
                actor,
                actor_messages(persona=profile.profile, question=question),
                model=config.actor_model,
                temperature=config.actor_temperature,
                max_tokens=config.actor_max_tokens,
                metadata={
                    "benchmark": "personagym",
                    "stage": "run.actor.reuse_questions",
                    "sample_id": sample_id,
                    "profile_id": profile.profile_id,
                    "task": task,
                    "question_id": question_id,
                    "question_source_sample_id": source["sample_id"],
                },
                max_attempts=config.max_attempts,
            )
            item_errors = error_dicts(
                answer_call.errors,
                stage=f"run.actor.reuse_questions:{task}:{question_id}",
            )
            errors.extend(item_errors)
            item: JsonObject = {
                "question_id": question_id,
                "question": question,
                "response": answer_call.text,
                "input_fingerprint": item_input["input_fingerprint"],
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

    source_models = source.get("models")
    models = dict(source_models) if isinstance(source_models, Mapping) else {}
    models["actor"] = config.actor_model
    source_backends = source.get("backends")
    backends = dict(source_backends) if isinstance(source_backends, Mapping) else {}
    backends["actor"] = config.actor_backend
    generation_config = _reuse_generation_config(source, config)
    input_fingerprint = _interview_input_fingerprint(
        profile,
        settings=settings,
        task_inputs=task_inputs,
        generation_config=generation_config,
        config=config,
    )
    record: JsonObject = {
        "schema_version": 1,
        "benchmark": "personagym",
        "sample_id": sample_id,
        "pair_id": pair_id,
        "pair_fingerprint": None,
        # Keep the original reuse contract while exposing the common name used
        # by ordinary generation rows.  Both values intentionally identify the
        # same target-profile/actor/stimulus boundary.
        "input_fingerprint": input_fingerprint,
        "generation_input_fingerprint": input_fingerprint,
        "profile_id": profile.profile_id,
        "base_profile_id": profile.base_profile_id,
        "name": profile_name(profile),
        "profile": profile.profile,
        "conditions": conditions,
        "settings": list(settings),
        "tasks": tasks,
        "models": models,
        "backends": backends,
        "generation_config": generation_config,
        "question_source": {
            "sample_id": source["sample_id"],
            "profile_id": source.get("profile_id"),
            "pair_id": source["pair_id"],
            "pair_fingerprint": source["pair_fingerprint"],
        },
        "errors": errors,
        "status": "ok" if complete else "error",
    }
    if complete:
        record["pair_fingerprint"] = personagym_profile_pair_fingerprint(record, TASKS)
        if record["pair_fingerprint"] != source["pair_fingerprint"]:
            raise ValueError(
                f"Source interview {source.get('sample_id')!r} changed its paired "
                "question unit during target-profile reuse"
            )
        record["response_artifact_fingerprint"] = response_artifact_fingerprint(
            PERSONAGYM_RESPONSE_ARTIFACT_NAMESPACE,
            record,
        )
    else:
        record["response_artifact_fingerprint"] = None
    return record


def reuse_personagym_questions(
    source_interviews: str | Path,
    profile_manifest: str | Path,
    output_path: str | Path,
    *,
    actor: TextGenerator,
    config: PersonaGymRunConfig | None = None,
    profile_root: str | Path | None = None,
    canonical_manifest: str | Path | None = None,
    canonical_profile_root: str | Path | None = None,
) -> PersonaGymRunSummary:
    """Regenerate answers for target profiles using exact source questions.

    The target manifest is matched to the source by ``base_profile_id``.  Its
    canonical order is retained and ``config.limit`` is applied before source
    matching.  This makes a limited pilot reusable from a larger source while
    still requiring every selected target to have exactly one valid source
    interview.

    Successful output rows are resumable only when their deterministic input
    fingerprint still matches the target profile, complete question set, and
    actor generation configuration.
    """

    config = config or PersonaGymRunConfig()
    validated_profiles: dict[str, CanonicalProfile] | None = None
    if canonical_manifest is not None:
        validated_profiles = profiles_from_validated_prepared(
            validate_personagym_prepared(
                profile_manifest,
                canonical_manifest,
                canonical_profile_root=canonical_profile_root,
            )
        )
    source_path = Path(source_interviews)
    target_path = Path(output_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"PersonaGym question source does not exist: {source_path}")
    if source_path.resolve() == target_path.resolve():
        raise ValueError("source_interviews and output_path must be different files")

    source_records = _latest_records(source_path, label="question source")
    if not source_records:
        raise ValueError(f"PersonaGym question source is empty: {source_path}")
    profiles = (
        validated_profiles
        if validated_profiles is not None
        else load_profiles(profile_manifest, profile_root=profile_root)
    )
    _profiles_by_base_id(profiles)
    selected_profiles = list(profiles.values())
    if config.limit is not None:
        selected_profiles = selected_profiles[: config.limit]
    if not selected_profiles:
        raise ValueError("Target profile selection is empty")
    selected_base_ids = {profile.base_profile_id for profile in selected_profiles}
    sources = _source_by_base_id(
        source_records,
        selected_base_ids=selected_base_ids,
        config=config,
    )

    existing = {
        str(record["sample_id"]): record
        for record in _latest_records(target_path, label="reuse output")
    }
    emitted_ids: set[str] = set()
    planned: list[
        tuple[
            CanonicalProfile,
            JsonObject,
            Sequence[str],
            Mapping[str, Sequence[Mapping[str, Any]]],
            str,
        ]
    ] = []
    for profile in selected_profiles:
        source, settings, source_tasks = sources[profile.base_profile_id]
        task_inputs = _task_inputs(profile, source_tasks, config)
        conditions = conditions_with_defaults(profile.conditions, facd="baseline")
        sample_id = f"personagym:{slug(profile.profile_id)}:{_condition_tag(conditions)}"
        if sample_id in emitted_ids:
            raise ValueError(f"Target profiles produce duplicate sample_id {sample_id!r}")
        emitted_ids.add(sample_id)
        expected_input = _interview_input_fingerprint(
            profile,
            settings=settings,
            task_inputs=task_inputs,
            generation_config=_reuse_generation_config(source, config),
            config=config,
        )
        planned.append((profile, source, settings, task_inputs, expected_input))

    successful_existing = {
        sample_id for sample_id, record in existing.items() if record.get("status") == "ok"
    }
    stale_existing = sorted(successful_existing - emitted_ids)
    if stale_existing:
        raise ValueError(
            "PersonaGym question-reuse selection collision: successful output rows "
            f"are absent from the current target profile selection: {stale_existing}"
        )

    # Validate every successful resume row before generating a single answer.
    # A late collision therefore cannot leave an incomplete mixed-provenance file.
    for profile, _, _, _, expected_input in planned:
        conditions = conditions_with_defaults(profile.conditions, facd="baseline")
        sample_id = f"personagym:{slug(profile.profile_id)}:{_condition_tag(conditions)}"
        previous = existing.get(sample_id)
        if previous is not None and previous.get("status") == "ok":
            _validate_resume_record(
                previous,
                sample_id=sample_id,
                expected_input_fingerprint=expected_input,
            )

    written = skipped = failed = 0
    for profile, source, settings, task_inputs, _ in planned:
        conditions = conditions_with_defaults(profile.conditions, facd="baseline")
        sample_id = f"personagym:{slug(profile.profile_id)}:{_condition_tag(conditions)}"
        previous = existing.get(sample_id)
        if previous is not None and previous.get("status") == "ok":
            skipped += 1
            continue
        record = _reuse_one(
            profile,
            source,
            settings,
            task_inputs,
            actor=actor,
            config=config,
        )
        append_jsonl(target_path, record)
        if record["status"] == "ok":
            written += 1
        else:
            failed += 1
    return PersonaGymRunSummary(written, skipped, failed)


__all__ = ["REUSE_INPUT_FINGERPRINT_SCHEMA", "reuse_personagym_questions"]
