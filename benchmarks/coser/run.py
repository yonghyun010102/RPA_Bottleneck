"""Run resumable CoSER multi-agent simulations."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

from benchmarks.generation_inputs import (
    COSER_RESPONSE_ARTIFACT_NAMESPACE,
    generation_input_fingerprint,
    response_artifact_fingerprint,
    semantic_json_value,
    validate_stored_generation_input_fingerprint,
    validate_stored_response_artifact_fingerprint,
)
from benchmarks.pairing import coser_pair_fingerprint, validate_stored_fingerprint
from benchmarks.protocols import (
    JsonObject,
    TextGenerator,
    append_jsonl,
    call_json,
    call_text,
    conditions_with_defaults,
    error_dicts,
    iter_jsonl,
    safe_error_message,
)

from .prompts import (
    actor_messages,
    environment_messages,
    nsp_initial_messages,
    nsp_instruction,
    nsp_messages,
)
from .trajectory import (
    add_speaker_name,
    remove_inner_thoughts,
    validate_trajectory_record,
    write_readable_trajectory,
)
from .validation import validate_coser_prepared

ENVIRONMENT = "Environment"
ENVIRONMENT_ID = "environment"
END_CHAT = "<END CHAT>"

ActorResultHook = Callable[[str, Mapping[str, Any]], Mapping[str, Any] | None]
_TRANSCRIPT_BOUNDARY = "<RPA-GENERATED-TRANSCRIPT>"
_PAPER_FACD_CLASSIFIER = "siebert/sentiment-roberta-large-english"
_PAPER_FACD_MINIMUM_FIELDS = 6
_TRAJECTORY_SCHEMA = "coser.gca.trajectory.v2"
_GENERATION_PROTOCOL = "stateful-gca-v2"


@dataclass(frozen=True)
class CoSERRunConfig:
    """Generation limits and exact model labels for CoSER simulation."""

    actor_model: str | None = None
    nsp_model: str | None = None
    environment_model: str | None = None
    actor_backend: str | None = None
    nsp_backend: str | None = None
    environment_backend: str | None = None
    max_turns: int = 18
    min_turns: int = 6
    actor_max_tokens: int = 512
    helper_max_tokens: int = 256
    temperature: float = 0.0
    max_attempts: int = 5
    include_thoughts: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.max_turns <= 18:
            raise ValueError("max_turns must be between 1 and 18")
        if not 1 <= self.min_turns <= self.max_turns:
            raise ValueError("min_turns must be between 1 and max_turns")
        if not 1 <= self.max_attempts <= 5:
            raise ValueError("max_attempts must be between 1 and 5")


@dataclass(frozen=True)
class CoSERRunSummary:
    """Counts from one resumable CoSER simulation pass."""

    written: int
    skipped: int
    failed: int


@dataclass
class _AgentState:
    """Role-aware message history for one persistent GCA agent."""

    messages: list[dict[str, str]]

    def snapshot(self) -> list[dict[str, str]]:
        """Return a detached, serializable copy of the exact current history."""

        return [dict(message) for message in self.messages]

    def update(self, role: str, content: str) -> None:
        """Append one message, merging adjacent roles like the legacy Agent."""

        if not content:
            return
        if self.messages and self.messages[-1]["role"] == role:
            self.messages[-1]["content"] += "\n\n" + content
        else:
            self.messages.append({"role": role, "content": content})


def _transcript(turns: Sequence[Mapping[str, Any]]) -> str:
    return "\n\n".join(
        f"{turn['speaker']} [{turn['speaker_id']}]: {turn['content']}"
        for turn in turns
        if turn.get("content")
    )


def _history_content(text: str, speaker: str, speaker_id: str) -> str:
    """Render one observed turn with both display and collision-safe identity."""

    prefix = f"{speaker} [{speaker_id}]:"
    if any(line.strip().startswith(prefix) for line in text.splitlines()):
        return text
    return f"{prefix} {text}"


def _next_speaker_parser(allowed: set[str]) -> Callable[[Any], str]:
    def parse(value: Any) -> str:
        if not isinstance(value, Mapping):
            raise ValueError("NSP output must be a JSON object")
        speaker = value.get("next_speaker")
        if not isinstance(speaker, str):
            raise ValueError("NSP output needs a string next_speaker")
        speaker = speaker.strip()
        if speaker not in allowed | {END_CHAT}:
            raise ValueError(f"NSP selected an unknown speaker: {speaker}")
        return speaker

    return parse


def _fallback_speaker(allowed: Sequence[str], current: str, turn_index: int) -> str:
    candidates = [speaker for speaker in allowed if speaker != current]
    if not candidates:
        return allowed[0]
    return candidates[turn_index % len(candidates)]


def _facd_condition(actor_options: Mapping[str, Any] | None) -> str:
    if not actor_options:
        return "baseline"
    value = actor_options.get("facd")
    if isinstance(value, Mapping):
        if value.get("enabled") is False:
            return "baseline"
        value = value.get("mode") or value.get("components") or "full"
    elif value is None:
        value = actor_options.get("facd_mode")
        if value is None:
            value = actor_options.get("components", "full")
    if isinstance(value, Sequence) and not isinstance(value, str):
        disabled = {"", "none", "off", "disabled", "false", "baseline"}
        normalized_components = [
            str(component).strip().lower()
            for component in value
            if str(component).strip().lower() not in disabled
        ]
        if not normalized_components:
            return "baseline"
        order = {"filter": 0, "padding": 1, "contrast": 2}
        normalized_components = sorted(
            set(normalized_components), key=lambda item: order.get(item, 99)
        )
        if normalized_components == ["filter", "padding", "contrast"]:
            return _full_facd_condition(actor_options, explicit_preset=False)
        return "+".join(normalized_components)
    normalized = str(value).strip().lower()
    if normalized in {"", "none", "off", "disabled", "false", "baseline"}:
        return "baseline"
    if normalized == "full":
        return _full_facd_condition(actor_options, explicit_preset=True)
    return normalized


def _full_facd_condition(actor_options: Mapping[str, Any], *, explicit_preset: bool) -> str:
    """Label only the paper's exact all-component configuration as ``full``."""

    try:
        alpha = float(actor_options.get("alpha", 1.0))
    except (TypeError, ValueError):
        alpha = float("nan")
    try:
        minimum_fields = int(actor_options.get("minimum_non_pa_fields", _PAPER_FACD_MINIMUM_FIELDS))
    except (TypeError, ValueError):
        minimum_fields = -1
    classifier_model = str(actor_options.get("classifier_model", _PAPER_FACD_CLASSIFIER))
    deviations: list[str] = []
    if alpha != 1.0:
        deviations.append(f"alpha={alpha:g}")
    if minimum_fields != _PAPER_FACD_MINIMUM_FIELDS:
        deviations.append(f"min_fields={minimum_fields}")
    if classifier_model != _PAPER_FACD_CLASSIFIER:
        deviations.append(f"classifier={classifier_model}")
    if not deviations:
        return "full"
    base = "full" if explicit_preset else "filter+padding+contrast"
    return f"{base}@{','.join(deviations)}"


def _speaker_slots(actors: Sequence[Mapping[str, Any]]) -> list[JsonObject]:
    """Assign stable, order-derived speaker IDs without using display names."""

    slots: list[JsonObject] = []
    for index, actor_record in enumerate(actors, 1):
        speaker_id = f"actor-{index}"
        provided_id = actor_record.get("speaker_id")
        if provided_id is not None and provided_id != speaker_id:
            raise ValueError(
                f"CoSER actor slot {index} has speaker_id {provided_id!r}; expected {speaker_id!r}"
            )
        name = str(actor_record.get("name", ""))
        if not name.strip():
            raise ValueError(f"CoSER actor slot {index} has no display name")
        slots.append(
            {
                "speaker_id": speaker_id,
                "name": name,
                "actor": actor_record,
            }
        )
    return slots


def _actor_by_speaker_id(actors: Sequence[Mapping[str, Any]], speaker_id: str) -> Mapping[str, Any]:
    """Resolve an actor from its stable ordered slot ID."""

    for slot in _speaker_slots(actors):
        if slot["speaker_id"] == speaker_id:
            return slot["actor"]
    raise KeyError(speaker_id)


def _facd_profile_semantics(value: Any, *, context: str) -> JsonObject:
    """Serialize one FACD profile transform without retaining runtime objects."""

    profile = getattr(value, "profile", None) if is_dataclass(value) else value
    if not isinstance(profile, Mapping):
        raise TypeError(f"{context} must be a profile mapping or profile-transform dataclass")
    return {
        "transform": semantic_json_value(value, context=context),
        # Profile insertion order changes the exact JSON injected into the
        # negative branch, so bind the rendered representation as well.
        "rendered_profile": json.dumps(profile, ensure_ascii=False, indent=2),
    }


def _semantic_actor_options(
    actor_options: Mapping[str, Any] | None,
    actors: Sequence[Mapping[str, Any]],
) -> JsonObject:
    """Return only serializable FACD options that affect this actor trio."""

    if actor_options is None:
        return {}
    normalized: JsonObject = {}
    for key, value in actor_options.items():
        if not isinstance(key, str):
            raise TypeError("actor_options keys must be strings")
        if key in {"negative_profile", "filtered_profile"}:
            normalized[key] = _facd_profile_semantics(value, context=f"actor_options.{key}")
            continue
        if key == "negative_profiles":
            if not isinstance(value, Mapping):
                raise TypeError("actor_options.negative_profiles must be a mapping")
            selected: list[JsonObject] = []
            for slot, actor_record in enumerate(actors):
                profile_id = str(actor_record.get("profile_id", "")).strip()
                if not profile_id:
                    raise ValueError(f"CoSER actor slot {slot} has no profile_id")
                if profile_id not in value:
                    selected.append({"profile_id": profile_id, "missing": True})
                    continue
                selected.append(
                    {
                        "profile_id": profile_id,
                        "value": _facd_profile_semantics(
                            value[profile_id],
                            context=f"actor_options.negative_profiles.{profile_id}",
                        ),
                    }
                )
            normalized[key] = selected
            continue
        normalized[key] = semantic_json_value(value, context=f"actor_options.{key}")
    return normalized


def _coser_generation_input_fingerprint(
    sample: Mapping[str, Any],
    *,
    config: CoSERRunConfig,
    actor_options: Mapping[str, Any] | None,
) -> str:
    """Fingerprint every external value and prompt contract for one simulation."""

    actors = sample.get("actors")
    if not isinstance(actors, Sequence) or isinstance(actors, (str, bytes)) or len(actors) != 3:
        raise ValueError("CoSER generation input requires exactly three actors")
    if not all(isinstance(actor_record, Mapping) for actor_record in actors):
        raise ValueError("CoSER generation actors must be objects")
    typed_actors = list(actors)
    slots = _speaker_slots(typed_actors)
    actor_speakers = [
        {"speaker_id": str(slot["speaker_id"]), "name": str(slot["name"])} for slot in slots
    ]
    actors_with_speaker_ids = [
        {**dict(slot["actor"]), "speaker_id": str(slot["speaker_id"])} for slot in slots
    ]
    scenario = str(sample.get("scenario", ""))
    if not scenario.strip():
        raise ValueError("CoSER generation input requires a non-empty scenario")
    group_id = str(sample.get("group_id", ""))
    if not group_id.strip():
        raise ValueError("CoSER generation input requires a non-empty group_id")
    speaker_labels = {
        **{str(slot["speaker_id"]): str(slot["name"]) for slot in slots},
        ENVIRONMENT_ID: ENVIRONMENT,
    }
    prompt_boundary = {
        "actors": [
            actor_messages(
                actor=actor_record,
                actor_id=str(slots[slot]["speaker_id"]),
                other_speakers=[
                    speaker
                    for other_slot, speaker in enumerate(actor_speakers)
                    if other_slot != slot
                ],
                group_id=group_id,
                scenario=scenario,
                transcript=_TRANSCRIPT_BOUNDARY,
                other_actors=actors_with_speaker_ids,
                include_thoughts=config.include_thoughts,
            )
            for slot, actor_record in enumerate(typed_actors)
        ],
        "environment": environment_messages(
            scenario=scenario,
            actor_speakers=actor_speakers,
            transcript=_TRANSCRIPT_BOUNDARY,
        ),
        "nsp": [
            {
                "current_speaker_id": speaker_id,
                "may_end": may_end,
                "messages": nsp_messages(
                    scenario=scenario,
                    speaker_labels=speaker_labels,
                    current_speaker_id=speaker_id,
                    transcript=_TRANSCRIPT_BOUNDARY,
                    may_end=may_end,
                ),
            }
            for speaker_id in speaker_labels
            for may_end in (False, True)
        ],
    }
    raw_conditions = sample.get("conditions")
    prepared_conditions = (
        {key: value for key, value in raw_conditions.items() if key != "facd"}
        if isinstance(raw_conditions, Mapping)
        else raw_conditions
    )
    return generation_input_fingerprint(
        "coser.run.session",
        {
            "prepared": {
                "sample_id": sample.get("sample_id"),
                "pair_id": sample.get("pair_id"),
                "group_id": group_id,
                "base_group_id": sample.get("base_group_id"),
                "scenario_index": sample.get("scenario_index"),
                "scenario_type": sample.get("scenario_type"),
                "scenario": scenario,
                "actors": [
                    {
                        "speaker_id": slot["speaker_id"],
                        "profile_id": slot["actor"].get("profile_id"),
                        "base_profile_id": slot["actor"].get("base_profile_id"),
                        "name": slot["name"],
                        "profile": semantic_json_value(
                            slot["actor"].get("profile"),
                            context=f"prepared.actors[{index}].profile",
                        ),
                        "conditions": semantic_json_value(
                            slot["actor"].get("conditions"),
                            context=f"prepared.actors[{index}].conditions",
                        ),
                    }
                    for index, slot in enumerate(slots)
                ],
                "conditions_without_facd": semantic_json_value(
                    prepared_conditions,
                    context="prepared.conditions",
                ),
            },
            "prompt_boundary": prompt_boundary,
            "generation_protocol": {
                "version": _GENERATION_PROTOCOL,
                "persistent_agent_histories": True,
                "private_thought_visibility": "speaker-only",
                "nsp_event_after_every_generated_turn": True,
            },
            "config": semantic_json_value(asdict(config), context="CoSERRunConfig"),
            "actor_options": _semantic_actor_options(actor_options, typed_actors),
        },
    )


def _generation_config(config: CoSERRunConfig) -> JsonObject:
    """Return treatment-independent generation settings used for score pooling."""

    return {
        "max_turns": config.max_turns,
        "min_turns": config.min_turns,
        "actor_max_tokens": config.actor_max_tokens,
        "helper_max_tokens": config.helper_max_tokens,
        "temperature": config.temperature,
        "max_attempts": config.max_attempts,
        "include_thoughts": config.include_thoughts,
    }


def _completed_responses(path: str | Path) -> dict[str, JsonObject]:
    """Load latest successful simulations and verify their paired-unit inputs."""

    latest: dict[str, JsonObject] = {}
    for line_number, record in enumerate(iter_jsonl(path), 1):
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"CoSER response line {line_number} has no sample_id")
        latest[sample_id] = record

    completed: dict[str, JsonObject] = {}
    for sample_id, record in latest.items():
        if record.get("status") != "ok":
            continue
        validate_trajectory_record(record)
        fingerprint = coser_pair_fingerprint(record)
        validate_stored_fingerprint(
            record,
            fingerprint,
            context=f"successful CoSER response {sample_id!r}",
        )
        completed[sample_id] = record
    return completed


def run_coser(
    prepared_path: str | Path,
    output_path: str | Path,
    *,
    actor: TextGenerator,
    nsp: TextGenerator,
    environment: TextGenerator,
    config: CoSERRunConfig | None = None,
    actor_options: Mapping[str, Any] | None = None,
    actor_result_hook: ActorResultHook | None = None,
    profile_manifest: str | Path | None = None,
    group_mapping: str | Path | None = None,
    dataset_version: str | None = None,
    profile_root: str | Path | None = None,
) -> CoSERRunSummary:
    """Simulate each prepared sample and append one result per JSONL line.

    Resume operates at sample granularity: successful sample IDs are skipped;
    a previous error record is retried and superseded by its later line.
    ``actor_options`` is passed only to character actors.  Supplying
    ``profile_manifest`` and ``group_mapping`` additionally binds every
    prepared actor and session identifier to the selected dataset before the
    first model call or response append.
    """

    config = config or CoSERRunConfig()
    prepared_samples = (
        validate_coser_prepared(
            prepared_path,
            profile_manifest=profile_manifest,
            group_mapping=group_mapping,
            dataset_version=dataset_version,
            profile_root=profile_root,
        )
        if profile_manifest is not None
        else [sample for sample in iter_jsonl(prepared_path) if sample.get("status") == "ok"]
    )
    completed = _completed_responses(output_path)
    # Pretty JSON files are derived views. Recreate any missing/tampered view
    # during resume without repeating a model request.
    for completed_record in completed.values():
        write_readable_trajectory(completed_record, output_path)
    prepared_ids = [str(sample.get("sample_id", "")) for sample in prepared_samples]
    if any(not sample_id for sample_id in prepared_ids):
        raise ValueError("Successful prepared CoSER rows must have non-empty sample IDs")
    if len(prepared_ids) != len(set(prepared_ids)):
        raise ValueError("Prepared CoSER input contains duplicate successful sample IDs")
    stale_completed = sorted(set(completed) - set(prepared_ids))
    if stale_completed:
        raise ValueError(
            "CoSER resume selection collision: successful output rows are absent from "
            f"the current prepared selection: {stale_completed}"
        )
    pair_fingerprints: dict[str, str] = {}
    generation_fingerprints: dict[str, str] = {}
    # Validate every prepared/cache pair before entering the generation loop.
    # Otherwise a missing early sample could be appended before a stale later
    # cache row is discovered, leaving a mixed-provenance response file.
    for sample in prepared_samples:
        sample_id = str(sample["sample_id"])
        pair_fingerprint = coser_pair_fingerprint(sample)
        validate_stored_fingerprint(
            sample,
            pair_fingerprint,
            context=f"prepared CoSER sample {sample_id!r}",
        )
        actors = sample.get("actors")
        if not isinstance(actors, list) or len(actors) != 3:
            raise ValueError(f"CoSER sample {sample_id} must contain exactly 3 actors")
        generation_fingerprint = _coser_generation_input_fingerprint(
            sample,
            config=config,
            actor_options=actor_options,
        )
        pair_fingerprints[sample_id] = pair_fingerprint
        generation_fingerprints[sample_id] = generation_fingerprint
        previous = completed.get(sample_id)
        if previous is not None:
            if previous["pair_fingerprint"] != pair_fingerprint:
                raise ValueError(
                    f"CoSER resume collision for {sample_id!r}: scenario/profile unit changed"
                )
            validate_stored_generation_input_fingerprint(
                previous,
                _coser_generation_input_fingerprint(
                    previous,
                    config=config,
                    actor_options=actor_options,
                ),
                context=f"successful CoSER response {sample_id!r}",
            )
            validate_stored_generation_input_fingerprint(
                previous,
                generation_fingerprint,
                context=f"CoSER resume candidate {sample_id!r}",
            )
            validate_stored_response_artifact_fingerprint(
                previous,
                namespace=COSER_RESPONSE_ARTIFACT_NAMESPACE,
                context=f"successful CoSER response {sample_id!r}",
            )

    written = skipped = failed = 0
    for sample in prepared_samples:
        sample_id = str(sample["sample_id"])
        pair_fingerprint = pair_fingerprints[sample_id]
        generation_fingerprint = generation_fingerprints[sample_id]
        actors = sample.get("actors")
        if not isinstance(actors, list) or len(actors) != 3:
            raise ValueError(f"CoSER sample {sample_id} must contain exactly 3 actors")
        if sample_id in completed:
            skipped += 1
            continue
        slots = _speaker_slots(actors)
        actor_speakers = [
            {"speaker_id": str(slot["speaker_id"]), "name": str(slot["name"])} for slot in slots
        ]
        speaker_labels = {
            **{str(slot["speaker_id"]): str(slot["name"]) for slot in slots},
            ENVIRONMENT_ID: ENVIRONMENT,
        }
        allowed_speaker_ids = list(speaker_labels)
        current_speaker_id = "actor-1"
        actors_with_speaker_ids = [
            {**dict(slot["actor"]), "speaker_id": str(slot["speaker_id"])} for slot in slots
        ]
        agent_states: dict[str, _AgentState] = {}
        agent_initialization: JsonObject = {}
        for slot_index, slot in enumerate(slots):
            speaker_id = str(slot["speaker_id"])
            initial_messages = actor_messages(
                actor=slot["actor"],
                actor_id=speaker_id,
                other_speakers=[
                    speaker
                    for other_index, speaker in enumerate(actor_speakers)
                    if other_index != slot_index
                ],
                group_id=str(sample["group_id"]),
                scenario=str(sample["scenario"]),
                other_actors=actors_with_speaker_ids,
                include_thoughts=config.include_thoughts,
            )
            agent_states[speaker_id] = _AgentState(initial_messages)
            agent_initialization[speaker_id] = {
                "kind": "actor",
                "speaker_id": speaker_id,
                "speaker": str(slot["name"]),
                "profile_id": slot["actor"].get("profile_id"),
                "messages": agent_states[speaker_id].snapshot(),
            }
        environment_initial = environment_messages(
            scenario=str(sample["scenario"]),
            actor_speakers=actor_speakers,
        )
        agent_states[ENVIRONMENT_ID] = _AgentState(environment_initial)
        agent_initialization[ENVIRONMENT_ID] = {
            "kind": "environment",
            "speaker_id": ENVIRONMENT_ID,
            "speaker": ENVIRONMENT,
            "messages": agent_states[ENVIRONMENT_ID].snapshot(),
        }
        nsp_initial = nsp_initial_messages(
            scenario=str(sample["scenario"]),
            speaker_labels=speaker_labels,
        )
        agent_states["nsp"] = _AgentState(nsp_initial)
        agent_initialization["nsp"] = {
            "kind": "nsp",
            "speaker_id": "nsp",
            "speaker": "NSP",
            "messages": agent_states["nsp"].snapshot(),
        }
        turns: list[JsonObject] = []
        trajectory: list[JsonObject] = []
        simulation: list[JsonObject] = []
        errors: list[JsonObject] = []
        fatal_error = False
        termination_reason = "max_turns"
        nsp_calls = 0

        for turn_index in range(config.max_turns):
            metadata = {
                "benchmark": "coser",
                "stage": (
                    "run.actor" if current_speaker_id != ENVIRONMENT_ID else "run.environment"
                ),
                "sample_id": sample_id,
                "turn_index": turn_index,
                "speaker_id": current_speaker_id,
                "speaker": speaker_labels[current_speaker_id],
            }
            input_messages = agent_states[current_speaker_id].snapshot()
            if current_speaker_id == ENVIRONMENT_ID:
                response = call_text(
                    environment,
                    input_messages,
                    model=config.environment_model,
                    temperature=config.temperature,
                    max_tokens=config.helper_max_tokens,
                    metadata=metadata,
                    max_attempts=config.max_attempts,
                )
                kind = "environment"
            else:
                actor_record = _actor_by_speaker_id(actors, current_speaker_id)
                response = call_text(
                    actor,
                    input_messages,
                    model=config.actor_model,
                    temperature=config.temperature,
                    max_tokens=config.actor_max_tokens,
                    metadata={
                        **metadata,
                        "profile_id": actor_record.get("profile_id"),
                    },
                    actor_options=actor_options,
                    max_attempts=config.max_attempts,
                )
                kind = "actor"

            event_errors = error_dicts(response.errors, stage=str(metadata["stage"]))
            errors.extend(event_errors)
            if not response.ok:
                fatal_error = True
                termination_reason = "generation_error"
                break
            raw_content = str(response.text)
            prefixed_content = add_speaker_name(
                raw_content,
                speaker_labels[current_speaker_id],
            )
            public_content = remove_inner_thoughts(prefixed_content)
            private_history_content = _history_content(
                raw_content,
                speaker_labels[current_speaker_id],
                current_speaker_id,
            )
            # Strip private annotations before adding the bracketed stable ID;
            # otherwise the legacy thought filter would erase the ID itself.
            public_history_content = _history_content(
                remove_inner_thoughts(raw_content),
                speaker_labels[current_speaker_id],
                current_speaker_id,
            )
            turn: JsonObject = {
                "turn_index": turn_index,
                "speaker_id": current_speaker_id,
                "speaker": speaker_labels[current_speaker_id],
                "kind": kind,
                # Keep the historical compact projection for existing scorers.
                "content": raw_content,
                "public_content": remove_inner_thoughts(raw_content),
            }
            speaker_event: JsonObject = {
                "event_index": len(trajectory),
                "turn_index": turn_index,
                "speaker_id": current_speaker_id,
                "speaker": speaker_labels[current_speaker_id],
                "kind": kind,
                "status": "ok",
                "input_messages": input_messages,
                "raw_content": raw_content,
                "content": prefixed_content,
                "public_content": public_content,
                "errors": event_errors,
            }
            if kind == "actor" and actor_result_hook is not None:
                try:
                    hook_value = actor_result_hook(
                        raw_content,
                        {
                            "sample": sample,
                            "turn_index": turn_index,
                            "speaker_id": current_speaker_id,
                            "speaker": speaker_labels[current_speaker_id],
                            "actor_options": actor_options,
                        },
                    )
                    if hook_value is not None:
                        turn["actor_result"] = dict(hook_value)
                        speaker_event["actor_result"] = dict(hook_value)
                except Exception as error:
                    hook_error = {
                        "stage": "run.actor_result_hook",
                        "attempt": 1,
                        "error_type": type(error).__name__,
                        "message": safe_error_message(error),
                    }
                    errors.append(hook_error)
                    speaker_event["errors"].append(hook_error)
            turns.append(turn)
            trajectory.append(speaker_event)
            simulation.append(
                {"role": speaker_labels[current_speaker_id], "content": prefixed_content}
            )

            # The speaking agent retains its private thought as an assistant
            # message. Every other character, Environment, and NSP receives
            # only the public projection as a user observation.
            for agent_id, state in agent_states.items():
                state.update(
                    "assistant" if agent_id == current_speaker_id else "user",
                    (
                        private_history_content
                        if agent_id == current_speaker_id
                        else public_history_content
                    ),
                )

            may_end = turn_index + 1 >= config.min_turns
            nsp_state = agent_states["nsp"]
            nsp_state.update(
                "user",
                nsp_instruction(
                    current_speaker_id=current_speaker_id,
                    speaker_labels=speaker_labels,
                    may_end=may_end,
                ),
            )
            nsp_input_messages = nsp_state.snapshot()
            nsp_call = call_json(
                nsp,
                nsp_input_messages,
                _next_speaker_parser(set(allowed_speaker_ids)),
                model=config.nsp_model,
                temperature=0.0,
                max_tokens=config.helper_max_tokens,
                metadata={
                    "benchmark": "coser",
                    "stage": "run.nsp",
                    "sample_id": sample_id,
                    "turn_index": turn_index,
                },
                max_attempts=config.max_attempts,
            )
            nsp_calls += 1
            nsp_errors = error_dicts(nsp_call.errors, stage="run.nsp")
            errors.extend(nsp_errors)
            proposed = str(nsp_call.value) if nsp_call.ok else None
            selected = proposed
            selection_source = "model"
            fallback_reason: str | None = None
            if selected is None:
                selection_source = "fallback"
                fallback_reason = "invalid_nsp_output"
                selected = _fallback_speaker(
                    allowed_speaker_ids,
                    current_speaker_id,
                    turn_index,
                )
            elif selected == END_CHAT and not may_end:
                selection_source = "fallback"
                fallback_reason = "end_before_min_turns"
                selected = _fallback_speaker(
                    allowed_speaker_ids,
                    current_speaker_id,
                    turn_index,
                )
            elif selected == current_speaker_id:
                selection_source = "fallback"
                fallback_reason = "same_speaker"
                selected = _fallback_speaker(
                    allowed_speaker_ids,
                    current_speaker_id,
                    turn_index,
                )

            if proposed == END_CHAT:
                proposed_content = END_CHAT
            elif proposed in speaker_labels:
                proposed_content = speaker_labels[str(proposed)]
            elif nsp_call.raw_text:
                proposed_content = nsp_call.raw_text
            else:
                proposed_content = "<INVALID>"
            # Retain the exact predictor completion in its private history.
            # ``content`` below remains the normalized legacy projection.
            nsp_state.update("assistant", nsp_call.raw_text or proposed_content)
            nsp_event: JsonObject = {
                "event_index": len(trajectory),
                "turn_index": turn_index,
                "speaker_id": "nsp",
                "speaker": "NSP",
                "kind": "nsp",
                "status": "ok" if nsp_call.ok else "fallback",
                "input_messages": nsp_input_messages,
                "raw_content": nsp_call.raw_text,
                "content": proposed_content,
                "proposed_next_speaker_id": proposed,
                "selected_next_speaker_id": selected,
                "selected_next_speaker": (
                    END_CHAT if selected == END_CHAT else speaker_labels[str(selected)]
                ),
                "selection_source": selection_source,
                "fallback_reason": fallback_reason,
                "may_end": may_end,
                "errors": nsp_errors,
            }
            trajectory.append(nsp_event)
            simulation.append({"role": "NSP", "content": proposed_content})
            turn["next_speaker_id"] = selected
            turn["next_speaker"] = (
                END_CHAT if selected == END_CHAT else speaker_labels[str(selected)]
            )
            if selected == END_CHAT:
                termination_reason = "end_chat"
                break
            current_speaker_id = str(selected)

        facd = _facd_condition(actor_options)
        conditions = conditions_with_defaults(sample.get("conditions"), facd=facd)
        record: JsonObject = {
            "schema_version": 2,
            "benchmark": "coser",
            "sample_id": sample_id,
            "pair_id": sample["pair_id"],
            "pair_fingerprint": pair_fingerprint,
            "generation_input_fingerprint": generation_fingerprint,
            "group_id": sample["group_id"],
            "base_group_id": sample.get("base_group_id", sample["group_id"]),
            "scenario_index": sample.get("scenario_index"),
            "scenario_type": sample.get("scenario_type"),
            "scenario": sample["scenario"],
            "plot_summary": sample.get("plot_summary", ""),
            # Legacy context keys keep historical trajectory readers usable.
            # Stable IDs and the canonical structured actors below remain the
            # authoritative identity representation.
            "book_title": sample.get(
                "book_title",
                sample.get("base_group_id", sample["group_id"]),
            ),
            "i_p": sample.get("i_p", sample.get("scenario_index")),
            "i_c": sample.get("i_c", sample.get("scenario_index")),
            "circumstance": semantic_json_value(sample, context="circumstance"),
            "involved_character_profiles": {
                str(actor_record["name"]): json.dumps(
                    actor_record["profile"],
                    ensure_ascii=False,
                    indent=2,
                )
                for actor_record in actors
            },
            "actors": [
                {**dict(actor_record), "speaker_id": f"actor-{index}"}
                for index, actor_record in enumerate(actors, 1)
            ],
            "trajectory_schema": _TRAJECTORY_SCHEMA,
            "agent_initialization": agent_initialization,
            "trajectory": trajectory,
            # Exact two-key projection consumed by legacy trajectory tooling.
            "simulation": simulation,
            # Compact non-NSP projection retained for scoring compatibility.
            "turns": turns,
            "termination": {
                "reason": termination_reason,
                "generated_turns": len(turns),
                "nsp_calls": nsp_calls,
                "max_turns": config.max_turns,
            },
            "conditions": conditions,
            "models": {
                "actor": config.actor_model,
                "nsp": config.nsp_model,
                "environment": config.environment_model,
            },
            "backends": {
                "actor": config.actor_backend,
                "nsp": config.nsp_backend,
                "environment": config.environment_backend,
            },
            "generation_config": _generation_config(config),
            "facd": {
                "condition": facd,
                "actor_hook_enabled": actor_result_hook is not None,
                "actor_options": _semantic_actor_options(actor_options, actors),
            },
            "errors": errors,
            "status": "error" if fatal_error else "ok",
        }
        record["response_artifact_fingerprint"] = (
            response_artifact_fingerprint(COSER_RESPONSE_ARTIFACT_NAMESPACE, record)
            if not fatal_error
            else None
        )
        validate_trajectory_record(record)
        append_jsonl(output_path, record)
        write_readable_trajectory(record, output_path)
        if fatal_error:
            failed += 1
        else:
            written += 1

    return CoSERRunSummary(written, skipped, failed)
