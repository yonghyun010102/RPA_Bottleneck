"""Regression contracts for the paper-faithful CoSER trajectory format."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmarks.coser.run import CoSERRunConfig, run_coser
from benchmarks.coser.score import _transcript as score_transcript
from benchmarks.coser.trajectory import readable_trajectory_path
from benchmarks.pairing import coser_pair_fingerprint
from benchmarks.protocols import iter_jsonl


class CapturingGenerator:
    """Return deterministic responses while retaining exact message histories."""

    def __init__(
        self,
        responses: str | Sequence[str] | Callable[..., str],
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self._constant = responses if isinstance(responses, str) else None
        self._callback = responses if callable(responses) else None
        self._responses = (
            iter(responses) if not isinstance(responses, str) and not callable(responses) else None
        )

    def __call__(
        self,
        messages: Sequence[Mapping[str, str]],
        **kwargs: Any,
    ) -> str:
        copied_messages = [dict(message) for message in messages]
        self.calls.append({"messages": copied_messages, **kwargs})
        if self._callback is not None:
            return self._callback(messages=copied_messages, **kwargs)
        if self._responses is not None:
            return next(self._responses)
        assert self._constant is not None
        return self._constant


def _profile(profile_id: str, name: str) -> dict[str, Any]:
    return {
        "profile_id": profile_id,
        "base_profile_id": f"base-{profile_id}",
        "name": name,
        "profile": {
            "Personal Attributes": {"Name": name},
            "Personality Traits": {"Character": {"Positive Traits": "steadfast"}},
        },
        "conditions": {
            "familiarity": "known",
            "disposition": "moral",
            "structure": "structured",
        },
    }


def _sample() -> dict[str, Any]:
    sample: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": "coser",
        "sample_id": "coser:test-group:baseline:0",
        "pair_id": "coser:test-base-group:0",
        "group_id": "test-group",
        "base_group_id": "test-base-group",
        "scenario_index": 0,
        "scenario_type": "normal",
        "scenario": "Alpha, Beta, and Gamma meet beside a locked archive.",
        "actors": [
            _profile("p1", "Alpha"),
            _profile("p2", "Beta"),
            _profile("p3", "Gamma"),
        ],
        "conditions": {
            "familiarity": "known",
            "disposition": "moral",
            "structure": "structured",
            "facd": "baseline",
        },
        "status": "ok",
    }
    sample["pair_fingerprint"] = coser_pair_fingerprint(sample)
    return sample


def _write_prepared(path: Path) -> None:
    path.write_text(json.dumps(_sample(), ensure_ascii=False) + "\n", encoding="utf-8")


def _config(**overrides: Any) -> CoSERRunConfig:
    values: dict[str, Any] = {
        "actor_model": "actor-model",
        "nsp_model": "nsp-model",
        "environment_model": "environment-model",
        "actor_backend": "fake",
        "nsp_backend": "fake",
        "environment_backend": "fake",
        "max_turns": 1,
        "min_turns": 1,
        "max_attempts": 1,
    }
    values.update(overrides)
    return CoSERRunConfig(**values)


def _message_text(call: Mapping[str, Any], *, role: str | None = None) -> str:
    messages = call["messages"]
    return "\n".join(
        str(message["content"]) for message in messages if role is None or message["role"] == role
    )


def _single_record(path: Path) -> dict[str, Any]:
    return next(iter(iter_jsonl(path)))


def test_default_actor_prompt_requests_speech_and_action_without_private_thoughts(
    tmp_path: Path,
) -> None:
    """The public default must not silently re-enable the legacy thought channel."""

    prepared = tmp_path / "prepared.jsonl"
    output = tmp_path / "responses.jsonl"
    _write_prepared(prepared)
    actor = CapturingGenerator("I found the key. (holds it up)")
    nsp = CapturingGenerator('{"next_speaker":"<END CHAT>"}')
    environment = CapturingGenerator("The archive door clicks open.")

    assert CoSERRunConfig().include_thoughts is False
    summary = run_coser(
        prepared,
        output,
        actor=actor,
        nsp=nsp,
        environment=environment,
        config=_config(),
    )

    assert summary.written == 1
    system_prompt = actor.calls[0]["messages"][0]["content"].lower()
    assert "speech" in system_prompt
    assert "visible action" in system_prompt
    assert "do not include private thoughts" in system_prompt
    assert "[thought" not in system_prompt
    assert "information about the other characters" in system_prompt
    assert "beta" in system_prompt and "gamma" in system_prompt


def test_thought_mode_keeps_stateful_private_and_public_agent_histories(
    tmp_path: Path,
) -> None:
    """Only the originating actor may receive its bracketed thought on later turns."""

    prepared = tmp_path / "prepared.jsonl"
    output = tmp_path / "responses.jsonl"
    _write_prepared(prepared)
    actor_outputs = {
        ("actor-1", 0): "[alpha-private] I found a way in. (points to the lock)",
        ("actor-2", 2): "[beta-private] Then I will follow. (nods)",
        ("actor-1", 3): "[alpha-new-private] Stay close. (opens the door)",
    }

    def actor_response(**kwargs: Any) -> str:
        metadata = kwargs["metadata"]
        return actor_outputs[(metadata["speaker_id"], metadata["turn_index"])]

    actor = CapturingGenerator(actor_response)
    environment = CapturingGenerator("A warning bell rings beyond the door.")
    nsp = CapturingGenerator(
        [
            '{"next_speaker":"environment"}',
            '{"next_speaker":"actor-2"}',
            '{"next_speaker":"actor-1"}',
            '{"next_speaker":"<END CHAT>"}',
        ]
    )

    summary = run_coser(
        prepared,
        output,
        actor=actor,
        nsp=nsp,
        environment=environment,
        config=_config(max_turns=4, min_turns=4, include_thoughts=True),
    )

    assert summary.written == 1
    actor_1_calls = [call for call in actor.calls if call["metadata"]["speaker_id"] == "actor-1"]
    actor_2_call = next(call for call in actor.calls if call["metadata"]["speaker_id"] == "actor-2")
    assert len(actor_1_calls) == 2

    # Every participant starts with its own persistent system/user history.
    for first_call in (actor_1_calls[0], actor_2_call, environment.calls[0], nsp.calls[0]):
        assert [message["role"] for message in first_call["messages"][:2]] == [
            "system",
            "user",
        ]
        assert "Conversation Start" in first_call["messages"][1]["content"]

    # Alpha sees its own full earlier generation as an assistant message.
    alpha_second = actor_1_calls[1]
    assert "alpha-private" in _message_text(alpha_second, role="assistant")
    assert "beta-private" not in _message_text(alpha_second)
    assert "Then I will follow." in _message_text(alpha_second, role="user")

    # Other actors and the environment receive only Alpha's public speech/action.
    for observer_call in (actor_2_call, environment.calls[0]):
        assert "alpha-private" not in _message_text(observer_call)
        assert "I found a way in." in _message_text(observer_call, role="user")

    # NSP receives public role-play events and retains its own decisions as assistant turns.
    assert all("private" not in _message_text(call) for call in nsp.calls)
    assert any(
        message["role"] == "assistant" and '"next_speaker":"environment"' in message["content"]
        for message in nsp.calls[1]["messages"]
    )
    assert all('"next_speaker"' not in _message_text(call) for call in actor.calls)
    assert '"next_speaker"' not in _message_text(environment.calls[0])


def test_schema_v2_trajectory_alternates_nsp_and_projects_legacy_simulation(
    tmp_path: Path,
) -> None:
    """The canonical row stores every generated event and every NSP decision in order."""

    prepared = tmp_path / "prepared.jsonl"
    output = tmp_path / "responses.jsonl"
    _write_prepared(prepared)
    actor_outputs = {
        ("actor-1", 0): "[alpha-private] I found a way in. (points)",
        ("actor-2", 2): "[beta-private] I am ready. (steps forward)",
        ("actor-1", 3): "[alpha-new-private] We move now. (opens the door)",
    }
    actor = CapturingGenerator(
        lambda **kwargs: actor_outputs[
            (kwargs["metadata"]["speaker_id"], kwargs["metadata"]["turn_index"])
        ]
    )
    environment = CapturingGenerator("A warning bell rings.")
    nsp_raw = [
        '{"next_speaker":"environment"}',
        '{"next_speaker":"actor-2"}',
        '{"next_speaker":"actor-1"}',
        '{"next_speaker":"<END CHAT>"}',
    ]
    nsp = CapturingGenerator(nsp_raw)

    run_coser(
        prepared,
        output,
        actor=actor,
        nsp=nsp,
        environment=environment,
        config=_config(max_turns=4, min_turns=4, include_thoughts=True),
    )
    record = _single_record(output)
    readable_path = readable_trajectory_path(output, str(record["sample_id"]))

    assert record["schema_version"] == 2
    assert readable_path.is_file()
    assert json.loads(readable_path.read_text(encoding="utf-8")) == record
    assert '\n  "' in readable_path.read_text(encoding="utf-8")
    assert record["book_title"] == "test-base-group"
    assert record["i_p"] == 0 and record["i_c"] == 0
    assert record["circumstance"]["sample_id"] == _sample()["sample_id"]
    assert set(record["involved_character_profiles"]) == {"Alpha", "Beta", "Gamma"}
    trajectory = record["trajectory"]
    assert [event["kind"] for event in trajectory] == [
        "actor",
        "nsp",
        "environment",
        "nsp",
        "actor",
        "nsp",
        "actor",
        "nsp",
    ]
    assert [event["event_index"] for event in trajectory] == list(range(8))
    assert [event["turn_index"] for event in trajectory] == [0, 0, 1, 1, 2, 2, 3, 3]

    generated_events = trajectory[::2]
    nsp_events = trajectory[1::2]
    assert [event["speaker_id"] for event in generated_events] == [
        "actor-1",
        "environment",
        "actor-2",
        "actor-1",
    ]
    assert all(
        {
            "event_index",
            "turn_index",
            "kind",
            "speaker_id",
            "speaker",
            "raw_content",
            "content",
            "public_content",
            "input_messages",
        }
        <= event.keys()
        for event in generated_events
    )
    assert generated_events[0]["raw_content"] == actor_outputs[("actor-1", 0)]
    assert generated_events[0]["content"].startswith("Alpha: ")
    assert generated_events[0]["content"].endswith(actor_outputs[("actor-1", 0)])
    assert "alpha-private" not in generated_events[0]["public_content"]
    assert generated_events[0]["input_messages"] == actor.calls[0]["messages"]

    assert all(event["kind"] == "nsp" for event in nsp_events)
    assert all(event["speaker_id"] == "nsp" and event["speaker"] == "NSP" for event in nsp_events)
    assert [event["raw_content"] for event in nsp_events] == nsp_raw
    assert [event["content"] for event in nsp_events] == [
        "Environment",
        "Beta",
        "Alpha",
        "<END CHAT>",
    ]
    assert [event["selected_next_speaker_id"] for event in nsp_events] == [
        "environment",
        "actor-2",
        "actor-1",
        "<END CHAT>",
    ]
    assert [event["selected_next_speaker"] for event in nsp_events] == [
        "Environment",
        "Beta",
        "Alpha",
        "<END CHAT>",
    ]
    assert all(event["selection_source"] == "model" for event in nsp_events)
    assert all(event["fallback_reason"] is None for event in nsp_events)
    assert [event["may_end"] for event in nsp_events] == [False, False, False, True]
    assert all(event["errors"] == [] for event in nsp_events)
    assert all(
        event["input_messages"] == call["messages"]
        for event, call in zip(nsp_events, nsp.calls, strict=True)
    )

    # ``simulation`` is the exact historical CoSER projection, including NSP rows.
    assert record["simulation"] == [
        {"role": event["speaker"], "content": event["content"]} for event in trajectory
    ]
    assert [turn["kind"] for turn in record["turns"]] == [
        "actor",
        "environment",
        "actor",
        "actor",
    ]
    assert [turn["content"] for turn in record["turns"]] == [
        event["raw_content"] for event in generated_events
    ]
    assert record["termination"] == {
        "reason": "end_chat",
        "generated_turns": 4,
        "nsp_calls": 4,
        "max_turns": 4,
    }


def test_max_turn_termination_keeps_the_final_nsp_event(tmp_path: Path) -> None:
    """The 18-turn cap counts generated turns but never drops the final NSP record."""

    prepared = tmp_path / "prepared.jsonl"
    output = tmp_path / "responses.jsonl"
    _write_prepared(prepared)
    actor = CapturingGenerator("A concise role-play turn. (gestures)")
    nsp = CapturingGenerator(['{"next_speaker":"actor-2"}', '{"next_speaker":"actor-1"}'])
    environment = CapturingGenerator("The light changes.")

    run_coser(
        prepared,
        output,
        actor=actor,
        nsp=nsp,
        environment=environment,
        config=_config(max_turns=2, min_turns=2),
    )
    record = _single_record(output)

    assert len(actor.calls) == 2
    assert len(nsp.calls) == 2
    assert [event["kind"] for event in record["trajectory"]] == [
        "actor",
        "nsp",
        "actor",
        "nsp",
    ]
    assert record["trajectory"][-1]["turn_index"] == 1
    assert record["termination"] == {
        "reason": "max_turns",
        "generated_turns": 2,
        "nsp_calls": 2,
        "max_turns": 2,
    }


def test_paper_budget_persists_all_18_turns_and_18_nsp_events(tmp_path: Path) -> None:
    """A capped paper session is a complete 36-event trajectory."""

    prepared = tmp_path / "prepared.jsonl"
    output = tmp_path / "responses.jsonl"
    _write_prepared(prepared)
    actor = CapturingGenerator("A concise role-play turn. (responds)")
    nsp = CapturingGenerator('{"next_speaker":"actor-2"}')
    environment = CapturingGenerator("The surroundings react.")

    run_coser(
        prepared,
        output,
        actor=actor,
        nsp=nsp,
        environment=environment,
        config=_config(max_turns=18, min_turns=6),
    )
    record = _single_record(output)

    assert len(record["turns"]) == 18
    assert len(record["trajectory"]) == 36
    assert len(record["simulation"]) == 36
    assert len(nsp.calls) == 18
    assert record["termination"] == {
        "reason": "max_turns",
        "generated_turns": 18,
        "nsp_calls": 18,
        "max_turns": 18,
    }


def test_generation_failure_has_explicit_termination_metadata(tmp_path: Path) -> None:
    """A failed generation remains distinguishable from natural or capped completion."""

    prepared = tmp_path / "prepared.jsonl"
    output = tmp_path / "responses.jsonl"
    _write_prepared(prepared)
    actor = CapturingGenerator("")
    nsp = CapturingGenerator('{"next_speaker":"actor-2"}')
    environment = CapturingGenerator("The light changes.")

    summary = run_coser(
        prepared,
        output,
        actor=actor,
        nsp=nsp,
        environment=environment,
        config=_config(max_turns=2, min_turns=1),
    )
    record = _single_record(output)

    assert summary.failed == 1
    assert record["status"] == "error"
    assert record["trajectory"] == []
    assert record["simulation"] == []
    assert record["turns"] == []
    assert record["termination"] == {
        "reason": "generation_error",
        "generated_turns": 0,
        "nsp_calls": 0,
        "max_turns": 2,
    }


def test_score_transcript_removes_private_thoughts_without_losing_speaker_ids() -> None:
    """Penalty judges receive public action/dialogue, never bracketed actor thoughts."""

    transcript = score_transcript(
        [
            {
                "turn_index": 0,
                "speaker_id": "actor-1",
                "speaker": "Alpha",
                "kind": "actor",
                "content": "[I should hide this.] I agree. (nods)",
            },
            {
                "turn_index": 1,
                "speaker_id": "environment",
                "speaker": "Environment",
                "kind": "environment",
                "content": "Rain strikes the window.",
            },
        ]
    )

    assert transcript == (
        "Alpha [actor-1]: I agree. (nods)\n\nEnvironment [environment]: Rain strikes the window."
    )
