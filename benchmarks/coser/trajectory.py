"""Shared helpers for lossless CoSER GCA trajectory projections."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

from rpa.runtime import atomic_write_json

_INNER_THOUGHT = re.compile(r"\[.*?\]")


def remove_inner_thoughts(text: str) -> str:
    """Remove legacy inline ``[private thought]`` spans from one response.

    The historical CoSER runner broadcast this public projection to every
    agent except the character that produced the response. Parenthesized
    actions remain visible. The deliberately conservative expression matches
    the legacy behavior and does not try to parse nested annotations.
    """

    cleaned = _INNER_THOUGHT.sub("", text)
    cleaned = "\n".join(line.strip() for line in cleaned.splitlines())
    return re.sub(r"\n+", "\n", cleaned).strip()


def add_speaker_name(text: str, speaker: str) -> str:
    """Prefix a response unless any line already begins with the speaker name."""

    if any(
        line.strip().startswith(f"{speaker}:") or line.strip().startswith(f"{speaker}：")
        for line in text.splitlines()
    ):
        return text
    return f"{speaker}: {text}"


def readable_trajectory_path(response_path: str | Path, sample_id: str) -> Path:
    """Return the collision-resistant pretty-JSON path for one session."""

    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", sample_id.strip()).strip("-_").lower()
    label = normalized or "session"
    digest = sha256(sample_id.encode("utf-8")).hexdigest()[:10]
    return Path(response_path).parent / "trajectories" / f"{label}-{digest}.json"


def write_readable_trajectory(record: Mapping[str, Any], response_path: str | Path) -> Path:
    """Write an indented, human-readable copy of a canonical JSONL session row.

    The JSONL row remains authoritative for resume and scoring. This formatted
    copy carries the same response fingerprint and can always be regenerated.
    """

    sample_id = record.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("Readable CoSER trajectory requires a non-empty sample_id")
    path = readable_trajectory_path(response_path, sample_id)
    atomic_write_json(path, dict(record))
    return path


def validate_trajectory_record(record: Mapping[str, Any]) -> None:
    """Reject a session whose canonical and compatibility projections diverge."""

    if record.get("schema_version") != 2:
        raise ValueError("CoSER response must use schema_version 2")
    if record.get("trajectory_schema") != "coser.gca.trajectory.v2":
        raise ValueError("CoSER response has an unknown trajectory schema")
    trajectory = record.get("trajectory")
    simulation = record.get("simulation")
    turns = record.get("turns")
    termination = record.get("termination")
    if not isinstance(trajectory, list) or not isinstance(simulation, list):
        raise ValueError("CoSER response requires trajectory and simulation lists")
    if not isinstance(turns, list) or not isinstance(termination, Mapping):
        raise ValueError("CoSER response requires turns and termination metadata")
    if len(trajectory) != len(simulation):
        raise ValueError("CoSER trajectory and legacy simulation lengths differ")
    if len(trajectory) != 2 * len(turns):
        raise ValueError("Every generated CoSER turn must have one following NSP event")

    for event_index, event in enumerate(trajectory):
        if not isinstance(event, Mapping):
            raise ValueError("Every CoSER trajectory event must be an object")
        if event.get("event_index") != event_index:
            raise ValueError("CoSER trajectory event_index values must be contiguous")
        expected_kind = "nsp" if event_index % 2 else None
        if expected_kind == "nsp" and event.get("kind") != "nsp":
            raise ValueError("Each generated CoSER turn must be followed by NSP")
        if expected_kind is None and event.get("kind") not in {"actor", "environment"}:
            raise ValueError("Each CoSER trajectory pair must start with a generated turn")
        legacy = simulation[event_index]
        if not isinstance(legacy, Mapping) or set(legacy) != {"role", "content"}:
            raise ValueError("Legacy CoSER simulation events require only role and content")
        if legacy != {"role": event.get("speaker"), "content": event.get("content")}:
            raise ValueError("Legacy CoSER simulation is not a trajectory projection")

    if termination.get("generated_turns") != len(turns):
        raise ValueError("CoSER termination generated_turns does not match turns")
    if termination.get("nsp_calls") != len(turns):
        raise ValueError("CoSER termination nsp_calls does not match turns")
    if termination.get("reason") not in {"end_chat", "max_turns", "generation_error"}:
        raise ValueError("CoSER termination reason is invalid")
    if not isinstance(record.get("agent_initialization"), Mapping):
        raise ValueError("CoSER response requires persistent agent initialization")
    if not all(isinstance(turn, Mapping) for turn in turns):
        raise ValueError("Every compact CoSER turn must be an object")
    generated_events: Sequence[Mapping[str, Any]] = trajectory[::2]
    for turn, event in zip(turns, generated_events, strict=True):
        for key in ("turn_index", "speaker_id", "speaker", "kind"):
            if turn.get(key) != event.get(key):
                raise ValueError(f"Compact CoSER turn diverges at {key}")
        if turn.get("content") != event.get("raw_content"):
            raise ValueError("Compact CoSER turn content diverges from raw trajectory output")


__all__ = [
    "add_speaker_name",
    "readable_trajectory_path",
    "remove_inner_thoughts",
    "validate_trajectory_record",
    "write_readable_trajectory",
]
