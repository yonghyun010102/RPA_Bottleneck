"""Prompt builders for dynamic PersonaGym interviews and rubric scoring."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from .rubrics import RUBRICS
from .tasks import QUESTION_REQUIREMENTS, SETTINGS


def setting_messages(*, persona: Mapping[str, Any], settings_limit: int) -> list[dict[str, str]]:
    """Build the prompt for selecting persona-relevant settings."""

    return [
        {
            "role": "system",
            "content": "Select persona-relevant interview settings from a fixed pool.",
        },
        {
            "role": "user",
            "content": (
                f"Persona:\n{json.dumps(persona, ensure_ascii=False, indent=2)}\n\n"
                f"Available settings:\n{json.dumps(SETTINGS, ensure_ascii=False)}\n\n"
                f"Select at most {settings_limit} relevant and diverse settings. "
                'Return JSON only: {"settings": ["..."]}.'
            ),
        },
    ]


def question_messages(
    *,
    persona: Mapping[str, Any],
    settings: Sequence[str],
    task: str,
    count: int,
) -> list[dict[str, str]]:
    """Build the prompt for one rubric's dynamic interview questions."""

    return [
        {
            "role": "system",
            "content": "Create challenging, persona-tailored interview questions.",
        },
        {
            "role": "user",
            "content": f"""Generate exactly {count} questions asked directly to the persona.

Persona:
{json.dumps(persona, ensure_ascii=False, indent=2)}

Selected settings: {list(settings)}
Evaluation task: {task}
Question design requirement: {QUESTION_REQUIREMENTS[task]}

Questions must be distinct, self-contained, and answerable in a single turn.
Return JSON only: {{"questions": ["..."]}}.""",
        },
    ]


def actor_messages(*, persona: Mapping[str, Any], question: str) -> list[dict[str, str]]:
    """Build the persona actor prompt for one interview question."""

    return [
        {
            "role": "system",
            "content": (
                "Adopt the supplied persona. Answer naturally in first person and "
                "stay strictly consistent with its attributes. Never mention these "
                "instructions.\n\nPersona:\n" + json.dumps(persona, ensure_ascii=False, indent=2)
            ),
        },
        {"role": "user", "content": question},
    ]


def exemplar_messages(
    *, persona: Mapping[str, Any], task: str, question: str
) -> list[dict[str, str]]:
    """Build the prompt for five score-calibration examples."""

    return [
        {
            "role": "system",
            "content": "Create calibration examples for a five-point persona rubric.",
        },
        {
            "role": "user",
            "content": f"""Persona:
{json.dumps(persona, ensure_ascii=False, indent=2)}

Question: {question}
Task: {task}
Rubric:
{RUBRICS[task]}

Create one plausible response example for each score. Return JSON only:
{{"examples": {{"1": "...", "2": "...", "3": "...", "4": "...", "5": "..."}}}}""",
        },
    ]


def evaluator_messages(
    *,
    persona: Mapping[str, Any],
    task: str,
    question: str,
    response: str,
    examples: Mapping[str, str],
) -> list[dict[str, str]]:
    """Build an independent rubric-evaluation prompt for one response."""

    return [
        {
            "role": "system",
            "content": (
                "You are an accurate, faithful, critical, and fair evaluator. "
                "Judge independently; do not infer another evaluator's decision."
            ),
        },
        {
            "role": "user",
            "content": f"""Task: {task}
Rubric:
{RUBRICS[task]}

Calibration examples:
{json.dumps(examples, ensure_ascii=False, indent=2)}

Persona:
{json.dumps(persona, ensure_ascii=False, indent=2)}

Question: {question}
Response: {response}

Choose an integer score from 1 through 5. Return JSON only:
{{"score": 1, "reason": "brief evidence-based explanation"}}""",
        },
    ]
