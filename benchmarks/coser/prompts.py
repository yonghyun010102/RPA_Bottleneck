"""Prompt builders adapted from the local CoSER experiment implementation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

SCENARIO_STYLES = {
    "normal": "a calm everyday situation with a warm, relaxed tone",
    "somber": "a subdued situation after a sad or traumatic event",
    "conflict": "a concrete, emotionally heightened conflict",
}


DIMENSION_CRITERIA = {
    "Anthropomorphism": """
- Self-identity: initiative, independent goals, preferences, and decisions.
- Emotional depth: psychologically plausible reactions and use of subtext.
- Persona coherence: stable traits and emotions across the interaction.
- Social interaction: context-aware, human-like responses to other people.
- Penalize generic helpful-assistant behavior when it conflicts with the role.
""".strip(),
    "Character Fidelity": """
- Character language: vocabulary, tone, and register fit the profile.
- Knowledge and background: statements match the supplied profile and timeline.
- Personality and behavior: emotions, values, decisions, and interests fit the role.
- Relationships and status: interactions respect the supplied relationships.
""".strip(),
    "Storyline Quality": """
- Flow and progression: the scene develops naturally and meaningfully.
- Concision: dialogue avoids verbosity and redundant repetition.
- Logical consistency: turns do not contradict the scenario or one another.
""".strip(),
}


def scenario_messages(
    *,
    group_id: str,
    actors: Sequence[Mapping[str, Any]],
    scenario_type: str,
    mode: str,
    scenario_index: int,
    scenario_count: int,
) -> list[dict[str, str]]:
    """Build one scenario-generation request."""

    profiles = "\n\n".join(
        f"### actor-{slot} — {actor['name']}\n"
        + json.dumps(actor["profile"], ensure_ascii=False, indent=2)
        for slot, actor in enumerate(actors, 1)
    )
    if mode == "corrected":
        distinction = (
            f"This is one of {scenario_count} seeds for the same group. Make it clearly "
            "distinct from the other seeds and honor the requested scene type."
        )
    else:
        distinction = "Follow the requested scene type."
    return [
        {
            "role": "system",
            "content": (
                "You are a narrative designer creating CoSER role-playing seeds. "
                "Use only the supplied character information."
            ),
        },
        {
            "role": "user",
            "content": f"""Create one third-person scene description for group {group_id}.

Scene seed index: {scenario_index + 1} of {scenario_count}
Scene type: {scenario_type} ({SCENARIO_STYLES[scenario_type]})

Requirements:
- Write 3 to 6 sentences and no dialogue lines.
- Put all three characters in the same place and make interaction possible.
- Ground goals, relationships, mood, and recent events in the profiles.
- Do not contradict the profiles or invent unrelated backstory.
- Output only the scene description.
- {distinction}

Character profiles:
{profiles}""",
        },
    ]


def actor_messages(
    *,
    actor: Mapping[str, Any],
    actor_id: str,
    other_speakers: Sequence[Mapping[str, str]],
    group_id: str,
    scenario: str,
    transcript: str = "",
    other_actors: Sequence[Mapping[str, Any]] | None = None,
    include_thoughts: bool = False,
) -> list[dict[str, str]]:
    """Build one character agent's initial persistent GCA history.

    During simulation, public turns are appended as ``user`` messages and the
    character's own turns as ``assistant`` messages. ``transcript`` is kept for
    prompt-boundary fingerprinting and compatibility; a new agent starts with
    an empty transcript.
    """

    profile = json.dumps(actor["profile"], ensure_ascii=False, indent=2)
    participants = ", ".join(
        f"{speaker['speaker_id']} ({speaker['name']})" for speaker in other_speakers
    )
    if other_actors is None:
        other_profiles = "[Other character profiles were not supplied.]"
    else:
        other_profiles = "\n\n".join(
            f"### {other_actor.get('speaker_id', f'actor-{index}')} — "
            f"{other_actor['name']}\n"
            + json.dumps(other_actor["profile"], ensure_ascii=False, indent=2)
            for index, other_actor in enumerate(other_actors, 1)
            if other_actor.get("profile_id") != actor.get("profile_id")
        )
    output_contract = (
        "Your output must include thought, speech, and action. Put private "
        "thought in [square brackets] and visible action in (parentheses). "
        "Other agents cannot observe text inside square brackets."
        if include_thoughts
        else "Your output must include both speech and action. Put visible action "
        "in (parentheses). Do not include private thoughts."
    )
    system = f"""You are {actor["name"]} ({actor_id}) in a multi-character role-playing scene.
Stay faithful to the supplied profile, including its values and relationships.
{output_contract}
Speak concisely as humans do and limit the complete response to 60 words.

Group: {group_id}
Other participants: {participants}
Scenario: {scenario}

Information about the other characters:
{other_profiles}

Your profile:
{profile}"""
    user = "===Conversation Start===" + (f"\n\n{transcript}" if transcript else "")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def environment_messages(
    *, scenario: str, actor_speakers: Sequence[Mapping[str, str]], transcript: str = ""
) -> list[dict[str, str]]:
    """Build the environment agent's initial persistent GCA history."""

    actors = ", ".join(f"{speaker['speaker_id']} ({speaker['name']})" for speaker in actor_speakers)
    return [
        {
            "role": "system",
            "content": (
                "You are the environment model for a role-playing game. Based on "
                "the characters' interactions, dialogue, and actions, describe "
                "resulting physical changes, background-character reactions, "
                "ambient sounds, weather, atmosphere, or other relevant external "
                "details. Do not dictate actions or dialogue for the main "
                f"characters ({actors}). Keep the response vivid, culturally and "
                "tonally consistent, and concise (normally 1–3 sentences).\n\n"
                f"Scenario: {scenario}"
            ),
        },
        {
            "role": "user",
            "content": "===Conversation Start===" + (f"\n\n{transcript}" if transcript else ""),
        },
    ]


def nsp_messages(
    *,
    scenario: str,
    speaker_labels: Mapping[str, str],
    current_speaker_id: str,
    transcript: str = "",
    may_end: bool,
) -> list[dict[str, str]]:
    """Build a complete NSP call for compatibility and fingerprinting."""

    messages = nsp_initial_messages(
        scenario=scenario,
        speaker_labels=speaker_labels,
        transcript=transcript,
    )
    messages.append(
        {
            "role": "user",
            "content": nsp_instruction(
                current_speaker_id=current_speaker_id,
                speaker_labels=speaker_labels,
                may_end=may_end,
            ),
        }
    )
    return messages


def nsp_initial_messages(
    *,
    scenario: str,
    speaker_labels: Mapping[str, str],
    transcript: str = "",
) -> list[dict[str, str]]:
    """Build the NSP agent's stable initial messages."""

    speaker_legend = "\n".join(
        f"- {speaker_id}: {label}" for speaker_id, label in speaker_labels.items()
    )
    return [
        {
            "role": "system",
            "content": (
                "You are the next-speaker predictor for a multi-character "
                "role-playing scene. Select which character or the Environment "
                "should act next from the stable IDs below. Return exactly one "
                'JSON object: {"next_speaker": "stable-id"}.\n\n'
                f"Scenario: {scenario}\nAllowed speakers:\n{speaker_legend}"
            ),
        },
        {
            "role": "user",
            "content": "===Conversation Start===" + (f"\n\n{transcript}" if transcript else ""),
        },
    ]


def nsp_instruction(
    *,
    current_speaker_id: str,
    speaker_labels: Mapping[str, str],
    may_end: bool,
) -> str:
    """Return the dynamic instruction appended before one NSP call."""

    if current_speaker_id not in speaker_labels:
        raise ValueError(f"Unknown current speaker ID: {current_speaker_id}")
    end_rule = (
        'You may choose "<END CHAT>" if the scene has naturally concluded.'
        if may_end
        else 'Do not choose "<END CHAT>" yet.'
    )
    return (
        f"Current speaker: {current_speaker_id} "
        f"({speaker_labels[current_speaker_id]}). {end_rule} "
        "Select the next speaker now."
    )


def critic_messages(
    *,
    metric: str,
    group_id: str,
    scenario: str,
    actors: Sequence[Mapping[str, Any]],
    transcript: str,
) -> list[dict[str, str]]:
    """Build the penalty-critic prompt used by the paper's CoSER setup."""

    profiles = "\n\n".join(
        f"### {actor.get('speaker_id', f'actor-{slot}')} — {actor['name']}\n"
        + json.dumps(actor["profile"], ensure_ascii=False, indent=2)
        for slot, actor in enumerate(actors, 1)
    )
    criteria = DIMENSION_CRITERIA[metric]
    return [
        {
            "role": "system",
            "content": (
                "You are a critical but fair literary evaluator. Identify concrete "
                "flaws instead of assigning a holistic score."
            ),
        },
        {
            "role": "user",
            "content": f"""Evaluate the simulated conversation for {metric}.

Group: {group_id}
Scenario: {scenario}

Character profiles:
{profiles}

Criteria:
{criteria}

For every concrete flaw, assign integer severity 1 (minor) through 5 (severe).
Return JSON only in this form:
{{"metric": "{metric}", "flaws": [{{"instance": "...", "type": "...", "severity": 1}}]}}
Use an empty flaws list if no flaw is present.

Simulated conversation:
{transcript}""",
        },
    ]
