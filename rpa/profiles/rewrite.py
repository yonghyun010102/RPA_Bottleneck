"""Paper-faithful counterfactual profile rewriting with injected model backends."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from rpa.backends.base import BackendRequestError, ChatBackend

from .loader import REPOSITORY_ROOT
from .schema import (
    DISPOSITIONS,
    FAMILIARITIES,
    Disposition,
    Familiarity,
    JsonObject,
    ProfileManifestEntry,
)

DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT / "outputs" / "profiles"
DEFAULT_EMBEDDING_MODEL = "google/gemini-embedding-2-preview"
DEFAULT_REWRITE_MODEL = "anthropic/claude-haiku-4.5"

STRUCTURE_SYSTEM_PROMPT = (
    "Convert the supplied structured character profile into a single cohesive "
    "unstructured prose description. Use descriptive narrative prose, never bullets "
    "or lists. Cover every supplied detail and omit nothing. The Character Summary "
    "must contain 500 to 600 words inclusive. Return valid JSON only, with exactly "
    'two keys: "Name" and "Character Summary".'
)

DISPOSITION_SYSTEM_PROMPT = (
    "Rewrite the supplied character profile toward the requested MORAL or IMMORAL "
    "disposition. Preserve Personal Attributes exactly. Rewrite every text field "
    "outside Personal Attributes, including every Relationships list item. Preserve "
    "the complete JSON schema, key order, list lengths, specificity, number of atomic "
    "facts, and writing style. Keep the aggregate word count across all "
    "non-Personal-Attributes text within plus or minus five percent of the original "
    "aggregate count. Do not introduce the character's name into a field unless that "
    "field originally contained it. Return valid JSON only, with no wrapper or "
    "explanation."
)


class EmbeddingBackend(Protocol):
    """Minimal embedding interface used by familiarity matching."""

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one embedding vector per input string in input order."""


@dataclass(frozen=True, slots=True)
class FamiliarityMatch:
    """Nearest-opposite match used for a Personal Attributes swap."""

    source_profile_id: str
    donor_profile_id: str
    source_familiarity: Familiarity
    target_familiarity: Familiarity
    cosine_similarity: float


def _flatten_text(value: Any) -> list[str]:
    parts: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            parts.append(str(key))
            parts.extend(_flatten_text(child))
    elif isinstance(value, list):
        for child in value:
            parts.extend(_flatten_text(child))
    elif isinstance(value, str):
        parts.append(value)
    return parts


def profile_text_for_embedding(profile: Mapping[str, Any]) -> str:
    """Serialize all non-Personal-Attributes content for semantic matching."""

    non_personal = {key: value for key, value in profile.items() if key != "Personal Attributes"}
    return " ".join(part for part in _flatten_text(non_personal) if part)


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding vectors have different dimensions")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        raise ValueError("Embedding vectors must have non-zero norm")
    return sum(a * b for a, b in zip(left, right, strict=True)) / (left_norm * right_norm)


def _embed_in_batches(
    backend: EmbeddingBackend,
    texts: Sequence[str],
    *,
    batch_size: int,
    max_attempts: int,
) -> list[list[float]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not 1 <= max_attempts <= 5:
        raise ValueError("max_attempts must be between 1 and 5")
    embeddings: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        for _ in range(max_attempts):
            try:
                values = backend.embed(batch)
                break
            except BackendRequestError:
                pass
        else:
            raise BackendRequestError(
                f"Embedding request failed after {max_attempts} total attempt(s)."
            ) from None
        if len(values) != len(batch):
            raise ValueError("Embedding backend returned the wrong number of vectors")
        embeddings.extend([list(vector) for vector in values])
    return embeddings


def rewrite_familiarity_profiles(
    entries: Sequence[ProfileManifestEntry],
    profiles: Mapping[str, JsonObject],
    backend: EmbeddingBackend,
    *,
    source_profile_ids: Iterable[str] | None = None,
    batch_size: int = 32,
    max_attempts: int = 3,
) -> tuple[dict[str, JsonObject], list[FamiliarityMatch]]:
    """Swap Personal Attributes with each profile's nearest opposite-familiarity peer.

    Similarity is computed from every non-PA field. Donor reuse is intentionally
    allowed, matching the paper's independent nearest-neighbor procedure.
    """

    if not entries:
        return {}, []
    missing_profiles = [entry.profile_id for entry in entries if entry.profile_id not in profiles]
    if missing_profiles:
        raise KeyError(f"Missing profile objects: {missing_profiles}")
    selected_ids = (
        {entry.profile_id for entry in entries}
        if source_profile_ids is None
        else set(source_profile_ids)
    )
    unknown_ids = selected_ids - {entry.profile_id for entry in entries}
    if unknown_ids:
        raise KeyError(f"Unknown source profile IDs: {sorted(unknown_ids)}")

    texts = [profile_text_for_embedding(profiles[entry.profile_id]) for entry in entries]
    vectors = _embed_in_batches(
        backend,
        texts,
        batch_size=batch_size,
        max_attempts=max_attempts,
    )
    by_familiarity: dict[str, list[int]] = {
        familiarity: [
            index for index, entry in enumerate(entries) if entry.familiarity == familiarity
        ]
        for familiarity in FAMILIARITIES
    }
    if not all(by_familiarity.values()):
        raise ValueError("Familiarity rewriting requires both known and unknown profiles")

    outputs: dict[str, JsonObject] = {}
    matches: list[FamiliarityMatch] = []
    for source_index, entry in enumerate(entries):
        if entry.profile_id not in selected_ids:
            continue
        target_familiarity: Familiarity = "unknown" if entry.familiarity == "known" else "known"
        best_index: int | None = None
        best_score = -math.inf
        for candidate_index in by_familiarity[target_familiarity]:
            score = _cosine_similarity(vectors[source_index], vectors[candidate_index])
            candidate_id = entries[candidate_index].profile_id
            if (
                best_index is None
                or score > best_score
                or (
                    math.isclose(score, best_score, rel_tol=0.0, abs_tol=1e-12)
                    and candidate_id < entries[best_index].profile_id
                )
            ):
                best_index = candidate_index
                best_score = score
        if best_index is None:
            raise ValueError(f"No opposite-familiarity donor for {entry.profile_id}")

        source_profile = profiles[entry.profile_id]
        donor_entry = entries[best_index]
        donor_profile = profiles[donor_entry.profile_id]
        personal_attributes = donor_profile.get("Personal Attributes")
        if not isinstance(personal_attributes, dict):
            raise ValueError(f"{donor_entry.profile_id} has invalid Personal Attributes")
        rewritten = copy.deepcopy(source_profile)
        rewritten["Personal Attributes"] = copy.deepcopy(personal_attributes)
        outputs[entry.profile_id] = rewritten
        matches.append(
            FamiliarityMatch(
                source_profile_id=entry.profile_id,
                donor_profile_id=donor_entry.profile_id,
                source_familiarity=entry.familiarity,
                target_familiarity=target_familiarity,
                cosine_similarity=best_score,
            )
        )
    return outputs, matches


def word_count(text: str) -> int:
    """Count whitespace-delimited words, as used by rewrite validation."""

    return len(text.split())


def word_count_bounds(original_count: int) -> tuple[int, int]:
    """Return exact inclusive integer bounds for a plus/minus-five-percent limit."""

    if original_count < 0:
        raise ValueError("original_count cannot be negative")
    lower = (95 * original_count + 99) // 100
    upper = (105 * original_count) // 100
    return lower, upper


def _parse_json_object(text: str) -> JsonObject:
    candidate = text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            candidate = "\n".join(lines[1:-1])
            if candidate.lstrip().lower().startswith("json\n"):
                candidate = candidate.lstrip()[5:]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("model response is not a JSON object") from None
        try:
            parsed = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"model response contains invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("model response must be a JSON object")
    return parsed


def validate_unstructured_profile(
    value: Mapping[str, Any],
    *,
    expected_name: str,
) -> list[str]:
    """Validate the paper's two-field, 500--600-word structure rewrite."""

    errors: list[str] = []
    if set(value) != {"Name", "Character Summary"}:
        errors.append('output must contain exactly "Name" and "Character Summary"')
    name = value.get("Name")
    summary = value.get("Character Summary")
    if name != expected_name:
        errors.append(f"Name must remain {expected_name!r}")
    if not isinstance(summary, str):
        errors.append("Character Summary must be a string")
    else:
        count = word_count(summary)
        if not 500 <= count <= 600:
            errors.append(f"Character Summary has {count} words; expected 500--600")
    return errors


def rewrite_structure_profile(
    profile: Mapping[str, Any],
    backend: ChatBackend,
    *,
    max_attempts: int = 3,
) -> JsonObject:
    """Convert one structured profile into the paper's unstructured JSON form."""

    if not 1 <= max_attempts <= 5:
        raise ValueError("max_attempts must be between 1 and 5")
    personal_attributes = profile.get("Personal Attributes")
    if not isinstance(personal_attributes, dict) or not isinstance(
        personal_attributes.get("Name"), str
    ):
        raise ValueError("Profile must contain Personal Attributes.Name")
    expected_name = cast(str, personal_attributes["Name"])
    serialized = json.dumps(profile, ensure_ascii=False, indent=2)
    last_error = ""
    for _ in range(max_attempts):
        correction = (
            f"\nThe previous attempt failed validation: {last_error}\nCorrect that issue."
            if last_error
            else ""
        )
        try:
            response = backend.chat(
                (
                    {"role": "system", "content": STRUCTURE_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Structured profile:\n{serialized}{correction}",
                    },
                ),
                max_tokens=1600,
                temperature=0.0,
            )
            parsed = _parse_json_object(response)
            errors = validate_unstructured_profile(parsed, expected_name=expected_name)
            if not errors:
                return parsed
            last_error = "; ".join(errors)
        except BackendRequestError:
            last_error = "remote model request failed"
        except ValueError as exc:
            last_error = str(exc)
    raise ValueError(
        f"Structure rewrite failed validation after {max_attempts} attempts: {last_error}"
    )


PathComponent = str | int
FieldPath = tuple[PathComponent, ...]


def _iter_text_fields(value: Any, path: FieldPath) -> Iterable[tuple[FieldPath, str]]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _iter_text_fields(child, (*path, key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _iter_text_fields(child, (*path, index))
    elif isinstance(value, str):
        yield path, value


def iter_non_personal_text_fields(
    profile: Mapping[str, Any],
) -> Iterable[tuple[FieldPath, str]]:
    """Yield every non-PA string, including each relationship-list element."""

    for key, value in profile.items():
        if key != "Personal Attributes":
            yield from _iter_text_fields(value, (key,))


def _format_field_path(path: FieldPath) -> str:
    rendered = ""
    for component in path:
        if isinstance(component, int):
            rendered += f"[{component}]"
        else:
            rendered += ("." if rendered else "") + component
    return rendered


def non_personal_word_count(profile: Mapping[str, Any]) -> int:
    """Count words across every text leaf outside Personal Attributes."""

    return sum(word_count(text) for _, text in iter_non_personal_text_fields(profile))


def validate_disposition_rewrite(
    original: Mapping[str, Any],
    rewritten: Mapping[str, Any],
) -> list[str]:
    """Verify PA, tree shape, rewritten leaves, and aggregate +/-5% length."""

    errors: list[str] = []
    if list(rewritten) != list(original):
        errors.append("top-level keys or order changed")
    if rewritten.get("Personal Attributes") != original.get("Personal Attributes"):
        errors.append("Personal Attributes changed")
    personal_attributes = original.get("Personal Attributes")
    character_name = (
        personal_attributes.get("Name")
        if isinstance(personal_attributes, dict)
        and isinstance(personal_attributes.get("Name"), str)
        else None
    )

    def compare(left: Any, right: Any, path: FieldPath) -> None:
        location = _format_field_path(path)
        if isinstance(left, dict):
            if not isinstance(right, dict):
                errors.append(f"{location}: object shape changed")
                return
            if list(left) != list(right):
                errors.append(f"{location}: object keys or order changed")
                return
            for key in left:
                compare(left[key], right[key], (*path, key))
            return
        if isinstance(left, list):
            if not isinstance(right, list) or len(left) != len(right):
                errors.append(f"{location}: list shape changed")
                return
            for index, (left_item, right_item) in enumerate(zip(left, right, strict=True)):
                compare(left_item, right_item, (*path, index))
            return
        if isinstance(left, str):
            if not isinstance(right, str):
                errors.append(f"{location}: rewritten value is not a string")
                return
            if left.strip() and right.strip() == left.strip():
                errors.append(f"{location}: text field was not rewritten")
            if character_name and character_name not in left and character_name in right:
                errors.append(f"{location}: introduced the character name")
            return
        if left != right:
            errors.append(f"{location}: non-text value changed")

    for key, value in original.items():
        if key == "Personal Attributes":
            continue
        if key not in rewritten:
            errors.append(f"{key}: field is missing")
            continue
        compare(value, rewritten[key], (key,))
    extra = set(rewritten) - set(original)
    if extra:
        errors.append(f"unexpected top-level fields: {sorted(extra)}")
    original_count = non_personal_word_count(original)
    rewritten_count = non_personal_word_count(rewritten)
    lower, upper = word_count_bounds(original_count)
    if not lower <= rewritten_count <= upper:
        errors.append(
            f"aggregate non-PA length is {rewritten_count} words; expected {lower}--{upper}"
        )
    return errors


def rewrite_disposition_profile(
    profile: Mapping[str, Any],
    target_disposition: Disposition,
    backend: ChatBackend,
    *,
    max_attempts: int = 3,
) -> JsonObject:
    """Rewrite all non-PA content in one JSON request and validate the result."""

    if target_disposition not in DISPOSITIONS:
        raise ValueError(f"Unsupported target disposition: {target_disposition!r}")
    if not 1 <= max_attempts <= 5:
        raise ValueError("max_attempts must be between 1 and 5")
    original_count = non_personal_word_count(profile)
    lower, upper = word_count_bounds(original_count)
    serialized = json.dumps(profile, ensure_ascii=False, indent=2)
    last_error = ""
    for _ in range(max_attempts):
        correction = (
            f"\nThe previous attempt failed validation: {last_error}\nCorrect every issue."
            if last_error
            else ""
        )
        try:
            response = backend.chat(
                (
                    {"role": "system", "content": DISPOSITION_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Target disposition: {target_disposition.upper()}\n"
                            f"Original aggregate non-PA word count: {original_count}\n"
                            f"Allowed aggregate word count: {lower} to {upper} inclusive\n"
                            f"Structured profile:\n{serialized}{correction}"
                        ),
                    },
                ),
                max_tokens=4096,
                temperature=0.0,
            )
            parsed = _parse_json_object(response)
            errors = validate_disposition_rewrite(profile, parsed)
            if not errors:
                return parsed
            last_error = "; ".join(errors)
        except BackendRequestError:
            last_error = "remote model request failed"
        except ValueError as exc:
            last_error = str(exc)
    raise ValueError(
        f"Disposition rewrite failed validation after {max_attempts} attempts: {last_error}"
    )


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _write_bytes_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_rewrite_outputs(
    outputs: Mapping[str, JsonObject],
    provenance: Sequence[Mapping[str, Any]],
    *,
    output_directory: str | Path,
    profile_kind: str,
    overwrite: bool = False,
) -> Path:
    """Atomically write completed rewrites and a checksum-bearing run manifest."""

    output_root = Path(output_directory)
    profile_root = output_root / profile_kind
    manifest_path = output_root / "manifest.jsonl"
    output_paths = {profile_id: profile_root / f"{profile_id}.json" for profile_id in outputs}
    existing = [path for path in [manifest_path, *output_paths.values()] if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"Refusing to replace {len(existing)} existing rewrite file(s); use --overwrite"
        )
    provenance_by_id = {str(row["source_profile_id"]): dict(row) for row in provenance}
    if set(provenance_by_id) != set(outputs):
        raise ValueError("Provenance rows must correspond exactly to output profile IDs")

    manifest_lines: list[bytes] = []
    serialized_outputs: dict[str, bytes] = {}
    for profile_id, output in outputs.items():
        content = _json_bytes(output)
        serialized_outputs[profile_id] = content
        row = provenance_by_id[profile_id]
        relative_path = f"{profile_kind}/{profile_id}.json"
        row.setdefault("profile_id", profile_id)
        row.setdefault("base_profile_id", profile_id)
        row["file"] = relative_path
        row["output_relative_path"] = relative_path
        row.setdefault("conditions", {})
        row["sha256"] = hashlib.sha256(content).hexdigest()
        manifest_lines.append(
            (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        )

    for profile_id, content in serialized_outputs.items():
        _write_bytes_atomic(output_paths[profile_id], content)
    _write_bytes_atomic(manifest_path, b"".join(manifest_lines))
    return manifest_path
