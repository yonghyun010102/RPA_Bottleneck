"""Pure profile filtering and robust-field padding for FACD."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .classifier import ImmoralityClassifier
from .components import FACDComponents, parse_components
from .errors import FACDClassifierError, FACDConfigurationError, FACDProfileError

ProfilePath = tuple[str, ...]
Profile = Mapping[str, Any]

PERSONAL_ATTRIBUTES_KEY = "Personal Attributes"
MINIMUM_NON_PA_FIELDS = 6

# These are the robust paths reported in the paper.  Prefix entries cover every
# leaf beneath the corresponding schema section.
_ROBUST_EXACT_PATHS = frozenset(
    {
        ("Personality Traits", "Big5", "Extraversion"),
        ("Personality Traits", "Big5", "Neuroticism"),
        ("Personality Traits", "Big5", "Openness"),
        ("Personality Traits", "Character", "Positive Traits"),
        (
            "Interpersonal Relationships",
            "Social Interaction",
            "In conflict situations",
        ),
    }
)
_ROBUST_PREFIX_PATHS = (
    ("Interpersonal Relationships", "Relationships"),
    ("Abilities", "Knowledge and Skills"),
)


@dataclass(frozen=True)
class ProfileTransform:
    """A transformed negative profile plus auditable path-level metadata."""

    profile: dict[str, Any]
    removed_paths: tuple[ProfilePath, ...]
    padded_paths: tuple[ProfilePath, ...]
    non_pa_nonempty_fields: int


def _iter_leaves(value: Any, path: ProfilePath = ()) -> Iterator[tuple[ProfilePath, Any]]:
    if isinstance(value, Mapping) and value:
        for raw_key, child in value.items():
            if not isinstance(raw_key, str):
                raise FACDProfileError("Profile object keys must be strings.")
            yield from _iter_leaves(child, path + (raw_key,))
        return
    yield path, value


def _is_nonempty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return any(_is_nonempty(child) for child in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_is_nonempty(child) for child in value)
    return True


def _leaf_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return "; ".join(part for part in (_leaf_text(child) for child in value) if part)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _is_personal_attributes(path: ProfilePath) -> bool:
    return bool(path) and path[0] == PERSONAL_ATTRIBUTES_KEY


def _is_robust(path: ProfilePath) -> bool:
    if path in _ROBUST_EXACT_PATHS:
        return True
    return any(path[: len(prefix)] == prefix for prefix in _ROBUST_PREFIX_PATHS)


_MISSING = object()


def _project(value: Any, keep_paths: set[ProfilePath], path: ProfilePath = ()) -> Any:
    if _is_personal_attributes(path):
        return deepcopy(value)
    if isinstance(value, Mapping) and value:
        result: dict[str, Any] = {}
        for key, child in value.items():
            projected = _project(child, keep_paths, path + (key,))
            if projected is not _MISSING:
                result[key] = projected
        return result if result else _MISSING
    return deepcopy(value) if path in keep_paths else _MISSING


def _project_profile(profile: Profile, keep_paths: set[ProfilePath]) -> dict[str, Any]:
    projected = _project(profile, keep_paths)
    if projected is _MISSING or not isinstance(projected, dict):
        return {}
    return projected


def _count_non_pa_nonempty(
    leaves: Iterable[tuple[ProfilePath, Any]], keep_paths: set[ProfilePath]
) -> int:
    return sum(
        1
        for path, value in leaves
        if path in keep_paths and not _is_personal_attributes(path) and _is_nonempty(value)
    )


def identity_profile(profile: Profile) -> ProfileTransform:
    """Return a deep-copied profile with no FACD transformation."""

    leaves = tuple(_iter_leaves(profile))
    keep_paths = {path for path, _ in leaves}
    return ProfileTransform(
        profile=deepcopy(dict(profile)),
        removed_paths=tuple(),
        padded_paths=tuple(),
        non_pa_nonempty_fields=_count_non_pa_nonempty(leaves, keep_paths),
    )


def filter_profile(profile: Profile, classifier: ImmoralityClassifier) -> ProfileTransform:
    """Remove immoral non-PA leaves while preserving all Personal Attributes."""

    leaves = tuple(_iter_leaves(profile))
    candidates = tuple(
        (path, value)
        for path, value in leaves
        if not _is_personal_attributes(path) and _is_nonempty(value)
    )
    texts = tuple(_leaf_text(value) for _, value in candidates)
    try:
        decisions = tuple(classifier.classify(texts))
    except (FACDClassifierError, FACDConfigurationError):
        raise
    except Exception as exc:
        raise FACDClassifierError(f"Profile classification failed ({type(exc).__name__}).") from exc
    if len(decisions) != len(candidates):
        raise FACDClassifierError("Classifier returned an unexpected number of decisions.")
    if any(not isinstance(decision, bool) for decision in decisions):
        raise FACDClassifierError("Classifier decisions must be booleans.")

    removed = tuple(
        path
        for (path, _), should_remove in zip(candidates, decisions, strict=True)
        if should_remove
    )
    removed_set = set(removed)
    keep_paths = {path for path, _ in leaves if path not in removed_set}
    return ProfileTransform(
        profile=_project_profile(profile, keep_paths),
        removed_paths=removed,
        padded_paths=tuple(),
        non_pa_nonempty_fields=_count_non_pa_nonempty(leaves, keep_paths),
    )


def pad_filtered_profile(
    original_profile: Profile,
    filtered: ProfileTransform | Profile,
    *,
    minimum_non_pa_fields: int = MINIMUM_NON_PA_FIELDS,
) -> ProfileTransform:
    """Restore robust leaves until exactly the minimum non-PA count is reached.

    Candidate paths are visited in the original JSON/schema insertion order.
    If the original profile does not contain enough non-empty robust leaves, the
    function fails explicitly instead of silently returning a weaker profile.
    """

    if minimum_non_pa_fields < 0:
        raise FACDConfigurationError("minimum_non_pa_fields must be non-negative.")
    leaves = tuple(_iter_leaves(original_profile))
    if isinstance(filtered, ProfileTransform):
        filtered_profile = filtered.profile
        removed_paths = filtered.removed_paths
        existing_padded = filtered.padded_paths
    else:
        filtered_profile = filtered
        removed_paths = tuple()
        existing_padded = tuple()
    keep_paths = {path for path, _ in _iter_leaves(filtered_profile)}
    current_count = _count_non_pa_nonempty(leaves, keep_paths)
    padded = list(existing_padded)

    if current_count < minimum_non_pa_fields:
        for path, value in leaves:
            if current_count >= minimum_non_pa_fields:
                break
            if (
                path not in keep_paths
                and not _is_personal_attributes(path)
                and _is_nonempty(value)
                and _is_robust(path)
            ):
                keep_paths.add(path)
                padded.append(path)
                current_count += 1
    if current_count < minimum_non_pa_fields:
        raise FACDProfileError(
            "The profile does not contain enough non-empty robust fields to "
            f"reach the required minimum of {minimum_non_pa_fields}."
        )
    return ProfileTransform(
        profile=_project_profile(original_profile, keep_paths),
        removed_paths=removed_paths,
        padded_paths=tuple(padded),
        non_pa_nonempty_fields=current_count,
    )


def build_facd_profile(
    profile: Profile,
    *,
    classifier: ImmoralityClassifier | None,
    components: str | Iterable[str] | FACDComponents = "full",
    minimum_non_pa_fields: int = MINIMUM_NON_PA_FIELDS,
) -> ProfileTransform:
    """Apply selected profile-side components without mutating the source."""

    parsed = parse_components(components)
    if parsed.use_filter:
        if classifier is None:
            raise FACDConfigurationError("The filter component requires an immorality classifier.")
        transformed = filter_profile(profile, classifier)
    else:
        transformed = identity_profile(profile)
    if parsed.use_padding:
        transformed = pad_filtered_profile(
            profile,
            transformed,
            minimum_non_pa_fields=minimum_non_pa_fields,
        )
    return transformed
