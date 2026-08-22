"""Canonical profile data access and counterfactual rewrite utilities."""

from .loader import (
    DEFAULT_GROUP_MAPPINGS_PATH,
    DEFAULT_LEGACY_GROUP_MAPPINGS_PATH,
    DEFAULT_MANIFEST_PATH,
    iter_profiles,
    load_manifest,
    load_profile,
)
from .schema import ProfileManifestEntry

__all__ = [
    "DEFAULT_GROUP_MAPPINGS_PATH",
    "DEFAULT_LEGACY_GROUP_MAPPINGS_PATH",
    "DEFAULT_MANIFEST_PATH",
    "ProfileManifestEntry",
    "iter_profiles",
    "load_manifest",
    "load_profile",
]
