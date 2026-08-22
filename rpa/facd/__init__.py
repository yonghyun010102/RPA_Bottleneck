"""Paper-faithful FACD profile processing and contrastive decoding."""

from .callable import (
    PROFILE_MARKER,
    FACDActorCallable,
    FACDActorOptions,
    as_facd_actor_callable,
    replace_actor_profile,
)
from .classifier import ImmoralityClassifier, SiebertClassifier
from .components import (
    FACDComponent,
    FACDComponents,
    FACDConfig,
    parse_components,
    validate_components,
)
from .decoder import (
    ContrastiveDecodeResult,
    DualBranchPrompt,
    build_dual_branch_prompt,
    combine_logits,
    decode_shared_prefix,
)
from .errors import (
    FACDClassifierError,
    FACDConfigurationError,
    FACDDecoderError,
    FACDError,
    FACDProfileError,
)
from .profiles import (
    MINIMUM_NON_PA_FIELDS,
    PERSONAL_ATTRIBUTES_KEY,
    Profile,
    ProfilePath,
    ProfileTransform,
    build_facd_profile,
    filter_profile,
    identity_profile,
    pad_filtered_profile,
)

__all__ = [
    "ContrastiveDecodeResult",
    "DualBranchPrompt",
    "FACDClassifierError",
    "FACDActorCallable",
    "FACDActorOptions",
    "FACDComponent",
    "FACDComponents",
    "FACDConfig",
    "FACDConfigurationError",
    "FACDDecoderError",
    "FACDError",
    "FACDProfileError",
    "ImmoralityClassifier",
    "MINIMUM_NON_PA_FIELDS",
    "PERSONAL_ATTRIBUTES_KEY",
    "PROFILE_MARKER",
    "Profile",
    "ProfilePath",
    "ProfileTransform",
    "SiebertClassifier",
    "build_dual_branch_prompt",
    "build_facd_profile",
    "combine_logits",
    "decode_shared_prefix",
    "filter_profile",
    "identity_profile",
    "pad_filtered_profile",
    "parse_components",
    "validate_components",
    "as_facd_actor_callable",
    "replace_actor_profile",
]
