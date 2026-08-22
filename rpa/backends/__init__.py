"""Public model-backend API used by both benchmark runners."""

from .base import (
    BackendAuthenticationError,
    BackendConfigurationError,
    BackendError,
    BackendKind,
    BackendRequestError,
    BranchState,
    ChatBackend,
    ChatMessage,
    LogitsBackend,
    normalize_messages,
)
from .callable import (
    BackendModelCallable,
    ModelCallable,
    as_model_callable,
    bound_model_id,
    normalize_response_format,
)
from .embedding import HuggingFaceEmbeddingBackend
from .huggingface import HuggingFaceLoadOptions, HuggingFaceTextBackend
from .openrouter import OpenRouterBackend, RetryPolicy
from .roles import (
    BackendSpec,
    RoleSpec,
    default_role_specs,
    parse_backend_spec,
    parse_role_spec,
    parse_role_specs,
)

__all__ = [
    "BackendAuthenticationError",
    "BackendConfigurationError",
    "BackendError",
    "BackendKind",
    "BackendModelCallable",
    "BackendRequestError",
    "BackendSpec",
    "BranchState",
    "ChatBackend",
    "ChatMessage",
    "HuggingFaceLoadOptions",
    "HuggingFaceEmbeddingBackend",
    "HuggingFaceTextBackend",
    "LogitsBackend",
    "ModelCallable",
    "OpenRouterBackend",
    "RetryPolicy",
    "RoleSpec",
    "default_role_specs",
    "as_model_callable",
    "bound_model_id",
    "normalize_messages",
    "normalize_response_format",
    "parse_backend_spec",
    "parse_role_spec",
    "parse_role_specs",
]
