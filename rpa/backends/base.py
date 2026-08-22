"""Shared types and errors for model backends.

The backend layer intentionally exposes small, typed interfaces.  Benchmark code
can therefore choose a provider without depending on provider-specific response
objects or retaining mutable conversation history inside a backend instance.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypedDict

BackendKind = Literal["gpu", "openrouter"]


class ChatMessage(TypedDict):
    """A provider-independent chat message."""

    role: str
    content: str


class BackendError(RuntimeError):
    """Base class for backend failures safe to display to a user."""


class BackendConfigurationError(BackendError):
    """Raised when a backend cannot be configured as requested."""


class BackendAuthenticationError(BackendConfigurationError):
    """Raised for credentials that a remote provider rejects.

    Authentication failures are configuration failures, not sample-level model
    failures.  Benchmark protocols therefore abort the whole run immediately
    instead of retrying the same invalid credential for every sample.
    """


class BackendRequestError(BackendError):
    """Raised after a bounded remote request fails."""


@dataclass(frozen=True)
class BranchState:
    """Cached state and next-token logits for one decoder branch.

    ``logits`` and ``past_key_values`` deliberately use ``Any``.  Their concrete
    classes depend on the installed PyTorch and Transformers versions, while the
    public decoder protocol only needs to pass them back to the same backend.
    """

    logits: Any
    past_key_values: Any
    sequence_length: int


class ChatBackend(Protocol):
    """Structural interface implemented by ordinary chat backends."""

    kind: BackendKind
    supports_logits: bool

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> str:
        """Return one assistant response for the supplied immutable history."""


class LogitsBackend(Protocol):
    """Structural interface required by FACD contrastive decoding."""

    kind: BackendKind
    supports_logits: bool

    def prefill(self, messages: Sequence[Mapping[str, str]]) -> BranchState:
        """Encode one branch and return its first next-token distribution."""

    def advance(self, state: BranchState, token_id: int) -> BranchState:
        """Advance a branch cache with a token shared by both FACD branches."""

    def decode_token_ids(self, token_ids: Sequence[int]) -> str:
        """Decode generated token IDs without retaining backend state."""

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        """Return token IDs that terminate generation."""


_ALLOWED_MESSAGE_ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})


def normalize_messages(
    messages: Sequence[Mapping[str, str]],
) -> tuple[ChatMessage, ...]:
    """Validate and defensively copy chat messages.

    Returning fresh dictionaries prevents a provider client or caller from
    mutating the history used by another FACD branch.
    """

    normalized = []
    for index, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content")
        if role not in _ALLOWED_MESSAGE_ROLES:
            raise BackendConfigurationError(f"Message {index} has unsupported role {role!r}.")
        if not isinstance(content, str):
            raise BackendConfigurationError(f"Message {index} content must be a string.")
        normalized.append(ChatMessage(role=role, content=content))
    if not normalized:
        raise BackendConfigurationError("At least one chat message is required.")
    return tuple(normalized)
