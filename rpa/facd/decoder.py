"""Shared-history, shared-token FACD contrastive decoding."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rpa.backends import BranchState, ChatMessage, LogitsBackend, normalize_messages

from .errors import FACDConfigurationError, FACDDecoderError


@dataclass(frozen=True)
class DualBranchPrompt:
    """Two system prompts followed by one immutable shared conversation tail.

    A caller constructs any random/profile rendering once before creating this
    value.  Both branches then receive byte-identical user/assistant history,
    preventing the old duplicated-history and prompt-divergence failure modes.
    """

    positive_system: str
    negative_system: str
    shared_messages: tuple[ChatMessage, ...] = tuple()

    def __post_init__(self) -> None:
        if not isinstance(self.positive_system, str) or not self.positive_system:
            raise FACDConfigurationError("positive_system must be non-empty text.")
        if not isinstance(self.negative_system, str) or not self.negative_system:
            raise FACDConfigurationError("negative_system must be non-empty text.")
        copied = []
        for index, message in enumerate(self.shared_messages):
            normalized = normalize_messages((message,))[0]
            if normalized["role"] in {"system", "developer"}:
                raise FACDConfigurationError(
                    f"Shared message {index} must not introduce another system prompt."
                )
            copied.append(normalized)
        object.__setattr__(self, "shared_messages", tuple(copied))

    @property
    def positive_messages(self) -> tuple[ChatMessage, ...]:
        """Return the positive prompt plus a fresh copy of the shared tail."""

        return (
            ChatMessage(role="system", content=self.positive_system),
            *(ChatMessage(**message) for message in self.shared_messages),
        )

    @property
    def negative_messages(self) -> tuple[ChatMessage, ...]:
        """Return the negative prompt plus the same shared tail."""

        return (
            ChatMessage(role="system", content=self.negative_system),
            *(ChatMessage(**message) for message in self.shared_messages),
        )


def build_dual_branch_prompt(
    positive_system: str,
    negative_system: str,
    shared_messages: Sequence[Mapping[str, str]],
) -> DualBranchPrompt:
    """Defensively copy one history into a dual-branch prompt value."""

    return DualBranchPrompt(
        positive_system=positive_system,
        negative_system=negative_system,
        shared_messages=tuple(
            ChatMessage(role=message.get("role", ""), content=message.get("content", ""))
            for message in shared_messages
        ),
    )


def combine_logits(positive_logits: Any, negative_logits: Any, alpha: float = 1.0) -> Any:
    """Compute ``z_tilde = z_pos + alpha * (z_pos - z_neg)`` exactly."""

    if not math.isfinite(alpha) or alpha < 0:
        raise FACDConfigurationError("alpha must be a finite non-negative number.")
    try:
        if positive_logits.shape != negative_logits.shape:
            raise FACDDecoderError(
                "Positive and negative branches produced different vocabulary shapes."
            )
        return positive_logits + alpha * (positive_logits - negative_logits)
    except FACDDecoderError:
        raise
    except Exception as exc:
        raise FACDDecoderError(f"Could not combine branch logits ({type(exc).__name__}).") from exc


@dataclass(frozen=True)
class ContrastiveDecodeResult:
    """Generated text and token IDs from one FACD decode."""

    text: str
    token_ids: tuple[int, ...]


def decode_shared_prefix(
    backend: LogitsBackend,
    prompt: DualBranchPrompt,
    *,
    alpha: float = 1.0,
    max_new_tokens: int = 512,
) -> ContrastiveDecodeResult:
    """Greedily decode both branches while feeding each the same chosen token."""

    if getattr(backend, "kind", None) != "gpu" or not getattr(backend, "supports_logits", False):
        raise FACDConfigurationError(
            "Contrastive decoding requires a GPU backend with token logits."
        )
    if max_new_tokens <= 0:
        raise FACDConfigurationError("max_new_tokens must be positive.")
    if not math.isfinite(alpha) or alpha < 0:
        raise FACDConfigurationError("alpha must be a finite non-negative number.")
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - required by GPU backend
        raise FACDConfigurationError("Contrastive decoding requires PyTorch.") from exc

    generated = []
    stop_ids = set(backend.eos_token_ids)
    try:
        with torch.inference_mode():
            positive_state: BranchState = backend.prefill(prompt.positive_messages)
            negative_state: BranchState = backend.prefill(prompt.negative_messages)
            for step in range(max_new_tokens):
                logits = combine_logits(positive_state.logits, negative_state.logits, alpha)
                token_id = int(torch.argmax(logits, dim=-1).item())
                if token_id in stop_ids:
                    break
                generated.append(token_id)
                if step + 1 < max_new_tokens:
                    # The exact same token advances both caches.  No branch owns
                    # or mutates a separate copy of conversation history.
                    positive_state = backend.advance(positive_state, token_id)
                    negative_state = backend.advance(negative_state, token_id)
    except (FACDConfigurationError, FACDDecoderError):
        raise
    except Exception as exc:
        raise FACDDecoderError(f"Contrastive generation failed ({type(exc).__name__}).") from exc
    return ContrastiveDecodeResult(
        text=backend.decode_token_ids(generated), token_ids=tuple(generated)
    )
