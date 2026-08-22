"""Lazy construction of role-specific GPU and OpenRouter backends.

The command layer owns one :class:`BackendRegistry` per process.  Models are
loaded only when a stage needs their role, which keeps lightweight commands
such as profile validation from importing PyTorch or requiring an API key.
"""

from __future__ import annotations

import gc
from collections.abc import Mapping
from typing import Any

from .backends import (
    BackendConfigurationError,
    HuggingFaceEmbeddingBackend,
    HuggingFaceLoadOptions,
    HuggingFaceTextBackend,
    OpenRouterBackend,
    as_model_callable,
)
from .config import RoleConfig, role_config


def parse_gpu_ids(device: str) -> tuple[int, ...]:
    """Translate a CLI device selector to logical CUDA device indices.

    CUDA already remaps physical devices according to ``CUDA_VISIBLE_DEVICES``;
    therefore ``auto`` and ``cuda`` deliberately select logical device zero,
    i.e. the first device visible to this process.
    """

    value = device.strip().lower()
    if value in {"", "auto", "cuda"}:
        return (0,)
    if value.startswith("cuda:"):
        value = value.removeprefix("cuda:")
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part.isdigit() for part in parts):
        raise BackendConfigurationError(
            "GPU devices must be 'auto', 'cuda', 'cuda:N', or comma-separated indices."
        )
    indices = tuple(int(part) for part in parts)
    if len(indices) != len(set(indices)):
        raise BackendConfigurationError("GPU device indices must not contain duplicates.")
    return indices


class BackendRegistry:
    """Create and cache exact model backends for configured command roles."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = config
        self._chat_backends: dict[str, Any] = {}
        self._embedding_backends: dict[str, Any] = {}

    def spec(self, role: str) -> RoleConfig:
        """Return the validated backend specification for ``role``."""

        return role_config(self.config, role)

    @staticmethod
    def _load_options(spec: RoleConfig) -> HuggingFaceLoadOptions:
        return HuggingFaceLoadOptions(gpu_ids=parse_gpu_ids(spec.device))

    def chat_backend(self, role: str) -> Any:
        """Return a lazily constructed text-generation backend for ``role``."""

        if role in self._chat_backends:
            return self._chat_backends[role]
        spec = self.spec(role)
        if spec.backend == "openrouter":
            backend = OpenRouterBackend(spec.model)
        else:
            template_options: dict[str, Any] = {}
            if "qwen3" in spec.model.lower():
                # Qwen3 reasoning is unnecessary for role-play and can leak
                # hidden analysis into short benchmark answers.
                template_options["enable_thinking"] = False
            backend = HuggingFaceTextBackend.from_pretrained(
                spec.model,
                options=self._load_options(spec),
                chat_template_kwargs=template_options,
            )
        self._chat_backends[role] = backend
        return backend

    def callable(self, role: str, *, default_max_tokens: int = 512) -> Any:
        """Adapt a configured chat backend to the benchmark callable contract."""

        return as_model_callable(self.chat_backend(role), default_max_tokens=default_max_tokens)

    def embedding_backend(self, role: str = "embedding") -> Any:
        """Return the configured batched embedding backend."""

        if role in self._embedding_backends:
            return self._embedding_backends[role]
        spec = self.spec(role)
        if spec.backend == "openrouter":
            backend = OpenRouterBackend(spec.model, embedding_model=spec.model)
        else:
            backend = HuggingFaceEmbeddingBackend.from_pretrained(
                spec.model,
                options=self._load_options(spec),
            )
        self._embedding_backends[role] = backend
        return backend

    def release(self) -> None:
        """Drop local references and return unused CUDA memory to the allocator."""

        self._chat_backends.clear()
        self._embedding_backends.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
