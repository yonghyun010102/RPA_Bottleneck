"""CUDA-only Hugging Face embedding backend."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .base import BackendConfigurationError, BackendError
from .huggingface import HuggingFaceLoadOptions


class HuggingFaceEmbeddingBackend:
    """Create normalized embeddings with masked mean pooling on a GPU model."""

    kind = "gpu"
    supports_logits = False

    def __init__(
        self,
        model_name: str,
        *,
        model: Any,
        tokenizer: Any,
        max_length: int = 512,
        batch_size: int = 32,
    ) -> None:
        if not model_name.strip():
            raise BackendConfigurationError("model_name must not be empty.")
        if max_length <= 0 or batch_size <= 0:
            raise BackendConfigurationError("max_length and batch_size must be positive.")
        self.model_name = model_name
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.batch_size = batch_size

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        *,
        tokenizer_name: str | None = None,
        options: HuggingFaceLoadOptions | None = None,
        model_kwargs: Mapping[str, Any] | None = None,
        tokenizer_kwargs: Mapping[str, Any] | None = None,
        max_length: int = 512,
        batch_size: int = 32,
    ) -> HuggingFaceEmbeddingBackend:
        """Load an explicit encoder model ID on selected CUDA devices."""

        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise BackendConfigurationError(
                "The GPU embedding backend requires PyTorch and Transformers."
            ) from exc
        selected = options or HuggingFaceLoadOptions()
        if not torch.cuda.is_available():
            raise BackendConfigurationError(
                "CUDA is unavailable; the embedding backend will not use CPU."
            )
        available = torch.cuda.device_count()
        gpu_ids = selected.gpu_ids or tuple(range(available))
        invalid = [index for index in gpu_ids if index < 0 or index >= available]
        if invalid:
            raise BackendConfigurationError(
                f"Requested CUDA device IDs are unavailable: {invalid}."
            )
        dtype = getattr(torch, selected.dtype, None)
        if dtype is None or not isinstance(dtype, torch.dtype):
            raise BackendConfigurationError(f"Unsupported PyTorch dtype {selected.dtype!r}.")
        max_memory: dict[int, str] = {}
        for index in gpu_ids:
            free_bytes, _ = torch.cuda.mem_get_info(index)
            usable_gib = int(free_bytes // (1024**3)) - selected.headroom_gib
            if usable_gib <= 0:
                raise BackendConfigurationError(
                    f"CUDA device {index} lacks the requested memory headroom."
                )
            max_memory[index] = f"{usable_gib}GiB"

        tokenizer_options = dict(tokenizer_kwargs or {})
        tokenizer_options.setdefault("trust_remote_code", selected.trust_remote_code)
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_name or model_name, **tokenizer_options
            )
            load_options = dict(model_kwargs or {})
            device_map: Any = {"": gpu_ids[0]} if len(gpu_ids) == 1 else "auto"
            load_options.setdefault("device_map", device_map)
            load_options.setdefault("max_memory", max_memory)
            # Keep compatibility with the declared Transformers >=4.51 floor;
            # the newer ``dtype`` alias is not available across that range.
            load_options.setdefault("torch_dtype", dtype)
            load_options.setdefault("trust_remote_code", selected.trust_remote_code)
            model = AutoModel.from_pretrained(model_name, **load_options)
            model.eval()
            non_cuda = {
                str(parameter.device)
                for parameter in model.parameters()
                if getattr(parameter.device, "type", None) != "cuda"
            }
            if non_cuda:
                devices = ", ".join(sorted(non_cuda))
                raise BackendConfigurationError(
                    f"GPU embedding placement used a non-CUDA device: {devices}."
                )
        except Exception as exc:  # pragma: no cover - model/network dependent
            raise BackendError(
                f"Failed to load Hugging Face embedding model {model_name!r} "
                f"({type(exc).__name__})."
            ) from exc
        return cls(
            model_name,
            model=model,
            tokenizer=tokenizer,
            max_length=max_length,
            batch_size=batch_size,
        )

    def __repr__(self) -> str:
        return f"HuggingFaceEmbeddingBackend(model_name={self.model_name!r})"

    @property
    def input_device(self) -> Any:
        """Return the CUDA device holding the encoder input embeddings."""

        try:
            device = self.model.get_input_embeddings().weight.device
        except Exception as exc:
            raise BackendConfigurationError(
                "Could not determine the embedding model input device."
            ) from exc
        if getattr(device, "type", None) != "cuda":
            raise BackendConfigurationError(
                "The embedding model's input embeddings are not on CUDA."
            )
        return device

    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        """Return L2-normalized masked-mean embeddings in input order."""

        values = tuple(texts)
        if not values or any(not isinstance(text, str) or not text for text in values):
            raise BackendConfigurationError("texts must contain at least one non-empty string.")
        try:
            import torch
            import torch.nn.functional as functional

            vectors = []
            with torch.inference_mode():
                for start in range(0, len(values), self.batch_size):
                    batch = list(values[start : start + self.batch_size])
                    encoded = self.tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                    encoded = {
                        key: tensor.to(self.input_device) for key, tensor in dict(encoded).items()
                    }
                    output = self.model(**encoded, return_dict=True)
                    hidden = output.last_hidden_state
                    attention = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * attention).sum(dim=1) / attention.sum(dim=1).clamp_min(1e-9)
                    normalized = functional.normalize(pooled, p=2, dim=1)
                    vectors.extend(normalized.float().cpu().tolist())
        except Exception as exc:
            if isinstance(exc, BackendError):
                raise
            raise BackendError(
                f"Local embedding generation failed ({type(exc).__name__})."
            ) from exc
        return tuple(tuple(float(number) for number in row) for row in vectors)
