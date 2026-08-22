"""GPU-backed Hugging Face text generation with FACD logits access."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .base import (
    BackendConfigurationError,
    BackendError,
    BranchState,
    normalize_messages,
)


@dataclass(frozen=True)
class HuggingFaceLoadOptions:
    """Options used when loading a causal language model onto local GPUs."""

    dtype: str = "bfloat16"
    gpu_ids: tuple[int, ...] | None = None
    headroom_gib: int = 4
    trust_remote_code: bool = False

    def __post_init__(self) -> None:
        if self.headroom_gib < 0:
            raise BackendConfigurationError("headroom_gib must be non-negative.")
        if self.gpu_ids is not None and not self.gpu_ids:
            raise BackendConfigurationError("gpu_ids must contain at least one GPU.")
        if self.gpu_ids is not None and len(set(self.gpu_ids)) != len(self.gpu_ids):
            raise BackendConfigurationError("gpu_ids must not contain duplicates.")


class HuggingFaceTextBackend:
    """A stateless chat facade around a loaded causal language model.

    Constructing the class directly is useful for tests or pre-loaded models.
    Production callers normally use :meth:`from_pretrained`, which refuses to
    fall back to CPU when no CUDA device is available.
    """

    kind = "gpu"
    supports_logits = True

    def __init__(
        self,
        model_name: str,
        *,
        model: Any,
        tokenizer: Any,
        chat_template_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if not model_name.strip():
            raise BackendConfigurationError("model_name must not be empty.")
        self.model_name = model_name
        self.model = model
        self.tokenizer = tokenizer
        self.chat_template_kwargs = dict(chat_template_kwargs or {})

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        *,
        tokenizer_name: str | None = None,
        options: HuggingFaceLoadOptions | None = None,
        model_kwargs: Mapping[str, Any] | None = None,
        tokenizer_kwargs: Mapping[str, Any] | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
    ) -> HuggingFaceTextBackend:
        """Load a causal LM on selected CUDA devices without CPU fallback."""

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise BackendConfigurationError(
                "The GPU backend requires PyTorch and Transformers."
            ) from exc

        selected = options or HuggingFaceLoadOptions()
        if not torch.cuda.is_available():
            raise BackendConfigurationError(
                "CUDA is unavailable; the GPU backend will not fall back to CPU."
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
            free_gib = free_bytes // (1024**3)
            usable_gib = int(free_gib) - selected.headroom_gib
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
            # A single requested GPU means exactly that device.  Explicit
            # placement prevents Accelerate from quietly offloading layers to
            # CPU or disk while still presenting the backend as ``gpu``.
            device_map: Any = {"": gpu_ids[0]} if len(gpu_ids) == 1 else "auto"
            load_options.setdefault("device_map", device_map)
            load_options.setdefault("max_memory", max_memory)
            # ``torch_dtype`` is supported throughout the declared
            # Transformers range (>=4.51).  The shorter ``dtype`` alias was
            # added later and would break installations at our lower bound.
            load_options.setdefault("torch_dtype", dtype)
            load_options.setdefault("trust_remote_code", selected.trust_remote_code)
            model = AutoModelForCausalLM.from_pretrained(model_name, **load_options)
            model.eval()
            non_cuda = {
                str(parameter.device)
                for parameter in model.parameters()
                if getattr(parameter.device, "type", None) != "cuda"
            }
            if non_cuda:
                devices = ", ".join(sorted(non_cuda))
                raise BackendConfigurationError(
                    f"GPU model placement used a non-CUDA device: {devices}."
                )
        except Exception as exc:  # pragma: no cover - model/network dependent
            raise BackendError(
                f"Failed to load Hugging Face model {model_name!r} ({type(exc).__name__})."
            ) from exc
        return cls(
            model_name,
            model=model,
            tokenizer=tokenizer,
            chat_template_kwargs=chat_template_kwargs,
        )

    def __repr__(self) -> str:
        return f"HuggingFaceTextBackend(model_name={self.model_name!r})"

    @property
    def input_device(self) -> Any:
        """Return the device hosting the model's input embeddings."""

        try:
            device = self.model.get_input_embeddings().weight.device
        except Exception as exc:
            raise BackendConfigurationError("Could not determine the model input device.") from exc
        if getattr(device, "type", None) != "cuda":
            raise BackendConfigurationError(
                "The GPU backend's input embeddings are not on a CUDA device."
            )
        return device

    def render_messages(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        add_generation_prompt: bool = True,
    ) -> str:
        """Render validated messages through the tokenizer's chat template."""

        normalized = normalize_messages(messages)
        try:
            prompt = self.tokenizer.apply_chat_template(
                list(normalized),
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **self.chat_template_kwargs,
            )
        except Exception as exc:
            raise BackendError(f"Chat template rendering failed ({type(exc).__name__}).") from exc
        if not isinstance(prompt, str):
            raise BackendError("The tokenizer chat template did not return text.")
        return prompt

    def _encode(self, messages: Sequence[Mapping[str, str]]) -> dict[str, Any]:
        prompt = self.render_messages(messages)
        try:
            encoded = self.tokenizer(
                prompt,
                return_tensors="pt",
                add_special_tokens=False,
            )
            result = {key: value.to(self.input_device) for key, value in dict(encoded).items()}
        except Exception as exc:
            if isinstance(exc, BackendError):
                raise
            raise BackendError(f"Prompt tokenization failed ({type(exc).__name__}).") from exc
        if "input_ids" not in result:
            raise BackendError("Tokenizer output is missing input_ids.")
        if result["input_ids"].shape[0] != 1:
            raise BackendError("Only single-conversation batches are supported.")
        return result

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> str:
        """Generate one bounded local response with an optional RNG override.

        A seeded call forks and restores the visible CPU/CUDA RNG states.  The
        override is therefore reproducible without contaminating later model
        calls that rely on the process-wide PyTorch generators.
        """

        if max_tokens <= 0:
            raise BackendConfigurationError("max_tokens must be positive.")
        if temperature < 0:
            raise BackendConfigurationError("temperature must be non-negative.")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise BackendConfigurationError("seed must be an integer when supplied.")
        encoded = self._encode(messages)
        input_length = int(encoded["input_ids"].shape[-1])
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            generation_kwargs["temperature"] = temperature
        try:
            if seed is None:
                output = self.model.generate(**encoded, **generation_kwargs)
            else:
                import torch

                # Explicitly list visible devices to avoid fork_rng's all-GPU
                # warning.  ``manual_seed`` initializes the forked CPU and CUDA
                # generators, all of which are restored when the context exits.
                devices = range(torch.cuda.device_count())
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(seed)
                    output = self.model.generate(**encoded, **generation_kwargs)
            generated = output[0, input_length:].tolist()
        except Exception as exc:
            raise BackendError(f"Local text generation failed ({type(exc).__name__}).") from exc
        return self.decode_token_ids(generated)

    def prefill(self, messages: Sequence[Mapping[str, str]]) -> BranchState:
        """Run one branch prompt and return cached next-token logits."""

        encoded = self._encode(messages)
        try:
            output = self.model(**encoded, use_cache=True, return_dict=True)
            logits = output.logits[:, -1, :]
            cache = output.past_key_values
        except Exception as exc:
            raise BackendError(f"Model prefill failed ({type(exc).__name__}).") from exc
        return BranchState(
            logits=logits,
            past_key_values=cache,
            sequence_length=int(encoded["input_ids"].shape[-1]),
        )

    def advance(self, state: BranchState, token_id: int) -> BranchState:
        """Advance an existing cache by exactly one shared generated token."""

        try:
            import torch

            input_ids = torch.tensor([[token_id]], dtype=torch.long, device=self.input_device)
            attention_mask = torch.ones(
                (1, state.sequence_length + 1),
                dtype=torch.long,
                device=self.input_device,
            )
            output = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=state.past_key_values,
                use_cache=True,
                return_dict=True,
            )
        except Exception as exc:
            raise BackendError(f"Model decode step failed ({type(exc).__name__}).") from exc
        return BranchState(
            logits=output.logits[:, -1, :],
            past_key_values=output.past_key_values,
            sequence_length=state.sequence_length + 1,
        )

    def decode_token_ids(self, token_ids: Sequence[int]) -> str:
        """Decode generated IDs while removing model control tokens."""

        return str(
            self.tokenizer.decode(
                list(token_ids),
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        )

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        """Collect configured EOS token IDs in deterministic order."""

        raw_ids = []
        generation_config = getattr(self.model, "generation_config", None)
        configured = getattr(generation_config, "eos_token_id", None)
        if isinstance(configured, int):
            raw_ids.append(configured)
        elif configured is not None:
            raw_ids.extend(int(value) for value in configured)
        tokenizer_eos = getattr(self.tokenizer, "eos_token_id", None)
        if tokenizer_eos is not None:
            raw_ids.append(int(tokenizer_eos))
        return tuple(dict.fromkeys(raw_ids))
