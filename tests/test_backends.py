"""Unit tests for provider-neutral model backends."""

from __future__ import annotations

import os
import traceback
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rpa.backends import (
    BackendAuthenticationError,
    BackendConfigurationError,
    BackendRequestError,
    HuggingFaceEmbeddingBackend,
    HuggingFaceLoadOptions,
    HuggingFaceTextBackend,
    OpenRouterBackend,
    RetryPolicy,
    as_model_callable,
    default_role_specs,
    normalize_response_format,
    parse_backend_spec,
    parse_role_spec,
    parse_role_specs,
)


class _RecordingEndpoint:
    def __init__(self, responses=None, error: Exception | None = None):
        self.responses = list(responses or [])
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.responses.pop(0)


def _client(chat_endpoint, embedding_endpoint=None):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=chat_endpoint),
        embeddings=embedding_endpoint or _RecordingEndpoint(),
    )


class BackendSpecTests(unittest.TestCase):
    def test_backend_and_role_parsing(self):
        self.assertEqual(parse_backend_spec("api:openai/model").kind, "openrouter")
        parsed = parse_role_spec("actor=gpu:org/model")
        self.assertEqual(parsed.role, "actor")
        self.assertEqual(parsed.backend.model, "org/model")

    def test_role_overrides_are_unique(self):
        defaults = default_role_specs({"actor": "local/actor", "judge": "remote/judge"})
        self.assertEqual(defaults["actor"].kind, "gpu")
        self.assertEqual(defaults["judge"].kind, "openrouter")
        result = parse_role_specs(["judge=gpu:local/judge"], defaults=defaults)
        self.assertEqual(result["judge"].kind, "gpu")
        with self.assertRaises(BackendConfigurationError):
            parse_role_specs(["judge=gpu:a", "judge=openrouter:b"], defaults=defaults)

    def test_response_format_normalization(self):
        self.assertEqual(normalize_response_format("json"), {"type": "json_object"})
        with self.assertRaises(BackendConfigurationError):
            normalize_response_format("yaml")


class OpenRouterTests(unittest.TestCase):
    def test_transport_retry_policy_has_a_hard_upper_bound(self):
        with self.assertRaises(BackendConfigurationError):
            RetryPolicy(max_attempts=2)

    def test_missing_environment_credential_fails_explicitly(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(BackendConfigurationError) as caught:
                OpenRouterBackend("provider/model")
        self.assertIn("OPENROUTER_API_KEY", str(caught.exception))

    def test_chat_disables_fallback_and_never_forwards_adapter_metadata(self):
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))]
        )
        endpoint = _RecordingEndpoint([response])
        backend = OpenRouterBackend("provider/model", client=_client(endpoint))
        callable_model = as_model_callable(backend)
        answer = callable_model(
            [{"role": "user", "content": "question"}],
            response_format="json",
            metadata={"profile_id": "internal-only"},
        )
        self.assertEqual(answer, "answer")
        request = endpoint.calls[0]
        self.assertFalse(request["extra_body"]["provider"]["allow_fallbacks"])
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertNotIn("metadata", request)

    def test_chat_forwards_an_explicit_seed_only_when_supplied(self):
        responses = [
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="one"))]),
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="two"))]),
        ]
        endpoint = _RecordingEndpoint(responses)
        backend = OpenRouterBackend("provider/model", client=_client(endpoint))
        callable_model = as_model_callable(backend)

        self.assertEqual(
            callable_model([{"role": "user", "content": "seeded"}], seed=987_654),
            "one",
        )
        self.assertEqual(
            callable_model([{"role": "user", "content": "unseeded"}]),
            "two",
        )
        self.assertEqual(endpoint.calls[0]["seed"], 987_654)
        self.assertNotIn("seed", endpoint.calls[1])

    def test_embedding_order_is_stable(self):
        endpoint = _RecordingEndpoint(
            [
                SimpleNamespace(
                    data=[
                        SimpleNamespace(index=1, embedding=[3, 4]),
                        SimpleNamespace(index=0, embedding=[1, 2]),
                    ]
                )
            ]
        )
        backend = OpenRouterBackend(
            "provider/chat",
            embedding_model="provider/embed",
            client=_client(_RecordingEndpoint(), endpoint),
        )
        self.assertEqual(backend.embed(["a", "b"]), ((1.0, 2.0), (3.0, 4.0)))
        self.assertFalse(endpoint.calls[0]["extra_body"]["provider"]["allow_fallbacks"])

    def test_transport_attempt_is_single_and_error_text_is_redacted(self):
        private_fragment = "do-not-expose-this-value"
        endpoint = _RecordingEndpoint(error=RuntimeError(private_fragment))
        sleeps = []
        backend = OpenRouterBackend(
            "provider/model",
            retry_policy=RetryPolicy(
                max_attempts=1,
                timeout_seconds=2,
                initial_backoff_seconds=0.1,
                max_backoff_seconds=0.2,
            ),
            client=_client(endpoint),
            sleep=sleeps.append,
        )
        with self.assertRaises(BackendRequestError) as caught:
            backend.chat([{"role": "user", "content": "hello"}])
        self.assertEqual(len(endpoint.calls), 1)
        self.assertEqual(sleeps, [])
        self.assertNotIn(private_fragment, str(caught.exception))
        rendered_traceback = "".join(traceback.format_exception(caught.exception))
        self.assertNotIn(private_fragment, rendered_traceback)

    def test_authentication_failure_is_terminal_and_sanitized(self):
        error = RuntimeError("credential details must not escape")
        error.status_code = 401
        endpoint = _RecordingEndpoint(error=error)
        backend = OpenRouterBackend("provider/model", client=_client(endpoint))
        with self.assertRaises(BackendAuthenticationError) as caught:
            backend.chat([{"role": "user", "content": "hello"}])
        self.assertEqual(len(endpoint.calls), 1)
        self.assertNotIn("credential details", str(caught.exception))


class LocalBackendTests(unittest.TestCase):
    def test_declared_transformers_floor_uses_torch_dtype_loader_keyword(self):
        """Both GPU loaders use the keyword supported by Transformers 4.51."""

        class FakeModel:
            def eval(self):
                return self

            def parameters(self):
                return iter(())

        options = HuggingFaceLoadOptions(gpu_ids=(0,))
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count", return_value=1),
            patch("torch.cuda.mem_get_info", return_value=(20 * 1024**3, 24 * 1024**3)),
            patch("transformers.AutoTokenizer.from_pretrained", return_value=object()),
            patch(
                "transformers.AutoModelForCausalLM.from_pretrained",
                return_value=FakeModel(),
            ) as text_loader,
        ):
            HuggingFaceTextBackend.from_pretrained("org/text", options=options)
        text_kwargs = text_loader.call_args.kwargs
        self.assertIn("torch_dtype", text_kwargs)
        self.assertNotIn("dtype", text_kwargs)

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count", return_value=1),
            patch("torch.cuda.mem_get_info", return_value=(20 * 1024**3, 24 * 1024**3)),
            patch("transformers.AutoTokenizer.from_pretrained", return_value=object()),
            patch("transformers.AutoModel.from_pretrained", return_value=FakeModel()) as encoder,
        ):
            HuggingFaceEmbeddingBackend.from_pretrained("org/embed", options=options)
        encoder_kwargs = encoder.call_args.kwargs
        self.assertIn("torch_dtype", encoder_kwargs)
        self.assertNotIn("dtype", encoder_kwargs)

    def test_huggingface_chat_template_is_provider_neutral(self):
        class Tokenizer:
            eos_token_id = 7

            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                self.kwargs = kwargs
                return "rendered"

        tokenizer = Tokenizer()
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[7, 8]))
        backend = HuggingFaceTextBackend("org/model", model=model, tokenizer=tokenizer)
        prompt = backend.render_messages([{"role": "user", "content": "hello"}])
        self.assertEqual(prompt, "rendered")
        self.assertEqual(tokenizer.messages[0]["content"], "hello")
        self.assertEqual(backend.eos_token_ids, (7, 8))
        # The callable must compare a CLI model ID with model_name, not with the
        # in-memory model object stored on ``backend.model``.
        backend.chat = lambda messages, **kwargs: "ok"
        self.assertEqual(
            as_model_callable(backend)([{"role": "user", "content": "hello"}], model="org/model"),
            "ok",
        )

    def test_gpu_json_format_is_advisory_and_actor_options_are_rejected(self):
        class LocalBackend:
            kind = "gpu"
            supports_logits = True
            model_name = "local/model"

            def chat(self, messages, *, max_tokens=512, temperature=0.0):
                self.call = (messages, max_tokens, temperature)
                return "{}"

        backend = LocalBackend()
        callable_model = as_model_callable(backend)
        self.assertEqual(
            callable_model([{"role": "user", "content": "json"}], response_format="json"),
            "{}",
        )
        with self.assertRaises(BackendConfigurationError):
            callable_model(
                [{"role": "user", "content": "actor"}],
                actor_options={"components": "filter"},
            )

    def test_local_callable_seed_override_is_forwarded_exactly(self):
        class LocalBackend:
            kind = "gpu"
            supports_logits = True
            model_name = "local/model"

            def chat(self, messages, *, max_tokens=512, temperature=0.0, seed=None):
                self.call = (messages, max_tokens, temperature, seed)
                return "seeded"

        backend = LocalBackend()
        result = as_model_callable(backend)([{"role": "user", "content": "hello"}], seed=12_345)
        self.assertEqual(result, "seeded")
        self.assertEqual(backend.call[3], 12_345)

    def test_huggingface_seed_override_is_repeatable_and_restores_rng(self):
        import torch

        class RandomModel:
            generation_config = SimpleNamespace(eos_token_id=7)

            def generate(self, **kwargs):
                token = torch.randint(10, 100, (1, 1))
                return torch.cat((kwargs["input_ids"], token), dim=1)

        class Tokenizer:
            eos_token_id = 7

            def decode(self, token_ids, **kwargs):
                return str(token_ids)

        backend = HuggingFaceTextBackend("local/model", model=RandomModel(), tokenizer=Tokenizer())
        encoded = {"input_ids": torch.tensor([[1, 2]])}
        messages = [{"role": "user", "content": "hello"}]
        with (
            patch.object(HuggingFaceTextBackend, "_encode", return_value=encoded),
            patch("torch.cuda.device_count", return_value=0),
        ):
            torch.manual_seed(999)
            first_state = torch.get_rng_state().clone()
            first = backend.chat(messages, temperature=0.7, seed=321)
            self.assertTrue(torch.equal(torch.get_rng_state(), first_state))

            torch.manual_seed(123_456)
            second_state = torch.get_rng_state().clone()
            second = backend.chat(messages, temperature=0.7, seed=321)
            self.assertTrue(torch.equal(torch.get_rng_state(), second_state))

        self.assertEqual(first, second)

    def test_embedding_constructor_requires_positive_bounds(self):
        with self.assertRaises(BackendConfigurationError):
            HuggingFaceEmbeddingBackend(
                "org/embed",
                model=object(),
                tokenizer=object(),
                batch_size=0,
            )


if __name__ == "__main__":
    unittest.main()
