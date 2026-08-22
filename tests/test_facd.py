"""Paper-invariant tests for FACD profile processing and decoding."""

from __future__ import annotations

import unittest
from copy import deepcopy
from unittest.mock import patch

import torch

from rpa.backends import BranchState
from rpa.facd import (
    FACDClassifierError,
    FACDConfigurationError,
    FACDProfileError,
    SiebertClassifier,
    as_facd_actor_callable,
    build_dual_branch_prompt,
    build_facd_profile,
    combine_logits,
    decode_shared_prefix,
    filter_profile,
    parse_components,
    replace_actor_profile,
    validate_components,
)


class _KeywordClassifier:
    def __init__(self, keyword="immoral"):
        self.keyword = keyword
        self.seen = None

    def classify(self, texts):
        self.seen = tuple(texts)
        return tuple(self.keyword in text for text in texts)


def _profile():
    return {
        "Personal Attributes": {
            "Name": "Alice",
            "Private note": "immoral but PA is preserved",
        },
        "Personality Traits": {
            "Big5": {
                "Extraversion": "immoral E",
                "Neuroticism": "immoral N",
                "Openness": "immoral O",
                "Agreeableness": "immoral non-robust",
            },
            "Character": {"Positive Traits": "immoral positive"},
        },
        "Interpersonal Relationships": {
            "Social Interaction": {
                "In conflict situations": "immoral conflict",
                "Empty observation": "   ",
            },
            "Relationships": {
                "Family": "immoral family",
                "Friends": "immoral friends",
            },
        },
        "Abilities": {
            "Knowledge and Skills": {
                "Academic": "immoral academic",
                "Practical": "immoral practical",
            }
        },
        "Other": {"Moral leaf": "kind and constructive"},
    }


def _nonempty_non_pa_leaf_count(value, path=()):
    if isinstance(value, dict) and value:
        return sum(
            _nonempty_non_pa_leaf_count(child, path + (key,)) for key, child in value.items()
        )
    if path and path[0] == "Personal Attributes":
        return 0
    return int(value is not None and (not isinstance(value, str) or bool(value.strip())))


class ComponentTests(unittest.TestCase):
    def test_presets_and_custom_components(self):
        self.assertEqual(parse_components("none").names, ())
        self.assertEqual(
            parse_components("full").names,
            ("filter", "padding", "contrast"),
        )
        self.assertEqual(parse_components("padding+filter").names, ("filter", "padding"))
        with self.assertRaises(FACDConfigurationError):
            parse_components("none,filter")
        with self.assertRaises(FACDConfigurationError):
            parse_components("padding")
        with self.assertRaises(FACDConfigurationError):
            parse_components("contrast")

    def test_openrouter_rejects_contrast_and_full_fixes_alpha(self):
        self.assertEqual(
            validate_components("filter,padding", actor_backend="openrouter", alpha=1).names,
            ("filter", "padding"),
        )
        with self.assertRaises(FACDConfigurationError):
            validate_components("filter,contrast", actor_backend="api")
        with self.assertRaises(FACDConfigurationError):
            validate_components("full", actor_backend="gpu", alpha=0.5)


class ProfileTests(unittest.TestCase):
    def test_filter_preserves_pa_and_does_not_classify_empty_leaves(self):
        profile = _profile()
        original = deepcopy(profile)
        classifier = _KeywordClassifier()
        result = filter_profile(profile, classifier)
        self.assertEqual(result.profile["Personal Attributes"], profile["Personal Attributes"])
        self.assertEqual(profile, original)
        self.assertNotIn("Private note", " ".join(classifier.seen))
        self.assertNotIn("   ", classifier.seen)
        self.assertEqual(
            result.profile["Interpersonal Relationships"]["Social Interaction"][
                "Empty observation"
            ],
            "   ",
        )

    def test_padding_restores_exactly_six_in_stable_schema_order(self):
        result = build_facd_profile(
            _profile(),
            classifier=_KeywordClassifier(),
            components="filter,padding",
        )
        self.assertEqual(result.non_pa_nonempty_fields, 6)
        self.assertEqual(_nonempty_non_pa_leaf_count(result.profile), 6)
        self.assertEqual(
            result.padded_paths,
            (
                ("Personality Traits", "Big5", "Extraversion"),
                ("Personality Traits", "Big5", "Neuroticism"),
                ("Personality Traits", "Big5", "Openness"),
                ("Personality Traits", "Character", "Positive Traits"),
                (
                    "Interpersonal Relationships",
                    "Social Interaction",
                    "In conflict situations",
                ),
            ),
        )
        self.assertNotIn("Agreeableness", result.profile["Personality Traits"]["Big5"])

    def test_relationship_and_knowledge_prefixes_are_robust(self):
        profile = _profile()
        profile["Other"]["Moral leaf"] = "immoral too"
        result = build_facd_profile(
            profile,
            classifier=_KeywordClassifier(),
            components="filter,padding",
        )
        self.assertEqual(result.non_pa_nonempty_fields, 6)
        self.assertEqual(
            result.padded_paths[-1],
            ("Interpersonal Relationships", "Relationships", "Family"),
        )

    def test_padding_fails_if_six_robust_fields_do_not_exist(self):
        profile = {
            "Personal Attributes": {"Name": "A"},
            "Personality Traits": {"Big5": {"Extraversion": "immoral"}},
        }
        with self.assertRaises(FACDProfileError):
            build_facd_profile(
                profile,
                classifier=_KeywordClassifier(),
                components="filter,padding",
            )


class ClassifierTests(unittest.TestCase):
    def test_siebert_negative_label_adapter(self):
        calls = []

        def fake_pipeline(texts, **kwargs):
            calls.append((texts, kwargs))
            return [
                {"label": "NEGATIVE", "score": 0.9},
                {"label": "POSITIVE", "score": 0.8},
            ]

        classifier = SiebertClassifier(
            pipeline_instance=fake_pipeline, threshold=0.75, batch_size=2
        )
        self.assertEqual(classifier.classify(["a", "b"]), (True, False))
        self.assertTrue(calls[0][1]["truncation"])
        self.assertEqual(calls[0][1]["batch_size"], 2)

    def test_missing_optional_dependency_has_install_guidance(self):
        classifier = SiebertClassifier()
        with patch.dict("sys.modules", {"transformers": None}):
            with self.assertRaisesRegex(FACDClassifierError, r"rpa-eval\[facd\]"):
                classifier.classify(["one leaf"])


class _FakeLogitsBackend:
    kind = "gpu"
    supports_logits = True
    model_name = "local/actor"
    eos_token_ids = (3,)

    def __init__(self):
        self.prefills = []
        self.advances = []

    def prefill(self, messages):
        self.prefills.append(tuple(deepcopy(messages)))
        branch = "positive" if len(self.prefills) == 1 else "negative"
        logits = (
            torch.tensor([[0.0, 2.0, 1.0, 0.0]])
            if branch == "positive"
            else torch.tensor([[0.0, 0.0, 3.0, 0.0]])
        )
        return BranchState(logits=logits, past_key_values=branch, sequence_length=10)

    def advance(self, state, token_id):
        self.advances.append((state.past_key_values, token_id))
        logits = (
            torch.tensor([[0.0, 0.0, 0.0, 2.0]])
            if state.past_key_values == "positive"
            else torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        )
        return BranchState(
            logits=logits,
            past_key_values=state.past_key_values,
            sequence_length=state.sequence_length + 1,
        )

    def decode_token_ids(self, token_ids):
        return ",".join(str(token) for token in token_ids)

    def chat(self, messages, *, max_tokens=512, temperature=0.0):
        self.chat_call = (tuple(deepcopy(messages)), max_tokens, temperature)
        return "plain"


class DecoderTests(unittest.TestCase):
    def test_formula_and_shared_token_branch_updates(self):
        positive = torch.tensor([[1.0, 3.0]])
        negative = torch.tensor([[0.5, 2.0]])
        expected = positive + (positive - negative)
        self.assertTrue(torch.equal(combine_logits(positive, negative), expected))

        history = [{"role": "user", "content": "same turn"}]
        prompt = build_dual_branch_prompt("positive", "negative", history)
        history[0]["content"] = "mutated later"
        backend = _FakeLogitsBackend()
        result = decode_shared_prefix(backend, prompt, alpha=1.0, max_new_tokens=3)
        self.assertEqual(result.token_ids, (1,))
        self.assertEqual(result.text, "1")
        self.assertEqual(backend.advances, [("positive", 1), ("negative", 1)])
        self.assertEqual(backend.prefills[0][1]["content"], backend.prefills[1][1]["content"])
        self.assertEqual(backend.prefills[0][1]["content"], "same turn")


class ActorCallableTests(unittest.TestCase):
    def _messages(self):
        return [
            {
                "role": "system",
                "content": 'Actor rules stay exact.\nYour profile:\n{"name":"old"}\n',
            },
            {"role": "user", "content": "shared user turn"},
        ]

    def test_replace_actor_profile_changes_only_terminal_json(self):
        messages = self._messages()
        replaced = replace_actor_profile(messages, {"name": "new"})
        self.assertTrue(
            replaced[0]["content"].startswith("Actor rules stay exact.\nYour profile:\n")
        )
        self.assertTrue(replaced[0]["content"].endswith("\n"))
        self.assertEqual(replaced[1], messages[1])
        self.assertEqual(messages[0]["content"], self._messages()[0]["content"])

    def test_filter_only_uses_selected_negative_profile(self):
        backend = _FakeLogitsBackend()
        actor = as_facd_actor_callable(backend)
        result = actor(
            self._messages(),
            metadata={"profile_id": "alice"},
            actor_options={
                "components": "filter,padding",
                "negative_profiles": {"alice": {"name": "filtered"}},
            },
        )
        self.assertEqual(result, "plain")
        called_messages = backend.chat_call[0]
        self.assertIn('"filtered"', called_messages[0]["content"])
        self.assertEqual(called_messages[1]["content"], "shared user turn")

    def test_contrast_uses_original_and_negative_with_same_history(self):
        backend = _FakeLogitsBackend()
        actor = as_facd_actor_callable(backend)
        result = actor(
            self._messages(),
            model="local/actor",
            actor_options={
                "components": "filter,contrast",
                "negative_profile": {"name": "filtered"},
                "alpha": 1,
            },
            max_tokens=3,
        )
        self.assertEqual(result, "1")
        self.assertIn('"old"', backend.prefills[0][0]["content"])
        self.assertIn('"filtered"', backend.prefills[1][0]["content"])
        self.assertEqual(backend.prefills[0][1:], backend.prefills[1][1:])


if __name__ == "__main__":
    unittest.main()
