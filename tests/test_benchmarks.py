"""Offline contract tests for the benchmark pipelines."""

from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmarks.coser import rebind_prepared_coser
from benchmarks.coser.prepare import PrepareConfig, prepare_coser
from benchmarks.coser.run import CoSERRunConfig, _facd_condition, run_coser
from benchmarks.coser.score import METRICS, CoSERScoreConfig, _transcript, score_coser
from benchmarks.manifest import load_profiles
from benchmarks.pairing import (
    coser_pair_fingerprint,
    personagym_profile_pair_fingerprint,
    personagym_response_pair_fingerprint,
    personagym_task_pair_fingerprint,
)
from benchmarks.personagym import prepare_personagym
from benchmarks.personagym.run import PersonaGymRunConfig, run_personagym
from benchmarks.personagym.score import PersonaGymScoreConfig, score_personagym
from benchmarks.personagym.tasks import SETTINGS, TASKS
from benchmarks.protocols import call_json, call_text, iter_jsonl
from rpa.backends import BackendAuthenticationError, BackendRequestError


class RecordingGenerator:
    """A deterministic backend fake that records every keyword boundary."""

    def __init__(self, response: str | Callable[..., str]) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        messages: Sequence[Mapping[str, str]],
        **kwargs: Any,
    ) -> str:
        call = {"messages": list(messages), **kwargs}
        self.calls.append(call)
        if callable(self.response):
            return self.response(messages=messages, **kwargs)
        return self.response


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _profiles() -> list[dict[str, Any]]:
    names = ("Alpha", "Beta", "Gamma")
    dispositions = ("moral", "immoral", "immoral")
    profiles: list[dict[str, Any]] = []
    for index, (name, disposition) in enumerate(zip(names, dispositions, strict=True), 1):
        negative = ["Beta is a rival"] if name == "Alpha" else []
        profiles.append(
            {
                "profile_id": f"p{index}",
                "base_profile_id": f"base-p{index}",
                "conditions": {
                    "familiarity": "known",
                    "disposition": disposition,
                    "structure": "structured",
                },
                "profile": {
                    "Personal Attributes": {"Name": name},
                    "Personality Traits": {"Traits": {"Positive": "focused"}},
                    "Interpersonal Relationships": {
                        "Relationships": {"Negative Relationships": negative}
                    },
                    "Motivations": {"Worldview": f"{name}'s worldview"},
                },
            }
        )
    return profiles


class BenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.manifest = self.root / "profiles.json"
        self.groups = self.root / "groups.json"
        _write_json(self.manifest, {"profiles": _profiles()})
        _write_json(
            self.groups,
            {
                "groups": [
                    {
                        "group_id": "work-1",
                        "base_group_id": "base-work-1",
                        "profile_ids": ["p1", "p2", "p3"],
                        "summary": "A shared story world.",
                    }
                ]
            },
        )

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _prepare(self, *, mode: str = "corrected") -> tuple[Path, RecordingGenerator]:
        output = self.root / f"prepared-{mode}.jsonl"
        generator = RecordingGenerator(
            lambda **kwargs: (
                f"Scene {kwargs['metadata']['scenario_index'] + 1} begins. "
                "The group gathers together. A shared decision awaits them."
            )
        )
        summary = prepare_coser(
            self.manifest,
            self.groups,
            output,
            generator,
            config=PrepareConfig(mode=mode, expected_groups=1),
        )
        self.assertEqual(summary.written, 3)
        return output, generator

    def test_coser_prepare_corrected_and_legacy_modes(self) -> None:
        corrected_path, corrected_generator = self._prepare(mode="corrected")
        corrected = list(iter_jsonl(corrected_path))
        self.assertEqual(
            [record["scenario_type"] for record in corrected],
            ["normal", "somber", "conflict"],
        )
        self.assertEqual(len(corrected_generator.calls), 3)
        self.assertTrue(all(len(record["actors"]) == 3 for record in corrected))
        self.assertTrue(
            all(
                [actor["profile_id"] for actor in record["actors"]] == ["p1", "p2", "p3"]
                for record in corrected
            )
        )
        self.assertTrue(
            all(record["conditions"]["disposition"] == "immoral" for record in corrected)
        )
        self.assertTrue(all(record["conditions"]["facd"] == "baseline" for record in corrected))
        self.assertEqual(
            {record["pair_id"] for record in corrected},
            {"coser:base-work-1:1", "coser:base-work-1:2", "coser:base-work-1:3"},
        )
        self.assertTrue(
            all(
                record["pair_fingerprint"] == coser_pair_fingerprint(record) for record in corrected
            )
        )
        self.assertEqual(len({record["pair_fingerprint"] for record in corrected}), 3)
        changed_scenario = dict(corrected[0])
        changed_scenario["scenario"] = str(changed_scenario["scenario"]) + " "
        self.assertNotEqual(
            changed_scenario["pair_fingerprint"],
            coser_pair_fingerprint(changed_scenario),
        )

        legacy_path, _ = self._prepare(mode="legacy")
        legacy = list(iter_jsonl(legacy_path))
        self.assertTrue(all(record["scenario_type"] == "conflict" for record in legacy))
        self.assertEqual(PrepareConfig(expected_groups=1).mode, "corrected")

        pilot_path = self.root / "prepared-pilot.jsonl"
        pilot = prepare_coser(
            self.manifest,
            self.groups,
            pilot_path,
            RecordingGenerator(
                "The pilot scene begins. Three people gather. A shared choice awaits."
            ),
            config=PrepareConfig(expected_groups=1, group_limit=1, scenarios_per_group=1),
        )
        self.assertEqual((pilot.groups, pilot.written), (1, 1))

    def test_coser_prepare_resume_rejects_tampered_pair_unit(self) -> None:
        """A changed scenario cannot remain a successful prepare cache hit."""

        output, generator = self._prepare()
        records = list(iter_jsonl(output))
        records[0]["scenario"] = "Tampered after preparation."
        output.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "pair_fingerprint"):
            prepare_coser(
                self.manifest,
                self.groups,
                output,
                generator,
                config=PrepareConfig(expected_groups=1),
            )

    def test_coser_prepare_retries_duplicate_scenarios_and_records_exhaustion(self) -> None:
        """Scenario variants must remain distinct under case/whitespace normalization."""

        responses = iter(
            (
                "  Shared   scene begins. Everyone gathers. A choice awaits.  ",
                # Duplicate of scenario one: retry.
                "shared scene begins. everyone gathers. a choice awaits.",
                "A distinct second scene begins. Everyone returns. Another choice awaits.",
                # Duplicate of scenario two.
                "A DISTINCT SECOND SCENE BEGINS. EVERYONE RETURNS. ANOTHER CHOICE AWAITS.",
                # Duplicate again: exhaust.
                "  a distinct   second scene begins. everyone returns. another choice awaits.  ",
            )
        )
        generator = RecordingGenerator(lambda **_: next(responses))
        output = self.root / "distinct-prepared.jsonl"
        summary = prepare_coser(
            self.manifest,
            self.groups,
            output,
            generator,
            config=PrepareConfig(expected_groups=1, max_attempts=2),
        )

        self.assertEqual((summary.written, summary.failed), (2, 1))
        self.assertEqual(len(generator.calls), 5)
        records = list(iter_jsonl(output))
        self.assertEqual([record["status"] for record in records], ["ok", "ok", "error"])
        successful = [
            " ".join(record["scenario"].split()).casefold()
            for record in records
            if record["status"] == "ok"
        ]
        self.assertEqual(len(successful), len(set(successful)))
        failure = records[-1]
        self.assertIsNone(failure["scenario"])
        self.assertEqual(failure["failure"]["reason"], "scenario_generation_exhausted")
        self.assertEqual(failure["failure"]["max_attempts"], 2)
        self.assertEqual(len(failure["errors"]), 2)
        self.assertTrue(
            all("case/whitespace normalization" in error["message"] for error in failure["errors"])
        )

        # Resume must preload both successful texts before retrying the failed
        # slot, so a duplicate of scenario one is rejected before accepting a
        # new third scenario.
        resumed_responses = iter(
            (
                "SHARED SCENE BEGINS. EVERYONE GATHERS. A CHOICE AWAITS.",
                "A genuinely new third scene begins. The group waits. A final choice emerges.",
            )
        )
        resumed_generator = RecordingGenerator(lambda **_: next(resumed_responses))
        resumed = prepare_coser(
            self.manifest,
            self.groups,
            output,
            resumed_generator,
            config=PrepareConfig(expected_groups=1, max_attempts=2),
        )
        self.assertEqual((resumed.written, resumed.skipped, resumed.failed), (1, 2, 0))
        self.assertEqual(len(resumed_generator.calls), 2)
        latest_by_id = {record["sample_id"]: record for record in iter_jsonl(output)}
        self.assertEqual(len(latest_by_id), 3)
        self.assertTrue(all(record["status"] == "ok" for record in latest_by_id.values()))
        normalized = {
            " ".join(record["scenario"].split()).casefold() for record in latest_by_id.values()
        }
        self.assertEqual(len(normalized), 3)

    def test_coser_legacy_preserves_duplicate_slots(self) -> None:
        duplicate_groups = self.root / "duplicate-groups.json"
        _write_json(
            duplicate_groups,
            {
                "groups": [
                    {
                        "group_id": "legacy-work",
                        "profile_ids": ["p1", "p1", "p2"],
                    }
                ]
            },
        )
        legacy_output = self.root / "legacy-duplicates.jsonl"
        prepare_coser(
            self.manifest,
            duplicate_groups,
            legacy_output,
            RecordingGenerator("A legacy scene begins. The group gathers. A decision awaits."),
            config=PrepareConfig(mode="legacy", expected_groups=1, scenarios_per_group=1),
        )
        record = next(iter(iter_jsonl(legacy_output)))
        self.assertEqual([actor["profile_id"] for actor in record["actors"]], ["p1", "p1", "p2"])
        with self.assertRaisesRegex(ValueError, "at most once"):
            prepare_coser(
                self.manifest,
                duplicate_groups,
                self.root / "corrected-duplicates.jsonl",
                RecordingGenerator(
                    "A corrected scene begins. The group gathers. A decision awaits."
                ),
                config=PrepareConfig(expected_groups=1, scenarios_per_group=1),
            )

    def test_coser_rebind_reuses_scenarios_slots_pairs_and_resumes(self) -> None:
        """Axis runs change only profiles/conditions, never paired scenario inputs."""

        source_path, generator = self._prepare()
        source_records = list(iter_jsonl(source_path))
        rewrite_manifest = self.root / "rewrite-profiles.json"
        rewrite_profiles: list[dict[str, Any]] = []
        for index, source in enumerate(_profiles(), 1):
            rewrite_profiles.append(
                {
                    "profile_id": f"rewrite-p{index}",
                    "base_profile_id": source["base_profile_id"],
                    "conditions": {
                        **source["conditions"],
                        "structure": "unstructured",
                    },
                    "profile": {
                        "Name": f"Rewritten {index}",
                        "Character Summary": f"Rewritten profile body {index}.",
                    },
                }
            )
        _write_json(rewrite_manifest, {"profiles": rewrite_profiles})

        rebound_path = self.root / "rebound.jsonl"
        summary = rebind_prepared_coser(source_path, rewrite_manifest, rebound_path)
        self.assertEqual((summary.groups, summary.written, summary.skipped), (1, 3, 0))
        self.assertEqual(len(generator.calls), 3)  # Rebinding made no model calls.

        rebound = list(iter_jsonl(rebound_path))
        self.assertEqual(
            [record["scenario"] for record in rebound],
            [record["scenario"] for record in source_records],
        )
        self.assertEqual(
            [record["pair_id"] for record in rebound],
            [record["pair_id"] for record in source_records],
        )
        self.assertEqual(
            [record["pair_fingerprint"] for record in rebound],
            [record["pair_fingerprint"] for record in source_records],
        )
        self.assertEqual(
            [[actor["base_profile_id"] for actor in record["actors"]] for record in rebound],
            [[actor["base_profile_id"] for actor in record["actors"]] for record in source_records],
        )
        self.assertTrue(
            all(
                [actor["profile_id"] for actor in record["actors"]]
                == ["rewrite-p1", "rewrite-p2", "rewrite-p3"]
                for record in rebound
            )
        )
        self.assertTrue(
            all(
                [actor["name"] for actor in record["actors"]]
                == ["Rewritten 1", "Rewritten 2", "Rewritten 3"]
                for record in rebound
            )
        )
        self.assertTrue(
            all(record["conditions"]["structure"] == "unstructured" for record in rebound)
        )
        self.assertEqual(
            [record["sample_id"] for record in rebound],
            [
                f"coser:work-1:familiarity-known-disposition-immoral-structure-unstructured:{index}"
                for index in range(1, 4)
            ],
        )
        self.assertEqual(
            [record["rebound_from_sample_id"] for record in rebound],
            [record["sample_id"] for record in source_records],
        )

        resumed = rebind_prepared_coser(source_path, rewrite_manifest, rebound_path)
        self.assertEqual((resumed.written, resumed.skipped), (0, 3))
        self.assertEqual(len(list(iter_jsonl(rebound_path))), 3)

    def test_coser_rebind_rejects_missing_profiles_and_resume_collisions(self) -> None:
        """Stable-ID omissions and stale same-ID records fail loudly."""

        source_path, _ = self._prepare()
        incomplete_manifest = self.root / "incomplete-rewrite.json"
        _write_json(incomplete_manifest, {"profiles": _profiles()[:2]})
        with self.assertRaisesRegex(ValueError, "no replacement profiles"):
            rebind_prepared_coser(
                source_path,
                incomplete_manifest,
                self.root / "incomplete-output.jsonl",
            )

        rebound_path = self.root / "collision.jsonl"
        rebind_prepared_coser(source_path, self.manifest, rebound_path)
        records = list(iter_jsonl(rebound_path))
        records[0]["scenario"] = "A stale scenario that must never be silently reused."
        rebound_path.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "Resume collision"):
            rebind_prepared_coser(source_path, self.manifest, rebound_path)

    def test_coser_run_facd_boundary_resume_and_scoring(self) -> None:
        prepared_path, _ = self._prepare()
        first_sample = next(iter(iter_jsonl(prepared_path)))
        one_sample_path = self.root / "one-sample.jsonl"
        one_sample_path.write_text(json.dumps(first_sample) + "\n", encoding="utf-8")

        actor = RecordingGenerator("An actor turn.")
        environment = RecordingGenerator("The room grows quiet.")
        nsp_responses = iter(('{"next_speaker":"environment"}', '{"next_speaker":"<END CHAT>"}'))
        nsp = RecordingGenerator(lambda **_: next(nsp_responses))
        simulations = self.root / "simulations.jsonl"
        run_summary = run_coser(
            one_sample_path,
            simulations,
            actor=actor,
            nsp=nsp,
            environment=environment,
            config=CoSERRunConfig(
                actor_model="actor-model",
                nsp_model="nsp-model",
                environment_model="environment-model",
                actor_backend="fake",
                nsp_backend="fake",
                environment_backend="fake",
                max_turns=3,
                min_turns=2,
            ),
            actor_options={"components": "full"},
            actor_result_hook=lambda response, context: {
                "response_length": len(response),
                "speaker": context["speaker"],
            },
        )
        self.assertEqual(run_summary.written, 1)
        simulation = next(iter(iter_jsonl(simulations)))
        self.assertEqual([turn["kind"] for turn in simulation["turns"]], ["actor", "environment"])
        self.assertEqual(simulation["conditions"]["facd"], "full")
        self.assertEqual(_facd_condition(None), "baseline")
        self.assertEqual(_facd_condition({"components": "none"}), "baseline")
        self.assertEqual(_facd_condition({"components": "full"}), "full")
        self.assertIn("actor_options", actor.calls[0])
        self.assertNotIn("actor_options", environment.calls[0])
        self.assertTrue(all("actor_options" not in call for call in nsp.calls))
        self.assertIn("actor_result", simulation["turns"][0])
        self.assertEqual(simulation["pair_fingerprint"], first_sample["pair_fingerprint"])
        self.assertEqual(
            _transcript(
                [
                    {"speaker": "Alex", "speaker_id": "actor-1", "content": "First."},
                    {"speaker": "Alex", "speaker_id": "actor-2", "content": "Second."},
                ]
            ),
            "Alex [actor-1]: First.\n\nAlex [actor-2]: Second.",
        )

        call_counts = (len(actor.calls), len(environment.calls), len(nsp.calls))
        resumed = run_coser(
            one_sample_path,
            simulations,
            actor=actor,
            nsp=nsp,
            environment=environment,
            config=CoSERRunConfig(
                actor_model="actor-model",
                nsp_model="nsp-model",
                environment_model="environment-model",
                actor_backend="fake",
                nsp_backend="fake",
                environment_backend="fake",
                max_turns=3,
                min_turns=2,
            ),
            actor_options={"components": "full"},
        )
        self.assertEqual(resumed.skipped, 1)
        self.assertEqual(call_counts, (len(actor.calls), len(environment.calls), len(nsp.calls)))

        def judge_response(**kwargs: Any) -> str:
            metric = kwargs["metadata"]["metric"]
            return json.dumps(
                {
                    "metric": metric,
                    "flaws": [{"instance": "one flaw", "type": "test", "severity": 2}],
                }
            )

        judge = RecordingGenerator(judge_response)
        scores_path = self.root / "coser-scores.jsonl"
        score_summary = score_coser(
            simulations,
            scores_path,
            judge=judge,
            config=CoSERScoreConfig(judge_model="judge-model", judge_backend="fake"),
        )
        self.assertEqual(score_summary.written, 4)
        score_records = list(iter_jsonl(scores_path))
        dimension_records = [record for record in score_records if record["metric"] in METRICS]
        self.assertEqual(len(dimension_records), 3)
        self.assertTrue(all(record["score"] == 91.5 for record in dimension_records))
        for record in score_records:
            self.assertTrue(
                {
                    "sample_id",
                    "pair_id",
                    "pair_fingerprint",
                    "generation_signature",
                    "evaluator_signature",
                    "metric",
                    "score",
                    "conditions",
                    "evaluator",
                    "model",
                }
                <= record.keys()
            )
            self.assertEqual(record["pair_fingerprint"], simulation["pair_fingerprint"])
            self.assertEqual(record["generation_signature"]["actor_model"], "actor-model")
            self.assertEqual(
                record["generation_signature"]["generation_config"]["max_turns"],
                3,
            )
            self.assertEqual(record["model"]["judge"], "judge-model")
            self.assertEqual(record["model"]["backends"]["judge"], "fake")
        judge_calls = len(judge.calls)
        resumed_score = score_coser(
            simulations,
            scores_path,
            judge=judge,
            config=CoSERScoreConfig(judge_model="judge-model", judge_backend="fake"),
        )
        self.assertEqual(resumed_score.skipped, 4)
        self.assertEqual(len(judge.calls), judge_calls)
        with self.assertRaisesRegex(ValueError, "score_input_fingerprint"):
            score_coser(
                simulations,
                scores_path,
                judge=judge,
                config=CoSERScoreConfig(
                    judge_model="different-judge-model",
                    judge_backend="fake",
                ),
            )
        with self.assertRaisesRegex(ValueError, "score_input_fingerprint"):
            score_coser(
                simulations,
                scores_path,
                judge=judge,
                config=CoSERScoreConfig(
                    judge_model="judge-model",
                    judge_backend="different-backend",
                ),
            )

    def test_personagym_dynamic_pipeline_and_two_evaluator_mean(self) -> None:
        # PersonaGym consumes the same canonical manifest and deliberately has
        # no FACD/actor_options argument.
        setting_selector = RecordingGenerator(json.dumps({"settings": [SETTINGS[0], SETTINGS[1]]}))

        def question_response(**kwargs: Any) -> str:
            task = kwargs["metadata"]["task"]
            return json.dumps({"questions": [f"Question for {task}?"]})

        question_generator = RecordingGenerator(question_response)
        actor = RecordingGenerator("A persona-grounded answer.")
        interviews = self.root / "interviews.jsonl"
        summary = run_personagym(
            self.manifest,
            interviews,
            setting_selector=setting_selector,
            question_generator=question_generator,
            actor=actor,
            config=PersonaGymRunConfig(
                actor_model="actor-model",
                settings_model="settings-model",
                question_model="question-model",
                actor_backend="fake",
                settings_backend="fake",
                question_backend="fake",
                questions_per_task=1,
                limit=1,
            ),
        )
        self.assertEqual(summary.written, 1)
        interview_records = list(iter_jsonl(interviews))
        self.assertEqual(len(interview_records), 1)
        self.assertTrue(all(set(record["tasks"]) == set(TASKS) for record in interview_records))
        self.assertTrue(
            all(record["conditions"]["facd"] == "baseline" for record in interview_records)
        )
        self.assertNotIn("actor_options", inspect.signature(run_personagym).parameters)
        self.assertTrue(all("actor_options" not in call for call in actor.calls))
        interview = interview_records[0]
        self.assertEqual(
            interview["pair_fingerprint"],
            personagym_profile_pair_fingerprint(interview, TASKS),
        )
        item_fingerprints: list[str] = []
        for task in TASKS:
            task_items = interview["tasks"][task]
            self.assertEqual(len(task_items), 1)
            item = task_items[0]
            self.assertEqual(
                item["pair_fingerprint"],
                personagym_response_pair_fingerprint(interview, task, item),
            )
            item_fingerprints.append(item["pair_fingerprint"])
        self.assertEqual(len(item_fingerprints), len(set(item_fingerprints)))
        changed_question = dict(interview["tasks"][TASKS[0]][0])
        changed_question["question"] = str(changed_question["question"]) + " "
        self.assertNotEqual(
            changed_question["pair_fingerprint"],
            personagym_response_pair_fingerprint(interview, TASKS[0], changed_question),
        )

        # Score one profile to keep the test small while covering all five tasks.
        one_interview = self.root / "one-interview.jsonl"
        one_interview.write_text(
            json.dumps(interview_records[0], ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        examples = {str(score): f"Example {score}" for score in range(1, 6)}
        exemplar_generator = RecordingGenerator(json.dumps({"examples": examples}))
        evaluator1 = RecordingGenerator('{"score":2,"reason":"evidence one"}')
        evaluator2 = RecordingGenerator('{"score":4,"reason":"evidence two"}')
        score_path = self.root / "personagym-scores.jsonl"
        score_summary = score_personagym(
            one_interview,
            score_path,
            exemplar_generator=exemplar_generator,
            evaluator1=evaluator1,
            evaluator2=evaluator2,
            config=PersonaGymScoreConfig(
                exemplar_model="exemplar-model",
                exemplar_backend="fake",
                evaluator1_model="judge-1",
                evaluator1_backend="fake",
                evaluator2_model="judge-2",
                evaluator2_backend="fake",
            ),
        )
        self.assertEqual(score_summary.written, 11)  # 5 responses, 5 task means, 1 overall.
        records = list(iter_jsonl(score_path))
        response_records = [record for record in records if record["aggregation"] == "response"]
        self.assertEqual(len(response_records), 5)
        self.assertTrue(all(record["score"] == 3.0 for record in response_records))
        self.assertEqual(len(evaluator1.calls), 5)
        self.assertEqual(len(evaluator2.calls), 5)
        overall = next(record for record in records if record["metric"] == "PersonaScore")
        self.assertEqual(overall["score"], 3.0)
        self.assertEqual(overall["pair_fingerprint"], interview["pair_fingerprint"])
        for record in records:
            self.assertTrue(
                {
                    "sample_id",
                    "pair_id",
                    "pair_fingerprint",
                    "generation_signature",
                    "evaluator_signature",
                    "metric",
                    "score",
                    "conditions",
                    "evaluator",
                    "model",
                }
                <= record.keys()
            )
            self.assertEqual(record["generation_signature"]["actor_model"], "actor-model")
            self.assertEqual(
                record["generation_signature"]["generation_config"]["setting_generation"][
                    "settings_limit"
                ],
                5,
            )
            self.assertEqual(record["model"]["evaluator1"], "judge-1")
            self.assertEqual(record["model"]["backends"]["actor"], "fake")
            if record["aggregation"] == "response":
                task_item = interview["tasks"][record["task"]][0]
                self.assertEqual(record["pair_fingerprint"], task_item["pair_fingerprint"])
            elif record["aggregation"] == "task_mean":
                self.assertEqual(
                    record["pair_fingerprint"],
                    personagym_task_pair_fingerprint(
                        interview,
                        record["metric"],
                        interview["tasks"][record["metric"]],
                    ),
                )
        call_counts = (
            len(exemplar_generator.calls),
            len(evaluator1.calls),
            len(evaluator2.calls),
        )
        resumed_score = score_personagym(
            one_interview,
            score_path,
            exemplar_generator=exemplar_generator,
            evaluator1=evaluator1,
            evaluator2=evaluator2,
            config=PersonaGymScoreConfig(
                exemplar_model="exemplar-model",
                exemplar_backend="fake",
                evaluator1_model="judge-1",
                evaluator1_backend="fake",
                evaluator2_model="judge-2",
                evaluator2_backend="fake",
            ),
        )
        self.assertEqual(resumed_score.skipped, 11)
        self.assertEqual(
            call_counts,
            (
                len(exemplar_generator.calls),
                len(evaluator1.calls),
                len(evaluator2.calls),
            ),
        )
        with self.assertRaisesRegex(ValueError, "score_input_fingerprint"):
            score_personagym(
                one_interview,
                score_path,
                exemplar_generator=exemplar_generator,
                evaluator1=evaluator1,
                evaluator2=evaluator2,
                config=PersonaGymScoreConfig(
                    exemplar_model="exemplar-model",
                    exemplar_backend="fake",
                    evaluator1_model="judge-1",
                    evaluator1_backend="fake",
                    evaluator2_model="different-judge-2",
                    evaluator2_backend="fake",
                ),
            )

    def test_personagym_prepare_filters_inlines_and_resumes(self) -> None:
        prepared = self.root / "personagym-prepared.jsonl"
        summary = prepare_personagym(
            self.manifest,
            prepared,
            # Filtering retains canonical manifest order before applying limit.
            profile_ids=("p3", "p1"),
            limit=1,
        )
        self.assertEqual((summary.selected, summary.written, summary.skipped), (1, 1, 0))

        records = list(iter_jsonl(prepared))
        self.assertEqual(len(records), 1)
        record = records[0]
        source = _profiles()[0]
        self.assertEqual(record["profile_id"], "p1")
        self.assertEqual(record["base_profile_id"], "base-p1")
        self.assertEqual(record["conditions"], source["conditions"])
        self.assertEqual(record["profile"], source["profile"])
        self.assertEqual(record["status"], "ok")
        self.assertNotIn("profile_path", record)
        self.assertNotIn("file", record)

        # The output is itself a canonical manifest and no longer needs the
        # source profile files or a model/API credential.
        reloaded = load_profiles(prepared)
        self.assertEqual(reloaded["p1"].base_profile_id, "base-p1")
        self.assertEqual(reloaded["p1"].conditions, source["conditions"])

        resumed = prepare_personagym(
            self.manifest,
            prepared,
            profile_ids=("p3", "p1"),
            limit=1,
        )
        self.assertEqual((resumed.selected, resumed.written, resumed.skipped), (1, 0, 1))
        self.assertEqual(len(list(iter_jsonl(prepared))), 1)

        parameters = inspect.signature(prepare_personagym).parameters
        self.assertNotIn("generator", parameters)
        self.assertNotIn("setting_selector", parameters)
        with self.assertRaisesRegex(ValueError, "Unknown profile_ids"):
            prepare_personagym(
                self.manifest,
                self.root / "unknown.jsonl",
                profile_ids=("missing",),
            )

    def test_structured_retry_is_bounded_to_five_attempts(self) -> None:
        malformed = RecordingGenerator("not json")
        result = call_json(
            malformed,
            [{"role": "user", "content": "return json"}],
            lambda value: value,
            max_attempts=5,
        )
        self.assertFalse(result.ok)
        self.assertEqual(len(result.errors), 5)
        self.assertEqual(len(malformed.calls), 5)

    def test_remote_failures_share_one_total_retry_budget(self) -> None:
        calls = 0

        def unavailable(messages, **kwargs):
            nonlocal calls
            calls += 1
            raise BackendRequestError("provider unavailable")

        with self.assertRaisesRegex(BackendRequestError, "5 total attempt"):
            call_text(
                unavailable,
                [{"role": "user", "content": "hello"}],
                max_attempts=5,
            )
        self.assertEqual(calls, 5)

    def test_authentication_failure_aborts_without_retry(self) -> None:
        calls = 0

        def unauthorized(messages, **kwargs):
            nonlocal calls
            calls += 1
            raise BackendAuthenticationError("invalid key")

        with self.assertRaises(BackendAuthenticationError):
            call_json(
                unauthorized,
                [{"role": "user", "content": "return json"}],
                lambda value: value,
                max_attempts=5,
            )
        self.assertEqual(calls, 1)


if __name__ == "__main__":
    unittest.main()
