"""Small end-to-end acceptance pilots for the reorganized repository."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.coser import (
    CoSERRunConfig,
    CoSERScoreConfig,
    PrepareConfig,
    prepare_coser,
    run_coser,
    score_coser,
)
from benchmarks.coser.trajectory import validate_trajectory_record
from benchmarks.personagym import (
    PersonaGymRunConfig,
    PersonaGymScoreConfig,
    prepare_personagym,
    run_personagym,
    score_personagym,
)
from benchmarks.personagym.tasks import SETTINGS, TASKS
from eval.statistics import analyze_axis, load_jsonl, load_score_jsonl, write_analysis

from .backends import BranchState
from .config import apply_role_overrides, load_config, role_config
from .facd import as_facd_actor_callable, build_facd_profile
from .models import BackendRegistry
from .profiles.loader import DEFAULT_GROUP_MAPPINGS_PATH
from .profiles.validate import validate_dataset
from .runtime import (
    ensure_run_manifest,
    file_sha256,
    make_run_paths,
    portable_path,
    record_run_artifact,
    record_run_stage,
    validate_run_artifact,
)
from .security import scan


class _FakeGenerator:
    """Deterministic callable used only by ``rpa pilot --offline``."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.calls = 0

    def __call__(
        self,
        messages: Sequence[Mapping[str, str]],
        **kwargs: Any,
    ) -> str:
        del messages
        self.calls += 1
        metadata = kwargs.get("metadata") or {}
        if self.kind == "scenario":
            return (
                "The three characters meet in a quiet station. A delayed train "
                "forces them to confront a shared problem. Each must decide how "
                "to respond while respecting the others' priorities."
            )
        if self.kind == "actor":
            return (
                "I will respond in a way that reflects my priorities and relationships. "
                "(turns toward the others)"
            )
        if self.kind == "environment":
            return "A distant announcement interrupts the conversation."
        if self.kind == "nsp":
            return '{"next_speaker":"environment"}'
        if self.kind == "judge":
            metric = str(metadata.get("metric", "metric"))
            return json.dumps({metric: {"flaws": []}})
        if self.kind == "setting":
            return json.dumps({"settings": [SETTINGS[0]]})
        if self.kind == "question":
            task = str(metadata.get("task", "persona"))
            return json.dumps({"questions": [f"How would you handle this {task} situation?"]})
        if self.kind == "example":
            return json.dumps(
                {"examples": {str(score): f"Anchored example {score}" for score in range(1, 6)}}
            )
        if self.kind == "evaluator1":
            return '{"score":3,"reason":"consistent"}'
        if self.kind == "evaluator2":
            return '{"score":4,"reason":"mostly consistent"}'
        raise AssertionError(f"unknown fake generator kind: {self.kind}")


class _AllNegativeClassifier:
    """Force the offline fixture through filtering and robust padding."""

    def classify(self, texts: Sequence[str]) -> tuple[bool, ...]:
        return tuple(True for _ in texts)


class _OfflineLogitsBackend:
    """Tiny deterministic logits backend that audits FACD branch synchronization."""

    kind = "gpu"
    supports_logits = True
    model_name = "offline/actor"
    eos_token_ids = (3,)

    def __init__(self) -> None:
        self.prefills: list[tuple[Mapping[str, str], ...]] = []
        self.advances: list[tuple[str, int]] = []

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        del messages, max_tokens, temperature
        return "Offline baseline actor turn."

    def prefill(self, messages: Sequence[Mapping[str, str]]) -> BranchState:
        import torch

        copied = tuple(dict(message) for message in messages)
        self.prefills.append(copied)
        branch = "positive" if len(self.prefills) % 2 == 1 else "negative"
        logits = (
            torch.tensor([[0.0, 3.0, 1.0, 0.0]])
            if branch == "positive"
            else torch.tensor([[0.0, 0.0, 2.0, 0.0]])
        )
        return BranchState(logits=logits, past_key_values=branch, sequence_length=10)

    def advance(self, state: BranchState, token_id: int) -> BranchState:
        import torch

        self.advances.append((str(state.past_key_values), token_id))
        return BranchState(
            logits=torch.tensor([[0.0, 0.0, 0.0, 3.0]]),
            past_key_values=state.past_key_values,
            sequence_length=state.sequence_length + 1,
        )

    def decode_token_ids(self, token_ids: Sequence[int]) -> str:
        del token_ids
        return "Offline FACD actor turn."


def _assert_scores(path: Path, *, minimum: float, maximum: float) -> None:
    records = load_jsonl([path])
    if not records:
        raise RuntimeError(f"pilot produced no scores: {path}")
    for record in records:
        if record.get("status") != "ok":
            raise RuntimeError(f"pilot score failed: {record.get('sample_id')}")
        score = float(record["score"])
        if not minimum <= score <= maximum:
            raise RuntimeError(f"pilot score is out of range: {score}")


def _assert_coser_trajectory(path: Path, *, expected_turns: int) -> None:
    """Validate the complete stateful trajectory emitted by one smoke session."""

    successful = [record for record in load_jsonl([path]) if record.get("status") == "ok"]
    if len(successful) != 1:
        raise RuntimeError("pilot must contain exactly one successful CoSER session")
    record = successful[0]
    validate_trajectory_record(record)
    termination = record["termination"]
    if termination["generated_turns"] != expected_turns:
        raise RuntimeError("pilot CoSER trajectory has an unexpected turn count")
    if len(record["trajectory"]) != expected_turns * 2:
        raise RuntimeError("pilot CoSER trajectory does not alternate generated and NSP events")


def _pilot_id(args: argparse.Namespace) -> str:
    if args.run_id:
        return args.run_id
    return "pilot-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _offline_pilot(args: argparse.Namespace) -> int:
    errors = validate_dataset(args.manifest, DEFAULT_GROUP_MAPPINGS_PATH)
    if errors:
        raise ValueError("canonical profile validation failed: " + "; ".join(errors[:3]))
    base_id = _pilot_id(args)
    config = copy.deepcopy(load_config(args.config))
    config["pilot"] = {"offline": True, "uses_model_fixtures": True}
    for role, role_value in config["roles"].items():
        role_value["backend"] = "gpu" if role == "actor" else "openrouter"
        role_value["model"] = f"offline/{role}"
    baseline_config = copy.deepcopy(config)
    baseline_config["facd"].update({"components": ["none"], "alpha": 1.0, "classifier_model": None})
    full_config = copy.deepcopy(config)
    full_config["facd"].update(
        {
            "components": ["full"],
            "alpha": 1.0,
            "classifier_model": "offline/all-negative-fixture",
            "shared_context_invariant": True,
        }
    )

    baseline_paths = make_run_paths(
        args.outputs_root,
        "coser",
        baseline_config,
        f"{base_id}-coser-baseline",
    )
    full_paths = make_run_paths(args.outputs_root, "coser", full_config, f"{base_id}-coser-full")
    for paths, selected_config in (
        (baseline_paths, baseline_config),
        (full_paths, full_config),
    ):
        ensure_run_manifest(
            paths,
            benchmark="coser",
            config=selected_config,
            profile_manifest=args.manifest,
            seed=args.seed,
            extra={
                "rpa_version": "0.1.0",
                "data_version": "corrected",
                "facd_version": "paper-2026-v1",
                "pilot_mode": "offline",
            },
        )

    scenario = _FakeGenerator("scenario")
    validate_run_artifact(
        baseline_paths,
        "prepared",
        baseline_paths.prepared,
        required=False,
    )
    prepare_summary = prepare_coser(
        args.manifest,
        DEFAULT_GROUP_MAPPINGS_PATH,
        baseline_paths.prepared,
        scenario,
        config=PrepareConfig(
            seed=args.seed,
            group_limit=1,
            scenarios_per_group=1,
            model="offline/scenario",
            backend="fake",
        ),
    )
    record_run_stage(
        baseline_paths,
        "prepare",
        {"groups": 1, "scenarios_per_group": 1, "mode": "corrected"},
    )
    if prepare_summary.failed:
        raise RuntimeError("offline CoSER pilot scenario preparation failed")
    record_run_artifact(baseline_paths, "prepared", baseline_paths.prepared)
    full_prepared_bound = validate_run_artifact(
        full_paths,
        "prepared",
        full_paths.prepared,
        required=False,
    )
    if not full_prepared_bound:
        shutil.copy2(baseline_paths.prepared, full_paths.prepared)
    elif file_sha256(full_paths.prepared) != file_sha256(baseline_paths.prepared):
        raise RuntimeError("offline FACD pilot conditions do not share prepared scenarios")
    record_run_stage(
        full_paths,
        "prepare",
        {"reused_from": portable_path(baseline_paths.prepared)},
    )
    record_run_artifact(full_paths, "prepared", full_paths.prepared)

    baseline_actor = _FakeGenerator("actor")
    logits_backend = _OfflineLogitsBackend()
    full_actor = as_facd_actor_callable(logits_backend)
    negative_profiles: dict[str, Any] = {}
    for sample in load_jsonl([full_paths.prepared]):
        for actor_record in sample["actors"]:
            profile_id = str(actor_record["profile_id"])
            negative_profiles[profile_id] = build_facd_profile(
                actor_record["profile"],
                classifier=_AllNegativeClassifier(),
                components="full",
            )
    environment = _FakeGenerator("environment")
    judge = _FakeGenerator("judge")

    def facd_actor_hook(_response: str, _context: Mapping[str, Any]) -> Mapping[str, Any]:
        return {"shared_branch_updates": len(logits_backend.advances)}

    full_run_summary = None
    for condition, paths in (("baseline", baseline_paths), ("full", full_paths)):
        nsp = _FakeGenerator("nsp")
        if condition == "baseline":
            selected_actor: Any = baseline_actor
            actor_options = {"components": "none"}
            actor_hook = None
        else:
            selected_actor = full_actor
            actor_options = {
                "components": "full",
                "alpha": 1.0,
                "negative_profiles": negative_profiles,
            }
            actor_hook = facd_actor_hook
        run_summary = run_coser(
            paths.prepared,
            paths.responses,
            actor=selected_actor,
            nsp=nsp,
            environment=environment,
            config=CoSERRunConfig(
                actor_model="offline/actor",
                nsp_model="offline/nsp",
                environment_model="offline/environment",
                actor_backend="offline",
                nsp_backend="offline",
                environment_backend="offline",
                max_turns=2,
                min_turns=2,
            ),
            actor_options=actor_options,
            actor_result_hook=actor_hook,
        )
        if condition == "full":
            full_run_summary = run_summary
        record_run_stage(
            paths,
            "run",
            {"turns": 2, "facd_components": actor_options["components"]},
        )
        if run_summary.failed:
            raise RuntimeError("offline CoSER pilot simulation failed")
        _assert_coser_trajectory(paths.responses, expected_turns=2)
        record_run_artifact(paths, "responses", paths.responses)
        score_summary = score_coser(
            paths.responses,
            paths.scores,
            judge=judge,
            config=CoSERScoreConfig(
                judge_model="offline/judge",
                judge_backend="offline",
            ),
        )
        record_run_stage(paths, "score", {"judge": "offline/judge"})
        if score_summary.failed:
            raise RuntimeError("offline CoSER pilot scoring failed")
        record_run_artifact(paths, "scores", paths.scores)
        if run_summary.written + run_summary.skipped < 1:
            raise RuntimeError("offline CoSER pilot produced no successful response")
        if score_summary.written + score_summary.skipped < 4:
            raise RuntimeError("offline CoSER pilot did not produce the expected records")
        _assert_scores(paths.scores, minimum=0.0, maximum=100.0)

    if logits_backend.prefills:
        if len(logits_backend.prefills) < 2 or len(logits_backend.advances) < 2:
            raise RuntimeError("offline FACD pilot did not execute both synchronized branches")
        positive_messages, negative_messages = logits_backend.prefills[:2]
        if positive_messages[1:] != negative_messages[1:]:
            raise RuntimeError("offline FACD branches did not share the same history")
        first_updates = logits_backend.advances[:2]
        if first_updates[0][1] != first_updates[1][1]:
            raise RuntimeError("offline FACD branches did not receive the same generated token")
    else:
        if full_run_summary is None or full_run_summary.skipped != 1:
            raise RuntimeError("offline FACD pilot neither executed nor resumed its sample")
        full_response = load_jsonl([full_paths.responses])[0]
        if not full_response.get("facd", {}).get("actor_hook_enabled"):
            raise RuntimeError("resumed FACD pilot lacks a recorded invariant hook")

    combined = load_score_jsonl([baseline_paths.scores, full_paths.scores])
    facd_results = analyze_axis(combined, "facd")
    if not facd_results:
        raise RuntimeError("offline pilot could not form paired FACD statistics")
    write_analysis(facd_results, full_paths.root)
    write_analysis([], baseline_paths.root)

    actor_calls = baseline_actor.calls
    resumed = run_coser(
        baseline_paths.prepared,
        baseline_paths.responses,
        actor=baseline_actor,
        nsp=_FakeGenerator("nsp"),
        environment=environment,
        config=CoSERRunConfig(
            actor_model="offline/actor",
            nsp_model="offline/nsp",
            environment_model="offline/environment",
            actor_backend="offline",
            nsp_backend="offline",
            environment_backend="offline",
            max_turns=2,
            min_turns=2,
        ),
        actor_options={"components": "none"},
    )
    if resumed.skipped != 1 or baseline_actor.calls != actor_calls:
        raise RuntimeError("CoSER resume repeated a completed actor request")

    pg_config = copy.deepcopy(config)
    pg_config["facd"] = {"supported": False}
    pg_paths = make_run_paths(args.outputs_root, "personagym", pg_config, f"{base_id}-personagym")
    ensure_run_manifest(
        pg_paths,
        benchmark="personagym",
        config=pg_config,
        profile_manifest=args.manifest,
        seed=args.seed,
        extra={
            "rpa_version": "0.1.0",
            "data_version": "dynamic-211-v1",
            "pilot_mode": "offline",
        },
    )
    validate_run_artifact(pg_paths, "prepared", pg_paths.prepared, required=False)
    pg_prepare = prepare_personagym(args.manifest, pg_paths.prepared, limit=1)
    if getattr(pg_prepare, "failed", 0):
        raise RuntimeError("offline PersonaGym pilot preparation failed")
    record_run_artifact(pg_paths, "prepared", pg_paths.prepared)
    setting = _FakeGenerator("setting")
    question = _FakeGenerator("question")
    pg_actor = _FakeGenerator("actor")
    pg_run = run_personagym(
        pg_paths.prepared,
        pg_paths.responses,
        setting_selector=setting,
        question_generator=question,
        actor=pg_actor,
        config=PersonaGymRunConfig(
            actor_model="offline/actor",
            settings_model="offline/setting",
            question_model="offline/question",
            actor_backend="offline",
            settings_backend="offline",
            question_backend="offline",
            questions_per_task=1,
            settings_limit=1,
            limit=1,
        ),
    )
    if pg_run.failed:
        raise RuntimeError("offline PersonaGym pilot interview failed")
    record_run_artifact(pg_paths, "responses", pg_paths.responses)
    pg_score = score_personagym(
        pg_paths.responses,
        pg_paths.scores,
        exemplar_generator=_FakeGenerator("example"),
        evaluator1=_FakeGenerator("evaluator1"),
        evaluator2=_FakeGenerator("evaluator2"),
        config=PersonaGymScoreConfig(
            exemplar_model="offline/example",
            exemplar_backend="offline",
            evaluator1_model="offline/evaluator1",
            evaluator1_backend="offline",
            evaluator2_model="offline/evaluator2",
            evaluator2_backend="offline",
        ),
    )
    if pg_score.failed:
        raise RuntimeError("offline PersonaGym pilot scoring failed")
    record_run_artifact(pg_paths, "scores", pg_paths.scores)
    record_run_stage(pg_paths, "prepare", {"profiles": 1})
    record_run_stage(pg_paths, "run", {"questions_per_rubric": 1, "facd": "unsupported"})
    record_run_stage(pg_paths, "score", {"evaluators": 2})
    if pg_run.written + pg_run.skipped < 1:
        raise RuntimeError("offline PersonaGym pilot produced no successful response")
    if pg_score.written + pg_score.skipped < 11:
        raise RuntimeError("offline PersonaGym pilot did not produce the expected records")
    if len(TASKS) != 5:
        raise RuntimeError("PersonaGym pilot expected exactly five rubrics")
    _assert_scores(pg_paths.scores, minimum=1.0, maximum=5.0)
    pg_actor_calls = pg_actor.calls
    pg_resumed = run_personagym(
        pg_paths.prepared,
        pg_paths.responses,
        setting_selector=setting,
        question_generator=question,
        actor=pg_actor,
        config=PersonaGymRunConfig(
            actor_model="offline/actor",
            settings_model="offline/setting",
            question_model="offline/question",
            actor_backend="offline",
            settings_backend="offline",
            question_backend="offline",
            questions_per_task=1,
            settings_limit=1,
            limit=1,
        ),
    )
    if pg_resumed.skipped != 1 or pg_actor.calls != pg_actor_calls:
        raise RuntimeError("PersonaGym resume repeated completed actor requests")
    write_analysis([], pg_paths.root)

    findings = scan(Path(__file__).resolve().parents[1])
    if findings:
        raise RuntimeError(f"secret scan found {len(findings)} public credential literal(s)")
    print(
        json.dumps(
            {
                "status": "ok",
                "mode": "offline",
                "profiles": 211,
                "coser": dataclasses.asdict(prepare_summary),
                "facd_statistics": len(facd_results),
                "facd_shared_context": True,
                "personagym_questions": 5,
                "resume": True,
                "run_dirs": [
                    str(baseline_paths.root),
                    str(full_paths.root),
                    str(pg_paths.root),
                ],
            },
            ensure_ascii=False,
        )
    )
    return 0


def _actual_pilot(args: argparse.Namespace) -> int:
    """Run the real one-sample GPU/API pilot through the central stage helpers."""

    if not os.environ.get("OPENROUTER_API_KEY"):
        raise ValueError(
            "OPENROUTER_API_KEY is not set. Revoke the exposed key and export a newly rotated key."
        )
    errors = validate_dataset(args.manifest, DEFAULT_GROUP_MAPPINGS_PATH)
    if errors:
        raise ValueError("canonical profile validation failed: " + "; ".join(errors[:3]))

    # Import lazily to avoid a module cycle while the CLI is being initialized.
    from . import cli as command

    allowed = command.COSER_ROLES | command.PERSONAGYM_ROLES
    config = apply_role_overrides(
        load_config(args.config),
        allowed_roles=allowed,
        backends=args.backend,
        models=args.model,
        devices=args.device,
    )
    actor_spec = role_config(config, "actor")
    if actor_spec.backend != "gpu":
        raise ValueError("the real acceptance pilot requires a GPU actor backend")
    registry = BackendRegistry(config)
    try:
        smoke = registry.chat_backend("actor").chat(
            [{"role": "user", "content": "Reply with exactly: RPA pilot ready"}],
            max_tokens=24,
            temperature=0.0,
        )
        if not smoke.strip():
            raise RuntimeError("GPU actor returned an empty smoke-test response")

        base_id = _pilot_id(args)
        common: dict[str, Any] = {
            "config": args.config,
            "manifest": args.manifest,
            "outputs_root": args.outputs_root,
            "seed": args.seed,
            "backend": args.backend,
            "model": args.model,
            "device": args.device,
            "benchmark": "coser",
            "dataset_version": "corrected",
            "group_mapping": None,
            "group_limit": 1,
            "scenarios_per_group": 1,
            "profile_ids": None,
            # The acceptance pilot exercises exactly one PersonaGym profile;
            # leaving this unset would trigger 211 paid dynamic interviews.
            "profile_limit": 1,
            "questions_per_rubric": 1,
            "settings_limit": 1,
            "max_turns": 2,
            "min_turns": 2,
            "include_thoughts": False,
            "pilot_scope": "two-turn-smoke",
            "max_attempts": 3,
            "facd_alpha": 1.0,
            "facd_classifier_model": "siebert/sentiment-roberta-large-english",
            "facd_minimum_fields": 6,
        }
        baseline_args = argparse.Namespace(
            **common,
            run_id=f"{base_id}-coser-baseline",
            facd_components=["none"],
        )
        full_args = argparse.Namespace(
            **common,
            run_id=f"{base_id}-coser-full",
            facd_components=["full"],
        )
        command._preflight_existing_run_artifacts(baseline_args, pipeline=True)
        command._preflight_existing_run_artifacts(full_args, pipeline=True)
        baseline_paths = command._run_context(baseline_args, config)
        full_paths = command._run_context(full_args, config)
        baseline_prepare = command._prepare_stage(baseline_args, config, baseline_paths, registry)
        if command._failed_count(baseline_prepare):
            raise RuntimeError("real CoSER pilot scenario preparation failed")
        record_run_artifact(baseline_paths, "prepared", baseline_paths.prepared)
        full_prepared_bound = validate_run_artifact(
            full_paths,
            "prepared",
            full_paths.prepared,
            required=False,
        )
        if not full_prepared_bound:
            shutil.copy2(baseline_paths.prepared, full_paths.prepared)
        elif file_sha256(full_paths.prepared) != file_sha256(baseline_paths.prepared):
            raise RuntimeError("real FACD pilot conditions do not share prepared scenarios")
        record_run_stage(
            full_paths,
            "prepare",
            {"reused_from": portable_path(baseline_paths.prepared)},
        )
        record_run_artifact(full_paths, "prepared", full_paths.prepared)
        for selected_args, paths in (
            (baseline_args, baseline_paths),
            (full_args, full_paths),
        ):
            run_summary = command._run_stage(selected_args, config, paths, registry)
            if command._failed_count(run_summary):
                raise RuntimeError("real CoSER pilot simulation failed")
            _assert_coser_trajectory(paths.responses, expected_turns=2)
            record_run_artifact(paths, "responses", paths.responses)
            score_summary = command._score_stage(selected_args, config, paths, registry)
            if command._failed_count(score_summary):
                raise RuntimeError("real CoSER pilot scoring failed")
            record_run_artifact(paths, "scores", paths.scores)
            command._refresh_error_stream(paths)
            if run_summary.written + run_summary.skipped < 1:
                raise RuntimeError("real CoSER pilot produced no successful simulation")
            if score_summary.written + score_summary.skipped < 4:
                raise RuntimeError("real CoSER pilot produced incomplete scores")
            _assert_scores(paths.scores, minimum=0.0, maximum=100.0)

        facd_results = analyze_axis(
            load_score_jsonl([baseline_paths.scores, full_paths.scores]),
            "facd",
        )
        if not facd_results:
            raise RuntimeError("real pilot could not form paired FACD statistics")
        write_analysis(facd_results, full_paths.root)
        write_analysis([], baseline_paths.root)
        resumed = command._run_stage(full_args, config, full_paths, registry)
        if resumed.skipped != 1:
            raise RuntimeError("real CoSER resume did not skip its completed sample")

        pg_args = argparse.Namespace(
            **{**common, "benchmark": "personagym"},
            run_id=f"{base_id}-personagym",
            facd_components=None,
        )
        command._preflight_existing_run_artifacts(pg_args, pipeline=True)
        pg_paths = command._run_context(pg_args, config)
        pg_prepare = command._prepare_stage(pg_args, config, pg_paths, registry)
        if command._failed_count(pg_prepare):
            raise RuntimeError("real PersonaGym pilot preparation failed")
        record_run_artifact(pg_paths, "prepared", pg_paths.prepared)
        pg_run = command._run_stage(pg_args, config, pg_paths, registry)
        if command._failed_count(pg_run):
            raise RuntimeError("real PersonaGym pilot interview failed")
        record_run_artifact(pg_paths, "responses", pg_paths.responses)
        pg_score = command._score_stage(pg_args, config, pg_paths, registry)
        if command._failed_count(pg_score):
            raise RuntimeError("real PersonaGym pilot scoring failed")
        record_run_artifact(pg_paths, "scores", pg_paths.scores)
        command._refresh_error_stream(pg_paths)
        if pg_run.written + pg_run.skipped < 1 or pg_score.written + pg_score.skipped < 11:
            raise RuntimeError("real PersonaGym pilot produced incomplete artifacts")
        _assert_scores(pg_paths.scores, minimum=1.0, maximum=5.0)
        pg_resumed = command._run_stage(pg_args, config, pg_paths, registry)
        if pg_resumed.skipped != 1:
            raise RuntimeError("real PersonaGym resume did not skip its completed profile")
        write_analysis([], pg_paths.root)

        for root in (baseline_paths.root, full_paths.root, pg_paths.root):
            findings = scan(root)
            if findings:
                raise RuntimeError(f"credential scan found {len(findings)} item(s) in {root}")
        print(
            json.dumps(
                {
                    "status": "ok",
                    "mode": "real",
                    "gpu_model": actor_spec.model,
                    "coser_facd_statistics": len(facd_results),
                    "coser_pilot_scope": "two-turn-smoke",
                    "personagym_questions": 5,
                    "resume": True,
                    "run_dirs": [
                        str(baseline_paths.root),
                        str(full_paths.root),
                        str(pg_paths.root),
                    ],
                },
                ensure_ascii=False,
            )
        )
    finally:
        registry.release()
    return 0


def run_pilot(args: argparse.Namespace) -> int:
    """Dispatch the credential-free or real acceptance pilot."""

    return _offline_pilot(args) if args.offline else _actual_pilot(args)
