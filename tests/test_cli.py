"""Focused contract tests for the unified command-line interface."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import rpa.cli as cli
from benchmarks.protocols import iter_jsonl
from rpa.backends import BackendConfigurationError
from rpa.config import apply_role_overrides, load_config, role_config
from rpa.models import parse_gpu_ids
from rpa.runtime import (
    ensure_run_manifest,
    ensure_staged_run_manifest,
    make_run_paths,
    read_jsonl,
    record_run_artifact,
    record_run_stage,
)


@pytest.mark.parametrize(
    ("argv", "command", "detail"),
    [
        (["profiles", "validate"], "profiles", ("profile_command", "validate")),
        (["profiles", "split"], "profiles", ("profile_command", "split")),
        (
            ["profiles", "rewrite", "--axis", "familiarity"],
            "profiles",
            ("profile_command", "rewrite"),
        ),
        (
            ["benchmark", "prepare", "coser"],
            "benchmark",
            ("benchmark_action", "prepare"),
        ),
        (
            ["benchmark", "run", "personagym"],
            "benchmark",
            ("benchmark_action", "run"),
        ),
        (
            ["benchmark", "score", "coser"],
            "benchmark",
            ("benchmark_action", "score"),
        ),
        (
            ["eval", "axes", "--axis", "facd", "--scores", "scores.jsonl", "--output-dir", "out"],
            "eval",
            ("eval_command", "axes"),
        ),
        (["pipeline", "coser"], "pipeline", ("benchmark", "coser")),
        (["pipeline", "personagym"], "pipeline", ("benchmark", "personagym")),
        (["pilot", "--offline"], "pilot", ("offline", True)),
    ],
)
def test_parser_exposes_the_documented_command_tree(
    argv: list[str], command: str, detail: tuple[str, object]
) -> None:
    """Every public command in the approved protocol must remain parseable."""

    args = cli.build_parser().parse_args(argv)

    assert args.command == command
    assert getattr(args, detail[0]) == detail[1]


def test_repeatable_role_overrides_preserve_defaults_and_validate_scope() -> None:
    """Role overrides are repeatable, exact, and limited to the current command."""

    args = cli.build_parser().parse_args(
        [
            "benchmark",
            "run",
            "coser",
            "--backend",
            "actor=openrouter",
            "--model",
            "actor=test/actor",
            "--backend",
            "nsp=gpu",
            "--model",
            "nsp=test/nsp",
            "--device",
            "nsp=cuda:1",
        ]
    )
    configured = cli._configured(args, cli.COSER_ROLES)

    assert role_config(configured, "actor").backend == "openrouter"
    assert role_config(configured, "actor").model == "test/actor"
    assert role_config(configured, "nsp").backend == "gpu"
    assert role_config(configured, "nsp").model == "test/nsp"
    assert role_config(configured, "nsp").device == "cuda:1"
    assert role_config(configured, "scenario").backend == "openrouter"

    wrong_scope = cli.build_parser().parse_args(
        ["profiles", "rewrite", "--axis", "structure", "--model", "actor=test/actor"]
    )
    with pytest.raises(ValueError, match="role 'actor' is not valid here"):
        cli._configured(wrong_scope, {"rewrite"})


def test_unknown_cli_role_fails_before_creating_a_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unknown role must fail before a run directory or model is constructed."""

    output_root = tmp_path / "outputs"
    with pytest.raises(SystemExit) as caught:
        cli.main(
            [
                "benchmark",
                "prepare",
                "coser",
                "--backend",
                "unknown=gpu",
                "--outputs-root",
                str(output_root),
            ]
        )

    assert caught.value.code == 2
    assert "role 'unknown' is not valid here" in capsys.readouterr().err
    assert not output_root.exists()


def test_personagym_parser_has_no_facd_surface() -> None:
    """PersonaGym must reject FACD at parsing rather than after preparation."""

    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["pipeline", "personagym", "--facd-components", "full"])


def test_split_selection_feeds_rewrite_and_personagym_prepare(tmp_path: Path) -> None:
    """The ID-only split artifact is directly consumable by both downstream paths."""

    selection = tmp_path / "selection.jsonl"
    selection.write_text(
        '{"profile_id":"rpa-0001"}\n{"profile_id":"rpa-0002"}\n',
        encoding="utf-8",
    )
    rewrite_args = cli.build_parser().parse_args(
        ["profiles", "rewrite", "--axis", "structure", "--selection", str(selection)]
    )
    assert [entry.profile_id for entry in cli._selected_entries(rewrite_args)] == [
        "rpa-0001",
        "rpa-0002",
    ]

    outputs = tmp_path / "outputs"
    assert (
        cli.main(
            [
                "benchmark",
                "prepare",
                "personagym",
                "--selection",
                str(selection),
                "--outputs-root",
                str(outputs),
                "--run-id",
                "selected",
            ]
        )
        == 0
    )
    run_dir = outputs / "personagym" / "selected"
    assert [row["profile_id"] for row in iter_jsonl(run_dir / "prepared.jsonl")] == [
        "rpa-0001",
        "rpa-0002",
    ]
    run_manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run_manifest["stages"]["prepare"]["selection_sha256"]
    assert run_manifest["stages"]["prepare"]["selection"] == "<external>/selection.jsonl"


def test_profile_selection_sources_are_mutually_exclusive(tmp_path: Path) -> None:
    """An explicit ID list cannot silently override a split selection artifact."""

    selection = tmp_path / "selection.jsonl"
    selection.write_text('{"profile_id":"rpa-0001"}\n', encoding="utf-8")
    outputs = tmp_path / "outputs"
    with pytest.raises(SystemExit) as caught:
        cli.main(
            [
                "benchmark",
                "prepare",
                "personagym",
                "--selection",
                str(selection),
                "--profile-id",
                "rpa-0002",
                "--outputs-root",
                str(outputs),
            ]
        )
    assert caught.value.code == 2
    assert not outputs.exists()


def test_unknown_profile_selection_fails_without_partial_execution(tmp_path: Path) -> None:
    """A typo in an otherwise valid ID selection must not run a smaller subset."""

    selection = tmp_path / "selection.jsonl"
    selection.write_text(
        '{"profile_id":"rpa-0001"}\n{"profile_id":"rpa-does-not-exist"}\n',
        encoding="utf-8",
    )
    outputs = tmp_path / "outputs"
    with pytest.raises(SystemExit) as caught:
        cli.main(
            [
                "benchmark",
                "prepare",
                "personagym",
                "--selection",
                str(selection),
                "--outputs-root",
                str(outputs),
            ]
        )
    assert caught.value.code == 2
    assert not outputs.exists()

    rewrite_args = cli.build_parser().parse_args(
        ["profiles", "rewrite", "--axis", "structure", "--selection", str(selection)]
    )
    with pytest.raises(ValueError, match="unknown requested profile IDs"):
        cli._selected_entries(rewrite_args)


def test_all_axis_cells_rejects_ignored_selection_filters(tmp_path: Path) -> None:
    """All-cell splitting never accepts options that it cannot honor."""

    with pytest.raises(SystemExit) as caught:
        cli.main(
            [
                "profiles",
                "split",
                "--all-axis-cells",
                "--familiarity",
                "known",
                "--output-root",
                str(tmp_path / "splits"),
            ]
        )
    assert caught.value.code == 2
    assert not (tmp_path / "splits").exists()

    with pytest.raises(SystemExit) as zero_limit:
        cli.main(
            [
                "profiles",
                "split",
                "--all-axis-cells",
                "--limit",
                "0",
                "--output-root",
                str(tmp_path / "zero-limit"),
            ]
        )
    assert zero_limit.value.code == 2
    assert not (tmp_path / "zero-limit").exists()


def test_profile_rewrite_retry_limit_fails_before_backend_construction(tmp_path: Path) -> None:
    """Paid profile rewrites accept at most five validation attempts."""

    output = tmp_path / "rewrites"
    with pytest.raises(SystemExit) as caught:
        cli.main(
            [
                "profiles",
                "rewrite",
                "--axis",
                "structure",
                "--max-attempts",
                "6",
                "--output-dir",
                str(output),
            ]
        )
    assert caught.value.code == 2
    assert not output.exists()


def test_profile_rewrite_failure_writes_sanitized_error_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed paid rewrite leaves a resumable, credential-safe diagnostic."""

    from rpa.backends import BackendRequestError

    output = tmp_path / "rewrites"

    class FailingBackend:
        def chat(self, messages: object, **kwargs: object) -> str:
            raise BackendRequestError("Bearer private-profile-token-123456789 failed")

    class FakeRegistry:
        def __init__(self, config: object) -> None:
            pass

        def chat_backend(self, role: str) -> FailingBackend:
            return FailingBackend()

        def release(self) -> None:
            pass

    monkeypatch.setattr(cli, "BackendRegistry", FakeRegistry)
    with pytest.raises(SystemExit) as caught:
        cli.main(
            [
                "profiles",
                "rewrite",
                "--axis",
                "structure",
                "--limit",
                "1",
                "--max-attempts",
                "1",
                "--output-dir",
                str(output),
            ]
        )
    assert caught.value.code == 2
    [error] = read_jsonl(output / "errors.jsonl")
    assert error["artifact"] == "profile-rewrite"
    assert error["status"] == "error"
    assert "private-profile-token" not in error["message"]


@pytest.mark.parametrize(
    "facd_args",
    [
        ["--facd-components", "padding"],
        ["--backend", "actor=openrouter", "--facd-components", "full"],
    ],
)
def test_invalid_facd_fails_before_run_creation(
    tmp_path: Path,
    facd_args: list[str],
) -> None:
    output_root = tmp_path / "outputs"
    with pytest.raises(SystemExit) as caught:
        cli.main(
            [
                "benchmark",
                "run",
                "coser",
                "--outputs-root",
                str(output_root),
                *facd_args,
            ]
        )
    assert caught.value.code == 2
    assert not output_root.exists()


@pytest.mark.parametrize(
    "nonpaper_args",
    [
        ["--facd-minimum-fields", "5"],
        ["--facd-classifier-model", "example/nonpaper-classifier"],
    ],
)
def test_full_facd_fixes_paper_profile_settings_before_run_creation(
    tmp_path: Path,
    nonpaper_args: list[str],
) -> None:
    """The final ``full`` label is reserved for the exact paper configuration."""

    output_root = tmp_path / "outputs"
    with pytest.raises(SystemExit) as caught:
        cli.main(
            [
                "benchmark",
                "run",
                "coser",
                "--outputs-root",
                str(output_root),
                "--facd-components",
                "full",
                *nonpaper_args,
            ]
        )
    assert caught.value.code == 2
    assert not output_root.exists()


def test_fatal_remote_error_is_sanitized_and_survives_error_refresh(tmp_path: Path) -> None:
    """Run-wide provider failures remain auditable without leaking credentials."""

    from rpa.backends import BackendRequestError

    paths = make_run_paths(tmp_path / "outputs", "coser", {}, "fatal-provider")
    cli._record_runtime_error(
        paths,
        "score",
        BackendRequestError("Bearer secret-provider-token-123456789 failed"),
    )
    cli._refresh_error_stream(paths)

    rows = read_jsonl(paths.errors)
    assert len(rows) == 1
    assert rows[0]["artifact"] == "runtime"
    assert rows[0]["stage"] == "score"
    assert rows[0]["status"] == "error"
    assert "secret-provider-token" not in rows[0]["message"]


def test_pipeline_stops_after_a_failed_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial prepare never advances to paid run/score work or returns success."""

    args = cli.build_parser().parse_args(
        [
            "pipeline",
            "coser",
            "--outputs-root",
            str(tmp_path / "outputs"),
            "--run-id",
            "partial",
        ]
    )
    paths = make_run_paths(tmp_path / "outputs", "coser", {}, "partial")
    calls: list[str] = []
    config = load_config()

    class FakeRegistry:
        def __init__(self, config: object) -> None:
            calls.append("registry")

        def release(self) -> None:
            calls.append("release")

    monkeypatch.setattr(cli, "_configured", lambda *args, **kwargs: config)
    monkeypatch.setattr(cli, "_run_context", lambda *args, **kwargs: paths)
    monkeypatch.setattr(cli, "record_run_stage", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "BackendRegistry", FakeRegistry)
    monkeypatch.setattr(
        cli,
        "_prepare_stage",
        lambda *args, **kwargs: SimpleNamespace(written=0, skipped=0, failed=1),
    )
    monkeypatch.setattr(cli, "_refresh_error_stream", lambda paths: calls.append("refresh"))
    monkeypatch.setattr(cli, "_print_summary", lambda *args: calls.append("summary"))
    monkeypatch.setattr(
        cli,
        "_validate_prepared_run_boundary",
        lambda *args: calls.append("run-boundary"),
    )

    with pytest.raises(ValueError, match="prepare stage produced 1 failed"):
        cli._handle_benchmark(args, pipeline=True)
    assert calls == ["registry", "refresh", "summary", "release"]


def test_resumed_pipeline_rejects_changed_run_options_before_prepare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All downstream controls are frozen before a resumed paid prepare call."""

    common = [
        "pipeline",
        "coser",
        "--outputs-root",
        str(tmp_path / "outputs"),
        "--run-id",
        "prebound",
        "--group-limit",
        "1",
        "--scenarios-per-group",
        "1",
        "--min-turns",
        "1",
    ]
    original = cli.build_parser().parse_args([*common, "--max-turns", "2"])
    config = cli._configured(original, cli._roles_for_args(original, None))
    paths = cli._run_context(original, config)
    record_run_stage(paths, "prepare", cli._prepare_stage_options(original, config))
    record_run_stage(paths, "run", cli._run_stage_options(original))

    changed = cli.build_parser().parse_args([*common, "--max-turns", "3"])
    calls: list[str] = []
    monkeypatch.setattr(
        cli,
        "_prepare_stage",
        lambda *args, **kwargs: calls.append("prepare"),
    )
    with pytest.raises(ValueError, match="incompatible run options"):
        cli._handle_benchmark(changed, pipeline=True)
    assert calls == []


def test_tampered_bound_artifact_fails_before_manifest_mutation_or_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume validation is read-only until every upstream SHA check passes."""

    prepare_args = cli.build_parser().parse_args(
        [
            "benchmark",
            "prepare",
            "personagym",
            "--outputs-root",
            str(tmp_path / "outputs"),
            "--run-id",
            "tampered-upstream",
            "--profile-limit",
            "1",
        ]
    )
    config = cli._configured(prepare_args, cli._roles_for_args(prepare_args, "prepare"))
    paths = cli._run_context(prepare_args, config)
    cli._prepare_stage(prepare_args, config, paths, object())  # type: ignore[arg-type]
    record_run_artifact(paths, "prepared", paths.prepared)
    original_manifest = paths.manifest.read_bytes()
    paths.prepared.write_text('{"tampered":true}\n', encoding="utf-8")

    run_args = cli.build_parser().parse_args(
        [
            "benchmark",
            "run",
            "personagym",
            "--outputs-root",
            str(tmp_path / "outputs"),
            "--run-id",
            "tampered-upstream",
        ]
    )

    def forbidden_registry(config: object) -> None:
        raise AssertionError("BackendRegistry must not be constructed")

    monkeypatch.setattr(cli, "BackendRegistry", forbidden_registry)
    with pytest.raises(ValueError, match="completed-stage SHA-256"):
        cli._handle_benchmark(run_args)
    assert paths.manifest.read_bytes() == original_manifest


def test_pipeline_stage_option_conflict_fails_before_manifest_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed pipeline resume must not leave a partial pipeline binding."""

    prepare_args = cli.build_parser().parse_args(
        [
            "benchmark",
            "prepare",
            "personagym",
            "--outputs-root",
            str(tmp_path / "outputs"),
            "--run-id",
            "stage-conflict",
            "--profile-limit",
            "1",
        ]
    )
    config = cli._configured(prepare_args, cli._roles_for_args(prepare_args, "prepare"))
    paths = cli._run_context(prepare_args, config)
    cli._prepare_stage(prepare_args, config, paths, object())  # type: ignore[arg-type]
    record_run_artifact(paths, "prepared", paths.prepared)
    original_manifest = paths.manifest.read_bytes()

    pipeline_args = cli.build_parser().parse_args(
        [
            "pipeline",
            "personagym",
            "--outputs-root",
            str(tmp_path / "outputs"),
            "--run-id",
            "stage-conflict",
            "--profile-limit",
            "2",
        ]
    )

    def forbidden_run_context(*args: object, **kwargs: object) -> None:
        raise AssertionError("run context must not mutate a conflicting manifest")

    monkeypatch.setattr(cli, "_run_context", forbidden_run_context)
    with pytest.raises(ValueError, match="incompatible prepare options"):
        cli._handle_benchmark(pipeline_args, pipeline=True)
    assert paths.manifest.read_bytes() == original_manifest


def test_stage_specific_role_is_rejected_without_side_effects(tmp_path: Path) -> None:
    output_root = tmp_path / "outputs"
    with pytest.raises(SystemExit):
        cli.main(
            [
                "benchmark",
                "prepare",
                "coser",
                "--model",
                "coser_judge=test/judge",
                "--outputs-root",
                str(output_root),
            ]
        )
    assert not output_root.exists()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("auto", (0,)),
        ("cuda", (0,)),
        ("cuda:2", (2,)),
        ("0,2", (0, 2)),
    ],
)
def test_gpu_device_parser_uses_logical_visible_indices(
    value: str, expected: tuple[int, ...]
) -> None:
    """Device selectors use logical indices after CUDA_VISIBLE_DEVICES remapping."""

    assert parse_gpu_ids(value) == expected


@pytest.mark.parametrize("value", ["cpu", "cuda:x", "0,0", "0,,1", "-1"])
def test_gpu_device_parser_rejects_ambiguous_or_invalid_values(value: str) -> None:
    """Invalid GPU selectors must not silently select another device."""

    with pytest.raises(BackendConfigurationError):
        parse_gpu_ids(value)


def test_run_manifest_resumes_only_identical_inputs_and_stage_options(tmp_path: Path) -> None:
    """A reused run ID is accepted only for an identical reproducibility key."""

    profile_manifest = tmp_path / "manifest.jsonl"
    profile_manifest.write_text('{"profile_id":"rpa-0001"}\n', encoding="utf-8")
    config = {"roles": {"actor": {"backend": "gpu", "model": "test/actor"}}}
    paths = make_run_paths(tmp_path / "outputs", "coser", config, "stable-run")
    kwargs = {
        "benchmark": "coser",
        "config": config,
        "profile_manifest": profile_manifest,
        "seed": 42,
        "extra": {"data_version": "corrected"},
    }

    ensure_run_manifest(paths, **kwargs)
    ensure_run_manifest(paths, **kwargs)
    record_run_stage(paths, "run", {"max_turns": 2, "facd_components": ["full"]})
    record_run_stage(paths, "run", {"max_turns": 2, "facd_components": ["full"]})

    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert manifest["profile_manifest_sha256"]
    assert manifest["config_hash"]
    assert manifest["stages"]["run"]["facd_components"] == ["full"]

    with pytest.raises(ValueError, match="incompatible run options"):
        record_run_stage(paths, "run", {"max_turns": 3, "facd_components": ["full"]})

    changed_config = {"roles": {"actor": {"backend": "gpu", "model": "other/actor"}}}
    with pytest.raises(ValueError, match="incompatible config_hash"):
        ensure_run_manifest(paths, **{**kwargs, "config": changed_config})

    profile_manifest.write_text('{"profile_id":"rpa-0002"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible profile_manifest_sha256"):
        ensure_run_manifest(paths, **kwargs)


def test_staged_manifest_merges_legitimate_role_overrides(tmp_path: Path) -> None:
    """Prepare/run/score may bind their own roles under one resumable run ID."""

    profile_manifest = tmp_path / "manifest.jsonl"
    profile_manifest.write_text('{"profile_id":"rpa-0001"}\n', encoding="utf-8")
    config = load_config()
    paths = make_run_paths(tmp_path / "outputs", "coser", config, "staged")
    common = {
        "paths": paths,
        "benchmark": "coser",
        "profile_manifest": profile_manifest,
        "seed": 42,
        "extra": {"data_version": "corrected"},
    }
    ensure_staged_run_manifest(
        **common,
        config=config,
        stage="prepare",
        role_names={"scenario"},
    )
    actor_config = apply_role_overrides(
        config,
        allowed_roles={"actor", "nsp", "environment"},
        models=["actor=test/actor"],
    )
    ensure_staged_run_manifest(
        **common,
        config=actor_config,
        stage="run",
        role_names={"actor", "nsp", "environment"},
        stage_config={"facd": {"components": ["full"], "alpha": 1.0}},
    )
    judge_config = apply_role_overrides(
        config,
        allowed_roles={"coser_judge"},
        models=["coser_judge=test/judge"],
    )
    ensure_staged_run_manifest(
        **common,
        config=judge_config,
        stage="score",
        role_names={"coser_judge"},
    )

    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert manifest["config"]["roles"]["actor"]["model"] == "test/actor"
    assert manifest["config"]["roles"]["coser_judge"]["model"] == "test/judge"
    assert manifest["config"]["facd"]["components"] == ["full"]
    assert set(manifest["stage_bindings"]) == {"prepare", "run", "score"}

    changed_actor = apply_role_overrides(
        config,
        allowed_roles={"actor", "nsp", "environment"},
        models=["actor=other/actor"],
    )
    with pytest.raises(ValueError, match="incompatible run role/config binding"):
        ensure_staged_run_manifest(
            **common,
            config=changed_actor,
            stage="run",
            role_names={"actor", "nsp", "environment"},
            stage_config={"facd": {"components": ["full"], "alpha": 1.0}},
        )


def test_coser_run_manifest_binds_facd_padding_and_retry_options(tmp_path: Path) -> None:
    """FACD padding and retry controls must be part of the resume identity."""

    args = cli.build_parser().parse_args(
        [
            "benchmark",
            "run",
            "coser",
            "--outputs-root",
            str(tmp_path / "outputs"),
            "--run-id",
            "facd-provenance",
            "--facd-components",
            "filter",
            "padding",
            "--facd-minimum-fields",
            "9",
            "--max-attempts",
            "4",
        ]
    )
    config = cli._configured(args, cli._roles_for_args(args, "run"))
    paths = cli._run_context(args, config)

    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    binding = manifest["stage_bindings"]["run"]["config"]
    assert binding["facd"]["minimum_non_pa_fields"] == 9
    assert binding["max_attempts"] == 4
    assert manifest["config"]["facd"]["minimum_non_pa_fields"] == 9


def test_coser_run_stage_records_facd_padding_and_retry_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The human-readable stage record includes every behavior control."""

    args = cli.build_parser().parse_args(
        [
            "benchmark",
            "run",
            "coser",
            "--facd-components",
            "filter",
            "padding",
            "--facd-minimum-fields",
            "8",
            "--max-attempts",
            "3",
        ]
    )
    config = cli._configured(args, cli._roles_for_args(args, "run"))
    paths = make_run_paths(tmp_path / "outputs", "coser", config, "stage-options")
    paths.prepared.write_text("{}\n", encoding="utf-8")
    recorded: dict[str, object] = {}

    class FakeRegistry:
        def chat_backend(self, role: str) -> object:
            return object()

        def callable(self, role: str, **kwargs: object) -> object:
            return object()

    monkeypatch.setattr(
        cli,
        "record_run_stage",
        lambda paths, stage, options: recorded.update({"stage": stage, "options": options}),
    )
    monkeypatch.setattr(cli, "_facd_actor_options", lambda *args, **kwargs: {})
    monkeypatch.setattr(cli, "_validate_prepared_run_boundary", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "as_facd_actor_callable", lambda backend: backend)
    monkeypatch.setattr(cli, "run_coser", lambda *args, **kwargs: object())

    cli._run_stage(args, config, paths, FakeRegistry())  # type: ignore[arg-type]

    assert recorded["stage"] == "run"
    options = recorded["options"]
    assert isinstance(options, dict)
    assert options["facd_minimum_fields"] == 8
    assert options["max_attempts"] == 3


@pytest.mark.parametrize("pipeline_first", [True, False])
@pytest.mark.parametrize("conflict", ["role", "config"])
def test_pipeline_and_individual_stage_reject_overlapping_conflicts(
    tmp_path: Path,
    pipeline_first: bool,
    conflict: str,
) -> None:
    """Pipeline bindings cannot be silently changed by an individual stage."""

    profile_manifest = tmp_path / "manifest.jsonl"
    profile_manifest.write_text('{"profile_id":"rpa-0001"}\n', encoding="utf-8")
    base = load_config()
    changed = (
        apply_role_overrides(
            base,
            allowed_roles={"actor"},
            models=["actor=conflicting/actor"],
        )
        if conflict == "role"
        else base
    )
    pipeline_stage_config = {
        "facd": {"components": ["full"], "minimum_non_pa_fields": 6},
        "max_attempts": 5,
    }
    run_stage_config = {
        "facd": {
            "components": ["full"],
            "minimum_non_pa_fields": 7 if conflict == "config" else 6,
        },
        "max_attempts": 5,
    }
    paths = make_run_paths(tmp_path / "outputs", "coser", base, "overlap")
    common = {
        "paths": paths,
        "benchmark": "coser",
        "profile_manifest": profile_manifest,
        "seed": 42,
    }
    pipeline_call = {
        **common,
        "config": base,
        "stage": "pipeline",
        "role_names": {"actor", "scenario"},
        "stage_config": pipeline_stage_config,
    }
    run_call = {
        **common,
        "config": changed,
        "stage": "run",
        "role_names": {"actor"},
        "stage_config": run_stage_config,
    }
    first, second = (pipeline_call, run_call) if pipeline_first else (run_call, pipeline_call)

    ensure_staged_run_manifest(**first)
    with pytest.raises(ValueError, match="incompatible overlapping"):
        ensure_staged_run_manifest(**second)


def test_individual_stages_may_bind_distinct_retry_limits(tmp_path: Path) -> None:
    """Retry limits for disjoint individual stages do not conflict."""

    profile_manifest = tmp_path / "manifest.jsonl"
    profile_manifest.write_text('{"profile_id":"rpa-0001"}\n', encoding="utf-8")
    config = load_config()
    paths = make_run_paths(tmp_path / "outputs", "coser", config, "individual")
    common = {
        "paths": paths,
        "benchmark": "coser",
        "config": config,
        "profile_manifest": profile_manifest,
        "seed": 42,
    }

    ensure_staged_run_manifest(
        **common,
        stage="prepare",
        role_names={"scenario"},
        stage_config={"max_attempts": 3},
    )
    ensure_staged_run_manifest(
        **common,
        stage="run",
        role_names={"actor"},
        stage_config={"max_attempts": 5},
    )

    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert manifest["stage_bindings"]["prepare"]["config"]["max_attempts"] == 3
    assert manifest["stage_bindings"]["run"]["config"]["max_attempts"] == 5


def test_run_id_rejects_path_traversal(tmp_path: Path) -> None:
    """A user-supplied run ID may not escape the benchmark output directory."""

    with pytest.raises(ValueError, match="unsafe run ID"):
        make_run_paths(tmp_path, "coser", {}, "../outside")


def test_module_entrypoint_help_smoke() -> None:
    """The installed-style module entry point must start without optional models."""

    project_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-m", "rpa", "--help"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0
    assert "profiles" in completed.stdout
    assert "benchmark" in completed.stdout
    assert "pipeline" in completed.stdout
    assert "pilot" in completed.stdout


def test_profile_validation_cli_smoke(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A read-only command executes without constructing any model backend."""

    monkeypatch.setattr(cli, "validate_dataset", lambda manifest, groups: [])
    monkeypatch.setattr(cli, "load_manifest", lambda manifest: [object()] * 211)

    assert cli.main(["profiles", "validate"]) == 0
    assert "Validated 211 canonical profiles." in capsys.readouterr().out


def test_offline_pilot_cli_completes_and_binds_all_stage_artifacts(
    tmp_path: Path,
) -> None:
    """The credential-free acceptance pilot exercises both benchmarks and resume."""

    output_root = tmp_path / "outputs"
    assert (
        cli.main(
            [
                "pilot",
                "--offline",
                "--outputs-root",
                str(output_root),
                "--run-id",
                "test-offline",
            ]
        )
        == 0
    )
    run_dirs = [
        output_root / "coser" / "test-offline-coser-baseline",
        output_root / "coser" / "test-offline-coser-full",
        output_root / "personagym" / "test-offline-personagym",
    ]
    for run_dir in run_dirs:
        manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        assert set(manifest["artifacts"]) == {"prepared", "responses", "scores"}
        assert (run_dir / "analysis.json").is_file()
        assert (run_dir / "analysis.csv").is_file()
