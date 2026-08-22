from __future__ import annotations

from pathlib import Path

import pytest

import rpa.paths as path_module
from rpa.config import apply_role_overrides, load_config, role_config
from rpa.profiles.loader import DEFAULT_MANIFEST_PATH
from rpa.runtime import (
    append_jsonl,
    atomic_write_json,
    completed_ids,
    make_run_paths,
    portable_path,
    record_run_artifact,
    redact,
    validate_run_artifact,
    write_run_manifest,
)


def test_role_overrides_are_strict_and_non_mutating() -> None:
    original = load_config()
    updated = apply_role_overrides(
        original,
        allowed_roles={"actor", "coser_judge"},
        backends=["actor=openrouter"],
        models=["actor=test/model"],
    )
    assert role_config(updated, "actor").backend == "openrouter"
    assert role_config(updated, "actor").model == "test/model"
    assert role_config(original, "actor").backend == "gpu"
    with pytest.raises(ValueError, match="not valid here"):
        apply_role_overrides(original, allowed_roles={"actor"}, models=["nsp=x"])


def test_personagym_defaults_use_the_paper_gpt4o_judge() -> None:
    """PersonaGym helper and independent judge calls use the paper's GPT-4o snapshot."""

    config = load_config()
    roles = (
        "personagym_setting",
        "personagym_question",
        "personagym_example",
        "personagym_evaluator_1",
        "personagym_evaluator_2",
    )
    for role in roles:
        spec = role_config(config, role)
        assert spec.backend == "openrouter"
        assert spec.model == "openai/gpt-4o-2024-05-13"


def test_runtime_redacts_secrets_and_resumes(tmp_path: Path) -> None:
    document = tmp_path / "run.json"
    atomic_write_json(document, {"api_key": "private", "nested": {"token": "private"}})
    assert "private" not in document.read_text(encoding="utf-8")

    output = tmp_path / "records.jsonl"
    append_jsonl(output, {"sample_id": "ok", "status": "ok"})
    append_jsonl(output, {"sample_id": "failed", "status": "error"})
    assert completed_ids(output) == {"ok"}


def test_redact_keeps_normal_model_fields() -> None:
    assert redact({"model": "Qwen", "max_tokens": 20}) == {
        "model": "Qwen",
        "max_tokens": 20,
    }


def test_portable_path_never_exposes_external_parent_directories(tmp_path: Path) -> None:
    """Run manifests should retain useful labels without workstation paths."""

    repository = tmp_path / "repository"
    repository.mkdir()
    local = repository / "data" / "manifest.jsonl"
    external = tmp_path / "private-user" / "manifest.jsonl"

    assert portable_path(local, base=repository) == "data/manifest.jsonl"
    assert portable_path(external, base=repository) == "<external>/manifest.jsonl"


def test_portable_path_is_independent_of_current_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Launching the same run from another directory must not change provenance."""

    expected = portable_path(DEFAULT_MANIFEST_PATH)
    monkeypatch.chdir(tmp_path)
    assert portable_path(DEFAULT_MANIFEST_PATH) == expected == "data/profiles/manifest.jsonl"


def test_resource_root_supports_user_scheme_data_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``pip install --user`` data directory is a valid resource root."""

    source = tmp_path / "source"
    installed = tmp_path / "prefix" / "share" / "rpa"
    user = tmp_path / "user" / "share" / "rpa"
    (user / "configs").mkdir(parents=True)
    (user / "configs" / "default.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.delenv("RPA_RESOURCE_ROOT", raising=False)
    monkeypatch.setattr(path_module, "SOURCE_ROOT", source)
    monkeypatch.setattr(path_module, "INSTALLED_RESOURCE_ROOT", installed)
    monkeypatch.setattr(path_module, "USER_RESOURCE_ROOT", user)

    assert path_module.resource_root() == user


def test_completed_artifact_hash_rejects_later_byte_changes(tmp_path: Path) -> None:
    """Downstream paid stages consume only the exact completed upstream file."""

    profile_manifest = tmp_path / "manifest.jsonl"
    profile_manifest.write_text('{"profile_id":"p1"}\n', encoding="utf-8")
    paths = make_run_paths(tmp_path / "outputs", "coser", {}, "artifact-binding")
    write_run_manifest(
        paths,
        benchmark="coser",
        config={},
        profile_manifest=profile_manifest,
        seed=42,
    )
    paths.prepared.write_text('{"sample_id":"s1"}\n', encoding="utf-8")
    record_run_artifact(paths, "prepared", paths.prepared)
    assert validate_run_artifact(paths, "prepared", paths.prepared)

    paths.prepared.unlink()
    with pytest.raises(FileNotFoundError, match="does not exist"):
        validate_run_artifact(paths, "prepared", paths.prepared, required=False)

    paths.prepared.write_text('{"sample_id":"tampered"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="completed-stage SHA-256"):
        validate_run_artifact(paths, "prepared", paths.prepared)
    with pytest.raises(ValueError, match="bytes changed"):
        record_run_artifact(paths, "prepared", paths.prepared)
