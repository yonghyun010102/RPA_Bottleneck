"""Run manifests and resumable JSONL storage without unsafe pickle caches."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import resource_root

_SENSITIVE_FRAGMENTS = ("api_key", "apikey", "authorization", "credential", "secret")
_SENSITIVE_TOKEN_KEYS = {"token", "access_token", "auth_token", "bearer_token", "refresh_token"}


def canonical_json(value: Any) -> str:
    """Serialize a JSON-compatible value deterministically."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_hash(value: Any, length: int | None = None) -> str:
    """Return a SHA-256 digest for JSON-compatible data."""

    digest = hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
    return digest[:length] if length else digest


def redact(value: Any) -> Any:
    """Recursively redact values whose keys could contain credentials."""

    if isinstance(value, Mapping):
        output: dict[str, Any] = {}
        for key, child in value.items():
            normalized = str(key).lower().replace("-", "_")
            output[str(key)] = (
                "<redacted>"
                if normalized in _SENSITIVE_TOKEN_KEYS
                or any(fragment in normalized for fragment in _SENSITIVE_FRAGMENTS)
                else redact(child)
            )
        return output
    if isinstance(value, list):
        return [redact(child) for child in value]
    if isinstance(value, tuple):
        return tuple(redact(child) for child in value)
    return value


def atomic_write_json(path: Path, value: Any) -> None:
    """Atomically write a formatted UTF-8 JSON document."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(redact(value), handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    """Append one redacted JSON object and fsync it for resumable runs."""

    path.parent.mkdir(parents=True, exist_ok=True)
    line = canonical_json(redact(value))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, rejecting non-object records."""

    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            records.append(value)
    return records


def completed_ids(path: Path, *, id_field: str = "sample_id") -> set[str]:
    """Return successful sample IDs already present in a JSONL artifact."""

    return {
        str(record[id_field])
        for record in read_jsonl(path)
        if record.get("status", "ok") == "ok" and record.get(id_field) is not None
    }


@dataclass(frozen=True)
class RunPaths:
    """Conventional artifact paths for one benchmark run."""

    root: Path

    @property
    def manifest(self) -> Path:
        """Return the run manifest path."""

        return self.root / "run.json"

    @property
    def prepared(self) -> Path:
        """Return the prepared-sample artifact path."""

        return self.root / "prepared.jsonl"

    @property
    def responses(self) -> Path:
        """Return the benchmark-response artifact path."""

        return self.root / "responses.jsonl"

    @property
    def scores(self) -> Path:
        """Return the score artifact path."""

        return self.root / "scores.jsonl"

    @property
    def errors(self) -> Path:
        """Return the optional normalized error stream for this run."""

        return self.root / "errors.jsonl"

    @property
    def analysis_json(self) -> Path:
        """Return the JSON analysis artifact path."""

        return self.root / "analysis.json"

    @property
    def analysis_csv(self) -> Path:
        """Return the CSV analysis artifact path."""

        return self.root / "analysis.csv"


def make_run_paths(
    outputs_root: Path,
    benchmark: str,
    config: Mapping[str, Any],
    run_id: str | None = None,
) -> RunPaths:
    """Create a run directory with a timestamped, configuration-hashed ID."""

    if run_id is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{timestamp}-{content_hash(config, 8)}"
    if not run_id or any(part in run_id for part in ("/", "\\", "..")):
        raise ValueError(f"unsafe run ID: {run_id!r}")
    root = outputs_root / benchmark / run_id
    root.mkdir(parents=True, exist_ok=True)
    return RunPaths(root=root)


def file_sha256(path: Path) -> str:
    """Compute a streaming SHA-256 checksum for a file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_path(path: Path, *, base: Path | None = None) -> str:
    """Return a shareable path label without exposing local parent directories.

    Paths below ``base`` (the stable package resource root by default) are
    stored relative to it. External paths retain only their filename; adjacent
    SHA-256 fields in run manifests provide unambiguous content identity.
    """

    resolved = path.expanduser().resolve()
    root = (base or resource_root()).expanduser().resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return f"<external>/{resolved.name}"


def write_run_manifest(
    paths: RunPaths,
    *,
    benchmark: str,
    config: Mapping[str, Any],
    profile_manifest: Path,
    seed: int,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Persist reproducibility metadata without environment credentials."""

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": benchmark,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "config": config,
        "config_hash": content_hash(config),
        "profile_manifest": portable_path(profile_manifest),
        "profile_manifest_sha256": file_sha256(profile_manifest),
    }
    if extra:
        manifest.update(extra)
    atomic_write_json(paths.manifest, manifest)


def ensure_run_manifest(
    paths: RunPaths,
    *,
    benchmark: str,
    config: Mapping[str, Any],
    profile_manifest: Path,
    seed: int,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Create a run manifest or reject a colliding run ID.

    Resuming with the same ID is safe only when its benchmark, resolved profile
    snapshot, seed, configuration, and caller-provided protocol metadata match.
    This prevents a completed sample from a different configuration being
    silently treated as a cache hit.
    """

    expected: dict[str, Any] = {
        "benchmark": benchmark,
        "seed": seed,
        "config_hash": content_hash(config),
        "profile_manifest_sha256": file_sha256(profile_manifest),
    }
    if extra:
        expected.update(extra)
    if paths.manifest.exists():
        current = json.loads(paths.manifest.read_text(encoding="utf-8"))
        if not isinstance(current, Mapping):
            raise ValueError(f"invalid run manifest: {paths.manifest}")
        mismatches = [key for key, value in expected.items() if current.get(key) != redact(value)]
        if mismatches:
            fields = ", ".join(sorted(mismatches))
            raise ValueError(f"run ID collision at {paths.root}: incompatible {fields}")
        return
    write_run_manifest(
        paths,
        benchmark=benchmark,
        config=config,
        profile_manifest=profile_manifest,
        seed=seed,
        extra=extra,
    )


def ensure_staged_run_manifest(
    paths: RunPaths,
    *,
    benchmark: str,
    config: Mapping[str, Any],
    profile_manifest: Path,
    seed: int,
    stage: str,
    role_names: set[str] | frozenset[str],
    stage_config: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Create or incrementally bind role settings for one benchmark stage.

    Prepare, run, and score intentionally expose different role overrides. A
    whole-config collision check would make a later actor or judge override
    impossible. This function freezes only the roles used by each stage, while
    keeping dataset identity, seed, profile hash, and non-role configuration
    immutable across the complete run.
    """

    roles = config.get("roles")
    if not isinstance(roles, Mapping):
        raise ValueError("run configuration is missing roles")
    missing = sorted(role_names - set(roles))
    if missing:
        raise ValueError(f"run configuration is missing stage roles: {missing}")
    base_config = {key: value for key, value in config.items() if key not in {"roles", "facd"}}
    immutable: dict[str, Any] = {
        "benchmark": benchmark,
        "seed": seed,
        "profile_manifest_sha256": file_sha256(profile_manifest),
        "base_config_hash": content_hash(base_config),
    }
    if extra:
        immutable.update(extra)

    if not paths.manifest.exists():
        write_run_manifest(
            paths,
            benchmark=benchmark,
            config=config,
            profile_manifest=profile_manifest,
            seed=seed,
            extra={**(extra or {}), "base_config_hash": content_hash(base_config)},
        )
    document = json.loads(paths.manifest.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"invalid run manifest: {paths.manifest}")
    mismatches = [key for key, value in immutable.items() if document.get(key) != redact(value)]
    if mismatches:
        fields = ", ".join(sorted(mismatches))
        raise ValueError(f"run ID collision at {paths.root}: incompatible {fields}")

    binding = {
        "roles": {name: roles[name] for name in sorted(role_names)},
        "config": dict(stage_config or {}),
    }
    binding = redact(binding)
    bindings = document.setdefault("stage_bindings", {})
    if not isinstance(bindings, dict):
        raise ValueError(f"invalid stage bindings in run manifest: {paths.manifest}")
    if stage in bindings and bindings[stage] != binding:
        raise ValueError(
            f"run ID collision at {paths.root}: incompatible {stage} role/config binding"
        )

    # A pipeline binding covers every individual benchmark stage.  Reject a
    # later individual-stage override (or a later pipeline override) whenever
    # the two declarations overlap but disagree.  Individual stages remain
    # independent of one another: for example, prepare and score may use
    # different retry limits because those values govern different calls.
    for bound_stage, bound_value in bindings.items():
        if bound_stage == stage or "pipeline" not in {stage, bound_stage}:
            continue
        if not isinstance(bound_value, Mapping):
            raise ValueError(f"invalid {bound_stage} binding in run manifest: {paths.manifest}")
        conflicts = _overlapping_binding_conflicts(binding, bound_value)
        if conflicts:
            fields = ", ".join(conflicts)
            raise ValueError(
                f"run ID collision at {paths.root}: incompatible overlapping "
                f"{stage}/{bound_stage} binding fields: {fields}"
            )
    bindings[stage] = binding

    stored_config = document.get("config")
    if not isinstance(stored_config, dict):
        raise ValueError(f"invalid config in run manifest: {paths.manifest}")
    stored_roles = stored_config.setdefault("roles", {})
    if not isinstance(stored_roles, dict):
        raise ValueError(f"invalid role config in run manifest: {paths.manifest}")
    for role in role_names:
        stored_roles[role] = redact(roles[role])
    if stage_config:
        for key, value in stage_config.items():
            stored_config[key] = redact(value)
    document["config_hash"] = content_hash(stored_config)
    atomic_write_json(paths.manifest, document)


def _overlapping_binding_conflicts(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
) -> list[str]:
    """Return differing leaf paths shared by two stage bindings."""

    conflicts: list[str] = []

    def visit(
        left_value: Mapping[str, Any],
        right_value: Mapping[str, Any],
        prefix: str,
    ) -> None:
        for key in sorted(set(left_value) & set(right_value)):
            left_child = left_value[key]
            right_child = right_value[key]
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(left_child, Mapping) and isinstance(right_child, Mapping):
                visit(left_child, right_child, path)
            elif left_child != right_child:
                conflicts.append(path)

    visit(left, right, "")
    return conflicts


def validate_run_stage_options(
    paths: RunPaths,
    stage: str,
    options: Mapping[str, Any],
) -> None:
    """Read-only check that a resumed stage uses its original options."""

    if not paths.manifest.exists():
        raise FileNotFoundError(f"run manifest does not exist: {paths.manifest}")
    document = json.loads(paths.manifest.read_text(encoding="utf-8"))
    if not isinstance(document, Mapping):
        raise ValueError(f"invalid run manifest: {paths.manifest}")
    stages = document.get("stages", {})
    if not isinstance(stages, Mapping):
        raise ValueError(f"invalid stages in run manifest: {paths.manifest}")
    normalized = redact(dict(options))
    if stage in stages and stages[stage] != normalized:
        raise ValueError(f"run ID collision at {paths.root}: incompatible {stage} options")


def record_run_stage(
    paths: RunPaths,
    stage: str,
    options: Mapping[str, Any],
) -> None:
    """Record immutable stage options while allowing later pipeline stages.

    Repeating a stage with identical options is a resume.  Reusing the same
    run ID with different options is rejected before any model call.
    """

    if not paths.manifest.exists():
        raise FileNotFoundError(f"run manifest does not exist: {paths.manifest}")
    document = json.loads(paths.manifest.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"invalid run manifest: {paths.manifest}")
    stages = document.setdefault("stages", {})
    if not isinstance(stages, dict):
        raise ValueError(f"invalid stages in run manifest: {paths.manifest}")
    normalized = redact(dict(options))
    if stage in stages and stages[stage] != normalized:
        raise ValueError(f"run ID collision at {paths.root}: incompatible {stage} options")
    stages[stage] = normalized
    atomic_write_json(paths.manifest, document)


def record_run_artifact(paths: RunPaths, name: str, path: Path) -> None:
    """Bind a completed stage artifact's exact bytes to the run manifest."""

    if not name or any(character in name for character in "/\\"):
        raise ValueError(f"invalid artifact name: {name!r}")
    if not paths.manifest.exists():
        raise FileNotFoundError(f"run manifest does not exist: {paths.manifest}")
    if not path.is_file():
        raise FileNotFoundError(f"run artifact does not exist: {path}")
    document = json.loads(paths.manifest.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"invalid run manifest: {paths.manifest}")
    artifacts = document.setdefault("artifacts", {})
    if not isinstance(artifacts, dict):
        raise ValueError(f"invalid artifact bindings in run manifest: {paths.manifest}")
    try:
        label = path.resolve().relative_to(paths.root.resolve()).as_posix()
    except ValueError:
        label = portable_path(path)
    binding = {"path": label, "sha256": file_sha256(path)}
    if name in artifacts and artifacts[name] != binding:
        raise ValueError(f"run artifact collision at {paths.root}: {name!r} bytes changed")
    artifacts[name] = binding
    atomic_write_json(paths.manifest, document)


def validate_run_artifact(
    paths: RunPaths,
    name: str,
    path: Path,
    *,
    required: bool = True,
) -> bool:
    """Validate an artifact against its completed-stage hash before paid work."""

    if not paths.manifest.exists():
        if required:
            raise FileNotFoundError(f"run manifest does not exist: {paths.manifest}")
        return False
    document = json.loads(paths.manifest.read_text(encoding="utf-8"))
    if not isinstance(document, Mapping):
        raise ValueError(f"invalid run manifest: {paths.manifest}")
    artifacts = document.get("artifacts", {})
    if not isinstance(artifacts, Mapping):
        raise ValueError(f"invalid artifact bindings in run manifest: {paths.manifest}")
    binding = artifacts.get(name)
    if binding is None:
        if required:
            raise ValueError(
                f"run manifest has no completed {name!r} artifact binding; "
                "finish the preceding stage first"
            )
        return False
    if not isinstance(binding, Mapping) or not isinstance(binding.get("sha256"), str):
        raise ValueError(f"invalid {name!r} artifact binding in run manifest")
    if not path.is_file():
        raise FileNotFoundError(f"run artifact does not exist: {path}")
    if file_sha256(path) != binding["sha256"]:
        raise ValueError(f"run artifact {name!r} does not match the completed-stage SHA-256")
    return True


def atomic_write_jsonl(path: Path, rows: list[Mapping[str, Any]]) -> None:
    """Atomically replace a JSONL file with redacted object rows."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(canonical_json(redact(row)) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
