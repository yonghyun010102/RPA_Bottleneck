"""Unified command-line interface for the reproducible RPA workflow."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.coser import (
    CoSERRunConfig,
    CoSERScoreConfig,
    PrepareConfig,
    prepare_coser,
    rebind_prepared_coser,
    run_coser,
    score_coser,
    validate_coser_prepared,
)
from benchmarks.manifest import load_profiles as load_benchmark_profiles
from benchmarks.personagym import (
    PersonaGymRunConfig,
    PersonaGymScoreConfig,
    prepare_personagym,
    reuse_personagym_questions,
    run_personagym,
    score_personagym,
    validate_personagym_prepared,
)
from benchmarks.protocols import iter_jsonl, safe_error_message
from eval.statistics import analyze_axis, load_score_jsonl, write_analysis

from .backends import BackendError
from .config import apply_role_overrides, load_config, parse_assignment, role_config
from .facd import (
    MINIMUM_NON_PA_FIELDS,
    FACDConfig,
    FACDError,
    SiebertClassifier,
    as_facd_actor_callable,
    build_facd_profile,
)
from .models import BackendRegistry, parse_gpu_ids
from .paths import default_outputs_root, resource_root
from .profiles.loader import (
    DEFAULT_GROUP_MAPPINGS_PATH,
    DEFAULT_LEGACY_GROUP_MAPPINGS_PATH,
    DEFAULT_MANIFEST_PATH,
    load_manifest,
    load_profile,
    select_entries,
)
from .profiles.rewrite import (
    rewrite_disposition_profile,
    rewrite_familiarity_profiles,
    rewrite_structure_profile,
    write_rewrite_outputs,
)
from .profiles.split import load_selection_ids, materialize_split, split_by_axes
from .profiles.validate import validate_dataset
from .runtime import (
    RunPaths,
    append_jsonl,
    atomic_write_jsonl,
    ensure_staged_run_manifest,
    file_sha256,
    make_run_paths,
    portable_path,
    read_jsonl,
    record_run_artifact,
    record_run_stage,
    validate_run_artifact,
    validate_run_stage_options,
)

PROJECT_ROOT = resource_root()
DEFAULT_OUTPUTS_ROOT = default_outputs_root()

COSER_ROLES = frozenset({"actor", "scenario", "environment", "nsp", "coser_judge"})
PERSONAGYM_ROLES = frozenset(
    {
        "actor",
        "personagym_setting",
        "personagym_question",
        "personagym_example",
        "personagym_evaluator_1",
        "personagym_evaluator_2",
    }
)


def _add_backend_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        action="append",
        default=[],
        metavar="ROLE=gpu|openrouter",
        help="Override a role backend; repeat for multiple roles.",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="ROLE=MODEL_ID",
        help="Override an exact role model ID; repeat for multiple roles.",
    )
    parser.add_argument(
        "--device",
        action="append",
        default=[],
        metavar="ROLE=DEVICE",
        help="Select logical CUDA devices, e.g. actor=cuda:0 or actor=0,1.",
    )


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--outputs-root", type=Path, default=DEFAULT_OUTPUTS_ROOT)
    parser.add_argument("--run-id", help="Stable run directory name used for resume.")
    parser.add_argument("--seed", type=int, default=42)


def _add_facd_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--facd-components",
        nargs="+",
        choices=("none", "filter", "padding", "contrast", "full"),
        default=None,
        help="FACD components. Padding and contrast require filter; full is final FACD.",
    )
    parser.add_argument("--facd-alpha", type=float, default=1.0)
    parser.add_argument(
        "--facd-classifier-model",
        default="siebert/sentiment-roberta-large-english",
    )
    parser.add_argument("--facd-minimum-fields", type=int, default=6)


def _add_profile_selection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile-id", action="append", dest="profile_ids")
    parser.add_argument("--familiarity", choices=("known", "unknown"))
    parser.add_argument("--disposition", choices=("moral", "immoral"))
    parser.add_argument("--limit", type=int)


def build_parser() -> argparse.ArgumentParser:
    """Build the complete ``rpa`` argparse tree."""

    parser = argparse.ArgumentParser(prog="rpa", description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "default.json",
        help="JSON configuration file (place this option before the command).",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    profiles = commands.add_parser("profiles", help="Validate, split, or rewrite profiles.")
    profile_commands = profiles.add_subparsers(dest="profile_command", required=True)
    validate = profile_commands.add_parser("validate")
    validate.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    validate.add_argument("--group-mappings", type=Path, default=DEFAULT_GROUP_MAPPINGS_PATH)

    split = profile_commands.add_parser("split")
    split.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    split.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUTS_ROOT / "profiles" / "splits",
    )
    _add_profile_selection(split)
    split.add_argument("--coser-group-id")
    split.add_argument("--all-axis-cells", action="store_true")
    split.add_argument("--overwrite", action="store_true")

    rewrite = profile_commands.add_parser("rewrite")
    rewrite.add_argument(
        "--axis",
        choices=("familiarity", "structure", "disposition"),
        required=True,
    )
    rewrite.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    rewrite.add_argument("--output-dir", type=Path)
    _add_profile_selection(rewrite)
    rewrite.add_argument(
        "--selection",
        type=Path,
        help="Consume profile IDs from a profiles split selection.jsonl file.",
    )
    rewrite.add_argument("--batch-size", type=int, default=32)
    rewrite.add_argument("--max-attempts", type=int, default=3)
    rewrite.add_argument("--overwrite", action="store_true")
    _add_backend_arguments(rewrite)

    benchmark = commands.add_parser("benchmark", help="Run one benchmark stage.")
    benchmark_actions = benchmark.add_subparsers(dest="benchmark_action", required=True)
    for action in ("prepare", "run", "score"):
        stage = benchmark_actions.add_parser(action)
        stage_benchmarks = stage.add_subparsers(dest="benchmark", required=True)

        coser = stage_benchmarks.add_parser("coser")
        _add_run_arguments(coser)
        _add_backend_arguments(coser)
        coser.add_argument(
            "--dataset-version", choices=("corrected", "legacy"), default="corrected"
        )
        coser.add_argument("--group-mapping", type=Path)
        coser.add_argument("--max-attempts", type=int, default=5)
        if action == "prepare":
            coser.add_argument("--group-limit", type=int)
            coser.add_argument(
                "--reuse-scenarios-from",
                type=Path,
                help="Rebind exact prepared scenarios to this profile manifest.",
            )
            coser.add_argument("--scenarios-per-group", type=int, choices=(1, 2, 3), default=3)
        elif action == "run":
            coser.add_argument("--max-turns", type=int, default=18)
            coser.add_argument("--min-turns", type=int, default=6)
            coser.add_argument(
                "--include-thoughts",
                action="store_true",
                help=(
                    "Request inline [private thought] annotations. The paper-aligned "
                    "default generates speech and visible action only."
                ),
            )
            _add_facd_arguments(coser)

        personagym = stage_benchmarks.add_parser("personagym")
        _add_run_arguments(personagym)
        _add_backend_arguments(personagym)
        personagym.add_argument("--max-attempts", type=int, default=5)
        if action == "prepare":
            personagym.add_argument("--profile-id", action="append", dest="profile_ids")
            personagym.add_argument(
                "--selection",
                type=Path,
                help="Consume profile IDs from a profiles split selection.jsonl file.",
            )
            personagym.add_argument("--profile-limit", type=int)
        elif action == "run":
            personagym.add_argument("--profile-limit", type=int)
            personagym.add_argument("--questions-per-rubric", type=int, default=10)
            personagym.add_argument("--settings-limit", type=int, default=5)
            personagym.add_argument(
                "--reuse-questions-from",
                type=Path,
                help=(
                    "Reuse exact settings/questions from a successful PersonaGym "
                    "responses JSONL file and regenerate only actor answers."
                ),
            )

    evaluate = commands.add_parser("eval", help="Run paper-aligned axis statistics.")
    eval_commands = evaluate.add_subparsers(dest="eval_command", required=True)
    axes = eval_commands.add_parser("axes")
    axes.add_argument(
        "--axis", choices=("familiarity", "disposition", "structure", "facd"), required=True
    )
    axes.add_argument("--scores", type=Path, nargs="+", required=True)
    axes.add_argument("--output-dir", type=Path, required=True)

    pipeline = commands.add_parser("pipeline", help="Prepare, run, score, and analyze.")
    pipeline_benchmarks = pipeline.add_subparsers(dest="benchmark", required=True)

    coser_pipeline = pipeline_benchmarks.add_parser("coser")
    _add_run_arguments(coser_pipeline)
    _add_backend_arguments(coser_pipeline)
    coser_pipeline.add_argument(
        "--dataset-version", choices=("corrected", "legacy"), default="corrected"
    )
    coser_pipeline.add_argument("--group-mapping", type=Path)
    coser_pipeline.add_argument("--group-limit", type=int)
    coser_pipeline.add_argument(
        "--reuse-scenarios-from",
        type=Path,
        help="Reuse exact scenarios/pair IDs while rebinding actor profiles.",
    )
    coser_pipeline.add_argument("--scenarios-per-group", type=int, choices=(1, 2, 3), default=3)
    coser_pipeline.add_argument("--max-turns", type=int, default=18)
    coser_pipeline.add_argument("--min-turns", type=int, default=6)
    coser_pipeline.add_argument(
        "--include-thoughts",
        action="store_true",
        help=(
            "Request inline [private thought] annotations. The paper-aligned "
            "default generates speech and visible action only."
        ),
    )
    coser_pipeline.add_argument("--max-attempts", type=int, default=5)
    _add_facd_arguments(coser_pipeline)

    personagym_pipeline = pipeline_benchmarks.add_parser("personagym")
    _add_run_arguments(personagym_pipeline)
    _add_backend_arguments(personagym_pipeline)
    personagym_pipeline.add_argument("--profile-id", action="append", dest="profile_ids")
    personagym_pipeline.add_argument(
        "--selection",
        type=Path,
        help="Consume profile IDs from a profiles split selection.jsonl file.",
    )
    personagym_pipeline.add_argument("--profile-limit", type=int)
    personagym_pipeline.add_argument("--questions-per-rubric", type=int, default=10)
    personagym_pipeline.add_argument("--settings-limit", type=int, default=5)
    personagym_pipeline.add_argument(
        "--reuse-questions-from",
        type=Path,
        help=(
            "Reuse exact settings/questions from successful PersonaGym responses "
            "while regenerating target-profile answers."
        ),
    )
    personagym_pipeline.add_argument("--max-attempts", type=int, default=5)

    pilot = commands.add_parser("pilot", help="Run the small end-to-end acceptance pilot.")
    _add_run_arguments(pilot)
    _add_backend_arguments(pilot)
    pilot.add_argument(
        "--offline",
        action="store_true",
        help="Use deterministic fakes for CI; the default performs real API/GPU calls.",
    )
    pilot.set_defaults(dataset_version="corrected")
    return parser


def _configured(args: argparse.Namespace, allowed_roles: Iterable[str]) -> dict[str, Any]:
    config = load_config(args.config)
    return apply_role_overrides(
        config,
        allowed_roles=allowed_roles,
        backends=getattr(args, "backend", ()),
        models=getattr(args, "model", ()),
        devices=getattr(args, "device", ()),
    )


def _selected_entries(args: argparse.Namespace) -> list[Any]:
    entries = load_manifest(args.manifest)
    requested_ids = _requested_profile_ids(args)
    if requested_ids is not None:
        _validate_requested_ids(
            requested_ids,
            available_ids={entry.profile_id for entry in entries},
        )
    selected = select_entries(
        entries,
        familiarity=getattr(args, "familiarity", None),
        disposition=getattr(args, "disposition", None),
        coser_group_id=getattr(args, "coser_group_id", None),
        profile_ids=requested_ids,
    )
    limit = getattr(args, "limit", None)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        selected = selected[:limit]
    if not selected:
        raise ValueError("profile selection is empty")
    return selected


def _requested_profile_ids(args: argparse.Namespace) -> list[str] | None:
    """Resolve one unambiguous explicit or split-manifest profile selection."""

    explicit = getattr(args, "profile_ids", None)
    selection = getattr(args, "selection", None)
    if explicit and selection is not None:
        raise ValueError("--selection cannot be combined with --profile-id")
    if selection is None:
        return explicit
    if not selection.is_file():
        raise FileNotFoundError(f"profile selection file does not exist: {selection}")
    return load_selection_ids(selection)


def _validate_requested_ids(
    requested_ids: Sequence[str],
    *,
    available_ids: set[str],
) -> None:
    """Reject duplicate or unknown stable IDs instead of silently filtering them."""

    seen: set[str] = set()
    duplicates: list[str] = []
    for profile_id in requested_ids:
        if profile_id in seen and profile_id not in duplicates:
            duplicates.append(profile_id)
        seen.add(profile_id)
    if duplicates:
        raise ValueError(f"duplicate requested profile IDs: {duplicates}")
    unknown = [profile_id for profile_id in requested_ids if profile_id not in available_ids]
    if unknown:
        raise ValueError(f"unknown requested profile IDs: {unknown}")


def _validated_benchmark_profile_ids(args: argparse.Namespace) -> list[str] | None:
    """Resolve and validate IDs against a canonical or rewritten benchmark manifest."""

    requested_ids = _requested_profile_ids(args)
    if requested_ids is None:
        return None
    profiles = load_benchmark_profiles(args.manifest)
    _validate_requested_ids(requested_ids, available_ids=set(profiles))
    return requested_ids


def _preflight(args: argparse.Namespace) -> None:
    """Validate command semantics before creating artifacts or calling models."""

    if args.command == "profiles" and args.profile_command == "rewrite":
        _requested_profile_ids(args)
        allowed = {"embedding"} if args.axis == "familiarity" else {"rewrite"}
        config = _configured(args, allowed)
        _validate_role_devices(args, config, allowed)
        if args.batch_size < 1:
            raise ValueError("batch size must be positive")
        if not 1 <= args.max_attempts <= 5:
            raise ValueError("max attempts must be between 1 and 5")
        if args.limit is not None and args.limit < 1:
            raise ValueError("--limit must be positive")
        return

    if args.command == "pilot":
        config = _configured(args, COSER_ROLES | PERSONAGYM_ROLES)
        _validate_role_devices(args, config, COSER_ROLES | PERSONAGYM_ROLES)
        return

    if args.command not in {"benchmark", "pipeline"}:
        return
    action = None if args.command == "pipeline" else args.benchmark_action
    allowed_roles = _roles_for_args(args, action)
    config = _configured(args, allowed_roles)
    _validate_role_devices(args, config, allowed_roles)

    if args.benchmark == "coser":
        if action in {None, "prepare"}:
            reused = getattr(args, "reuse_scenarios_from", None)
            if reused is not None and not reused.is_file():
                raise FileNotFoundError(f"reused scenario file does not exist: {reused}")
            PrepareConfig(
                mode=args.dataset_version,
                seed=args.seed,
                group_limit=args.group_limit,
                scenarios_per_group=args.scenarios_per_group,
                max_attempts=args.max_attempts,
            )
        if action in {None, "run"}:
            actor_spec = role_config(config, "actor")
            facd_selection = FACDConfig.from_values(
                args.facd_components or ["none"],
                actor_backend=actor_spec.backend,
                alpha=args.facd_alpha,
            )
            if facd_selection.components.preset == "full":
                if args.facd_minimum_fields != MINIMUM_NON_PA_FIELDS:
                    raise ValueError(
                        "The 'full' FACD preset fixes --facd-minimum-fields at 6; "
                        "spell out filter padding contrast for a non-paper ablation."
                    )
                if args.facd_classifier_model != SiebertClassifier.DEFAULT_MODEL:
                    raise ValueError(
                        "The 'full' FACD preset fixes --facd-classifier-model at "
                        f"{SiebertClassifier.DEFAULT_MODEL!r}; spell out filter padding "
                        "contrast for a non-paper ablation."
                    )
            CoSERRunConfig(
                max_turns=args.max_turns,
                min_turns=args.min_turns,
                max_attempts=args.max_attempts,
            )
        if action in {None, "score"}:
            CoSERScoreConfig(max_attempts=args.max_attempts)
    else:
        if action in {None, "prepare"}:
            _validated_benchmark_profile_ids(args)
        if action in {None, "prepare"} and args.profile_limit is not None:
            if args.profile_limit < 1:
                raise ValueError("--profile-limit must be positive")
        if action in {None, "run"}:
            reused = getattr(args, "reuse_questions_from", None)
            if reused is not None and not reused.is_file():
                raise FileNotFoundError(f"reused question file does not exist: {reused}")
            PersonaGymRunConfig(
                questions_per_task=args.questions_per_rubric,
                settings_limit=args.settings_limit,
                limit=args.profile_limit,
                max_attempts=args.max_attempts,
            )
        if action in {None, "score"}:
            PersonaGymScoreConfig(max_attempts=args.max_attempts)


def _validate_role_devices(
    args: argparse.Namespace,
    config: Mapping[str, Any],
    roles: Iterable[str],
) -> None:
    """Reject invalid or meaningless device selectors before run creation."""

    assigned_devices = {
        parse_assignment(value, "--device")[0] for value in getattr(args, "device", ())
    }
    for role in roles:
        spec = role_config(config, role)
        if role in assigned_devices and spec.backend != "gpu":
            raise ValueError(f"--device for role {role!r} requires a GPU backend")
        if spec.backend == "gpu":
            parse_gpu_ids(spec.device)


def _handle_profiles(args: argparse.Namespace) -> int:
    if args.profile_command == "validate":
        errors = validate_dataset(args.manifest, args.group_mappings)
        if errors:
            for error in errors:
                print(f"ERROR: {error}", file=sys.stderr)
            return 1
        print(f"Validated {len(load_manifest(args.manifest))} canonical profiles.")
        return 0

    if args.profile_command == "split" and args.all_axis_cells:
        conflicting = any(
            value is not None
            for value in (
                args.profile_ids,
                args.familiarity,
                args.disposition,
                args.coser_group_id,
                args.limit,
            )
        )
        if conflicting:
            raise ValueError("--all-axis-cells cannot be combined with selection filters")
        cells = split_by_axes(load_manifest(args.manifest))
        for (familiarity, disposition), cell in cells.items():
            destination = args.output_root / familiarity / disposition
            materialize_split(
                cell,
                source_manifest_path=args.manifest,
                output_directory=destination,
                overwrite=args.overwrite,
            )
            print(f"Wrote {len(cell)} IDs to {destination}")
        return 0

    entries = _selected_entries(args)
    if args.profile_command == "split":
        label = (
            "_".join(
                value
                for value in (args.familiarity, args.disposition, args.coser_group_id)
                if value
            )
            or "all"
        )
        destination = args.output_root / label
        path = materialize_split(
            entries,
            source_manifest_path=args.manifest,
            output_directory=destination,
            overwrite=args.overwrite,
        )
        print(f"Wrote {len(entries)} IDs to {path}")
        return 0

    allowed = {"embedding"} if args.axis == "familiarity" else {"rewrite"}
    config = _configured(args, allowed)
    registry = BackendRegistry(config)
    catalog = load_manifest(args.manifest)
    entry_by_id = {entry.profile_id: entry for entry in catalog}
    profiles = {entry.profile_id: load_profile(entry, args.manifest) for entry in catalog}
    selected_ids = [entry.profile_id for entry in entries]
    output_dir = args.output_dir
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_dir = DEFAULT_OUTPUTS_ROOT / "profiles" / f"{args.axis}-{stamp}"
    outputs: dict[str, dict[str, Any]] = {}
    provenance: list[dict[str, Any]] = []
    try:
        if args.axis == "familiarity":
            spec = role_config(config, "embedding")
            outputs, matches = rewrite_familiarity_profiles(
                load_manifest(args.manifest),
                profiles,
                registry.embedding_backend(),
                source_profile_ids=selected_ids,
                batch_size=args.batch_size,
                max_attempts=args.max_attempts,
            )
            for match in matches:
                row = dataclasses.asdict(match)
                source_entry = entry_by_id[match.source_profile_id]
                rewritten_name = outputs[match.source_profile_id]["Personal Attributes"]["Name"]
                row.update(
                    {
                        "profile_id": match.source_profile_id,
                        "base_profile_id": match.source_profile_id,
                        "display_name": rewritten_name,
                        "axis": args.axis,
                        "target_condition": match.target_familiarity,
                        "conditions": {
                            "familiarity": match.target_familiarity,
                            "disposition": source_entry.disposition,
                            "structure": "structured",
                        },
                        "backend": spec.backend,
                        "model": spec.model,
                    }
                )
                provenance.append(row)
        else:
            spec = role_config(config, "rewrite")
            backend = registry.chat_backend("rewrite")
            for profile_id in selected_ids:
                profile = profiles[profile_id]
                source_entry = entry_by_id[profile_id]
                if args.axis == "structure":
                    rewritten = rewrite_structure_profile(
                        profile, backend, max_attempts=args.max_attempts
                    )
                    target = "unstructured"
                else:
                    source = entry_by_id[profile_id].disposition
                    target = "immoral" if source == "moral" else "moral"
                    rewritten = rewrite_disposition_profile(
                        profile, target, backend, max_attempts=args.max_attempts
                    )
                outputs[profile_id] = rewritten
                provenance.append(
                    {
                        "source_profile_id": profile_id,
                        "profile_id": profile_id,
                        "base_profile_id": profile_id,
                        "display_name": source_entry.display_name,
                        "axis": args.axis,
                        "target_condition": target,
                        "conditions": {
                            "familiarity": source_entry.familiarity,
                            "disposition": (
                                target if args.axis == "disposition" else source_entry.disposition
                            ),
                            "structure": (target if args.axis == "structure" else "structured"),
                        },
                        "backend": spec.backend,
                        "model": spec.model,
                    }
                )
        manifest = write_rewrite_outputs(
            outputs,
            provenance,
            output_directory=output_dir,
            profile_kind=args.axis,
            overwrite=args.overwrite,
        )
    except (BackendError, ValueError) as error:
        append_jsonl(
            output_dir / "errors.jsonl",
            {
                "schema_version": 1,
                "artifact": "profile-rewrite",
                "status": "error",
                "axis": args.axis,
                "error_type": type(error).__name__,
                "message": safe_error_message(error),
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        raise
    finally:
        registry.release()
    print(f"Wrote {len(outputs)} {args.axis} rewrites to {manifest}")
    return 0


def _benchmark_roles(name: str, action: str | None = None) -> frozenset[str]:
    """Return the exact model roles a benchmark stage may override."""

    if action is None:
        return COSER_ROLES if name == "coser" else PERSONAGYM_ROLES
    stage_roles = {
        ("coser", "prepare"): frozenset({"scenario"}),
        ("coser", "run"): frozenset({"actor", "nsp", "environment"}),
        ("coser", "score"): frozenset({"coser_judge"}),
        ("personagym", "prepare"): frozenset(),
        ("personagym", "run"): frozenset({"actor", "personagym_setting", "personagym_question"}),
        ("personagym", "score"): frozenset(
            {
                "personagym_example",
                "personagym_evaluator_1",
                "personagym_evaluator_2",
            }
        ),
    }
    return stage_roles[(name, action)]


def _roles_for_args(args: argparse.Namespace, action: str | None) -> frozenset[str]:
    """Adjust role scope when stimulus generation is intentionally skipped."""

    roles = set(_benchmark_roles(args.benchmark, action))
    if (
        args.benchmark == "coser"
        and action in {None, "prepare"}
        and getattr(args, "reuse_scenarios_from", None) is not None
    ):
        roles.discard("scenario")
    if (
        args.benchmark == "personagym"
        and action in {None, "run"}
        and getattr(args, "reuse_questions_from", None) is not None
    ):
        roles.discard("personagym_setting")
        roles.discard("personagym_question")
    return frozenset(roles)


def _mapping_for(args: argparse.Namespace) -> Path:
    if args.group_mapping:
        return args.group_mapping
    return (
        DEFAULT_GROUP_MAPPINGS_PATH
        if args.dataset_version == "corrected"
        else DEFAULT_LEGACY_GROUP_MAPPINGS_PATH
    )


def _run_context(args: argparse.Namespace, config: Mapping[str, Any]) -> RunPaths:
    manifest_config = copy.deepcopy(dict(config))
    if args.benchmark == "coser":
        facd_config = manifest_config.setdefault("facd", {})
        facd_config["components"] = list(getattr(args, "facd_components", None) or ["none"])
        facd_config["alpha"] = getattr(args, "facd_alpha", 1.0)
        facd_config["classifier_model"] = getattr(
            args,
            "facd_classifier_model",
            "siebert/sentiment-roberta-large-english",
        )
        facd_config["minimum_non_pa_fields"] = getattr(args, "facd_minimum_fields", 6)
        facd_config["paper_checkpoint_substitution"] = True
    else:
        manifest_config["facd"] = {"supported": False}
    paths = make_run_paths(args.outputs_root, args.benchmark, manifest_config, args.run_id)
    extra = {
        "rpa_version": "0.1.0",
        "data_version": (args.dataset_version if args.benchmark == "coser" else "dynamic-211-v1"),
    }
    pilot_scope = getattr(args, "pilot_scope", None)
    if pilot_scope is not None:
        extra["pilot_scope"] = pilot_scope
    if args.benchmark == "coser":
        extra["facd_version"] = "paper-2026-v1"
        mapping = _mapping_for(args)
        extra["group_mapping"] = portable_path(mapping)
        extra["group_mapping_sha256"] = file_sha256(mapping)
    stage = getattr(args, "benchmark_action", "pipeline")
    stage_roles = _roles_for_args(args, None if stage == "pipeline" else stage)
    stage_config: dict[str, Any] = {}
    if args.benchmark == "coser" and stage in {"run", "pipeline"}:
        stage_config["facd"] = manifest_config["facd"]
    if args.benchmark == "personagym" and stage in {"run", "pipeline"}:
        reused = getattr(args, "reuse_questions_from", None)
        if reused is not None:
            stage_config["question_reuse"] = {
                "source": portable_path(reused),
                "source_sha256": file_sha256(reused),
            }
    if (
        stage == "pipeline"
        or args.benchmark == "coser"
        or (args.benchmark == "personagym" and stage in {"run", "score"})
    ):
        stage_config["max_attempts"] = getattr(args, "max_attempts", 5)
    ensure_staged_run_manifest(
        paths,
        benchmark=args.benchmark,
        config=manifest_config,
        profile_manifest=args.manifest,
        seed=args.seed,
        stage=stage,
        role_names=stage_roles,
        stage_config=stage_config,
        extra=extra,
    )
    return paths


def _refresh_error_stream(paths: RunPaths) -> None:
    # Fatal provider/configuration events are not attached to a sample artifact.
    # Preserve those append-only records when refreshing normalized sample errors.
    rows: list[Mapping[str, Any]] = [
        record for record in read_jsonl(paths.errors) if record.get("artifact") == "runtime"
    ]
    for artifact_name, artifact in (
        ("prepared", paths.prepared),
        ("responses", paths.responses),
        ("scores", paths.scores),
    ):
        for record in read_jsonl(artifact):
            errors = record.get("errors")
            if isinstance(errors, list):
                for error in errors:
                    if isinstance(error, Mapping):
                        rows.append(
                            {
                                "artifact": artifact_name,
                                "sample_id": record.get("sample_id"),
                                **dict(error),
                            }
                        )
            if record.get("status") == "error" and not errors:
                rows.append(
                    {
                        "artifact": artifact_name,
                        "sample_id": record.get("sample_id"),
                        "stage": artifact_name,
                        "error_type": "UnspecifiedStageError",
                        "message": "stage returned an error record",
                    }
                )
    atomic_write_jsonl(paths.errors, rows)


def _record_runtime_error(paths: RunPaths, stage: str, error: BaseException) -> None:
    """Persist one sanitized fatal stage failure before aborting the run."""

    append_jsonl(
        paths.errors,
        {
            "schema_version": 1,
            "artifact": "runtime",
            "status": "error",
            "stage": stage,
            "error_type": type(error).__name__,
            "message": safe_error_message(error),
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def _facd_actor_options(
    args: argparse.Namespace,
    config: Mapping[str, Any],
    prepared_path: Path,
) -> Mapping[str, Any]:
    actor_spec = role_config(config, "actor")
    component_values = args.facd_components or ["none"]
    selection = FACDConfig.from_values(
        component_values,
        actor_backend=actor_spec.backend,
        alpha=args.facd_alpha,
    )
    options: dict[str, Any] = {
        "components": list(component_values),
        "alpha": args.facd_alpha,
        "classifier_model": args.facd_classifier_model,
        "minimum_non_pa_fields": args.facd_minimum_fields,
    }
    if not selection.components.selected:
        return options

    if args.facd_minimum_fields < 1:
        raise ValueError("--facd-minimum-fields must be positive")
    classifier_device: int | str = -1
    try:
        import torch

        if torch.cuda.is_available():
            classifier_device = parse_gpu_ids(actor_spec.device)[0]
    except ImportError:
        pass
    classifier = SiebertClassifier(
        model_name=args.facd_classifier_model,
        device=classifier_device,
    )
    source_profiles: dict[str, Mapping[str, Any]] = {}
    for sample in iter_jsonl(prepared_path):
        for actor in sample.get("actors", []):
            if isinstance(actor, Mapping) and isinstance(actor.get("profile"), Mapping):
                source_profiles[str(actor["profile_id"])] = actor["profile"]
    if not source_profiles:
        raise ValueError("prepared CoSER data contains no actor profiles")
    transformed = {
        profile_id: build_facd_profile(
            profile,
            classifier=classifier,
            components=selection.components,
            minimum_non_pa_fields=args.facd_minimum_fields,
        )
        for profile_id, profile in source_profiles.items()
    }
    options["negative_profiles"] = transformed
    del classifier
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    return options


def _prepare_stage_options(args: argparse.Namespace, config: Mapping[str, Any]) -> dict[str, Any]:
    """Return every behavior-affecting option for benchmark preparation."""

    if args.benchmark == "coser":
        mapping = _mapping_for(args)
        reused = getattr(args, "reuse_scenarios_from", None)
        return {
            "dataset_version": args.dataset_version,
            "group_mapping": portable_path(mapping),
            "group_limit": args.group_limit,
            "scenarios_per_group": args.scenarios_per_group,
            "temperature": config["coser"]["scenario_temperature"],
            "max_tokens": int(config["coser"].get("scenario_max_tokens", 4096)),
            "max_attempts": args.max_attempts,
            "reuse_scenarios_from": portable_path(reused) if reused else None,
            "reuse_scenarios_sha256": file_sha256(reused) if reused else None,
        }
    profile_ids = _validated_benchmark_profile_ids(args)
    selection = getattr(args, "selection", None)
    return {
        "profile_ids": profile_ids,
        "profile_limit": args.profile_limit,
        "selection": portable_path(selection) if selection else None,
        "selection_sha256": file_sha256(selection) if selection else None,
    }


def _run_stage_options(args: argparse.Namespace) -> dict[str, Any]:
    """Return every behavior-affecting option for benchmark generation."""

    if args.benchmark == "coser":
        return {
            "max_turns": args.max_turns,
            "min_turns": args.min_turns,
            "include_thoughts": args.include_thoughts,
            "trajectory_artifact": "responses.jsonl",
            "readable_trajectory_directory": "trajectories/",
            "trajectory_schema": "coser.gca.trajectory.v2",
            "persistent_agent_histories": True,
            "facd_components": list(args.facd_components or ["none"]),
            "facd_alpha": args.facd_alpha,
            "facd_minimum_fields": args.facd_minimum_fields,
            "facd_classifier": {
                "model": args.facd_classifier_model,
                "paper_checkpoint_substitution": True,
            },
            "max_attempts": args.max_attempts,
            "shared_context_invariant": True,
        }
    reused_questions = getattr(args, "reuse_questions_from", None)
    return {
        "questions_per_rubric": args.questions_per_rubric,
        "settings_limit": args.settings_limit,
        "profile_limit": args.profile_limit,
        "reuse_questions_from": (portable_path(reused_questions) if reused_questions else None),
        "reuse_questions_sha256": (file_sha256(reused_questions) if reused_questions else None),
        "facd": "unsupported",
        "max_attempts": args.max_attempts,
    }


def _prepare_stage(
    args: argparse.Namespace,
    config: Mapping[str, Any],
    paths: RunPaths,
    registry: BackendRegistry,
) -> Any:
    if args.benchmark == "coser":
        mapping = _mapping_for(args)
        reused = getattr(args, "reuse_scenarios_from", None)
        record_run_stage(paths, "prepare", _prepare_stage_options(args, config))
        if reused is not None:
            return rebind_prepared_coser(
                reused,
                args.manifest,
                paths.prepared,
                expected_mode=args.dataset_version,
                group_mapping=mapping,
                group_limit=args.group_limit,
                scenarios_per_group=args.scenarios_per_group,
            )
        spec = role_config(config, "scenario")
        return prepare_coser(
            args.manifest,
            mapping,
            paths.prepared,
            registry.callable("scenario", default_max_tokens=1_024),
            config=PrepareConfig(
                mode=args.dataset_version,
                seed=args.seed,
                expected_groups=68,
                group_limit=args.group_limit,
                scenarios_per_group=args.scenarios_per_group,
                model=spec.model,
                backend=spec.backend,
                temperature=float(config["coser"]["scenario_temperature"]),
                max_tokens=int(config["coser"].get("scenario_max_tokens", 4096)),
                max_attempts=args.max_attempts,
            ),
        )

    profile_ids = _validated_benchmark_profile_ids(args)
    record_run_stage(paths, "prepare", _prepare_stage_options(args, config))
    return prepare_personagym(
        args.manifest,
        paths.prepared,
        profile_ids=profile_ids,
        limit=args.profile_limit,
    )


def _validate_prepared_run_boundary(args: argparse.Namespace, paths: RunPaths) -> None:
    """Reject prepared/manifest divergence before constructing run backends."""

    if not paths.prepared.exists():
        raise FileNotFoundError(
            f"prepared input is missing: {paths.prepared}; run benchmark prepare first"
        )
    validate_run_artifact(paths, "prepared", paths.prepared)
    if args.benchmark == "coser":
        validate_coser_prepared(
            paths.prepared,
            profile_manifest=args.manifest,
            group_mapping=_mapping_for(args),
            dataset_version=args.dataset_version,
        )
        return
    validate_personagym_prepared(paths.prepared, args.manifest)


def _validate_response_score_boundary(paths: RunPaths) -> None:
    """Require responses produced and byte-bound by this run before scoring."""

    if not paths.responses.exists():
        raise FileNotFoundError(
            f"response input is missing: {paths.responses}; run benchmark run first"
        )
    validate_run_artifact(paths, "responses", paths.responses)


def _existing_run_paths(args: argparse.Namespace) -> RunPaths | None:
    """Resolve an explicit resume directory without creating or mutating it."""

    run_id = getattr(args, "run_id", None)
    if run_id is None:
        return None
    if not run_id or any(part in run_id for part in ("/", "\\", "..")):
        raise ValueError(f"unsafe run ID: {run_id!r}")
    return RunPaths(Path(args.outputs_root) / args.benchmark / run_id)


def _preflight_existing_run_artifacts(
    args: argparse.Namespace,
    *,
    pipeline: bool,
) -> None:
    """Validate bound resume artifacts before run-manifest stage mutation."""

    paths = _existing_run_paths(args)
    if paths is None or not paths.manifest.exists():
        return
    action = None if pipeline else args.benchmark_action
    if action == "prepare":
        validate_run_artifact(paths, "prepared", paths.prepared, required=False)
        return
    if action == "run":
        _validate_prepared_run_boundary(args, paths)
        validate_run_artifact(paths, "responses", paths.responses, required=False)
        return
    if action == "score":
        _validate_response_score_boundary(paths)
        validate_run_artifact(paths, "scores", paths.scores, required=False)
        return

    prepared_bound = validate_run_artifact(paths, "prepared", paths.prepared, required=False)
    responses_bound = validate_run_artifact(paths, "responses", paths.responses, required=False)
    scores_bound = validate_run_artifact(paths, "scores", paths.scores, required=False)
    if responses_bound and not prepared_bound:
        raise ValueError("run manifest binds responses without a completed prepared artifact")
    if scores_bound and not responses_bound:
        raise ValueError("run manifest binds scores without a completed responses artifact")
    if prepared_bound:
        _validate_prepared_run_boundary(args, paths)


def _preflight_existing_run_stage_options(
    args: argparse.Namespace,
    stage_options: Mapping[str, Mapping[str, Any]],
) -> None:
    """Reject resume-option collisions before mutating the run manifest."""

    paths = _existing_run_paths(args)
    if paths is None or not paths.manifest.exists():
        return
    for stage, options in stage_options.items():
        validate_run_stage_options(paths, stage, options)


def _run_stage(
    args: argparse.Namespace,
    config: Mapping[str, Any],
    paths: RunPaths,
    registry: BackendRegistry,
) -> Any:
    _validate_prepared_run_boundary(args, paths)
    validate_run_artifact(paths, "responses", paths.responses, required=False)
    actor_spec = role_config(config, "actor")
    if args.benchmark == "coser":
        record_run_stage(paths, "run", _run_stage_options(args))
        facd_options = _facd_actor_options(args, config, paths.prepared)
        nsp_spec = role_config(config, "nsp")
        environment_spec = role_config(config, "environment")
        actor = as_facd_actor_callable(registry.chat_backend("actor"))
        return run_coser(
            paths.prepared,
            paths.responses,
            actor=actor,
            nsp=registry.callable("nsp", default_max_tokens=256),
            environment=registry.callable("environment", default_max_tokens=256),
            config=CoSERRunConfig(
                actor_model=actor_spec.model,
                nsp_model=nsp_spec.model,
                environment_model=environment_spec.model,
                actor_backend=actor_spec.backend,
                nsp_backend=nsp_spec.backend,
                environment_backend=environment_spec.backend,
                max_turns=args.max_turns,
                min_turns=args.min_turns,
                max_attempts=args.max_attempts,
                include_thoughts=args.include_thoughts,
            ),
            actor_options=facd_options,
            profile_manifest=args.manifest,
            group_mapping=_mapping_for(args),
            dataset_version=args.dataset_version,
        )

    reused_questions = getattr(args, "reuse_questions_from", None)
    record_run_stage(paths, "run", _run_stage_options(args))
    run_config = PersonaGymRunConfig(
        actor_model=actor_spec.model,
        actor_backend=actor_spec.backend,
        questions_per_task=args.questions_per_rubric,
        settings_limit=args.settings_limit,
        limit=args.profile_limit,
        max_attempts=args.max_attempts,
    )
    if reused_questions is not None:
        return reuse_personagym_questions(
            reused_questions,
            paths.prepared,
            paths.responses,
            actor=registry.callable("actor"),
            config=run_config,
            canonical_manifest=args.manifest,
        )

    setting = role_config(config, "personagym_setting")
    question = role_config(config, "personagym_question")
    return run_personagym(
        paths.prepared,
        paths.responses,
        setting_selector=registry.callable("personagym_setting", default_max_tokens=1_024),
        question_generator=registry.callable("personagym_question", default_max_tokens=1_024),
        actor=registry.callable("actor"),
        config=dataclasses.replace(
            run_config,
            settings_model=setting.model,
            question_model=question.model,
            settings_backend=setting.backend,
            question_backend=question.backend,
        ),
        canonical_manifest=args.manifest,
    )


def _score_stage(
    args: argparse.Namespace,
    config: Mapping[str, Any],
    paths: RunPaths,
    registry: BackendRegistry,
) -> Any:
    _validate_response_score_boundary(paths)
    validate_run_artifact(paths, "scores", paths.scores, required=False)
    record_run_stage(
        paths,
        "score",
        {
            "max_attempts": args.max_attempts,
            "responses_sha256": file_sha256(paths.responses),
        },
    )
    if args.benchmark == "coser":
        judge = role_config(config, "coser_judge")
        return score_coser(
            paths.responses,
            paths.scores,
            judge=registry.callable("coser_judge", default_max_tokens=1_024),
            config=CoSERScoreConfig(
                judge_model=judge.model,
                judge_backend=judge.backend,
                max_attempts=args.max_attempts,
            ),
        )

    example = role_config(config, "personagym_example")
    evaluator1 = role_config(config, "personagym_evaluator_1")
    evaluator2 = role_config(config, "personagym_evaluator_2")
    return score_personagym(
        paths.responses,
        paths.scores,
        exemplar_generator=registry.callable("personagym_example", default_max_tokens=1_024),
        evaluator1=registry.callable("personagym_evaluator_1", default_max_tokens=1_024),
        evaluator2=registry.callable("personagym_evaluator_2", default_max_tokens=1_024),
        config=PersonaGymScoreConfig(
            exemplar_model=example.model,
            exemplar_backend=example.backend,
            evaluator1_model=evaluator1.model,
            evaluator1_backend=evaluator1.backend,
            evaluator2_model=evaluator2.model,
            evaluator2_backend=evaluator2.backend,
            max_attempts=args.max_attempts,
        ),
    )


def _print_summary(stage: str, summary: Any, paths: RunPaths) -> None:
    payload = dataclasses.asdict(summary) if dataclasses.is_dataclass(summary) else summary
    print(
        json.dumps(
            {"stage": stage, "run_dir": str(paths.root), "summary": payload},
            ensure_ascii=False,
        )
    )


def _failed_count(summary: Any) -> int:
    """Return a validated stage failure count from a dataclass or mapping."""

    raw = (
        summary.get("failed", 0) if isinstance(summary, Mapping) else getattr(summary, "failed", 0)
    )
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError("benchmark stage summary has an invalid failed count")
    return raw


def _analyze_pipeline(paths: RunPaths) -> int:
    records = load_score_jsonl([paths.scores])
    results = []
    for axis in ("familiarity", "disposition", "structure", "facd"):
        results.extend(analyze_axis(records, axis))
    write_analysis(results, paths.root)
    return len(results)


def _handle_benchmark(args: argparse.Namespace, *, pipeline: bool = False) -> int:
    action = None if pipeline else args.benchmark_action
    roles = _roles_for_args(args, action)
    config = _configured(args, roles)
    stage_options: dict[str, Mapping[str, Any]] = {}
    if pipeline or action == "prepare":
        stage_options["prepare"] = _prepare_stage_options(args, config)
    if pipeline or action == "run":
        stage_options["run"] = _run_stage_options(args)
    _preflight_existing_run_artifacts(args, pipeline=pipeline)
    _preflight_existing_run_stage_options(args, stage_options)
    paths = _run_context(args, config)
    actions = ("prepare", "run", "score") if pipeline else (args.benchmark_action,)
    if pipeline:
        # Freeze downstream controls before any preparation call.  A resumed
        # pipeline with changed run settings must fail before spending money on
        # a missing scenario or mutating a partial prepared artifact.
        record_run_stage(paths, "prepare", stage_options["prepare"])
        record_run_stage(paths, "run", stage_options["run"])
    for action in actions:
        # A pipeline may only validate after preparation.  Constructing one
        # registry per stage ensures that this boundary still runs before any
        # actor/helper backend for the run stage is instantiated.
        if action == "run":
            _validate_prepared_run_boundary(args, paths)
            validate_run_artifact(paths, "responses", paths.responses, required=False)
        elif action == "score":
            _validate_response_score_boundary(paths)
            validate_run_artifact(paths, "scores", paths.scores, required=False)
        elif action == "prepare":
            validate_run_artifact(paths, "prepared", paths.prepared, required=False)
        registry = BackendRegistry(config)
        try:
            try:
                if action == "prepare":
                    summary = _prepare_stage(args, config, paths, registry)
                elif action == "run":
                    summary = _run_stage(args, config, paths, registry)
                else:
                    summary = _score_stage(args, config, paths, registry)
            except BackendError as error:
                _record_runtime_error(paths, action, error)
                raise
            _refresh_error_stream(paths)
            _print_summary(action, summary, paths)
            failures = _failed_count(summary)
            if failures:
                raise ValueError(
                    f"{action} stage produced {failures} failed sample(s); "
                    "resume the same run after correcting the cause"
                )
            artifact = {
                "prepare": paths.prepared,
                "run": paths.responses,
                "score": paths.scores,
            }[action]
            record_run_artifact(paths, artifact.stem, artifact)
        finally:
            registry.release()
    if pipeline:
        count = _analyze_pipeline(paths)
        print(f"Wrote {count} axis-statistic rows to {paths.root}")
    return 0


def _handle_eval(args: argparse.Namespace) -> int:
    records = load_score_jsonl(args.scores)
    results = analyze_axis(records, args.axis)
    if not results:
        raise ValueError(f"no comparable records found for axis {args.axis!r}")
    write_analysis(results, args.output_dir)
    for result in results:
        print(
            f"{result.metric}: {result.condition_a}={result.mean_a:.4f}, "
            f"{result.condition_b}={result.mean_b:.4f}, delta={result.delta:+.4f}, "
            f"p={result.p_value:.6g} {result.significance}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, execute one command, and return a process exit code."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        _preflight(args)
        if args.command == "profiles":
            return _handle_profiles(args)
        if args.command == "benchmark":
            return _handle_benchmark(args)
        if args.command == "eval":
            return _handle_eval(args)
        if args.command == "pipeline":
            return _handle_benchmark(args, pipeline=True)
        if args.command == "pilot":
            from .pilot import run_pilot

            return run_pilot(args)
        parser.error(f"unknown command: {args.command}")
    except (
        BackendError,
        FACDError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
