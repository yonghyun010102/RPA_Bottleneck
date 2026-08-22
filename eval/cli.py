"""Command-line adapter for axis statistics."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .statistics import AXIS_SPECS, analyze_axis, load_score_jsonl, write_analysis


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register evaluation arguments on an existing parser."""

    parser.add_argument("--axis", choices=sorted(AXIS_SPECS), required=True)
    parser.add_argument(
        "--scores",
        type=Path,
        nargs="+",
        required=True,
        help="One or more normalized score JSONL files.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)


def run(args: argparse.Namespace) -> int:
    """Execute an axis analysis from parsed arguments."""

    records = load_score_jsonl(args.scores)
    results = analyze_axis(records, args.axis)
    if not results:
        raise ValueError(f"no comparable records found for axis {args.axis!r}")
    write_analysis(results, args.output_dir)
    for result in results:
        print(
            f"{result.benchmark}/{result.actor_model}/{result.metric}: "
            f"{result.condition_a}={result.mean_a:.4f}, "
            f"{result.condition_b}={result.mean_b:.4f}, delta={result.delta:+.4f}, "
            f"p={result.p_value:.6g} {result.significance}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone ``python -m eval.cli`` entry point."""

    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
