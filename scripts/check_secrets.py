#!/usr/bin/env python3
"""Scan public repository files for credential-like literals.

Only paths and rule names are reported; matched text is never printed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rpa.security import scan


def main() -> int:
    """Run the scanner and return nonzero when a finding is present."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path.cwd())
    args = parser.parse_args()
    findings = scan(args.root.resolve())
    for finding in findings:
        print(f"{finding.path}:{finding.line_number}: {finding.rule}")
    if findings:
        print(f"Found {len(findings)} potential credential literal(s).")
        return 1
    print("No credential literals found in public repository files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
