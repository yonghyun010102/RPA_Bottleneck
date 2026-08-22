"""Credential-literal scanning shared by pilots and repository tooling."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

EXCLUDED_DIRECTORIES = {
    ".git",
    ".cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "outputs",
}
EXCLUDED_SUFFIXES = {
    ".bin",
    ".ckpt",
    ".gif",
    ".jpeg",
    ".jpg",
    ".pdf",
    ".pickle",
    ".pkl",
    ".png",
    ".pt",
    ".pyc",
    ".safetensors",
}
RULES = {
    "openrouter-key": re.compile(r"sk-or-v1-[A-Za-z0-9_-]{20,}"),
    "private-key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "assigned-secret": re.compile(
        r"(?i)(?:api[_-]?key|access[_-]?token|client[_-]?secret)\s*[:=]\s*"
        r"[\"'][^\"'<>\s]{16,}[\"']"
    ),
}


@dataclass(frozen=True)
class Finding:
    """A redacted secret-scan finding; matched values are never retained."""

    path: Path
    line_number: int
    rule: str


def iter_public_files(root: Path) -> Iterable[Path]:
    """Yield likely public text files while pruning private/generated paths."""

    for directory, names, files in os.walk(root):
        names[:] = [name for name in names if name not in EXCLUDED_DIRECTORIES]
        base = Path(directory)
        for filename in files:
            path = base / filename
            if path.suffix.lower() not in EXCLUDED_SUFFIXES:
                yield path


def scan(root: Path) -> list[Finding]:
    """Return credential-like findings without retaining matched text."""

    findings: list[Finding] = []
    for path in iter_public_files(root):
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    for rule, pattern in RULES.items():
                        if pattern.search(line):
                            findings.append(Finding(path.relative_to(root), line_number, rule))
        except (OSError, UnicodeDecodeError):
            continue
    return findings
