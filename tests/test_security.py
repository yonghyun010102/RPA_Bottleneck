from __future__ import annotations

from pathlib import Path

from scripts.check_secrets import scan


def test_public_worktree_contains_no_literal_credentials() -> None:
    root = Path(__file__).resolve().parents[1]
    assert scan(root) == []
