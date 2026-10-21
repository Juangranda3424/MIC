"""Adapter: the git commit of the code that ran the export (None when unavailable)."""

from __future__ import annotations

import subprocess
from pathlib import Path


def git_commit(cwd: Path) -> str | None:
    """Return ``git rev-parse HEAD`` in ``cwd``, or None without git or outside a repository."""
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
                                text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else None
