"""Load tracked file contents from a Git working tree."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


class RepositoryLoadError(Exception):
    """Raised when a repository cannot be loaded."""


class GitCommandError(RepositoryLoadError):
    """Raised when a Git command fails."""

    def __init__(self, command: Sequence[str], details: str) -> None:
        self.command = tuple(command)
        self.details = details
        super().__init__(f"Git command {' '.join(command)!r} failed: {details}")


class UnreadableFileError(RepositoryLoadError):
    """Raised when a tracked file cannot be read."""

    def __init__(self, path: str, details: str) -> None:
        self.path = path
        self.details = details
        super().__init__(f"Could not read tracked file {path!r}: {details}")


@dataclass(frozen=True)
class RepositorySnapshot:
    """A repository's current commit and tracked working-tree file contents."""

    commit_hash: str
    files: dict[str, bytes]


def _run_git(repository_path: Path, *arguments: str) -> bytes:
    command = ("git", "-C", str(repository_path), *arguments)
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as error:
        details = error.stderr.decode(errors="replace").strip()
        if not details:
            details = f"exited with status {error.returncode}"
        raise GitCommandError(command, details) from error
    except OSError as error:
        raise GitCommandError(command, str(error)) from error
    return result.stdout


def load_repository(repository_path: str | Path) -> RepositorySnapshot:
    """Load every tracked file from a valid Git working tree.

    File contents are returned as bytes so the loader does not make assumptions
    about a file's language or text encoding.
    """
    root = Path(repository_path)
    if not root.exists():
        raise RepositoryLoadError(f"Repository path does not exist: {root}")
    if not root.is_dir():
        raise RepositoryLoadError(f"Repository path is not a directory: {root}")

    is_working_tree = _run_git(root, "rev-parse", "--is-inside-work-tree")
    if is_working_tree.strip() != b"true":
        raise RepositoryLoadError(f"Path is not a Git working tree: {root}")

    commit_hash = _run_git(root, "rev-parse", "HEAD").decode("ascii").strip()
    tracked_paths = _run_git(root, "ls-files", "-z").split(b"\0")

    files: dict[str, bytes] = {}
    for raw_path in tracked_paths:
        if not raw_path:
            continue
        relative_path = os.fsdecode(raw_path)
        file_path = root.joinpath(*relative_path.split("/"))
        try:
            files[relative_path] = file_path.read_bytes()
        except OSError as error:
            raise UnreadableFileError(relative_path, str(error)) from error

    return RepositorySnapshot(commit_hash=commit_hash, files=files)
