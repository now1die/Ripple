"""Analyze a repository's current commit and store it in the graph."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from knowledge_graph.model import GraphSnapshot
from knowledge_graph.normalization import build_snapshot
from ingestion.pipeline import analyze_repository

if TYPE_CHECKING:
    from knowledge_graph.graph_store import GraphStore
    from knowledge_graph.versioning import StoredCommit


class IngestError(Exception):
    """Raised when a repository is not in a state that can be ingested."""


def _git(path: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ("git", "-C", str(path), *arguments),
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
        )
    except OSError as error:
        raise IngestError(f"Could not run git: {error}") from error


def _git_output(path: Path, *arguments: str) -> str:
    result = _git(path, *arguments)
    if result.returncode != 0:
        raise IngestError(f"git {arguments[0]} failed: {result.stderr.strip()}")
    return result.stdout.removesuffix("\n")


def snapshot_repository(
    repository_path: str | Path, repository: str | None = None
) -> GraphSnapshot:
    """Build the graph snapshot of a repository's current commit.

    ``repository`` identifies the project in the graph and defaults to the
    name of its root directory.
    """
    root = Path(_git_output(Path(repository_path), "rev-parse", "--show-toplevel"))
    # The loader may read working-tree files, and uncommitted edits would then
    # be recorded as facts about a commit that does not contain them.
    if _git_output(root, "status", "--porcelain", "--untracked-files=no"):
        raise IngestError(
            f"{root} has uncommitted changes to tracked files; "
            "commit or stash them first."
        )
    return build_snapshot(analyze_repository(root), repository or root.name)


def store_snapshot(
    snapshot: GraphSnapshot, repository_path: str | Path, store: GraphStore
) -> StoredCommit:
    """Store a snapshot, requiring commits to arrive in history order."""
    store.create_constraints()
    latest = store.latest_commit(snapshot.repository)
    if latest is not None and latest.commit_hash != snapshot.commit_hash:
        ancestry = _git(
            Path(repository_path),
            "merge-base",
            "--is-ancestor",
            latest.commit_hash,
            snapshot.commit_hash,
        )
        if ancestry.returncode != 0:
            raise IngestError(
                f"Commit {snapshot.commit_hash} does not descend from "
                f"{latest.commit_hash}, the latest stored commit of "
                f"{snapshot.repository!r}. Use a different repository name if "
                "this is another project or branch."
            )
    return store.write(snapshot, expected_latest=latest)
