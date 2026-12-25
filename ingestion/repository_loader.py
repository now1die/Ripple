"""Load repository snapshots from committed Git trees."""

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

    def __init__(
        self,
        command: Sequence[str],
        details: str,
        returncode: int | None = None,
    ) -> None:
        self.command = tuple(command)
        self.details = details
        self.returncode = returncode
        super().__init__(f"Git command {' '.join(command)!r} failed: {details}")


class NoCommitError(RepositoryLoadError):
    """Raised when HEAD does not identify a committed tree."""

    def __init__(self, path: str, details: str) -> None:
        self.path = path
        self.details = details
        super().__init__(f"Repository at {path!r} has no commit at HEAD: {details}")


class UnsupportedSubmoduleError(RepositoryLoadError):
    """Raised when a committed tree contains a submodule gitlink."""

    def __init__(
        self,
        path: str,
        commit_hash: str,
        object_id: str,
        snapshot_id: str | None = None,
    ) -> None:
        self.path = path
        self.commit_hash = commit_hash
        self.object_id = object_id
        self.snapshot_id = snapshot_id or f"commit:{commit_hash}"
        super().__init__(
            f"Submodule at {path!r} in snapshot {self.snapshot_id} is unsupported "
            f"(gitlink {object_id})."
        )


class UnsupportedSymbolicLinkError(RepositoryLoadError):
    """Raised when a committed tree contains a symbolic link."""

    def __init__(
        self,
        path: str,
        commit_hash: str,
        object_id: str,
        snapshot_id: str | None = None,
    ) -> None:
        self.path = path
        self.commit_hash = commit_hash
        self.object_id = object_id
        self.snapshot_id = snapshot_id or f"commit:{commit_hash}"
        super().__init__(
            f"Symbolic link at {path!r} in snapshot {self.snapshot_id} is unsupported "
            f"(blob {object_id})."
        )


class UnreadableFileError(RepositoryLoadError):
    """Raised when a tracked file cannot be read."""

    def __init__(self, path: str, details: str) -> None:
        self.path = path
        self.details = details
        super().__init__(f"Could not read tracked file {path!r}: {details}")


@dataclass(frozen=True)
class RepositorySnapshot:
    """A committed repository tree and its tracked file contents."""

    commit_hash: str
    files: dict[str, bytes]
    snapshot_id: str | None = None


def _run_git(
    repository_path: Path,
    *arguments: str,
    input_data: bytes | None = None,
) -> bytes:
    command = ("git", "-C", str(repository_path), *arguments)
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            input=input_data,
        )
    except subprocess.CalledProcessError as error:
        details = error.stderr.decode(errors="replace").strip()
        if not details:
            details = f"exited with status {error.returncode}"
        raise GitCommandError(command, details, error.returncode) from error
    except OSError as error:
        raise GitCommandError(command, str(error)) from error
    return result.stdout


def _tree_blob_entries(
    tree_output: bytes,
    commit_hash: str,
    snapshot_id: str | None = None,
) -> list[tuple[str, bytes]]:
    snapshot_reference = snapshot_id or f"commit:{commit_hash}"
    entries: list[tuple[str, bytes]] = []
    for record in tree_output.split(b"\0"):
        if not record:
            continue
        metadata, separator, raw_path = record.partition(b"\t")
        fields = metadata.split()
        if not separator or len(fields) != 3:
            raise RepositoryLoadError(
                f"Could not parse git ls-tree output for snapshot "
                f"{snapshot_reference}."
            )

        mode, object_type, object_id = fields
        path = os.fsdecode(raw_path)
        if mode == b"160000" or object_type == b"commit":
            raise UnsupportedSubmoduleError(
                path,
                commit_hash,
                object_id.decode("ascii", errors="replace"),
                snapshot_reference,
            )
        if mode == b"120000":
            raise UnsupportedSymbolicLinkError(
                path,
                commit_hash,
                object_id.decode("ascii", errors="replace"),
                snapshot_reference,
            )
        if object_type != b"blob":
            raise RepositoryLoadError(
                f"Unsupported Git tree entry type {object_type!r} "
                f"for {path!r} in snapshot {snapshot_reference}."
            )
        entries.append((path, object_id))
    return entries


def _read_tree_blobs(
    repository_path: Path,
    entries: list[tuple[str, bytes]],
) -> dict[str, bytes]:
    if not entries:
        return {}

    object_ids = [object_id for _, object_id in entries]
    output = _run_git(
        repository_path,
        "cat-file",
        "--batch",
        input_data=b"".join(object_id + b"\n" for object_id in object_ids),
    )

    files: dict[str, bytes] = {}
    offset = 0
    for path, object_id in entries:
        header_end = output.find(b"\n", offset)
        if header_end < 0:
            raise UnreadableFileError(
                path,
                f"Git cat-file returned an incomplete header for blob "
                f"{object_id.decode('ascii', errors='replace')}.",
            )
        header = output[offset:header_end].split()
        if len(header) == 2 and header[0] == object_id and header[1] == b"missing":
            raise UnreadableFileError(
                path,
                f"Git blob {object_id.decode('ascii', errors='replace')} "
                "is missing from the committed object database.",
            )
        if len(header) != 3 or header[0] != object_id or header[1] != b"blob":
            raise UnreadableFileError(
                path,
                f"Unexpected Git cat-file response for blob "
                f"{object_id.decode('ascii', errors='replace')}.",
            )
        try:
            content_size = int(header[2])
        except ValueError as error:
            raise UnreadableFileError(
                path,
                f"Invalid Git blob size {header[2]!r} for "
                f"{object_id.decode('ascii', errors='replace')}.",
            ) from error

        content_start = header_end + 1
        content_end = content_start + content_size
        if (
            content_size < 0
            or content_end >= len(output)
            or output[content_end : content_end + 1] != b"\n"
        ):
            raise UnreadableFileError(
                path,
                f"Incomplete Git blob {object_id.decode('ascii', errors='replace')}.",
            )
        files[path] = output[content_start:content_end]
        offset = content_end + 1

    if offset != len(output):
        raise RepositoryLoadError("Unexpected trailing output from git cat-file.")
    return files


def _is_unborn_repository(repository_path: Path) -> bool:
    try:
        head_ref = os.fsdecode(
            _run_git(repository_path, "symbolic-ref", "--quiet", "HEAD")
        ).strip()
    except GitCommandError:
        return False

    try:
        _run_git(repository_path, "show-ref", "--verify", "--quiet", head_ref)
    except GitCommandError as error:
        return error.returncode == 1
    return False


def load_repository(repository_path: str | Path) -> RepositorySnapshot:
    """Load every blob from the committed HEAD tree of a valid Git working tree.

    Tree entries and blob contents are read from the same commit object, so
    staged or working-tree changes do not affect the returned snapshot.
    """
    root = Path(repository_path)
    if not root.exists():
        raise RepositoryLoadError(f"Repository path does not exist: {root}")
    if not root.is_dir():
        raise RepositoryLoadError(f"Repository path is not a directory: {root}")

    is_working_tree = _run_git(root, "rev-parse", "--is-inside-work-tree")
    if is_working_tree.strip() != b"true":
        raise RepositoryLoadError(f"Path is not a Git working tree: {root}")

    try:
        commit_hash = (
            _run_git(root, "rev-parse", "--verify", "HEAD^{commit}")
            .decode("ascii")
            .strip()
        )
    except GitCommandError as error:
        if _is_unborn_repository(root):
            raise NoCommitError(str(root), error.details) from error
        raise
    if not commit_hash:
        raise NoCommitError(str(root), "Git returned an empty commit identifier.")

    tree_output = _run_git(
        root,
        "ls-tree",
        "-r",
        "-z",
        "--full-tree",
        commit_hash,
    )
    entries = _tree_blob_entries(tree_output, commit_hash)
    files = _read_tree_blobs(root, entries)

    return RepositorySnapshot(
        commit_hash=commit_hash,
        files=files,
        snapshot_id=f"commit:{commit_hash}",
    )


def load_tree_snapshot(
    repository_path: str | Path,
    tree_hash: str,
    base_commit_hash: str,
) -> RepositorySnapshot:
    """Load an immutable Git tree while retaining its base commit provenance."""
    root = Path(repository_path)
    if not root.exists():
        raise RepositoryLoadError(f"Repository path does not exist: {root}")
    if not root.is_dir():
        raise RepositoryLoadError(f"Repository path is not a directory: {root}")
    is_working_tree = _run_git(root, "rev-parse", "--is-inside-work-tree")
    if is_working_tree.strip() != b"true":
        raise RepositoryLoadError(f"Path is not a Git working tree: {root}")

    verified_base = (
        _run_git(root, "rev-parse", "--verify", f"{base_commit_hash}^{{commit}}")
        .decode("ascii")
        .strip()
    )
    if verified_base != base_commit_hash:
        raise RepositoryLoadError(
            f"Base commit {base_commit_hash!r} resolved unexpectedly to "
            f"{verified_base!r}."
        )
    tree_type = _run_git(root, "cat-file", "-t", tree_hash).strip()
    if tree_type != b"tree":
        raise RepositoryLoadError(
            f"Git object {tree_hash!r} is {tree_type.decode(errors='replace')!r}, "
            "not a tree."
        )

    snapshot_id = f"tree:{tree_hash}"
    tree_output = _run_git(
        root,
        "ls-tree",
        "-r",
        "-z",
        "--full-tree",
        tree_hash,
    )
    entries = _tree_blob_entries(tree_output, base_commit_hash, snapshot_id)
    files = _read_tree_blobs(root, entries)
    return RepositorySnapshot(
        commit_hash=base_commit_hash,
        files=files,
        snapshot_id=snapshot_id,
    )
