"""Read-only extraction of first-parent Git commit changes."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


_HUNK = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class GitHistoryError(RuntimeError):
    """A Git object or diff could not be read safely."""


class MergeCommitError(GitHistoryError):
    """The requested commit is a merge and is excluded from this prototype."""


@dataclass(frozen=True, order=True)
class LineRange:
    """A zero-based, end-exclusive range of changed source lines."""

    start_line: int
    end_line: int

    def __post_init__(self) -> None:
        if self.start_line < 0 or self.end_line < self.start_line:
            raise ValueError("Line ranges must be non-negative and end-exclusive.")


@dataclass(frozen=True)
class ChangedFile:
    """File-level diff metadata and hunk ranges on both revisions."""

    path: str
    change_type: str
    additions: int | None
    deletions: int | None
    parent_ranges: tuple[LineRange, ...]
    target_ranges: tuple[LineRange, ...]

    @property
    def is_python(self) -> bool:
        return Path(self.path).suffix.casefold() in {".py", ".pyw"}


@dataclass(frozen=True)
class CommitDiff:
    """Metadata and changed-file evidence for one non-merge commit."""

    repository_path: Path
    commit_hash: str
    parent_hash: str | None
    author_name: str
    authored_at: str
    subject: str
    files: tuple[ChangedFile, ...]

    @property
    def is_root(self) -> bool:
        return self.parent_hash is None


def _git_bytes(root: Path, *arguments: str) -> bytes:
    try:
        result = subprocess.run(
            ("git", "-C", str(root), *arguments),
            capture_output=True,
            check=False,
        )
    except OSError as error:
        raise GitHistoryError(f"Could not start Git: {error}") from error
    if result.returncode != 0:
        details = result.stderr.decode("utf-8", errors="replace").strip()
        command = " ".join(arguments[:2])
        raise GitHistoryError(f"git {command} failed: {details}")
    return result.stdout


def read_git_blob(repository_path: str | Path, revision: str, path: str) -> bytes:
    """Read a file's exact bytes from a Git revision without checking it out."""
    return _git_bytes(Path(repository_path), "show", f"{revision}:{path}")


def _decode(value: bytes) -> str:
    return os.fsdecode(value).replace("\\", "/")


def _parse_numstat(output: bytes) -> dict[str, tuple[int | None, int | None]]:
    result: dict[str, tuple[int | None, int | None]] = {}
    for record in output.split(b"\0"):
        if not record:
            continue
        fields = record.split(b"\t", 2)
        if len(fields) != 3:
            raise GitHistoryError("Git returned malformed NUL-delimited numstat data.")
        additions, deletions, path = fields
        counts = (
            None if additions == b"-" else int(additions),
            None if deletions == b"-" else int(deletions),
        )
        result[_decode(path)] = counts
    return result


def _parse_name_status(output: bytes) -> dict[str, str]:
    fields = output.split(b"\0")
    result: dict[str, str] = {}
    index = 0
    while index < len(fields):
        status = fields[index]
        index += 1
        if not status:
            continue
        if index >= len(fields) or not fields[index]:
            raise GitHistoryError("Git returned malformed NUL-delimited path data.")
        path = _decode(fields[index])
        index += 1
        result[path] = status.decode("ascii", errors="replace")[:1]
    return result


def _line_range(start: int, count: int) -> LineRange:
    if count == 0:
        boundary = max(start, 0)
        return LineRange(boundary, boundary)
    first = max(start - 1, 0)
    return LineRange(first, first + count)


def _parse_hunks(output: bytes) -> tuple[tuple[LineRange, ...], tuple[LineRange, ...]]:
    parent_ranges: list[LineRange] = []
    target_ranges: list[LineRange] = []
    for line in output.splitlines():
        match = _HUNK.match(line)
        if match is None:
            continue
        old_start, old_count, new_start, new_count = match.groups()
        parent_ranges.append(
            _line_range(int(old_start), int(old_count or b"1"))
        )
        target_ranges.append(
            _line_range(int(new_start), int(new_count or b"1"))
        )
    return tuple(parent_ranges), tuple(target_ranges)


def _diff_arguments(
    parent_hash: str | None,
    commit_hash: str,
    mode: str,
) -> tuple[str, ...]:
    if parent_hash is None:
        return (
            "diff-tree",
            "--root",
            "--no-commit-id",
            "--no-renames",
            "-r",
            mode,
            "-z",
            commit_hash,
        )
    return (
        "diff",
        "--no-ext-diff",
        "--no-color",
        "--no-renames",
        mode,
        "-z",
        parent_hash,
        commit_hash,
    )


def _hunks_for_file(
    root: Path,
    parent_hash: str | None,
    commit_hash: str,
    path: str,
) -> tuple[tuple[LineRange, ...], tuple[LineRange, ...]]:
    arguments = _diff_arguments(parent_hash, commit_hash, "--unified=0")
    output = _git_bytes(root, *arguments, "--", f":(literal){path}")
    return _parse_hunks(output)


def extract_commit_diff(repository_path: str | Path, commit: str) -> CommitDiff:
    """Extract a commit's file and line changes without changing the checkout.

    Merge commits are rejected. A root commit is compared against Git's empty
    tree using ``diff-tree --root`` and has no fabricated parent revision.
    """
    root = Path(repository_path)
    resolved_root = Path(
        _git_bytes(root, "rev-parse", "--show-toplevel")
        .decode("utf-8", errors="strict")
        .strip()
    )
    if not isinstance(commit, str) or not commit.strip():
        raise ValueError("commit must be a non-empty Git revision.")
    commit_hash = (
        _git_bytes(resolved_root, "rev-parse", "--verify", f"{commit}^{{commit}}")
        .decode("ascii", errors="strict")
        .strip()
    )
    metadata_fields = _git_bytes(
        resolved_root,
        "show",
        "-s",
        "--format=%H%x00%P%x00%an%x00%aI%x00%s",
        commit_hash,
    ).split(b"\0", 4)
    if len(metadata_fields) != 5:
        raise GitHistoryError("Git returned malformed commit metadata.")
    resolved_hash, parent_field, author, authored_at, subject = metadata_fields
    parent_hashes = parent_field.decode("ascii", errors="strict").split()
    if len(parent_hashes) > 1:
        raise MergeCommitError(
            f"Commit {commit_hash} has {len(parent_hashes)} parents; "
            "merge commits are excluded from this prototype."
        )
    parent_hash = parent_hashes[0] if parent_hashes else None

    name_status = _parse_name_status(
        _git_bytes(
            resolved_root,
            *_diff_arguments(parent_hash, commit_hash, "--name-status"),
        )
    )
    numstat = _parse_numstat(
        _git_bytes(
            resolved_root,
            *_diff_arguments(parent_hash, commit_hash, "--numstat"),
        )
    )

    files: list[ChangedFile] = []
    for path, change_type in sorted(name_status.items()):
        additions, deletions = numstat.get(path, (None, None))
        parent_ranges, target_ranges = _hunks_for_file(
            resolved_root,
            parent_hash,
            commit_hash,
            path,
        )
        files.append(
            ChangedFile(
                path=path,
                change_type=change_type,
                additions=additions,
                deletions=deletions,
                parent_ranges=parent_ranges,
                target_ranges=target_ranges,
            )
        )
    return CommitDiff(
        repository_path=resolved_root,
        commit_hash=resolved_hash.decode("ascii", errors="strict"),
        parent_hash=parent_hash,
        author_name=author.decode("utf-8", errors="replace"),
        authored_at=authored_at.decode("ascii", errors="replace"),
        subject=subject.rstrip(b"\n").decode("utf-8", errors="replace"),
        files=tuple(files),
    )
