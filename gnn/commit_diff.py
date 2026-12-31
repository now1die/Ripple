"""Read-only extraction of first-parent Git commit changes."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from extraction.languages import adapter_for
from ingestion.language_detector import LanguageDetection, detect_language


_HUNK = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class GitHistoryError(RuntimeError):
    """A Git object or diff could not be read safely."""


class MergeCommitError(GitHistoryError):
    """The requested commit is a merge and is excluded from this prototype."""


DetectionStatus = Literal[
    "supported_source",
    "ambiguous_language",
    "unsupported_language",
    "non_source",
    "unknown",
    "missing",
    "detection_error",
]
BlobStatus = Literal["available", "unavailable", "missing"]


@dataclass(frozen=True, order=True)
class LineRange:
    """A zero-based, end-exclusive range of changed source lines."""

    start_line: int
    end_line: int

    def __post_init__(self) -> None:
        if self.start_line < 0 or self.end_line < self.start_line:
            raise ValueError("Line ranges must be non-negative and end-exclusive.")


@dataclass(frozen=True)
class ChangedFileSide:
    """Language and Git-blob provenance for one side of a changed file."""

    path: str | None
    revision: str | None
    language: str | None
    detection_status: DetectionStatus
    detection_category: str | None
    format: str | None
    detection_error: str | None
    blob_status: BlobStatus
    blob_oid: str | None
    blob_error: str | None
    mode: str | None = None


@dataclass(frozen=True)
class ChangedFile:
    """File-level diff metadata and hunk ranges on both revisions."""

    path: str
    change_type: str
    additions: int | None
    deletions: int | None
    parent_ranges: tuple[LineRange, ...]
    target_ranges: tuple[LineRange, ...]
    parent_side: ChangedFileSide | None = None
    target_side: ChangedFileSide | None = None
    rename_from_path: str | None = None
    rename_to_path: str | None = None

    @property
    def is_python(self) -> bool:
        return Path(self.path).suffix.casefold() in {".py", ".pyw"}

    @property
    def parent_path(self) -> str | None:
        if self.parent_side is not None:
            return self.parent_side.path
        return None if self.change_type == "A" else self.path

    @property
    def target_path(self) -> str | None:
        if self.target_side is not None:
            return self.target_side.path
        return None if self.change_type == "D" else self.path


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


def _parse_rename_pairs(output: bytes) -> tuple[tuple[str, str], ...]:
    fields = output.split(b"\0")
    pairs: list[tuple[str, str]] = []
    index = 0
    while index < len(fields):
        status = fields[index]
        index += 1
        if not status:
            continue
        if status[:1] == b"R":
            if index + 1 >= len(fields) or not fields[index] or not fields[index + 1]:
                raise GitHistoryError("Git returned malformed rename path data.")
            pairs.append((_decode(fields[index]), _decode(fields[index + 1])))
            index += 2
        else:
            if index >= len(fields) or not fields[index]:
                raise GitHistoryError("Git returned malformed rename path data.")
            index += 1
    return tuple(pairs)


def _classify_language(
    path: str,
    *,
    content: bytes | None = None,
) -> tuple[LanguageDetection | None, DetectionStatus, str | None]:
    try:
        detection = (
            detect_language(path)
            if content is None
            else detect_language(path, content=content)
        )
        if detection.category == "ambiguous":
            return detection, "ambiguous_language", None
        if detection.language is not None:
            if adapter_for(detection.language) is not None:
                return detection, "supported_source", None
            return detection, "unsupported_language", None
        if detection.category in {
            "data",
            "markup",
            "documentation",
            "config",
            "binary",
            "placeholder",
        }:
            return detection, "non_source", None
        if detection.category == "unknown":
            return detection, "unknown", None
        return detection, "unsupported_language", None
    except (OSError, TypeError, ValueError) as error:
        return None, "detection_error", f"{type(error).__name__}: {error}"


def _tree_entry(
    root: Path,
    revision: str,
    path: str,
) -> tuple[str, str, str]:
    output = _git_bytes(
        root,
        "ls-tree",
        "-z",
        "--full-tree",
        revision,
        "--",
        f":(literal){path}",
    )
    records = [record for record in output.split(b"\0") if record]
    if len(records) != 1:
        raise GitHistoryError(
            f"Git returned {len(records)} tree entries for {revision}:{path}."
        )
    metadata, separator, raw_path = records[0].partition(b"\t")
    fields = metadata.split()
    if not separator or len(fields) != 3:
        raise GitHistoryError(
            f"Git returned malformed tree metadata for {revision}:{path}."
        )
    mode, object_type, object_id = fields
    if os.fsdecode(raw_path).replace("\\", "/") != path.replace("\\", "/"):
        raise GitHistoryError(
            f"Git returned a different tree path for {revision}:{path}."
        )
    try:
        return (
            mode.decode("ascii"),
            object_type.decode("ascii"),
            object_id.decode("ascii"),
        )
    except UnicodeDecodeError as error:
        raise GitHistoryError(
            f"Git returned invalid tree metadata for {revision}:{path}."
        ) from error


def _changed_file_side(
    root: Path,
    path: str | None,
    revision: str | None,
) -> ChangedFileSide:
    if path is None:
        return ChangedFileSide(
            path=None,
            revision=revision,
            language=None,
            detection_status="missing",
            detection_category=None,
            format=None,
            detection_error=None,
            blob_status="missing",
            blob_oid=None,
            blob_error=None,
            mode=None,
        )

    detection, detection_status, detection_error = _classify_language(path)
    mode: str | None = None
    blob_oid: str | None = None
    blob_error: str | None = None
    blob_status: BlobStatus = "unavailable"
    if revision is not None:
        try:
            mode, object_type, blob_oid = _tree_entry(root, revision, path)
            if mode == "120000":
                raise GitHistoryError(
                    f"Git symbolic link at {revision}:{path} is unsupported."
                )
            if mode == "160000" or object_type == "commit":
                raise GitHistoryError(
                    f"Git submodule at {revision}:{path} is unsupported."
                )
            if mode not in {"100644", "100755"}:
                raise GitHistoryError(
                    f"Git file mode {mode} at {revision}:{path} is unsupported."
                )
            actual_object_type = (
                _git_bytes(root, "cat-file", "-t", blob_oid)
                .decode("ascii", errors="strict")
                .strip()
            )
            if actual_object_type != object_type:
                raise GitHistoryError(
                    f"Git tree entry {revision}:{path} says {object_type}, but "
                    f"object {blob_oid} is {actual_object_type}."
                )
            if object_type != "blob":
                raise GitHistoryError(
                    f"Git object at {revision}:{path} is {object_type}, not a blob."
                )
            if path.replace("\\", "/").rsplit("/", 1)[-1].casefold() == ".gitkeep":
                verified_content = _git_bytes(root, "cat-file", "blob", blob_oid)
                (
                    detection,
                    detection_status,
                    detection_error,
                ) = _classify_language(path, content=verified_content)
            blob_status = "available"
        except (GitHistoryError, UnicodeError) as error:
            blob_error = str(error)

    return ChangedFileSide(
        path=path,
        revision=revision,
        language=detection.language if detection is not None else None,
        detection_status=detection_status,
        detection_category=detection.category if detection is not None else None,
        format=detection.format if detection is not None else None,
        detection_error=detection_error,
        blob_status=blob_status,
        blob_oid=blob_oid,
        blob_error=blob_error,
        mode=mode,
    )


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
    *,
    detect_renames: bool = False,
) -> tuple[str, ...]:
    rename_option = "--find-renames" if detect_renames else "--no-renames"
    if parent_hash is None:
        return (
            "diff-tree",
            "--root",
            "--no-commit-id",
            rename_option,
            "-r",
            mode,
            "-z",
            commit_hash,
        )
    return (
        "diff",
        "--no-ext-diff",
        "--no-color",
        rename_option,
        mode,
        "-z",
        parent_hash,
        commit_hash,
    )


def _rename_pairs(
    root: Path,
    parent_hash: str | None,
    commit_hash: str,
) -> tuple[tuple[str, str], ...]:
    if parent_hash is None:
        return ()
    return _parse_rename_pairs(
        _git_bytes(
            root,
            *_diff_arguments(
                parent_hash,
                commit_hash,
                "--name-status",
                detect_renames=True,
            ),
        )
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
    rename_pairs = _rename_pairs(resolved_root, parent_hash, commit_hash)
    rename_paths = {
        path: (old_path, new_path)
        for old_path, new_path in rename_pairs
        for path in (old_path, new_path)
    }

    files: list[ChangedFile] = []
    for path, change_type in sorted(name_status.items()):
        additions, deletions = numstat.get(path, (None, None))
        parent_ranges, target_ranges = _hunks_for_file(
            resolved_root,
            parent_hash,
            commit_hash,
            path,
        )
        parent_path = None if change_type == "A" else path
        target_path = None if change_type == "D" else path
        rename_from_path, rename_to_path = rename_paths.get(path, (None, None))
        files.append(
            ChangedFile(
                path=path,
                change_type=change_type,
                additions=additions,
                deletions=deletions,
                parent_ranges=parent_ranges,
                target_ranges=target_ranges,
                parent_side=_changed_file_side(
                    resolved_root, parent_path, parent_hash
                ),
                target_side=_changed_file_side(
                    resolved_root, target_path, commit_hash
                ),
                rename_from_path=rename_from_path,
                rename_to_path=rename_to_path,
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
