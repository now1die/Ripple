"""Capture current repository files in an isolated Git tree without changing the source repo."""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


class WorktreeSnapshotError(Exception):
    """Raised when an isolated working-tree snapshot cannot be created."""


@dataclass(frozen=True)
class WorktreeTreeSnapshot:
    """Identity and provenance for one isolated tree of current worktree files."""

    git_repository_path: Path
    tree_hash: str
    base_commit_hash: str
    base_ref: str
    included_paths: tuple[str, ...]
    blob_manifest: tuple[dict[str, str], ...]
    excluded_paths: tuple[str, ...]
    deleted_paths: tuple[str, ...]

    @property
    def snapshot_id(self) -> str:
        return f"tree:{self.tree_hash}"


def _git(
    repository: Path,
    *arguments: str,
    input_data: bytes | None = None,
    env: dict[str, str] | None = None,
) -> bytes:
    command = ("git", "-C", str(repository), *arguments)
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            input=input_data,
            env=env,
        )
    except subprocess.CalledProcessError as error:
        details = error.stderr.decode(errors="replace").strip()
        if not details:
            details = f"exited with status {error.returncode}"
        raise WorktreeSnapshotError(
            f"Git operation {' '.join(arguments[:2])!r} failed: {details}"
        ) from error
    except OSError as error:
        raise WorktreeSnapshotError(
            f"Could not run Git operation {' '.join(arguments[:2])!r}: {error}"
        ) from error
    return result.stdout


def _file_signature(path: Path) -> tuple[int, int, int, int]:
    result = path.lstat()
    return (
        result.st_size,
        result.st_mtime_ns,
        result.st_ino,
        result.st_mode,
    )


def _read_worktree_entry(root: Path, relative_path: str) -> tuple[bytes, bytes] | None:
    parts = relative_path.split("/")
    path = root.joinpath(*parts)
    for parent in path.parents:
        if parent == root.parent:
            break
        if parent == root:
            continue
        try:
            if parent.is_symlink():
                raise WorktreeSnapshotError(
                    f"Refusing to read {relative_path!r} through a symlinked directory."
                )
        except OSError as error:
            raise WorktreeSnapshotError(
                f"Could not inspect parent of {relative_path!r}: {error}"
            ) from error

    try:
        before = _file_signature(path)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise WorktreeSnapshotError(
            f"Could not inspect working-tree path {relative_path!r}: {error}"
        ) from error

    mode = before[3]
    if stat.S_ISLNK(mode):
        try:
            contents = os.fsencode(os.readlink(path))
            after = _file_signature(path)
        except OSError as error:
            raise WorktreeSnapshotError(
                f"Could not read symbolic link {relative_path!r}: {error}"
            ) from error
        if before != after:
            raise WorktreeSnapshotError(
                f"Working-tree path {relative_path!r} changed during capture."
            )
        return b"120000", contents

    if not stat.S_ISREG(mode):
        raise WorktreeSnapshotError(
            f"Unsupported working-tree entry {relative_path!r}; "
            "expected a regular file or symbolic link."
        )

    try:
        contents = path.read_bytes()
        after = _file_signature(path)
    except OSError as error:
        raise WorktreeSnapshotError(
            f"Could not read working-tree file {relative_path!r}: {error}"
        ) from error
    if before != after:
        raise WorktreeSnapshotError(
            f"Working-tree file {relative_path!r} changed during capture."
        )
    executable = bool(mode & stat.S_IXUSR)
    return (b"100755" if executable else b"100644"), contents


def _relative_paths(output: bytes) -> set[bytes]:
    return {path for path in output.split(b"\0") if path}


def _gitlink_paths(output: bytes) -> set[bytes]:
    result: set[bytes] = set()
    for record in output.split(b"\0"):
        if not record:
            continue
        metadata, separator, path = record.partition(b"\t")
        fields = metadata.split()
        if separator and fields and fields[0] == b"160000":
            result.add(path)
    return result


@contextmanager
def create_worktree_tree(
    repository_path: str | Path,
    *,
    exclude_paths: tuple[str, ...] = (),
) -> Iterator[WorktreeTreeSnapshot]:
    """Yield a temporary object database containing the current worktree as a Git tree.

    Existing tracked and non-ignored untracked files are captured. No ref,
    index, commit, or file in the source repository is changed.
    """
    root = Path(repository_path).resolve()
    if not root.is_dir():
        raise WorktreeSnapshotError(f"Repository path is not a directory: {root}")
    base_commit_hash = _git(
        root, "rev-parse", "--verify", "HEAD^{commit}"
    ).decode("ascii").strip()
    ref_result = subprocess.run(
        ("git", "-C", str(root), "symbolic-ref", "--quiet", "--short", "HEAD"),
        capture_output=True,
        check=False,
    )
    if ref_result.returncode == 0:
        base_ref = ref_result.stdout.decode(errors="replace").strip()
    elif ref_result.returncode == 1:
        base_ref = "detached"
    else:
        details = ref_result.stderr.decode(errors="replace").strip()
        raise WorktreeSnapshotError(
            f"Could not identify the source ref: {details or ref_result.returncode}"
        )

    excluded = {os.fsencode(path.replace("\\", "/")) for path in exclude_paths}
    tracked = _relative_paths(_git(root, "ls-files", "--cached", "-z"))
    gitlinks = _gitlink_paths(_git(root, "ls-files", "--stage", "-z"))
    untracked = _relative_paths(
        _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    )
    all_paths = tracked | untracked
    source_paths = sorted(all_paths - excluded)
    excluded_present = sorted(all_paths & excluded)
    deleted_paths: list[str] = []
    records: list[tuple[bytes, bytes, bytes]] = []
    captured_entries: dict[bytes, tuple[bytes, bytes]] = {}

    with tempfile.TemporaryDirectory(prefix="evomind-worktree-tree-") as directory:
        git_repository = Path(directory) / "repository"
        _git(
            root.parent,
            "clone",
            "--shared",
            "--no-checkout",
            "--quiet",
            str(root),
            str(git_repository),
        )
        for raw_path in source_paths:
            relative_path = os.fsdecode(raw_path)
            if raw_path in gitlinks:
                raise WorktreeSnapshotError(
                    f"Git submodule {relative_path!r} is unsupported in "
                    "isolated worktree snapshots."
                )
            entry = _read_worktree_entry(root, relative_path)
            if entry is None:
                if raw_path in tracked:
                    deleted_paths.append(relative_path)
                    continue
                raise WorktreeSnapshotError(
                    f"Untracked path {relative_path!r} disappeared during capture."
                )
            mode, contents = entry
            captured_entries[raw_path] = entry
            object_id = _git(
                git_repository,
                "hash-object",
                "-w",
                "--stdin",
                input_data=contents,
            ).strip()
            records.append((mode, object_id, raw_path))

        current_tracked = _relative_paths(_git(root, "ls-files", "--cached", "-z"))
        current_untracked = _relative_paths(
            _git(root, "ls-files", "--others", "--exclude-standard", "-z")
        )
        if current_tracked | current_untracked != all_paths:
            raise WorktreeSnapshotError(
                "The repository file list changed while the worktree snapshot "
                "was being captured."
            )
        for raw_path, captured in captured_entries.items():
            relative_path = os.fsdecode(raw_path)
            if _read_worktree_entry(root, relative_path) != captured:
                raise WorktreeSnapshotError(
                    f"Working-tree path {relative_path!r} changed during capture."
                )
        for relative_path in deleted_paths:
            if _read_worktree_entry(root, relative_path) is not None:
                raise WorktreeSnapshotError(
                    f"Deleted path {relative_path!r} reappeared during capture."
                )
        current_head = _git(
            root, "rev-parse", "--verify", "HEAD^{commit}"
        ).decode("ascii").strip()
        if current_head != base_commit_hash:
            raise WorktreeSnapshotError(
                "Repository HEAD changed while the worktree snapshot was being "
                "captured."
            )

        index_path = Path(directory) / "index"
        env = dict(os.environ)
        env["GIT_INDEX_FILE"] = str(index_path)
        _git(git_repository, "read-tree", "--empty", env=env)
        index_info = b"".join(
            mode + b" " + object_id + b"\t" + raw_path + b"\0"
            for mode, object_id, raw_path in records
        )
        if index_info:
            _git(
                git_repository,
                "update-index",
                "-z",
                "--index-info",
                input_data=index_info,
                env=env,
            )
        tree_hash = _git(git_repository, "write-tree", env=env).decode(
            "ascii"
        ).strip()

        deleted_set = {os.fsencode(path) for path in deleted_paths}
        yield WorktreeTreeSnapshot(
            git_repository_path=git_repository,
            tree_hash=tree_hash,
            base_commit_hash=base_commit_hash,
            base_ref=base_ref,
            included_paths=tuple(
                os.fsdecode(path) for path in source_paths if path not in deleted_set
            ),
            blob_manifest=tuple(
                {
                    "path": os.fsdecode(raw_path),
                    "mode": mode.decode("ascii"),
                    "blob_hash": object_id.decode("ascii"),
                }
                for mode, object_id, raw_path in records
            ),
            excluded_paths=tuple(os.fsdecode(path) for path in excluded_present),
            deleted_paths=tuple(sorted(deleted_paths)),
        )
