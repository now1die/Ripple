"""Tests for repository loading behavior."""

import os
import subprocess
from pathlib import Path

import pytest

from ingestion import repository_loader
from ingestion.repository_loader import (
    CommitTreeMismatchError,
    GitCommandError,
    InvalidCommitReferenceError,
    NoCommitError,
    RepositoryLoadError,
    UnsupportedSubmoduleError,
    UnsupportedSymbolicLinkError,
    UnreadableFileError,
    load_commit_snapshot,
    load_repository,
    load_tree_snapshot,
)


def _create_repository(path: Path) -> None:
    path.mkdir()
    subprocess.run(
        ["git", "-C", str(path), "init"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(path), "config", "user.email", "tests@example.com"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(path), "config", "user.name", "Repository Loader Tests"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(path), "commit", "--allow-empty", "-m", "initial commit"],
        check=True,
        capture_output=True,
    )


def _commit_files(
    repository: Path,
    files: dict[str, bytes],
    message: str = "add files",
) -> str:
    for relative_path, content in files.items():
        file_path = repository.joinpath(*relative_path.split("/"))
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(content)
    subprocess.run(
        ["git", "-C", str(repository), "add", "-A"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repository), "commit", "-m", message],
        check=True,
        capture_output=True,
    )
    return subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_loads_valid_repository_and_current_commit(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    expected_commit = _commit_files(
        repository,
        {"tracked.txt": b"committed contents"},
    )

    snapshot = load_repository(repository)

    assert snapshot.commit_hash == expected_commit
    assert snapshot.files == {"tracked.txt": b"committed contents"}


def test_loads_verified_historical_commit_and_exact_blob_manifest(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    historical_commit = _commit_files(
        repository,
        {
            "nested/module.py": b"def old():\n    return 1\n",
            "notes.txt": b"history",
        },
    )
    subprocess.run(
        ["git", "-C", str(repository), "update-index", "--chmod=+x", "notes.txt"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repository), "commit", "-m", "make executable"],
        check=True,
        capture_output=True,
    )
    expected_commit = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    (repository / "working-tree-only.txt").write_bytes(b"not committed")

    snapshot = load_commit_snapshot(repository, historical_commit)
    current_tree = load_commit_snapshot(repository, expected_commit)
    metadata = snapshot.verification

    assert snapshot.commit_hash == historical_commit
    assert snapshot.snapshot_id == f"commit:{historical_commit}"
    assert snapshot.files == {
        "nested/module.py": b"def old():\n    return 1\n",
        "notes.txt": b"history",
    }
    assert metadata is not None
    assert metadata.commit_sha == historical_commit
    assert metadata.root_tree_oid == subprocess.run(
        ["git", "-C", str(repository), "rev-parse", f"{historical_commit}^{{tree}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert metadata.loaded_file_count == 2
    assert metadata.completeness_status == "complete"
    assert metadata.excluded_entries == ()
    assert metadata.unsupported_entries == ()
    assert [
        (entry.path, entry.mode, entry.blob_oid)
        for entry in metadata.tree_manifest
    ] == [
        (
            "nested/module.py",
            "100644",
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repository),
                    "rev-parse",
                    f"{historical_commit}:nested/module.py",
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip(),
        ),
        (
            "notes.txt",
            "100644",
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repository),
                    "rev-parse",
                    f"{historical_commit}:notes.txt",
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip(),
        ),
    ]
    assert current_tree.files["notes.txt"] == b"history"
    assert current_tree.verification is not None
    current_notes = next(
        entry
        for entry in current_tree.verification.tree_manifest
        if entry.path == "notes.txt"
    )
    assert current_notes.mode == "100755"


@pytest.mark.parametrize("reference", ["missing-commit", ""])
def test_rejects_invalid_historical_commit_references(
    tmp_path: Path,
    reference: str,
) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)

    with pytest.raises(InvalidCommitReferenceError):
        load_commit_snapshot(repository, reference)


def test_rejects_non_commit_object_reference(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    blob = subprocess.run(
        ["git", "-C", str(repository), "hash-object", "-w", "--stdin"],
        input=b"not a commit",
        check=True,
        capture_output=True,
    ).stdout.decode("ascii").strip()

    with pytest.raises(InvalidCommitReferenceError):
        load_commit_snapshot(repository, blob)


def test_verifies_resolved_tree_matches_commit_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    commit_hash = _commit_files(repository, {"module.py": b"value = 1\n"})
    other_commit = _commit_files(repository, {"module.py": b"value = 2\n"})
    other_tree = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", f"{other_commit}^{{tree}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    run_git = repository_loader._run_git

    def resolve_wrong_tree(
        root: Path,
        *arguments: str,
        input_data: bytes | None = None,
    ) -> bytes:
        if arguments == (
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{commit_hash}^{{tree}}",
        ):
            return (other_tree + "\n").encode("ascii")
        return run_git(root, *arguments, input_data=input_data)

    monkeypatch.setattr(repository_loader, "_run_git", resolve_wrong_tree)

    with pytest.raises(CommitTreeMismatchError, match="records root tree"):
        load_commit_snapshot(repository, commit_hash)


def test_rejects_blob_content_that_does_not_match_its_oid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    _commit_files(repository, {"module.py": b"value = 1\n"})
    read_blobs = repository_loader._read_tree_blobs

    def corrupt_blob_contents(
        root: Path,
        entries: list[tuple[str, bytes]],
    ) -> dict[str, bytes]:
        files = read_blobs(root, entries)
        return {path: b"tampered" for path in files}

    monkeypatch.setattr(repository_loader, "_read_tree_blobs", corrupt_blob_contents)

    with pytest.raises(UnreadableFileError, match="does not match object"):
        load_commit_snapshot(repository, "HEAD")


def test_reports_missing_historical_blob_object(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    _commit_files(repository, {"module.py": b"value = 1\n"})
    run_git = repository_loader._run_git

    def report_missing_blob(
        root: Path,
        *arguments: str,
        input_data: bytes | None = None,
    ) -> bytes:
        if arguments == ("cat-file", "--batch"):
            assert input_data is not None
            return input_data.strip() + b" missing\n"
        return run_git(root, *arguments, input_data=input_data)

    monkeypatch.setattr(repository_loader, "_run_git", report_missing_blob)

    with pytest.raises(UnreadableFileError, match="missing") as error:
        load_commit_snapshot(repository, "HEAD")
    assert error.value.path == "module.py"


def test_loads_root_commit_without_checkout(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    root_commit = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    snapshot = load_commit_snapshot(repository, root_commit)

    assert snapshot.commit_hash == root_commit
    assert snapshot.files == {}
    assert snapshot.verification is not None
    assert snapshot.verification.loaded_file_count == 0
    assert snapshot.verification.tree_manifest == ()


def test_historical_tree_loader_keeps_isolated_tree_identity(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    commit_hash = _commit_files(repository, {"module.py": b"value = 1\n"})
    tree_hash = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", f"{commit_hash}^{{tree}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    snapshot = load_tree_snapshot(repository, tree_hash, commit_hash)

    assert snapshot.commit_hash == commit_hash
    assert snapshot.snapshot_id == f"tree:{tree_hash}"
    assert snapshot.verification is None


def test_loads_multiple_tracked_files_with_relative_paths(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    (repository / "README.md").write_bytes(b"project documentation")
    (repository / "nested").mkdir()
    (repository / "nested" / ".config").write_bytes(b"\x00binary\xff")
    unusual_path = repository / "folder with spaces" / "naïve file.txt"
    unusual_path.parent.mkdir(parents=True)
    unusual_path.write_bytes(b"unusual path")
    subprocess.run(
        ["git", "-C", str(repository), "add", "-A"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repository), "commit", "-m", "add tracked files"],
        check=True,
        capture_output=True,
    )

    snapshot = load_repository(repository)

    assert snapshot.files == {
        "README.md": b"project documentation",
        "nested/.config": b"\x00binary\xff",
        "folder with spaces/naïve file.txt": b"unusual path",
    }


def test_unstaged_modification_does_not_change_snapshot(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    commit_hash = _commit_files(repository, {"module.py": b"version A"})
    (repository / "module.py").write_bytes(b"version B")

    snapshot = load_repository(repository)

    assert snapshot.commit_hash == commit_hash
    assert snapshot.files == {"module.py": b"version A"}


def test_staged_modification_does_not_change_snapshot(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    commit_hash = _commit_files(repository, {"module.py": b"version A"})
    (repository / "module.py").write_bytes(b"version B")
    subprocess.run(
        ["git", "-C", str(repository), "add", "module.py"],
        check=True,
        capture_output=True,
    )

    snapshot = load_repository(repository)

    assert snapshot.commit_hash == commit_hash
    assert snapshot.files == {"module.py": b"version A"}


def test_staged_new_file_is_excluded_from_head_snapshot(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    commit_hash = _commit_files(repository, {"committed.txt": b"HEAD"})
    (repository / "staged.txt").write_bytes(b"index only")
    subprocess.run(
        ["git", "-C", str(repository), "add", "staged.txt"],
        check=True,
        capture_output=True,
    )

    snapshot = load_repository(repository)

    assert snapshot.commit_hash == commit_hash
    assert snapshot.files == {"committed.txt": b"HEAD"}


def test_untracked_file_is_excluded_from_head_snapshot(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    _commit_files(repository, {"committed.txt": b"HEAD"})
    (repository / "untracked.txt").write_bytes(b"not tracked")

    snapshot = load_repository(repository)

    assert snapshot.files == {"committed.txt": b"HEAD"}


def test_deleted_working_tree_file_remains_in_head_snapshot(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    commit_hash = _commit_files(repository, {"deleted.txt": b"committed bytes"})
    (repository / "deleted.txt").unlink()

    snapshot = load_repository(repository)

    assert snapshot.commit_hash == commit_hash
    assert snapshot.files == {"deleted.txt": b"committed bytes"}


def test_rejects_path_that_does_not_exist(tmp_path: Path) -> None:
    with pytest.raises(RepositoryLoadError, match="does not exist"):
        load_repository(tmp_path / "missing")


def test_rejects_directory_that_is_not_a_git_repository(tmp_path: Path) -> None:
    with pytest.raises(GitCommandError):
        load_repository(tmp_path)


def test_loads_repository_with_no_tracked_files(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)

    snapshot = load_repository(repository)

    assert snapshot.files == {}
    assert snapshot.commit_hash


def test_rejects_repository_with_no_commits(tmp_path: Path) -> None:
    repository = tmp_path / "unborn"
    repository.mkdir()
    subprocess.run(
        ["git", "-C", str(repository), "init"],
        check=True,
        capture_output=True,
    )

    with pytest.raises(NoCommitError, match="no commit"):
        load_repository(repository)


def test_preserves_unrelated_head_resolution_git_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    run_git = repository_loader._run_git
    git_error = GitCommandError(
        ("git", "-C", str(repository), "rev-parse", "--verify", "HEAD^{commit}"),
        "simulated object database failure",
        returncode=128,
    )

    def fail_head_resolution(
        root: Path,
        *arguments: str,
        input_data: bytes | None = None,
    ) -> bytes:
        if arguments == ("rev-parse", "--verify", "HEAD^{commit}"):
            raise git_error
        return run_git(root, *arguments, input_data=input_data)

    monkeypatch.setattr(repository_loader, "_run_git", fail_head_resolution)

    with pytest.raises(GitCommandError) as error:
        load_repository(repository)

    assert error.value is git_error


def test_reports_git_command_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)

    def fail_git(*args: object, **kwargs: object) -> None:
        raise subprocess.CalledProcessError(
            returncode=1,
            cmd="git",
            stderr=b"simulated Git failure",
        )

    monkeypatch.setattr(repository_loader.subprocess, "run", fail_git)

    with pytest.raises(GitCommandError, match="simulated Git failure"):
        load_repository(repository)


def test_reports_tracked_file_read_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    _commit_files(
        repository,
        {"tracked.txt": b"tracked"},
    )
    run_git = repository_loader._run_git

    def report_missing_blob(
        root: Path,
        *arguments: str,
        input_data: bytes | None = None,
    ) -> bytes:
        if arguments == ("cat-file", "--batch"):
            assert input_data is not None
            object_id = input_data.strip()
            return object_id + b" missing\n"
        return run_git(root, *arguments, input_data=input_data)

    monkeypatch.setattr(repository_loader, "_run_git", report_missing_blob)

    with pytest.raises(UnreadableFileError, match="missing"):
        load_repository(repository)


def test_reports_submodule_as_unsupported_gitlink(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    submodule = tmp_path / "submodule"
    _create_repository(repository)
    _create_repository(submodule)

    subprocess.run(
        [
            "git",
            "-C",
            str(submodule),
            "config",
            "user.email",
            "submodule-tests@example.com",
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(submodule), "config", "user.name", "Submodule Tests"],
        check=True,
        capture_output=True,
    )
    _commit_files(submodule, {"inside.txt": b"submodule content"})
    subprocess.run(
        [
            "git",
            "-c",
            "protocol.file.allow=always",
            "-C",
            str(repository),
            "submodule",
            "add",
            str(submodule),
            "vendor/submodule",
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repository), "commit", "-m", "add submodule"],
        check=True,
        capture_output=True,
    )

    with pytest.raises(UnsupportedSubmoduleError, match="vendor/submodule"):
        load_repository(repository)
    with pytest.raises(UnsupportedSubmoduleError) as error:
        load_commit_snapshot(repository, "HEAD")
    assert error.value.path == "vendor/submodule"
    assert error.value.mode == "160000"
    assert error.value.object_id


def test_tree_parser_rejects_symbolic_link_entry() -> None:
    object_id = b"1" * 40
    tree_output = b"120000 blob " + object_id + b"\tlink.txt\0"

    with pytest.raises(UnsupportedSymbolicLinkError, match="link.txt"):
        repository_loader._tree_blob_entries(tree_output, "a" * 40)


def test_reports_committed_symbolic_link_as_unsupported(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    (repository / "target.txt").write_text("target", encoding="utf-8")
    link_path = repository / "link.txt"
    try:
        os.symlink("target.txt", link_path)
    except (NotImplementedError, OSError) as error:
        pytest.skip(f"Platform does not permit creating symbolic links: {error}")

    subprocess.run(
        ["git", "-C", str(repository), "config", "core.symlinks", "true"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repository), "add", "-A"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repository), "commit", "-m", "add symbolic link"],
        check=True,
        capture_output=True,
    )
    tree_entry = subprocess.run(
        ["git", "-C", str(repository), "ls-tree", "HEAD", "--", "link.txt"],
        check=True,
        capture_output=True,
    ).stdout
    if not tree_entry.startswith(b"120000 blob "):
        pytest.skip("Git on this platform did not commit the link with mode 120000")

    with pytest.raises(UnsupportedSymbolicLinkError, match="link.txt"):
        load_repository(repository)
    with pytest.raises(UnsupportedSymbolicLinkError) as error:
        load_commit_snapshot(repository, "HEAD")
    assert error.value.path == "link.txt"
    assert error.value.mode == "120000"
    assert error.value.object_id


def test_snapshot_is_pinned_to_head_if_working_tree_changes_during_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    commit_hash = _commit_files(repository, {"module.py": b"version A"})
    tracked_file = repository / "module.py"
    run_git = repository_loader._run_git
    changed = False

    def advance_head_after_resolution(
        root: Path,
        *arguments: str,
        input_data: bytes | None = None,
    ) -> bytes:
        nonlocal changed
        output = run_git(root, *arguments, input_data=input_data)
        if arguments == ("rev-parse", "--verify", "HEAD^{commit}") and not changed:
            tracked_file.write_bytes(b"version B")
            subprocess.run(
                ["git", "-C", str(repository), "add", "module.py"],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "-C", str(repository), "commit", "-m", "change file"],
                check=True,
                capture_output=True,
            )
            changed = True
        return output

    monkeypatch.setattr(repository_loader, "_run_git", advance_head_after_resolution)

    snapshot = load_repository(repository)

    current_head = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert changed
    assert snapshot.commit_hash == commit_hash
    assert current_head != commit_hash
    assert snapshot.files == {"module.py": b"version A"}
