"""Tests for repository loading behavior."""

import subprocess
from pathlib import Path

import pytest

from ingestion import repository_loader
from ingestion.repository_loader import (
    GitCommandError,
    RepositoryLoadError,
    UnreadableFileError,
    load_repository,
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


def test_loads_valid_repository_and_current_commit(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)

    snapshot = load_repository(repository)
    expected_commit = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    assert snapshot.commit_hash == expected_commit
    assert snapshot.files == {}


def test_loads_multiple_tracked_files_with_relative_paths(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    (repository / "README.md").write_bytes(b"project documentation")
    (repository / "nested").mkdir()
    (repository / "nested" / ".config").write_bytes(b"\x00binary\xff")
    subprocess.run(
        ["git", "-C", str(repository), "add", "README.md", "nested/.config"],
        check=True,
        capture_output=True,
    )

    snapshot = load_repository(repository)

    assert snapshot.files == {
        "README.md": b"project documentation",
        "nested/.config": b"\x00binary\xff",
    }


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
    tracked_file = repository / "tracked.txt"
    tracked_file.write_text("tracked", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(repository), "add", "tracked.txt"],
        check=True,
        capture_output=True,
    )

    def fail_read(self: Path) -> bytes:
        if self == tracked_file:
            raise PermissionError("simulated read failure")
        raise AssertionError(f"Unexpected read: {self}")

    monkeypatch.setattr(Path, "read_bytes", fail_read)

    with pytest.raises(UnreadableFileError, match="simulated read failure"):
        load_repository(repository)
