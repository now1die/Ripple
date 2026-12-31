from __future__ import annotations

import subprocess
from pathlib import Path

from ingestion.language_detector import LanguageDetection

from gnn import commit_diff
from gnn.commit_diff import GitHistoryError, extract_commit_diff


def _git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ("git", "-C", str(repository), *arguments),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _git_bytes(
    repository: Path, *arguments: str, input_data: bytes = b""
) -> bytes:
    result = subprocess.run(
        ("git", "-C", str(repository), *arguments),
        check=True,
        capture_output=True,
        input=input_data,
    )
    return result.stdout


def _initialize_repository(path: Path) -> Path:
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, "config", "user.name", "Diff Test")
    _git(path, "config", "user.email", "diff@example.invalid")
    return path


def _write(repository: Path, path: str, source: str) -> None:
    target = repository / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8", newline="")


def _commit(repository: Path, message: str) -> str:
    _git(repository, "add", "--all")
    _git(repository, "commit", "-q", "-m", message)
    return _git(repository, "rev-parse", "HEAD")


def _changed_file(result, path: str):
    return next(changed_file for changed_file in result.files if changed_file.path == path)


def test_python_and_supported_source_languages_are_classified(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    sources = {
        "module.py": "VALUE = 1\n",
        "client.js": "const value = 1;\n",
        "client.ts": "const value: number = 1;\n",
        "Main.java": "class Main {}\n",
        "main.go": "package main\n",
        "lib.rs": "pub fn value() {}\n",
        "native.c": "int value(void) { return 1; }\n",
        "native.cpp": "int value() { return 1; }\n",
    }
    for path, source in sources.items():
        _write(repository, path, source)
    _commit(repository, "parent")
    for path, source in sources.items():
        _write(repository, path, source + "\n")
    commit = _commit(repository, "modify supported sources")

    result = extract_commit_diff(str(repository), commit)

    expected_languages = {
        "module.py": "python",
        "client.js": "javascript",
        "client.ts": "typescript",
        "Main.java": "java",
        "main.go": "go",
        "lib.rs": "rust",
        "native.c": "c",
        "native.cpp": "cpp",
    }
    for path, language in expected_languages.items():
        changed_file = _changed_file(result, path)
        assert changed_file.is_python is (path == "module.py")
        for side in (changed_file.parent_side, changed_file.target_side):
            assert side is not None
            assert side.language == language
            assert side.detection_status == "supported_source"
            assert side.blob_status == "available"
            assert side.blob_oid


def test_ambiguous_header_is_not_assumed_to_be_c_or_cpp(tmp_path: Path) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "public.h", "int value(void);\n")
    _commit(repository, "parent")
    _write(repository, "public.h", "int value(void);\nint other(void);\n")
    commit = _commit(repository, "change ambiguous header")

    changed_file = _changed_file(
        extract_commit_diff(str(repository), commit),
        "public.h",
    )

    assert changed_file.parent_side is not None
    assert changed_file.target_side is not None
    assert changed_file.parent_side.detection_status == "ambiguous_language"
    assert changed_file.target_side.detection_status == "ambiguous_language"
    assert changed_file.parent_side.language is None
    assert changed_file.target_side.language is None


def test_unsupported_and_unknown_files_remain_represented(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "module.unknown", "source-like text\n")
    _write(repository, "module.json", '{"value": 1}\n')
    _commit(repository, "parent")
    _write(repository, "module.unknown", "changed source-like text\n")
    _write(repository, "module.json", '{"value": 2}\n')
    commit = _commit(repository, "change unknown and data files")
    original_detect = commit_diff.detect_language

    def detect(path):
        if str(path).endswith(".unknown"):
            return LanguageDetection("fortran", "source")
        return original_detect(path)

    monkeypatch.setattr(commit_diff, "detect_language", detect)
    result = extract_commit_diff(str(repository), commit)

    unsupported = _changed_file(result, "module.unknown")
    non_source = _changed_file(result, "module.json")
    assert unsupported.parent_side is not None
    assert unsupported.target_side is not None
    assert unsupported.parent_side.detection_status == "unsupported_language"
    assert unsupported.parent_side.language == "fortran"
    assert non_source.parent_side is not None
    assert non_source.target_side is not None
    assert non_source.parent_side.detection_status == "non_source"
    assert non_source.parent_side.detection_category == "data"


def test_unrecognized_extension_is_not_silently_discarded(tmp_path: Path) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "module.unknown", "content 1\n")
    _commit(repository, "parent")
    _write(repository, "module.unknown", "content 2\n")
    commit = _commit(repository, "change unknown extension")

    changed_file = _changed_file(
        extract_commit_diff(str(repository), commit),
        "module.unknown",
    )

    assert changed_file.parent_side is not None
    assert changed_file.target_side is not None
    assert changed_file.parent_side.detection_status == "unknown"
    assert changed_file.target_side.detection_status == "unknown"


def test_path_only_gitkeep_detection_remains_unknown() -> None:
    detection, status, error = commit_diff._classify_language("output/.gitkeep")

    assert detection is not None
    assert detection.category == "unknown"
    assert status == "unknown"
    assert error is None


def test_empty_verified_gitkeep_is_placeholder_with_source_changes(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "module.py", "VALUE = 1\n")
    _commit(repository, "parent")
    _write(repository, "module.py", "VALUE = 2\n")
    _write(repository, "output/.gitkeep", "")
    commit = _commit(repository, "modify source and add empty placeholder")

    result = extract_commit_diff(str(repository), commit)
    placeholder = _changed_file(result, "output/.gitkeep")
    module = _changed_file(result, "module.py")

    assert placeholder.target_side is not None
    assert placeholder.target_side.blob_status == "available"
    assert placeholder.target_side.blob_oid
    assert placeholder.target_side.detection_category == "placeholder"
    assert placeholder.target_side.format == "gitkeep"
    assert placeholder.target_side.detection_status == "non_source"
    assert module.parent_side is not None
    assert module.target_side is not None
    assert module.parent_side.detection_status == "supported_source"
    assert module.target_side.detection_status == "supported_source"


def test_nonempty_gitkeep_remains_unknown(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "module.py", "VALUE = 1\n")
    _commit(repository, "parent")
    _write(repository, "module.py", "VALUE = 2\n")
    _write(repository, "output/.gitkeep", "not empty\n")
    commit = _commit(repository, "add nonempty gitkeep")

    changed_file = _changed_file(
        extract_commit_diff(str(repository), commit),
        "output/.gitkeep",
    )

    assert changed_file.target_side is not None
    assert changed_file.target_side.blob_status == "available"
    assert changed_file.target_side.detection_category == "unknown"
    assert changed_file.target_side.detection_status == "unknown"


def test_unverified_gitkeep_content_remains_unknown(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "module.py", "VALUE = 1\n")
    _commit(repository, "parent")
    _write(repository, "module.py", "VALUE = 2\n")
    _write(repository, "output/.gitkeep", "")
    commit = _commit(repository, "add empty gitkeep")
    original_git_bytes = commit_diff._git_bytes

    def fail_blob_read(root: Path, *arguments: str) -> bytes:
        if arguments[:2] == ("cat-file", "blob"):
            raise GitHistoryError("blob contents are unavailable")
        return original_git_bytes(root, *arguments)

    monkeypatch.setattr(commit_diff, "_git_bytes", fail_blob_read)
    changed_file = _changed_file(
        extract_commit_diff(str(repository), commit),
        "output/.gitkeep",
    )

    assert changed_file.target_side is not None
    assert changed_file.target_side.blob_status == "unavailable"
    assert changed_file.target_side.detection_category == "unknown"
    assert changed_file.target_side.detection_status == "unknown"
    assert changed_file.target_side.blob_error == "blob contents are unavailable"


def test_added_and_deleted_source_files_have_explicit_missing_sides(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "removed.rs", "pub fn old() {}\n")
    _commit(repository, "parent")
    (repository / "removed.rs").unlink()
    _write(repository, "added.java", "class Added {}\n")
    commit = _commit(repository, "replace source file")

    result = extract_commit_diff(str(repository), commit)
    added = _changed_file(result, "added.java")
    deleted = _changed_file(result, "removed.rs")

    assert added.change_type == "A"
    assert added.parent_path is None
    assert added.parent_side is not None
    assert added.parent_side.detection_status == "missing"
    assert added.target_path == "added.java"
    assert added.target_side is not None
    assert added.target_side.language == "java"
    assert deleted.change_type == "D"
    assert deleted.parent_path == "removed.rs"
    assert deleted.parent_side is not None
    assert deleted.parent_side.language == "rust"
    assert deleted.target_path is None
    assert deleted.target_side is not None
    assert deleted.target_side.detection_status == "missing"


def test_renamed_file_keeps_both_paths_and_original_add_delete_records(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    source = "package main\n\nfunc Run() {}\n"
    _write(repository, "old/main.go", source)
    _commit(repository, "parent")
    (repository / "old" / "main.go").unlink()
    _write(repository, "new/main.go", source)
    commit = _commit(repository, "move Go file")

    result = extract_commit_diff(str(repository), commit)
    deleted = _changed_file(result, "old/main.go")
    added = _changed_file(result, "new/main.go")

    assert deleted.change_type == "D"
    assert added.change_type == "A"
    assert deleted.rename_from_path == added.rename_from_path == "old/main.go"
    assert deleted.rename_to_path == added.rename_to_path == "new/main.go"
    assert deleted.parent_side is not None
    assert added.target_side is not None
    assert deleted.parent_side.language == added.target_side.language == "go"
    assert deleted.parent_side.blob_oid == added.target_side.blob_oid


def test_mixed_language_changes_keep_each_file_classification(tmp_path: Path) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "module.py", "VALUE = 1\n")
    _write(repository, "client.ts", "const value: number = 1;\n")
    _commit(repository, "parent")
    _write(repository, "module.py", "VALUE = 2\n")
    _write(repository, "client.ts", "const value: number = 2;\n")
    commit = _commit(repository, "mixed-language changes")

    result = extract_commit_diff(str(repository), commit)

    assert len(result.files) == 2
    assert _changed_file(result, "module.py").target_side.detection_status == (
        "supported_source"
    )
    assert _changed_file(result, "client.ts").target_side.language == "typescript"
    assert _changed_file(result, "client.ts").target_side.detection_status == (
        "supported_source"
    )


def test_detection_failure_is_recorded_on_the_changed_side(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "module.py", "VALUE = 1\n")
    _commit(repository, "parent")
    _write(repository, "module.py", "VALUE = 2\n")
    commit = _commit(repository, "change source")

    def fail_detection(path):
        raise ValueError(f"cannot classify {path}")

    monkeypatch.setattr(commit_diff, "detect_language", fail_detection)
    changed_file = _changed_file(
        extract_commit_diff(str(repository), commit),
        "module.py",
    )

    assert changed_file.parent_side is not None
    assert changed_file.target_side is not None
    assert changed_file.target_side.detection_status == "detection_error"
    assert changed_file.target_side.detection_error == (
        "ValueError: cannot classify module.py"
    )


def test_missing_parent_blob_is_reported_without_losing_detection(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "module.py", "VALUE = 1\n")
    parent = _commit(repository, "parent")
    parent_blob_oid = _git(repository, "rev-parse", f"{parent}:module.py")
    _write(repository, "module.py", "VALUE = 2\n")
    commit = _commit(repository, "change source")
    original_git_bytes = commit_diff._git_bytes

    def fail_parent_blob(root: Path, *arguments: str) -> bytes:
        if (
            arguments[:2] == ("cat-file", "-t")
            and arguments[-1] == parent_blob_oid
        ):
            raise GitHistoryError("parent blob is unavailable")
        return original_git_bytes(root, *arguments)

    monkeypatch.setattr(commit_diff, "_git_bytes", fail_parent_blob)
    changed_file = _changed_file(
        extract_commit_diff(str(repository), commit),
        "module.py",
    )

    assert changed_file.parent_side is not None
    assert changed_file.parent_side.detection_status == "supported_source"
    assert changed_file.parent_side.language == "python"
    assert changed_file.parent_side.blob_status == "unavailable"
    assert changed_file.parent_side.blob_error == "parent blob is unavailable"


def test_target_symlink_mode_is_preserved_and_blob_is_unavailable(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "app.py", "def removed():\n    return 1\n")
    _commit(repository, "parent")
    (repository / "app.py").unlink()
    link_blob = _git_bytes(
        repository,
        "hash-object",
        "-w",
        "--stdin",
        input_data=b"target.py",
    ).decode("ascii").strip()
    _git(repository, "update-index", "--add", "--cacheinfo", f"120000,{link_blob},app.py")
    _git(repository, "commit", "-q", "-m", "replace source with symlink")
    commit = _git(repository, "rev-parse", "HEAD")

    changed_file = _changed_file(
        extract_commit_diff(str(repository), commit),
        "app.py",
    )

    assert changed_file.target_side is not None
    assert changed_file.target_side.mode == "120000"
    assert changed_file.target_side.blob_status == "unavailable"
    assert changed_file.target_side.blob_oid == link_blob
    assert "symbolic link" in changed_file.target_side.blob_error
