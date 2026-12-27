"""Tests for end-to-end repository analysis."""

import subprocess
import sys
from pathlib import Path

import pytest

from extraction.cross_file_resolver import resolve_cross_file_relationships
from extraction.languages import python as python_adapter
from ingestion.pipeline import (
    RepositoryAnalysisError,
    RepositoryAnalysisResult,
    analyze_repository,
)
from ingestion.repository_loader import GitCommandError, RepositoryLoadError
from main import main


def _create_repository(path: Path, files: dict[str, bytes] | None = None) -> str:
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
        ["git", "-C", str(path), "config", "user.name", "Pipeline Tests"],
        check=True,
        capture_output=True,
    )
    for relative_path, content in (files or {}).items():
        file_path = path.joinpath(*relative_path.split("/"))
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(content)
    if files:
        subprocess.run(
            ["git", "-C", str(path), "add", "-A"],
            check=True,
            capture_output=True,
        )
    subprocess.run(
        ["git", "-C", str(path), "commit", "--allow-empty", "-m", "test commit"],
        check=True,
        capture_output=True,
    )
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _file(result: RepositoryAnalysisResult, file_path: str):
    return next(file for file in result.files if file.file_path == file_path)


def test_analyzes_python_and_preserves_repository_commit_and_file_detection(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    commit_hash = _create_repository(
        repository,
        {
            "app.py": b"from helpers import add\nresult = add(2, 3)\n",
            "helpers.py": b"def add(left, right):\n    return left + right\n",
            "README.md": b"# Example\n",
            "assets/logo.png": b"\x89PNG\r\n\x1a\n",
            "unknown.data": b"opaque",
        },
    )

    result = analyze_repository(repository)

    assert result.repository_path == repository
    assert result.commit_hash == commit_hash
    assert [file.file_path for file in result.files] == [
        "README.md",
        "app.py",
        "assets/logo.png",
        "helpers.py",
        "unknown.data",
    ]
    assert _file(result, "app.py").detection.language == "python"
    assert _file(result, "README.md").detection.category == "documentation"
    assert _file(result, "assets/logo.png").detection.category == "binary"
    assert _file(result, "unknown.data").detection.category == "unknown"
    assert _file(result, "README.md").extraction_result is None
    assert len(result.python_files) == 2
    assert len(result.extraction_results) == 2

    app_extraction = _file(result, "app.py").extraction_result
    assert app_extraction is not None
    call = next(
        relationship
        for relationship in app_extraction.relationships
        if relationship.type == "CALLS"
    )
    helper_extraction = _file(result, "helpers.py").extraction_result
    assert helper_extraction is not None
    helper = next(
        entity for entity in helper_extraction.entities if entity.name == "add"
    )
    assert call.target_entity_id == helper.id
    assert call.resolution_status == "resolved"


def test_preserves_syntax_errors_and_recoverable_entities(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(
        repository,
        {"broken.py": b"def recoverable():\n    return 1\nthis is )\n"},
    )

    result = analyze_repository(repository)

    extraction = _file(result, "broken.py").extraction_result
    assert extraction is not None
    assert extraction.parse_status.has_error
    assert extraction.parse_status.success is False
    assert extraction.parse_status.errors
    assert any(entity.name == "recoverable" for entity in extraction.entities)


def test_analyzes_empty_repository(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    commit_hash = _create_repository(repository)

    result = analyze_repository(repository)

    assert result.commit_hash == commit_hash
    assert result.files == ()
    assert result.python_files == ()
    assert result.extraction_results == ()


def test_repository_with_no_python_files_is_not_parsed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "repository"
    _create_repository(
        repository,
        {
            "README.md": b"# Documentation\n",
            "script.js": b"function run() {}\n",
            "asset.png": b"\x89PNG\r\n\x1a\n",
        },
    )

    def fail_parser(source: bytes, language: str = "python") -> None:
        raise AssertionError(
            f"Unexpected parser call for {language}: {source!r}"
        )

    monkeypatch.setattr(python_adapter, "parse_source", fail_parser)
    result = analyze_repository(repository)

    assert len(result.files) == 3
    assert result.python_files == ()
    assert _file(result, "README.md").extraction_result is None


@pytest.mark.parametrize(
    ("repository_path", "error_type", "match"),
    [
        ("missing", RepositoryLoadError, "does not exist"),
        ("not-a-repository", GitCommandError, "failed"),
    ],
)
def test_reports_invalid_repository_paths(
    tmp_path: Path,
    repository_path: str,
    error_type: type[Exception],
    match: str,
) -> None:
    path = tmp_path / repository_path
    if repository_path == "not-a-repository":
        path.mkdir()

    with pytest.raises(error_type, match=match):
        analyze_repository(path)


def test_reports_python_parser_failures_with_file_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository, {"module.py": b"value = 1\n"})

    def fail_parser(source: bytes, language: str = "python") -> None:
        assert source == b"value = 1\n"
        assert language == "python"
        raise RuntimeError("simulated parser failure")

    monkeypatch.setattr(python_adapter, "parse_source", fail_parser)

    with pytest.raises(
        RepositoryAnalysisError,
        match=r"python extraction for 'module.py': simulated parser failure",
    ) as error:
        analyze_repository(repository)

    assert error.value.stage == "python extraction"
    assert error.value.file_path == "module.py"
    assert isinstance(error.value.__cause__, RuntimeError)


def test_invokes_existing_resolver_with_extractions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository, {"module.py": b"def run():\n    pass\n"})
    observed: list[int] = []

    def track_resolver(extractions):
        extraction_tuple = tuple(extractions)
        observed.append(len(extraction_tuple))
        return resolve_cross_file_relationships(extraction_tuple)

    monkeypatch.setattr(python_adapter, "resolve_cross_file_relationships", track_resolver)

    result = analyze_repository(repository)

    assert observed == [1]
    assert len(result.extraction_results) == 1


def test_cli_prints_repository_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repository = tmp_path / "repository"
    commit_hash = _create_repository(repository, {"module.py": b"def run():\n    pass\n"})

    exit_code = main([str(repository)])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert f"Commit: {commit_hash}" in captured.out
    assert "Tracked files: 1" in captured.out
    assert "Python files analyzed: 1" in captured.out
    assert captured.err == ""


def test_cli_reports_invalid_repository_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main([str(tmp_path / "missing")])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "does not exist" in captured.err
    assert captured.out == ""


def test_main_module_runs_from_the_command_line(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    commit_hash = _create_repository(repository, {"module.py": b"def run():\n    pass\n"})
    main_script = Path(__file__).parents[1] / "main.py"

    completed = subprocess.run(
        [sys.executable, str(main_script), str(repository)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert f"Commit: {commit_hash}" in completed.stdout
    assert "Python files analyzed: 1" in completed.stdout
