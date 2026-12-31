"""Tests for end-to-end repository analysis."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from extraction.cross_file_resolver import resolve_cross_file_relationships
from extraction.languages import python as python_adapter
from ingestion import pipeline as ingestion_pipeline
from ingestion.language_detector import LanguageDetection
from ingestion.pipeline import (
    RepositoryAnalysisError,
    RepositoryAnalysisResult,
    analyze_commit,
    analyze_repository,
    analyze_tree_snapshot,
)
from ingestion.repository_loader import GitCommandError, RepositoryLoadError
from knowledge_graph.normalization import build_snapshot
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
    assert result.incomplete_files == ("unknown.data",)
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
    assert result.incomplete_files == ("broken.py",)


def test_marks_unsupported_source_coverage_in_committed_graph(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "repository"
    commit_hash = _create_repository(
        repository,
        {
            "supported.py": b"def supported():\n    return 1\n",
            "future.lang": b"function unsupported() {}\n",
            "README.md": b"# Documentation\n",
            "settings.json": b'{"enabled": true}\n',
            "asset.png": b"\x89PNG\r\n\x1a\n",
        },
    )
    detect = ingestion_pipeline.detect_language

    def detect_future_language(
        path: str | Path,
        *,
        content: bytes | None = None,
    ) -> LanguageDetection:
        if str(path).endswith(".lang"):
            return LanguageDetection("future-language", "source", "future")
        return detect(path, content=content)

    monkeypatch.setattr(
        ingestion_pipeline,
        "detect_language",
        detect_future_language,
    )

    result = analyze_commit(repository, commit_hash)
    snapshot = build_snapshot(result, "demo")

    assert result.incomplete_files == ("future.lang",)
    assert result.snapshot_verification is not None
    assert result.snapshot_verification.completeness_status == "incomplete"
    assert snapshot.collection_statuses["code"] == "partial"
    assert snapshot.incomplete_files == {"code": ["future.lang"]}
    assert _file(result, "supported.py").extraction_result is not None
    assert _file(result, "README.md").file_path not in result.incomplete_files
    assert _file(result, "settings.json").file_path not in result.incomplete_files
    assert _file(result, "asset.png").file_path not in result.incomplete_files


@pytest.mark.parametrize(
    ("path", "source"),
    [
        ("styles.css", b"body { color: red; }\n"),
        ("styles.scss", b"$color: red;\n"),
        ("styles.sass", b"$color: red\n"),
        ("styles.less", b"@color: red;\n"),
    ],
)
def test_scanner_only_stylesheets_are_incomplete_source_coverage(
    tmp_path: Path,
    path: str,
    source: bytes,
) -> None:
    repository = tmp_path / "repository"
    commit_hash = _create_repository(repository, {path: source})

    result = analyze_commit(repository, commit_hash)
    analyzed = _file(result, path)
    snapshot = build_snapshot(result, "demo")

    assert analyzed.extraction_result is not None
    assert analyzed.extraction_result.parse_status.success is False
    assert analyzed.extraction_result.parse_status.has_error is False
    assert result.incomplete_files == (path,)
    assert snapshot.collection_statuses["code"] == "partial"
    assert snapshot.incomplete_files == {"code": [path]}


def test_ambiguous_and_unknown_files_are_incomplete_but_known_non_source_is_not(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    _create_repository(
        repository,
        {
            "common.h": b"#pragma once\nstruct Shared;\n",
            "opaque.unknown": b"unknown format\n",
            "README.md": b"# Documentation\n",
            "settings.json": b'{"enabled": true}\n',
            "asset.png": b"\x89PNG\r\n\x1a\n",
        },
    )

    result = analyze_repository(repository)
    snapshot = build_snapshot(result, "demo")

    assert _file(result, "common.h").detection.category == "ambiguous"
    assert _file(result, "opaque.unknown").detection.category == "unknown"
    assert result.incomplete_files == ("common.h", "opaque.unknown")
    assert snapshot.collection_statuses["code"] == "partial"
    assert snapshot.incomplete_files == {"code": ["common.h", "opaque.unknown"]}
    assert "README.md" not in result.incomplete_files
    assert "settings.json" not in result.incomplete_files
    assert "asset.png" not in result.incomplete_files


def test_empty_gitkeep_is_not_incomplete_source_coverage(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    commit_hash = _create_repository(
        repository,
        {
            "app.py": b"def app():\n    return 1\n",
            "output/.gitkeep": b"",
        },
    )

    result = analyze_commit(repository, commit_hash)
    snapshot = build_snapshot(result, "demo")

    assert _file(result, "output/.gitkeep").detection == LanguageDetection(
        None,
        "placeholder",
        "gitkeep",
    )
    assert result.incomplete_files == ()
    assert result.snapshot_verification is not None
    assert result.snapshot_verification.completeness_status == "complete"
    assert snapshot.collection_statuses["code"] == "complete"
    assert snapshot.incomplete_files == {}


def test_unverified_empty_gitkeep_remains_unknown(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    _create_repository(
        repository,
        {
            "app.py": b"def app():\n    return 1\n",
            "output/.gitkeep": b"",
        },
    )

    result = analyze_repository(repository)

    assert _file(result, "output/.gitkeep").detection == LanguageDetection(
        None,
        "unknown",
    )
    assert result.incomplete_files == ("output/.gitkeep",)


def test_nonempty_gitkeep_remains_incomplete_source_coverage(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    commit_hash = _create_repository(
        repository,
        {
            "app.py": b"def app():\n    return 1\n",
            "output/.gitkeep": b"not empty",
        },
    )

    result = analyze_commit(repository, commit_hash)

    assert _file(result, "output/.gitkeep").detection == LanguageDetection(
        None,
        "unknown",
    )
    assert result.incomplete_files == ("output/.gitkeep",)


def test_isolated_tree_exclusions_are_deduplicated_and_sorted(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    commit_hash = _create_repository(
        repository,
        {
            "z_broken.py": b"def f(:\n",
            "good.py": b"def good():\n    return 1\n",
        },
    )
    tree_hash = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", f"{commit_hash}^{{tree}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    provenance = {
        "base_ref": "test",
        "included_paths": ["good.py", "z_broken.py"],
        "blob_manifest": [],
        "excluded_paths": [
            "excluded.py",
            "z_broken.py",
            "excluded.py",
            "README.md",
            "output/.gitkeep",
        ],
        "deleted_paths": [],
    }

    result = analyze_tree_snapshot(
        repository,
        repository,
        tree_hash,
        commit_hash,
        provenance,
    )
    snapshot = build_snapshot(result, "demo")

    assert result.snapshot_kind == "isolated_worktree"
    assert result.incomplete_files == (
        "excluded.py",
        "output/.gitkeep",
        "z_broken.py",
    )
    assert snapshot.collection_statuses["code"] == "partial"
    assert snapshot.incomplete_files == {
        "code": ["excluded.py", "output/.gitkeep", "z_broken.py"]
    }


def test_normalized_incomplete_paths_remain_unique_after_path_encoding(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    _create_repository(repository)
    analysis = analyze_repository(repository)
    invalid_utf8_path = "module-\udcff.py"
    escaped_path = "module-\\udcff.py"
    analysis = replace(
        analysis,
        snapshot_provenance={
            "excluded_paths": [invalid_utf8_path, escaped_path],
        },
    )

    snapshot = build_snapshot(analysis, "demo")

    assert len(analysis.incomplete_files) == 2
    assert snapshot.incomplete_files == {"code": ["module-\\udcff.py"]}


def test_analyzes_empty_repository(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    commit_hash = _create_repository(repository)

    result = analyze_repository(repository)

    assert result.commit_hash == commit_hash
    assert result.files == ()
    assert result.python_files == ()
    assert result.extraction_results == ()


def test_analyzes_historical_commit_without_changing_worktree(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    historical_commit = _create_repository(
        repository,
        {"app.py": b"def historical():\n    return 'old'\n"},
    )
    (repository / "app.py").write_bytes(
        b"def current():\n    return 'new'\n"
    )
    subprocess.run(
        ["git", "-C", str(repository), "add", "app.py"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repository), "commit", "-m", "advance HEAD"],
        check=True,
        capture_output=True,
    )
    (repository / "app.py").write_bytes(b"working tree modification\n")
    (repository / "untracked.txt").write_bytes(b"preserve me\n")
    before_head = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    before_status = subprocess.run(
        ["git", "-C", str(repository), "status", "--porcelain=v1", "-z"],
        check=True,
        capture_output=True,
    ).stdout
    before_app = (repository / "app.py").read_bytes()
    before_untracked = (repository / "untracked.txt").read_bytes()

    result = analyze_commit(repository, historical_commit)

    assert result.commit_hash == historical_commit
    assert result.snapshot_id == f"commit:{historical_commit}"
    assert result.snapshot_kind == "committed"
    assert result.base_commit_hash == historical_commit
    assert result.snapshot_verification is not None
    assert result.snapshot_verification.commit_sha == historical_commit
    assert result.snapshot_verification.loaded_file_count == 1
    assert result.snapshot_verification.completeness_status == "complete"
    assert result.snapshot_verification.completeness_status == "complete"
    assert result.snapshot_provenance == {
        "base_ref": historical_commit,
        "included_paths": ["app.py"],
        "blob_manifest": [
            {
                "path": "app.py",
                "mode": "100644",
                "blob_hash": result.snapshot_verification.tree_manifest[0].blob_oid,
            }
        ],
        "excluded_paths": [],
        "deleted_paths": [],
    }
    extraction = _file(result, "app.py").extraction_result
    assert extraction is not None
    assert any(entity.name == "historical" for entity in extraction.entities)
    assert not any(entity.name == "current" for entity in extraction.entities)

    assert subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip() == before_head
    assert subprocess.run(
        ["git", "-C", str(repository), "status", "--porcelain=v1", "-z"],
        check=True,
        capture_output=True,
    ).stdout == before_status
    assert (repository / "app.py").read_bytes() == before_app
    assert (repository / "untracked.txt").read_bytes() == before_untracked


def test_arbitrary_tree_analysis_remains_an_isolated_snapshot(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    old_commit = _create_repository(
        repository,
        {"app.py": b"def historical():\n    return 1\n"},
    )
    (repository / "app.py").write_bytes(b"def current():\n    return 2\n")
    subprocess.run(
        ["git", "-C", str(repository), "add", "app.py"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repository), "commit", "-m", "advance HEAD"],
        check=True,
        capture_output=True,
    )
    old_tree = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", f"{old_commit}^{{tree}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    current_commit = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    result = analyze_tree_snapshot(repository, repository, old_tree, current_commit)

    assert result.commit_hash == current_commit
    assert result.snapshot_id == f"tree:{old_tree}"
    assert result.snapshot_kind == "isolated_worktree"
    assert result.snapshot_verification is None
    assert result.snapshot_provenance is None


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


def test_records_parser_failures_with_file_context(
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

    result = analyze_repository(repository)
    [failed] = result.failed_files

    assert failed.file_path == "module.py"
    assert failed.failure == "RuntimeError: simulated parser failure"
    assert result.incomplete_files == ("module.py",)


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
    assert "Files analyzed: 1" in captured.out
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
    assert "Files analyzed: 1" in completed.stdout
