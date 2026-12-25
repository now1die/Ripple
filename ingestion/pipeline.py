"""End-to-end repository analysis using the ingestion and extraction APIs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Literal

from extraction.ast_extractor import ExtractionResult, extract_code_entities
from extraction.cross_file_resolver import resolve_cross_file_relationships
from ingestion.language_detector import (
    FileOrigin,
    LanguageDetection,
    detect_language,
    detect_origin,
)
from ingestion.parser import parse_source
from ingestion.repository_loader import (
    RepositorySnapshot,
    load_repository,
    load_tree_snapshot,
)


class RepositoryAnalysisError(Exception):
    """Raised when a repository file cannot be processed after loading."""

    def __init__(
        self,
        stage: str,
        details: str,
        file_path: str | None = None,
    ) -> None:
        self.stage = stage
        self.details = details
        self.file_path = file_path
        location = f" for {file_path!r}" if file_path is not None else ""
        super().__init__(f"Repository analysis failed during {stage}{location}: {details}")


@dataclass(frozen=True)
class FileAnalysis:
    """Language detection and optional Python extraction for one tracked file."""

    file_path: str
    detection: LanguageDetection
    extraction_result: ExtractionResult | None = None
    origin: FileOrigin = FileOrigin()


@dataclass(frozen=True)
class RepositoryAnalysisResult:
    """Analysis results tied to one immutable Git snapshot."""

    repository_path: Path
    commit_hash: str
    files: tuple[FileAnalysis, ...]
    snapshot_id: str | None = None
    snapshot_kind: Literal["committed", "isolated_worktree"] = "committed"
    base_commit_hash: str | None = None
    snapshot_provenance: dict[str, object] | None = None

    @property
    def extraction_results(self) -> tuple[ExtractionResult, ...]:
        """Return resolved extraction results for supported Python files."""
        return tuple(
            file.extraction_result
            for file in self.files
            if file.extraction_result is not None
        )

    @property
    def python_files(self) -> tuple[FileAnalysis, ...]:
        """Return tracked files parsed as Python, including files with syntax errors."""
        return tuple(
            file
            for file in self.files
            if file.extraction_result is not None
        )

    @property
    def incomplete_files(self) -> tuple[str, ...]:
        """Return parsed files whose syntax errors may have hidden some code."""
        return tuple(
            file.file_path
            for file in self.python_files
            if file.extraction_result.parse_status.has_error
        )


def _analyze_file(
    file_path: str,
    content: bytes,
    detection: LanguageDetection,
) -> FileAnalysis:
    origin = detect_origin(file_path, content)
    if detection.category != "source" or detection.language != "python":
        return FileAnalysis(file_path=file_path, detection=detection, origin=origin)

    try:
        parse_result = parse_source(content, language="python")
    except Exception as error:
        raise RepositoryAnalysisError(
            "Python parsing",
            str(error),
            file_path,
        ) from error

    try:
        extraction_result = extract_code_entities(parse_result, file_path)
    except Exception as error:
        raise RepositoryAnalysisError(
            "entity extraction",
            str(error),
            file_path,
        ) from error

    return FileAnalysis(
        file_path=file_path,
        detection=detection,
        extraction_result=extraction_result,
        origin=origin,
    )


def _resolve_extractions(
    files: tuple[FileAnalysis, ...],
    extractions: Iterable[ExtractionResult],
) -> tuple[FileAnalysis, ...]:
    try:
        resolved = resolve_cross_file_relationships(extractions)
        resolved_results = iter(resolved)
        updated: list[FileAnalysis] = []
        for file in files:
            if file.extraction_result is None:
                updated.append(file)
                continue
            try:
                extraction_result = next(resolved_results)
            except StopIteration as error:
                raise ValueError(
                    "Resolver returned fewer results than it received."
                ) from error
            updated.append(replace(file, extraction_result=extraction_result))
        if next(resolved_results, None) is not None:
            raise ValueError("Resolver returned more results than it received.")
    except Exception as error:
        raise RepositoryAnalysisError(
            "cross-file relationship resolution",
            str(error),
        ) from error
    return tuple(updated)


def analyze_repository(
    repository_path: str | Path,
) -> RepositoryAnalysisResult:
    """Load and analyze tracked Python files in a Git working tree.

    Other tracked files are retained in ``files`` with their language detection
    result and are not sent to the Python parser. Repository loading errors are
    raised unchanged as ``RepositoryLoadError`` subclasses.
    """
    snapshot: RepositorySnapshot = load_repository(repository_path)
    return _analyze_snapshot(
        Path(repository_path),
        snapshot,
        snapshot_kind="committed",
        base_commit_hash=snapshot.commit_hash,
    )


def analyze_tree_snapshot(
    repository_path: str | Path,
    git_object_repository_path: str | Path,
    tree_hash: str,
    base_commit_hash: str,
    snapshot_provenance: dict[str, object] | None = None,
) -> RepositoryAnalysisResult:
    """Analyze an isolated Git tree without treating it as the base commit."""
    snapshot = load_tree_snapshot(
        git_object_repository_path,
        tree_hash,
        base_commit_hash,
    )
    return _analyze_snapshot(
        Path(repository_path),
        snapshot,
        snapshot_kind="isolated_worktree",
        base_commit_hash=base_commit_hash,
        snapshot_provenance=snapshot_provenance,
    )


def _analyze_snapshot(
    repository_path: Path,
    snapshot: RepositorySnapshot,
    *,
    snapshot_kind: Literal["committed", "isolated_worktree"],
    base_commit_hash: str,
    snapshot_provenance: dict[str, object] | None = None,
) -> RepositoryAnalysisResult:
    analyzed_files = tuple(
        _analyze_file(
            file_path,
            content,
            detect_language(file_path),
        )
        for file_path, content in snapshot.files.items()
    )
    extraction_results = (
        file.extraction_result
        for file in analyzed_files
        if file.extraction_result is not None
    )
    resolved_files = _resolve_extractions(analyzed_files, extraction_results)

    return RepositoryAnalysisResult(
        repository_path=repository_path,
        commit_hash=snapshot.commit_hash,
        files=resolved_files,
        snapshot_id=snapshot.snapshot_id,
        snapshot_kind=snapshot_kind,
        base_commit_hash=base_commit_hash,
        snapshot_provenance=snapshot_provenance,
    )
