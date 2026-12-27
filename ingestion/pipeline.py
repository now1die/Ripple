"""End-to-end repository analysis using the ingestion and extraction APIs."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from extraction.ast_extractor import ExtractionResult
from extraction.languages import ADAPTERS, Project, adapter_for
from ingestion.language_detector import (
    FileOrigin,
    LanguageDetection,
    detect_language,
    detect_origin,
)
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
    """Language detection and, for supported languages, extraction of one file."""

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
        """Return resolved extraction results for all analyzed files."""
        return tuple(
            file.extraction_result
            for file in self.files
            if file.extraction_result is not None
        )

    @property
    def analyzed_files(self) -> tuple[FileAnalysis, ...]:
        """Return the files whose code was analyzed, even with syntax errors."""
        return tuple(
            file
            for file in self.files
            if file.extraction_result is not None
        )

    @property
    def python_files(self) -> tuple[FileAnalysis, ...]:
        """Return tracked files parsed as Python, including files with syntax errors."""
        return tuple(
            file
            for file in self.analyzed_files
            if file.detection.language == "python"
        )

    @property
    def incomplete_files(self) -> tuple[str, ...]:
        """Return parsed files whose syntax errors may have hidden some code."""
        return tuple(
            file.file_path
            for file in self.analyzed_files
            if file.extraction_result.parse_status.has_error
        )


_INCLUDE = re.compile(rb"^[ \t]*#[ \t]*include[ \t]*[<\"]([^>\"\n]+)[>\"]", re.MULTILINE)
_CPP_SYNTAX = re.compile(
    rb"^\s*(?:class\s+\w+|namespace\b|template\s*<|using\s+\w|(?:public|private|protected)\s*:)",
    re.MULTILINE,
)
_OBJECTIVE_C = re.compile(rb"^\s*(?:@interface|@protocol|#\s*import\b)", re.MULTILINE)


def detect_header_languages(contents: Mapping[str, bytes]) -> dict[str, LanguageDetection]:
    """Return the language of ``.h`` files, which can be C or C++.

    A header has the language of the files that include it, directly or through other
    headers. If those are of both languages, or there are none, C++ syntax decides.
    Headers that stay undecided are not in the result.
    """
    headers = {path for path in contents if path.lower().endswith(".h")}
    if not headers:
        return {}
    by_name: dict[str, list[str]] = defaultdict(list)
    for path in headers:
        by_name[path.rpartition("/")[2]].append(path)

    known: dict[str, set[str]] = {}

    def included(path: str) -> set[str]:
        if path in known:
            return known[path]
        found: set[str] = set()
        for item in _INCLUDE.findall(contents[path]):
            name = re.sub(r"^(\.{1,2}/)+", "", item.decode("utf-8", "replace"))
            found.update(
                header
                for header in by_name.get(name.rpartition("/")[2], ())
                if f"/{header}".endswith(f"/{name}")
            )
        known[path] = found
        return found

    languages: dict[str, set[str]] = defaultdict(set)
    sources = set()
    for path in contents:
        language = detect_language(path).language
        if language not in {"c", "cpp"}:
            continue
        sources.add(language)
        seen: set[str] = set()
        queue = [path]
        while queue:
            for header in included(queue.pop()) - seen:
                seen.add(header)
                languages[header].add(language)
                queue.append(header)

    decided = {}
    for path in headers:
        content = contents[path]
        if _OBJECTIVE_C.search(content):
            continue
        found = languages[path] or sources
        if len(found) != 1:
            # C++ parts of a C header are inside "#ifdef __cplusplus".
            plain = b"__cplusplus" not in content
            if plain and _CPP_SYNTAX.search(content):
                found = {"cpp"}
            elif found:
                found = {"c"}
        if len(found) == 1:
            decided[path] = LanguageDetection(next(iter(found)), "source", "c-or-cpp-header")
    return decided


def _analyze_file(
    file_path: str,
    content: bytes,
    detection: LanguageDetection,
) -> FileAnalysis:
    origin = detect_origin(file_path, content)
    adapter = adapter_for(detection.language)
    if adapter is None:
        return FileAnalysis(file_path=file_path, detection=detection, origin=origin)

    try:
        extraction_result = adapter.extract(content, file_path, detection.language)
    except Exception as error:
        raise RepositoryAnalysisError(
            f"{detection.language} extraction",
            str(error),
            file_path,
        ) from error

    return FileAnalysis(
        file_path=file_path,
        detection=detection,
        extraction_result=extraction_result,
        origin=origin,
    )


def _link_files(
    files: tuple[FileAnalysis, ...], contents: Mapping[str, bytes]
) -> tuple[FileAnalysis, ...]:
    """Resolve the relationships between files, separately for each adapter."""
    analyzed = {
        file.file_path: file for file in files if file.extraction_result is not None
    }
    project = Project(
        contents=contents,
        modules={
            path: file.extraction_result.entities[0] for path, file in analyzed.items()
        },
    )
    linked: dict[str, ExtractionResult] = {}
    for adapter in ADAPTERS:
        results = {
            path: file.extraction_result
            for path, file in analyzed.items()
            if file.detection.language in adapter.languages
        }
        if not results:
            continue
        try:
            updated = adapter.link(results, project)
            if updated.keys() != results.keys():
                raise ValueError("Resolver returned other files than it received.")
        except Exception as error:
            raise RepositoryAnalysisError(
                "cross-file relationship resolution",
                str(error),
            ) from error
        linked.update(updated)
    return tuple(
        replace(file, extraction_result=linked[file.file_path])
        if file.file_path in linked
        else file
        for file in files
    )


def analyze_repository(
    repository_path: str | Path,
) -> RepositoryAnalysisResult:
    """Load and analyze the tracked files of supported languages.

    Other tracked files are retained in ``files`` with their language detection
    result only. Repository loading errors are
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
    headers = detect_header_languages(snapshot.files)
    analyzed_files = tuple(
        _analyze_file(
            file_path,
            content,
            headers.get(file_path) or detect_language(file_path),
        )
        for file_path, content in snapshot.files.items()
    )
    resolved_files = _link_files(analyzed_files, snapshot.files)

    return RepositoryAnalysisResult(
        repository_path=repository_path,
        commit_hash=snapshot.commit_hash,
        files=resolved_files,
        snapshot_id=snapshot.snapshot_id,
        snapshot_kind=snapshot_kind,
        base_commit_hash=base_commit_hash,
        snapshot_provenance=snapshot_provenance,
    )
