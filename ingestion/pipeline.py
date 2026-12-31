"""End-to-end repository analysis using the ingestion and extraction APIs."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Literal

from extraction.ast_extractor import (
    CodeEntity,
    ExtractionResult,
    ParseStatus,
    _normalize_file_path,
    _stable_id,
)
from extraction.languages import ADAPTERS, Project, adapter_for
from ingestion.language_detector import (
    FileOrigin,
    LanguageDetection,
    detect_language,
    detect_origin,
)
from ingestion.repository_loader import (
    CommitSnapshotMetadata,
    RepositorySnapshot,
    load_commit_snapshot,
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
    # Why the file could not be analyzed. Its result then has only the module.
    failure: str | None = None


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
    snapshot_verification: CommitSnapshotMetadata | None = None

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
        """Return source paths with missing, unsupported or partial analysis."""
        incomplete = {
            file.file_path
            for file in self.files
            if _file_has_incomplete_source_coverage(
                file.detection,
                file.extraction_result,
                file.failure,
            )
        }
        if self.snapshot_provenance is not None:
            excluded_paths = self.snapshot_provenance.get("excluded_paths", ())
            if not isinstance(excluded_paths, (list, tuple)):
                raise ValueError("Snapshot excluded_paths must be a list of paths.")
            for path in excluded_paths:
                if not isinstance(path, str) or not path:
                    raise ValueError(
                        "Snapshot excluded_paths must contain non-empty paths."
                    )
                if _file_has_incomplete_source_coverage(
                    detect_language(path),
                    None,
                    None,
                ):
                    incomplete.add(path)
        return tuple(sorted(incomplete))


    @property
    def failed_files(self) -> tuple[FileAnalysis, ...]:
        """Return the files that could not be analyzed at all."""
        return tuple(file for file in self.files if file.failure is not None)


_INCLUDE = re.compile(rb"^[ \t]*#[ \t]*include[ \t]*[<\"]([^>\"\n]+)[>\"]", re.MULTILINE)
_CPP_SYNTAX = re.compile(
    rb"^\s*(?:class\s+\w+|namespace\b|template\s*<|using\s+\w|(?:public|private|protected)\s*:)",
    re.MULTILINE,
)
_OBJECTIVE_C = re.compile(rb"^\s*(?:@interface|@protocol|#\s*import\b)", re.MULTILINE)


def _file_has_incomplete_source_coverage(
    detection: LanguageDetection,
    extraction_result: ExtractionResult | None,
    failure: str | None,
) -> bool:
    if failure is not None or detection.category in {"ambiguous", "unknown"}:
        return True

    adapter = adapter_for(detection.language)
    if detection.category == "source" and adapter is None:
        return True
    if adapter is not None and extraction_result is None:
        return True
    if extraction_result is None:
        return False

    status = extraction_result.parse_status
    return status.has_error or not status.success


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


def _module_only(file_path: str, content: bytes, language: str) -> ExtractionResult:
    """Return the result for a file whose code could not be analyzed.

    It has the module, with the same ID as always, so that the file stays known. It
    counts as incomplete, so nothing in the file is taken for deleted.
    """
    path = _normalize_file_path(file_path)
    name = PurePosixPath(path).stem or path
    lines = content.split(b"\n")
    module = CodeEntity(
        id=_stable_id("entity", [path, "module", _module_name(path), 0]),
        type="module",
        name=name,
        qualified_name=_module_name(path),
        file_path=path,
        start_line=0,
        end_line=len(lines) - 1,
        start_column=0,
        end_column=len(lines[-1]),
        attributes={"language": language},
        source_range=content,
    )
    return ExtractionResult((module,), (), ParseStatus(language, False, True, ()))


def _module_name(path: str) -> str:
    without_suffix = PurePosixPath(path).with_suffix("").as_posix().replace("/", ".")
    return without_suffix or PurePosixPath(path).stem or path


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
    except MemoryError:
        raise
    except Exception as error:
        # One unusual file must not stop the analysis of all others.
        return FileAnalysis(
            file_path=file_path,
            detection=detection,
            extraction_result=_module_only(file_path, content, detection.language),
            origin=origin,
            failure=f"{type(error).__name__}: {error}",
        )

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
        file.file_path: file
        for file in files
        if file.extraction_result is not None and file.failure is None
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


def analyze_commit(
    repository_path: str | Path,
    commit_reference: str,
) -> RepositoryAnalysisResult:
    """Analyze a verified historical commit without checking it out."""
    snapshot = load_commit_snapshot(repository_path, commit_reference)
    verification = snapshot.verification
    if verification is None:
        raise RepositoryAnalysisError(
            "snapshot verification",
            "The historical commit loader returned no verification metadata.",
        )
    provenance = {
        "base_ref": verification.commit_sha,
        "included_paths": [entry.path for entry in verification.tree_manifest],
        "blob_manifest": [
            entry.to_provenance_dict() for entry in verification.tree_manifest
        ],
        "excluded_paths": [],
        "deleted_paths": [],
    }
    return _analyze_snapshot(
        Path(repository_path),
        snapshot,
        snapshot_kind="committed",
        base_commit_hash=verification.commit_sha,
        snapshot_provenance=provenance,
        snapshot_verification=verification,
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
    snapshot_verification: CommitSnapshotMetadata | None = None,
) -> RepositoryAnalysisResult:
    verified_content = (
        snapshot.files if snapshot_verification is not None else {}
    )
    headers = detect_header_languages(snapshot.files)
    analyzed_files = tuple(
        _analyze_file(
            file_path,
            content,
            headers.get(file_path)
            or detect_language(
                file_path,
                content=verified_content.get(file_path),
            ),
        )
        for file_path, content in snapshot.files.items()
    )
    resolved_files = _link_files(analyzed_files, snapshot.files)

    analysis = RepositoryAnalysisResult(
        repository_path=repository_path,
        commit_hash=snapshot.commit_hash,
        files=resolved_files,
        snapshot_id=snapshot.snapshot_id,
        snapshot_kind=snapshot_kind,
        base_commit_hash=base_commit_hash,
        snapshot_provenance=snapshot_provenance,
        snapshot_verification=snapshot_verification,
    )
    if snapshot_verification is not None:
        completeness_status = (
            "incomplete" if analysis.incomplete_files else "complete"
        )
        analysis = replace(
            analysis,
            snapshot_verification=replace(
                snapshot_verification,
                completeness_status=completeness_status,
            ),
        )
    return analysis
