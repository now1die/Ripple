"""What every language adapter provides."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from extraction.ast_extractor import CodeEntity, ExtractionResult


@dataclass(frozen=True)
class Project:
    """What an adapter may need to know about the whole repository.

    ``contents`` has every tracked file, so that settings such as ``go.mod`` can be
    read. ``modules`` has the module entity of every analyzed file.
    """

    contents: Mapping[str, bytes] = field(default_factory=dict)
    modules: Mapping[str, CodeEntity] = field(default_factory=dict)


class LanguageAdapter(Protocol):
    languages: frozenset[str]

    def extractor_name(self, language: str) -> str:
        """Return the name recorded as the source of the extracted facts."""

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        """Extract one file. Links to other files are left unresolved."""

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        """Resolve the links between files, given and returned by file path."""
