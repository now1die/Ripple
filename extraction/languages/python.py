"""Python, using the original extractor and resolver."""

from __future__ import annotations

from collections.abc import Mapping

from extraction.ast_extractor import ExtractionResult, extract_code_entities
from extraction.cross_file_resolver import resolve_cross_file_relationships
from extraction.languages.base import Project
from ingestion.parser import parse_source


class PythonAdapter:
    languages = frozenset({"python"})

    def extractor_name(self, language: str) -> str:
        return "tree-sitter-python"

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        return extract_code_entities(parse_source(content, language), file_path)

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        return dict(
            zip(results, resolve_cross_file_relationships(results.values()), strict=True)
        )
