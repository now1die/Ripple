"""Helpers for testing the language adapters without a Git repository."""

from __future__ import annotations

from textwrap import dedent

from extraction.ast_extractor import CodeEntity, ExtractionResult, Relationship
from extraction.languages import ADAPTERS, Project, adapter_for
from ingestion.language_detector import detect_language
from ingestion.pipeline import detect_header_languages


class Analysis:
    """The linked files, with lookups by readable names."""

    def __init__(self, results: dict[str, ExtractionResult]) -> None:
        self.results = results
        self.entities: dict[str, CodeEntity] = {
            entity.id: entity for result in results.values() for entity in result.entities
        }

    def label(self, entity_id: str | None) -> str | None:
        """Return ``path::Name.inside.file``, or only the path for a whole file."""
        if entity_id is None:
            return None
        entity = self.entities[entity_id]
        module = self.results[entity.file_path].entities[0]
        if entity is module:
            return entity.file_path
        name = entity.qualified_name.removeprefix(f"{module.qualified_name}.")
        return f"{entity.file_path}::{name}"

    def relationships(self, path: str, kind: str) -> list[Relationship]:
        return [item for item in self.results[path].relationships if item.type == kind]

    def calls(self, path: str) -> dict[str, str | None]:
        """Return called name -> target, or the status if there is no target."""
        return {
            item.attributes["callable_name"]: self.label(item.target_entity_id)
            or item.resolution_status
            for item in self.relationships(path, "CALLS")
        }

    def imports(self, path: str) -> dict[str, str]:
        found = {}
        for item in self.relationships(path, "IMPORTS"):
            name = item.attributes["imported_module"]
            if symbol := item.attributes["imported_symbol"]:
                name += f":{symbol}"
            external = item.attributes.get("external_module")
            found[name] = self.label(item.target_entity_id) or (
                f"external {external}" if external else item.resolution_status
            )
        return found

    def bases(self, path: str) -> dict[str, str]:
        return {
            f"{self.label(item.source_entity_id).split('::')[1]} < "
            f"{item.attributes['base_name']}": self.label(item.target_entity_id)
            or item.resolution_status
            for item in self.relationships(path, "INHERITS")
        }

    def kinds(self, path: str) -> dict[str, str]:
        """Return name -> "type kind" for everything declared in a file."""
        return {
            self.label(entity.id).split("::")[1]: f"{entity.type} {entity.attributes['kind']}"
            for entity in self.results[path].entities[1:]
        }

    def tests(self, path: str) -> set[str]:
        return {
            self.label(entity.id).split("::")[1]
            for entity in self.results[path].entities
            if entity.attributes.get("is_test")
        }


def analyze(files: dict[str, str]) -> Analysis:
    contents = {path: dedent(source).encode() for path, source in files.items()}
    languages = {path: detect_language(path) for path in contents}
    languages |= detect_header_languages(contents)
    extracted = {}
    for path, content in contents.items():
        language = languages[path].language
        if adapter := adapter_for(language):
            extracted[path] = adapter.extract(content, path, language)
    project = Project(
        contents, {path: result.entities[0] for path, result in extracted.items()}
    )
    linked: dict[str, ExtractionResult] = {}
    for adapter in ADAPTERS:
        own = {
            path: result
            for path, result in extracted.items()
            if result.parse_status.language in adapter.languages
        }
        if own:
            linked |= adapter.link(own, project)
    return Analysis(linked)
