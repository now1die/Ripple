"""Convert repository analysis results into a graph snapshot.

Only resolved relationships become facts. Unresolved and ambiguous ones become
``CandidateClaim`` nodes, so uncertain knowledge never looks like a fact.

Source text is not copied into the graph, because it can contain secrets.
Entities carry a hash of their source instead.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import PurePosixPath

from extraction.ast_extractor import CodeEntity, Relationship
from extraction.languages import adapter_for
from knowledge_graph.entity_ids import file_uid, node_uid, validate_repository_name
from knowledge_graph.model import GraphEdge, GraphNode, GraphSnapshot, PropertyValue
from knowledge_graph.schema import ENTITY_LABELS
from ingestion.pipeline import RepositoryAnalysisResult

_DOTTED_NAME = re.compile(r"[^\W\d]\w*(\.[^\W\d]\w*)*")
_EXPRESSION = "<expression>"


def _text(value: str) -> str:
    """Escape undecodable file name bytes, which UTF-8 cannot represent."""
    return value.encode("utf-8", "backslashreplace").decode("utf-8")


def _name_or_placeholder(value: object) -> str:
    """Return a dotted name, hiding expressions that may embed literals."""
    if isinstance(value, str) and _DOTTED_NAME.fullmatch(value):
        return value
    return _EXPRESSION


def _extractor_name(language: str) -> str:
    adapter = adapter_for(language)
    if adapter is None:
        raise ValueError(f"No adapter for language {language!r}.")
    return adapter.extractor_name(language)


def _entity_properties(entity: CodeEntity, language: str) -> dict[str, PropertyValue]:
    attributes = entity.attributes
    decorators = attributes.get("decorators") or []
    properties: dict[str, PropertyValue] = {
        "name": _text(entity.name),
        "qualified_name": _text(entity.qualified_name),
        "file_path": _text(entity.file_path),
        "language": language,
        # What the language calls it, such as "interface" for a Class node.
        "kind": attributes.get("kind") or entity.type,
        "start_line": entity.start_line,
        "end_line": entity.end_line,
        "start_column": entity.start_column,
        "end_column": entity.end_column,
        "source_hash": hashlib.sha256(entity.source_range).hexdigest(),
        "extractors": [_extractor_name(language)],
        "collection": "code",
    }
    if entity.type != "module":
        properties["decorators"] = [
            _name_or_placeholder(decorator["name"]) for decorator in decorators
        ]
    if entity.type == "class":
        properties["base_names"] = [
            _name_or_placeholder(name) for name in attributes.get("base_names", [])
        ]
    if entity.type in {"function", "method"}:
        properties["is_async"] = attributes["is_async"]
        properties["is_pytest_fixture"] = attributes["is_pytest_fixture"]
        properties["is_parameterized_test"] = attributes["is_parameterized_test"]
        properties["parameter_count"] = len(attributes["parameters"])
    return properties


def external_module_uid(repository: str, relationship: Relationship) -> str:
    """Return the identifier of the module outside the repository that is imported.

    Languages other than Python include their ecosystem, because npm and Python
    packages can have the same name.
    """
    attributes = relationship.attributes
    if module := attributes.get("external_module"):
        return node_uid(repository, f"external:{attributes['ecosystem']}:{module}")
    return node_uid(repository, f"external:{attributes.get('imported_module')}")


def _import_target(relationship: Relationship) -> str:
    attributes = relationship.attributes
    module = "." * attributes["relative_level"] + (attributes["imported_module"] or "")
    symbol = attributes["imported_symbol"]
    return f"{module}:{symbol}" if symbol else module


def _local_top_level_names(file_paths: list[str]) -> set[str]:
    """Return every name that an absolute import could find in the repository.

    All directory levels count, so ``src/pkg/a.py`` makes ``pkg`` local.
    """
    names: set[str] = set()
    for file_path in file_paths:
        path = PurePosixPath(file_path)
        if path.suffix.casefold() in {".py", ".pyw"}:
            names.update(path.parts[:-1])
            names.add(path.stem)
    return names


def _external_module(relationship: Relationship, local_names: set[str]) -> str | None:
    """Return the module name if an import certainly leaves the repository."""
    module = relationship.attributes["imported_module"]
    if (
        relationship.resolution_status != "unresolved"
        or relationship.attributes["relative_level"]
        or not isinstance(module, str)
        or not _DOTTED_NAME.fullmatch(module)
        or module.split(".")[0] in local_names
    ):
        return None
    return module


def _source_location(relationship: Relationship) -> str:
    return json.dumps(
        {
            "relationship_id": relationship.id,
            "file_path": _text(relationship.file_path),
            "start_line": relationship.start_line,
            "end_line": relationship.end_line,
            "start_column": relationship.start_column,
            "end_column": relationship.end_column,
            "source_hash": hashlib.sha256(relationship.source_range).hexdigest(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def build_snapshot(
    analysis: RepositoryAnalysisResult, repository: str
) -> GraphSnapshot:
    """Build the graph for one analyzed commit of ``repository``."""
    validate_repository_name(repository)
    nodes: dict[str, GraphNode] = {}
    # Repeated facts, such as two calls to one function, share an edge that
    # lists the lines where the fact was observed.
    edge_lines: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    edge_relationships: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    edge_locations: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    claim_lines: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    claim_relationships: dict[
        tuple[str, str, str, str], list[str]
    ] = defaultdict(list)
    claim_locations: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
    # Node -> the extractor that its facts come from.
    extractor_of: dict[str, str] = {}

    for file in analysis.files:
        path = _text(file.file_path)
        uid_of_file = file_uid(repository, path)
        extraction = file.extraction_result
        nodes[uid_of_file] = GraphNode(
            uid_of_file,
            "File",
            {
                "name": PurePosixPath(path).name,
                "file_path": path,
                "language": file.detection.language,
                "category": file.detection.category,
                "format": file.detection.format,
                "origin": file.origin.origin,
                "origin_reason": file.origin.reason,
                "has_syntax_error": (
                    extraction.parse_status.has_error if extraction else None
                ),
                "extractors": ["git"],
                "collection": "code",
            },
        )
        edge_lines[("CONTAINS", repository, uid_of_file)] = []
        if extraction is None:
            continue
        language = extraction.parse_status.language
        extractor_of[uid_of_file] = _extractor_name(language)
        for entity in extraction.entities:
            uid = node_uid(repository, entity.id)
            nodes[uid] = GraphNode(
                uid, ENTITY_LABELS[entity.type], _entity_properties(entity, language)
            )
            extractor_of[uid] = extractor_of[uid_of_file]
            edge_key = ("DEFINES", uid_of_file, uid)
            edge_lines[edge_key].append(entity.start_line)

    local_names = _local_top_level_names([file.file_path for file in analysis.files])
    for extraction in analysis.extraction_results:
        is_python = extraction.parse_status.language == "python"
        for relationship in extraction.relationships:
            source_uid = node_uid(repository, relationship.source_entity_id)
            line = relationship.start_line
            source_location = _source_location(relationship)
            if relationship.target_entity_id is not None:
                target_uid = node_uid(repository, relationship.target_entity_id)
                edge_key = (relationship.type, source_uid, target_uid)
                edge_lines[edge_key].append(line)
                edge_relationships[edge_key].append(relationship.id)
                edge_locations[edge_key].append(source_location)
                continue

            if relationship.type == "IMPORTS":
                if is_python:
                    module = _external_module(relationship, local_names)
                    details: dict[str, PropertyValue] = {
                        "ecosystem": "python",
                        "is_standard_library": (
                            module.split(".")[0] in sys.stdlib_module_names
                            if module is not None
                            else None
                        ),
                    }
                else:
                    module = relationship.attributes.get("external_module")
                    details = {
                        "ecosystem": relationship.attributes.get("ecosystem"),
                        "is_standard_library": relationship.attributes.get(
                            "is_standard_library"
                        ),
                    }
                if module is not None:
                    target_uid = external_module_uid(repository, relationship)
                    nodes[target_uid] = GraphNode(
                        target_uid,
                        "ExternalModule",
                        {
                            "name": module,
                            **details,
                            "extractors": [extractor_of[source_uid]],
                            "collection": "code",
                        },
                    )
                    edge_key = ("IMPORTS", source_uid, target_uid)
                    edge_lines[edge_key].append(line)
                    edge_relationships[edge_key].append(relationship.id)
                    edge_locations[edge_key].append(source_location)
                    continue
                target = _import_target(relationship)
            elif relationship.type == "CALLS" and not is_python:
                # The path has only names in it, so it cannot contain literals.
                target = relationship.attributes["target_path"] or _EXPRESSION
            else:
                attribute = (
                    "callable_name" if relationship.type == "CALLS" else "base_name"
                )
                target = _name_or_placeholder(relationship.attributes[attribute])
            claim_lines[
                (relationship.type, source_uid, target, relationship.resolution_status)
            ].append(line)
            claim_key = (
                relationship.type,
                source_uid,
                target,
                relationship.resolution_status,
            )
            claim_relationships[claim_key].append(relationship.id)
            claim_locations[claim_key].append(source_location)

    for (claim_type, source_uid, target, status), lines in claim_lines.items():
        digest = hashlib.sha256(
            "\0".join((claim_type, source_uid, target, status)).encode("utf-8")
        ).hexdigest()
        uid = node_uid(repository, f"claim:{digest}")
        nodes[uid] = GraphNode(
            uid,
            "CandidateClaim",
            {
                "claim_type": claim_type,
                "target_name": target,
                "status": status,
                "lines": sorted(lines),
                "file_path": nodes[source_uid].properties["file_path"],
                "extractors": [extractor_of[source_uid]],
                "collection": "code",
                "relationship_ids": sorted(claim_relationships[
                    (claim_type, source_uid, target, status)
                ]),
                "source_locations": sorted(claim_locations[
                    (claim_type, source_uid, target, status)
                ]),
            },
        )
        extractor_of[uid] = extractor_of[source_uid]
        edge_lines[("ABOUT", uid, source_uid)] = []

    incomplete_files = sorted({_text(path) for path in analysis.incomplete_files})
    return GraphSnapshot(
        repository=repository,
        commit_hash=analysis.commit_hash,
        nodes=tuple(nodes.values()),
        edges=tuple(
            GraphEdge(
                edge_type,
                source_uid,
                target_uid,
                {
                    # The fact was observed in the file of its source node.
                    "file_path": nodes[
                        target_uid if source_uid == repository else source_uid
                    ].properties["file_path"],
                    "lines": sorted(lines),
                    "extractors": [
                        "git" if source_uid == repository else extractor_of[source_uid]
                    ],
                    "collection": "code",
                    "relationship_ids": sorted(
                        edge_relationships[(edge_type, source_uid, target_uid)]
                    ),
                    "source_locations": sorted(
                        edge_locations[(edge_type, source_uid, target_uid)]
                    ),
                },
            )
            for (edge_type, source_uid, target_uid), lines in edge_lines.items()
        ),
        collection_statuses={
            "code": "partial" if incomplete_files else "complete",
            "dependencies": "not_collected",
            "tests": "not_collected",
            "test_results": "not_collected",
            "coverage": "not_collected",
            "history": "not_collected",
            "evidence": "not_collected",
        },
        snapshot_id=analysis.snapshot_id or f"commit:{analysis.commit_hash}",
        snapshot_kind=analysis.snapshot_kind,
        base_commit_hash=analysis.base_commit_hash or analysis.commit_hash,
        incomplete_files={"code": incomplete_files} if incomplete_files else {},
    )
