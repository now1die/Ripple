"""Convert repository analysis results into a graph snapshot.

Only resolved relationships become facts. Unresolved and ambiguous ones become
``CandidateClaim`` nodes, so uncertain knowledge never looks like a fact.

Source text is not copied into the graph, because it can contain secrets.
Entities carry a hash of their source instead.
"""

from __future__ import annotations

import hashlib
import re
import sys
from collections import defaultdict
from pathlib import PurePosixPath

from extraction.ast_extractor import CodeEntity, Relationship
from knowledge_graph.entity_ids import file_uid, node_uid, validate_repository_name
from knowledge_graph.model import GraphEdge, GraphNode, GraphSnapshot, PropertyValue
from knowledge_graph.schema import ENTITY_LABELS
from ingestion.pipeline import RepositoryAnalysisResult

_EXTRACTOR = "tree-sitter-python"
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


def _entity_properties(entity: CodeEntity) -> dict[str, PropertyValue]:
    attributes = entity.attributes
    decorators = attributes.get("decorators") or []
    properties: dict[str, PropertyValue] = {
        "name": _text(entity.name),
        "qualified_name": _text(entity.qualified_name),
        "file_path": _text(entity.file_path),
        "start_line": entity.start_line,
        "end_line": entity.end_line,
        "source_hash": hashlib.sha256(entity.source_range).hexdigest(),
        "extractors": [_EXTRACTOR],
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


def build_snapshot(
    analysis: RepositoryAnalysisResult, repository: str
) -> GraphSnapshot:
    """Build the graph for one analyzed commit of ``repository``."""
    validate_repository_name(repository)
    nodes: dict[str, GraphNode] = {}
    # Repeated facts, such as two calls to one function, share an edge that
    # lists the lines where the fact was observed.
    edge_lines: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    claim_lines: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)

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
                "has_syntax_error": (
                    extraction.parse_status.has_error if extraction else None
                ),
                "extractors": ["git"],
            },
        )
        edge_lines[("CONTAINS", repository, uid_of_file)] = []
        if extraction is None:
            continue
        for entity in extraction.entities:
            uid = node_uid(repository, entity.id)
            nodes[uid] = GraphNode(
                uid, ENTITY_LABELS[entity.type], _entity_properties(entity)
            )
            edge_lines[("DEFINES", uid_of_file, uid)].append(entity.start_line)

    local_names = _local_top_level_names([file.file_path for file in analysis.files])
    for extraction in analysis.extraction_results:
        inherited: set[tuple[str, str]] = set()
        for relationship in extraction.relationships:
            source_uid = node_uid(repository, relationship.source_entity_id)
            line = relationship.start_line
            if relationship.type == "INHERITS":
                inherited.add(
                    (
                        relationship.source_entity_id,
                        relationship.attributes["base_name"],
                    )
                )

            if relationship.target_entity_id is not None:
                target_uid = node_uid(repository, relationship.target_entity_id)
                edge_lines[(relationship.type, source_uid, target_uid)].append(line)
                continue

            if relationship.type == "IMPORTS":
                module = _external_module(relationship, local_names)
                if module is not None:
                    target_uid = node_uid(repository, f"external:{module}")
                    nodes[target_uid] = GraphNode(
                        target_uid,
                        "ExternalModule",
                        {
                            "name": module,
                            "is_standard_library": module.split(".")[0]
                            in sys.stdlib_module_names,
                            "extractors": [_EXTRACTOR],
                        },
                    )
                    edge_lines[("IMPORTS", source_uid, target_uid)].append(line)
                    continue
                target = _import_target(relationship)
            else:
                attribute = (
                    "callable_name" if relationship.type == "CALLS" else "base_name"
                )
                target = _name_or_placeholder(relationship.attributes[attribute])
            claim_lines[
                (relationship.type, source_uid, target, relationship.resolution_status)
            ].append(line)

        # The extractor emits no relationship for bases it cannot resolve.
        for entity in extraction.entities:
            for base_name in entity.attributes.get("base_names", []):
                if (entity.id, base_name) not in inherited:
                    claim_lines[
                        (
                            "INHERITS",
                            node_uid(repository, entity.id),
                            _name_or_placeholder(base_name),
                            "unresolved",
                        )
                    ].append(entity.start_line)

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
                "extractors": [_EXTRACTOR],
            },
        )
        edge_lines[("ABOUT", uid, source_uid)] = []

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
                    "extractors": ["git" if source_uid == repository else _EXTRACTOR],
                },
            )
            for (edge_type, source_uid, target_uid), lines in edge_lines.items()
        ),
    )
