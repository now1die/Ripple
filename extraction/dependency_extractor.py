"""Module-level DEPENDS_ON facts, built from the resolved imports of the pipeline."""

from __future__ import annotations

from collections import defaultdict

from extraction.ast_extractor import CodeEntity
from knowledge_graph.entity_ids import node_uid
from knowledge_graph.model import GraphEdge, GraphSnapshot
from knowledge_graph.normalization import external_module_uid

EXTRACTOR = "dependency-extractor"


def build_dependency_edges(analysis, snapshot: GraphSnapshot) -> list[GraphEdge]:
    """Return DEPENDS_ON edges: module -> module (inside the repo) and
    module -> ExternalModule (outside the repo).

    Only imports that Person 1's resolver marked as resolved, and external
    imports that already exist as nodes in the snapshot, are used. Nothing is guessed.
    """
    repository = snapshot.repository
    known_uids = {node.uid for node in snapshot.nodes}
    entities: dict[str, CodeEntity] = {}
    module_of_file: dict[str, CodeEntity] = {}
    for extraction in analysis.extraction_results:
        for entity in extraction.entities:
            entities[entity.id] = entity
            if entity.type == "module":
                module_of_file[entity.file_path] = entity

    lines: dict[tuple[str, str], set[int]] = defaultdict(set)
    for extraction in analysis.extraction_results:
        for rel in extraction.relationships:
            if rel.type != "IMPORTS":
                continue
            source = entities.get(rel.source_entity_id)
            if source is None or source.file_path not in module_of_file:
                continue
            source_module = module_of_file[source.file_path]
            if rel.target_entity_id is not None:
                target = entities.get(rel.target_entity_id)
                if target is None or target.file_path == source.file_path:
                    continue
                target_module = module_of_file.get(target.file_path)
                if target_module is None:
                    continue
                key = (source_module.id, target_module.id)
            else:
                external_uid = external_module_uid(repository, rel)
                if external_uid not in known_uids:
                    continue
                key = (source_module.id, external_uid.removeprefix(f"{repository}|"))
            lines[key].add(rel.start_line)

    edges = []
    for (source_key, target_key), found in sorted(lines.items()):
        source_uid = node_uid(repository, source_key)
        target_uid = node_uid(repository, target_key)
        if source_uid == target_uid or target_uid not in known_uids:
            continue
        edges.append(
            GraphEdge(
                "DEPENDS_ON",
                source_uid,
                target_uid,
                {
                    "lines": sorted(found),
                    "extractors": [EXTRACTOR],
                    "collection": "dependencies",
                },
            )
        )
    return edges
