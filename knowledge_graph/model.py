"""The data contract between extraction and graph storage."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

from knowledge_graph.entity_ids import commit_uid, edge_uid
from knowledge_graph.schema import (
    EDGE_TYPES,
    NODE_LABELS,
    RESERVED_PROPERTIES,
    SCHEMA_VERSION,
)

# Neo4j properties can only hold primitives and lists of primitives.
PropertyValue = str | int | float | bool | list[str] | list[int] | None

# Lists that are combined when two extractors report the same fact.
_COMBINED_PROPERTIES = frozenset({"lines", "extractors", "evidence_uids"})


@dataclass(frozen=True)
class GraphNode:
    """A node to store. ``uid`` must stay the same from commit to commit."""

    uid: str
    label: str
    properties: dict[str, PropertyValue] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphEdge:
    """A fact linking two nodes. There is one edge per type and node pair.

    ``evidence_uids`` in the properties lists the Evidence nodes behind it.
    """

    type: str
    source_uid: str
    target_uid: str
    properties: dict[str, PropertyValue] = field(default_factory=dict)

    @property
    def uid(self) -> str:
        return edge_uid(self.type, self.source_uid, self.target_uid)


def _combine_properties(
    uid: str,
    first: Mapping[str, PropertyValue],
    second: Mapping[str, PropertyValue],
) -> dict[str, PropertyValue]:
    combined = dict(first)
    for key, value in second.items():
        existing = combined.get(key)
        if existing is None or existing == value:
            combined[key] = value
        elif key in _COMBINED_PROPERTIES and value is not None:
            combined[key] = sorted({*existing, *value})
        elif value is not None:
            raise ValueError(
                f"Conflicting values for {key!r} of {uid!r}: {existing!r} and {value!r}."
            )
    return combined


@dataclass(frozen=True)
class GraphSnapshot:
    """Everything known about one repository at one commit.

    Construction fails on unknown labels or types, duplicate identifiers and
    references to missing nodes, so a stored snapshot is always consistent.
    Edges may also start at the repository, or start or end at the snapshot's
    own commit, because the store creates those two nodes.
    """

    repository: str
    commit_hash: str
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        labels: dict[str, str] = {}
        for node in self.nodes:
            if node.label not in NODE_LABELS:
                raise ValueError(f"Unknown node label {node.label!r}.")
            if not node.uid.startswith(f"{self.repository}|"):
                raise ValueError(
                    f"Node {node.uid!r} is not prefixed with its repository."
                )
            if node.uid in labels:
                raise ValueError(f"Duplicate node {node.uid!r}.")
            self._check_properties(node.uid, node.properties)
            labels[node.uid] = node.label

        endpoints = {*labels, commit_uid(self.repository, self.commit_hash)}
        edge_uids: set[str] = set()
        for edge in self.edges:
            if edge.type not in EDGE_TYPES:
                raise ValueError(f"Unknown edge type {edge.type!r}.")
            if (
                edge.source_uid not in endpoints
                and edge.source_uid != self.repository
            ) or edge.target_uid not in endpoints:
                raise ValueError(f"Edge {edge.uid!r} has a missing endpoint.")
            if edge.uid in edge_uids:
                raise ValueError(f"Duplicate edge {edge.uid!r}.")
            self._check_properties(edge.uid, edge.properties)
            for evidence_uid in edge.properties.get("evidence_uids") or []:
                if labels.get(evidence_uid) != "Evidence":
                    raise ValueError(
                        f"Edge {edge.uid!r} cites missing evidence {evidence_uid!r}."
                    )
            edge_uids.add(edge.uid)

    @staticmethod
    def _check_properties(uid: str, properties: Mapping[str, PropertyValue]) -> None:
        reserved = RESERVED_PROPERTIES.intersection(properties)
        if reserved:
            raise ValueError(f"Reserved properties {sorted(reserved)} on {uid!r}.")

    def with_facts(
        self,
        nodes: Iterable[GraphNode] = (),
        edges: Iterable[GraphEdge] = (),
    ) -> GraphSnapshot:
        """Return a snapshot with extra facts, such as tests and evidence.

        A fact that is already present is combined with the existing one: lines,
        extractors and evidence are merged, and other values must agree.
        """
        merged_nodes = {node.uid: node for node in self.nodes}
        for node in nodes:
            existing = merged_nodes.get(node.uid)
            if existing is not None:
                if existing.label != node.label:
                    raise ValueError(
                        f"Conflicting labels for {node.uid!r}: "
                        f"{existing.label} and {node.label}."
                    )
                node = replace(
                    node,
                    properties=_combine_properties(
                        node.uid, existing.properties, node.properties
                    ),
                )
            merged_nodes[node.uid] = node

        merged_edges = {edge.uid: edge for edge in self.edges}
        for edge in edges:
            existing_edge = merged_edges.get(edge.uid)
            if existing_edge is not None:
                edge = replace(
                    edge,
                    properties=_combine_properties(
                        edge.uid, existing_edge.properties, edge.properties
                    ),
                )
            merged_edges[edge.uid] = edge
        return replace(
            self,
            nodes=tuple(merged_nodes.values()),
            edges=tuple(merged_edges.values()),
        )

    def with_facts_from_dict(self, data: Mapping[str, object]) -> GraphSnapshot:
        """Add facts exported by another extractor in the ``to_dict`` format."""
        try:
            for key, expected in (
                ("schema_version", self.schema_version),
                ("repository", self.repository),
                ("commit_hash", self.commit_hash),
            ):
                if data[key] != expected:
                    raise ValueError(
                        f"Facts have {key} {data[key]!r}, expected {expected!r}."
                    )
            nodes = [
                GraphNode(item["uid"], item["label"], item.get("properties", {}))
                for item in data.get("nodes", [])
            ]
            edges = [
                GraphEdge(
                    item["type"],
                    item["source_uid"],
                    item["target_uid"],
                    item.get("properties", {}),
                )
                for item in data.get("edges", [])
            ]
            return self.with_facts(nodes, edges)
        except KeyError as error:
            raise ValueError(f"Facts are missing the field {error}.") from error
        except (AttributeError, TypeError) as error:
            raise ValueError(f"Facts have an invalid structure: {error}") from error

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible representation of this snapshot."""
        return {
            "schema_version": self.schema_version,
            "repository": self.repository,
            "commit_hash": self.commit_hash,
            "nodes": [
                {"uid": node.uid, "label": node.label, "properties": node.properties}
                for node in self.nodes
            ],
            "edges": [
                {
                    "uid": edge.uid,
                    "type": edge.type,
                    "source_uid": edge.source_uid,
                    "target_uid": edge.target_uid,
                    "properties": edge.properties,
                }
                for edge in self.edges
            ],
        }
