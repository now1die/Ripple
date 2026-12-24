"""The data contract between repository analysis and graph storage."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace

from graph.schema import EDGE_TYPES, NODE_LABELS, SCHEMA_VERSION, edge_uid

# Neo4j properties can only hold primitives and lists of primitives.
PropertyValue = str | int | float | bool | list[str] | list[int] | None


@dataclass(frozen=True)
class GraphNode:
    """A node to store. ``uid`` must stay the same from commit to commit."""

    uid: str
    label: str
    properties: dict[str, PropertyValue] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphEdge:
    """A fact linking two nodes. There is one edge per type and node pair."""

    type: str
    source_uid: str
    target_uid: str
    properties: dict[str, PropertyValue] = field(default_factory=dict)

    @property
    def uid(self) -> str:
        return edge_uid(self.type, self.source_uid, self.target_uid)


@dataclass(frozen=True)
class GraphSnapshot:
    """Everything known about one repository at one commit.

    Construction fails on unknown labels or types, duplicate identifiers and
    edges with missing endpoints, so a stored snapshot is always consistent.
    The repository itself is an implicit node, usable as an edge source.
    """

    repository: str
    commit_hash: str
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        node_uids: set[str] = set()
        for node in self.nodes:
            if node.label not in NODE_LABELS:
                raise ValueError(f"Unknown node label {node.label!r}.")
            if not node.uid.startswith(f"{self.repository}|"):
                raise ValueError(
                    f"Node {node.uid!r} is not prefixed with its repository."
                )
            if node.uid in node_uids:
                raise ValueError(f"Duplicate node {node.uid!r}.")
            node_uids.add(node.uid)

        edge_uids: set[str] = set()
        for edge in self.edges:
            if edge.type not in EDGE_TYPES:
                raise ValueError(f"Unknown edge type {edge.type!r}.")
            if (
                edge.source_uid not in node_uids
                and edge.source_uid != self.repository
            ) or edge.target_uid not in node_uids:
                raise ValueError(f"Edge {edge.uid!r} has a missing endpoint.")
            if edge.uid in edge_uids:
                raise ValueError(f"Duplicate edge {edge.uid!r}.")
            edge_uids.add(edge.uid)

    def with_facts(
        self,
        nodes: Iterable[GraphNode] = (),
        edges: Iterable[GraphEdge] = (),
    ) -> GraphSnapshot:
        """Return a snapshot with extra facts, such as tests and evidence."""
        return replace(
            self,
            nodes=(*self.nodes, *nodes),
            edges=(*self.edges, *edges),
        )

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
