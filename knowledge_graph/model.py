"""The data contract between extraction and graph storage."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal

from knowledge_graph.entity_ids import commit_uid, edge_uid
from knowledge_graph.schema import (
    COLLECTION_NAMES,
    COLLECTION_STATUSES,
    DEFAULT_COLLECTION_STATUSES,
    EDGE_TYPES,
    NODE_LABELS,
    RESERVED_PROPERTIES,
    SCHEMA_VERSION,
)

# Neo4j properties can only hold primitives and lists of primitives.
PropertyValue = str | int | float | bool | list[str] | list[int] | None
CollectionStatus = Literal["complete", "partial", "failed", "not_collected"]
SnapshotKind = Literal["committed", "isolated_worktree"]

# Lists that are combined when two extractors report the same fact.
_COMBINED_PROPERTIES = frozenset(
    {
        "lines",
        "extractors",
        "evidence_uids",
        "relationship_ids",
        "source_locations",
        "collections",
    }
)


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
    """Everything known about one repository at one immutable source snapshot.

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
    collection_statuses: dict[str, CollectionStatus] = field(
        default_factory=lambda: dict(DEFAULT_COLLECTION_STATUSES)
    )
    snapshot_id: str | None = None
    snapshot_kind: SnapshotKind = "committed"
    base_commit_hash: str | None = None

    def __post_init__(self) -> None:
        if self.snapshot_id is None:
            object.__setattr__(self, "snapshot_id", f"commit:{self.commit_hash}")
        if self.base_commit_hash is None:
            object.__setattr__(self, "base_commit_hash", self.commit_hash)
        if self.snapshot_kind not in {"committed", "isolated_worktree"}:
            raise ValueError(f"Unsupported snapshot kind {self.snapshot_kind!r}.")
        if self.snapshot_kind == "committed":
            if self.snapshot_id != f"commit:{self.commit_hash}":
                raise ValueError(
                    "Committed snapshot ID must match its commit hash."
                )
            if self.base_commit_hash != self.commit_hash:
                raise ValueError(
                    "A committed snapshot's base commit must match its commit hash."
                )
        elif (
            not isinstance(self.snapshot_id, str)
            or not self.snapshot_id.startswith("tree:")
            or self.base_commit_hash != self.commit_hash
        ):
            raise ValueError(
                "An isolated worktree snapshot requires a tree ID and its base commit."
            )

        if set(self.collection_statuses) != COLLECTION_NAMES:
            raise ValueError(
                "Collection statuses must specify exactly "
                f"{sorted(COLLECTION_NAMES)}."
            )
        for name, status in self.collection_statuses.items():
            if status not in COLLECTION_STATUSES:
                raise ValueError(
                    f"Unsupported status {status!r} for collection {name!r}."
                )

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
        collection = properties.get("collection")
        if collection is not None and (
            not isinstance(collection, str) or collection not in COLLECTION_NAMES
        ):
            raise ValueError(
                f"Unknown collection {collection!r} on {uid!r}."
            )
        collections = properties.get("collections")
        if collections is not None and (
            not isinstance(collections, list)
            or not collections
            or any(
                not isinstance(name, str) or name not in COLLECTION_NAMES
                for name in collections
            )
        ):
            raise ValueError(f"Invalid collections on {uid!r}.")

    def with_facts(
        self,
        nodes: Iterable[GraphNode] = (),
        edges: Iterable[GraphEdge] = (),
        collection_statuses: Mapping[str, CollectionStatus] | None = None,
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
        statuses = dict(self.collection_statuses)
        if collection_statuses is not None:
            unknown = set(collection_statuses) - COLLECTION_NAMES
            if unknown:
                raise ValueError(
                    f"Unknown collections: {sorted(unknown)}."
                )
            for name, status in collection_statuses.items():
                if status not in COLLECTION_STATUSES:
                    raise ValueError(
                        f"Unsupported status {status!r} for collection {name!r}."
                    )
                if status != "not_collected":
                    statuses[name] = status

        return replace(
            self,
            nodes=tuple(merged_nodes.values()),
            edges=tuple(merged_edges.values()),
            collection_statuses=statuses,
        )

    def with_facts_from_dict(self, data: Mapping[str, object]) -> GraphSnapshot:
        """Add facts exported by another extractor in the ``to_dict`` format."""
        try:
            if self.snapshot_kind == "isolated_worktree" and not {
                "snapshot_id",
                "snapshot_kind",
                "base_commit_hash",
            }.issubset(data):
                raise ValueError(
                    "Facts for an isolated worktree snapshot must identify "
                    "the same snapshot."
                )
            for key, expected in (
                ("schema_version", self.schema_version),
                ("repository", self.repository),
                ("commit_hash", self.commit_hash),
            ):
                if data[key] != expected:
                    raise ValueError(
                        f"Facts have {key} {data[key]!r}, expected {expected!r}."
                    )
            for key, expected in (
                ("snapshot_id", self.snapshot_id),
                ("snapshot_kind", self.snapshot_kind),
                ("base_commit_hash", self.base_commit_hash),
            ):
                if key in data and data[key] != expected:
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
            collection_statuses = data.get("collection_statuses")
            if collection_statuses is not None and not isinstance(
                collection_statuses, Mapping
            ):
                raise ValueError("Facts have invalid collection statuses.")
            return self.with_facts(nodes, edges, collection_statuses)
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
            "snapshot_id": self.snapshot_id,
            "snapshot_kind": self.snapshot_kind,
            "base_commit_hash": self.base_commit_hash,
            "collection_statuses": dict(sorted(self.collection_statuses.items())),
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
