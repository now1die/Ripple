"""Questions about a repository's graph.

Queries describe the latest stored commit unless a commit hash is given. Line
numbers always come from the latest commit in which a fact was present.
"""

from __future__ import annotations

from typing import Any

from neo4j import Driver, ManagedTransaction

from knowledge_graph.schema import BASE_LABEL, EDGE_TYPES, NODE_LABELS
from knowledge_graph.versioning import GraphStoreError, find_commit, valid_at

_INTERNAL_PROPERTIES = ("last_write", "last_seen", "valid_from", "valid_to")


def _node(properties: dict[str, Any], labels: list[str]) -> dict[str, Any]:
    result = {k: v for k, v in properties.items() if k not in _INTERNAL_PROPERTIES}
    result["label"] = next(label for label in labels if label != BASE_LABEL)
    return result


class GraphQueries:
    """Read-only queries on stored graphs."""

    def __init__(self, driver: Driver, database: str | None = None) -> None:
        self._driver = driver
        self._database = database

    def find(
        self,
        repository: str,
        name: str | None = None,
        label: str | None = None,
        commit_hash: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return nodes by name, qualified name or file path, and by label."""
        if label is not None and label not in NODE_LABELS:
            raise ValueError(f"Unknown node label {label!r}.")
        return self._nodes(
            f"MATCH (n:{BASE_LABEL} {{repository: $repository}}) "
            f"WHERE {valid_at('n')} "
            "AND ($label IS NULL OR $label IN labels(n)) "
            "AND ($name IS NULL OR $name IN [n.name, n.qualified_name, n.file_path]) ",
            repository,
            commit_hash,
            name=name,
            label=label,
        )

    def related(
        self,
        repository: str,
        uid: str,
        edge_type: str,
        *,
        incoming: bool = False,
        commit_hash: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return the nodes linked to ``uid`` by one type of edge.

        For example, incoming ``CALLS`` gives a function's callers, and incoming
        ``TESTS`` the tests that cover it.
        """
        if edge_type not in EDGE_TYPES:
            raise ValueError(f"Unknown edge type {edge_type!r}.")
        edge = f"-[e:{edge_type}]-"
        pattern = f"<{edge}" if incoming else f"{edge}>"
        start = "Repository" if uid == repository else BASE_LABEL
        return self._nodes(
            f"MATCH (:{start} {{uid: $uid}}){pattern}(n:{BASE_LABEL}) "
            f"WHERE {valid_at('e')} ",
            repository,
            commit_hash,
            uid=uid,
        )

    def provenance(
        self, repository: str, edge_type: str, source_uid: str, target_uid: str
    ) -> dict[str, Any]:
        """Trace a fact to its source, commits, extractors and evidence.

        ``file_path`` and ``lines`` are correct at ``last_seen_commit``.
        ``valid`` lists ``[first commit, commit it was gone by or None]`` pairs.
        """
        if edge_type not in EDGE_TYPES:
            raise ValueError(f"Unknown edge type {edge_type!r}.")
        source = "Repository" if source_uid == repository else BASE_LABEL
        with self._driver.session(database=self._database) as session:
            record = session.execute_read(
                lambda transaction: transaction.run(
                    f"MATCH (:{source} {{uid: $source_uid}})-[e:{edge_type}]->"
                    f"(:{BASE_LABEL} {{uid: $target_uid}}) "
                    "MATCH (:Repository {uid: $repository})-[:HAS_COMMIT]->(c) "
                    "WITH e, c ORDER BY c.sequence "
                    "WITH e, collect(c.commit_hash) AS commits "
                    f"RETURN e AS edge, commits, COLLECT {{ MATCH (v:{BASE_LABEL}) "
                    "WHERE v.uid IN e.evidence_uids RETURN v } AS evidence",
                    repository=repository,
                    source_uid=source_uid,
                    target_uid=target_uid,
                ).single()
            )
        if record is None:
            raise GraphStoreError(
                f"No {edge_type} edge from {source_uid!r} to {target_uid!r}."
            )
        edge, commits = record["edge"], record["commits"]
        ends = [commits[i] for i in edge["valid_to"]]
        ends += [None] * (len(edge["valid_from"]) - len(ends))
        return {
            "file_path": edge.get("file_path"),
            "lines": edge.get("lines"),
            "relationship_ids": edge.get("relationship_ids"),
            "source_locations": edge.get("source_locations"),
            "extractors": edge.get("extractors"),
            "last_seen_commit": commits[edge["last_seen"]],
            "valid": [
                [commits[start], end] for start, end in zip(edge["valid_from"], ends)
            ],
            "evidence": [_node(dict(v), list(v.labels)) for v in record["evidence"]],
        }

    def _nodes(
        self, match: str, repository: str, commit_hash: str | None, **parameters: Any
    ) -> list[dict[str, Any]]:
        def read(transaction: ManagedTransaction) -> list[dict[str, Any]]:
            commit = find_commit(transaction, repository, commit_hash)
            records = transaction.run(
                f"{match} RETURN properties(n) AS properties, labels(n) AS labels "
                "ORDER BY n.file_path, n.start_line, n.uid",
                parameters,
                repository=repository,
                sequence=commit.sequence,
            )
            return [_node(r["properties"], r["labels"]) for r in records]

        with self._driver.session(database=self._database) as session:
            return session.execute_read(read)
