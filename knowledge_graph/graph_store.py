"""Write graph snapshots to Neo4j."""

from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Iterator

from neo4j import Driver, ManagedTransaction

from knowledge_graph.entity_ids import commit_uid
from knowledge_graph.model import GraphSnapshot
from knowledge_graph.schema import (
    BASE_LABEL,
    CONSTRAINTS,
    EVENT_EDGE_TYPES,
    EVENT_LABELS,
)
from knowledge_graph.versioning import (
    GraphStoreError,
    StoredCommit,
    read_commits,
    refresh_validity,
)

_BATCH_SIZE = 5000


def _batches(rows: list[dict[str, object]]) -> Iterator[list[dict[str, object]]]:
    for start in range(0, len(rows), _BATCH_SIZE):
        yield rows[start : start + _BATCH_SIZE]


def _upsert(variable: str) -> str:
    """Return the Cypher that refreshes a fact and reopens it if it was closed."""
    v = variable
    return (
        f"ON CREATE SET {v}.valid_from = [], {v}.valid_to = [] "
        f"SET {refresh_validity(v)}, "
        f"{v} += row.properties, {v}.repository = $repository, "
        f"{v}.last_seen = $sequence, "
        f"{v}.schema_version = $schema_version, {v}.last_write = $write_id "
    )


class GraphStore:
    """Writes versioned repository graphs."""

    def __init__(self, driver: Driver, database: str | None = None) -> None:
        self._driver = driver
        self._database = database

    def create_constraints(self) -> None:
        """Create the uniqueness constraints and indexes if they are missing."""
        with self._driver.session(database=self._database) as session:
            for statement in CONSTRAINTS:
                session.run(statement).consume()

    def latest_commit(self, repository: str) -> StoredCommit | None:
        """Return the most recently stored commit of a repository."""
        with self._driver.session(database=self._database) as session:
            commits = session.execute_read(read_commits, repository)
        return commits[-1] if commits else None

    def write(
        self, snapshot: GraphSnapshot, expected_latest: StoredCommit | None
    ) -> StoredCommit:
        """Store a snapshot as the repository's current state.

        Facts missing from the snapshot are closed, not deleted, except that
        event facts such as commits and CI runs stay valid. The write is
        one transaction, so a failure leaves the graph unchanged. It is refused
        if another writer has moved the repository on from ``expected_latest``.
        Writing the latest commit again updates it in place.
        """
        with self._driver.session(database=self._database) as session:
            return session.execute_write(self._write, snapshot, expected_latest)

    @classmethod
    def _write(
        cls,
        transaction: ManagedTransaction,
        snapshot: GraphSnapshot,
        expected_latest: StoredCommit | None,
    ) -> StoredCommit:
        write_id = uuid.uuid4().hex
        # Setting a property locks the repository against concurrent writers.
        transaction.run(
            "MERGE (r:Repository {uid: $repository}) "
            "SET r.name = $repository, r.last_write = $write_id",
            repository=snapshot.repository,
            write_id=write_id,
        ).consume()
        commits = read_commits(transaction, snapshot.repository)
        latest = commits[-1] if commits else None
        if latest != expected_latest:
            raise GraphStoreError(
                f"Repository {snapshot.repository!r} changed in the graph: "
                f"expected {expected_latest}, found {latest}."
            )

        if latest is None:
            stored = StoredCommit(snapshot.commit_hash, 0)
        elif latest.commit_hash == snapshot.commit_hash:
            stored = latest
        elif any(c.commit_hash == snapshot.commit_hash for c in commits):
            raise GraphStoreError(
                f"Commit {snapshot.commit_hash} is already stored and is not the "
                f"latest commit of {snapshot.repository!r}."
            )
        else:
            stored = StoredCommit(snapshot.commit_hash, latest.sequence + 1)

        parameters = {
            "repository": snapshot.repository,
            "sequence": stored.sequence,
            "schema_version": snapshot.schema_version,
            "write_id": write_id,
        }
        # The commit may already exist as part of an earlier snapshot's history.
        transaction.run(
            "MATCH (r:Repository {uid: $repository}) "
            f"MERGE (c:{BASE_LABEL} {{uid: $commit_uid}}) "
            "ON CREATE SET c.valid_from = [$sequence], c.valid_to = [] "
            "SET c:Commit, c.repository = $repository, c.commit_hash = $commit_hash, "
            "c.sequence = $sequence, c.last_seen = $sequence, "
            "c.schema_version = $schema_version, c.last_write = $write_id "
            "MERGE (r)-[:HAS_COMMIT]->(c)",
            parameters,
            commit_uid=commit_uid(snapshot.repository, snapshot.commit_hash),
            commit_hash=snapshot.commit_hash,
        ).consume()
        cls._write_nodes(transaction, snapshot, parameters)
        cls._write_edges(transaction, snapshot, parameters)
        cls._close_missing(transaction, parameters)
        return stored

    @staticmethod
    def _write_nodes(
        transaction: ManagedTransaction,
        snapshot: GraphSnapshot,
        parameters: dict[str, object],
    ) -> None:
        rows: dict[str, list[dict[str, object]]] = defaultdict(list)
        for node in snapshot.nodes:
            rows[node.label].append({"uid": node.uid, "properties": node.properties})
        # Labels cannot be query parameters. The snapshot has validated them.
        for label, label_rows in rows.items():
            for batch in _batches(label_rows):
                transaction.run(
                    f"UNWIND $rows AS row MERGE (n:{BASE_LABEL} {{uid: row.uid}}) "
                    f"{_upsert('n')} SET n:{label}",
                    parameters,
                    rows=batch,
                ).consume()

    @staticmethod
    def _write_edges(
        transaction: ManagedTransaction,
        snapshot: GraphSnapshot,
        parameters: dict[str, object],
    ) -> None:
        rows: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
        for edge in snapshot.edges:
            source_label = (
                "Repository"
                if edge.source_uid == snapshot.repository
                else BASE_LABEL
            )
            rows[(edge.type, source_label)].append(
                {
                    "uid": edge.uid,
                    "source_uid": edge.source_uid,
                    "target_uid": edge.target_uid,
                    "properties": edge.properties,
                }
            )
        for (edge_type, source_label), type_rows in rows.items():
            for batch in _batches(type_rows):
                record = transaction.run(
                    "UNWIND $rows AS row "
                    f"MATCH (a:{source_label} {{uid: row.source_uid}}) "
                    f"MATCH (b:{BASE_LABEL} {{uid: row.target_uid}}) "
                    f"MERGE (a)-[e:{edge_type} {{uid: row.uid}}]->(b) "
                    f"{_upsert('e')} RETURN count(e) AS written",
                    parameters,
                    rows=batch,
                ).single(strict=True)
                if record["written"] != len(batch):
                    raise GraphStoreError(
                        f"Wrote {record['written']} of {len(batch)} {edge_type} edges."
                    )

    @staticmethod
    def _close_missing(
        transaction: ManagedTransaction, parameters: dict[str, object]
    ) -> None:
        for match, is_event in (
            (
                f"MATCH (f:{BASE_LABEL} {{repository: $repository}})",
                "any(label IN labels(f) WHERE label IN $event_types)",
            ),
            # Every edge points at a versioned node of the same repository.
            (
                f"MATCH ()-[f]->(:{BASE_LABEL} {{repository: $repository}})",
                "type(f) IN $event_types",
            ),
        ):
            transaction.run(
                f"{match} WHERE f.last_write <> $write_id AND NOT {is_event} "
                "AND size(f.valid_from) > size(f.valid_to) "
                "SET f.valid_to = f.valid_to + $sequence",
                parameters,
                event_types=[*EVENT_LABELS, *EVENT_EDGE_TYPES],
            ).consume()
