"""Store graph snapshots in Neo4j with commit-based validity.

Commits of a repository are numbered 0, 1, 2... in the order they are stored.
Every node and edge has two lists of those numbers: ``valid_from`` and
``valid_to`` (exclusive). A fact is current when it has one more start than
end. A fact that disappears and later returns gains a second interval.

Other properties, such as line numbers, describe the most recent commit in
which the fact was present.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from neo4j import Driver, ManagedTransaction

from graph.model import GraphSnapshot
from graph.schema import BASE_LABEL, CONSTRAINTS

_BATCH_SIZE = 5000


class GraphStoreError(Exception):
    """Raised when a snapshot cannot be stored or read."""


@dataclass(frozen=True)
class StoredCommit:
    """A commit already in the graph and its position in the stored order."""

    commit_hash: str
    sequence: int


@dataclass(frozen=True)
class FactIds:
    """Identifiers of the nodes and edges valid at one commit."""

    nodes: frozenset[str]
    edges: frozenset[str]


def _batches(rows: list[dict[str, object]]) -> Iterator[list[dict[str, object]]]:
    for start in range(0, len(rows), _BATCH_SIZE):
        yield rows[start : start + _BATCH_SIZE]


def _upsert(variable: str) -> str:
    """Return the Cypher that refreshes a fact and reopens it if it was closed."""
    v = variable
    return (
        f"ON CREATE SET {v}.valid_from = [], {v}.valid_to = [] "
        f"SET {v}.valid_from = CASE WHEN size({v}.valid_from) = size({v}.valid_to) "
        f"THEN {v}.valid_from + $sequence ELSE {v}.valid_from END, "
        f"{v} += row.properties, {v}.repository = $repository, "
        f"{v}.schema_version = $schema_version, {v}.last_write = $write_id "
    )


def _valid_at(variable: str) -> str:
    v = variable
    return (
        f"any(i IN range(0, size({v}.valid_from) - 1) WHERE "
        f"{v}.valid_from[i] <= $sequence AND "
        f"(i >= size({v}.valid_to) OR $sequence < {v}.valid_to[i]))"
    )


class GraphStore:
    """Reads and writes versioned repository graphs."""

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
            return session.execute_read(self._latest_commit, repository)

    def write(
        self, snapshot: GraphSnapshot, expected_latest: StoredCommit | None
    ) -> StoredCommit:
        """Store a snapshot as the repository's current state.

        Facts missing from the snapshot are closed, not deleted. The write is
        one transaction, so a failure leaves the graph unchanged. It is refused
        if another writer has moved the repository on from ``expected_latest``.
        Writing the latest commit again updates it in place.
        """
        with self._driver.session(database=self._database) as session:
            return session.execute_write(self._write, snapshot, expected_latest)

    def facts_at(self, repository: str, commit_hash: str) -> FactIds:
        """Return the identifiers of all facts valid at a stored commit."""
        with self._driver.session(database=self._database) as session:
            return session.execute_read(self._facts_at, repository, commit_hash)

    @staticmethod
    def _latest_commit(
        transaction: ManagedTransaction, repository: str
    ) -> StoredCommit | None:
        record = transaction.run(
            "MATCH (:Repository {uid: $repository})-[:HAS_COMMIT]->(c:Commit) "
            "RETURN c.commit_hash AS commit_hash, c.sequence AS sequence "
            "ORDER BY sequence DESC LIMIT 1",
            repository=repository,
        ).single()
        if record is None:
            return None
        return StoredCommit(record["commit_hash"], record["sequence"])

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
        latest = cls._latest_commit(transaction, snapshot.repository)
        if latest != expected_latest:
            raise GraphStoreError(
                f"Repository {snapshot.repository!r} changed in the graph: "
                f"expected {expected_latest}, found {latest}."
            )

        if latest is None:
            stored = StoredCommit(snapshot.commit_hash, 0)
        elif latest.commit_hash == snapshot.commit_hash:
            stored = latest
        else:
            stored = StoredCommit(snapshot.commit_hash, latest.sequence + 1)

        parameters = {
            "repository": snapshot.repository,
            "sequence": stored.sequence,
            "schema_version": snapshot.schema_version,
            "write_id": write_id,
        }
        # CREATE, not MERGE: storing an older commit again must fail.
        if stored != latest:
            transaction.run(
                "MATCH (r:Repository {uid: $repository}) "
                "CREATE (r)-[:HAS_COMMIT]->(:Commit {"
                "uid: $repository + '|commit:' + $commit_hash, "
                "repository: $repository, commit_hash: $commit_hash, "
                "sequence: $sequence, schema_version: $schema_version})",
                parameters,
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
        for match in (
            f"MATCH (f:{BASE_LABEL} {{repository: $repository}})",
            # Every edge points at a versioned node of the same repository.
            f"MATCH ()-[f]->(:{BASE_LABEL} {{repository: $repository}})",
        ):
            transaction.run(
                f"{match} WHERE f.last_write <> $write_id "
                "AND size(f.valid_from) > size(f.valid_to) "
                "SET f.valid_to = f.valid_to + $sequence",
                parameters,
            ).consume()

    @staticmethod
    def _facts_at(
        transaction: ManagedTransaction, repository: str, commit_hash: str
    ) -> FactIds:
        commit = transaction.run(
            "MATCH (c:Commit {uid: $uid}) RETURN c.sequence AS sequence",
            uid=f"{repository}|commit:{commit_hash}",
        ).single()
        if commit is None:
            raise GraphStoreError(
                f"Commit {commit_hash!r} of {repository!r} is not in the graph."
            )

        def read(match: str) -> frozenset[str]:
            records: Iterable = transaction.run(
                f"{match} WHERE {_valid_at('f')} RETURN f.uid AS uid",
                repository=repository,
                sequence=commit["sequence"],
            )
            return frozenset(record["uid"] for record in records)

        return FactIds(
            nodes=read(f"MATCH (f:{BASE_LABEL} {{repository: $repository}})"),
            edges=read(f"MATCH ()-[f]->(:{BASE_LABEL} {{repository: $repository}})"),
        )
