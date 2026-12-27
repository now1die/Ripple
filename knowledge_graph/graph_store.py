"""Write graph snapshots to Neo4j."""

from __future__ import annotations

import re
import uuid
from collections import defaultdict
from collections.abc import Iterator

from neo4j import Driver, ManagedTransaction

from knowledge_graph.entity_ids import commit_uid
from knowledge_graph.model import GraphSnapshot, uncollected_facts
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


def _version_order(version: str) -> tuple[int, ...]:
    """Return a key that sorts "1.10" after "1.9"."""
    return tuple(int(part) for part in re.findall(r"\d+", version))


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


def _unresolved_key(claim_type: str, file_path: str) -> str:
    return f"{claim_type}|{file_path}"


# Unresolved references that can explain why an edge of each type disappeared.
_EXPLAINING_CLAIMS = {
    "CALLS": ("CALLS",),
    "IMPORTS": ("IMPORTS",),
    "INHERITS": ("INHERITS",),
    "DEPENDS_ON": ("IMPORTS",),
    "TESTS": ("CALLS", "IMPORTS"),
}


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

        Facts missing from the snapshot are closed, not deleted, if the snapshot
        shows that they are gone: see ``_close_missing``. Event facts such as
        commits and CI runs stay valid. The write is
        one transaction, so a failure leaves the graph unchanged. It is refused
        if another writer has moved the repository on from ``expected_latest``.
        Writing the latest commit again updates it in place.
        """
        if snapshot.snapshot_kind != "committed":
            raise GraphStoreError(
                "Isolated worktree snapshots cannot be stored as committed "
                "repository history."
            )
        blocked = uncollected_facts(
            [*snapshot.nodes, *snapshot.edges], snapshot.collection_statuses
        )
        if blocked:
            uid, names = blocked[0]
            raise GraphStoreError(
                f"{len(blocked)} facts cannot be stored because their collections "
                f"are not complete or partial, such as {uid!r} ({', '.join(names)})."
            )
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

        cls._refuse_older_schema(transaction, snapshot)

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
            "collection_statuses": [
                f"{name}:{status}"
                for name, status in sorted(snapshot.collection_statuses.items())
            ],
            "complete_collections": [
                name
                for name, status in sorted(snapshot.collection_statuses.items())
                if status == "complete"
            ],
            "incomplete_files": {
                name: list(paths) for name, paths in snapshot.incomplete_files.items()
            },
        }
        # The commit may already exist as part of an earlier snapshot's history.
        transaction.run(
            "MATCH (r:Repository {uid: $repository}) "
            f"MERGE (c:{BASE_LABEL} {{uid: $commit_uid}}) "
            "ON CREATE SET c.valid_from = [$sequence], c.valid_to = [] "
            "SET c:Commit, c.repository = $repository, c.commit_hash = $commit_hash, "
            "c.sequence = $sequence, c.last_seen = $sequence, "
            "c.schema_version = $schema_version, c.last_write = $write_id, "
            "c.collection_statuses = $collection_statuses, "
            "c.incomplete_files = $incomplete_file_names "
            "MERGE (r)-[:HAS_COMMIT]->(c)",
            parameters,
            commit_uid=commit_uid(snapshot.repository, snapshot.commit_hash),
            commit_hash=snapshot.commit_hash,
            incomplete_file_names=sorted(
                {path for paths in snapshot.incomplete_files.values() for path in paths}
            ),
        ).consume()
        cls._write_nodes(transaction, snapshot, parameters)
        cls._write_edges(transaction, snapshot, parameters)
        cls._close_missing(transaction, parameters)
        return stored

    @staticmethod
    def _refuse_older_schema(
        transaction: ManagedTransaction, snapshot: GraphSnapshot
    ) -> None:
        """Refuse a snapshot from an older version of this program.

        That version may not know facts that a newer one stored, such as code in more
        languages, and would close them as if they had been deleted.
        """
        records = transaction.run(
            "MATCH (:Repository {uid: $repository})-[:HAS_COMMIT]->(c:Commit) "
            "RETURN collect(DISTINCT c.schema_version) AS versions",
            repository=snapshot.repository,
        ).single(strict=True)
        newest = max(records["versions"], key=_version_order, default=None)
        if newest and _version_order(newest) > _version_order(snapshot.schema_version):
            raise GraphStoreError(
                f"The graph of {snapshot.repository!r} was stored with schema version "
                f"{newest}, and this snapshot has the older {snapshot.schema_version}. "
                "Update this program and export the repository again."
            )

    @staticmethod
    def _write_nodes(
        transaction: ManagedTransaction,
        snapshot: GraphSnapshot,
        parameters: dict[str, object],
    ) -> None:
        rows: dict[str, list[dict[str, object]]] = defaultdict(list)
        for node in snapshot.nodes:
            if uncollected_facts([node], snapshot.collection_statuses):
                continue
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
            if uncollected_facts([edge], snapshot.collection_statuses):
                continue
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
    def _unresolved_since(
        transaction: ManagedTransaction, parameters: dict[str, object]
    ) -> dict[str, int]:
        """Return when each file last gained an unresolved reference, by type."""
        records = transaction.run(
            f"MATCH (c:{BASE_LABEL}:CandidateClaim {{repository: $repository}}) "
            "WHERE size(c.valid_from) > size(c.valid_to) "
            "RETURN c.claim_type AS type, c.file_path AS path, "
            "max(c.valid_from[-1]) AS since",
            parameters,
        )
        return {
            _unresolved_key(record["type"], record["path"]): record["since"]
            for record in records
        }

    @classmethod
    def _close_missing(
        cls, transaction: ManagedTransaction, parameters: dict[str, object]
    ) -> None:
        """Close open facts that this write did not contain, if they are gone.

        A collection shows that a fact is gone if it is complete, or if it is
        partial, lists its incomplete files, and the fact is not about one of
        them. All collections of the fact must show it.

        Code in an incomplete file can also hide links between other files, such
        as a call to a name that the file re-exports. The reference is then still
        there but unresolved, so an edge stays open if its file has gained an
        unresolved reference of that kind since the edge was last seen.
        """
        incomplete_files = parameters.get("incomplete_files") or {}
        # An edge cannot outlive its endpoints, even if its own collection was not
        # checked. Nodes are closed first, so their new state is visible here.
        endpoint_closed = (
            "any(n IN [a, b] WHERE size(n.valid_from) = size(n.valid_to))"
        )
        node_shown_gone = edge_shown_gone = "collection IN $complete_collections"
        extra: dict[str, object] = {}
        if incomplete_files:
            listed = "collection IN keys($incomplete_files) AND "
            # Nodes without a file, such as external modules, are handled last.
            node_shown_gone += (
                f" OR ({listed}f.file_path IS NOT NULL "
                "AND NOT f.file_path IN $incomplete_files[collection])"
            )
            edge_shown_gone += (
                f" OR ({listed}none(path IN [a.file_path, b.file_path, f.file_path] "
                "WHERE path IS NOT NULL AND path IN $incomplete_files[collection]) "
                "AND none(claim IN coalesce($explaining_claims[type(f)], []) WHERE "
                "coalesce($unresolved_since[claim + '|' + a.file_path], -1) "
                "> f.last_seen))"
            )
            extra = {
                "explaining_claims": {
                    edge_type: list(claims)
                    for edge_type, claims in _EXPLAINING_CLAIMS.items()
                },
                "unresolved_since": cls._unresolved_since(transaction, parameters),
            }
        for match, is_event, legacy_collection, must_close, shown_gone in (
            (
                f"MATCH (f:{BASE_LABEL} {{repository: $repository}})",
                "any(label IN labels(f) WHERE label IN $event_types)",
                "CASE WHEN 'Test' IN labels(f) THEN 'tests' "
                "WHEN 'CIRun' IN labels(f) THEN 'test_results' "
                "WHEN 'Commit' IN labels(f) OR 'Issue' IN labels(f) "
                "OR 'PullRequest' IN labels(f) THEN 'history' "
                "WHEN 'Evidence' IN labels(f) THEN 'evidence' "
                "ELSE 'code' END",
                "false",
                node_shown_gone,
            ),
            # Every edge points at a versioned node of the same repository.
            (
                f"MATCH (a)-[f]->(b:{BASE_LABEL} {{repository: $repository}})",
                "type(f) IN $event_types",
                "CASE WHEN type(f) = 'DEPENDS_ON' THEN 'dependencies' "
                "WHEN type(f) = 'TESTS' THEN 'tests' "
                "WHEN type(f) = 'OBSERVED_IN' THEN 'test_results' "
                "WHEN type(f) IN ['MODIFIES', 'FIXES', 'REFERENCES'] "
                "THEN 'history' "
                "WHEN type(f) = 'SUPPORTED_BY' THEN 'evidence' "
                "WHEN type(f) = 'ABOUT' AND 'Commit' IN labels(a) "
                "THEN 'history' ELSE 'code' END",
                endpoint_closed,
                edge_shown_gone,
            ),
        ):
            transaction.run(
                f"{match} WHERE f.last_write <> $write_id "
                f"AND ({must_close} OR all(collection IN CASE "
                "WHEN size(coalesce(f.collections, [])) > 0 THEN f.collections "
                f"ELSE [coalesce(f.collection, {legacy_collection})] END "
                f"WHERE {shown_gone})) "
                f"AND NOT {is_event} "
                "AND size(f.valid_from) > size(f.valid_to) "
                "SET f.valid_to = f.valid_to + $sequence",
                parameters,
                event_types=[*EVENT_LABELS, *EVENT_EDGE_TYPES],
                **extra,
            ).consume()
        if "code" in incomplete_files:
            # An external module is gone once no import of it is left open.
            transaction.run(
                f"MATCH (f:{BASE_LABEL}:ExternalModule {{repository: $repository}}) "
                "WHERE f.last_write <> $write_id "
                "AND size(f.valid_from) > size(f.valid_to) "
                "AND NOT EXISTS { MATCH ()-[e]->(f) "
                "WHERE size(e.valid_from) > size(e.valid_to) } "
                "SET f.valid_to = f.valid_to + $sequence",
                parameters,
            ).consume()
