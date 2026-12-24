"""Commit-based validity, and inspection of the stored snapshots.

Commits of a repository are numbered 0, 1, 2... in the order they are stored.
Every node and edge has two lists of those numbers: ``valid_from`` and
``valid_to`` (exclusive). A fact is current when it has one more start than
end. A fact that disappears and later returns gains a second interval.
"""

from __future__ import annotations

from dataclasses import dataclass

from neo4j import Driver, ManagedTransaction

from knowledge_graph.schema import BASE_LABEL


class GraphStoreError(Exception):
    """Raised when the graph cannot be written or read as requested."""


@dataclass(frozen=True)
class StoredCommit:
    """A commit whose snapshot is in the graph, and its position in the order."""

    commit_hash: str
    sequence: int


@dataclass(frozen=True)
class FactIds:
    """Identifiers of a set of nodes and edges."""

    nodes: frozenset[str]
    edges: frozenset[str]


@dataclass(frozen=True)
class SnapshotComparison:
    """Facts that differ between two stored commits."""

    added: FactIds
    removed: FactIds


def refresh_validity(variable: str) -> str:
    """Return a Cypher SET item that reopens a fact if it was closed."""
    v = variable
    return (
        f"{v}.valid_from = CASE WHEN size({v}.valid_from) = size({v}.valid_to) "
        f"THEN {v}.valid_from + $sequence ELSE {v}.valid_from END"
    )


def valid_at(variable: str) -> str:
    """Return a Cypher condition for facts valid at commit ``$sequence``.

    It is false for the store's own ``HAS_COMMIT`` edges, which have no validity.
    """
    v = variable
    return (
        f"any(i IN range(0, size(coalesce({v}.valid_from, [])) - 1) WHERE "
        f"{v}.valid_from[i] <= $sequence AND "
        f"(i >= size({v}.valid_to) OR $sequence < {v}.valid_to[i]))"
    )


def read_commits(
    transaction: ManagedTransaction, repository: str
) -> list[StoredCommit]:
    """Return the stored commits of a repository, oldest first."""
    records = transaction.run(
        "MATCH (:Repository {uid: $repository})-[:HAS_COMMIT]->(c:Commit) "
        "RETURN c.commit_hash AS commit_hash, c.sequence AS sequence "
        "ORDER BY sequence",
        repository=repository,
    )
    return [StoredCommit(r["commit_hash"], r["sequence"]) for r in records]


def find_commit(
    transaction: ManagedTransaction, repository: str, commit_hash: str | None
) -> StoredCommit:
    """Return a stored commit, or the latest one if no hash is given."""
    commits = read_commits(transaction, repository)
    if commit_hash is not None:
        commits = [c for c in commits if c.commit_hash == commit_hash]
    if not commits:
        wanted = f"Commit {commit_hash!r}" if commit_hash else "Any commit"
        raise GraphStoreError(f"{wanted} of {repository!r} is not in the graph.")
    return commits[-1]


class SnapshotHistory:
    """Inspects the snapshots stored for each commit."""

    def __init__(self, driver: Driver, database: str | None = None) -> None:
        self._driver = driver
        self._database = database

    def commits(self, repository: str) -> list[StoredCommit]:
        """Return the stored commits of a repository, oldest first."""
        with self._driver.session(database=self._database) as session:
            return session.execute_read(read_commits, repository)

    def facts_at(self, repository: str, commit_hash: str) -> FactIds:
        """Return the identifiers of all facts valid at a stored commit."""
        with self._driver.session(database=self._database) as session:
            return session.execute_read(self._facts_at, repository, commit_hash)

    def compare(
        self, repository: str, old_commit: str, new_commit: str
    ) -> SnapshotComparison:
        """Return the facts added and removed between two stored commits."""
        old = self.facts_at(repository, old_commit)
        new = self.facts_at(repository, new_commit)
        return SnapshotComparison(
            added=FactIds(new.nodes - old.nodes, new.edges - old.edges),
            removed=FactIds(old.nodes - new.nodes, old.edges - new.edges),
        )

    @staticmethod
    def _facts_at(
        transaction: ManagedTransaction, repository: str, commit_hash: str
    ) -> FactIds:
        sequence = find_commit(transaction, repository, commit_hash).sequence

        def read(match: str) -> frozenset[str]:
            records = transaction.run(
                f"{match} WHERE {valid_at('f')} RETURN f.uid AS uid",
                repository=repository,
                sequence=sequence,
            )
            return frozenset(record["uid"] for record in records)

        return FactIds(
            nodes=read(f"MATCH (f:{BASE_LABEL} {{repository: $repository}})"),
            edges=read(f"MATCH ()-[f]->(:{BASE_LABEL} {{repository: $repository}})"),
        )
