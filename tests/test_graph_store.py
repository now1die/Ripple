"""Neo4j tests. They run only when NEO4J_TEST_URI is set.

Each test uses a random repository name and deletes only that repository.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

neo4j = pytest.importorskip("neo4j")

from knowledge_graph.entity_ids import commit_uid  # noqa: E402
from knowledge_graph.graph_queries import GraphQueries  # noqa: E402
from knowledge_graph.graph_store import GraphStore  # noqa: E402
from knowledge_graph.ingest import IngestError, snapshot_repository, store_snapshot  # noqa: E402
from knowledge_graph.model import GraphEdge, GraphNode, GraphSnapshot  # noqa: E402
from knowledge_graph.versioning import (  # noqa: E402
    FactIds,
    GraphStoreError,
    SnapshotHistory,
    StoredCommit,
)
from tests.test_graph_normalization import _git, _snapshot  # noqa: E402

pytestmark = pytest.mark.skipif(
    not os.environ.get("NEO4J_TEST_URI"), reason="NEO4J_TEST_URI is not set"
)


@pytest.fixture(scope="module")
def driver() -> Iterator[neo4j.Driver]:
    auth = (
        os.environ.get("NEO4J_TEST_USER", "neo4j"),
        os.environ.get("NEO4J_TEST_PASSWORD", ""),
    )
    with neo4j.GraphDatabase.driver(os.environ["NEO4J_TEST_URI"], auth=auth) as driver:
        yield driver


@pytest.fixture
def store(driver: neo4j.Driver) -> GraphStore:
    store = GraphStore(driver)
    store.create_constraints()
    return store


@pytest.fixture
def history(driver: neo4j.Driver) -> SnapshotHistory:
    return SnapshotHistory(driver)


@pytest.fixture
def queries(driver: neo4j.Driver) -> GraphQueries:
    return GraphQueries(driver)


@pytest.fixture
def name(driver: neo4j.Driver) -> Iterator[str]:
    name = f"evomind-test-{uuid.uuid4().hex}"
    yield name
    driver.execute_query(
        "MATCH (n) WHERE n:GraphNode AND n.repository = $name "
        "DETACH DELETE n",
        name=name,
    )
    driver.execute_query("MATCH (n:Repository {uid: $name}) DETACH DELETE n", name=name)


ALL_COMPLETE = {
    name: "complete"
    for name in (
        "code", "dependencies", "tests", "test_results", "coverage", "history",
        "evidence",
    )
}


def _facts(snapshot: GraphSnapshot) -> FactIds:
    return FactIds(
        frozenset(node.uid for node in snapshot.nodes)
        | {commit_uid(snapshot.repository, snapshot.commit_hash)},
        frozenset(edge.uid for edge in snapshot.edges),
    )


def test_every_stored_commit_can_be_read_back(
    tmp_path: Path,
    store: GraphStore,
    history: SnapshotHistory,
    driver: neo4j.Driver,
    name: str,
) -> None:
    path = tmp_path / "r"
    helper = "def helper(): pass\n"
    versions = [
        {"a.py": helper, "b.py": "from a import helper\nhelper()\n"},
        {"a.py": "", "b.py": "import os\n"},
        {"a.py": "\n\n" + helper, "b.py": "from a import helper\nhelper()\n"},
    ]
    snapshots = []
    for sequence, files in enumerate(versions):
        snapshot = _snapshot(path, files, name)
        stored = store_snapshot(snapshot, path, store)
        assert stored == StoredCommit(snapshot.commit_hash, sequence)
        snapshots.append(snapshot)

    # Commits are events, so earlier ones stay visible at later commits.
    commits: frozenset[str] = frozenset()
    for snapshot in snapshots:
        expected = _facts(snapshot)
        commits |= {commit_uid(name, snapshot.commit_hash)}
        assert history.facts_at(name, snapshot.commit_hash) == FactIds(
            expected.nodes | commits, expected.edges
        )
    assert [c.commit_hash for c in history.commits(name)] == [
        s.commit_hash for s in snapshots
    ]
    changes = history.compare(name, snapshots[0].commit_hash, snapshots[1].commit_hash)
    assert changes.removed.edges == _facts(snapshots[0]).edges - _facts(snapshots[1]).edges
    assert changes.added.edges == _facts(snapshots[1]).edges - _facts(snapshots[0]).edges

    records, _, _ = driver.execute_query(
        "MATCH (f:Function {repository: $name})<-[c:CALLS]-(:Module) "
        "RETURN f.valid_from AS starts, f.valid_to AS ends, f.start_line AS line, "
        "c.valid_from AS call_starts, c.valid_to AS call_ends",
        name=name,
    )
    assert [record.data() for record in records] == [
        {"starts": [0, 2], "ends": [1], "line": 2,
         "call_starts": [0, 2], "call_ends": [1]}
    ]


def test_storing_the_same_commit_again_changes_nothing(
    tmp_path: Path, store: GraphStore, driver: neo4j.Driver, name: str
) -> None:
    snapshot = _snapshot(tmp_path / "r", {"a.py": "def f(): pass\nf()\n"}, name)
    query = (
        "MATCH (n:GraphNode {repository: $name}) OPTIONAL MATCH ()-[e]->(n) "
        "RETURN n.uid AS uid, n.valid_from AS a, n.valid_to AS b, "
        "e.uid AS edge, e.valid_from AS c, e.valid_to AS d ORDER BY uid, edge"
    )

    first = store_snapshot(snapshot, tmp_path / "r", store)
    before = [r.data() for r in driver.execute_query(query, name=name).records]
    second = store_snapshot(snapshot, tmp_path / "r", store)

    assert first == second
    assert before
    assert [r.data() for r in driver.execute_query(query, name=name).records] == before


def test_facts_dropped_when_rewriting_a_commit_are_not_valid_at_it(
    store: GraphStore, history: SnapshotHistory, name: str
) -> None:
    node = GraphNode(f"{name}|x", "Test", {"collection": "tests"})
    empty = GraphSnapshot(
        name,
        "a" * 40,
        (),
        (),
        collection_statuses={
            "code": "not_collected",
            "dependencies": "not_collected",
            "tests": "complete",
            "test_results": "not_collected",
            "coverage": "not_collected",
            "history": "not_collected",
            "evidence": "not_collected",
        },
    )
    latest = store.write(empty.with_facts([node]), None)

    store.write(empty, latest)

    assert history.facts_at(name, "a" * 40) == _facts(empty)


def test_refuses_commits_out_of_history_order(
    tmp_path: Path, store: GraphStore, name: str
) -> None:
    path = tmp_path / "r"
    _snapshot(path, {"a.py": ""}, name)
    newer = _snapshot(path, {"a.py": "x = 1\n"}, name)
    store_snapshot(newer, path, store)
    _git(path, "checkout", "--detach", "HEAD~1")

    with pytest.raises(IngestError, match="does not descend"):
        store_snapshot(snapshot_repository(path, name), path, store)


def test_refuses_a_stale_write_and_rolls_back(
    store: GraphStore, history: SnapshotHistory, name: str
) -> None:
    first = GraphSnapshot(
        name,
        "a" * 40,
        (GraphNode(f"{name}|x", "Test"),),
        (),
        collection_statuses=ALL_COMPLETE,
    )
    latest = store.write(first, None)

    with pytest.raises(GraphStoreError, match="changed in the graph"):
        store.write(GraphSnapshot(name, "b" * 40, (), ()), None)

    unstorable = GraphNode(f"{name}|y", "Test", {"bad": {"nested": 1}})  # type: ignore[dict-item]
    with pytest.raises(neo4j.exceptions.Neo4jError):
        store.write(
            GraphSnapshot(
                name, "b" * 40, (unstorable,), (), collection_statuses=ALL_COMPLETE
            ),
            latest,
        )

    assert store.latest_commit(name) == latest
    assert history.facts_at(name, "a" * 40) == _facts(first)


def test_refuses_to_store_an_older_commit_again(store: GraphStore, name: str) -> None:
    first = GraphSnapshot(name, "a" * 40, (), ())
    latest = store.write(first, None)
    latest = store.write(GraphSnapshot(name, "b" * 40, (), ()), latest)

    with pytest.raises(GraphStoreError, match="already stored"):
        store.write(first, latest)


def test_queries_describe_the_requested_commit(
    tmp_path: Path, store: GraphStore, queries: GraphQueries, name: str
) -> None:
    path = tmp_path / "r"
    first = _snapshot(
        path,
        {"a.py": "def f(): pass\n", "b.py": "from a import f\ndef g():\n  f()\n  x()\n"},
        name,
    )
    store_snapshot(first, path, store)
    second = _snapshot(path, {"b.py": "\ndef g(): pass\n"}, name)
    store_snapshot(second, path, store)

    [function] = queries.find(name, "a.f", "Function")
    [caller] = queries.find(name, "g")
    assert (function["file_path"], function["start_line"]) == ("a.py", 0)
    assert {n["label"] for n in queries.find(name, "a.py")} >= {"File", "Module"}
    assert queries.find(name, "no.such.name") == []

    def callers(commit_hash: str | None = None) -> list[str]:
        nodes = queries.related(
            name, function["uid"], "CALLS", incoming=True, commit_hash=commit_hash
        )
        return [node["qualified_name"] for node in nodes]

    assert callers(first.commit_hash) == ["b.g"]
    assert callers() == []
    assert {n["name"] for n in queries.related(name, name, "CONTAINS")} == {
        "a.py", "b.py",
    }

    def claims(commit_hash: str | None = None) -> list[str]:
        nodes = queries.find(name, label="CandidateClaim", commit_hash=commit_hash)
        return [node["target_name"] for node in nodes]

    assert claims(first.commit_hash) == ["x"]
    assert claims() == []

    trace = queries.provenance(name, "CALLS", caller["uid"], function["uid"])
    [relationship_id] = trace.pop("relationship_ids")
    [location] = map(json.loads, trace.pop("source_locations"))
    assert location["relationship_id"] == relationship_id
    assert (location["file_path"], location["start_line"]) == ("b.py", 2)
    assert trace == {
        "file_path": "b.py",
        "lines": [2],
        "extractors": ["tree-sitter-python"],
        "last_seen_commit": first.commit_hash,
        "valid": [[first.commit_hash, second.commit_hash]],
        "evidence": [],
    }
    with pytest.raises(GraphStoreError, match="not in the graph"):
        queries.find(name, "g", commit_hash="f" * 40)


def test_tests_evidence_and_events_are_stored_and_traceable(
    tmp_path: Path, store: GraphStore, queries: GraphQueries, name: str
) -> None:
    path = tmp_path / "r"
    base = _snapshot(path, {"a.py": "def f(): pass\n"}, name)
    function = next(node for node in base.nodes if node.label == "Function")
    file = next(node for node in base.nodes if node.label == "File")
    test = GraphNode(f"{name}|test:t", "Test", {"name": "t"})
    run = GraphNode(f"{name}|ci:1", "CIRun", {"name": "ci-1", "status": "passed"})
    issue = GraphNode(f"{name}|issue:1", "Issue", {"name": "#1"})
    evidence = GraphNode(
        f"{name}|evidence:1", "Evidence", {"source": "coverage", "name": "cov"}
    )
    author = GraphNode(commit_uid(name, base.commit_hash), "Commit", {"author": "a"})
    old = GraphNode(commit_uid(name, "0" * 40), "Commit", {"author": "b"})
    store_snapshot(
        base.with_facts(
            [test, run, issue, evidence, author, old],
            [
                GraphEdge(
                    "TESTS", test.uid, function.uid, {"evidence_uids": [evidence.uid]}
                ),
                GraphEdge("SUPPORTED_BY", test.uid, evidence.uid),
                GraphEdge("OBSERVED_IN", test.uid, run.uid),
                GraphEdge("MODIFIES", author.uid, file.uid),
                GraphEdge("MODIFIES", old.uid, file.uid),
                GraphEdge("FIXES", old.uid, issue.uid),
            ],
            ALL_COMPLETE,
        ),
        path,
        store,
    )
    # The next snapshot does not repeat any of those facts.
    following = _snapshot(path, {"a.py": "def f(): return 1\n"}, name)
    store_snapshot(following.with_facts([], [], ALL_COMPLETE), path, store)

    def related(edge_type: str, uid: str, incoming: bool) -> list[str]:
        nodes = queries.related(name, uid, edge_type, incoming=incoming)
        return sorted(str(node.get("author") or node["name"]) for node in nodes)

    assert related("TESTS", function.uid, True) == []
    assert related("SUPPORTED_BY", test.uid, False) == []
    assert related("OBSERVED_IN", test.uid, False) == ["ci-1"]
    assert related("MODIFIES", file.uid, True) == ["a", "b"]
    assert related("FIXES", issue.uid, True) == ["b"]
    assert len(queries.find(name, label="Commit")) == 3
    trace = queries.provenance(name, "TESTS", test.uid, function.uid)
    assert [node["source"] for node in trace["evidence"]] == ["coverage"]
    assert trace["last_seen_commit"] == base.commit_hash


def test_links_to_deleted_code_close_even_if_tests_were_not_collected(
    store: GraphStore, history: SnapshotHistory, queries: GraphQueries, name: str
) -> None:
    file = GraphNode(f"{name}|file:a.py", "File", {"collection": "code"})
    deleted = GraphNode(f"{name}|f", "Function", {"collection": "code"})
    kept = GraphNode(f"{name}|g", "Function", {"collection": "code"})
    test = GraphNode(f"{name}|test:t", "Test", {"collection": "tests"})
    commit = GraphNode(commit_uid(name, "a" * 40), "Commit", {"collection": "history"})
    to_deleted = GraphEdge("TESTS", test.uid, deleted.uid, {"collection": "tests"})
    to_kept = GraphEdge("TESTS", test.uid, kept.uid, {"collection": "tests"})
    modifies = GraphEdge("MODIFIES", commit.uid, file.uid, {"collection": "history"})
    first = GraphSnapshot(
        name,
        "a" * 40,
        (file, deleted, kept, test, commit),
        (to_deleted, to_kept, modifies),
        collection_statuses=ALL_COMPLETE,
    )
    second = GraphSnapshot(
        name,
        "b" * 40,
        (kept,),
        (),
        collection_statuses={
            **dict.fromkeys(ALL_COMPLETE, "not_collected"),
            "code": "complete",
        },
    )

    store.write(second, store.write(first, None))

    # The link to the deleted function ends with it. The other link was not
    # checked, and the commit is an event, so both of those stay valid.
    assert history.facts_at(name, "a" * 40) == _facts(first)
    assert history.facts_at(name, "b" * 40).edges == {to_kept.uid, modifies.uid}
    assert queries.related(name, deleted.uid, "TESTS", incoming=True) == []


def test_an_older_program_cannot_replace_a_newer_graph(
    tmp_path: Path,
    store: GraphStore,
    history: SnapshotHistory,
    driver: neo4j.Driver,
    name: str,
) -> None:
    path = tmp_path / "r"
    first = _snapshot(path, {"a.py": "def f(): pass\n"}, name)
    store_snapshot(first, path, store)
    before = history.facts_at(name, first.commit_hash)
    # "1.10" is newer than "1.5", though it sorts before it as text.
    driver.execute_query(
        "MATCH (:Repository {uid: $name})-[:HAS_COMMIT]->(c) SET c.schema_version = '1.10'",
        name=name,
    )
    second = _snapshot(path, {"a.py": ""}, name)

    with pytest.raises(GraphStoreError, match="schema version 1.10"):
        store_snapshot(second, path, store)

    assert history.facts_at(name, first.commit_hash) == before
    assert len(history.commits(name)) == 1
