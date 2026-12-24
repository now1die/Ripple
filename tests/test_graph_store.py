"""Neo4j tests. They run only when NEO4J_TEST_URI is set.

Each test uses a random repository name and deletes only that repository.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

neo4j = pytest.importorskip("neo4j")

from graph.ingest import IngestError, snapshot_repository, store_snapshot  # noqa: E402
from graph.model import GraphEdge, GraphNode, GraphSnapshot  # noqa: E402
from graph.store import FactIds, GraphStore, GraphStoreError, StoredCommit  # noqa: E402
from tests.test_graph_builder import _git, _snapshot  # noqa: E402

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
def name(driver: neo4j.Driver) -> Iterator[str]:
    name = f"evomind-test-{uuid.uuid4().hex}"
    yield name
    driver.execute_query(
        "MATCH (n) WHERE (n:GraphNode OR n:Commit) AND n.repository = $name "
        "DETACH DELETE n",
        name=name,
    )
    driver.execute_query("MATCH (n:Repository {uid: $name}) DETACH DELETE n", name=name)


def _facts(snapshot: GraphSnapshot) -> FactIds:
    return FactIds(
        frozenset(node.uid for node in snapshot.nodes),
        frozenset(edge.uid for edge in snapshot.edges),
    )


def test_every_stored_commit_can_be_read_back(
    tmp_path: Path, store: GraphStore, driver: neo4j.Driver, name: str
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

    for snapshot in snapshots:
        assert store.facts_at(name, snapshot.commit_hash) == _facts(snapshot)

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
    store: GraphStore, name: str
) -> None:
    node = GraphNode(f"{name}|x", "Test")
    empty = GraphSnapshot(name, "a" * 40, (), ())
    latest = store.write(empty.with_facts([node]), None)

    store.write(empty, latest)

    assert store.facts_at(name, "a" * 40) == _facts(empty)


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


def test_refuses_a_stale_write_and_rolls_back(store: GraphStore, name: str) -> None:
    first = GraphSnapshot(name, "a" * 40, (GraphNode(f"{name}|x", "Test"),), ())
    latest = store.write(first, None)

    with pytest.raises(GraphStoreError, match="changed in the graph"):
        store.write(GraphSnapshot(name, "b" * 40, (), ()), None)

    unstorable = GraphNode(f"{name}|y", "Test", {"bad": {"nested": 1}})  # type: ignore[dict-item]
    with pytest.raises(neo4j.exceptions.Neo4jError):
        store.write(
            GraphSnapshot(name, "b" * 40, (unstorable,), ()), latest
        )

    assert store.latest_commit(name) == latest
    assert store.facts_at(name, "a" * 40) == _facts(first)


def test_stores_added_test_and_evidence_facts(
    tmp_path: Path, store: GraphStore, name: str
) -> None:
    base = _snapshot(tmp_path / "r", {"a.py": "def f(): pass\n"}, name)
    function = next(node for node in base.nodes if node.label == "Function")
    test = GraphNode(f"{name}|test:t", "Test", {"name": "t"})
    snapshot = base.with_facts([test], [GraphEdge("TESTS", test.uid, function.uid)])

    store_snapshot(snapshot, tmp_path / "r", store)

    assert store.facts_at(name, snapshot.commit_hash) == _facts(snapshot)
