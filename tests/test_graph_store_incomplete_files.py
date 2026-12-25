"""Live Neo4j tests: missing facts, incomplete files, and rejected input.

They run only when NEO4J_TEST_URI is set, like tests/test_graph_store.py.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path

import pytest

neo4j = pytest.importorskip("neo4j")

from extraction.facts_export import build_facts  # noqa: E402
from knowledge_graph.__main__ import main  # noqa: E402
from knowledge_graph.graph_store import GraphStore  # noqa: E402
from knowledge_graph.ingest import store_snapshot  # noqa: E402
from knowledge_graph.model import GraphNode, GraphSnapshot  # noqa: E402
from knowledge_graph.versioning import (  # noqa: E402
    GraphStoreError,
    SnapshotHistory,
)
from tests.test_graph_normalization import _git, _snapshot  # noqa: E402
from tests.test_graph_store import (  # noqa: E402, F401
    ALL_COMPLETE,
    driver,
    history,
    name,
    store,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("NEO4J_TEST_URI"), reason="NEO4J_TEST_URI is not set"
)

THREE = "def a():\n    b()\n\ndef b(x=1):\n    return x\n\ndef c():\n    return b()\n"
# Tree-sitter recovers from some errors. This one hides both a and b.
BROKEN = THREE.replace("def b(x=1):", "def b x=1):")
WITHOUT_B = "def a():\n    pass\n\ndef c():\n    pass\n"


class Graph:
    """Stores versions of a small repository and reads the current facts."""

    def __init__(self, path: Path, name: str, store: GraphStore, driver) -> None:
        self.path, self.name, self.store, self.driver = path, name, store, driver

    def commit(self, files: dict[str, str]) -> GraphSnapshot:
        snapshot = _snapshot(self.path, files, self.name)
        store_snapshot(snapshot, self.path, self.store)
        return snapshot

    def commit_with_facts(self, files: dict[str, str]) -> GraphSnapshot:
        _snapshot(self.path, files, self.name)
        snapshot, _ = build_facts(self.path, self.name)
        store_snapshot(snapshot, self.path, self.store)
        return snapshot

    def nodes(self, label: str) -> set[str]:
        records = self.driver.execute_query(
            f"MATCH (n:{label} {{repository: $name}}) "
            "WHERE size(n.valid_from) > size(n.valid_to) "
            "RETURN coalesce(n.qualified_name, n.target_name, n.name) AS name",
            name=self.name,
        ).records
        return {record["name"] for record in records}

    def edges(self, edge_type: str) -> set[tuple[str, str]]:
        records = self.driver.execute_query(
            f"MATCH (a)-[e:{edge_type} {{repository: $name}}]->(b) "
            "WHERE size(e.valid_from) > size(e.valid_to) "
            "RETURN coalesce(a.qualified_name, a.name) AS a, "
            "coalesce(b.qualified_name, b.name) AS b",
            name=self.name,
        ).records
        return {(record["a"], record["b"]) for record in records}

    def validity(self, qualified_name: str) -> tuple[list[int], list[int]]:
        [record] = self.driver.execute_query(
            "MATCH (n:Function {repository: $name, qualified_name: $function}) "
            "RETURN n.valid_from AS starts, n.valid_to AS ends",
            name=self.name,
            function=qualified_name,
        ).records
        return record["starts"], record["ends"]


def _functions(snapshot: GraphSnapshot) -> set[object]:
    return {
        node.properties["qualified_name"]
        for node in snapshot.nodes
        if node.label == "Function"
    }


@pytest.fixture
def graph(tmp_path: Path, name: str, store: GraphStore, driver) -> Graph:  # noqa: F811
    return Graph(tmp_path / "r", name, store, driver)


def test_syntax_error_does_not_delete_code_and_recovery_works(graph: Graph) -> None:
    graph.commit({"m.py": THREE, "other.py": "def old(): pass\n"})
    calls = {("m.a", "m.b"), ("m.c", "m.b")}
    assert graph.edges("CALLS") == calls

    broken = graph.commit({"m.py": BROKEN, "other.py": "def new(): pass\n"})
    assert broken.collection_statuses["code"] == "partial"
    assert broken.incomplete_files == {"code": ["m.py"]}
    assert _functions(broken) == {"m.c", "other.new"}
    # The other file was read completely, so its changes still count.
    expected = {"m.a", "m.b", "m.c", "other.new"}
    assert graph.nodes("Function") == expected
    assert graph.edges("CALLS") == calls
    assert ("m.py", "m.b") in graph.edges("DEFINES")
    assert ("m", "m.b") in graph.edges("CONTAINS")

    # Storing the commit again, or more commits with the error, changes nothing.
    store_snapshot(broken, graph.path, graph.store)
    graph.commit({"unrelated.txt": "x"})
    graph.commit({"unrelated.txt": "y"})
    assert graph.nodes("Function") == expected
    assert graph.edges("CALLS") == calls

    graph.commit({"m.py": THREE})
    assert graph.nodes("Function") == expected
    assert graph.edges("CALLS") == calls
    assert graph.validity("m.b") == ([0], [])
    assert graph.validity("other.old") == ([0], [1])


def test_deletion_is_recorded_once_the_file_parses_again(graph: Graph) -> None:
    graph.commit({"m.py": THREE})
    graph.commit({"m.py": BROKEN})
    graph.commit({"m.py": WITHOUT_B})

    assert graph.nodes("Function") == {"m.a", "m.c"}
    assert graph.validity("m.b") == ([0], [2])
    assert graph.edges("CALLS") == set()


def test_deletions_elsewhere_are_recorded_while_a_file_is_broken(graph: Graph) -> None:
    graph.commit(
        {
            "m.py": THREE,
            "gone.py": "import json\ndef f(): pass\n",
            "kept.py": "import csv\ndef g(): pass\ndef h(): g()\n",
        }
    )
    assert graph.nodes("ExternalModule") == {"json", "csv"}

    (graph.path / "gone.py").unlink()
    graph.commit({"m.py": BROKEN, "kept.py": "import csv\ndef g(): pass\ndef h(): pass\n"})

    assert graph.nodes("File") == {"m.py", "kept.py"}
    assert graph.nodes("Function") == {"m.a", "m.b", "m.c", "kept.g", "kept.h"}
    assert ("kept.h", "kept.g") not in graph.edges("CALLS")
    assert graph.nodes("ExternalModule") == {"csv"}


def test_imports_of_a_broken_file_are_kept(graph: Graph) -> None:
    graph.commit({"m.py": "def f():\n    import json\n    return json\n"})
    broken = graph.commit({"m.py": "def f x):\n    import json = 1\n"})

    assert not any(node.label == "ExternalModule" for node in broken.nodes)
    assert graph.nodes("ExternalModule") == {"json"}
    assert ("m.f", "json") in graph.edges("IMPORTS")


def test_links_through_a_broken_file_are_kept(graph: Graph) -> None:
    """The caller and the target parse, but the file that re-exports it does not."""
    files = {
        "pkg/__init__.py": "from .core import work\n",
        "pkg/core.py": "def work(): pass\n",
        "app.py": "from pkg import work\ndef run():\n    work()\n",
    }
    graph.commit(files)
    call = ("app.run", "pkg.core.work")
    assert call in graph.edges("CALLS")

    graph.commit({"pkg/__init__.py": "from .core import (work\nx = = 1\n"})
    graph.commit({"unrelated.txt": "x"})
    assert call in graph.edges("CALLS")

    graph.commit({"pkg/__init__.py": files["pkg/__init__.py"]})
    assert call in graph.edges("CALLS")
    graph.commit({"app.py": "from pkg import work\ndef run():\n    pass\n"})
    assert call not in graph.edges("CALLS")


def test_test_links_and_dependencies_survive_a_syntax_error(graph: Graph) -> None:
    files = {
        "m.py": THREE,
        "test_m.py": "import m\nfrom m import b\ndef test_b():\n    assert b()\n",
        "test_n.py": "def test_n(): pass\n",
    }
    graph.commit_with_facts(files)
    link, dependency = ("test_m.test_b", "m.b"), ("test_m", "m")
    assert link in graph.edges("TESTS")
    assert dependency in graph.edges("DEPENDS_ON")

    # First the tested file breaks, then the test file. test_n is really deleted.
    (graph.path / "test_n.py").unlink()
    broken = graph.commit_with_facts({"m.py": BROKEN})
    assert broken.incomplete_files.keys() == {"code", "dependencies", "tests"}
    assert link in graph.edges("TESTS")
    assert graph.nodes("Test") == {"test_m.test_b"}
    broken = graph.commit_with_facts(
        {"m.py": THREE, "test_m.py": files["test_m.py"].replace("test_b()", "test_b x)")}
    )
    assert not any(node.label == "Test" for node in broken.nodes)
    assert link in graph.edges("TESTS")
    assert dependency in graph.edges("DEPENDS_ON")
    assert graph.nodes("Test") == {"test_m.test_b"}

    graph.commit_with_facts({"test_m.py": "import m\ndef test_c(): m.c()\n"})
    assert graph.edges("TESTS") >= {("test_m.test_c", "m.c")}
    assert link not in graph.edges("TESTS")


def test_partial_without_a_file_list_closes_nothing(
    store: GraphStore, history: SnapshotHistory, name: str  # noqa: F811
) -> None:
    node = GraphNode(f"{name}|x", "File", {"file_path": "x.py"})
    first = GraphSnapshot(
        name, "a" * 40, (node,), (), collection_statuses=ALL_COMPLETE
    )
    second = GraphSnapshot(
        name,
        "b" * 40,
        (),
        (),
        collection_statuses={**ALL_COMPLETE, "code": "partial"},
    )

    store.write(second, store.write(first, None))

    assert node.uid in history.facts_at(name, "b" * 40).nodes


def test_commit_records_its_incomplete_files(graph: Graph, driver) -> None:  # noqa: F811
    graph.commit({"m.py": BROKEN})

    [record] = driver.execute_query(
        "MATCH (c:Commit {repository: $name}) RETURN c.incomplete_files AS files",
        name=graph.name,
    ).records
    assert record["files"] == ["m.py"]


def _dump(driver, name: str) -> list[dict[str, object]]:  # noqa: F811
    return [
        record.data()
        for record in driver.execute_query(
            "MATCH (n) WHERE n.repository = $name OR n.uid = $name "
            "OPTIONAL MATCH (n)-[e]->(m) "
            "RETURN n.uid AS uid, properties(n) AS node, type(e) AS type, "
            "properties(e) AS edge, m.uid AS target ORDER BY uid, type, target",
            name=name,
        ).records
    ]


@pytest.mark.parametrize("statuses", [None, {}, {"tests": "failed"}, {"tests": "done"}])
def test_rejected_facts_leave_the_graph_unchanged(
    statuses: dict[str, str] | None,
    graph: Graph,
    driver,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snapshot = graph.commit({"a.py": "def f(): pass\n"})
    before = _dump(driver, graph.name)
    facts: dict[str, object] = {
        "schema_version": snapshot.schema_version,
        "repository": graph.name,
        "commit_hash": snapshot.commit_hash,
        "nodes": [{"uid": f"{graph.name}|test:t", "label": "Test"}],
    }
    if statuses is not None:
        facts["collection_statuses"] = statuses
    path = tmp_path / "facts.json"
    path.write_text(json.dumps(facts))
    monkeypatch.setenv("NEO4J_URI", os.environ["NEO4J_TEST_URI"])
    monkeypatch.setenv("NEO4J_USER", os.environ.get("NEO4J_TEST_USER", "neo4j"))
    monkeypatch.setenv("NEO4J_PASSWORD", os.environ.get("NEO4J_TEST_PASSWORD", ""))
    arguments = [str(graph.path), "--name", graph.name, "--facts", str(path), "--neo4j"]

    assert main(arguments) == 1
    assert "Stored" not in capsys.readouterr().out
    assert _dump(driver, graph.name) == before

    facts["collection_statuses"] = {"tests": "complete"}
    path.write_text(json.dumps(facts))
    assert main(arguments) == 0
    output = capsys.readouterr().out
    assert "Accepted 1 nodes and 0 edges" in output and "Stored" in output
    assert len(_dump(driver, graph.name)) > len(before)


def test_store_refuses_facts_it_would_have_to_drop(
    store: GraphStore, name: str  # noqa: F811
) -> None:
    snapshot = GraphSnapshot(name, "a" * 40, (GraphNode(f"{name}|t", "Test"),), ())

    with pytest.raises(GraphStoreError, match="cannot be stored"):
        store.write(snapshot, None)
    assert store.latest_commit(name) is None


def test_only_one_of_several_concurrent_writers_succeeds(
    store: GraphStore, history: SnapshotHistory, name: str  # noqa: F811
) -> None:
    def snapshot(digit: str) -> GraphSnapshot:
        node = GraphNode(f"{name}|{digit}", "File")
        return GraphSnapshot(
            name, digit * 40, (node,), (), collection_statuses=ALL_COMPLETE
        )

    latest = store.write(snapshot("0"), None)
    barrier = threading.Barrier(4)
    results: list[str] = []

    def write(digit: str) -> None:
        barrier.wait()
        try:
            results.append(store.write(snapshot(digit), latest).commit_hash)
        except GraphStoreError:
            results.append("refused")

    threads = [threading.Thread(target=write, args=(digit,)) for digit in "1234"]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results.count("refused") == 3
    [winner] = [result for result in results if result != "refused"]
    assert [commit.commit_hash for commit in history.commits(name)] == ["0" * 40, winner]
    assert history.facts_at(name, winner).nodes >= {f"{name}|{winner[0]}"}


def test_repositories_do_not_affect_each_other(
    graph: Graph, store: GraphStore, driver  # noqa: F811
) -> None:
    other = f"{graph.name}-other"
    path = graph.path.with_name(f"other-{uuid.uuid4().hex}")
    try:
        store_snapshot(_snapshot(path, {"m.py": THREE}, other), path, store)
        before = _dump(driver, other)
        graph.commit({"m.py": THREE})
        graph.commit({"m.py": ""})
        assert graph.nodes("Function") == set()
        assert _dump(driver, other) == before
    finally:
        driver.execute_query(
            "MATCH (n) WHERE n.repository = $name OR n.uid = $name DETACH DELETE n",
            name=other,
        )


def test_checkout_of_a_renamed_file_is_not_treated_as_incomplete(graph: Graph) -> None:
    graph.commit({"m.py": THREE})
    _git(graph.path, "mv", "m.py", "n.py")
    graph.commit({"n.py": BROKEN})

    # m.py no longer exists, so its functions are gone even though n.py is broken.
    assert "m.b" not in graph.nodes("Function")
