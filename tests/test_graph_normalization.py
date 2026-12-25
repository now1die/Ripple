from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from knowledge_graph.__main__ import main
from knowledge_graph.graph_store import GraphStore
from knowledge_graph.ingest import snapshot_repository
from knowledge_graph.model import GraphEdge, GraphNode, GraphSnapshot
from knowledge_graph.versioning import GraphStoreError


def _git(path: Path, *arguments: str) -> None:
    subprocess.run(
        (
            "git", "-C", str(path),
            "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
            "-c", "commit.gpgsign=false", *arguments,
        ),
        check=True,
        capture_output=True,
    )


def _snapshot(path: Path, files: dict[str, str], name: str = "demo") -> GraphSnapshot:
    path.mkdir(exist_ok=True)
    _git(path, "init")
    for file_path, content in files.items():
        target = path / file_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(path, "add", "-A")
    _git(path, "commit", "--allow-empty", "-m", "commit")
    return snapshot_repository(path, name)


def _display_name(snapshot: GraphSnapshot, uid: str) -> str:
    if uid == snapshot.repository:
        return uid
    node = next(node for node in snapshot.nodes if node.uid == uid)
    properties = node.properties
    return str(properties.get("qualified_name") or properties.get("name"))


def _edges(snapshot: GraphSnapshot, edge_type: str) -> set[tuple[str, str]]:
    return {
        (
            _display_name(snapshot, edge.source_uid),
            _display_name(snapshot, edge.target_uid),
        )
        for edge in snapshot.edges
        if edge.type == edge_type
    }


def _claims(snapshot: GraphSnapshot) -> set[tuple[object, ...]]:
    return {
        tuple(node.properties[key] for key in ("claim_type", "target_name", "status"))
        for node in snapshot.nodes
        if node.label == "CandidateClaim"
    }


def test_links_repository_files_and_entities(tmp_path: Path) -> None:
    snapshot = _snapshot(
        tmp_path / "r",
        {"a.py": "class A:\n  def m(self): pass\n", "README.md": "# Hi\n"},
    )

    assert _edges(snapshot, "DEFINES") == {
        ("a.py", "a"), ("a.py", "a.A"), ("a.py", "a.A.m"),
    }
    assert _edges(snapshot, "CONTAINS") == {
        ("demo", "a.py"), ("demo", "README.md"), ("a", "a.A"), ("a.A", "a.A.m"),
    }


def test_resolved_relationships_are_facts_and_others_are_claims(tmp_path: Path) -> None:
    snapshot = _snapshot(
        tmp_path / "r",
        {
            "a.py": "def f(): pass\ndef d(): pass\ndef d(): pass\n",
            "b.py": "from a import f, d\nf()\nf()\nmissing()\nd()\n",
        },
    )

    assert _edges(snapshot, "CALLS") == {("b", "a.f")}
    calls = [edge for edge in snapshot.edges if edge.type == "CALLS"]
    assert calls[0].properties["file_path"] == "b.py"
    assert calls[0].properties["lines"] == [1, 2]
    assert calls[0].properties["extractors"] == ["tree-sitter-python"]
    assert calls[0].properties["collection"] == "code"
    assert len(calls[0].properties["relationship_ids"]) == 2
    locations = [
        json.loads(value)
        for value in calls[0].properties["source_locations"]
    ]
    assert {location["start_line"] for location in locations} == {1, 2}
    assert all(location["relationship_id"] in calls[0].properties["relationship_ids"]
               for location in locations)
    assert _claims(snapshot) == {
        ("CALLS", "missing", "unresolved"),
        ("CALLS", "d", "ambiguous"),
        ("IMPORTS", "a:d", "ambiguous"),
    }


def test_only_imports_that_leave_the_repository_become_external(tmp_path: Path) -> None:
    snapshot = _snapshot(
        tmp_path / "r",
        {
            "src/pkg/a.py": "import os.path\nimport requests\n"
            "from pkg.b import x\nfrom .b import y\n",
            "src/pkg/b.py": "",
        },
    )

    assert _edges(snapshot, "IMPORTS") == {
        ("src.pkg.a", "os.path"), ("src.pkg.a", "requests"),
    }
    assert _claims(snapshot) == {
        ("IMPORTS", "pkg.b:x", "unresolved"), ("IMPORTS", ".b:y", "unresolved"),
    }


def test_unresolved_base_classes_become_claims(tmp_path: Path) -> None:
    snapshot = _snapshot(
        tmp_path / "r",
        {"a.py": "import x\nclass A: pass\nclass B(A): pass\nclass C(x.Base): pass\n"},
    )

    assert _edges(snapshot, "INHERITS") == {("a.B", "a.A")}
    assert _claims(snapshot) == {("INHERITS", "x.Base", "unresolved")}


def test_source_text_is_not_copied_into_the_graph(tmp_path: Path) -> None:
    snapshot = _snapshot(
        tmp_path / "r",
        {
            "a.py": "key = 'hunter2'\n"
            "@register('hunter2').wrap\ndef f(p='hunter2'): login('hunter2').run()\n"
            "class C(make('hunter2').Base): pass\n"
        },
    )

    assert "hunter2" not in json.dumps(snapshot.to_dict())


def test_identifiers_survive_line_moves_and_separate_repositories(
    tmp_path: Path,
) -> None:
    source = "def f(): pass\ndef g(): f()\n"
    first = _snapshot(tmp_path / "r", {"a.py": source})
    moved = _snapshot(tmp_path / "r", {"a.py": "\n\n" + source})
    other = _snapshot(tmp_path / "s", {"a.py": source}, name="other")

    assert {node.uid for node in first.nodes} == {node.uid for node in moved.nodes}
    assert {edge.uid for edge in first.edges} == {edge.uid for edge in moved.edges}
    assert {n.uid for n in first.nodes}.isdisjoint(n.uid for n in other.nodes)


def test_uncommitted_changes_are_not_included(tmp_path: Path) -> None:
    committed = _snapshot(tmp_path / "r", {"a.py": ""})
    (tmp_path / "r" / "a.py").write_text("def new(): pass\n")

    assert snapshot_repository(tmp_path / "r", "demo") == committed


@pytest.mark.parametrize(
    ("nodes", "edges", "message"),
    [
        ([GraphNode("demo|x", "Bogus")], [], "Unknown node label"),
        ([GraphNode("x", "Test")], [], "not prefixed"),
        ([GraphNode("demo|x", "Test", {"uid": "y"})], [], "Reserved properties"),
        ([GraphNode("demo|x", "Test", {"collection": "unknown"})], [],
         "Unknown collection"),
        ([GraphNode("demo|x", "Test", {"collections": ["code", "unknown"]})], [],
         "Invalid collections"),
        ([GraphNode("demo|x", "Test", {"collections": []})], [],
         "Invalid collections"),
        ([GraphNode("demo|x", "Test"), GraphNode("demo|x", "File")], [],
         "Conflicting labels"),
        ([GraphNode("demo|x", "Test", {"name": n}) for n in "ab"], [],
         "Conflicting values"),
        ([GraphNode("demo|x", "Test")],
         [GraphEdge("TESTS", "demo|x", "demo|x", {"evidence_uids": ["demo|x"]})],
         "missing evidence"),
        ([], [GraphEdge("TESTS", "demo|x", "demo|y")], "missing endpoint"),
        ([GraphNode("demo|x", "Test")], [GraphEdge("BAD", "demo", "demo|x")],
         "Unknown edge type"),
    ],
)
def test_snapshot_rejects_inconsistent_facts(
    nodes: list[GraphNode], edges: list[GraphEdge], message: str
) -> None:
    empty = GraphSnapshot("demo", "0" * 40, (), ())

    with pytest.raises(ValueError, match=message):
        empty.with_facts(nodes, edges)


def test_snapshot_rejects_duplicates() -> None:
    node = GraphNode("demo|x", "Test")
    edge = GraphEdge("TESTS", "demo", "demo|x")

    with pytest.raises(ValueError, match="Duplicate node"):
        GraphSnapshot("demo", "0" * 40, (node, node), ())
    with pytest.raises(ValueError, match="Duplicate edge"):
        GraphSnapshot("demo", "0" * 40, (node,), (edge, edge))


def test_same_fact_from_two_extractors_is_combined(tmp_path: Path) -> None:
    snapshot = _snapshot(tmp_path / "r", {"a.py": "def f(): pass\nf()\n"})
    call = next(edge for edge in snapshot.edges if edge.type == "CALLS")
    evidence = GraphNode("demo|evidence:1", "Evidence", {"source": "coverage"})
    again = GraphEdge(
        "CALLS",
        call.source_uid,
        call.target_uid,
        {"lines": [1, 7], "extractors": ["other"], "evidence_uids": [evidence.uid]},
    )

    merged = snapshot.with_facts([evidence], [again])

    calls = [edge for edge in merged.edges if edge.type == "CALLS"]
    assert len(calls) == 1
    assert calls[0].properties["file_path"] == "a.py"
    assert calls[0].properties["lines"] == [1, 7]
    assert calls[0].properties["extractors"] == ["other", "tree-sitter-python"]
    assert calls[0].properties["evidence_uids"] == [evidence.uid]
    assert calls[0].properties["collection"] == "code"
    assert calls[0].properties["relationship_ids"]
    assert calls[0].properties["source_locations"]


def test_cli_adds_facts_from_json(tmp_path: Path) -> None:
    snapshot = _snapshot(tmp_path / "r", {"a.py": "def f(): pass\n"})
    function = next(node for node in snapshot.nodes if node.label == "Function")
    test = GraphNode("demo|test:t", "Test", {"name": "t"})
    extra_statuses = {
        "code": "not_collected",
        "dependencies": "not_collected",
        "tests": "complete",
        "test_results": "not_collected",
        "coverage": "not_collected",
        "history": "not_collected",
        "evidence": "not_collected",
    }
    extra = GraphSnapshot(
        "demo",
        snapshot.commit_hash,
        (test,),
        (),
        collection_statuses=extra_statuses,
    ).to_dict()
    extra["edges"] = [
        {"type": "TESTS", "source_uid": test.uid, "target_uid": function.uid}
    ]
    facts, output = tmp_path / "facts.json", tmp_path / "graph.json"
    facts.write_text(json.dumps(extra))
    arguments = [
        str(tmp_path / "r"), "--name", "demo",
        "--facts", str(facts), "--json", str(output),
    ]

    assert main(arguments) == 0
    expected = snapshot.with_facts(
        [test],
        [GraphEdge("TESTS", test.uid, function.uid)],
        {"tests": "complete"},
    )
    assert json.loads(output.read_text()) == expected.to_dict()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"commit_hash": "f" * 40}, "Facts have commit_hash"),
        ({"schema_version": "0"}, "Facts have schema_version"),
        ({"nodes": [{"uid": "demo|x"}]}, "missing the field 'label'"),
        ({"nodes": ["x"]}, "invalid structure"),
        ({"nodes": [{"uid": 1, "label": "Test"}]}, "invalid structure"),
        ({"collection_statuses": None}, "missing collection_statuses"),
        ({"collection_statuses": []}, "invalid collection statuses"),
        ({"collection_statuses": {"tests": "done"}}, "Unsupported status 'done'"),
        ({"collection_statuses": {"test": "complete"}}, "Unknown collections"),
        (
            {"nodes": [{"uid": "demo|t", "label": "Test"}]},
            r"not marked complete or partial, such as 'demo\|t' \(tests\)",
        ),
        ({"incomplete_files": {"tests": ["a.py"]}}, "is not partial"),
        ({"incomplete_files": ["a.py"]}, "invalid incomplete files"),
    ],
)
def test_rejects_unusable_json_facts(change: dict[str, object], message: str) -> None:
    empty = GraphSnapshot("demo", "0" * 40, (), ())

    with pytest.raises(ValueError, match=message):
        empty.with_facts_from_dict({**empty.to_dict(), **change})


@pytest.mark.parametrize("status", ["complete", "partial"])
def test_accepts_empty_and_partial_facts(status: str) -> None:
    empty = GraphSnapshot("demo", "0" * 40, (), ())
    facts = {**empty.to_dict(), "collection_statuses": {"tests": status}}

    assert empty.with_facts_from_dict(facts).nodes == ()
    facts["nodes"] = [{"uid": "demo|t", "label": "Test"}]
    combined = empty.with_facts_from_dict(facts)
    assert [node.uid for node in combined.nodes] == ["demo|t"]
    assert combined.collection_statuses["tests"] == status


def test_syntax_error_makes_only_that_file_incomplete(tmp_path: Path) -> None:
    snapshot = _snapshot(tmp_path / "r", {"a.py": "def f(:\n", "b.py": "x = 1\n"})

    assert snapshot.collection_statuses["code"] == "partial"
    assert snapshot.incomplete_files == {"code": ["a.py"]}


def test_cli_writes_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    snapshot = _snapshot(tmp_path / "r", {"a.py": "def f(): pass\n"})
    output = tmp_path / "graph.json"

    assert main([str(tmp_path / "r"), "--name", "demo", "--json", str(output)]) == 0
    assert json.loads(output.read_text()) == snapshot.to_dict()
    assert "Function 1" in capsys.readouterr().out


def test_cli_reports_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(tmp_path / "missing")]) == 1
    assert "git rev-parse failed" in capsys.readouterr().err


def test_isolated_worktree_snapshot_cannot_be_stored_as_a_commit() -> None:
    snapshot = GraphSnapshot(
        "demo",
        "0" * 40,
        (),
        (),
        snapshot_id="tree:" + "1" * 40,
        snapshot_kind="isolated_worktree",
        base_commit_hash="0" * 40,
    )

    with pytest.raises(GraphStoreError, match="cannot be stored as committed"):
        GraphStore(object()).write(snapshot, expected_latest=None)


def test_isolated_worktree_rejects_facts_without_snapshot_identity() -> None:
    snapshot = GraphSnapshot(
        "demo",
        "0" * 40,
        (),
        (),
        snapshot_id="tree:" + "1" * 40,
        snapshot_kind="isolated_worktree",
        base_commit_hash="0" * 40,
    )
    facts = snapshot.to_dict()
    facts.pop("snapshot_id")

    with pytest.raises(ValueError, match="must identify the same snapshot"):
        snapshot.with_facts_from_dict(facts)
