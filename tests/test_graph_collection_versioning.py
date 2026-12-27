from __future__ import annotations

import pytest

pytest.importorskip("neo4j")

from knowledge_graph.graph_store import GraphStore
from knowledge_graph.model import GraphEdge, GraphNode, GraphSnapshot


class _Result:
    def __init__(self, written: int = 0) -> None:
        self.written = written

    def consume(self) -> None:
        return None

    def single(self, strict: bool = False) -> dict[str, int]:
        return {"written": self.written}


class _Transaction:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object], dict[str, object]]] = []

    def run(
        self,
        query: str,
        parameters: dict[str, object],
        **extra: object,
    ) -> _Result:
        self.calls.append((query, parameters, extra))
        return _Result(len(extra.get("rows", [])))


def test_missing_facts_close_only_for_complete_collections() -> None:
    transaction = _Transaction()
    parameters: dict[str, object] = {
        "repository": "demo",
        "sequence": 3,
        "write_id": "write",
        "complete_collections": ["code", "tests"],
    }

    GraphStore._close_missing(transaction, parameters)

    assert len(transaction.calls) == 2
    for query, used_parameters, _ in transaction.calls:
        assert "all(collection IN CASE" in query
        assert "collection IN $complete_collections" in query
        assert used_parameters is parameters
        assert used_parameters["complete_collections"] == ["code", "tests"]
    assert "'Test' IN labels(f)" in transaction.calls[0][0]
    assert "type(f) = 'DEPENDS_ON' THEN 'dependencies'" in transaction.calls[1][0]


@pytest.mark.parametrize(
    ("status", "written"),
    [
        ("complete", True),
        ("partial", True),
        ("failed", False),
        ("not_collected", False),
    ],
)
def test_nodes_are_upserted_only_for_collected_statuses(
    status: str, written: bool
) -> None:
    transaction = _Transaction()
    snapshot = GraphSnapshot(
        "demo",
        "a" * 40,
        (GraphNode("demo|test:one", "Test", {"collection": "tests"}),),
        (),
        collection_statuses={
            "code": "not_collected",
            "dependencies": "not_collected",
            "tests": status,
            "test_results": "not_collected",
            "coverage": "not_collected",
            "history": "not_collected",
            "evidence": "not_collected",
        },
    )

    GraphStore._write_nodes(transaction, snapshot, {})

    assert bool(transaction.calls) is written
    if written:
        assert transaction.calls[0][2]["rows"] == [
            {"uid": "demo|test:one", "properties": {"collection": "tests"}}
        ]


def test_partial_to_complete_recovery_enables_upsert_and_closure() -> None:
    node = GraphNode("demo|test:one", "Test", {"collection": "tests"})
    partial = GraphSnapshot(
        "demo",
        "a" * 40,
        (node,),
        (),
        collection_statuses={
            "code": "not_collected",
            "dependencies": "not_collected",
            "tests": "partial",
            "test_results": "not_collected",
            "coverage": "not_collected",
            "history": "not_collected",
            "evidence": "not_collected",
        },
    )
    complete_statuses = dict(partial.collection_statuses, tests="complete")
    complete = GraphSnapshot(
        "demo", "b" * 40, (node,), (), collection_statuses=complete_statuses
    )
    partial_transaction = _Transaction()
    complete_transaction = _Transaction()

    GraphStore._write_nodes(partial_transaction, partial, {})
    GraphStore._write_nodes(complete_transaction, complete, {})
    GraphStore._close_missing(
        complete_transaction,
        {
            "repository": "demo",
            "sequence": 1,
            "write_id": "write",
            "complete_collections": [
                name
                for name, status in complete.collection_statuses.items()
                if status == "complete"
            ],
        },
    )

    assert len(partial_transaction.calls) == 1
    assert len(complete_transaction.calls) == 3
    assert complete_transaction.calls[0][2]["rows"] == [
        {"uid": "demo|test:one", "properties": {"collection": "tests"}}
    ]
    assert all(
        call[1]["complete_collections"] == ["tests"]
        for call in complete_transaction.calls[1:]
    )


@pytest.mark.parametrize(
    ("coverage_status", "written"),
    [
        ("complete", True),
        ("partial", True),
        ("failed", False),
        ("not_collected", False),
    ],
)
def test_shared_edges_require_every_collection_to_be_writable(
    coverage_status: str, written: bool
) -> None:
    transaction = _Transaction()
    snapshot = GraphSnapshot(
        "demo",
        "a" * 40,
        (
            GraphNode("demo|test:one", "Test"),
            GraphNode("demo|function:one", "Function"),
        ),
        (
            GraphEdge(
                "TESTS",
                "demo|test:one",
                "demo|function:one",
                {
                    "collections": ["coverage", "tests"],
                    "collection": "tests",
                },
            ),
        ),
        collection_statuses={
            "code": "not_collected",
            "dependencies": "not_collected",
            "tests": "partial",
            "test_results": "not_collected",
            "coverage": coverage_status,
            "history": "not_collected",
            "evidence": "not_collected",
        },
    )

    GraphStore._write_edges(transaction, snapshot, {})

    assert bool(transaction.calls) is written
    if written:
        assert transaction.calls[0][2]["rows"][0]["uid"] == (
            "TESTS|demo|test:one|demo|function:one"
        )


def test_schema_versions_are_compared_as_numbers() -> None:
    from knowledge_graph.graph_store import _version_order

    assert _version_order("1.10") > _version_order("1.9") > _version_order("1.4")
