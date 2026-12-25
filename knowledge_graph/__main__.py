"""Command line entry point: ``python -m knowledge_graph <repository>``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from knowledge_graph.ingest import IngestError, snapshot_repository, store_snapshot
from knowledge_graph.model import GraphSnapshot
from ingestion.pipeline import RepositoryAnalysisError
from ingestion.repository_loader import RepositoryLoadError


def _store(snapshot: GraphSnapshot, repository_path: str) -> str:
    try:
        from neo4j import GraphDatabase
        from neo4j.exceptions import DriverError, Neo4jError
    except ImportError as error:
        raise IngestError(
            "The Neo4j driver is missing; run "
            "'pip install -r knowledge_graph/requirements.txt'."
        ) from error

    from knowledge_graph.graph_store import GraphStore
    from knowledge_graph.versioning import GraphStoreError

    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        raise IngestError("Set NEO4J_PASSWORD to use --neo4j.")
    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    try:
        with GraphDatabase.driver(uri, auth=(user, password)) as driver:
            store = GraphStore(driver, os.environ.get("NEO4J_DATABASE"))
            stored = store_snapshot(snapshot, repository_path, store)
    except (DriverError, Neo4jError, GraphStoreError) as error:
        raise IngestError(f"Could not store the graph in {uri}: {error}") from error
    return f"Stored in {uri} as commit number {stored.sequence}"


def main(argv: Sequence[str] | None = None) -> int:
    """Build a repository's graph and optionally save it."""
    parser = argparse.ArgumentParser(
        prog="python -m knowledge_graph",
        description="Build the knowledge graph of a repository's current commit.",
    )
    parser.add_argument("repository_path", help="path to the Git working tree")
    parser.add_argument(
        "--name", help="repository name in the graph (default: directory name)"
    )
    parser.add_argument(
        "--facts",
        type=Path,
        action="append",
        default=[],
        help="add facts from another extractor's JSON file (repeatable)",
    )
    parser.add_argument("--json", type=Path, help="write the graph to this file")
    parser.add_argument(
        "--neo4j",
        action="store_true",
        help="store the graph in Neo4j, using NEO4J_URI, NEO4J_USER, "
        "NEO4J_PASSWORD and NEO4J_DATABASE",
    )
    arguments = parser.parse_args(argv)

    try:
        snapshot = snapshot_repository(arguments.repository_path, arguments.name)
        for facts_path in arguments.facts:
            try:
                facts = json.loads(facts_path.read_text(encoding="utf-8"))
                if not isinstance(facts, dict):
                    raise ValueError("Facts must be a JSON object.")
                snapshot = snapshot.with_facts_from_dict(facts)
                print(
                    f"Accepted {len(facts.get('nodes', []))} nodes and "
                    f"{len(facts.get('edges', []))} edges from {facts_path}"
                )
            except ValueError as error:
                raise IngestError(f"Could not use {facts_path}: {error}") from error
        print(f"Repository: {snapshot.repository}")
        print(f"Commit: {snapshot.commit_hash}")
        for title, names in (
            ("Nodes", Counter(node.label for node in snapshot.nodes)),
            ("Edges", Counter(edge.type for edge in snapshot.edges)),
        ):
            details = ", ".join(f"{name} {names[name]}" for name in sorted(names))
            print(f"{title}: {names.total()} ({details})")
        if arguments.json:
            arguments.json.write_text(
                json.dumps(snapshot.to_dict(), indent=2) + "\n", encoding="utf-8"
            )
            print(f"Wrote {arguments.json}")
        if arguments.neo4j:
            print(_store(snapshot, arguments.repository_path))
    except (
        IngestError,
        OSError,
        RepositoryAnalysisError,
        RepositoryLoadError,
        ValueError,
    ) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
