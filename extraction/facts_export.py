"""Write Person 2's facts (tests, dependencies, history, evidence) as JSON.

    python -m extraction.facts_export path/to/repo --name my-project --out output/facts.json
    python -m extraction.facts_export path/to/repo --name my-project --out output/facts.json --run-tests

Then load them with:  python -m knowledge_graph path/to/repo --name my-project --facts output/facts.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from extraction.dependency_extractor import build_dependency_edges
from extraction.evidence_collector import build_history_facts
from extraction.pytest_links import build_test_facts, run_tests_with_coverage
from ingestion.pipeline import RepositoryAnalysisError, analyze_repository
from ingestion.repository_loader import RepositoryLoadError
from knowledge_graph.model import GraphEdge, GraphNode, GraphSnapshot
from knowledge_graph.normalization import build_snapshot


def build_facts(
    repository_path: str | Path,
    repository: str | None = None,
    junit_path: Path | None = None,
    coverage_path: Path | None = None,
    history_limit: int = 200,
) -> tuple[GraphSnapshot, dict[str, object]]:
    """Return the snapshot extended with Person 2's facts, and a short report."""
    root = Path(repository_path).resolve()
    analysis = analyze_repository(root)
    base = build_snapshot(analysis, repository or root.name)

    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    test_nodes, test_edges, report = build_test_facts(
        analysis, base, junit_path, coverage_path, root
    )
    nodes += test_nodes
    edges += test_edges
    dependency_edges = build_dependency_edges(analysis, base)
    edges += dependency_edges
    history_nodes, history_edges = build_history_facts(root, base, history_limit)
    nodes += history_nodes
    edges += history_edges
    report["depends_on_edges"] = len(dependency_edges)
    report["history_nodes"] = len(history_nodes)
    report["history_edges"] = len(history_edges)
    # Raises ValueError if any fact points at a missing node.
    return base.with_facts(nodes, edges), {
        **report,
        "new_nodes": nodes,
        "new_edges": edges,
    }


def _facts_dict(snapshot: GraphSnapshot, nodes, edges) -> dict[str, object]:
    return {
        "schema_version": snapshot.schema_version,
        "repository": snapshot.repository,
        "commit_hash": snapshot.commit_hash,
        "nodes": [{"uid": n.uid, "label": n.label, "properties": n.properties} for n in nodes],
        "edges": [
            {
                "type": e.type,
                "source_uid": e.source_uid,
                "target_uid": e.target_uid,
                "properties": e.properties,
            }
            for e in edges
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export tests, dependencies, history and evidence.")
    parser.add_argument("repository_path")
    parser.add_argument("--name", help="repository name in the graph (default: directory name)")
    parser.add_argument("--out", type=Path, default=Path("output/facts.json"))
    parser.add_argument("--run-tests", action="store_true", help="run pytest with per-test coverage first")
    parser.add_argument("--junit", type=Path, help="existing pytest junit xml report")
    parser.add_argument("--coverage", type=Path, help="existing coverage json with contexts")
    parser.add_argument("--history-limit", type=int, default=200)
    arguments = parser.parse_args(argv)

    try:
        junit, coverage = arguments.junit, arguments.coverage
        if arguments.run_tests:
            junit, coverage = run_tests_with_coverage(
                Path(arguments.repository_path).resolve(),
                Path(tempfile.mkdtemp(prefix="evomind-tests-")),
            )
        # Reports must describe the same commit that is analyzed here.
        snapshot, report = build_facts(
            arguments.repository_path, arguments.name, junit, coverage, arguments.history_limit
        )
        nodes, edges = report.pop("new_nodes"), report.pop("new_edges")
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_text(
            json.dumps(_facts_dict(snapshot, nodes, edges), indent=2) + "\n", encoding="utf-8"
        )
    except (RepositoryAnalysisError, RepositoryLoadError, RuntimeError, OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"Repository: {snapshot.repository}  Commit: {snapshot.commit_hash}")
    for key, value in report.items():
        print(f"{key}: {value}")
    print(f"Wrote {arguments.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
