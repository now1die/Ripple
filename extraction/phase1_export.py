"""Export and validate the Phase 1 code, evidence, and graph artifacts."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from extraction.evidence_collector import utc_now
from extraction.languages import adapter_for
from extraction.facts_export import build_facts_from_analysis
from extraction.pytest_links import run_tests_with_coverage
from extraction.secret_redaction import (
    SecretRedactionConfig,
    redact_artifacts,
    redact_text,
)
from ingestion.pipeline import (
    RepositoryAnalysisError,
    RepositoryAnalysisResult,
    analyze_tree_snapshot,
    analyze_repository,
)
from ingestion.repository_loader import RepositoryLoadError
from ingestion.worktree_snapshot import (
    WorktreeSnapshotError,
    create_worktree_tree,
)
from knowledge_graph.model import GraphEdge, GraphNode, GraphSnapshot

CONTRACT_VERSION = "1.5"
_SCHEMA_DIRECTORY = Path(__file__).parents[1] / "docs" / "contract" / "schemas"


def _node_dict(node: GraphNode) -> dict[str, object]:
    return {
        "uid": node.uid,
        "label": node.label,
        "properties": node.properties,
    }


def _edge_dict(edge: GraphEdge) -> dict[str, object]:
    return {
        "uid": edge.uid,
        "type": edge.type,
        "source_uid": edge.source_uid,
        "target_uid": edge.target_uid,
        "properties": edge.properties,
    }


def _section(status: str, items: list[dict[str, object]]) -> dict[str, object]:
    return {
        "status": status,
        "items": items if status in {"complete", "partial"} else None,
    }


def build_documents(
    analysis: RepositoryAnalysisResult,
    repository: str | None = None,
    junit_path: Path | None = None,
    coverage_path: Path | None = None,
    history_limit: int = 200,
    redaction_config: SecretRedactionConfig | None = None,
) -> dict[str, dict[str, object]]:
    """Build the three compatible artifacts from one committed analysis."""
    repository_name = repository or analysis.repository_path.name
    snapshot, _ = build_facts_from_analysis(
        analysis,
        repository_name,
        junit_path,
        coverage_path,
        history_limit,
    )
    repository_path = str(analysis.repository_path)
    snapshot_provenance = analysis.snapshot_provenance or {
        "base_ref": None,
        "included_paths": [file.file_path for file in analysis.files],
        "blob_manifest": [],
        "excluded_paths": [],
        "deleted_paths": [],
    }
    generated_at = utc_now()
    metadata = {
        "schema_version": CONTRACT_VERSION,
        "repository": snapshot.repository,
        "repository_path": repository_path,
        "commit_hash": snapshot.commit_hash,
        "generated_at": generated_at,
        "snapshot_id": snapshot.snapshot_id,
        "snapshot_kind": snapshot.snapshot_kind,
        "base_commit_hash": snapshot.base_commit_hash,
        "snapshot_provenance": snapshot_provenance,
        "collection_statuses": dict(snapshot.collection_statuses),
        "incomplete_files": dict(snapshot.incomplete_files),
    }

    files: list[dict[str, object]] = []
    for file in analysis.files:
        extraction = file.extraction_result
        adapter = adapter_for(file.detection.language)
        files.append(
            {
                "path": file.file_path,
                "detection": {
                    "language": file.detection.language,
                    "category": file.detection.category,
                    "format": file.detection.format,
                },
                "origin": {
                    "kind": file.origin.origin,
                    "reason": file.origin.reason,
                },
                "parser": {
                    "supported": adapter is not None,
                    "attempted": extraction is not None,
                    "name": (
                        adapter.extractor_name(file.detection.language)
                        if extraction is not None
                        else None
                    ),
                    "result": extraction.to_dict() if extraction is not None else None,
                },
            }
        )
    code = {
        **metadata,
        "files": files,
    }

    nodes_by_collection: dict[str, list[GraphNode]] = {}
    for node in snapshot.nodes:
        collection = node.properties.get("collection")
        if isinstance(collection, str):
            nodes_by_collection.setdefault(collection, []).append(node)
    edges_by_collection: dict[str, list[GraphEdge]] = {}
    for edge in snapshot.edges:
        collection = edge.properties.get("collection")
        if isinstance(collection, str):
            edges_by_collection.setdefault(collection, []).append(edge)

    test_links = [
        edge
        for edge in snapshot.edges
        if edge.type == "TESTS"
        and "tests" in (edge.properties.get("collections") or ["tests"])
    ]
    coverage_links = [
        edge
        for edge in snapshot.edges
        if edge.type == "TESTS"
        and "coverage" in (edge.properties.get("collections") or [])
    ]
    evidence = {
        **metadata,
        "tests": {
            "status": snapshot.collection_statuses["tests"],
            "items": _section(
                snapshot.collection_statuses["tests"],
                [
                    _node_dict(node)
                    for node in nodes_by_collection.get("tests", [])
                    if node.label == "Test"
                ],
            )["items"],
            "links": _section(
                snapshot.collection_statuses["tests"],
                [_edge_dict(edge) for edge in test_links],
            )["items"],
        },
        "test_results": {
            "status": snapshot.collection_statuses["test_results"],
            "runs": _section(
                snapshot.collection_statuses["test_results"],
                [
                    _node_dict(node)
                    for node in nodes_by_collection.get("test_results", [])
                    if node.label == "CIRun"
                ],
            )["items"],
            "observations": _section(
                snapshot.collection_statuses["test_results"],
                [
                    _edge_dict(edge)
                    for edge in edges_by_collection.get("test_results", [])
                    if edge.type == "OBSERVED_IN"
                ],
            )["items"],
        },
        "coverage": {
            "status": snapshot.collection_statuses["coverage"],
            "evidence": _section(
                snapshot.collection_statuses["coverage"],
                [
                    _node_dict(node)
                    for node in nodes_by_collection.get("coverage", [])
                    if node.label == "Evidence"
                ],
            )["items"],
            "test_links": _section(
                snapshot.collection_statuses["coverage"],
                [_edge_dict(edge) for edge in coverage_links],
            )["items"],
        },
        "dependencies": {
            "status": snapshot.collection_statuses["dependencies"],
            "edges": _section(
                snapshot.collection_statuses["dependencies"],
                [_edge_dict(edge) for edge in edges_by_collection.get("dependencies", [])],
            )["items"],
        },
        "history": {
            "status": snapshot.collection_statuses["history"],
            "commits": _section(
                snapshot.collection_statuses["history"],
                [
                    _node_dict(node)
                    for node in nodes_by_collection.get("history", [])
                    if node.label == "Commit"
                ],
            )["items"],
            "references": _section(
                snapshot.collection_statuses["history"],
                [
                    _node_dict(node)
                    for node in nodes_by_collection.get("history", [])
                    if node.label == "IssueReference"
                ],
            )["items"],
            "edges": _section(
                snapshot.collection_statuses["history"],
                [_edge_dict(edge) for edge in edges_by_collection.get("history", [])],
            )["items"],
        },
        "evidence": {
            "status": snapshot.collection_statuses["evidence"],
            "items": _section(
                snapshot.collection_statuses["evidence"],
                [
                    _node_dict(node)
                    for node in snapshot.nodes
                    if node.label == "Evidence"
                ],
            )["items"],
        },
    }
    documents = {
        "code": code,
        "evidence": evidence,
        "graph": {
            **snapshot.to_dict(),
            "repository_path": repository_path,
            "generated_at": generated_at,
        },
    }
    return redact_artifacts(documents, redaction_config)


def _graph_snapshot(document: dict[str, object]) -> GraphSnapshot:
    """Reconstruct the validated graph snapshot for optional Neo4j storage."""
    return GraphSnapshot(
        repository=document["repository"],
        commit_hash=document["commit_hash"],
        nodes=tuple(
            GraphNode(node["uid"], node["label"], node["properties"])
            for node in document["nodes"]
        ),
        edges=tuple(
            GraphEdge(
                edge["type"],
                edge["source_uid"],
                edge["target_uid"],
                edge["properties"],
            )
            for edge in document["edges"]
        ),
        schema_version=document["schema_version"],
        collection_statuses=document["collection_statuses"],
        snapshot_id=document["snapshot_id"],
        snapshot_kind=document["snapshot_kind"],
        base_commit_hash=document["base_commit_hash"],
        incomplete_files=document["incomplete_files"],
    )


def _validate_graph_integrity(document: dict[str, object]) -> None:
    try:
        _graph_snapshot(document)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"graph.json failed integrity validation: {error}") from error


def validate_documents(documents: dict[str, dict[str, object]]) -> None:
    """Validate all artifacts against the checked-in Draft 2020-12 schemas."""
    identity_fields = (
        "schema_version",
        "repository",
        "repository_path",
        "commit_hash",
        "generated_at",
        "snapshot_id",
        "snapshot_kind",
        "base_commit_hash",
    )
    identities = {
        tuple(documents[name].get(field) for field in identity_fields)
        + (
            tuple(sorted(documents[name].get("collection_statuses", {}).items()))
            if isinstance(documents[name].get("collection_statuses"), dict)
            else None,
            json.dumps(documents[name].get("incomplete_files"), sort_keys=True),
        )
        for name in ("code", "evidence", "graph")
    }
    if len(identities) != 1:
        raise ValueError(
            "code.json, evidence.json, and graph.json must share schema version, "
            "repository, commit, generation timestamp, collection statuses, and "
            "incomplete files."
        )
    redaction_configurations = set()
    for name in ("code", "evidence", "graph"):
        redaction = documents[name].get("source_redaction")
        if not isinstance(redaction, dict):
            raise ValueError(f"{name}.json must include source redaction metadata.")
        redaction_configurations.add(
            (
                redaction.get("enabled"),
                redaction.get("ruleset"),
                redaction.get("custom_values_configured"),
            )
        )
    if len(redaction_configurations) != 1:
        raise ValueError(
            "code.json, evidence.json, and graph.json must share source "
            "redaction settings."
        )
    _validate_graph_integrity(documents["graph"])
    for name in ("code", "evidence", "graph"):
        schema_path = _SCHEMA_DIRECTORY / f"{name}.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as error:
            raise ValueError(
                f"{schema_path.name} is not a valid Draft 2020-12 schema: {error}"
            ) from error
        validator = Draft202012Validator(schema)
        errors = sorted(
            validator.iter_errors(documents[name]),
            key=lambda error: tuple(str(part) for part in error.absolute_path),
        )
        if errors:
            first = errors[0]
            location = ".".join(str(part) for part in first.absolute_path) or "<root>"
            raise ValueError(
                f"{name}.json does not match {schema_path.name} at "
                # The library's message quotes the value, which could be a secret.
                f"{location}: it fails the {first.validator!r} rule"
            )


def _write_documents(
    documents: dict[str, dict[str, object]],
    output_directory: Path,
    *,
    repository_path: Path | None = None,
    neo4j_uri: str | None = None,
    neo4j_database: str | None = None,
    neo4j_user: str | None = None,
    neo4j_password: str | None = None,
) -> dict[str, Path]:
    validate_documents(documents)
    if neo4j_uri is not None:
        if repository_path is None:
            raise ValueError("A repository path is required for Neo4j storage.")
        if (neo4j_user is None) != (neo4j_password is None):
            raise ValueError(
                "Set both Neo4j username and password, or neither."
            )
        graph_document = documents["graph"]
        if graph_document["snapshot_kind"] != "committed":
            raise ValueError(
                "Neo4j storage only supports committed snapshots; isolated "
                "worktree snapshots are not Git history."
            )
        from neo4j import GraphDatabase
        from neo4j.exceptions import Neo4jError

        from knowledge_graph.graph_store import GraphStore
        from knowledge_graph.ingest import IngestError, store_snapshot
        from knowledge_graph.versioning import GraphStoreError

        auth = (
            (neo4j_user, neo4j_password)
            if neo4j_user is not None and neo4j_password is not None
            else None
        )
        try:
            driver = GraphDatabase.driver(neo4j_uri, auth=auth)
            try:
                store_snapshot(
                    _graph_snapshot(graph_document),
                    repository_path,
                    GraphStore(driver, neo4j_database),
                )
            finally:
                driver.close()
        except (IngestError, GraphStoreError, Neo4jError) as error:
            raise RuntimeError(
                f"Neo4j storage failed for repository "
                f"{graph_document['repository']!r}: {error}"
            ) from error
    output_directory.mkdir(parents=True, exist_ok=True)
    paths = {
        name: output_directory / f"{name}.json"
        for name in ("code", "evidence", "graph")
    }
    for name, path in paths.items():
        path.write_text(
            json.dumps(documents[name], indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
    return paths


def export_phase1(
    repository_path: str | Path,
    output_directory: str | Path,
    repository: str | None = None,
    *,
    run_tests: bool = False,
    junit_path: Path | None = None,
    coverage_path: Path | None = None,
    history_limit: int = 200,
    redaction_config: SecretRedactionConfig | None = None,
    worktree_snapshot: bool = False,
    exclude_paths: tuple[str, ...] = (),
    neo4j_uri: str | None = None,
    neo4j_database: str | None = None,
    neo4j_user: str | None = None,
    neo4j_password: str | None = None,
) -> dict[str, Path]:
    """Analyze one committed or isolated worktree snapshot and export its artifacts."""
    if run_tests and (junit_path is not None or coverage_path is not None):
        raise ValueError(
            "--run-tests cannot be combined with supplied JUnit or coverage reports."
        )
    if worktree_snapshot and (
        run_tests or junit_path is not None or coverage_path is not None
    ):
        raise ValueError(
            "Test and coverage reports are not supported for isolated worktree "
            "snapshots because they require matching snapshot-specific metadata."
        )
    if worktree_snapshot:
        source_root = Path(repository_path).resolve()
        with create_worktree_tree(
            source_root,
            exclude_paths=exclude_paths,
        ) as captured:
            provenance = {
                "base_ref": captured.base_ref,
                "included_paths": list(captured.included_paths),
                "blob_manifest": list(captured.blob_manifest),
                "excluded_paths": list(captured.excluded_paths),
                "deleted_paths": list(captured.deleted_paths),
            }
            analysis = analyze_tree_snapshot(
                source_root,
                captured.git_repository_path,
                captured.tree_hash,
                captured.base_commit_hash,
                provenance,
            )
            _report_failed_files(analysis)
            documents = build_documents(
                analysis,
                repository,
                junit_path,
                coverage_path,
                history_limit,
                redaction_config,
            )
            return _write_documents(
                documents,
                Path(output_directory),
                repository_path=source_root,
                neo4j_uri=neo4j_uri,
                neo4j_database=neo4j_database,
                neo4j_user=neo4j_user,
                neo4j_password=neo4j_password,
            )

    analysis = analyze_repository(repository_path)
    _report_failed_files(analysis)

    if run_tests:
        with tempfile.TemporaryDirectory(prefix="evomind-test-reports-") as directory:
            junit, coverage = run_tests_with_coverage(
                Path(repository_path),
                Path(directory),
                analysis.commit_hash,
            )
            documents = build_documents(
                analysis,
                repository,
                junit,
                coverage,
                history_limit,
                redaction_config,
            )
            return _write_documents(
                documents,
                Path(output_directory),
                repository_path=Path(repository_path),
                neo4j_uri=neo4j_uri,
                neo4j_database=neo4j_database,
                neo4j_user=neo4j_user,
                neo4j_password=neo4j_password,
            )

    documents = build_documents(
        analysis,
        repository,
        junit_path,
        coverage_path,
        history_limit,
        redaction_config,
    )
    return _write_documents(
        documents,
        Path(output_directory),
        repository_path=Path(repository_path),
        neo4j_uri=neo4j_uri,
        neo4j_database=neo4j_database,
        neo4j_user=neo4j_user,
        neo4j_password=neo4j_password,
    )


def _report_failed_files(analysis: RepositoryAnalysisResult) -> None:
    for file in analysis.failed_files:
        reason = redact_text(str(file.failure))
        print(f"Could not analyze {file.file_path}: {reason}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m extraction.phase1_export",
        description="Export validated code, evidence, and graph snapshots.",
    )
    parser.add_argument("repository_path", help="path to a Git working tree")
    parser.add_argument("--name", help="repository name used in graph identifiers")
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    parser.add_argument("--history-limit", type=int, default=200)
    parser.add_argument(
        "--no-secret-redaction",
        action="store_true",
        help="export detected secret values without redaction (unsafe)",
    )
    parser.add_argument("--run-tests", action="store_true")
    parser.add_argument("--junit", type=Path)
    parser.add_argument("--coverage", type=Path)
    parser.add_argument(
        "--neo4j-uri",
        default=os.environ.get("NEO4J_URI"),
        help="optionally store the committed graph in Neo4j (or set NEO4J_URI)",
    )
    parser.add_argument("--neo4j-database", default=os.environ.get("NEO4J_DATABASE"))
    parser.add_argument(
        "--worktree-snapshot",
        action="store_true",
        help="include current working-tree and non-ignored untracked changes in an isolated Git tree",
    )
    parser.add_argument(
        "--exclude-path",
        action="append",
        default=[],
        help="exclude this repository-relative path from a worktree snapshot (repeatable)",
    )
    arguments = parser.parse_args(argv)

    try:
        paths = export_phase1(
            arguments.repository_path,
            arguments.out_dir,
            arguments.name,
            run_tests=arguments.run_tests,
            junit_path=arguments.junit,
            coverage_path=arguments.coverage,
            history_limit=arguments.history_limit,
            redaction_config=SecretRedactionConfig(
                enabled=not arguments.no_secret_redaction
            ),
            worktree_snapshot=arguments.worktree_snapshot,
            exclude_paths=tuple(arguments.exclude_path),
            neo4j_uri=arguments.neo4j_uri,
            neo4j_database=arguments.neo4j_database,
            neo4j_user=os.environ.get("NEO4J_USER"),
            neo4j_password=os.environ.get("NEO4J_PASSWORD"),
        )
    except (
        RepositoryAnalysisError,
        RepositoryLoadError,
        WorktreeSnapshotError,
        OSError,
        RuntimeError,
        ValueError,
    ) as error:
        print(str(error), file=sys.stderr)
        return 1

    for name, path in paths.items():
        print(f"Wrote {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
