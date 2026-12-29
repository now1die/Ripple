from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from gnn.graph_loader import (
    RippleGraphLoaderError,
    UnsupportedSchemaVersionError,
    load_ripple_snapshot,
)
from knowledge_graph.entity_ids import commit_uid, edge_uid, node_uid

_REPOSITORY = "fixture"
_COMMIT = "a" * 40
_COLLECTION_STATUSES = {
    "code": "complete",
    "dependencies": "not_collected",
    "tests": "not_collected",
    "test_results": "not_collected",
    "coverage": "not_collected",
    "history": "not_collected",
    "evidence": "not_collected",
}


def _node(uid: str, label: str, properties: dict[str, object] | None = None):
    return {
        "uid": uid,
        "label": label,
        "properties": properties or {},
    }


def _edge(
    relation: str,
    source_uid: str,
    target_uid: str,
    properties: dict[str, object] | None = None,
    uid: str | None = None,
):
    return {
        "uid": uid or edge_uid(relation, source_uid, target_uid),
        "type": relation,
        "source_uid": source_uid,
        "target_uid": target_uid,
        "properties": properties or {},
    }


def _graph(
    nodes: list[dict[str, object]] | None = None,
    edges: list[dict[str, object]] | None = None,
    *,
    version: str = "1.2",
    repository: str = _REPOSITORY,
    commit_hash: str = _COMMIT,
) -> dict[str, object]:
    document: dict[str, object] = {
        "schema_version": version,
        "repository": repository,
        "commit_hash": commit_hash,
        "snapshot_id": f"commit:{commit_hash}",
        "snapshot_kind": "committed",
        "base_commit_hash": commit_hash,
        "collection_statuses": dict(_COLLECTION_STATUSES),
        "nodes": nodes or [],
        "edges": edges or [],
    }
    if version in {"1.3", "1.4", "1.5"}:
        document.update(
            {
                "repository_path": "fixture",
                "generated_at": "2026-01-01T00:00:00Z",
                "source_redaction": {
                    "enabled": True,
                    "ruleset": "test-rules",
                    "redacted_occurrences": 0,
                    "custom_values_configured": 0,
                },
            }
        )
    if version in {"1.4", "1.5"}:
        document["incomplete_files"] = {}
    return document


def _companion_v15(role: str) -> dict[str, object]:
    document: dict[str, object] = {
        "schema_version": "1.5",
        "repository": _REPOSITORY,
        "repository_path": "fixture",
        "commit_hash": _COMMIT,
        "generated_at": "2026-01-01T00:00:00Z",
        "snapshot_id": f"commit:{_COMMIT}",
        "snapshot_kind": "committed",
        "base_commit_hash": _COMMIT,
        "snapshot_provenance": {
            "base_ref": None,
            "included_paths": [],
            "blob_manifest": [],
            "excluded_paths": [],
            "deleted_paths": [],
        },
        "collection_statuses": dict(_COLLECTION_STATUSES),
        "incomplete_files": {},
        "source_redaction": {
            "enabled": True,
            "ruleset": "test-rules",
            "redacted_occurrences": 0,
            "custom_values_configured": 0,
        },
    }
    if role == "code":
        document["files"] = []
    else:
        document.update(
            {
                "tests": {
                    "status": "not_collected",
                    "items": [],
                    "links": [],
                },
                "test_results": {
                    "status": "not_collected",
                    "runs": [],
                    "observations": [],
                },
                "coverage": {
                    "status": "not_collected",
                    "evidence": [],
                    "test_links": [],
                },
                "dependencies": {"status": "not_collected", "edges": []},
                "history": {
                    "status": "not_collected",
                    "commits": [],
                    "references": [],
                    "edges": [],
                },
                "evidence": {"status": "not_collected", "items": []},
            }
        )
    return document


def _write(path: Path, document: object) -> Path:
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _load(tmp_path: Path, graph: dict[str, object], **kwargs):
    return load_ripple_snapshot(_write(tmp_path / "graph.json", graph), **kwargs)


def test_loads_heterogeneous_graph_and_preserves_special_endpoints(
    tmp_path: Path,
) -> None:
    file_uid = node_uid(_REPOSITORY, "file:src/service.py")
    function_uid = node_uid(_REPOSITORY, "function:src.service.run")
    method_uid = node_uid(_REPOSITORY, "method:src.service.Worker.run")
    test_uid = node_uid(_REPOSITORY, "test:tests/test_service.py::test_run")
    current_commit_uid = commit_uid(_REPOSITORY, _COMMIT)
    graph = _graph(
        nodes=[
            _node(file_uid, "File", {"file_path": "src/service.py"}),
            _node(function_uid, "Function", {"name": "run"}),
            _node(method_uid, "Method", {"name": "run"}),
            _node(test_uid, "Test", {"name": "test_run"}),
        ],
        edges=[
            _edge("CONTAINS", _REPOSITORY, file_uid),
            _edge("DEFINES", file_uid, function_uid, {"lines": [2]}),
            _edge("TESTS", test_uid, function_uid),
            _edge("TESTS", test_uid, method_uid),
            _edge("MODIFIES", current_commit_uid, file_uid),
        ],
    )

    loaded = _load(tmp_path, graph)

    assert loaded.data.node_types == ["Commit", "File", "Function", "Method", "Repository", "Test"]
    assert ("Repository", "CONTAINS", "File") in loaded.data.edge_types
    assert ("Commit", "MODIFIES", "File") in loaded.data.edge_types
    assert ("Test", "TESTS", "Function") in loaded.data.edge_types
    assert ("Test", "TESTS", "Method") in loaded.data.edge_types
    assert loaded.data["Repository"].uid == [_REPOSITORY]
    assert loaded.data["Repository"].origin == ["special_entity"]
    assert loaded.data["Commit"].uid == [current_commit_uid]
    assert loaded.data["Commit"].origin == ["special_entity"]
    assert loaded.special_node_uids == tuple(sorted((_REPOSITORY, current_commit_uid)))
    assert loaded.data["File"].properties[0] == {"file_path": "src/service.py"}
    assert loaded.data["File"].num_nodes == 1

    contains = loaded.data["Repository", "CONTAINS", "File"]
    modifies = loaded.data["Commit", "MODIFIES", "File"]
    assert contains.edge_index.tolist() == [[0], [0]]
    assert modifies.edge_index.tolist() == [[0], [0]]
    assert contains.edge_index.dtype == torch.long
    assert contains.edge_index.device.type == "cpu"
    assert loaded.validation_report.is_valid


def test_preserves_edge_uids_properties_and_candidate_claim_semantics(
    tmp_path: Path,
) -> None:
    source_uid = node_uid(_REPOSITORY, "function:source")
    claim_uid = node_uid(_REPOSITORY, "claim:uncertain")
    edge = _edge(
        "ABOUT",
        claim_uid,
        source_uid,
        {"status": "ambiguous"},
        uid="original-edge-id",
    )
    loaded = _load(
        tmp_path,
        _graph(
            nodes=[
                _node(source_uid, "Function"),
                _node(claim_uid, "CandidateClaim", {"status": "ambiguous"}),
            ],
            edges=[edge],
        ),
    )

    edge_type = ("CandidateClaim", "ABOUT", "Function")
    assert loaded.data[edge_type].uid == ["original-edge-id"]
    assert loaded.data[edge_type].properties == [{"status": "ambiguous"}]
    assert loaded.edge_uid_by_type[edge_type] == ("original-edge-id",)
    assert edge_type in loaded.data.edge_types


def test_does_not_synthesize_unreferenced_special_nodes(tmp_path: Path) -> None:
    loaded = _load(tmp_path, _graph())

    assert loaded.data.node_types == []
    assert loaded.data.edge_types == []
    assert loaded.special_node_uids == ()
    assert loaded.uid_to_index == {}


def test_explicit_current_commit_node_is_not_replaced_by_a_special_node(
    tmp_path: Path,
) -> None:
    current_commit_uid = commit_uid(_REPOSITORY, _COMMIT)
    file_uid = node_uid(_REPOSITORY, "file:current.py")
    loaded = _load(
        tmp_path,
        _graph(
            nodes=[
                _node(current_commit_uid, "Commit", {"commit_hash": _COMMIT}),
                _node(file_uid, "File"),
            ],
            edges=[_edge("MODIFIES", current_commit_uid, file_uid)],
        ),
    )

    assert loaded.data["Commit"].uid == [current_commit_uid]
    assert loaded.data["Commit"].origin == ["export"]
    assert loaded.special_node_uids == ()


def test_rejects_duplicate_node_uids(tmp_path: Path) -> None:
    duplicate_uid = node_uid(_REPOSITORY, "file:duplicate.py")
    graph = _graph(
        nodes=[
            _node(duplicate_uid, "File"),
            _node(duplicate_uid, "File", {"name": "duplicate"}),
        ]
    )

    with pytest.raises(RippleGraphLoaderError, match="duplicate identifier") as error:
        _load(tmp_path, graph)

    assert error.value.report.error_count == 2
    assert error.value.report.skipped_record_count == 2


def test_rejects_duplicate_edge_uids(tmp_path: Path) -> None:
    file_uid = node_uid(_REPOSITORY, "file:a.py")
    function_uid = node_uid(_REPOSITORY, "function:a")
    duplicate = _edge("DEFINES", file_uid, function_uid)
    graph = _graph(
        nodes=[_node(file_uid, "File"), _node(function_uid, "Function")],
        edges=[duplicate, dict(duplicate)],
    )

    with pytest.raises(RippleGraphLoaderError, match="duplicate identifier"):
        _load(tmp_path, graph)


def test_rejects_a_genuinely_missing_endpoint_in_strict_mode(
    tmp_path: Path,
) -> None:
    source_uid = node_uid(_REPOSITORY, "function:source")
    missing_uid = node_uid(_REPOSITORY, "function:missing")
    graph = _graph(
        nodes=[_node(source_uid, "Function")],
        edges=[_edge("CALLS", source_uid, missing_uid)],
    )

    with pytest.raises(RippleGraphLoaderError, match="missing endpoint"):
        _load(tmp_path, graph)


def test_non_strict_mode_reports_and_skips_missing_endpoint_edge(
    tmp_path: Path,
) -> None:
    source_uid = node_uid(_REPOSITORY, "file:a.py")
    target_uid = node_uid(_REPOSITORY, "function:a")
    missing_uid = node_uid(_REPOSITORY, "function:missing")
    graph = _graph(
        nodes=[_node(source_uid, "File"), _node(target_uid, "Function")],
        edges=[
            _edge("DEFINES", source_uid, target_uid),
            _edge("CALLS", source_uid, missing_uid),
        ],
    )

    loaded = _load(tmp_path, graph, strict=False)

    assert loaded.data.edge_types == [("File", "DEFINES", "Function")]
    assert loaded.validation_report.error_count == 1
    assert loaded.validation_report.skipped_record_count == 1
    assert "missing endpoint" in str(loaded.validation_report.issues[0])
    assert loaded.special_node_uids == ()


def test_skipped_edges_do_not_create_orphan_special_nodes(tmp_path: Path) -> None:
    missing_uid = node_uid(_REPOSITORY, "function:missing")
    current_commit_uid = commit_uid(_REPOSITORY, _COMMIT)
    loaded = _load(
        tmp_path,
        _graph(edges=[_edge("MODIFIES", missing_uid, current_commit_uid)]),
        strict=False,
    )

    assert loaded.data.node_types == []
    assert loaded.special_node_uids == ()
    assert loaded.validation_report.skipped_record_count == 1


def test_non_strict_mode_reports_malformed_records_without_silent_drops(
    tmp_path: Path,
) -> None:
    good_uid = node_uid(_REPOSITORY, "function:good")
    graph = _graph(
        nodes=[
            _node(good_uid, "Function"),
            {"uid": node_uid(_REPOSITORY, "function:bad"), "label": "Function"},
        ]
    )

    loaded = _load(tmp_path, graph, strict=False)

    assert loaded.data["Function"].uid == [good_uid]
    assert loaded.validation_report.error_count == 2
    assert loaded.validation_report.skipped_record_count == 1


def test_rejects_empty_identifiers(tmp_path: Path) -> None:
    graph = _graph(nodes=[_node("", "File")])

    with pytest.raises(RippleGraphLoaderError, match="non-empty string"):
        _load(tmp_path, graph)


def test_rejects_unsupported_graph_schema_version(tmp_path: Path) -> None:
    graph = _graph(version="9.0")

    with pytest.raises(UnsupportedSchemaVersionError, match="supported versions"):
        _load(tmp_path, graph)


def test_rejects_duplicate_json_object_keys(tmp_path: Path) -> None:
    graph_path = tmp_path / "graph.json"
    graph_path.write_text(
        '{"schema_version":"1.2","schema_version":"1.3"}',
        encoding="utf-8",
    )

    with pytest.raises(RippleGraphLoaderError, match="duplicate JSON object key"):
        load_ripple_snapshot(graph_path)


def test_validates_schema_13_required_metadata(tmp_path: Path) -> None:
    graph = _graph(version="1.3")
    graph.pop("source_redaction")

    with pytest.raises(RippleGraphLoaderError, match="source_redaction"):
        _load(tmp_path, graph)


def test_accepts_schema_13_graph_and_companions(tmp_path: Path) -> None:
    graph_path = _write(tmp_path / "graph.json", _graph(version="1.3"))
    code = _graph(version="1.3")
    evidence = _graph(version="1.3")

    loaded = load_ripple_snapshot(
        graph_path,
        code_path=_write(tmp_path / "code.json", code),
        evidence_path=_write(tmp_path / "evidence.json", evidence),
    )

    assert loaded.metadata.schema_version == "1.3"
    assert loaded.metadata.companion_schema_versions == {
        "code": "1.3",
        "evidence": "1.3",
    }


def test_accepts_schema_15_graph_and_preserves_language_properties(
    tmp_path: Path,
) -> None:
    file_node_uid = node_uid(_REPOSITORY, "file:src/main.rs")
    function_uid = node_uid(_REPOSITORY, "function:src.main.run")
    test_uid = node_uid(_REPOSITORY, "test:tests/run.rs::works")
    external_uid = node_uid(_REPOSITORY, "external:npm:sample")
    current_commit_uid = commit_uid(_REPOSITORY, _COMMIT)
    graph = _graph(
        version="1.5",
        nodes=[
            _node(file_node_uid, "File", {"file_path": "src/main.rs"}),
            _node(
                function_uid,
                "Function",
                {
                    "language": "rust",
                    "kind": "function",
                    "parameters": ["value: i32", "flag: bool"],
                    "return_type": "Result<(), Error>",
                },
            ),
            _node(
                test_uid,
                "Test",
                {"framework": "cargo test", "test_id": "tests/run.rs::works"},
            ),
            _node(
                external_uid,
                "ExternalModule",
                {"name": "sample", "ecosystem": "npm"},
            ),
        ],
        edges=[
            _edge("CONTAINS", _REPOSITORY, file_node_uid),
            _edge(
                "DEFINES",
                file_node_uid,
                function_uid,
                {"source_locations": ['{"file_path":"src/main.rs","start_line":1}']},
            ),
            _edge("MODIFIES", current_commit_uid, file_node_uid),
        ],
    )

    loaded = _load(tmp_path, graph)

    assert loaded.metadata.schema_version == "1.5"
    assert loaded.metadata.incomplete_files == {}
    assert loaded.data["Function"].properties == [
        {
            "language": "rust",
            "kind": "function",
            "parameters": ["value: i32", "flag: bool"],
            "return_type": "Result<(), Error>",
        }
    ]
    assert loaded.data["Test"].properties == [
        {"framework": "cargo test", "test_id": "tests/run.rs::works"}
    ]
    assert loaded.data["ExternalModule"].properties == [
        {"name": "sample", "ecosystem": "npm"}
    ]
    assert loaded.data[("File", "DEFINES", "Function")].properties == [
        {"source_locations": ['{"file_path":"src/main.rs","start_line":1}']}
    ]
    assert set(loaded.special_node_uids) == {_REPOSITORY, current_commit_uid}


def test_preserves_nonempty_schema_15_incomplete_files(tmp_path: Path) -> None:
    graph = _graph(version="1.5")
    statuses = dict(_COLLECTION_STATUSES)
    statuses["code"] = "partial"
    graph["collection_statuses"] = statuses
    graph["incomplete_files"] = {"code": ["src/broken.py", "src/partial.rs"]}

    loaded = _load(tmp_path, graph)

    assert loaded.metadata.collection_statuses == statuses
    assert loaded.metadata.incomplete_files == {
        "code": ("src/broken.py", "src/partial.rs")
    }


def test_accepts_schema_14_graph_and_preserves_incomplete_files(
    tmp_path: Path,
) -> None:
    graph = _graph(version="1.4")
    statuses = dict(_COLLECTION_STATUSES)
    statuses["code"] = "partial"
    graph["collection_statuses"] = statuses
    graph["incomplete_files"] = {"code": ["src/broken.py"]}

    loaded = _load(tmp_path, graph)

    assert loaded.metadata.schema_version == "1.4"
    assert loaded.metadata.collection_statuses == statuses
    assert loaded.metadata.incomplete_files == {"code": ("src/broken.py",)}


def test_schema_14_requires_incomplete_files(tmp_path: Path) -> None:
    graph = _graph(version="1.4")
    graph.pop("incomplete_files")

    with pytest.raises(RippleGraphLoaderError, match="incomplete_files"):
        _load(tmp_path, graph)


def test_schema_14_validates_redaction_metadata(tmp_path: Path) -> None:
    graph = _graph(version="1.4")
    graph["source_redaction"] = {"enabled": True}

    with pytest.raises(RippleGraphLoaderError, match="source_redaction.ruleset"):
        _load(tmp_path, graph)


@pytest.mark.parametrize(
    ("incomplete_files", "code_status", "message"),
    [
        ("not-an-object", "partial", "expected an object"),
        ({"unknown": ["src/file.py"]}, "partial", "unknown collection"),
        ({"code": []}, "partial", "non-empty array"),
        ({"code": [""]}, "partial", "non-empty strings"),
        ({"code": ["src/file.py", "src/file.py"]}, "partial", "unique"),
        ({"code": ["src/file.py"]}, "complete", "only be listed for a partial"),
    ],
)
def test_rejects_malformed_schema_15_incomplete_files(
    tmp_path: Path,
    incomplete_files: object,
    code_status: str,
    message: str,
) -> None:
    graph = _graph(version="1.5")
    statuses = dict(_COLLECTION_STATUSES)
    statuses["code"] = code_status
    graph["collection_statuses"] = statuses
    graph["incomplete_files"] = incomplete_files

    with pytest.raises(RippleGraphLoaderError, match=message):
        _load(tmp_path, graph)


def test_schema_15_requires_incomplete_files(tmp_path: Path) -> None:
    graph = _graph(version="1.5")
    graph.pop("incomplete_files")

    with pytest.raises(RippleGraphLoaderError, match="incomplete_files"):
        _load(tmp_path, graph)


def test_accepts_schema_15_code_and_evidence_companions(tmp_path: Path) -> None:
    graph_path = _write(tmp_path / "graph.json", _graph(version="1.5"))
    code_path = _write(tmp_path / "code.json", _companion_v15("code"))
    evidence_path = _write(
        tmp_path / "evidence.json", _companion_v15("evidence")
    )

    loaded = load_ripple_snapshot(
        graph_path,
        code_path=code_path,
        evidence_path=evidence_path,
    )

    assert loaded.metadata.schema_version == "1.5"
    assert loaded.metadata.companion_schema_versions == {
        "code": "1.5",
        "evidence": "1.5",
    }


def test_accepts_historical_schema_14_code_and_evidence_companions(
    tmp_path: Path,
) -> None:
    graph_path = _write(tmp_path / "graph.json", _graph(version="1.4"))
    code = _companion_v15("code")
    evidence = _companion_v15("evidence")
    code["schema_version"] = "1.4"
    evidence["schema_version"] = "1.4"

    loaded = load_ripple_snapshot(
        graph_path,
        code_path=_write(tmp_path / "code.json", code),
        evidence_path=_write(tmp_path / "evidence.json", evidence),
    )

    assert loaded.metadata.schema_version == "1.4"
    assert loaded.metadata.companion_schema_versions == {
        "code": "1.4",
        "evidence": "1.4",
    }


def test_schema_14_code_companion_keeps_python_parser_contract(
    tmp_path: Path,
) -> None:
    graph_path = _write(tmp_path / "graph.json", _graph(version="1.4"))
    code = _companion_v15("code")
    code["schema_version"] = "1.4"
    code_file = {
        "path": "src/app.py",
        "detection": {
            "language": "python",
            "category": "source",
            "format": "python",
        },
        "origin": {"kind": "first_party", "reason": None},
        "parser": {
            "supported": True,
            "attempted": True,
            "name": "tree-sitter-python",
            "result": {
                "entities": [],
                "relationships": [],
                "parse_status": {
                    "language": "python",
                    "success": True,
                    "has_error": False,
                    "errors": [],
                },
            },
        },
    }
    code["files"] = [code_file]

    loaded = load_ripple_snapshot(
        graph_path,
        code_path=_write(tmp_path / "code.json", code),
    )
    assert loaded.metadata.companion_schema_versions == {"code": "1.4"}

    code_file["parser"] = {
        **code_file["parser"],
        "name": "tree-sitter-javascript",
    }
    code["files"] = [code_file]

    with pytest.raises(RippleGraphLoaderError, match="schema constraint"):
        load_ripple_snapshot(
            graph_path,
            code_path=_write(tmp_path / "code.json", code),
        )


@pytest.mark.parametrize(
    ("role", "field", "value", "message"),
    [
        ("code", "files", [{}], "required field 'detection' is missing"),
        (
            "evidence",
            "tests",
            {"status": "not_collected"},
            "required field 'items' is missing",
        ),
        ("code", "generated_at", "not-a-date", "date-time"),
    ],
)
def test_schema_15_companions_validate_nested_structures(
    tmp_path: Path,
    role: str,
    field: str,
    value: object,
    message: str,
) -> None:
    graph_path = _write(tmp_path / "graph.json", _graph(version="1.5"))
    companion = _companion_v15(role)
    companion[field] = value
    companion_path = _write(tmp_path / f"{role}.json", companion)

    with pytest.raises(RippleGraphLoaderError, match=message):
        load_ripple_snapshot(
            graph_path,
            code_path=companion_path if role == "code" else None,
            evidence_path=companion_path if role == "evidence" else None,
        )


def test_schema_15_companion_requires_identity_fields(tmp_path: Path) -> None:
    graph_path = _write(tmp_path / "graph.json", _graph(version="1.5"))
    code = _companion_v15("code")
    code.pop("repository")

    with pytest.raises(RippleGraphLoaderError, match="required field 'repository'"):
        load_ripple_snapshot(
            graph_path,
            code_path=_write(tmp_path / "code.json", code),
        )


def test_schema_15_companions_require_and_validate_incomplete_files(
    tmp_path: Path,
) -> None:
    graph_path = _write(tmp_path / "graph.json", _graph(version="1.5"))
    code = _companion_v15("code")
    code.pop("incomplete_files")

    with pytest.raises(RippleGraphLoaderError, match="incomplete_files"):
        load_ripple_snapshot(
            graph_path,
            code_path=_write(tmp_path / "code.json", code),
        )

    code["incomplete_files"] = {"code": ["src/missing.rs"]}
    with pytest.raises(RippleGraphLoaderError, match="partial collection"):
        load_ripple_snapshot(
            graph_path,
            code_path=_write(tmp_path / "code.json", code),
        )


def test_schema_15_companion_collection_provenance_matches_graph(
    tmp_path: Path,
) -> None:
    graph = _graph(version="1.5")
    graph_statuses = dict(_COLLECTION_STATUSES)
    graph_statuses["code"] = "partial"
    graph["collection_statuses"] = graph_statuses
    graph["incomplete_files"] = {"code": ["src/graph-missing.rs"]}
    companion = _companion_v15("code")
    companion["collection_statuses"] = graph_statuses
    companion["incomplete_files"] = {"code": ["src/companion-missing.rs"]}

    with pytest.raises(RippleGraphLoaderError, match="does not match graph snapshot"):
        load_ripple_snapshot(
            _write(tmp_path / "graph.json", graph),
            code_path=_write(tmp_path / "code.json", companion),
        )


def test_schema_15_still_rejects_missing_relationship_endpoints(
    tmp_path: Path,
) -> None:
    file_node_uid = node_uid(_REPOSITORY, "file:src/file.py")
    missing_uid = node_uid(_REPOSITORY, "function:missing")
    graph = _graph(
        version="1.5",
        nodes=[_node(file_node_uid, "File")],
        edges=[_edge("DEFINES", file_node_uid, missing_uid)],
    )

    with pytest.raises(RippleGraphLoaderError, match="missing endpoint"):
        _load(tmp_path, graph)


@pytest.mark.parametrize(
    ("field", "mismatched_value"),
    [
        ("repository", "other-repo"),
        ("commit_hash", "b" * 40),
        ("snapshot_id", "commit:" + "b" * 40),
        ("snapshot_kind", "isolated_worktree"),
        ("base_commit_hash", "b" * 40),
    ],
)
def test_rejects_companion_snapshot_mismatch(
    tmp_path: Path,
    field: str,
    mismatched_value: str,
) -> None:
    graph_path = _write(tmp_path / "graph.json", _graph())
    companion = _graph()
    companion[field] = mismatched_value
    code_path = _write(tmp_path / "code.json", companion)

    with pytest.raises(RippleGraphLoaderError, match=field):
        load_ripple_snapshot(graph_path, code_path=code_path)


def test_accepts_legacy_companion_versions_without_current_schema_validation(
    tmp_path: Path,
) -> None:
    graph_path = _write(tmp_path / "graph.json", _graph(version="1.2"))
    code = _graph(version="1.2")
    code["schema_version"] = "1.1"
    evidence = _graph(version="1.2")
    evidence["schema_version"] = "1.1"
    code_path = _write(tmp_path / "code.json", code)
    evidence_path = _write(tmp_path / "evidence.json", evidence)

    loaded = load_ripple_snapshot(
        graph_path,
        code_path=code_path,
        evidence_path=evidence_path,
    )

    assert loaded.metadata.schema_version == "1.2"
    assert loaded.metadata.companion_schema_versions == {
        "code": "1.1",
        "evidence": "1.1",
    }


def test_legacy_companion_may_omit_snapshot_identity(tmp_path: Path) -> None:
    graph_path = _write(tmp_path / "graph.json", _graph(version="1.2"))
    code_path = _write(tmp_path / "code.json", {"schema_version": "1.1"})

    loaded = load_ripple_snapshot(graph_path, code_path=code_path)

    assert loaded.metadata.companion_schema_versions == {"code": "1.1"}


def test_rejects_unsupported_companion_schema_version(tmp_path: Path) -> None:
    graph_path = _write(tmp_path / "graph.json", _graph())
    code = _graph()
    code["schema_version"] = "2.0"
    code_path = _write(tmp_path / "code.json", code)

    with pytest.raises(UnsupportedSchemaVersionError, match="code schema version"):
        load_ripple_snapshot(graph_path, code_path=code_path, strict=False)


def test_rejects_non_string_unknown_companion_version(tmp_path: Path) -> None:
    graph_path = _write(tmp_path / "graph.json", _graph())
    code = _graph()
    code["schema_version"] = 1.2
    code_path = _write(tmp_path / "code.json", code)

    with pytest.raises(UnsupportedSchemaVersionError, match="schema version 1.2"):
        load_ripple_snapshot(graph_path, code_path=code_path, strict=False)


def test_empty_edge_array_creates_no_invalid_edge_stores(tmp_path: Path) -> None:
    function_uid = node_uid(_REPOSITORY, "function:solo")
    loaded = _load(
        tmp_path,
        _graph(nodes=[_node(function_uid, "Function")], edges=[]),
    )

    assert loaded.data.node_types == ["Function"]
    assert loaded.data.edge_types == []
    assert loaded.data["Function"].num_nodes == 1


def test_uid_to_index_and_edge_order_are_deterministic(tmp_path: Path) -> None:
    first_uid = node_uid(_REPOSITORY, "function:z")
    second_uid = node_uid(_REPOSITORY, "function:a")
    source_uid = node_uid(_REPOSITORY, "file:source.py")
    edges = [
        _edge("DEFINES", source_uid, first_uid, uid="edge-z"),
        _edge("DEFINES", source_uid, second_uid, uid="edge-a"),
    ]
    nodes = [
        _node(first_uid, "Function"),
        _node(source_uid, "File"),
        _node(second_uid, "Function"),
    ]
    first_loaded = _load(tmp_path, _graph(nodes=nodes, edges=edges))
    second_loaded = _load(
        tmp_path,
        _graph(nodes=list(reversed(nodes)), edges=list(reversed(edges))),
    )

    assert first_loaded.uid_to_index == second_loaded.uid_to_index
    assert first_loaded.uid_to_index["Function"] == {
        second_uid: 0,
        first_uid: 1,
    }
    edge_type = ("File", "DEFINES", "Function")
    assert first_loaded.edge_uid_by_type == second_loaded.edge_uid_by_type
    assert first_loaded.edge_uid_by_type[edge_type] == ("edge-a", "edge-z")
    assert first_loaded.data[edge_type].edge_index.tolist() == [
        [0, 0],
        [0, 1],
    ]


@pytest.mark.parametrize(
    (
        "graph_relative",
        "code_relative",
        "evidence_relative",
        "graph_version",
        "code_version",
        "evidence_version",
    ),
    [
        (
            Path("output") / "graph.json",
            Path("output") / "code.json",
            Path("output") / "evidence.json",
            "1.2",
            "1.1",
            "1.1",
        ),
        (
            Path("output") / "verified" / "graph.json",
            Path("output") / "verified" / "code.json",
            Path("output") / "verified" / "evidence.json",
            "1.2",
            "1.2",
            "1.2",
        ),
    ],
)
def test_loads_actual_normal_and_verified_exports(
    graph_relative: Path,
    code_relative: Path,
    evidence_relative: Path,
    graph_version: str,
    code_version: str,
    evidence_version: str,
) -> None:
    repository_root = Path(__file__).resolve().parents[2]
    loaded = load_ripple_snapshot(
        repository_root / graph_relative,
        code_path=repository_root / code_relative,
        evidence_path=repository_root / evidence_relative,
    )

    assert loaded.metadata.schema_version == graph_version
    assert loaded.metadata.companion_schema_versions == {
        "code": code_version,
        "evidence": evidence_version,
    }
    assert loaded.special_node_uids == tuple(
        sorted(
            (
                loaded.metadata.repository,
                commit_uid(
                    loaded.metadata.repository,
                    loaded.metadata.commit_hash,
                ),
            )
        )
    )
    assert loaded.validation_report.error_count == 0
    assert loaded.validation_report.warning_count == 0
    assert sum(loaded.data.num_nodes_dict.values()) > 0
    assert sum(
        store.edge_index.size(1) for store in loaded.data.edge_stores
    ) > 0
