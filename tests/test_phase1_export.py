from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import pytest

from extraction.phase1_export import (
    build_documents,
    export_phase1,
    validate_documents,
)
from extraction.secret_redaction import SecretRedactionConfig, redact_artifacts
from ingestion.pipeline import analyze_repository


def _create_repository(path: Path) -> str:
    subprocess.run(("git", "-C", str(path), "init"), check=True, capture_output=True)
    subprocess.run(
        ("git", "-C", str(path), "config", "user.email", "phase1@example.invalid"),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ("git", "-C", str(path), "config", "user.name", "Phase 1 Tests"),
        check=True,
        capture_output=True,
    )
    files = {
        "src/__init__.py": "",
        "src/math.py": (
            "from __future__ import annotations\n\n"
            "def add(left, right):\n"
            "    return left + right\n\n"
            "class Base:\n"
            "    pass\n"
        ),
        "tests/test_math.py": (
            "import pytest\n"
            "from src.math import Base, add\n\n"
            "@pytest.mark.parametrize('value', [1])\n"
            "def test_add(value):\n"
            "    assert add(value, 1) == value + 1\n\n"
            "class TestBase(Base):\n"
            "    pass\n"
        ),
        "README.md": "# Fixture\n",
        "script.js": "const value = 1;\n",
    }
    for relative_path, content in files.items():
        target = path / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(
        ("git", "-C", str(path), "add", "-A"),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        (
            "git",
            "-C",
            str(path),
            "-c",
            "user.name=Phase 1 Tests",
            "-c",
            "user.email=phase1@example.invalid",
            "commit",
            "-m",
            "Initial fixture #14",
        ),
        check=True,
        capture_output=True,
    )
    return subprocess.run(
        ("git", "-C", str(path), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_build_documents_preserves_code_and_collection_contract(
    tmp_path: Path,
) -> None:
    repository_path = tmp_path / "fixture"
    repository_path.mkdir()
    commit_hash = _create_repository(repository_path)

    documents = build_documents(analyze_repository(repository_path))
    validate_documents(documents)

    code = documents["code"]
    assert code["commit_hash"] == commit_hash
    files = {item["path"]: item for item in code["files"]}
    assert set(files) == {
        "README.md",
        "script.js",
        "src/__init__.py",
        "src/math.py",
        "tests/test_math.py",
    }
    assert files["script.js"]["detection"]["language"] == "javascript"
    assert files["script.js"]["parser"]["supported"] is True
    assert files["script.js"]["parser"]["name"] == "tree-sitter-javascript"
    assert files["README.md"]["parser"] == {
        "supported": False,
        "attempted": False,
        "name": None,
        "result": None,
    }
    test_file = files["tests/test_math.py"]
    assert test_file["parser"]["supported"] is True
    extraction = test_file["parser"]["result"]
    test_entity = next(
        entity
        for entity in extraction["entities"]
        if entity["name"] == "test_add"
    )
    assert test_entity["attributes"]["is_parameterized_test"] is True
    assert test_entity["attributes"]["decorators"][0]["name"] == (
        "pytest.mark.parametrize"
    )
    assert extraction["relationships"]
    assert all(
        relationship["resolution_status"] in {
            "resolved",
            "unresolved",
            "ambiguous",
        }
        for relationship in extraction["relationships"]
    )
    assert all(
        relationship["id"]
        and relationship["source_range_encoding"] == "base64"
        for relationship in extraction["relationships"]
    )

    evidence = documents["evidence"]
    assert evidence["tests"]["status"] == "complete"
    assert evidence["tests"]["items"]
    assert evidence["test_results"] == {
        "status": "not_collected",
        "runs": None,
        "observations": None,
    }
    assert evidence["coverage"] == {
        "status": "not_collected",
        "evidence": None,
        "test_links": None,
    }
    assert evidence["history"]["references"]
    assert all(
        reference["properties"]["verified"] is False
        for reference in evidence["history"]["references"]
    )
    assert documents["graph"]["schema_version"] == "1.5"
    assert documents["code"]["schema_version"] == "1.5"
    assert documents["evidence"]["schema_version"] == "1.5"
    assert documents["code"]["snapshot_id"] == f"commit:{commit_hash}"
    assert documents["evidence"]["snapshot_id"] == f"commit:{commit_hash}"
    assert documents["graph"]["snapshot_id"] == f"commit:{commit_hash}"
    assert len({document["generated_at"] for document in documents.values()}) == 1
    assert all(document["repository"] == "fixture" for document in documents.values())
    assert all(document["commit_hash"] == commit_hash for document in documents.values())
    assert documents["graph"]["repository_path"] == str(repository_path.resolve())


def test_export_cli_writes_three_schema_validated_artifacts(
    tmp_path: Path,
) -> None:
    repository_path = tmp_path / "fixture"
    repository_path.mkdir()
    _create_repository(repository_path)
    output_directory = tmp_path / "export"

    paths = export_phase1(
        repository_path,
        output_directory,
        run_tests=True,
    )

    assert set(paths) == {"code", "evidence", "graph"}
    for name, path in paths.items():
        assert path.is_file()
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["commit_hash"]
        assert document["collection_statuses"]["code"] == "complete"
    evidence = json.loads(paths["evidence"].read_text(encoding="utf-8"))
    assert evidence["test_results"]["status"] == "complete"
    assert evidence["coverage"]["status"] == "complete"
    assert evidence["test_results"]["runs"][0]["properties"]["exit_code"] == 0


def test_empty_collections_are_distinct_from_uncollected_data(
    tmp_path: Path,
) -> None:
    repository_path = tmp_path / "empty"
    repository_path.mkdir()
    subprocess.run(
        ("git", "-C", str(repository_path), "init"),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        (
            "git",
            "-C",
            str(repository_path),
            "-c",
            "user.name=Phase 1 Tests",
            "-c",
            "user.email=phase1@example.invalid",
            "commit",
            "--allow-empty",
            "-m",
            "Empty fixture",
        ),
        check=True,
        capture_output=True,
    )

    documents = build_documents(analyze_repository(repository_path))

    assert documents["evidence"]["tests"]["items"] == []
    assert documents["evidence"]["dependencies"]["edges"] == []
    assert documents["evidence"]["test_results"]["runs"] is None
    assert documents["evidence"]["coverage"]["evidence"] is None


def test_worktree_export_uses_one_isolated_tree_without_changing_source(
    tmp_path: Path,
) -> None:
    repository_path = tmp_path / "fixture"
    repository_path.mkdir()
    base_commit = _create_repository(repository_path)

    changed_source = repository_path / "src" / "math.py"
    changed_source.write_text(
        changed_source.read_text(encoding="utf-8")
        + "\ndef subtract(left, right):\n    return left - right\n",
        encoding="utf-8",
    )
    subprocess.run(
        ("git", "-C", str(repository_path), "add", "src/math.py"),
        check=True,
        capture_output=True,
    )
    (repository_path / "tests" / "test_new.py").write_text(
        "def test_new_module():\n    assert True\n",
        encoding="utf-8",
    )
    (repository_path / "new_module.py").write_text(
        "def current_worktree_only():\n    return 42\n",
        encoding="utf-8",
    )
    (repository_path / "README.md").unlink()
    excluded = repository_path / "review-note.txt"
    excluded.write_text("not part of this snapshot\n", encoding="utf-8")
    before_head = subprocess.run(
        ("git", "-C", str(repository_path), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    before_status = subprocess.run(
        ("git", "-C", str(repository_path), "status", "--porcelain=v1", "-z"),
        check=True,
        capture_output=True,
    ).stdout
    before_ref = subprocess.run(
        ("git", "-C", str(repository_path), "symbolic-ref", "--short", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    paths = export_phase1(
        repository_path,
        tmp_path / "export",
        repository="ripple",
        worktree_snapshot=True,
        exclude_paths=("review-note.txt",),
    )
    documents = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in paths.items()
    }

    identities = {
        (
            document["repository"],
            document["snapshot_id"],
            document["snapshot_kind"],
            document["commit_hash"],
            document["base_commit_hash"],
        )
        for document in documents.values()
    }
    assert len(identities) == 1
    repository_name, snapshot_id, kind, commit_hash, base_hash = identities.pop()
    assert repository_name == "ripple"
    assert snapshot_id.startswith("tree:")
    assert kind == "isolated_worktree"
    assert commit_hash == base_commit == base_hash
    assert documents["code"]["schema_version"] == "1.5"
    assert documents["evidence"]["schema_version"] == "1.5"
    assert documents["graph"]["schema_version"] == "1.5"
    assert len({document["generated_at"] for document in documents.values()}) == 1

    code = documents["code"]
    code_paths = {item["path"] for item in code["files"]}
    assert "new_module.py" in code_paths
    assert "tests/test_new.py" in code_paths
    assert "README.md" not in code_paths
    assert "review-note.txt" not in code_paths
    assert any(
        entity["name"] == "subtract"
        for item in code["files"]
        if item["path"] == "src/math.py"
        for entity in item["parser"]["result"]["entities"]
    )
    provenance = code["snapshot_provenance"]
    assert set(provenance["included_paths"]) == code_paths
    assert {
        entry["path"] for entry in provenance["blob_manifest"]
    } == code_paths
    assert all(
        len(entry["blob_hash"]) in {40, 64}
        for entry in provenance["blob_manifest"]
    )
    assert provenance["excluded_paths"] == ["review-note.txt"]
    assert provenance["deleted_paths"] == ["README.md"]
    assert documents["evidence"]["tests"]["items"]
    assert documents["evidence"]["dependencies"]["edges"]

    after_head = subprocess.run(
        ("git", "-C", str(repository_path), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    after_status = subprocess.run(
        ("git", "-C", str(repository_path), "status", "--porcelain=v1", "-z"),
        check=True,
        capture_output=True,
    ).stdout
    after_ref = subprocess.run(
        ("git", "-C", str(repository_path), "symbolic-ref", "--short", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert (after_head, after_status, after_ref) == (
        before_head,
        before_status,
        before_ref,
    )


def test_worktree_export_rejects_unverified_test_reports(tmp_path: Path) -> None:
    report = tmp_path / "junit.xml"
    report.write_text("<testsuite />", encoding="utf-8")

    with pytest.raises(ValueError, match="snapshot-specific metadata"):
        export_phase1(
            tmp_path / "not-loaded",
            tmp_path / "export",
            worktree_snapshot=True,
            junit_path=report,
        )


def test_artifact_validation_rejects_graph_edges_with_missing_endpoints(
    tmp_path: Path,
) -> None:
    repository_path = tmp_path / "fixture"
    repository_path.mkdir()
    _create_repository(repository_path)
    documents = build_documents(analyze_repository(repository_path))
    documents["graph"]["edges"][0]["target_uid"] = "fixture|missing"

    with pytest.raises(ValueError, match="graph.json failed integrity validation"):
        validate_documents(documents)


def test_artifact_validation_rejects_mismatched_shared_metadata(
    tmp_path: Path,
) -> None:
    repository_path = tmp_path / "fixture"
    repository_path.mkdir()
    _create_repository(repository_path)
    documents = build_documents(analyze_repository(repository_path))
    documents["evidence"]["generated_at"] = "2026-01-01T00:00:00Z"

    with pytest.raises(ValueError, match="must share schema version"):
        validate_documents(documents)


def test_artifact_validation_rejects_mismatched_redaction_settings(
    tmp_path: Path,
) -> None:
    repository_path = tmp_path / "fixture"
    repository_path.mkdir()
    _create_repository(repository_path)
    documents = build_documents(analyze_repository(repository_path))
    documents["evidence"]["source_redaction"]["enabled"] = False

    with pytest.raises(ValueError, match="must share source redaction settings"):
        validate_documents(documents)


def test_artifacts_share_identity_timestamp_and_do_not_leak_graph_source(
    tmp_path: Path,
) -> None:
    repository_path = tmp_path / "fixture"
    repository_path.mkdir()
    _create_repository(repository_path)
    source = repository_path / "secret.py"
    source.write_text(
        "def private_function():\n    return 'UNIQUE_SOURCE_SENTINEL'\n",
        encoding="utf-8",
    )
    subprocess.run(
        ("git", "-C", str(repository_path), "add", "secret.py"),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        (
            "git", "-C", str(repository_path), "-c", "user.name=Phase 1 Tests",
            "-c", "user.email=phase1@example.invalid", "commit", "-m",
            "Add private source",
        ),
        check=True,
        capture_output=True,
    )

    documents = build_documents(analyze_repository(repository_path))
    validate_documents(documents)

    assert len({documents[name]["generated_at"] for name in documents}) == 1
    assert len({documents[name]["schema_version"] for name in documents}) == 1
    assert len({documents[name]["repository"] for name in documents}) == 1
    assert len({documents[name]["commit_hash"] for name in documents}) == 1
    assert "UNIQUE_SOURCE_SENTINEL" not in json.dumps(documents["graph"])


def test_artifacts_redact_synthetic_secrets_and_preserve_source_identifiers(
    tmp_path: Path,
) -> None:
    repository_path = tmp_path / "fixture"
    repository_path.mkdir()
    _create_repository(repository_path)
    token = "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"
    password = "correct horse battery staple"
    aws_secret = "synthetic-aws-secret-material"
    private_key_material = "SYNTHETIC_PRIVATE_KEY_MATERIAL"
    source = repository_path / "credentials.py"
    source.write_text(
        "def ordinary_identifier():\n"
        f"    api_token = {token!r}\n"
        f"    password = {password!r}\n"
        f"    AWS_SECRET_ACCESS_KEY = {aws_secret!r}\n"
        '    private_key = """-----BEGIN PRIVATE KEY-----\n'
        f"{private_key_material}\n"
        "-----END PRIVATE KEY-----"
        '"""\n'
        "    return api_token, password, AWS_SECRET_ACCESS_KEY, private_key\n",
        encoding="utf-8",
    )
    subprocess.run(
        ("git", "-C", str(repository_path), "add", "credentials.py"),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        (
            "git",
            "-C",
            str(repository_path),
            "-c",
            "user.name=Phase 1 Tests",
            "-c",
            "user.email=phase1@example.invalid",
            "commit",
            "-m",
            f"Add credential fixture {token}",
        ),
        check=True,
        capture_output=True,
    )
    (repository_path / "README.md").write_text(
        "# Follow-up\n", encoding="utf-8"
    )
    subprocess.run(
        ("git", "-C", str(repository_path), "add", "README.md"),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        (
            "git",
            "-C",
            str(repository_path),
            "-c",
            "user.name=Phase 1 Tests",
            "-c",
            "user.email=phase1@example.invalid",
            "commit",
            "-m",
            "Add follow-up commit",
        ),
        check=True,
        capture_output=True,
    )

    documents = build_documents(analyze_repository(repository_path))
    validate_documents(documents)

    def exported_text(value: object):
        if isinstance(value, dict):
            for key, item in value.items():
                if (
                    key == "source_range"
                    and isinstance(item, str)
                    and value.get("source_range_encoding") == "base64"
                ):
                    yield base64.b64decode(item).decode("utf-8")
                else:
                    yield from exported_text(item)
        elif isinstance(value, list):
            for item in value:
                yield from exported_text(item)
        elif isinstance(value, str):
            yield value

    artifact_text = "\n".join(
        text
        for document in documents.values()
        for text in exported_text(document)
    )
    assert token not in artifact_text
    assert password not in artifact_text
    assert aws_secret not in artifact_text
    assert private_key_material not in artifact_text
    assert "[REDACTED]" in artifact_text
    assert "ordinary_identifier" in artifact_text
    assert all(
        document["source_redaction"]["enabled"] is True
        and document["source_redaction"]["ruleset"] == "evomind-secret-v2"
        and document["source_redaction"]["redacted_occurrences"] > 0
        for document in documents.values()
    )
    assert all(document["schema_version"] == "1.5" for document in documents.values())


def test_secret_redaction_can_be_disabled_or_extended_explicitly() -> None:
    token = "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"
    document = {
        "code": {
            "source_range": base64.b64encode(token.encode("utf-8")).decode("ascii"),
            "source_range_encoding": "base64",
        },
        "evidence": {
            "message": "SYNTHETIC_CUSTOM_SECRET",
            "values": ("SYNTHETIC_CUSTOM_SECRET",),
        },
        "graph": {"message": token},
    }

    custom_redacted = redact_artifacts(
        document,
        SecretRedactionConfig(custom_values=("SYNTHETIC_CUSTOM_SECRET",)),
    )
    source_text = base64.b64decode(
        custom_redacted["code"]["source_range"]
    ).decode("utf-8")
    assert source_text == "[REDACTED]"
    assert custom_redacted["evidence"]["message"] == "[REDACTED]"
    assert custom_redacted["evidence"]["values"] == ["[REDACTED]"]
    assert custom_redacted["code"]["source_redaction"]["custom_values_configured"] == 1

    unredacted = redact_artifacts(
        document,
        SecretRedactionConfig(enabled=False),
    )
    assert base64.b64decode(unredacted["code"]["source_range"]).decode("utf-8") == token
    assert unredacted["graph"]["message"] == token
    assert unredacted["code"]["source_redaction"]["enabled"] is False


def test_export_can_explicitly_disable_secret_redaction(
    tmp_path: Path,
) -> None:
    repository_path = tmp_path / "fixture"
    repository_path.mkdir()
    _create_repository(repository_path)
    token = "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"
    source = repository_path / "credentials.py"
    source.write_text(
        f"def credentials():\n    return {token!r}\n",
        encoding="utf-8",
    )
    subprocess.run(
        ("git", "-C", str(repository_path), "add", "credentials.py"),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        (
            "git",
            "-C",
            str(repository_path),
            "-c",
            "user.name=Phase 1 Tests",
            "-c",
            "user.email=phase1@example.invalid",
            "commit",
            "-m",
            "Add credential fixture",
        ),
        check=True,
        capture_output=True,
    )

    documents = build_documents(
        analyze_repository(repository_path),
        redaction_config=SecretRedactionConfig(enabled=False),
    )
    validate_documents(documents)

    file_document = next(
        file
        for file in documents["code"]["files"]
        if file["path"] == "credentials.py"
    )
    entities = file_document["parser"]["result"]["entities"]
    source_range = next(
        entity["source_range"]
        for entity in entities
        if entity["name"] == "credentials"
    )
    assert token in base64.b64decode(source_range).decode("utf-8")
    assert all(
        document["source_redaction"]["enabled"] is False
        for document in documents.values()
    )


def test_optional_neo4j_storage_rejects_isolated_worktree_snapshots(
    tmp_path: Path,
) -> None:
    repository_path = tmp_path / "fixture"
    repository_path.mkdir()
    _create_repository(repository_path)

    with pytest.raises(ValueError, match="only supports committed snapshots"):
        export_phase1(
            repository_path,
            tmp_path / "export",
            worktree_snapshot=True,
            neo4j_uri="neo4j://example.invalid",
        )


def test_optional_neo4j_storage_receives_the_exported_committed_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import neo4j
    import knowledge_graph.ingest

    repository_path = tmp_path / "fixture"
    repository_path.mkdir()
    commit_hash = _create_repository(repository_path)
    closed: list[bool] = []
    stored: list[tuple[object, Path]] = []

    class _Driver:
        def close(self) -> None:
            closed.append(True)

    driver = _Driver()
    monkeypatch.setattr(
        neo4j.GraphDatabase,
        "driver",
        lambda uri, auth=None: driver,
    )
    monkeypatch.setattr(
        knowledge_graph.ingest,
        "store_snapshot",
        lambda snapshot, root, store: stored.append((snapshot, root)),
    )

    export_phase1(
        repository_path,
        tmp_path / "export",
        neo4j_uri="neo4j://example.invalid",
    )

    assert len(stored) == 1
    snapshot, root = stored[0]
    assert snapshot.commit_hash == commit_hash
    assert snapshot.snapshot_kind == "committed"
    assert root == repository_path
    assert closed == [True]
