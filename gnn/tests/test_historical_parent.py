from __future__ import annotations

import hashlib
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from gnn import historical_parent
from gnn.historical_parent import (
    HistoricalParentSnapshot,
    HistoricalParentSnapshotBuilder,
    UnavailableParentSnapshot,
    build_historical_parent_snapshots,
)
from ingestion.language_detector import LanguageDetection
from knowledge_graph.entity_ids import node_uid


def _git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ("git", "-C", str(repository), *arguments),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _git_bytes(repository: Path, *arguments: str, input_data: bytes = b"") -> bytes:
    result = subprocess.run(
        ("git", "-C", str(repository), *arguments),
        check=True,
        capture_output=True,
        input=input_data,
    )
    return result.stdout


def _initialize_repository(path: Path) -> Path:
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, "config", "user.name", "Historical Snapshot Test")
    _git(path, "config", "user.email", "historical-snapshot@example.invalid")
    return path


def _write(repository: Path, path: str, source: str) -> None:
    target = repository / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8", newline="")


def _commit(repository: Path, message: str, *, allow_empty: bool = False) -> str:
    _git(repository, "add", "--all")
    arguments = ["commit", "-q"]
    if allow_empty:
        arguments.append("--allow-empty")
    arguments.extend(("-m", message))
    _git(repository, *arguments)
    return _git(repository, "rev-parse", "HEAD")


def _mapping_for(result: HistoricalParentSnapshot, label):
    return next(
        mapping
        for mapping in result.label_mappings
        if mapping.function_entity_id == label.function_entity_id
        and mapping.function_revision_hash == label.function_revision_hash
        and mapping.change_category == label.change_category
    )


def test_ordinary_commit_uses_verified_parent_tree_and_exact_entity_id(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "app.py", "def calculate(value):\n    return value + 1\n")
    parent = _commit(repository, "parent")
    _write(repository, "app.py", "def calculate(value):\n    return value + 2\n")
    _write(repository, "added.py", "def target_only():\n    return 3\n")
    target = _commit(repository, "modify and add")
    _write(repository, "app.py", "def working_tree_only():\n    return 99\n")

    result = HistoricalParentSnapshotBuilder(repository, repository="demo").build(
        target
    )

    assert isinstance(result, HistoricalParentSnapshot)
    assert result.target_commit_sha == target
    assert result.parent_commit_sha == parent
    expected_tree = _git(repository, "rev-parse", f"{parent}^{{tree}}")
    assert result.parent_tree_oid == expected_tree
    assert result.provenance.parent_tree_oid == expected_tree
    assert result.graph_snapshot.commit_hash == parent
    assert result.graph_snapshot.snapshot_id == f"commit:{parent}"
    assert result.graph_snapshot.snapshot_kind == "committed"
    assert result.graph_snapshot.base_commit_hash == parent
    assert not any(
        node.properties.get("qualified_name") == "app.working_tree_only"
        for node in result.graph_snapshot.nodes
    )

    modified = next(
        label
        for label in result.labels.labels
        if label.change_category == "executable_modified"
    )
    mapped = _mapping_for(result, modified)
    expected_uid = node_uid("demo", modified.parent_provenance.entity_id)
    node = next(item for item in result.graph_snapshot.nodes if item.uid == expected_uid)
    assert mapped.status == "mapped"
    assert mapped.parent_node_uid == expected_uid
    assert mapped.mapped_label == modified.label == "positive"
    assert node.properties["file_path"] == modified.parent_provenance.file_path
    assert node.properties["language"] == modified.parent_provenance.language
    assert node.properties["kind"] == modified.parent_provenance.kind
    assert node.properties["qualified_name"] == modified.parent_provenance.qualified_name
    assert node.properties["source_hash"] == hashlib.sha256(
        modified.parent_provenance.source_range
    ).hexdigest()

    added = next(label for label in result.labels.labels if label.change_category == "added")
    added_mapping = _mapping_for(result, added)
    assert added_mapping.status == "target_only"
    assert added_mapping.parent_node_uid is None
    assert added_mapping.mapped_label == "unknown"
    assert not any(
        node.uid == node_uid("demo", added.target_provenance.entity_id)
        for node in result.graph_snapshot.nodes
    )


def test_empty_gitkeep_does_not_block_historical_parent_graph(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "output/.gitkeep", "")
    _write(repository, "app.py", "def calculate(value):\n    return value + 1\n")
    parent = _commit(repository, "parent with empty output placeholder")
    _write(repository, "app.py", "def calculate(value):\n    return value + 2\n")
    target = _commit(repository, "modify function")

    result = HistoricalParentSnapshotBuilder(repository, repository="demo").build(
        target
    )

    assert isinstance(result, HistoricalParentSnapshot)
    assert result.parent_commit_sha == parent
    assert result.graph_snapshot.incomplete_files == {}
    modified = next(
        label
        for label in result.labels.labels
        if label.change_category == "executable_modified"
    )
    mapping = _mapping_for(result, modified)
    assert mapping.status == "mapped"
    assert mapping.mapped_label == modified.label == "positive"


def test_deleted_and_moved_functions_map_only_to_their_parent_entities(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "old.py",
        "def move_me(value):\n    return value * 7 + 4\n",
    )
    _write(
        repository,
        "removed.py",
        "def delete_me(connection, schema):\n"
        "    cursor = connection.cursor()\n"
        "    cursor.execute(schema)\n"
        "    return cursor.fetchall()\n",
    )
    parent = _commit(repository, "parent")
    (repository / "old.py").unlink()
    (repository / "removed.py").unlink()
    _write(repository, "new.py", "def move_me(value):\n    return value * 7 + 4\n")
    target = _commit(repository, "move and delete")

    result = HistoricalParentSnapshotBuilder(repository, repository="demo").build(
        target
    )

    assert isinstance(result, HistoricalParentSnapshot)
    moved = next(
        label for label in result.labels.labels if label.change_category == "renamed_only"
    )
    deleted = next(
        label for label in result.labels.labels if label.change_category == "deleted"
    )
    moved_mapping = _mapping_for(result, moved)
    deleted_mapping = _mapping_for(result, deleted)
    assert moved.parent_provenance.file_path == "old.py"
    assert moved_mapping.status == deleted_mapping.status == "mapped"
    assert moved_mapping.parent_node_uid == node_uid(
        "demo", moved.parent_provenance.entity_id
    )
    assert deleted_mapping.parent_node_uid == node_uid(
        "demo", deleted.parent_provenance.entity_id
    )
    assert moved_mapping.mapped_label == deleted_mapping.mapped_label == "positive"
    assert result.graph_snapshot.commit_hash == parent


def test_nested_overloaded_and_multilanguage_labels_map_by_distinct_entity_ids(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.py",
        "def outer(value):\n"
        "    def inner(item):\n"
        "        return item + 1\n"
        "    return inner(value)\n",
    )
    _write(repository, "client.js", "function run(value) { return value + 1; }\n")
    _write(
        repository,
        "Sample.java",
        "class Sample {\n"
        "  int convert(int value) { return value + 1; }\n"
        "  String convert(String value) { return value + \"!\"; }\n"
        "}\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "sample.py",
        "def outer(value):\n"
        "    def inner(item):\n"
        "        return item + 2\n"
        "    return inner(value)\n",
    )
    _write(repository, "client.js", "function run(value) { return value + 2; }\n")
    _write(
        repository,
        "Sample.java",
        "class Sample {\n"
        "  int convert(int value) { return value + 2; }\n"
        "  String convert(String value) { return value + \"!\"; }\n"
        "}\n",
    )
    target = _commit(repository, "change nested, JS, and Java functions")

    result = HistoricalParentSnapshotBuilder(repository, repository="demo").build(
        target
    )

    assert isinstance(result, HistoricalParentSnapshot)
    changed = [
        label
        for label in result.labels.labels
        if label.change_category == "executable_modified"
    ]
    assert {label.parent_provenance.language for label in changed} == {
        "python",
        "javascript",
        "java",
    }
    assert len(changed) == 3
    mappings = [_mapping_for(result, label) for label in changed]
    assert all(mapping.status == "mapped" for mapping in mappings)
    assert len({mapping.parent_node_uid for mapping in mappings}) == 3
    assert all(mapping.mapped_label == "positive" for mapping in mappings)
    overload_nodes = [
        node
        for node in result.graph_snapshot.nodes
        if node.properties.get("language") == "java"
        and node.properties.get("name") == "convert"
    ]
    assert len(overload_nodes) == 2
    assert len({node.uid for node in overload_nodes}) == 2


def test_duplicate_qualified_names_remain_ambiguous_with_candidate_nodes(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    duplicate_definitions = (
        "def repeated(value):\n    return value + 1\n\n"
        "def repeated(value):\n    return value + 1\n"
    )
    _write(repository, "sample.py", duplicate_definitions + "VERSION = 1\n")
    _commit(repository, "parent")
    _write(repository, "sample.py", duplicate_definitions + "VERSION = 2\n")
    target = _commit(repository, "change module constant")

    result = HistoricalParentSnapshotBuilder(repository, repository="demo").build(
        target
    )

    assert isinstance(result, HistoricalParentSnapshot)
    ambiguous = [
        label for label in result.labels.labels if label.match_status == "ambiguous"
    ]
    assert ambiguous
    target_labels = [
        label
        for label in ambiguous
        if label.target_provenance is not None
        and label.target_provenance.revision_hash == target
    ]
    assert target_labels
    for label in target_labels:
        mapping = _mapping_for(result, label)
        assert mapping.status == "ambiguous"
        assert mapping.parent_node_uid is None
        assert mapping.mapped_label == "unknown"
        assert len(mapping.candidate_node_uids) == 2
        assert len(set(mapping.candidate_node_uids)) == 2


def test_missing_parent_graph_node_becomes_unknown_not_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "sample.py", "def calculate(value):\n    return value + 1\n")
    _commit(repository, "parent")
    _write(repository, "sample.py", "def calculate(value):\n    return value + 2\n")
    target = _commit(repository, "modify")
    real_build_snapshot = historical_parent.build_snapshot

    def omit_function_nodes(analysis, repository_name):
        graph = real_build_snapshot(analysis, repository_name)
        omitted = {
            node.uid
            for node in graph.nodes
            if node.label in {"Function", "Method"}
        }
        return replace(
            graph,
            nodes=tuple(node for node in graph.nodes if node.uid not in omitted),
            edges=tuple(
                edge
                for edge in graph.edges
                if edge.source_uid not in omitted and edge.target_uid not in omitted
            ),
        )

    monkeypatch.setattr(historical_parent, "build_snapshot", omit_function_nodes)
    result = HistoricalParentSnapshotBuilder(repository, repository="demo").build(
        target
    )

    assert isinstance(result, HistoricalParentSnapshot)
    label = result.labels.labels[0]
    mapping = _mapping_for(result, label)
    assert label.label == "positive"
    assert mapping.status == "missing_parent_node"
    assert mapping.parent_node_uid is None
    assert mapping.mapped_label == "unknown"


def test_identity_metadata_mismatch_is_not_mapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "sample.py", "def calculate(value):\n    return value + 1\n")
    _commit(repository, "parent")
    _write(repository, "sample.py", "def calculate(value):\n    return value + 2\n")
    target = _commit(repository, "modify")
    real_generate = historical_parent.generate_function_labels

    def mismatched_path(repository_path, commit):
        result = real_generate(repository_path, commit)
        labels = tuple(
            replace(
                label,
                parent_provenance=replace(
                    label.parent_provenance,
                    file_path="wrong/path.py",
                ),
            )
            if label.parent_provenance is not None
            else label
            for label in result.labels
        )
        return replace(result, labels=labels)

    monkeypatch.setattr(historical_parent, "generate_function_labels", mismatched_path)
    result = HistoricalParentSnapshotBuilder(repository, repository="demo").build(
        target
    )

    assert isinstance(result, HistoricalParentSnapshot)
    mapping = _mapping_for(result, result.labels.labels[0])
    assert mapping.status == "identity_mismatch"
    assert mapping.parent_node_uid is None
    assert mapping.mapped_label == "unknown"
    assert "file_path" in mapping.details


def test_root_and_merge_are_unavailable_and_do_not_stop_the_batch(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "base.py", "def base():\n    return 1\n")
    root = _commit(repository, "root")
    base_branch = _git(repository, "branch", "--show-current")
    _git(repository, "checkout", "-q", "-b", "side")
    _write(repository, "side.py", "def side():\n    return 2\n")
    _commit(repository, "side")
    _git(repository, "checkout", "-q", base_branch)
    _write(repository, "main.py", "def main():\n    return 3\n")
    _commit(repository, "main")
    _git(repository, "merge", "--no-ff", "-q", "side", "-m", "merge")
    merge = _git(repository, "rev-parse", "HEAD")
    _write(repository, "base.py", "def base():\n    return 4\n")
    after_merge = _commit(repository, "ordinary child of merge")

    results = build_historical_parent_snapshots(
        repository,
        (root, merge, after_merge),
        repository="demo",
    )

    root_result, merge_result, ordinary_result = results
    assert isinstance(root_result, UnavailableParentSnapshot)
    assert root_result.reason == "root_commit_has_no_parent"
    assert root_result.labels is not None
    assert root_result.label_mappings
    assert all(
        mapping.status == "no_parent_snapshot"
        and mapping.mapped_label == "unknown"
        for mapping in root_result.label_mappings
    )
    assert isinstance(merge_result, UnavailableParentSnapshot)
    assert merge_result.reason == "merge_commit_unsupported"
    assert len(merge_result.provenance.target_parent_shas) == 2
    assert merge_result.parent_commit_sha is None
    assert isinstance(ordinary_result, HistoricalParentSnapshot)
    assert ordinary_result.target_commit_sha == after_merge
    assert ordinary_result.parent_commit_sha == merge


def test_incomplete_parent_extraction_and_unsupported_source_are_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "broken.py", "def broken(:\n    return 1\n")
    _write(repository, "app.py", "def stable():\n    return 1\n")
    parent = _commit(repository, "incomplete parent")
    _write(repository, "app.py", "def stable():\n    return 2\n")
    target = _commit(repository, "change app")

    result = HistoricalParentSnapshotBuilder(repository, repository="demo").build(
        target
    )
    assert isinstance(result, UnavailableParentSnapshot)
    assert result.reason == "incomplete_source_coverage"
    assert result.parent_commit_sha == parent
    assert "broken.py" in result.incomplete_paths
    assert result.labels is not None
    assert result.label_mappings
    assert all(
        mapping.status == "unavailable_parent_snapshot"
        and mapping.mapped_label == "unknown"
        for mapping in result.label_mappings
    )

    unsupported_repo = _initialize_repository(tmp_path / "unsupported")
    _write(unsupported_repo, "legacy.f", "program old\nend\n")
    _write(unsupported_repo, "app.py", "def stable():\n    return 1\n")
    unsupported_parent = _commit(unsupported_repo, "unsupported source parent")
    _write(unsupported_repo, "app.py", "def stable():\n    return 2\n")
    unsupported_target = _commit(unsupported_repo, "change app")

    import ingestion.pipeline

    original_detect = ingestion.pipeline.detect_language

    def detect_fortran(path, *, content=None):
        if str(path).endswith(".f"):
            return LanguageDetection("fortran", "source")
        return original_detect(path, content=content)

    monkeypatch.setattr(ingestion.pipeline, "detect_language", detect_fortran)
    unsupported = HistoricalParentSnapshotBuilder(
        unsupported_repo, repository="demo"
    ).build(unsupported_target)
    assert isinstance(unsupported, UnavailableParentSnapshot)
    assert unsupported.reason == "incomplete_source_coverage"
    assert unsupported.parent_commit_sha == unsupported_parent
    assert "legacy.f" in unsupported.incomplete_paths


@pytest.mark.parametrize(
    ("entry_kind", "expected_reason"),
    [
        ("symlink", "unsupported_symlink"),
        ("submodule", "unsupported_submodule"),
    ],
)
def test_rejected_parent_symlinks_and_submodules_are_typed_unavailable(
    tmp_path: Path,
    entry_kind: str,
    expected_reason: str,
) -> None:
    repository = _initialize_repository(tmp_path / entry_kind)
    _write(repository, "base.txt", "base\n")
    base_commit = _commit(repository, "base")
    if entry_kind == "symlink":
        object_id = _git_bytes(
            repository,
            "hash-object",
            "-w",
            "--stdin",
            input_data=b"target.py",
        ).decode("ascii").strip()
        _git(repository, "update-index", "--add", "--cacheinfo", f"120000,{object_id},link.py")
        source_path = "link.py"
    else:
        object_id = base_commit
        _git(
            repository,
            "update-index",
            "--add",
            "--cacheinfo",
            f"160000,{object_id},nested-module",
        )
        source_path = "nested-module"
    _git(repository, "commit", "-q", "-m", f"add {entry_kind}")
    parent = _git(repository, "rev-parse", "HEAD")
    _write(repository, "app.py", "def target():\n    return 1\n")
    target = _commit(repository, "ordinary target")

    result = HistoricalParentSnapshotBuilder(repository, repository="demo").build(
        target
    )

    assert isinstance(result, UnavailableParentSnapshot)
    assert result.reason == expected_reason
    assert result.parent_commit_sha == parent
    assert result.source_path == source_path
    assert result.object_oid == object_id
    assert result.cause_type in {"UnsupportedSymbolicLinkError", "UnsupportedSubmoduleError"}


def test_missing_parent_blob_is_unavailable_with_object_provenance(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "app.py", "def calculate():\n    return 1\n")
    parent = _commit(repository, "parent")
    blob_oid = _git(repository, "rev-parse", f"{parent}:app.py")
    _write(repository, "app.py", "def calculate():\n    return 2\n")
    target = _commit(repository, "change")
    blob_path = repository / ".git" / "objects" / blob_oid[:2] / blob_oid[2:]
    assert blob_path.exists()
    blob_path.chmod(0o666)
    blob_path.unlink()

    result = HistoricalParentSnapshotBuilder(repository, repository="demo").build(
        target
    )

    assert isinstance(result, UnavailableParentSnapshot)
    assert result.reason == "missing_blob"
    assert result.parent_commit_sha == parent
    assert result.source_path == "app.py"
    assert result.object_oid == blob_oid
    assert result.details


def test_target_symlink_cannot_turn_a_parent_function_into_a_negative_label(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "app.py", "def removed():\n    return 1\n")
    parent = _commit(repository, "parent")
    (repository / "app.py").unlink()
    link_blob = _git_bytes(
        repository,
        "hash-object",
        "-w",
        "--stdin",
        input_data=b"target.py",
    ).decode("ascii").strip()
    _git(repository, "update-index", "--add", "--cacheinfo", f"120000,{link_blob},app.py")
    _git(repository, "commit", "-q", "-m", "replace source with symlink")
    target = _git(repository, "rev-parse", "HEAD")

    result = HistoricalParentSnapshotBuilder(repository, repository="demo").build(
        target
    )

    assert isinstance(result, HistoricalParentSnapshot)
    assert result.parent_commit_sha == parent
    assert not result.labels.fully_observed
    assert any("symbolic link" in issue.message for issue in result.labels.issues)
    assert len(result.labels.labels) == 1
    label = result.labels.labels[0]
    mapping = _mapping_for(result, label)
    assert label.label == "unknown"
    assert mapping.status == "mapped"
    assert mapping.mapped_label == "unknown"


def test_graph_cache_reuses_tree_content_but_rebinds_commit_metadata(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "app.py", "def value():\n    return 1\n")
    root = _commit(repository, "root")
    base_branch = _git(repository, "branch", "--show-current")
    _git(repository, "checkout", "-q", "-b", "target-one")
    _write(repository, "app.py", "def value():\n    return 2\n")
    target_one = _commit(repository, "target one")
    _git(repository, "checkout", "-q", base_branch)
    parent_two = _commit(repository, "second parent with same tree", allow_empty=True)
    _write(repository, "app.py", "def value():\n    return 3\n")
    target_two = _commit(repository, "target two")
    assert _git(repository, "rev-parse", f"{root}^{{tree}}") == _git(
        repository, "rev-parse", f"{parent_two}^{{tree}}"
    )

    builder = HistoricalParentSnapshotBuilder(repository, repository="demo")
    first, second = builder.build_many((target_one, target_two))

    assert isinstance(first, HistoricalParentSnapshot)
    assert isinstance(second, HistoricalParentSnapshot)
    assert first.parent_commit_sha == root
    assert second.parent_commit_sha == parent_two
    assert first.parent_tree_oid == second.parent_tree_oid
    assert not first.cache_hit
    assert second.cache_hit
    assert first.graph_snapshot.commit_hash == root
    assert second.graph_snapshot.commit_hash == parent_two
    assert second.graph_snapshot.snapshot_id == f"commit:{parent_two}"
    assert {
        node.uid for node in first.graph_snapshot.nodes
    } == {node.uid for node in second.graph_snapshot.nodes}
    builder.analysis_config_id = "ripple-graph-v2"
    different_configuration = builder.build(target_one)
    assert isinstance(different_configuration, HistoricalParentSnapshot)
    assert not different_configuration.cache_hit


def test_non_source_files_do_not_make_a_verified_parent_unavailable(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "README.txt", "ordinary documentation\n")
    _write(repository, "app.py", "def stable():\n    return 1\n")
    _commit(repository, "parent")
    _write(repository, "app.py", "def stable():\n    return 2\n")
    target = _commit(repository, "change source")

    result = HistoricalParentSnapshotBuilder(repository, repository="demo").build(
        target
    )

    assert isinstance(result, HistoricalParentSnapshot)
    assert result.graph_snapshot.collection_statuses["code"] == "complete"
