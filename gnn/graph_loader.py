"""Load a Ripple graph snapshot into a CPU-resident PyTorch Geometric graph."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import TypeAlias

import torch
from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError
from torch_geometric.data import HeteroData

from knowledge_graph.entity_ids import commit_uid
from knowledge_graph.schema import (
    COLLECTION_NAMES,
    COLLECTION_STATUSES,
    EDGE_TYPES,
    NODE_LABELS,
)

GraphPath: TypeAlias = str | Path
CanonicalEdgeType: TypeAlias = tuple[str, str, str]

_GRAPH_SCHEMA_VERSIONS = frozenset({"1.2", "1.3", "1.4", "1.5"})
_COMPANION_SCHEMA_VERSIONS = frozenset({"1.1", "1.2", "1.3", "1.4", "1.5"})
_SCHEMA_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "docs" / "contract" / "schemas"
)
_COMPANION_SCHEMA_FILES = {
    "code": "code.schema.json",
    "evidence": "evidence.schema.json",
}
_IDENTITY_FIELDS = (
    "repository",
    "commit_hash",
    "snapshot_id",
    "snapshot_kind",
    "base_commit_hash",
)
_COMMIT_HASH = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_COLLECTION_STATUS_KEYS = COLLECTION_NAMES
_GRAPH_COMMON_FIELDS = frozenset(
    {
        "schema_version",
        "repository",
        "commit_hash",
        "snapshot_id",
        "snapshot_kind",
        "base_commit_hash",
        "collection_statuses",
        "nodes",
        "edges",
    }
)
_GRAPH_V13_FIELDS = _GRAPH_COMMON_FIELDS | {
    "repository_path",
    "generated_at",
    "source_redaction",
}
_GRAPH_V14_FIELDS = _GRAPH_V13_FIELDS | {"incomplete_files"}
_GRAPH_V15_FIELDS = _GRAPH_V13_FIELDS | {"incomplete_files"}
_GRAPH_V12_OPTIONAL_FIELDS = frozenset(
    {"repository_path", "generated_at", "source_redaction"}
)
_NODE_FIELDS = frozenset({"uid", "label", "properties"})
_EDGE_FIELDS = frozenset(
    {"uid", "type", "source_uid", "target_uid", "properties"}
)
_SOURCE_REDACTION_FIELDS = frozenset(
    {
        "enabled",
        "ruleset",
        "redacted_occurrences",
        "custom_values_configured",
    }
)


@dataclass(frozen=True)
class ValidationIssue:
    """One contextual validation problem found while loading an export."""

    file: str
    field: str
    message: str
    severity: str = "error"
    skipped: bool = False
    record: str | None = None

    def __str__(self) -> str:
        return f"{self.file}: {self.field}: {self.message}"


@dataclass(frozen=True)
class ValidationReport:
    """Validation results, including records skipped in non-strict mode."""

    issues: tuple[ValidationIssue, ...] = ()

    @property
    def error_count(self) -> int:
        return sum(issue.severity == "error" for issue in self.issues)

    @property
    def warning_count(self) -> int:
        return sum(issue.severity == "warning" for issue in self.issues)

    @property
    def skipped_record_count(self) -> int:
        return len(
            {
                issue.record
                for issue in self.issues
                if issue.skipped and issue.record is not None
            }
        )

    @property
    def is_valid(self) -> bool:
        return self.error_count == 0


@dataclass(frozen=True)
class SnapshotMetadata:
    """Snapshot identity and collection state read from the graph export."""

    repository: str
    commit_hash: str
    snapshot_id: str
    snapshot_kind: str
    base_commit_hash: str
    schema_version: str
    collection_statuses: dict[str, str] | None
    companion_schema_versions: dict[str, str] = field(default_factory=dict)
    incomplete_files: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class LoadedRippleSnapshot:
    """PyG data plus the original Ripple identities and validation results.

    ``uid_to_index`` maps each node type to its original Ripple UID/index map.
    Node stores also contain UID-ordered ``uid``, ``properties`` and ``origin``
    lists. ``edge_uid_by_type`` is aligned with each relation store's edge
    columns and ``edge_uid`` list.
    """

    data: HeteroData
    metadata: SnapshotMetadata
    validation_report: ValidationReport
    uid_to_index: dict[str, dict[str, int]]
    edge_uid_by_type: dict[CanonicalEdgeType, tuple[str, ...]]
    special_node_uids: tuple[str, ...]


class RippleGraphLoaderError(ValueError):
    """Raised when an export cannot be loaded or validated."""

    def __init__(
        self,
        message: str,
        report: ValidationReport | None = None,
    ) -> None:
        self.report = report or ValidationReport()
        super().__init__(message)


class UnsupportedSchemaVersionError(RippleGraphLoaderError):
    """Raised when an artifact version has no supported parser."""


@dataclass(frozen=True)
class _NodeRecord:
    uid: str
    label: str
    properties: dict[str, object]
    origin: str


@dataclass(frozen=True)
class _EdgeRecord:
    uid: str
    relation: str
    source_uid: str
    target_uid: str
    properties: dict[str, object]
    record: str


def _add_issue(
    issues: list[ValidationIssue],
    path: Path,
    field_name: str,
    message: str,
    *,
    skipped: bool = False,
    record: str | None = None,
) -> None:
    issues.append(
        ValidationIssue(
            file=str(path),
            field=field_name,
            message=message,
            skipped=skipped,
            record=record,
        )
    )


def _validation_error(issues: list[ValidationIssue]) -> RippleGraphLoaderError:
    report = ValidationReport(tuple(issues))
    details = "\n".join(f"- {issue}" for issue in report.issues)
    return RippleGraphLoaderError(f"Ripple snapshot validation failed:\n{details}", report)


def _read_json(path: Path, role: str) -> dict[str, object]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            document = json.load(
                stream,
                object_pairs_hook=_unique_object_keys,
                parse_constant=_reject_json_constant,
            )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise RippleGraphLoaderError(
            f"Unable to read {role} JSON at {path}: {error}"
        ) from error
    if not isinstance(document, dict):
        raise RippleGraphLoaderError(
            f"{path}: $: expected a JSON object for {role}."
        )
    return document


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON numeric constant {value!r}")


def _unique_object_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _is_nonempty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _fatal_issue(
    path: Path,
    field_name: str,
    message: str,
    *,
    unsupported_version: bool = False,
) -> RippleGraphLoaderError:
    issue = ValidationIssue(str(path), field_name, message)
    report = ValidationReport((issue,))
    error_type = (
        UnsupportedSchemaVersionError
        if unsupported_version
        else RippleGraphLoaderError
    )
    return error_type(f"{issue}", report)


def _validate_timestamp(
    value: object,
    path: Path,
    field_name: str,
    issues: list[ValidationIssue],
) -> None:
    if not _is_nonempty_string(value):
        _add_issue(issues, path, field_name, "expected a non-empty date-time string.")
        return
    assert isinstance(value, str)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        _add_issue(issues, path, field_name, "expected an ISO 8601 date-time.")
        return
    if parsed.tzinfo is None:
        _add_issue(issues, path, field_name, "date-time must include a timezone.")


def _validate_redaction_metadata(
    value: object,
    path: Path,
    issues: list[ValidationIssue],
) -> None:
    field_name = "source_redaction"
    if not isinstance(value, dict):
        _add_issue(issues, path, field_name, "expected an object.")
        return
    missing = _SOURCE_REDACTION_FIELDS - value.keys()
    extra = value.keys() - _SOURCE_REDACTION_FIELDS
    for key in sorted(missing):
        _add_issue(issues, path, f"{field_name}.{key}", "required field is missing.")
    for key in sorted(extra):
        _add_issue(
            issues,
            path,
            f"{field_name}.{key}",
            "field is not in the supported schema contract.",
        )
    if "enabled" in value and not isinstance(value["enabled"], bool):
        _add_issue(issues, path, f"{field_name}.enabled", "expected a boolean.")
    if "ruleset" in value and not _is_nonempty_string(value["ruleset"]):
        _add_issue(issues, path, f"{field_name}.ruleset", "expected a non-empty string.")
    for key in ("redacted_occurrences", "custom_values_configured"):
        count = value.get(key)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            _add_issue(issues, path, f"{field_name}.{key}", "expected a non-negative integer.")


def _validate_collection_statuses(
    value: object,
    path: Path,
    issues: list[ValidationIssue],
) -> dict[str, str] | None:
    if not isinstance(value, dict):
        _add_issue(issues, path, "collection_statuses", "expected an object.")
        return None
    missing = _COLLECTION_STATUS_KEYS - value.keys()
    extra = value.keys() - _COLLECTION_STATUS_KEYS
    for key in sorted(missing):
        _add_issue(
            issues,
            path,
            f"collection_statuses.{key}",
            "required collection status is missing.",
        )
    for key in sorted(extra):
        _add_issue(
            issues,
            path,
            f"collection_statuses.{key}",
            "unknown collection status.",
        )
    statuses: dict[str, str] = {}
    for key in sorted(_COLLECTION_STATUS_KEYS & value.keys()):
        status = value[key]
        if not isinstance(status, str) or status not in COLLECTION_STATUSES:
            _add_issue(
                issues,
                path,
                f"collection_statuses.{key}",
                f"unsupported status {status!r}.",
            )
        else:
            statuses[key] = status
    if missing or extra or len(statuses) != len(_COLLECTION_STATUS_KEYS):
        return None
    return statuses


def _validate_incomplete_files(
    value: object,
    collection_statuses: dict[str, str] | None,
    path: Path,
    issues: list[ValidationIssue],
) -> dict[str, tuple[str, ...]]:
    if not isinstance(value, dict):
        _add_issue(issues, path, "incomplete_files", "expected an object.")
        return {}

    incomplete_files: dict[str, tuple[str, ...]] = {}
    for collection, paths in sorted(value.items()):
        if not isinstance(collection, str) or collection not in COLLECTION_NAMES:
            _add_issue(
                issues,
                path,
                f"incomplete_files.{collection}",
                "unknown collection name.",
            )
            continue
        if (
            collection_statuses is not None
            and collection_statuses.get(collection) != "partial"
        ):
            _add_issue(
                issues,
                path,
                f"incomplete_files.{collection}",
                "incomplete files may only be listed for a partial collection.",
            )
        if not isinstance(paths, list) or not paths:
            _add_issue(
                issues,
                path,
                f"incomplete_files.{collection}",
                "expected a non-empty array of paths.",
            )
            continue
        if any(not _is_nonempty_string(item) for item in paths):
            _add_issue(
                issues,
                path,
                f"incomplete_files.{collection}",
                "paths must be non-empty strings.",
            )
            continue
        if len(set(paths)) != len(paths):
            _add_issue(
                issues,
                path,
                f"incomplete_files.{collection}",
                "paths must be unique.",
            )
            continue
        incomplete_files[collection] = tuple(paths)
    return incomplete_files


@cache
def _companion_schema_validator(
    role: str,
    version: str,
) -> Draft202012Validator:
    schema_path = _SCHEMA_DIRECTORY / _COMPANION_SCHEMA_FILES[role]
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RippleGraphLoaderError(
            f"Could not read the {role} companion schema at {schema_path}: {error}."
        ) from error
    if not isinstance(schema, dict):
        raise RippleGraphLoaderError(
            f"The {role} companion schema at {schema_path} must be an object."
        )

    properties = schema.get("properties")
    version_schema = (
        properties.get("schema_version") if isinstance(properties, dict) else None
    )
    if not isinstance(version_schema, dict):
        raise RippleGraphLoaderError(
            f"The {role} companion schema at {schema_path} has no schema_version rule."
        )
    version_schema["const"] = version

    if version == "1.4" and role == "code":
        definitions = schema.get("$defs")
        file_schema = definitions.get("file") if isinstance(definitions, dict) else None
        parser_schema = (
            file_schema.get("properties", {}).get("parser")
            if isinstance(file_schema, dict)
            and isinstance(file_schema.get("properties"), dict)
            else None
        )
        parser_rules = (
            parser_schema.get("allOf") if isinstance(parser_schema, dict) else None
        )
        then_schema = (
            parser_rules[0].get("then")
            if isinstance(parser_rules, list)
            and parser_rules
            and isinstance(parser_rules[0], dict)
            else None
        )
        then_properties = (
            then_schema.get("properties") if isinstance(then_schema, dict) else None
        )
        name_schema = (
            then_properties.get("name")
            if isinstance(then_properties, dict)
            else None
        )
        if not isinstance(name_schema, dict):
            raise RippleGraphLoaderError(
                f"The code companion schema at {schema_path} has no parser-name rule."
            )
        # Contract 1.4 supported only the Python parser; 1.5 generalized its name.
        name_schema.clear()
        name_schema["const"] = "tree-sitter-python"

    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as error:
        raise RippleGraphLoaderError(
            f"The {role} companion schema at {schema_path} is invalid: {error.message}."
        ) from error
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _schema_error_field(error: ValidationError) -> str:
    field = "$"
    for part in error.absolute_path:
        if isinstance(part, int):
            field += f"[{part}]"
        else:
            field += f".{part}"
    return field


def _schema_error_message(error: ValidationError) -> str:
    if error.validator == "required" and isinstance(error.instance, dict):
        required = error.validator_value
        if isinstance(required, list):
            missing = sorted(set(required) - error.instance.keys())
            if missing:
                return f"required field {missing[0]!r} is missing."
    if error.validator == "type":
        return f"expected type {error.validator_value!r}."
    if error.validator == "additionalProperties":
        if isinstance(error.instance, dict) and error.validator_value is False:
            declared = error.schema.get("properties", {})
            if isinstance(declared, dict):
                extras = sorted(error.instance.keys() - declared.keys())
                if extras:
                    return f"unexpected property {extras[0]!r}."
            return "unexpected additional property."
    if error.validator == "minLength":
        return "expected a non-empty string."
    if error.validator == "format":
        return f"expected a valid {error.validator_value}."
    if error.validator in {"const", "enum"}:
        return "value does not match the schema constraint."
    return f"fails the schema {error.validator!r} constraint."


def _validate_companion_schema(
    document: dict[str, object],
    path: Path,
    role: str,
    version: str,
    issues: list[ValidationIssue],
) -> None:
    validator = _companion_schema_validator(role, version)
    errors = sorted(
        validator.iter_errors(document),
        key=lambda error: (
            tuple(str(part) for part in error.absolute_path),
            str(error.validator),
        ),
    )
    for error in errors:
        _add_issue(
            issues,
            path,
            f"{role}.{_schema_error_field(error)}",
            _schema_error_message(error),
        )


def _load_graph_metadata(
    document: dict[str, object],
    path: Path,
    issues: list[ValidationIssue],
) -> SnapshotMetadata:
    version = document.get("schema_version")
    if not isinstance(version, str) or version not in _GRAPH_SCHEMA_VERSIONS:
        supported = ", ".join(sorted(_GRAPH_SCHEMA_VERSIONS))
        raise _fatal_issue(
            path,
            "schema_version",
            f"unsupported graph schema version {version!r}; supported versions: {supported}.",
            unsupported_version=True,
        )

    if version == "1.5":
        allowed_fields = _GRAPH_V15_FIELDS
        required_fields = _GRAPH_V15_FIELDS
    elif version == "1.4":
        allowed_fields = _GRAPH_V14_FIELDS
        required_fields = _GRAPH_V14_FIELDS
    elif version == "1.3":
        allowed_fields = _GRAPH_V13_FIELDS
        required_fields = _GRAPH_V13_FIELDS
    else:
        allowed_fields = _GRAPH_COMMON_FIELDS | _GRAPH_V12_OPTIONAL_FIELDS
        required_fields = _GRAPH_COMMON_FIELDS
    for field_name in sorted(required_fields - document.keys()):
        _add_issue(issues, path, field_name, "required field is missing.")
    for field_name in sorted(document.keys() - allowed_fields):
        _add_issue(
            issues,
            path,
            field_name,
            f"field is not supported by graph schema {version}.",
        )

    identity: dict[str, str] = {}
    for field_name in _IDENTITY_FIELDS:
        value = document.get(field_name)
        if not _is_nonempty_string(value):
            raise _fatal_issue(
                path,
                field_name,
                "snapshot identity must be a non-empty string.",
            )
        assert isinstance(value, str)
        identity[field_name] = value

    repository = identity["repository"]
    commit_hash = identity["commit_hash"]
    snapshot_id = identity["snapshot_id"]
    snapshot_kind = identity["snapshot_kind"]
    base_commit_hash = identity["base_commit_hash"]
    if not _COMMIT_HASH.fullmatch(commit_hash):
        raise _fatal_issue(
            path,
            "commit_hash",
            "expected a 40- or 64-character lowercase hexadecimal commit hash.",
        )
    if not _COMMIT_HASH.fullmatch(base_commit_hash):
        raise _fatal_issue(
            path,
            "base_commit_hash",
            "expected a 40- or 64-character lowercase hexadecimal commit hash.",
        )
    if snapshot_kind == "committed":
        expected_snapshot_id = f"commit:{commit_hash}"
    elif snapshot_kind == "isolated_worktree":
        expected_snapshot_id = None
    else:
        raise _fatal_issue(
            path,
            "snapshot_kind",
            f"unsupported snapshot kind {snapshot_kind!r}.",
        )
    if snapshot_kind == "committed":
        if snapshot_id != expected_snapshot_id:
            raise _fatal_issue(
                path,
                "snapshot_id",
                f"committed snapshot ID must be {expected_snapshot_id!r}.",
            )
        if base_commit_hash != commit_hash:
            raise _fatal_issue(
                path,
                "base_commit_hash",
                "committed snapshots must use their commit hash as the base.",
            )
    else:
        tree_hash = snapshot_id.removeprefix("tree:")
        if not snapshot_id.startswith("tree:") or not _COMMIT_HASH.fullmatch(tree_hash):
            raise _fatal_issue(
                path,
                "snapshot_id",
                "isolated worktree snapshot ID must be tree:<40-or-64-hex-digits>.",
            )
        if base_commit_hash != commit_hash:
            raise _fatal_issue(
                path,
                "base_commit_hash",
                "isolated worktree snapshots must use the recorded commit as their base.",
            )

    if version in {"1.3", "1.4", "1.5"}:
        repository_path = document.get("repository_path")
        if not _is_nonempty_string(repository_path):
            _add_issue(issues, path, "repository_path", "expected a non-empty string.")
        _validate_timestamp(document.get("generated_at"), path, "generated_at", issues)
        _validate_redaction_metadata(document.get("source_redaction"), path, issues)
    else:
        if "repository_path" in document and not _is_nonempty_string(
            document["repository_path"]
        ):
            _add_issue(issues, path, "repository_path", "expected a non-empty string.")
        if "generated_at" in document:
            _validate_timestamp(document["generated_at"], path, "generated_at", issues)
        if "source_redaction" in document and not isinstance(
            document["source_redaction"], dict
        ):
            _add_issue(
                issues,
                path,
                "source_redaction",
                "expected an object when present in graph schema 1.2.",
            )

    statuses = _validate_collection_statuses(
        document.get("collection_statuses"), path, issues
    )
    incomplete_files = (
        _validate_incomplete_files(
            document.get("incomplete_files"), statuses, path, issues
        )
        if version in {"1.4", "1.5"} and "incomplete_files" in document
        else {}
    )
    return SnapshotMetadata(
        repository=repository,
        commit_hash=commit_hash,
        snapshot_id=snapshot_id,
        snapshot_kind=snapshot_kind,
        base_commit_hash=base_commit_hash,
        schema_version=version,
        collection_statuses=statuses,
        incomplete_files=incomplete_files,
    )


def _check_property_value(value: object) -> bool:
    if value is None or isinstance(value, (str, bool)):
        return True
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(
            isinstance(item, str)
            or (isinstance(item, int) and not isinstance(item, bool))
            for item in value
        )
    return False


def _validate_properties(
    value: object,
    path: Path,
    field_name: str,
    issues: list[ValidationIssue],
    record: str,
) -> dict[str, object] | None:
    if not isinstance(value, dict):
        _add_issue(
            issues,
            path,
            field_name,
            "expected an object of JSON-compatible Ripple properties.",
            skipped=True,
            record=record,
        )
        return None
    valid = True
    for key, property_value in value.items():
        if not _check_property_value(property_value):
            valid = False
            _add_issue(
                issues,
                path,
                f"{field_name}.{key}",
                "expected a scalar or a list of strings/integers.",
                skipped=True,
                record=record,
            )
    return dict(value) if valid else None


def _duplicate_record_ids(
    records: list[object],
    id_field: str,
    prefix: str,
    path: Path,
    issues: list[ValidationIssue],
) -> set[str]:
    values = [
        item.get(id_field)
        for item in records
        if isinstance(item, dict)
        and _is_nonempty_string(item.get(id_field))
    ]
    duplicates = {
        uid for uid, count in Counter(values).items() if count > 1
    }
    for index, item in enumerate(records):
        if isinstance(item, dict) and item.get(id_field) in duplicates:
            record = f"{prefix}[{index}]"
            _add_issue(
                issues,
                path,
                f"{record}.{id_field}",
                f"duplicate identifier {item[id_field]!r}; all records with this ID are skipped.",
                skipped=True,
                record=record,
            )
    return duplicates


def _validate_node(
    value: object,
    index: int,
    repository: str,
    current_commit_uid: str,
    version: str,
    path: Path,
    issues: list[ValidationIssue],
) -> _NodeRecord | None:
    record = f"nodes[{index}]"
    if not isinstance(value, dict):
        _add_issue(
            issues,
            path,
            record,
            "expected a node object; record skipped.",
            skipped=True,
            record=record,
        )
        return None
    valid = True
    for key in sorted(_NODE_FIELDS - value.keys()):
        valid = False
        _add_issue(
            issues,
            path,
            f"{record}.{key}",
            "required field is missing; record skipped.",
            skipped=True,
            record=record,
        )
    for key in sorted(value.keys() - _NODE_FIELDS):
        valid = False
        _add_issue(
            issues,
            path,
            f"{record}.{key}",
            f"unexpected field for graph schema {version}; record skipped.",
            skipped=True,
            record=record,
        )
    uid = value.get("uid")
    label = value.get("label")
    if not _is_nonempty_string(uid):
        valid = False
        _add_issue(
            issues,
            path,
            f"{record}.uid",
            "expected a non-empty string; record skipped.",
            skipped=True,
            record=record,
        )
    elif not uid.startswith(f"{repository}|"):
        valid = False
        _add_issue(
            issues,
            path,
            f"{record}.uid",
            "regular node UIDs must use the repository|key form; record skipped.",
            skipped=True,
            record=record,
        )
    if not isinstance(label, str) or label not in NODE_LABELS:
        valid = False
        _add_issue(
            issues,
            path,
            f"{record}.label",
            f"unsupported node label {label!r}; record skipped.",
            skipped=True,
            record=record,
        )
    if uid == current_commit_uid and label != "Commit":
        valid = False
        _add_issue(
            issues,
            path,
            f"{record}.label",
            "the current commit UID must use the Commit label; record skipped.",
            skipped=True,
            record=record,
        )
    properties = _validate_properties(
        value.get("properties"),
        path,
        f"{record}.properties",
        issues,
        record,
    )
    if properties is None:
        valid = False
    if not valid:
        return None
    assert isinstance(uid, str)
    assert isinstance(label, str)
    assert properties is not None
    return _NodeRecord(uid, label, properties, "export")


def _validate_edge(
    value: object,
    index: int,
    version: str,
    path: Path,
    issues: list[ValidationIssue],
) -> _EdgeRecord | None:
    record = f"edges[{index}]"
    if not isinstance(value, dict):
        _add_issue(
            issues,
            path,
            record,
            "expected an edge object; record skipped.",
            skipped=True,
            record=record,
        )
        return None
    valid = True
    for key in sorted(_EDGE_FIELDS - value.keys()):
        valid = False
        _add_issue(
            issues,
            path,
            f"{record}.{key}",
            "required field is missing; record skipped.",
            skipped=True,
            record=record,
        )
    for key in sorted(value.keys() - _EDGE_FIELDS):
        valid = False
        _add_issue(
            issues,
            path,
            f"{record}.{key}",
            f"unexpected field for graph schema {version}; record skipped.",
            skipped=True,
            record=record,
        )
    uid = value.get("uid")
    relation = value.get("type")
    source_uid = value.get("source_uid")
    target_uid = value.get("target_uid")
    for key, item in (
        ("uid", uid),
        ("source_uid", source_uid),
        ("target_uid", target_uid),
    ):
        if not _is_nonempty_string(item):
            valid = False
            _add_issue(
                issues,
                path,
                f"{record}.{key}",
                "expected a non-empty string; record skipped.",
                skipped=True,
                record=record,
            )
    if not isinstance(relation, str) or relation not in EDGE_TYPES:
        valid = False
        _add_issue(
            issues,
            path,
            f"{record}.type",
            f"unsupported relationship type {relation!r}; record skipped.",
            skipped=True,
            record=record,
        )
    properties = _validate_properties(
        value.get("properties"),
        path,
        f"{record}.properties",
        issues,
        record,
    )
    if properties is None:
        valid = False
    if not valid:
        return None
    assert isinstance(uid, str)
    assert isinstance(relation, str)
    assert isinstance(source_uid, str)
    assert isinstance(target_uid, str)
    assert properties is not None
    return _EdgeRecord(uid, relation, source_uid, target_uid, properties, record)


def _check_companion(
    path: Path,
    role: str,
    expected: SnapshotMetadata,
    issues: list[ValidationIssue],
    strict: bool,
) -> str | None:
    try:
        document = _read_json(path, role)
    except UnsupportedSchemaVersionError:
        raise
    except RippleGraphLoaderError as error:
        if strict:
            raise error
        _add_issue(issues, path, "$", str(error))
        return None

    version = document.get("schema_version")
    if version is not None and (
        not isinstance(version, str)
        or version not in _COMPANION_SCHEMA_VERSIONS
    ):
        supported = ", ".join(sorted(_COMPANION_SCHEMA_VERSIONS))
        raise _fatal_issue(
            path,
            "schema_version",
            f"unsupported {role} schema version {version!r}; supported versions: {supported}.",
            unsupported_version=True,
        )
    if not isinstance(version, str):
        _add_issue(
            issues,
            path,
            "schema_version",
            "expected a supported schema version string.",
        )
    elif version in {"1.4", "1.5"}:
        _validate_companion_schema(document, path, role, version, issues)
        if "generated_at" in document:
            _validate_timestamp(document["generated_at"], path, "generated_at", issues)
        companion_statuses = (
            _validate_collection_statuses(
                document["collection_statuses"], path, issues
            )
            if "collection_statuses" in document
            else None
        )
        if (
            expected.schema_version in {"1.4", "1.5"}
            and companion_statuses is not None
            and expected.collection_statuses is not None
            and companion_statuses != expected.collection_statuses
        ):
            _add_issue(
                issues,
                path,
                "collection_statuses",
                "does not match graph snapshot collection statuses.",
            )
        if "incomplete_files" in document:
            companion_incomplete_files = _validate_incomplete_files(
                document["incomplete_files"],
                companion_statuses,
                path,
                issues,
            )
            if (
                expected.schema_version in {"1.4", "1.5"}
                and "incomplete_files" in document
                and companion_incomplete_files != expected.incomplete_files
            ):
                _add_issue(
                    issues,
                    path,
                    "incomplete_files",
                    "does not match graph snapshot incomplete files.",
                )
    for field_name in _IDENTITY_FIELDS:
        if field_name not in document:
            continue
        actual = document[field_name]
        if not _is_nonempty_string(actual):
            _add_issue(
                issues,
                path,
                field_name,
                "expected a non-empty string when present.",
            )
        elif actual != getattr(expected, field_name):
            _add_issue(
                issues,
                path,
                field_name,
                f"does not match graph snapshot value {getattr(expected, field_name)!r}.",
            )
    return version if isinstance(version, str) else None


def load_ripple_snapshot(
    graph_path: GraphPath,
    code_path: GraphPath | None = None,
    evidence_path: GraphPath | None = None,
    strict: bool = True,
) -> LoadedRippleSnapshot:
    """Load one Ripple graph export as a CPU PyG ``HeteroData`` object.

    Graph schema versions 1.2, 1.3, 1.4 and 1.5 are supported. Companion
    versions 1.1, 1.2, 1.3, 1.4 and 1.5 are recognized.
    Versions 1.4 and 1.5 validate their complete companion contracts, including
    identity and nested structures; legacy companions retain their prior
    compatibility checks. In non-strict mode malformed records are reported
    and skipped, while unrecognized versions and unreadable graph files fail.
    """
    if not isinstance(strict, bool):
        raise TypeError("strict must be a boolean.")
    graph_file = Path(graph_path)
    issues: list[ValidationIssue] = []
    graph_document = _read_json(graph_file, "graph")
    metadata = _load_graph_metadata(graph_document, graph_file, issues)

    companion_versions: dict[str, str] = {}
    for role, companion_path in (
        ("code", code_path),
        ("evidence", evidence_path),
    ):
        if companion_path is None:
            continue
        companion_file = Path(companion_path)
        version = _check_companion(
            companion_file,
            role,
            metadata,
            issues,
            strict,
        )
        if version is not None:
            companion_versions[role] = version
    metadata = SnapshotMetadata(
        repository=metadata.repository,
        commit_hash=metadata.commit_hash,
        snapshot_id=metadata.snapshot_id,
        snapshot_kind=metadata.snapshot_kind,
        base_commit_hash=metadata.base_commit_hash,
        schema_version=metadata.schema_version,
        collection_statuses=metadata.collection_statuses,
        companion_schema_versions=companion_versions,
        incomplete_files=metadata.incomplete_files,
    )

    nodes_value = graph_document.get("nodes")
    if not isinstance(nodes_value, list):
        _add_issue(issues, graph_file, "nodes", "expected an array.")
        nodes_value = []
    edges_value = graph_document.get("edges")
    if not isinstance(edges_value, list):
        _add_issue(issues, graph_file, "edges", "expected an array.")
        edges_value = []

    duplicate_node_uids = _duplicate_record_ids(
        nodes_value, "uid", "nodes", graph_file, issues
    )
    duplicate_edge_uids = _duplicate_record_ids(
        edges_value, "uid", "edges", graph_file, issues
    )
    current_commit = commit_uid(metadata.repository, metadata.commit_hash)

    nodes_by_uid: dict[str, _NodeRecord] = {}
    for index, raw_node in enumerate(nodes_value):
        if (
            isinstance(raw_node, dict)
            and raw_node.get("uid") in duplicate_node_uids
        ):
            continue
        node = _validate_node(
            raw_node,
            index,
            metadata.repository,
            current_commit,
            metadata.schema_version,
            graph_file,
            issues,
        )
        if node is not None:
            nodes_by_uid[node.uid] = node

    parsed_edges: list[_EdgeRecord] = []
    for index, raw_edge in enumerate(edges_value):
        if (
            isinstance(raw_edge, dict)
            and raw_edge.get("uid") in duplicate_edge_uids
        ):
            continue
        edge = _validate_edge(
            raw_edge,
            index,
            metadata.schema_version,
            graph_file,
            issues,
        )
        if edge is not None:
            parsed_edges.append(edge)

    special_nodes: dict[str, _NodeRecord] = {}
    valid_edges: list[_EdgeRecord] = []
    for edge in parsed_edges:
        endpoints_valid = True
        if edge.source_uid == metadata.repository:
            source_is_special = True
        elif edge.source_uid == current_commit:
            source_is_special = edge.source_uid not in nodes_by_uid
        elif edge.source_uid not in nodes_by_uid:
            source_is_special = False
            endpoints_valid = False
            _add_issue(
                issues,
                graph_file,
                f"{edge.record}.source_uid",
                f"missing endpoint {edge.source_uid!r}; edge skipped.",
                skipped=True,
                record=edge.record,
            )
        else:
            source_is_special = False

        if edge.target_uid == metadata.repository:
            endpoints_valid = False
            _add_issue(
                issues,
                graph_file,
                f"{edge.record}.target_uid",
                "the repository special endpoint is valid only as an edge source; edge skipped.",
                skipped=True,
                record=edge.record,
            )
            target_is_special = False
        elif edge.target_uid == current_commit:
            target_is_special = edge.target_uid not in nodes_by_uid
        elif edge.target_uid not in nodes_by_uid:
            target_is_special = False
            endpoints_valid = False
            _add_issue(
                issues,
                graph_file,
                f"{edge.record}.target_uid",
                f"missing endpoint {edge.target_uid!r}; edge skipped.",
                skipped=True,
                record=edge.record,
            )
        else:
            target_is_special = False
        if endpoints_valid:
            if source_is_special:
                special_nodes.setdefault(
                    edge.source_uid,
                    _NodeRecord(
                        edge.source_uid,
                        "Repository"
                        if edge.source_uid == metadata.repository
                        else "Commit",
                        {},
                        "special_entity",
                    ),
                )
            if target_is_special:
                special_nodes.setdefault(
                    edge.target_uid,
                    _NodeRecord(edge.target_uid, "Commit", {}, "special_entity"),
                )
            valid_edges.append(edge)

    all_nodes = {**nodes_by_uid, **special_nodes}
    nodes_by_type: dict[str, list[_NodeRecord]] = defaultdict(list)
    for node in all_nodes.values():
        nodes_by_type[node.label].append(node)

    data = HeteroData()
    uid_to_index: dict[str, dict[str, int]] = {}
    for node_type, records in sorted(nodes_by_type.items()):
        records.sort(key=lambda node: node.uid)
        store = data[node_type]
        store.num_nodes = len(records)
        store.uid = [node.uid for node in records]
        store.properties = [node.properties for node in records]
        store.origin = [node.origin for node in records]
        uid_to_index[node_type] = {
            node.uid: index for index, node in enumerate(records)
        }

    grouped_edges: dict[
        CanonicalEdgeType, list[tuple[_EdgeRecord, int, int]]
    ] = defaultdict(list)
    for edge in valid_edges:
        source_type = all_nodes[edge.source_uid].label
        target_type = all_nodes[edge.target_uid].label
        edge_type = (source_type, edge.relation, target_type)
        source_index = uid_to_index[source_type][edge.source_uid]
        target_index = uid_to_index[target_type][edge.target_uid]
        grouped_edges[edge_type].append((edge, source_index, target_index))

    edge_uid_by_type: dict[CanonicalEdgeType, tuple[str, ...]] = {}
    for edge_type, records in sorted(grouped_edges.items()):
        records.sort(key=lambda item: item[0].uid)
        edge_uids = tuple(edge.uid for edge, _, _ in records)
        indices = [
            (source_index, target_index)
            for _, source_index, target_index in records
        ]
        data[edge_type].edge_index = torch.tensor(
            [
                [source_index for source_index, _ in indices],
                [target_index for _, target_index in indices],
            ],
            dtype=torch.long,
        )
        data[edge_type].uid = list(edge_uids)
        data[edge_type].properties = [
            edge.properties for edge, _, _ in records
        ]
        edge_uid_by_type[edge_type] = edge_uids

    report = ValidationReport(tuple(issues))
    if strict and issues:
        raise _validation_error(issues)
    return LoadedRippleSnapshot(
        data=data,
        metadata=metadata,
        validation_report=report,
        uid_to_index=uid_to_index,
        edge_uid_by_type=edge_uid_by_type,
        special_node_uids=tuple(sorted(special_nodes)),
    )
