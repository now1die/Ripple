"""Reusable validation for Ripple's versioned model-artifact contracts."""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from typing import TypeAlias

from ripple_contracts.versioning import (
    SUPPORTED_CONTRACT_VERSIONS,
    SUPPORTED_MANIFEST_VERSIONS,
    require_supported_version,
)

JsonObject: TypeAlias = Mapping[str, object]

_REPOSITORY_NAME = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*$")
_COMMIT_HASH = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_RFC3339 = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"
    r"(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$"
)
_FILENAME = re.compile(r"^[^/\\:]+$")
_MODEL_IDENTIFIER = re.compile(r"^[^\s@]+@[^\s@]+$")
_MODEL_PART = re.compile(r"^[^\s@]+$")
_SAFE_TENSOR_DTYPES = frozenset(
    {
        "BOOL",
        "U8",
        "I8",
        "F8_E5M2",
        "F8_E4M3",
        "I16",
        "U16",
        "F16",
        "BF16",
        "I32",
        "U32",
        "F32",
        "F64",
        "I64",
        "U64",
    }
)
_ARTIFACT_TYPES = frozenset(
    {"metadata", "predictions", "embeddings", "graph", "dataset", "model_checkpoint"}
)
_FILE_FORMATS = frozenset({"json", "safetensors"})
_MODEL_TYPES = frozenset({"GNN", "Qwen"})
_PREDICTION_TARGET = "indirectly_affected_function"
_MANIFEST_REQUIRED_SAFETENSORS_METADATA = (
    "repository_id",
    "target_commit_hash",
    "model_identifier",
    "dataset_version",
    "contract_version",
    "artifact_type",
)


class ContractValidationError(ValueError):
    """Raised when an artifact does not satisfy a Ripple shared contract."""


def _fail(field_name: str, reason: str) -> None:
    raise ContractValidationError(f"Field '{field_name}' {reason}")


def _object(value: object, field_name: str) -> JsonObject:
    if not isinstance(value, Mapping):
        _fail(field_name, "must be a JSON object.")
    if any(not isinstance(key, str) for key in value):
        _fail(field_name, "must have string keys.")
    return value


def _required(
    value: JsonObject, fields: Sequence[str], object_name: str
) -> None:
    missing = [field for field in fields if field not in value]
    if missing:
        _fail(object_name, f"is missing required field(s): {', '.join(missing)}.")


def _reject_extra_fields(
    value: JsonObject, allowed: Collection[str], object_name: str
) -> None:
    extra = sorted(set(value) - set(allowed))
    if extra:
        guidance = (
            " Put model-specific fields in model_metadata."
            if object_name.startswith("predictions[")
            else ""
        )
        _fail(
            object_name,
            f"contains unsupported field(s): {', '.join(extra)}.{guidance}",
        )


def _string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        _fail(field_name, "must be a non-empty string with no surrounding whitespace.")
    if any(ord(character) < 32 for character in value):
        _fail(field_name, "must not contain control characters.")
    return value


def _check_commit_hash(value: object, field_name: str) -> str:
    commit_hash = _string(value, field_name)
    if not _COMMIT_HASH.fullmatch(commit_hash):
        _fail(field_name, "must be a 40- or 64-character hexadecimal commit hash.")
    return commit_hash


def _check_rfc3339(value: object, field_name: str) -> None:
    timestamp = _string(value, field_name)
    if not _RFC3339.fullmatch(timestamp):
        _fail(field_name, "must be an RFC 3339 date-time with an explicit timezone.")
    try:
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as error:
        raise ContractValidationError(
            f"Field '{field_name}' must be a valid RFC 3339 date-time: {error}."
        ) from error


def _check_contract_version(value: object, field_name: str) -> str:
    try:
        return require_supported_version(
            value,
            field_name=field_name,
            supported=SUPPORTED_CONTRACT_VERSIONS,
        )
    except ValueError as error:
        raise ContractValidationError(str(error)) from error


def _check_artifact_type(value: object, field_name: str) -> str:
    if not isinstance(value, str) or value not in _ARTIFACT_TYPES:
        _fail(
            field_name,
            f"must be one of {', '.join(sorted(_ARTIFACT_TYPES))}.",
        )
    return value


def _check_model_part(value: object, field_name: str) -> str:
    part = _string(value, field_name)
    if not _MODEL_PART.fullmatch(part):
        _fail(field_name, "must not contain whitespace or '@'.")
    return part


def _check_model_identifier(value: object, field_name: str) -> str:
    identifier = _string(value, field_name)
    if not _MODEL_IDENTIFIER.fullmatch(identifier):
        _fail(
            field_name,
            "must use the canonical 'model_name@model_version' format with "
            "non-empty parts, no whitespace, and exactly one '@'.",
        )
    return identifier


def _check_sibling_filename(
    value: object, field_name: str, *, suffix: str | None = None
) -> str:
    filename = _string(value, field_name)
    if not _FILENAME.fullmatch(filename) or filename in {".", ".."}:
        _fail(
            field_name,
            "must be a sibling filename without path separators, directory "
            "traversal, absolute paths, or Windows drive syntax.",
        )
    if suffix is not None and not filename.endswith(suffix):
        _fail(field_name, f"must end with '{suffix}'.")
    return filename


def _check_repository_identifier(value: object, field_name: str) -> str:
    identifier = _string(value, field_name)
    if any(character.isspace() for character in identifier):
        _fail(field_name, "must not contain whitespace.")
    return identifier


def _check_function_uid(value: object, field_name: str) -> str:
    uid = _string(value, field_name)
    if any(character.isspace() for character in uid):
        _fail(field_name, "must not contain whitespace.")
    return uid


def _score_value(value: object, field_name: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(field_name, "must be a finite JSON number.")
    try:
        finite_score = math.isfinite(value)
    except OverflowError:
        finite_score = False
    if not finite_score:
        _fail(field_name, "must be finite (NaN and infinity are not valid).")
    return value


def _check_repository(value: object, field_prefix: str) -> tuple[str, str]:
    repository_id = _check_repository_identifier(
        value.get("repository_id"), f"{field_prefix}.repository_id"
    )
    repository_name = _string(
        value.get("repository_name"), f"{field_prefix}.repository_name"
    )
    if not _REPOSITORY_NAME.fullmatch(repository_name):
        _fail(
            f"{field_prefix}.repository_name",
            "must contain only letters, digits, '.', '_', '-', and '/' separators.",
        )
    _check_commit_hash(
        value.get("target_commit_hash"), f"{field_prefix}.target_commit_hash"
    )
    return repository_id, repository_name


def validate_metadata(metadata: JsonObject) -> None:
    """Validate shared repository, model, dataset, and artifact metadata.

    Raises :class:`ContractValidationError` with the invalid field and reason.
    """
    data = _object(metadata, "metadata")
    _reject_extra_fields(
        data,
        {
            "repository_id",
            "repository_name",
            "target_commit_hash",
            "pre_commit_snapshot_id",
            "dataset_version",
            "contract_version",
            "model_identifier",
            "model_name",
            "model_version",
            "model_type",
            "generated_at",
            "random_seed",
            "configuration",
            "artifact_type",
        },
        "metadata",
    )
    _required(
        data,
        (
            "repository_id",
            "repository_name",
            "target_commit_hash",
            "pre_commit_snapshot_id",
            "dataset_version",
            "contract_version",
            "model_identifier",
            "model_name",
            "model_version",
            "model_type",
            "generated_at",
            "configuration",
            "artifact_type",
        ),
        "metadata",
    )
    _check_repository(data, "metadata")
    _string(data["pre_commit_snapshot_id"], "metadata.pre_commit_snapshot_id")
    _string(data["dataset_version"], "metadata.dataset_version")
    _check_contract_version(data["contract_version"], "metadata.contract_version")

    model_name = _check_model_part(data["model_name"], "metadata.model_name")
    model_version = _check_model_part(data["model_version"], "metadata.model_version")
    model_identifier = _check_model_identifier(
        data["model_identifier"], "metadata.model_identifier"
    )
    if model_identifier != f"{model_name}@{model_version}":
        _fail(
            "metadata.model_identifier",
            "must equal 'model_name@model_version'.",
        )

    if not isinstance(data["model_type"], str) or data["model_type"] not in _MODEL_TYPES:
        _fail("metadata.model_type", "must be either 'GNN' or 'Qwen'.")
    _check_rfc3339(data["generated_at"], "metadata.generated_at")
    _object(data["configuration"], "metadata.configuration")

    if "random_seed" in data:
        seed = data["random_seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            _fail("metadata.random_seed", "must be a non-negative integer.")
    _check_artifact_type(data["artifact_type"], "metadata.artifact_type")


def _check_prediction(record: object, index: int) -> JsonObject:
    path = f"predictions[{index}]"
    data = _object(record, path)
    _reject_extra_fields(
        data,
        {
            "repository_id",
            "target_commit_hash",
            "candidate_function_uid",
            "score",
            "rank",
            "model_identifier",
            "dataset_version",
            "contract_version",
            "prediction_target",
            "model_metadata",
        },
        path,
    )
    _required(
        data,
        (
            "repository_id",
            "target_commit_hash",
            "candidate_function_uid",
            "score",
            "rank",
            "model_identifier",
            "dataset_version",
            "contract_version",
            "prediction_target",
        ),
        path,
    )
    _check_repository_identifier(data["repository_id"], f"{path}.repository_id")
    _check_commit_hash(data["target_commit_hash"], f"{path}.target_commit_hash")
    _check_function_uid(
        data["candidate_function_uid"], f"{path}.candidate_function_uid"
    )

    _score_value(data["score"], f"{path}.score")

    rank = data["rank"]
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        _fail(f"{path}.rank", "must be a positive integer.")

    _check_model_identifier(data["model_identifier"], f"{path}.model_identifier")
    _string(data["dataset_version"], f"{path}.dataset_version")
    _check_contract_version(data["contract_version"], f"{path}.contract_version")
    if data["prediction_target"] != _PREDICTION_TARGET:
        _fail(
            f"{path}.prediction_target",
            f"must be '{_PREDICTION_TARGET}'.",
        )
    if "model_metadata" in data:
        _object(data["model_metadata"], f"{path}.model_metadata")
    return data


def validate_predictions(
    predictions: Sequence[JsonObject],
    *,
    directly_modified_function_uids: Collection[str],
    expected_repository_id: str | None = None,
    expected_target_commit_hash: str | None = None,
) -> None:
    """Validate a ranked prediction list and exclude directly modified functions.

    Ranks must be unique and contiguous from 1. Higher scores rank first;
    exact score ties are ordered by ascending candidate function UID. A candidate
    may appear only once in a batch. Callers must provide the directly modified
    function UIDs for the target commit, even when that set is empty. Optional
    expected repository and commit identifiers bind the batch to a metadata
    artifact or repository context.
    """
    if isinstance(predictions, (str, bytes)) or not isinstance(predictions, Sequence):
        _fail("predictions", "must be an array of prediction objects.")
    if isinstance(directly_modified_function_uids, (str, bytes)) or not isinstance(
        directly_modified_function_uids, Collection
    ):
        _fail(
            "directly_modified_function_uids",
            "must be a collection of function UIDs.",
        )

    direct_uids = set()
    for index, uid in enumerate(directly_modified_function_uids):
        valid_uid = _check_function_uid(
            uid, f"directly_modified_function_uids[{index}]"
        )
        direct_uids.add(valid_uid)

    if expected_repository_id is not None:
        _check_repository_identifier(
            expected_repository_id, "expected_repository_id"
        )
    if expected_target_commit_hash is not None:
        _check_commit_hash(
            expected_target_commit_hash, "expected_target_commit_hash"
        )
    records = [_check_prediction(record, index) for index, record in enumerate(predictions)]
    if not records:
        return

    batch_fields = (
        "repository_id",
        "target_commit_hash",
        "model_identifier",
        "dataset_version",
        "contract_version",
        "prediction_target",
    )
    first = records[0]
    if (
        expected_repository_id is not None
        and first["repository_id"] != expected_repository_id
    ):
        _fail(
            "predictions[0].repository_id",
            f"does not match expected repository {expected_repository_id!r}.",
        )
    if (
        expected_target_commit_hash is not None
        and first["target_commit_hash"] != expected_target_commit_hash
    ):
        _fail(
            "predictions[0].target_commit_hash",
            "does not match the expected target commit hash.",
        )
    for index, record in enumerate(records[1:], start=1):
        for field_name in batch_fields:
            if record[field_name] != first[field_name]:
                _fail(
                    f"predictions[{index}].{field_name}",
                    f"must match predictions[0].{field_name} for this batch.",
                )

    seen_uids: set[str] = set()
    seen_ranks: set[int] = set()
    for index, record in enumerate(records):
        uid = str(record["candidate_function_uid"])
        if uid in seen_uids:
            _fail(
                f"predictions[{index}].candidate_function_uid",
                f"duplicates candidate function UID {uid!r}.",
            )
        seen_uids.add(uid)
        if uid in direct_uids:
            _fail(
                f"predictions[{index}].candidate_function_uid",
                f"identifies directly modified function {uid!r}; direct changes "
                "cannot be indirect-impact candidates.",
            )
        seen_ranks.add(int(record["rank"]))

    expected_ranks = set(range(1, len(records) + 1))
    if seen_ranks != expected_ranks:
        _fail(
            "predictions.rank",
            "positions must be unique and contiguous integers from 1 through "
            f"{len(records)}.",
        )

    ranked = sorted(records, key=lambda record: int(record["rank"]))
    expected_order = sorted(
        records,
        key=lambda record: (
            -_score_value(record["score"], "predictions.score"),
            str(record["candidate_function_uid"]),
        ),
    )
    for index, (actual, expected) in enumerate(zip(ranked, expected_order), start=1):
        if actual["candidate_function_uid"] != expected["candidate_function_uid"]:
            _fail(
                f"predictions.rank[{index}]",
                "does not follow descending score order and ascending candidate "
                "function UID for ties.",
            )


def _check_tensor_metadata(
    tensor_metadata: object, *, artifact_type: str
) -> None:
    if not isinstance(tensor_metadata, Sequence) or isinstance(
        tensor_metadata, (str, bytes)
    ):
        _fail("tensor_metadata", "must be an array.")

    names: set[str] = set()
    for tensor_index, item in enumerate(tensor_metadata):
        path = f"tensor_metadata[{tensor_index}]"
        tensor = _object(item, path)
        _reject_extra_fields(
            tensor,
            {"name", "shape", "dtype", "associated_identifiers"},
            path,
        )
        _required(tensor, ("name", "shape", "dtype"), path)
        name = _string(tensor["name"], f"{path}.name")
        if name in names:
            _fail(f"{path}.name", f"duplicates tensor name {name!r}.")
        names.add(name)

        shape = tensor["shape"]
        if not isinstance(shape, Sequence) or isinstance(shape, (str, bytes)):
            _fail(f"{path}.shape", "must be an array of non-negative integers.")
        for dimension_index, dimension in enumerate(shape):
            if (
                isinstance(dimension, bool)
                or not isinstance(dimension, int)
                or dimension < 0
            ):
                _fail(
                    f"{path}.shape[{dimension_index}]",
                    "must be a non-negative integer.",
                )
        dtype = tensor["dtype"]
        if not isinstance(dtype, str) or dtype not in _SAFE_TENSOR_DTYPES:
            _fail(
                f"{path}.dtype",
                f"must be a supported Safetensors dtype: "
                f"{', '.join(sorted(_SAFE_TENSOR_DTYPES))}.",
            )

        if "associated_identifiers" not in tensor:
            if artifact_type == "embeddings":
                _fail(
                    f"{path}.associated_identifiers",
                    "is required for embedding tensors.",
                )
            continue

        association = _object(
            tensor["associated_identifiers"], f"{path}.associated_identifiers"
        )
        _reject_extra_fields(
            association,
            {"kind", "axis", "identifiers"},
            f"{path}.associated_identifiers",
        )
        _required(
            association,
            ("kind", "axis", "identifiers"),
            f"{path}.associated_identifiers",
        )
        kind = association["kind"]
        if not isinstance(kind, str) or kind not in {"function_uid", "token_id"}:
            _fail(
                f"{path}.associated_identifiers.kind",
                "must be 'function_uid' or 'token_id'.",
            )
        axis = association["axis"]
        if isinstance(axis, bool) or not isinstance(axis, int) or axis < 0:
            _fail(
                f"{path}.associated_identifiers.axis",
                "must be a non-negative integer.",
            )
        if axis >= len(shape):
            _fail(
                f"{path}.associated_identifiers.axis",
                f"must be within tensor rank {len(shape)}.",
            )

        identifiers = association["identifiers"]
        if not isinstance(identifiers, Sequence) or isinstance(
            identifiers, (str, bytes)
        ):
            _fail(
                f"{path}.associated_identifiers.identifiers",
                "must be an array.",
            )
        if len(identifiers) != shape[axis]:
            _fail(
                f"{path}.associated_identifiers.identifiers",
                f"contains {len(identifiers)} identifier(s), but tensor axis "
                f"{axis} has length {shape[axis]}.",
            )
        if kind == "function_uid":
            function_uids = [
                _check_function_uid(
                    value,
                    f"{path}.associated_identifiers.identifiers[{identifier_index}]",
                )
                for identifier_index, value in enumerate(identifiers)
            ]
            if len(function_uids) != len(set(function_uids)):
                _fail(
                    f"{path}.associated_identifiers.identifiers",
                    "must not contain duplicate function UIDs.",
                )
        else:
            for identifier_index, value in enumerate(identifiers):
                identifier_path = (
                    f"{path}.associated_identifiers.identifiers[{identifier_index}]"
                )
                if isinstance(value, bool) or not isinstance(value, (int, str)):
                    _fail(
                        identifier_path,
                        "must be a non-negative integer or non-empty string.",
                    )
                if isinstance(value, int) and value < 0:
                    _fail(identifier_path, "must be a non-negative integer.")
                if isinstance(value, str):
                    _string(value, identifier_path)


def validate_artifact_manifest(
    manifest: JsonObject,
    *,
    metadata: JsonObject | None = None,
    expected_repository_id: str | None = None,
    expected_target_commit_hash: str | None = None,
) -> None:
    """Validate a manifest and its repository, model, and tensor metadata.

    Safetensors manifests must include a sibling JSON metadata filename, tensor
    descriptions, and string-valued Safetensors header metadata consistent with
    the manifest's common identifiers. If ``metadata`` is supplied, its shared
    repository, commit, dataset, contract, artifact, and applicable model fields
    must agree with the manifest. Optional expected identifiers bind the
    manifest to an external repository/commit context.
    """
    data = _object(manifest, "manifest")
    _reject_extra_fields(
        data,
        {
            "manifest_version",
            "artifact_filename",
            "metadata_filename",
            "artifact_type",
            "file_format",
            "contract_version",
            "repository_id",
            "repository_name",
            "target_commit_hash",
            "model_identifier",
            "dataset_version",
            "checksum_sha256",
            "tensor_metadata",
            "safetensors_metadata",
        },
        "manifest",
    )
    _required(
        data,
        (
            "manifest_version",
            "artifact_filename",
            "artifact_type",
            "file_format",
            "contract_version",
            "repository_id",
            "repository_name",
            "target_commit_hash",
            "dataset_version",
        ),
        "manifest",
    )

    try:
        require_supported_version(
            data["manifest_version"],
            field_name="manifest.manifest_version",
            supported=SUPPORTED_MANIFEST_VERSIONS,
        )
    except ValueError as error:
        raise ContractValidationError(str(error)) from error
    _check_contract_version(data["contract_version"], "manifest.contract_version")
    _check_repository(data, "manifest")
    _string(data["dataset_version"], "manifest.dataset_version")

    filename = _check_sibling_filename(
        data["artifact_filename"], "manifest.artifact_filename"
    )
    artifact_type = _check_artifact_type(data["artifact_type"], "manifest.artifact_type")
    file_format = data["file_format"]
    if not isinstance(file_format, str) or file_format not in _FILE_FORMATS:
        _fail("manifest.file_format", "must be either 'json' or 'safetensors'.")

    if "model_identifier" in data:
        _check_model_identifier(data["model_identifier"], "manifest.model_identifier")
    if artifact_type in {"predictions", "embeddings", "model_checkpoint"}:
        if "model_identifier" not in data:
            _fail(
                "manifest.model_identifier",
                f"is required for artifact_type '{artifact_type}'.",
            )
    if "checksum_sha256" in data:
        checksum = _string(data["checksum_sha256"], "manifest.checksum_sha256")
        if not _SHA256.fullmatch(checksum):
            _fail(
                "manifest.checksum_sha256",
                "must be a 64-character hexadecimal SHA-256.",
            )

    if file_format == "safetensors":
        _required(
            data,
            (
                "metadata_filename",
                "model_identifier",
                "tensor_metadata",
                "safetensors_metadata",
            ),
            "manifest",
        )
        metadata_filename = _check_sibling_filename(
            data["metadata_filename"],
            "manifest.metadata_filename",
            suffix=".json",
        )
        if metadata_filename == filename:
            _fail(
                "manifest.metadata_filename",
                "must identify a JSON sidecar distinct from the Safetensors file.",
            )
        tensor_metadata = data["tensor_metadata"]
        if not isinstance(tensor_metadata, Sequence) or not tensor_metadata:
            _fail("manifest.tensor_metadata", "must contain at least one tensor.")
        _check_tensor_metadata(tensor_metadata, artifact_type=artifact_type)

        safetensors_metadata = _object(
            data["safetensors_metadata"], "manifest.safetensors_metadata"
        )
        _required(
            safetensors_metadata,
            _MANIFEST_REQUIRED_SAFETENSORS_METADATA,
            "manifest.safetensors_metadata",
        )
        for key, value in safetensors_metadata.items():
            _string(value, f"manifest.safetensors_metadata.{key}")
        _check_repository_identifier(
            safetensors_metadata["repository_id"],
            "manifest.safetensors_metadata.repository_id",
        )
        _check_commit_hash(
            safetensors_metadata["target_commit_hash"],
            "manifest.safetensors_metadata.target_commit_hash",
        )
        _check_model_identifier(
            safetensors_metadata["model_identifier"],
            "manifest.safetensors_metadata.model_identifier",
        )
        _string(
            safetensors_metadata["dataset_version"],
            "manifest.safetensors_metadata.dataset_version",
        )
        _check_contract_version(
            safetensors_metadata["contract_version"],
            "manifest.safetensors_metadata.contract_version",
        )
        _check_artifact_type(
            safetensors_metadata["artifact_type"],
            "manifest.safetensors_metadata.artifact_type",
        )
        for key in _MANIFEST_REQUIRED_SAFETENSORS_METADATA:
            if safetensors_metadata[key] != str(data[key]):
                _fail(
                    f"manifest.safetensors_metadata.{key}",
                    f"must match manifest.{key}.",
                )
    elif "metadata_filename" in data:
        _fail(
            "manifest.metadata_filename",
            "is only valid for Safetensors artifacts.",
        )
    elif "safetensors_metadata" in data or "tensor_metadata" in data:
        _fail(
            "manifest.tensor_metadata",
            "and safetensors_metadata are only valid for Safetensors artifacts.",
        )

    if expected_repository_id is not None:
        _check_repository_identifier(expected_repository_id, "expected_repository_id")
        if data["repository_id"] != expected_repository_id:
            _fail(
                "manifest.repository_id",
                f"does not match expected repository {expected_repository_id!r}.",
            )
    if expected_target_commit_hash is not None:
        _check_commit_hash(
            expected_target_commit_hash, "expected_target_commit_hash"
        )
        if data["target_commit_hash"] != expected_target_commit_hash:
            _fail(
                "manifest.target_commit_hash",
                "does not match the expected target commit hash.",
            )
    if metadata is not None:
        validate_metadata(metadata)
        matching_fields = (
            "repository_id",
            "repository_name",
            "target_commit_hash",
            "dataset_version",
            "contract_version",
            "artifact_type",
        )
        for field_name in matching_fields:
            if metadata[field_name] != data[field_name]:
                _fail(
                    f"manifest.{field_name}",
                    f"does not match the associated metadata.{field_name}.",
                )
        if "model_identifier" in data and metadata["model_identifier"] != data[
            "model_identifier"
        ]:
            _fail(
                "manifest.model_identifier",
                "does not match the associated metadata.model_identifier.",
            )
