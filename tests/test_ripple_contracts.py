from __future__ import annotations

import json
from pathlib import Path

import pytest

from ripple_contracts import (
    CONTRACT_VERSION,
    ContractValidationError,
    validate_artifact_manifest,
    validate_metadata,
    validate_predictions,
)

COMMIT = "a" * 40
REPOSITORY = {
    "repository_id": "org/project",
    "repository_name": "org/project",
    "target_commit_hash": COMMIT,
}


def _metadata() -> dict[str, object]:
    return {
        **REPOSITORY,
        "pre_commit_snapshot_id": "snapshot-before-target",
        "dataset_version": "research-v1",
        "contract_version": CONTRACT_VERSION,
        "model_identifier": "sample-gnn@1.0",
        "model_name": "sample-gnn",
        "model_version": "1.0",
        "model_type": "GNN",
        "generated_at": "2026-12-30T12:00:00Z",
        "random_seed": 7,
        "configuration": {"layers": 2},
        "artifact_type": "predictions",
    }


def _prediction(uid: str, score: float, rank: int) -> dict[str, object]:
    return {
        "repository_id": REPOSITORY["repository_id"],
        "target_commit_hash": COMMIT,
        "candidate_function_uid": uid,
        "score": score,
        "rank": rank,
        "model_identifier": "sample-gnn@1.0",
        "dataset_version": "research-v1",
        "contract_version": CONTRACT_VERSION,
        "prediction_target": "indirectly_affected_function",
    }


def _json_manifest() -> dict[str, object]:
    return {
        "manifest_version": "1.0",
        "artifact_filename": "predictions.json",
        "artifact_type": "predictions",
        "file_format": "json",
        "contract_version": CONTRACT_VERSION,
        **REPOSITORY,
        "model_identifier": "sample-gnn@1.0",
        "dataset_version": "research-v1",
    }


def _validator(schema_name: str) -> object:
    jsonschema = pytest.importorskip("jsonschema")
    schema_path = (
        Path(__file__).parents[1] / "ripple_contracts" / "schemas" / schema_name
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def _safetensors_manifest() -> dict[str, object]:
    return {
        "manifest_version": "1.0",
        "artifact_filename": "embeddings.safetensors",
        "metadata_filename": "embeddings.metadata.json",
        "artifact_type": "embeddings",
        "file_format": "safetensors",
        "contract_version": CONTRACT_VERSION,
        **REPOSITORY,
        "model_identifier": "sample-gnn@1.0",
        "dataset_version": "research-v1",
        "tensor_metadata": [
            {
                "name": "function_embeddings",
                "shape": [2, 4],
                "dtype": "F32",
                "associated_identifiers": {
                    "kind": "function_uid",
                    "axis": 0,
                    "identifiers": ["org/project|function:a", "org/project|function:b"],
                },
            }
        ],
        "safetensors_metadata": {
            "repository_id": REPOSITORY["repository_id"],
            "target_commit_hash": COMMIT,
            "model_identifier": "sample-gnn@1.0",
            "dataset_version": "research-v1",
            "contract_version": CONTRACT_VERSION,
            "artifact_type": "embeddings",
        },
    }


def test_valid_metadata() -> None:
    validate_metadata(_metadata())


def test_metadata_rejects_missing_required_fields() -> None:
    metadata = _metadata()
    del metadata["pre_commit_snapshot_id"]

    with pytest.raises(ContractValidationError, match="pre_commit_snapshot_id"):
        validate_metadata(metadata)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("repository_name", "not a valid name", "repository_name"),
        ("target_commit_hash", "not-a-commit", "target_commit_hash"),
    ],
)
def test_metadata_rejects_invalid_identifiers(
    field: str, value: str, message: str
) -> None:
    metadata = _metadata()
    metadata[field] = value

    with pytest.raises(ContractValidationError, match=message):
        validate_metadata(metadata)


def test_metadata_rejects_unsupported_contract_version() -> None:
    metadata = _metadata()
    metadata["contract_version"] = "2.0"

    with pytest.raises(ContractValidationError, match="Unsupported.*2.0"):
        validate_metadata(metadata)


def test_valid_prediction_batch_and_stable_tie_breaking() -> None:
    predictions = [
        _prediction("org/project|function:z", 0.9, 1),
        _prediction("org/project|function:a", 0.5, 2),
        _prediction("org/project|function:b", 0.5, 3),
    ]

    validate_predictions(predictions, directly_modified_function_uids=set())


@pytest.mark.parametrize(
    "score",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        pytest.param(10**10000, id="too-large-integer"),
        True,
    ],
)
def test_prediction_rejects_non_finite_or_non_numeric_scores(score: object) -> None:
    prediction = _prediction("org/project|function:a", 0.3, 1)
    prediction["score"] = score

    with pytest.raises(ContractValidationError, match="score"):
        validate_predictions([prediction], directly_modified_function_uids=set())


def test_prediction_rejects_duplicate_candidate_functions() -> None:
    predictions = [
        _prediction("org/project|function:a", 0.8, 1),
        _prediction("org/project|function:a", 0.2, 2),
    ]

    with pytest.raises(ContractValidationError, match="duplicates candidate function UID"):
        validate_predictions(predictions, directly_modified_function_uids=set())


@pytest.mark.parametrize("rank", [0, -1, 1.5, True])
def test_prediction_rejects_invalid_ranks(rank: object) -> None:
    prediction = _prediction("org/project|function:a", 0.3, 1)
    prediction["rank"] = rank

    with pytest.raises(ContractValidationError, match="rank"):
        validate_predictions([prediction], directly_modified_function_uids=set())


def test_prediction_rejects_non_contiguous_or_misordered_ranks() -> None:
    with pytest.raises(ContractValidationError, match="contiguous"):
        validate_predictions(
            [_prediction("org/project|function:a", 0.8, 2)],
            directly_modified_function_uids=set(),
        )
    with pytest.raises(ContractValidationError, match="descending score order"):
        validate_predictions(
            [
                _prediction("org/project|function:a", 0.2, 1),
                _prediction("org/project|function:b", 0.8, 2),
            ],
            directly_modified_function_uids=set(),
        )


def test_prediction_rejects_directly_modified_candidates() -> None:
    prediction = _prediction("org/project|function:changed", 0.3, 1)

    with pytest.raises(ContractValidationError, match="directly modified function"):
        validate_predictions(
            [prediction],
            directly_modified_function_uids={"org/project|function:changed"},
        )


def test_prediction_can_enforce_repository_and_commit_consistency() -> None:
    prediction = _prediction("org/project|function:a", 0.3, 1)

    with pytest.raises(ContractValidationError, match="expected repository"):
        validate_predictions(
            [prediction],
            directly_modified_function_uids=set(),
            expected_repository_id="other/repo",
        )
    with pytest.raises(ContractValidationError, match="expected target commit"):
        validate_predictions(
            [prediction],
            directly_modified_function_uids=set(),
            expected_target_commit_hash="b" * 40,
        )


def test_prediction_requires_model_specific_fields_to_be_namespaced() -> None:
    prediction = _prediction("org/project|function:a", 0.3, 1)
    prediction["hidden_state_layer"] = 12

    with pytest.raises(ContractValidationError, match="model_metadata"):
        validate_predictions([prediction], directly_modified_function_uids=set())


def test_valid_json_artifact_manifest() -> None:
    manifest = {
        "manifest_version": "1.0",
        "artifact_filename": "predictions.json",
        "artifact_type": "predictions",
        "file_format": "json",
        "contract_version": CONTRACT_VERSION,
        **REPOSITORY,
        "model_identifier": "sample-gnn@1.0",
        "dataset_version": "research-v1",
    }

    validate_artifact_manifest(manifest)


def test_valid_safetensors_manifest_has_consistent_tensor_metadata() -> None:
    metadata = _metadata()
    metadata["artifact_type"] = "embeddings"
    validate_artifact_manifest(_safetensors_manifest(), metadata=metadata)


def test_safetensors_manifest_requires_header_metadata() -> None:
    manifest = _safetensors_manifest()
    del manifest["safetensors_metadata"]

    with pytest.raises(ContractValidationError, match="safetensors_metadata"):
        validate_artifact_manifest(manifest)


def test_manifest_rejects_unsupported_versions_and_mismatched_artifacts() -> None:
    manifest = _safetensors_manifest()
    manifest["contract_version"] = "2.0"
    with pytest.raises(ContractValidationError, match="Unsupported.*2.0"):
        validate_artifact_manifest(manifest)

    manifest = _safetensors_manifest()
    manifest["manifest_version"] = "2.0"
    with pytest.raises(ContractValidationError, match="Unsupported.*2.0"):
        validate_artifact_manifest(manifest)

    manifest = _safetensors_manifest()
    manifest["safetensors_metadata"]["target_commit_hash"] = "b" * 40
    with pytest.raises(ContractValidationError, match="must match manifest.target_commit_hash"):
        validate_artifact_manifest(manifest)


def test_manifest_rejects_inconsistent_tensor_identifier_axis() -> None:
    manifest = _safetensors_manifest()
    manifest["tensor_metadata"][0]["shape"] = [3, 4]

    with pytest.raises(ContractValidationError, match="axis 0 has length 3"):
        validate_artifact_manifest(manifest)


def test_manifest_can_enforce_repository_and_commit_consistency() -> None:
    manifest = _safetensors_manifest()

    with pytest.raises(ContractValidationError, match="expected repository"):
        validate_artifact_manifest(manifest, expected_repository_id="other/repo")
    with pytest.raises(ContractValidationError, match="expected target commit"):
        validate_artifact_manifest(
            manifest, expected_target_commit_hash="b" * 40
        )


def test_manifest_rejects_metadata_from_a_different_artifact() -> None:
    metadata = _metadata()

    with pytest.raises(ContractValidationError, match="associated metadata.artifact_type"):
        validate_artifact_manifest(_safetensors_manifest(), metadata=metadata)


def test_checked_in_schemas_are_valid_json() -> None:
    schema_dir = Path(__file__).parents[1] / "ripple_contracts" / "schemas"
    schema_files = (
        "metadata.schema.json",
        "prediction.schema.json",
        "artifact_manifest.schema.json",
    )
    for schema_file in schema_files:
        schema = json.loads((schema_dir / schema_file).read_text(encoding="utf-8"))
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"


_NON_CANONICAL_MODEL_IDENTIFIERS = [
    "sample-gnn",
    "@1.0",
    "sample-gnn@",
    "sample@gnn@1.0",
    "sample-gnn@1.0 extra",
    "sample-gnn @1.0",
]


@pytest.mark.parametrize("identifier", _NON_CANONICAL_MODEL_IDENTIFIERS)
def test_metadata_rejects_non_canonical_model_identifier(identifier: str) -> None:
    metadata = _metadata()
    metadata["model_identifier"] = identifier

    with pytest.raises(ContractValidationError, match="model_identifier"):
        validate_metadata(metadata)
    assert not _validator("metadata.schema.json").is_valid(metadata)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_name", "sample@gnn"),
        ("model_version", "1.0@rc1"),
        ("model_name", "sample gnn"),
    ],
)
def test_metadata_rejects_invalid_model_name_or_version(
    field: str, value: str
) -> None:
    metadata = _metadata()
    metadata[field] = value

    with pytest.raises(ContractValidationError, match=field):
        validate_metadata(metadata)
    assert not _validator("metadata.schema.json").is_valid(metadata)


def test_metadata_rejects_mismatched_model_identifier() -> None:
    metadata = _metadata()
    metadata["model_identifier"] = "sample-gnn@2.0"

    with pytest.raises(ContractValidationError, match="model_name@model_version"):
        validate_metadata(metadata)


@pytest.mark.parametrize("identifier", _NON_CANONICAL_MODEL_IDENTIFIERS)
def test_prediction_rejects_non_canonical_model_identifier(identifier: str) -> None:
    prediction = _prediction("org/project|function:a", 0.5, 1)
    prediction["model_identifier"] = identifier

    with pytest.raises(ContractValidationError, match="model_identifier"):
        validate_predictions([prediction], directly_modified_function_uids=set())
    assert not _validator("prediction.schema.json").is_valid(prediction)


@pytest.mark.parametrize("identifier", _NON_CANONICAL_MODEL_IDENTIFIERS)
def test_manifest_rejects_non_canonical_model_identifier(identifier: str) -> None:
    manifest = _safetensors_manifest()
    manifest["model_identifier"] = identifier

    with pytest.raises(ContractValidationError, match="model_identifier"):
        validate_artifact_manifest(manifest)
    assert not _validator("artifact_manifest.schema.json").is_valid(manifest)


def test_safetensors_metadata_requires_canonical_matching_model_identifier() -> None:
    manifest = _safetensors_manifest()
    manifest["safetensors_metadata"]["model_identifier"] = "sample-gnn"

    with pytest.raises(ContractValidationError, match="model_identifier"):
        validate_artifact_manifest(manifest)
    assert not _validator("artifact_manifest.schema.json").is_valid(manifest)

    manifest["safetensors_metadata"]["model_identifier"] = "other-gnn@1.0"
    with pytest.raises(
        ContractValidationError, match="must match manifest.model_identifier"
    ):
        validate_artifact_manifest(manifest)


def test_manifest_rejects_mismatched_metadata_model_identifier() -> None:
    metadata = _metadata()
    metadata["artifact_type"] = "embeddings"
    metadata["model_identifier"] = "other-gnn@1.0"
    metadata["model_name"] = "other-gnn"

    with pytest.raises(
        ContractValidationError, match="associated metadata.model_identifier"
    ):
        validate_artifact_manifest(_safetensors_manifest(), metadata=metadata)


_UNSAFE_FILENAMES = [
    "",
    ".",
    "..",
    "/abs.json",
    "\\abs.json",
    "../escape.json",
    "..\\escape.json",
    "dir/file.json",
    "dir\\file.json",
    "C:file.json",
    "C:\\file.json",
    "C:/file.json",
    "//server/share/file.json",
    "\\\\server\\share\\file.json",
]


@pytest.mark.parametrize("filename", _UNSAFE_FILENAMES)
def test_manifest_rejects_unsafe_artifact_filenames(filename: str) -> None:
    manifest = _safetensors_manifest()
    manifest["artifact_filename"] = filename

    with pytest.raises(ContractValidationError, match="artifact_filename"):
        validate_artifact_manifest(manifest)
    assert not _validator("artifact_manifest.schema.json").is_valid(manifest)


@pytest.mark.parametrize("filename", _UNSAFE_FILENAMES + ["metadata.txt"])
def test_manifest_rejects_unsafe_metadata_filenames(filename: str) -> None:
    manifest = _safetensors_manifest()
    manifest["metadata_filename"] = filename

    with pytest.raises(ContractValidationError, match="metadata_filename"):
        validate_artifact_manifest(manifest)
    assert not _validator("artifact_manifest.schema.json").is_valid(manifest)


def test_manifest_rejects_metadata_filename_equal_to_artifact_filename() -> None:
    manifest = _safetensors_manifest()
    manifest["artifact_filename"] = "embeddings.metadata.json"

    with pytest.raises(ContractValidationError, match="distinct"):
        validate_artifact_manifest(manifest)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("metadata_filename", "embeddings.metadata.json"),
        ("tensor_metadata", [{"name": "t", "shape": [1], "dtype": "F32"}]),
        ("safetensors_metadata", {"repository_id": REPOSITORY["repository_id"]}),
    ],
)
def test_json_manifest_rejects_safetensors_only_fields(
    field: str, value: object
) -> None:
    manifest = _json_manifest()
    manifest[field] = value

    with pytest.raises(ContractValidationError, match=field):
        validate_artifact_manifest(manifest)
    assert not _validator("artifact_manifest.schema.json").is_valid(manifest)


@pytest.mark.parametrize(
    "field",
    ["metadata_filename", "model_identifier", "tensor_metadata", "safetensors_metadata"],
)
def test_safetensors_manifest_requires_metadata_fields(field: str) -> None:
    manifest = _safetensors_manifest()
    del manifest[field]

    with pytest.raises(ContractValidationError, match=field):
        validate_artifact_manifest(manifest)
    assert not _validator("artifact_manifest.schema.json").is_valid(manifest)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("repository_id", "org/ repo"),
        ("target_commit_hash", "short"),
        ("model_identifier", "sample-gnn"),
        ("dataset_version", ""),
        ("contract_version", "2.0"),
        ("artifact_type", "unknown"),
    ],
)
def test_safetensors_metadata_fields_must_have_valid_formats(
    field: str, bad_value: str
) -> None:
    manifest = _safetensors_manifest()
    manifest["safetensors_metadata"][field] = bad_value

    with pytest.raises(ContractValidationError, match=field):
        validate_artifact_manifest(manifest)
    assert not _validator("artifact_manifest.schema.json").is_valid(manifest)


@pytest.mark.parametrize(
    ("field", "other_value"),
    [
        ("repository_id", "other/repo"),
        ("target_commit_hash", "b" * 40),
        ("model_identifier", "other-gnn@1.0"),
        ("dataset_version", "research-v2"),
    ],
)
def test_safetensors_metadata_fields_must_match_manifest(
    field: str, other_value: str
) -> None:
    manifest = _safetensors_manifest()
    manifest["safetensors_metadata"][field] = other_value

    with pytest.raises(ContractValidationError, match=f"must match manifest.{field}"):
        validate_artifact_manifest(manifest)


def test_manifest_rejects_duplicate_tensor_names() -> None:
    manifest = _safetensors_manifest()
    duplicate = dict(manifest["tensor_metadata"][0])
    duplicate["associated_identifiers"] = {
        "kind": "function_uid",
        "axis": 0,
        "identifiers": ["org/project|function:c", "org/project|function:d"],
    }
    manifest["tensor_metadata"].append(duplicate)

    with pytest.raises(ContractValidationError, match="duplicates tensor name"):
        validate_artifact_manifest(manifest)


def test_manifest_rejects_unsupported_tensor_dtype() -> None:
    manifest = _safetensors_manifest()
    manifest["tensor_metadata"][0]["dtype"] = "F128"

    with pytest.raises(ContractValidationError, match="supported Safetensors dtype"):
        validate_artifact_manifest(manifest)
    assert not _validator("artifact_manifest.schema.json").is_valid(manifest)


@pytest.mark.parametrize("shape", [[2, -4], [True, 4], [2, 4.5]])
def test_manifest_rejects_invalid_tensor_dimensions(shape: object) -> None:
    manifest = _safetensors_manifest()
    manifest["tensor_metadata"][0]["shape"] = shape

    with pytest.raises(ContractValidationError, match="shape"):
        validate_artifact_manifest(manifest)
    assert not _validator("artifact_manifest.schema.json").is_valid(manifest)


def test_manifest_requires_associated_identifiers_for_embeddings() -> None:
    manifest = _safetensors_manifest()
    del manifest["tensor_metadata"][0]["associated_identifiers"]

    with pytest.raises(ContractValidationError, match="associated_identifiers"):
        validate_artifact_manifest(manifest)
    assert not _validator("artifact_manifest.schema.json").is_valid(manifest)


@pytest.mark.parametrize("axis", [-1, 2, True])
def test_manifest_rejects_invalid_associated_identifier_axis(axis: object) -> None:
    manifest = _safetensors_manifest()
    manifest["tensor_metadata"][0]["associated_identifiers"]["axis"] = axis

    with pytest.raises(ContractValidationError, match="axis"):
        validate_artifact_manifest(manifest)


def test_manifest_rejects_too_few_associated_identifiers() -> None:
    manifest = _safetensors_manifest()
    manifest["tensor_metadata"][0]["shape"] = [1, 4]

    with pytest.raises(ContractValidationError, match="axis 0 has length 1"):
        validate_artifact_manifest(manifest)


@pytest.mark.parametrize(
    "identifiers",
    [
        ["org/project|function:a", "org/project|function:a b"],
        ["", "org/project|function:b"],
        ["org/project|function:a", "org/project|function:a"],
    ],
)
def test_manifest_rejects_invalid_or_duplicate_function_uids(
    identifiers: list[str],
) -> None:
    manifest = _safetensors_manifest()
    manifest["tensor_metadata"][0]["associated_identifiers"]["identifiers"] = identifiers

    with pytest.raises(ContractValidationError, match="identifiers"):
        validate_artifact_manifest(manifest)


def test_manifest_rejects_unknown_associated_identifier_kind() -> None:
    manifest = _safetensors_manifest()
    manifest["tensor_metadata"][0]["associated_identifiers"]["kind"] = "other"

    with pytest.raises(ContractValidationError, match="kind"):
        validate_artifact_manifest(manifest)
    assert not _validator("artifact_manifest.schema.json").is_valid(manifest)


def test_manifest_accepts_valid_token_id_identifiers() -> None:
    manifest = _safetensors_manifest()
    manifest["tensor_metadata"][0]["shape"] = [3, 4]
    manifest["tensor_metadata"][0]["associated_identifiers"] = {
        "kind": "token_id",
        "axis": 0,
        "identifiers": [0, "tok_a", 0],
    }

    validate_artifact_manifest(manifest)
    assert _validator("artifact_manifest.schema.json").is_valid(manifest)


@pytest.mark.parametrize(
    "identifiers",
    [[True, 1], [-1, 2], ["", "tok_a"], [" tok ", "tok_b"], [1.5, 2]],
)
def test_manifest_rejects_invalid_token_ids(identifiers: object) -> None:
    manifest = _safetensors_manifest()
    manifest["tensor_metadata"][0]["associated_identifiers"] = {
        "kind": "token_id",
        "axis": 0,
        "identifiers": identifiers,
    }

    with pytest.raises(ContractValidationError, match="identifiers"):
        validate_artifact_manifest(manifest)
    assert not _validator("artifact_manifest.schema.json").is_valid(manifest)


@pytest.mark.parametrize("scores", [[1000, 12.25, -2.5], [0.0, -1.0, -5.0]])
def test_prediction_accepts_unbounded_finite_ranking_scores(
    scores: list[float],
) -> None:
    uids = ["org/project|function:a", "org/project|function:b", "org/project|function:c"]
    predictions = [
        _prediction(uid, score, rank)
        for rank, (uid, score) in enumerate(zip(uids, scores), start=1)
    ]

    validate_predictions(predictions, directly_modified_function_uids=set())
    for prediction in predictions:
        assert _validator("prediction.schema.json").is_valid(prediction)


@pytest.mark.parametrize(
    ("field", "other_value"),
    [
        ("repository_id", "other/repo"),
        ("target_commit_hash", "b" * 40),
        ("model_identifier", "other-gnn@1.0"),
        ("dataset_version", "research-v2"),
    ],
)
def test_prediction_rejects_inconsistent_batch_fields(
    field: str, other_value: str
) -> None:
    predictions = [
        _prediction("org/project|function:a", 0.9, 1),
        _prediction("org/project|function:b", 0.5, 2),
    ]
    predictions[1][field] = other_value

    with pytest.raises(ContractValidationError, match=f"must match predictions\\[0\\]\\.{field}"):
        validate_predictions(predictions, directly_modified_function_uids=set())


def test_prediction_rejects_invalid_prediction_target() -> None:
    prediction = _prediction("org/project|function:a", 0.3, 1)
    prediction["prediction_target"] = "directly_modified_function"

    with pytest.raises(ContractValidationError, match="prediction_target"):
        validate_predictions([prediction], directly_modified_function_uids=set())
    assert not _validator("prediction.schema.json").is_valid(prediction)


def test_valid_examples_satisfy_checked_in_schemas() -> None:
    assert _validator("metadata.schema.json").is_valid(_metadata())
    assert _validator("prediction.schema.json").is_valid(
        _prediction("org/project|function:a", 0.9, 1)
    )
    assert _validator("artifact_manifest.schema.json").is_valid(_json_manifest())
    assert _validator("artifact_manifest.schema.json").is_valid(_safetensors_manifest())
