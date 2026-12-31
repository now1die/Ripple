# Ripple Phase 2 shared data contracts

These contracts let the GNN and Qwen pipelines exchange artifacts without
requiring either model pipeline to adopt the other's internal representation.
Both pipelines use the same repository and commit identifiers, dataset and
contract versions, function UIDs, and ranked-prediction fields.

The prediction target is **indirectly affected functions**. A prediction score
is a ranking signal, not a generated label and not necessarily a probability.
Directly modified functions are not indirect-impact candidates. Structural graph
relationships may be model input features, but are not automatically positive
labels. Unknown labels must remain distinct from negative labels; this contract
does not generate or encode training labels.

Everywhere a model is named, `model_identifier` must use the canonical form
`model_name@model_version` (exactly one `@`, non-empty parts, no whitespace).
In shared metadata, `model_name` and `model_version` must also avoid `@` and
whitespace, and `model_identifier` must equal their combination.

## Files and public API

| File | Purpose |
|---|---|
| `ripple_contracts/schemas/metadata.schema.json` | JSON Schema for shared artifact metadata |
| `ripple_contracts/schemas/prediction.schema.json` | JSON Schema for one common prediction |
| `ripple_contracts/schemas/artifact_manifest.schema.json` | JSON Schema for artifact manifests and tensor descriptions |
| `ripple_contracts/versioning.py` | Supported metadata/prediction contract and manifest versions |
| `ripple_contracts/validation.py` | Standard-library validators and semantic checks |

The current shared contract version is `1.0`. The manifest has its own
`manifest_version`, also currently `1.0`. The validators reject unknown
versions; they do not reinterpret, upgrade, or silently accept artifacts from
another version.

## Shared metadata

`metadata.schema.json` describes the common metadata generated with an artifact.
Required fields:

| Field | Meaning |
|---|---|
| `repository_id` | Stable repository identifier from the repository catalog. |
| `repository_name` | Human-readable repository name; path-like names use `/`. |
| `target_commit_hash` | Full 40- or 64-hex Git object ID being evaluated. |
| `pre_commit_snapshot_id` | Identifier for the repository state immediately before the target commit. |
| `dataset_version` | Version of the dataset used to produce the artifact. |
| `contract_version` | Shared prediction/metadata contract version. |
| `model_identifier` | Canonical `model_name@model_version` identifier; must equal `model_name` + `@` + `model_version`. |
| `model_name`, `model_version` | Model name and version, kept explicit for discovery; no whitespace or `@`. |
| `model_type` | Exactly `GNN` or `Qwen`. |
| `generated_at` | RFC 3339 date-time with a timezone. |
| `configuration` | JSON object with generation configuration. Do not include secrets. |
| `artifact_type` | One of `metadata`, `predictions`, `embeddings`, `graph`, `dataset`, or `model_checkpoint`. |
| `random_seed` | Optional non-negative integer; omit it when no seed applies. |

Repository identifiers and commit hashes must come from the repository and
target commit under study. The contract does not synthesize them. For example,
a metadata object has this shape:

```json
{
  "repository_id": "now1die/Ripple",
  "repository_name": "Ripple",
  "target_commit_hash": "2885ec0e6549962e4b76bceda78d6040a3994b01",
  "pre_commit_snapshot_id": "snapshot-id-from-the-dataset-manifest",
  "dataset_version": "research-v1",
  "contract_version": "1.0",
  "model_identifier": "illustrative-gnn@1.0",
  "model_name": "illustrative-gnn",
  "model_version": "1.0",
  "model_type": "GNN",
  "generated_at": "2026-12-30T12:00:00Z",
  "random_seed": 17,
  "configuration": {
    "purpose": "illustrative example"
  },
  "artifact_type": "embeddings"
}
```

**Illustrative only:** the repository and target commit above are identifiers
observed in the local project checkout; the model, dataset version, timestamp,
configuration, and snapshot ID are example values and do not describe a
generated experiment. Replace example metadata with values supplied by the
actual run and dataset manifest.

## Common ranked predictions

`prediction.schema.json` defines one prediction record. Required fields are
`repository_id`, `target_commit_hash`, `candidate_function_uid`, `score`,
`rank`, `model_identifier`, `dataset_version`, `contract_version`, and
`prediction_target`. The latter is fixed to
`indirectly_affected_function`. Model-specific fields belong under the optional
`model_metadata` object; they must not be added to the common field namespace.

Scores are **ranking scores**, not probabilities: they may be raw logits or
other unbounded finite numbers (negative or greater than 1). They must be finite
JSON numbers (no `NaN`, infinity, booleans, or strings), and no `[0, 1]` limit
is imposed. In each prediction batch:

1. A function UID may appear only once.
2. Ranks are unique, positive, and contiguous starting at 1.
3. Higher scores rank first. Exact score ties are broken by ascending
   `candidate_function_uid`, giving stable rankings across models.
4. Batch records must share repository, target commit, model, dataset, and
   contract identifiers.
5. Directly modified function UIDs are excluded. The Python validator requires
   the caller to supply the modified UID collection so it cannot silently skip
   this check. Candidate UIDs are non-empty strings without whitespace or
   control characters; they are not inferred from graph structure.

Example record (the function UID and all model/dataset values here are
illustrative):

```json
{
  "repository_id": "now1die/Ripple",
  "target_commit_hash": "2885ec0e6549962e4b76bceda78d6040a3994b01",
  "candidate_function_uid": "Ripple|function:ingestion.pipeline.analyze_repository",
  "score": 0.87,
  "rank": 1,
  "model_identifier": "illustrative-gnn@1.0",
  "dataset_version": "research-v1",
  "contract_version": "1.0",
  "prediction_target": "indirectly_affected_function",
  "model_metadata": {
    "scoring_method": "illustrative"
  }
}
```

## Artifact manifest and Safetensors

`artifact_manifest.schema.json` describes one generated file. Every manifest
identifies its filename and format, artifact and contract versions, repository,
target commit, and dataset version. `model_identifier` is canonical
(`model_name@model_version`) and is required for predictions, embeddings, and
model checkpoints. `checksum_sha256` is optional (64 hex characters). Use
`expected_repository_id` and `expected_target_commit_hash` when validating
multiple artifacts together to enforce their shared repository/commit identity.

Filename safety is platform-independent: `artifact_filename` and
`metadata_filename` must be plain sibling names without empty values, `.`, `..`,
`/`, `\`, `:` (Windows drive syntax), control characters, or surrounding
whitespace. This rules out absolute paths, UNC paths, and directory traversal
on both POSIX and Windows.

JSON manifests must not carry Safetensors-only fields (`metadata_filename`,
`tensor_metadata`, `safetensors_metadata`). Safetensors manifests must include
all of them, plus a canonical `model_identifier`.

For a Safetensors artifact:

- `artifact_filename` names the `.safetensors` file; `metadata_filename` names
  a distinct sibling JSON sidecar ending in `.json`. When `metadata` is passed
  to `validate_artifact_manifest`, the sidecar must satisfy the metadata schema
  and agree with the manifest on repository, commit, dataset, contract, artifact
  type, and (when present) model identifier.
- `tensor_metadata` is a non-empty array. Each tensor has a unique `name`, a
  `shape` of non-negative integers, and a supported Safetensors `dtype` from
  the checked-in schema's enum (`BOOL`, `U8`, `I8`, `F8_E5M2`, `F8_E4M3`,
  `I16`, `U16`, `F16`, `BF16`, `I32`, `U32`, `F32`, `F64`, `I64`, `U64`).
- Embedding tensors must include `associated_identifiers`. Set `kind` to
  `function_uid` or `token_id`, provide a valid `axis` (non-negative integer
  smaller than the tensor rank), and provide exactly one identifier per entry
  on that axis (`len(identifiers) == shape[axis]`). Function UIDs must be valid
  non-empty strings without whitespace or control characters and unique within
  the tensor; token IDs may repeat and must be either non-empty strings (no
  surrounding whitespace or control characters) or non-negative integers
  (booleans are not integers here).
- `safetensors_metadata` holds flat, string-to-string Safetensors header
  metadata. Six fields are required and must have valid formats and match their
  corresponding manifest values exactly: `repository_id`,
  `target_commit_hash` (40 or 64 hex), `model_identifier`
  (`model_name@model_version`), `dataset_version`, `contract_version` (`1.0`),
  and `artifact_type`. Extra header entries are allowed as strings. This
  convention lets a consumer read the header without opening the binary file.
- Tensor shapes are artifact-specific. In particular, the shared contract does
  not require GNN and Qwen embeddings to have the same dimension or set a Qwen
  hidden dimension.

Illustrative manifest:

```json
{
  "manifest_version": "1.0",
  "artifact_filename": "function-embeddings.safetensors",
  "metadata_filename": "metadata.json",
  "artifact_type": "embeddings",
  "file_format": "safetensors",
  "contract_version": "1.0",
  "repository_id": "now1die/Ripple",
  "repository_name": "Ripple",
  "target_commit_hash": "2885ec0e6549962e4b76bceda78d6040a3994b01",
  "model_identifier": "illustrative-gnn@1.0",
  "dataset_version": "research-v1",
  "tensor_metadata": [
    {
      "name": "function_embeddings",
      "shape": [2, 8],
      "dtype": "F32",
      "associated_identifiers": {
        "kind": "function_uid",
        "axis": 0,
        "identifiers": [
          "Ripple|function:module.function_a",
          "Ripple|function:module.function_b"
        ]
      }
    }
  ],
  "safetensors_metadata": {
    "repository_id": "now1die/Ripple",
    "target_commit_hash": "2885ec0e6549962e4b76bceda78d6040a3994b01",
    "model_identifier": "illustrative-gnn@1.0",
    "dataset_version": "research-v1",
    "contract_version": "1.0",
    "artifact_type": "embeddings"
  }
}
```

This example is illustrative and is not a tensor generated by a model. The
validators check the manifest description and its internal consistency; they do
not open or decode a Safetensors binary. No Safetensors runtime dependency is
needed for contract validation.

## Validating artifacts

Run validation from the `Ripple-main` project directory:

```python
import json
from pathlib import Path

from ripple_contracts import (
    validate_artifact_manifest,
    validate_metadata,
    validate_predictions,
)

metadata = json.loads(Path("metadata.json").read_text(encoding="utf-8"))
predictions = json.loads(Path("predictions.json").read_text(encoding="utf-8"))
manifest = json.loads(Path("artifact.manifest.json").read_text(encoding="utf-8"))

validate_metadata(metadata)
validate_predictions(
    predictions,
    directly_modified_function_uids=modified_function_uids,
    expected_repository_id=metadata["repository_id"],
    expected_target_commit_hash=metadata["target_commit_hash"],
)
validate_artifact_manifest(
    manifest,
    metadata=metadata,
    expected_repository_id=metadata["repository_id"],
    expected_target_commit_hash=metadata["target_commit_hash"],
)
```

Validation functions raise `ContractValidationError` (a `ValueError`) with the
offending field and reason. They do not repair artifacts or drop invalid
predictions. The checked-in JSON Schemas use Draft 2020-12 and can be consumed
by any compatible JSON Schema validator; they cover single-record structure,
field types, enums, patterns, and conditional requirements. Rules that need
comparisons across fields or records stay in the Python validators: model
identifier consistency, filename sidecar distinctness, Safetensors header
matching, unique tensor names, tensor-axis identifier counts, unique function
UIDs, batch consistency, directly modified function exclusion, rank contiguity,
and score ordering. Passing `metadata` also checks the sidecar's repository,
commit, dataset, contract, artifact type, and model identifier against the
manifest. The validators use only the Python standard library; `jsonschema` is
used opportunistically in tests to check schema agreement.

## Extending the contract

Add new schema files and validators for a new incompatible contract version
rather than changing the meaning of version `1.0`. Add the new version to the
supported-version set only when its schema and validators are implemented.
Keep shared prediction fields stable; put model-specific additions under
`model_metadata`. Update the focused tests and examples whenever a version is
added. Do not infer labels from graph structure as part of a schema change.

## Tests

```powershell
python -m pytest -v tests\test_ripple_contracts.py
```
