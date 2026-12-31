# Knowledge graph

Turns the output of `ingestion.pipeline.analyze_repository` into a versioned
graph, and stores it as JSON or in Neo4j.

The shared Phase 2 metadata, prediction, and artifact contracts are documented
in [docs/shared-data-contracts.md](../docs/shared-data-contracts.md).

```sh
pip install -r requirements.txt -r knowledge_graph/requirements.txt

python -m knowledge_graph path/to/repo                           # summary only
python -m knowledge_graph path/to/repo --json output/graph.json

export NEO4J_PASSWORD=...    # also NEO4J_URI, NEO4J_USER, NEO4J_DATABASE
python -m knowledge_graph path/to/repo --name my-project --neo4j
```

Neo4j 5.6 or later is required.

The graph describes the last commit, so uncommitted changes are not included. Run
the command again after new commits to update it. Each new commit must descend
from the last one stored. `--name` identifies the project, so keep it
the same between runs.

| Module | Purpose |
|---|---|
| `schema.py` | Node labels, relationship types, constraints |
| `entity_ids.py` | Canonical identifiers |
| `model.py` | The data contract: `GraphNode`, `GraphEdge`, `GraphSnapshot` |
| `normalization.py` | Converts extraction results into a snapshot |
| `graph_store.py` | Inserts and updates snapshots in Neo4j |
| `graph_queries.py` | Finds entities, their relationships and their provenance |
| `versioning.py` | Commit validity, listing and comparing snapshots |
| `ingest.py` | Runs the whole pipeline |

## What is stored

| Node | Meaning |
|---|---|
| `Repository` | The project |
| `File`, `Module`, `Class`, `Function`, `Method` | Code in the repository |
| `ExternalModule` | An imported module that is not in the repository |
| `CandidateClaim` | An import, call or base class that could not be resolved |
| `Test` | A test. Not produced yet |
| `Commit` | A commit. Only the analyzed ones are produced so far |
| `CIRun`, `Issue`, `PullRequest`, `Evidence` | Events and evidence. Not produced yet |

| Edge | From → to |
|---|---|
| `CONTAINS` | Repository → File, Module/Class/Function/Method → nested entity |
| `DEFINES` | File → every module, class, function and method in it |
| `IMPORTS` | Entity → entity or ExternalModule |
| `CALLS`, `INHERITS` | Entity → entity |
| `ABOUT` | CandidateClaim → the entity containing the code |
| `HAS_COMMIT` | Repository → analyzed Commit |
| `TESTS`, `DEPENDS_ON` | Test → entity, entity → entity. Not produced yet |
| `SUPPORTED_BY` | Any node → Evidence. Not produced yet |
| `MODIFIES`, `FIXES` | Commit → File, Commit/PullRequest → Issue. Not produced yet |
| `OBSERVED_IN` | Test → CIRun. Not produced yet |

- **Facts and guesses are separate.** Only relationships marked `resolved` become
  edges. The others are `CandidateClaim` nodes with a `status` of `unresolved` or
  `ambiguous`.
- **Identifiers survive edits.** They depend on the repository name, file path and
  qualified name, not on lines or commits. Renaming or moving code creates a new
  node.
- **Repeated facts share one edge.** Its `lines` property lists each occurrence.
  Line numbers start at zero, as in Tree-sitter.
- **Facts are traceable.** They keep their `file_path`, `lines` and `extractors`,
  and an edge can cite Evidence nodes in `evidence_uids`.
- **Source text is not stored**, because it can contain secrets. Entities have a
  `source_hash` instead.

## Validity

Analyzed commits are numbered from 0 in `Commit.sequence`. Each fact has
`valid_from` and `valid_to` lists of those numbers, where `valid_to` is
exclusive. A function added in commit 0, removed in 1 and restored in 2 has
`valid_from: [0, 2]` and `valid_to: [1]`. Nothing is deleted.

Events (`Commit`, `CIRun`, `Issue`, `PullRequest`, `Evidence`, `MODIFIES`, `FIXES`,
`OBSERVED_IN`) stay valid once stored. Every other fact ends when a later snapshot
does not contain it, so each snapshot must be complete.

Other properties, including lines and hashes, only describe the latest commit in
which the fact was present, numbered in `last_seen`.

## Queries

```python
from neo4j import GraphDatabase
from knowledge_graph.graph_queries import GraphQueries
from knowledge_graph.versioning import SnapshotHistory

driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", password))
queries = GraphQueries(driver)
[function] = queries.find("my-project", "src.auth.authenticate")
callers = queries.related("my-project", function["uid"], "CALLS", incoming=True)
queries.provenance("my-project", "CALLS", callers[0]["uid"], function["uid"])

history = SnapshotHistory(driver)
commits = history.commits("my-project")
history.compare("my-project", commits[0].commit_hash, commits[-1].commit_hash)
```

`find` and `related` also accept a `commit_hash`. In Cypher, current facts are
those with more starts than ends:

```cypher
MATCH (a)-[c:CALLS]->(b)
WHERE c.repository = 'my-project' AND size(c.valid_from) > size(c.valid_to)
RETURN a.qualified_name, b.qualified_name
```

## Adding tests, dependencies and evidence

Export a JSON file in the format below and pass it with `--facts file.json`, or
call `snapshot.with_facts(nodes, edges)` from Python.

```json
{
  "schema_version": "1.0",
  "repository": "my-project",
  "commit_hash": "<full hash>",
  "nodes": [
    {"uid": "my-project|test:tests/test_a.py::test_f", "label": "Test",
     "properties": {"name": "test_f", "file_path": "tests/test_a.py"}},
    {"uid": "my-project|evidence:coverage-1", "label": "Evidence",
     "properties": {"source": "coverage", "collected_at": "2026-12-24T10:00:00Z"}}
  ],
  "edges": [
    {"type": "TESTS",
     "source_uid": "my-project|test:tests/test_a.py::test_f",
     "target_uid": "my-project|entity:<id from the extractor>",
     "properties": {"lines": [3], "extractors": ["coverage"],
                    "evidence_uids": ["my-project|evidence:coverage-1"]}}
  ]
}
```

- Build identifiers with `entity_ids.py`. For code entities, use
  `node_uid(repository, entity.id)` with the extractor's `CodeEntity.id`, or look
  the entity up in the `--json` output.
- Edges may point at any node of the snapshot. The file only needs new nodes.
- Reporting a fact that already exists is fine. Lines, extractors and evidence are
  combined, and other values must agree.
- Properties can only be strings, numbers, booleans, or lists of strings or integers.

## Tests

```sh
python -m pytest tests/test_graph_normalization.py
NEO4J_TEST_URI=bolt://localhost:7687 NEO4J_TEST_PASSWORD=... \
  python -m pytest tests/test_graph_store.py
```

The Neo4j tests are skipped if `NEO4J_TEST_URI` is not set. They add the graph's
constraints and only delete the test data they create.
