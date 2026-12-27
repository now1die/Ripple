# Knowledge graph

Turns the output of `ingestion.pipeline.analyze_repository` into a versioned
graph, and stores it as JSON or in Neo4j.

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

For the shared Phase 1 artifacts, use:

```sh
python -m extraction.phase1_export path/to/repo --out-dir output
```

This writes `code.json`, `evidence.json`, and `graph.json`, validating each
against the Draft 2020-12 schemas in `docs/contract/`. Add `--run-tests` to run
pytest from a temporary detached checkout of the analyzed commit; the recorded
run includes its commit hash and process exit code. Without `--run-tests`, test
discovery and static links are collected, but test results and coverage are
marked `not_collected`.

To export the current working tree, including staged and non-ignored untracked
files, without altering the source repository, add `--worktree-snapshot`.
This uses an isolated Git tree object and records its `tree:<sha>` snapshot ID
separately from the base commit SHA. `code.json` and `evidence.json` list the
included, excluded and deleted paths, plus per-file blob hashes and modes.
These isolated snapshots are not accepted by the versioned Neo4j store as
committed repository history. Test-result and coverage reports are not
accepted in worktree mode without matching snapshot-specific run metadata.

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
| `ExternalModule` | An imported module that is not in the repository, with its `ecosystem` |
| `CandidateClaim` | An import, call or base class that could not be resolved |
| `Test` | A discovered test, with its `framework` |
| `Commit` | A commit. Only the analyzed ones are produced so far |
| `CIRun`, `IssueReference`, `Evidence` | Test runs, unverified commit-message references, and evidence |

| Edge | From → to |
|---|---|
| `CONTAINS` | Repository → File, Module/Class/Function/Method → nested entity |
| `DEFINES` | File → every module, class, function and method in it |
| `IMPORTS` | Entity → entity or ExternalModule |
| `CALLS`, `INHERITS` | Entity → entity |
| `ABOUT` | CandidateClaim → the entity containing the code |
| `HAS_COMMIT` | Repository → analyzed Commit |
| `TESTS`, `DEPENDS_ON` | Test → entity, entity → entity |
| `SUPPORTED_BY` | Any node → Evidence |
| `MODIFIES`, `REFERENCES` | Commit → File, Commit → unverified issue/PR reference |
| `FIXES` | Reserved for a verified commit/PR → issue relationship |
| `OBSERVED_IN` | Test → CIRun |

- **All languages share these nodes.** `language` and `kind` tell them apart: a Go struct
  or a Java interface is a `Class` node. The
  [contract](../docs/contract/README.md#languages) lists the supported languages and
  their limits.
- **Facts and guesses are separate.** Only code relationships marked `resolved`
  become code edges. The others are `CandidateClaim` nodes with a `status` of
  `unresolved` or `ambiguous`. Commit-message issue references are represented as
  `IssueReference` nodes with `verified: false`; they do not create `FIXES` edges.
- **Identifiers survive edits.** They depend on the repository name, file path and
  qualified name, not on lines or commits. Renaming or moving code creates a new
  node.
- **Repeated facts share one edge.** Its `lines` property lists each occurrence.
  Line numbers start at zero, as in Tree-sitter.
- **Facts are traceable.** They keep their `file_path`, `lines`, `extractors`,
  source relationship IDs, and serialized source locations with columns and a
  hash of each source range. An edge can cite Evidence nodes in `evidence_uids`.
- **Source text is not stored**, because it can contain secrets. Entities have a
  `source_hash` instead. `code.json` does contain source code, in base64, which
  anyone can decode. Known secret formats are redacted, but not every secret is
  recognized, so treat it as private source code.
- **Collections are explicit.** Each snapshot records `complete`, `partial`,
  `failed`, or `not_collected` for code, dependencies, tests, test results,
  coverage, history, and evidence. Incomplete or uncollected data cannot erase
  prior facts.
- **Syntax errors are not deletions.** `incomplete_files` lists the files that a
  `partial` collection could not fully read. Facts that involve them stay open,
  and facts about other files can still be closed.
- **Test links state their evidence.** `TESTS` edges have a `strength`, and
  `exercised` is `false` if the test only imports or names the code.

## Validity

Analyzed commits are numbered from 0 in `Commit.sequence`. Each fact has
`valid_from` and `valid_to` lists of those numbers, where `valid_to` is
exclusive. A function added in commit 0, removed in 1 and restored in 2 has
`valid_from: [0, 2]` and `valid_to: [1]`. Nothing is deleted.

Events (`Commit`, `CIRun`, `IssueReference`, `Evidence`, `MODIFIES`, `FIXES`,
`REFERENCES`, `OBSERVED_IN`) stay valid once stored. Other facts end when a later
snapshot does not contain them and all their collections show that they are gone:

- A `complete` collection shows it for every fact.
- A `partial` collection shows it for facts that involve none of its
  `incomplete_files`. Without that list, it shows nothing.
- An edge also ends when its source or target ends.

While a file is broken, a link that was really removed from it stays open until the
file parses again. The same goes for links in other files that gained an unresolved
reference of that kind, because the broken file may be the reason.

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
call `snapshot.with_facts(nodes, edges, {"tests": "complete"})` from Python.
Only mark a collection complete when its collector finished successfully. If it
could not read some files, mark it `partial` and list them, for example
`"incomplete_files": {"tests": ["tests/test_a.py"]}`.

The file is checked before anything is written. It is rejected if
`collection_statuses` is missing, or if a fact belongs to a collection that is not
`complete` or `partial`.

```json
{
  "schema_version": "1.5",
  "repository": "my-project",
  "commit_hash": "<full hash>",
  "snapshot_id": "commit:<full hash>",
  "snapshot_kind": "committed",
  "base_commit_hash": "<full hash>",
  "collection_statuses": {
    "code": "not_collected", "dependencies": "not_collected",
    "tests": "complete", "test_results": "not_collected",
    "coverage": "not_collected", "history": "not_collected",
    "evidence": "complete"
  },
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

# With Neo4j, using a throwaway server and password
docker run --rm -d --name evomind-test-neo4j -p 127.0.0.1:7688:7687 \
  -e NEO4J_AUTH=neo4j/throwaway-password neo4j:5.26.35-community
EVOMIND_REQUIRE_NEO4J=1 NEO4J_TEST_URI=bolt://localhost:7688 \
  NEO4J_TEST_PASSWORD=throwaway-password \
  python -m pytest tests/test_graph_store.py tests/test_graph_store_incomplete_files.py
docker stop evomind-test-neo4j
```

Wait for the server to start before running the tests. Without `NEO4J_TEST_URI` they
are skipped; with `EVOMIND_REQUIRE_NEO4J=1` that is an error instead, as in CI. They
add the graph's constraints and only delete the test data they create, but use a
separate server rather than one that holds project data.

The `neo4j` job in `.github/workflows/ci.yml` runs the same tests on every pull
request.
