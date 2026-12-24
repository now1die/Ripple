# Knowledge graph

Turns the output of `ingestion.pipeline.analyze_repository` into a versioned
graph, and stores it as JSON or in Neo4j.

```sh
pip install -r requirements.txt -r graph/requirements.txt

python -m graph path/to/repo                           # summary only
python -m graph path/to/repo --json output/graph.json

export NEO4J_PASSWORD=...    # also NEO4J_URI, NEO4J_USER, NEO4J_DATABASE
python -m graph path/to/repo --name my-project --neo4j
```

The repository must have no uncommitted changes to tracked files. Run the
command again after new commits to update the graph. Each new commit must
descend from the last one stored. `--name` identifies the project, so keep it
the same between runs.

## What is stored

| Node | Meaning |
|---|---|
| `Repository`, `Commit` | The project and the commits stored so far |
| `File`, `Module`, `Class`, `Function`, `Method` | Code in the repository |
| `ExternalModule` | An imported module that is not in the repository |
| `CandidateClaim` | An import, call or base class that could not be resolved |
| `Test`, `Evidence` | Reserved: allowed by the schema, not produced yet |

| Edge | From → to |
|---|---|
| `CONTAINS` | Repository → File, Module/Class/Function/Method → nested entity |
| `DEFINES` | File → Module |
| `IMPORTS`, `CALLS`, `INHERITS` | Entity → entity, or → ExternalModule for imports |
| `ABOUT` | CandidateClaim → the entity containing the code |
| `HAS_COMMIT` | Repository → Commit |
| `TESTS`, `DEPENDS_ON`, `SUPPORTED_BY` | Reserved |

- **Facts and guesses are separate.** Only relationships marked `resolved` become
  edges. The others are `CandidateClaim` nodes with a `status` of `unresolved` or
  `ambiguous`.
- **Identifiers survive edits.** They depend on the repository name, file path and
  qualified name, not on lines or commits. Renaming or moving code creates a new
  node.
- **Repeated facts share one edge.** Its `lines` property lists each occurrence.
  Line numbers start at zero, as in Tree-sitter.
- **Source text is not stored**, because it can contain secrets. Entities have a
  `source_hash` instead.

## Validity

Stored commits are numbered from 0 in `Commit.sequence`. Each fact has
`valid_from` and `valid_to` lists of those numbers, where `valid_to` is
exclusive. A function added in commit 0, removed in 1 and restored in 2 has
`valid_from: [0, 2]` and `valid_to: [1]`. Nothing is deleted.

Current calls:

```cypher
MATCH (a)-[c:CALLS]->(b)
WHERE c.repository = 'my-project' AND size(c.valid_from) > size(c.valid_to)
RETURN a.qualified_name, b.qualified_name
```

Other properties, including lines and hashes, only describe the latest commit in
which the fact was present. `GraphStore.facts_at` lists the facts valid at any
stored commit.

## Adding tests and evidence

Extend the snapshot before storing it. Node identifiers must start with
`<repository>|`. Invalid labels, duplicates and dangling edges are rejected.

```python
from graph.ingest import snapshot_repository, store_snapshot
from graph.model import GraphEdge, GraphNode

snapshot = snapshot_repository(path, "my-project")
test = GraphNode("my-project|test:tests/test_a.py::test_f", "Test", {"name": "test_f"})
snapshot = snapshot.with_facts([test], [GraphEdge("TESTS", test.uid, function_uid)])
store_snapshot(snapshot, path, store)
```

A snapshot must be complete: storing one without facts that an earlier one had
marks those facts as no longer valid. Historical events such as `MODIFIES` and
`FIXES` never expire, so they need separate handling and are not in the schema yet.

## Tests

```sh
python -m pytest tests/test_graph_builder.py
NEO4J_TEST_URI=bolt://localhost:7687 NEO4J_TEST_PASSWORD=... \
  python -m pytest tests/test_graph_store.py
```

The Neo4j tests are skipped if `NEO4J_TEST_URI` is not set. They add the graph's
constraints and only delete the test data they create.
