# EvoMind Phase 1 implementation audit

This audit covers the checked-in Person 1 implementation plus the exact Person 2
and Person 3 additions ported into the current branch. Findings below identify
the behavior verified in source/tests and the resulting change or remaining
limitation. The repository loader reads committed Git blobs, so the recorded
commit and source contents are consistent even when the working tree is dirty.

## Prioritized findings

| Priority | Finding and impact | Concrete test | Status |
|---|---|---|---|
| High | `extraction.pytest_links.run_tests_with_coverage` originally launched pytest in the working directory while `analyze_repository` reads committed `HEAD` blobs. Staged, unstaged, and untracked code/tests could therefore produce results attributed to a different commit. The subprocess return code was also discarded, and the fixed CIRun ID conflated repeated runs. | Modify and stage a tracked source file, add an untracked failing test, then assert the recorded run uses committed `HEAD`, excludes the untracked test, and stores its exit code/run ID. | Fixed. The runner now tests a temporary detached checkout of the analyzed commit; `test_test_runner_uses_committed_checkout_and_records_exit_code` covers it. |
| High | `knowledge_graph.graph_store.GraphStore` originally closed or upserted facts even when tests, coverage, or another contributor section had failed or had not been collected. A partial update could erase or overwrite valid facts. | Exercise `complete`, `partial`, `failed`, and `not_collected`; then recover from partial to complete and verify closure is enabled only on complete. | Fixed with collection-aware upsert and closure. Unit tests cover the status gates; live Neo4j behavior remains unverified here. |
| High | `extraction.evidence_collector.build_history_facts` treated regex matches in commit messages as verified `Issue`/`PullRequest` nodes and emitted `FIXES` from words like “fixes”. A plain `#number` mention could create a false graph connection. | Commit messages with an explicit closing phrase, a pull-request-shaped suffix, and an unrelated `#number`; assert all are unverified references and none creates `FIXES`. | Fixed. The exporter now writes `IssueReference` nodes and `REFERENCES` edges with `verified: false`; `test_history_references_are_not_misrepresented_as_verified_entities` checks the current case. |
| Medium | `extraction.pytest_links._read_junit` visited nested suites and then used `suite.iter("testcase")`, counting child testcases again at their parent. Run totals and evidence could be inflated. | Nested `<testsuite>` XML with one testcase; assert total and outcome count are one. | Fixed by visiting direct testcase children; `test_nested_junit_suites_count_each_case_once` covers it. |
| Medium | `ingestion.pipeline.FileAnalysis` records language detection while only Python is parsed. The original graph file node did not indicate parser support, so consumers could confuse detected JavaScript/Java/etc. with parser coverage. | Export a Python and a JavaScript file; assert Python is supported/attempted and JavaScript is detected but not parsed. | Fixed in `code.json` with separate `detection` and `parser` fields; covered by `test_build_documents_preserves_code_and_collection_contract`. |
| Medium | `knowledge_graph.normalization.build_snapshot` previously dropped relationship IDs and source columns when aggregating graph edges, preventing exact mapping back to code relationships and columns. | Normalize repeated calls to one target and verify each relationship ID and its serialized line/column/hash record survives. | Fixed. The graph now includes `relationship_ids`, `source_locations`, and entity columns; the code artifact also retains full source ranges. |
| Medium | There was no end-to-end validation that code, contributor evidence, and graph output shared a commit or conformed to a published schema. Person 2's facts file was graph-specific rather than a standalone shared contract. | Build all three artifacts from one committed fixture and validate each against Draft 2020-12 schemas. | Fixed with `extraction.phase1_export`, the schemas under `docs/contract/schemas/`, and `test_phase1_export.py`. |
| Low | Person 2's Git history reader originally used line-split filenames, which cannot preserve paths containing newlines and may misassociate `MODIFIES` edges. | Commit a tracked filename containing a newline and verify its path survives history collection. | Fixed by reading changed paths as NUL-delimited Git output. `test_history_preserves_newline_in_tracked_path` covers this on platforms that permit newline-containing filenames; it is skipped on Windows. |
| Low | Neo4j integration tests in `tests/test_graph_store.py` are skipped unless `NEO4J_TEST_URI` points to a live server. Installing the driver alone does not prove Cypher execution or transaction semantics. | Run the graph-store suite against the project's supported Neo4j version and verify validity intervals, collection-aware closure, and rollback. | Not verified: no Neo4j server was available. |
| Low | `knowledge_graph.schema.NODE_LABELS` has no `Package` label. The current Person 2 dependency extractor emits module-to-module or module-to-external-module edges, so package-level graph nodes have no grounded producer. | If a package dependency collector is added, fixture a package-level import and assert the emitted node/edge contract before adding the label. | Deferred intentionally; no package facts are currently produced. |
| Medium | Namespace package directories and inherited methods were not resolved by the original cross-file index. | Namespace roots across source directories, nested relative imports, competing candidates, overrides, multiple inheritance, and unknown bases. | Fixed with conservative namespace indexing and inherited-method resolution; see resolver tests. |

## Identity and resolution checks

- Person 1's stable entity ID generation remains unchanged. Entity IDs are
  preserved in `code.json` and used to form graph node UIDs.
- Relationship IDs are preserved in code output and graph occurrence metadata.
  The existing resolver recomputes a relationship ID when the resolved target
  changes; consumers should treat it as a snapshot relationship identity, not a
  permanent identity across resolution changes.
- The cross-file resolver retains the `resolved`, `unresolved`, and `ambiguous`
  contract. Only relationships with a target ID become graph edges; other local
  call/inheritance claims remain `CandidateClaim` nodes. External imports are a
  separate observed-import edge to an `ExternalModule`, not a resolved local
  code target.
- The repository loader's `commit_hash`, file enumeration, and blob bytes all
  come from the same committed tree. The working tree does not affect the
  pipeline snapshot.
- Existing tests cover same-file and cross-file inheritance, aliases, relative
  imports, package imports, ambiguity, and non-class targets. New regression
  tests verify that competing wildcard re-exports and a module/package path
  collision remain unresolved rather than being guessed.
- Namespace directories without `__init__.py` are treated as namespace
  packages. Shared namespace portions under multiple top-level source
  directories are indexed under the shared package name only when their
  candidates are unambiguous. Regular package portions take precedence over
  namespace portions with the same name. Nested namespace and relative imports
  are resolved without executing repository code. A bare namespace import
  without a concrete module entity remains unresolved.
- Receiver-based method calls resolve a direct override first, otherwise a
  unique inherited method through known bases. Competing methods from multiple
  bases remain ambiguous; unknown or unresolved bases prevent an inherited
  target from being guessed.

## Export security

- `code.json` exports file paths, parser status, entity names/IDs and
  attributes, source locations, and base64-encoded Tree-sitter ranges for
  entities, relationships, decorators, and parse errors. A class/function
  range can include comments, docstrings, and literals. Base64 is reversible,
  not encryption.
- `evidence.json` exports test/dependency/history facts and commit subjects;
  it does not embed raw JUnit or coverage report files. `graph.json` exports
  normalized facts, names, paths, and source hashes, but no raw source ranges.
- By default, `evomind-secret-v1` scans content strings in all three artifacts
  and decoded source ranges, while preserving structural IDs, hashes, repository
  identity, and paths. Recognized values are replaced with
  `[REDACTED]`; `source_redaction` metadata reports enablement, ruleset,
  replacement count, and configured custom-value count. Redaction is
  configurable in Python with `SecretRedactionConfig` and can be explicitly
  disabled with `--no-secret-redaction`.
- The built-in rules cover private-key blocks, selected common provider token
  formats, JWT-like strings, and long values assigned to credential-named
  fields. This is a conservative detector, not complete DLP: novel, split, or
  encoded secrets may be missed, and credential-like examples can be false
  positives. Source hashes remain based on original text and can support
  known-content comparisons. Local repository paths and identifiers also
  remain in artifacts and are not scanned for secrets. No source is sent to an
  external scanner.

## Verification state

The artifact contract is implemented with `docs/contract/schemas/` and shares
schema version `1.3` and a generation timestamp across all three artifacts. Use
`python -m extraction.phase1_export <repository> --out-dir output` to generate
and validate the artifacts. Secret redaction is enabled unless explicitly
disabled. The test-run option additionally executes tests from a detached
checkout of the recorded commit. Supplied JUnit and coverage reports require
sidecar commit identities and matching report hashes.

## Verification results

Subsystem results are overlapping selections and should not be added together.

| Area | Exact command | Result |
|---|---|---|
| Person 1 | `python -m pytest -q -ra tests/test_repository_loader.py tests/test_language_detector.py tests/test_parser.py tests/test_ast_extractor.py tests/test_cross_file_resolver.py tests/test_pipeline.py` | 197 passed, 1 skipped |
| Person 2 | `python -m pytest -q -ra tests/test_person2_facts.py` | 18 passed, 1 skipped |
| Person 3 local | `python -m pytest -q -ra tests/test_graph_normalization.py tests/test_graph_collection_versioning.py` | 40 passed |
| Export/schema integration | `python -m pytest -q -ra tests/test_phase1_export.py` | 14 passed |
| Full non-Neo4j suite | `python -m pytest -q -ra --ignore=tests\test_graph_store.py` | 269 passed, 2 skipped |

The full-suite command excludes `tests/test_graph_store.py`, whose tests require
`NEO4J_TEST_URI`; all 8 live integration tests were collected but not executed,
and no Neo4j database was used. The two skipped tests are the
newline-containing filename case (Windows restriction) and the committed
symbolic-link case (Windows `WinError 1314`, symlink privilege unavailable).
`git diff --check` and `python -m compileall -q` for the changed Python modules
passed. The export tests generate artifacts in temporary fixture repositories
and validate all three against their Draft 2020-12 schemas.

Live Neo4j query, transaction, collection-versioning, and rollback behavior
remains explicitly unverified and deferred.
