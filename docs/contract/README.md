# EvoMind Phase 1 JSON contract

The three artifacts share one repository identity and one snapshot identity:
the `repository` name and `commit_hash` are identical in all files. `code.json`
`evidence.json`, and `graph.json` also include `repository_path` as the local
path used for collection. That path is informational and is not an identifier.
All three artifacts share schema version `1.5` and the same UTC `generated_at`
timestamp.

## Artifacts

| File | Purpose | Schema |
|---|---|---|
| `code.json` | Snapshot files, language detection, parser outcome, entities, relationships, decorators, and source evidence | [code.schema.json](./schemas/code.schema.json) |
| `evidence.json` | Test discovery/results, coverage links, dependencies, Git history references, and evidence records | [evidence.schema.json](./schemas/evidence.schema.json) |
| `graph.json` | Neo4j-ready normalized nodes, edges, identifiers, and collection-aware snapshot status | [graph.schema.json](./schemas/graph.schema.json) |

Generate and validate the artifacts with:

```sh
python -m extraction.phase1_export path/to/repository --out-dir output
```

The exporter redacts recognized secret values by default. To preserve detected
values in the output, pass `--no-secret-redaction`; this is unsafe for
repositories containing credentials. Python callers can provide
`SecretRedactionConfig(custom_values=(...))` to redact additional exact values.

Neo4j storage is optional and applies only to committed snapshots. Install
`knowledge_graph/requirements.txt`, set `NEO4J_URI` (and optionally
`NEO4J_USER`/`NEO4J_PASSWORD` and `NEO4J_DATABASE`), then run the same command.
The exporter stores the same graph snapshot written to `graph.json`; it does
not silently substitute a different commit. The storage tests need a live server;
see [the knowledge graph README](../../knowledge_graph/README.md#tests).

To include the current working tree and non-ignored untracked files without
changing the source repository, use an isolated Git tree:

```sh
python -m extraction.phase1_export path/to/repository \
  --worktree-snapshot --exclude-path path/to/unrelated-note.txt --out-dir output
```

`code.json` and `evidence.json` record the exact included, excluded, and deleted
repository-relative paths in `snapshot_provenance`. They also carry each
included path's Git mode and blob hash, so the file manifest remains verifiable
after the temporary object database is removed. The tree is identified by its
Git tree object ID; no commit or ref is created in the source repository.

For an exact historical commit, Python callers can use
`ingestion.pipeline.analyze_commit(repository_path, commit_reference)`. It
resolves the reference to a full commit SHA, verifies the commit object's root
tree, loads and hashes every blob, then analyzes those files through the normal
language adapters without checking out the commit. The resulting analysis is
marked `committed`; `analysis.snapshot_verification` exposes the commit SHA,
root tree OID, sorted blob manifest, loaded file count, exclusions, unsupported
entries, and completeness status. Existing `snapshot_provenance` in the
schema-compatible artifacts carries the included paths and each path's mode
and blob hash. Schema 1.5 is unchanged. Trees containing symlinks or submodules
are rejected with an explicit unsupported-entry error rather than partially
loaded.

For graph code coverage, source files without a usable adapter, ambiguous or
unknown file formats, parse/extraction failures, and source paths omitted by
snapshot filters are listed in `incomplete_files`. Recognized documentation,
data, configuration, and binary files are not treated as missing source.

For committed snapshots, `--run-tests` runs tests from a temporary detached
checkout of the analyzed commit. Alternatively, pass existing reports with
`--junit` and `--coverage` with adjacent `test-run.json` sidecars. Each sidecar
must identify the analyzed, tested, and checked-out commit and include the
SHA-256 hash of its report. If reports use separate directories, their sidecars
must identify the same run. Reports without matching sidecar metadata are
rejected. Test-result and coverage reports are currently rejected for isolated
worktree snapshots because they need snapshot-specific run metadata.

## Languages

| Language | Files | Linked by |
|---|---|---|
| Python | `.py`, `.pyw` | Imports and packages, as described below |
| JavaScript, JSX, TypeScript, TSX | `.js`, `.mjs`, `.cjs`, `.jsx`, `.ts`, `.mts`, `.cts`, `.tsx` | ES and CommonJS imports, `tsconfig.json` paths, workspace packages |
| Java, Kotlin | `.java`, `.kt`, `.kts` | Packages and imports, also between the two |
| C# | `.cs` | Namespaces, `using`, project files |
| Go | `.go` | Packages and `go.mod` |
| Rust | `.rs` | The module tree from `Cargo.toml` and `mod` |
| Swift | `.swift` | Targets of `Package.swift` |
| PHP | `.php` | Namespaces and `use` |
| Ruby | `.rb` | Global constants and `require` |
| C, C++ | `.c`, `.cc`, `.cpp`, `.cxx`, `.h`, `.hh`, `.hpp`, `.hxx` | What the file `#include`s |
| Shell | `.sh`, `.bash` | `source` |
| HTML | `.html`, `.htm` | Scripts and stylesheets |
| CSS, SCSS, Sass, Less | `.css`, `.scss`, `.sass`, `.less` | `@import`, `@use`, `@forward` |

- Links are only made if the code allows one answer. A call on a value whose type
  the code does not state, or on the result of another call, stays `unresolved`.
  Overloads that differ only in parameter types are `ambiguous`. Nothing is compiled,
  and dependencies are not read.
- A `.h` file has the language of the files that include it. If that does not decide
  it, C++ syntax does; otherwise it stays `ambiguous` and is not analyzed.
- An import of a namespace, or of all names in a package, has no single target and
  stays `unresolved` (C#, Swift, `import a.*` in Java and Kotlin). An import of a Go
  package leads to every file of it.
- C and C++ macros are not expanded, and all branches of an `#if` count. If macros
  make a file unreadable, they are ignored where they surround declarations. The
  stored source and positions are always those of the original file.
- Some grammars reject valid new syntax. Such files are listed in `incomplete_files`,
  and the rest of the file is still analyzed.
- In a Kotlin block such as `cart.apply { add() }`, names belong to `cart` first. If its
  type is not known, they stay `unresolved`. The same goes for `this` in a JavaScript
  `function` that is passed to another one.
- Tests are found for pytest, Jest, Vitest, Mocha, JUnit, xUnit, NUnit,
  MSTest, Go, Rust, XCTest, Swift Testing, PHPUnit, RSpec, Minitest, GoogleTest,
  Catch2 and Boost.Test. Test results, coverage, and links by name are only collected
  for pytest.
- Repositories with symbolic links or Git submodules are rejected.

## Identity and locations

- `snapshot_id` identifies the analyzed content: `commit:<sha>` for a committed
  snapshot and `tree:<sha>` for an isolated working-tree snapshot.
- `snapshot_kind` distinguishes committed data from `isolated_worktree` data.
- `commit_hash` and `base_commit_hash` identify the actual base commit. For an
  isolated tree, they are provenance only and do not claim that the analyzed
  file contents existed in that commit.
- All three artifacts carry the same `repository`, `snapshot_id`,
  `snapshot_kind`, `commit_hash`, and `base_commit_hash`.
- Entity IDs are the stable IDs generated by Person 1 and are preserved in
  `code.json`; graph node `uid` values are namespaced forms of those IDs.
- Relationship IDs and target statuses are preserved in `code.json`. A resolved
  relationship has a target entity ID; unresolved and ambiguous relationships
  have `target_entity_id: null`.
- Entity and relationship positions are zero-based Tree-sitter coordinates;
  end positions are exclusive and columns count UTF-8 bytes.
- `code.json` contains file paths, language and parser status, entity names and
  IDs, structural attributes, source positions, and Tree-sitter source ranges
  for entities, relationships, decorators, and parse errors. These ranges are
  snippets, not complete files, but class/function ranges can include comments,
  docstrings, and string literals. `source_range` values are base64-encoded
  bytes. Base64 is an encoding that anyone can reverse, and gives no protection.
- `evidence.json` contains test names/results, dependency and history facts,
  commit subjects, and provenance; it does not embed raw JUnit or coverage
  report files. `graph.json` contains normalized names, paths, relationships,
  and source hashes, but no raw source ranges.
- Content strings in all three artifacts and decoded source ranges are checked
  by the `evomind-secret-v4` rules. Structural IDs, hashes, repository identity,
  and path fields are left unchanged to preserve identity and provenance.
  Recognized values are replaced with `[REDACTED]`; source ranges remain
  base64-encoded after redaction. Each artifact's `source_redaction` metadata
  records whether redaction was enabled, the ruleset, the number of
  replacements, and the number of configured custom values. Locations still
  refer to the original snapshot, not the changed length of redacted snippets.
- The built-in rules target:
  - private-key blocks, common provider token formats, and JWT-like values;
  - any string literal assigned to a password-like name, such as
    `password = "hunter2"`, `DB_PASSWORD`, or a `secret` dictionary key;
  - string literals of 8 or more characters without spaces assigned to a key-like
    name, such as `api_key` or `token`;
  - unquoted `.env`-style values of 16 or more characters that contain a digit;
  - defaults in `os.getenv("DB_PASSWORD", "...")`, and passwords in URLs and
    database connection strings;
  - the same in the notations of the other languages, such as `password := "..."`,
    `'password' => '...'`, `#define DB_PASSWORD "..."` and `export DB_PASSWORD=...`.

  Names that only contain such a word, such as `password_field`, and
  placeholders such as `${DB_PASSWORD}` are kept.
- **This is not a complete secret scanner.** It misses secrets passed as
  positional arguments, computed, split, or encoded values, and values under
  unrelated names. It can also redact harmless examples. Treat `code.json` as
  private source code even with redaction enabled, and review artifacts before
  sharing them. `SecretRedactionConfig` accepts further exact values. The graph's
  source hashes are computed from the original source and can still support
  known-content comparisons.
- Schema validation errors name the failing location and rule but not the value.
  Captured pytest and coverage error output passes through the same rules.
- `repository_path`, repository-relative paths, and identifiers are intentionally
  retained for provenance and may themselves disclose local naming information.
  These structural fields are not scanned for secrets; review or exclude
  sensitive filenames and repository paths. The exporter performs no
  repository-source upload or external secret scanning.
- Decorator names and parsed pytest fixture/parameterization attributes are
  retained from the extractor. Detection is separate from parser support:
  only files of the languages above have `parser.supported: true` and a parser result.
- Each file in `code.json` has an `origin` with a `kind` of `first_party`,
  `generated`, or `vendored`, and a `reason`. It is based on conventions:
  directory names such as `vendor` or `node_modules`, suffixes such as
  `_pb2.py`, and "do not edit" comments in the first lines. These files are still
  analyzed, so consumers must filter on `origin` to leave them out. Files that
  follow no known convention are reported as `first_party`.
- Typed parameters record their name, kind, and annotation.
- For Python, cross-file resolution treats directories without `__init__.py` as namespace
  package directories unless a same-named `.py` module conflicts. Namespace
  portions sharing a package name under multiple top-level source directories
  are indexed under that name; a regular package takes precedence over
  namespace portions with the same name. The resolver does not guess layouts
  that need custom or deeper import-root configuration. A directory named `src`
  is also treated as an import root, so `pkg.core` finds `src/pkg/core.py`. Other
  source directory names are not. If the same module exists both there and at the
  top level, the import is `ambiguous`.
- Names that a package's `__init__.py` imports from its modules resolve to the
  original definition, also through several packages and aliases. Wildcard
  re-exports, names that are reassigned, and circular re-exports stay
  `unresolved`; alternatives in `try`/`except` are `ambiguous`. A bare namespace
  package import without a concrete module entity remains unresolved.
  Inherited `self.method` calls resolve through known bases when one target
  exists; a direct override wins, competing base methods stay ambiguous, and
  unknown bases prevent a guessed target. Repository code is never executed.

## Collection status semantics

Each artifact reports the same `collection_statuses` keys:
`code`, `dependencies`, `tests`, `test_results`, `coverage`, `history`, and
`evidence`. Values are `complete`, `partial`, `failed`, or `not_collected`.

For evidence sections, `items`/`edges` is an empty array when collection
completed and found nothing. It is `null` when the data was not collected or
collection failed. A partial collection has an array of the facts actually
observed.

`incomplete_files` maps a `partial` collection to the repository-relative paths
it could not fully read. It is `{}` if there are none. Only `partial` collections
may be listed, and a listed collection has at least one path. A file with a syntax
error makes `code`, `dependencies`, and `tests` partial, and is listed under each. So
does a file that could not be analyzed at all, for example because its code is nested
thousands of levels deep. Its result has only the module, `success: false` and no
`errors`, and the command line prints the reason. The other files are not affected.

The graph store upserts facts of `complete` and `partial` collections. It closes a
missing fact only if all of its collections show that it is gone:

| Status | Closes missing facts |
|---|---|
| `complete` | Yes |
| `partial`, with listed files | Only facts that involve none of the listed files |
| `partial`, without listed files | No |
| `failed`, `not_collected` | No |

- So a syntax error does not look like a deletion. Code that disappears from a
  broken file stays open until the file parses again, while real deletions in
  other files are still recorded.
- While files are incomplete, an edge also stays open if its source file has
  gained an unresolved reference of the same kind, because the broken file may be
  the reason.
- An edge whose source or target closes is closed too, unless it is an event edge
  (`MODIFIES`, `FIXES`, `REFERENCES`, or `OBSERVED_IN`).

`tests` means static test discovery and links. `test_results` means an actual
JUnit run, with its run ID, outcome counts, process status, exit code, and
observations. `coverage` is separate because a test run can complete without
coverage. Test failures are recorded as outcomes; they are not collection
failures.

A `TESTS` edge states how strong its evidence is:

| Property | Meaning |
|---|---|
| `strength` | The strongest kind found |
| `evidence_kinds` | Every kind found |
| `exercised` | `true` only for a call or coverage. `false` means the link is just a hint, such as an import |
| `import_lines`, `call_lines` | Zero-based lines in the test's file |
| `covered_lines` | Zero-based lines in the target's file |

A call seen in the source may still not run, for example in a skipped test. Only
coverage shows execution. Calls made by fixtures, or on objects whose class is
not known, are not linked to the test.

Git commit-message references are evidence that a number was mentioned, not
proof that a GitHub issue or pull request exists or was fixed. They are emitted
as `IssueReference` nodes with `source_type:
git_commit_message_reference`, `verification_status: unverified`,
`external_evidence_status: not_collected`, and any matching GitHub issue or
pull-request URLs in `source_urls`. URL presence is not verification. No `Issue`
or `PullRequest` nodes are emitted without verification. `FIXES` is reserved
for contributor data that verifies the issue relationship.

## Neo4j mapping

Graph node `uid` and edge `uid` are durable graph identifiers. Node labels and
edge types map directly to graph labels and relationships; arbitrary nested
maps are not used as Neo4j properties. The complete occurrence payloads remain
in the code artifact, while graph relationship properties carry arrays of
relationship IDs and serialized locations for provenance.

The shared artifact and graph schema version is `1.5`. Graph facts passed with
`--facts` must use exactly this version and include `collection_statuses`. Facts
whose collection is not marked `complete` or `partial` could not be stored, so the
file is rejected before anything is written. Version 1.4 added
`incomplete_files`, file `origin`, and the evidence properties above. Version 1.5
added languages other than Python and these graph properties; export older files again:

| Property | On | Meaning |
|---|---|---|
| `language` | Module, Class, Function, Method, Test | A name from the language detection, such as `typescript` |
| `kind` | Module, Class, Function, Method | What the language calls it. A `Class` node can be an `interface`, `struct`, `trait`, `enum` or `type` |
| `ecosystem` | ExternalModule | Where the module comes from, such as `python`, `npm` or `jvm` |
| `framework` | Test | Such as `pytest`, `junit` or `rspec` |
| `test_id` | Test | The test's file and name |

The graph store refuses a snapshot with an older schema version than the one that a
repository's graph was stored with, because the older program would close facts that it
does not know. Programs from before this check still overwrite newer graphs, so everyone
who writes to the same database must update.

Functions and methods with the same name in one file, such as overloads, include their
parameters in their identifier, except in Python. So a new overload does not take the
identifier of another. A function gets a new identifier when its first overload is added.

The identifiers of Python facts did not change. An external module that is not a
Python one is identified as `external:<ecosystem>:<name>`.

Isolated worktree snapshots are export artifacts, not Git history commits.
The current Neo4j versioned store rejects them rather than recording their
facts against the base commit.

## Contributor decisions still needed

1. Person 3 should confirm whether future GitHub API integration will replace
   `IssueReference` nodes with verified `Issue`/`PullRequest` nodes and `FIXES`
   edges, or preserve both as separate provenance.
The current contract does not define package-level graph facts, so no `Package`
node is emitted. The dependency extractor emits module-to-module or
module-to-external-module edges.
