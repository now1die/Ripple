# Phase 1 data contract

**Status: draft for review.** Nothing here is implemented yet. It becomes version
`1.0` when Persons 1, 2 and 3 have agreed to it.

This contract defines the JSON files passed between the three parts of Phase 1. It
replaces the earlier "proposal-1" envelope.

| File | Written by | `component` | Contains |
|---|---|---|---|
| `code.json` | Person 1 | `code` | Files, code entities and the relationships between them |
| `evidence.json` | Person 2 | `evidence` | Commits, issues, pull requests, dependencies, tests, CI and evidence |
| `graph.json` | Person 3 | `graph` | The normalized `GraphSnapshot` built from the other two |

Nobody edits another person's file. `code.json` is always needed. Person 2 reads it
to get entity IDs, and Person 3 reads both.

```
Git commit ─→ code.json ─────────────┐
                  │                  ├─→ GraphSnapshot ─→ Neo4j and graph.json
                  └─→ evidence.json ─┘
```

**What to review**

- Person 1: sections 1–3, and the changes in section 7
- Person 2: sections 1, 2 and 4
- Person 3: sections 5–7
- Everyone: the open questions in section 8

## 1. Rules for every file

### Header

Every file starts with these four fields.

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | string | Version of this contract, such as `"1.0"`. Files with different versions cannot be combined |
| `repository` | string | Agreed project name, such as `"ripple"`. Not a local path. Letters, digits, `.`, `_`, `-` and `/` |
| `commit_hash` | string | Full hash of the commit described |
| `producer` | object | What wrote the file: `component` (from the table above), `name`, `version`, `generated_at` |

Person 3 rejects a set of files whose `schema_version`, `repository` or
`commit_hash` differ.

### Collections

`code.json` and `evidence.json` put their data in `collections`, an object with one
entry per collection. Every collection has the same fields:

| Field | Type | Meaning |
|---|---|---|
| `collection_status` | string | `complete`, `partial`, `failed` or `not_collected` |
| `collected_at` | timestamp or null | When collection ended. Null if `not_collected` |
| `incomplete_paths` | list of strings or null | Only for `partial`: the files that could not be fully covered. Null if unknown, and for every other status |
| `errors` | list | `{code, message, file_path}` objects. At least one for `partial` and `failed`. `file_path` may be null |
| `records` | list or null | The data. Null for `failed` and `not_collected` |

| Status | Use it when | `records` | Can missing facts be treated as gone? |
|---|---|---|---|
| `complete` | Everything in scope was checked | List. `[]` means there are none | Yes |
| `partial` | Some of it was checked | List of what was found | Only outside `incomplete_paths`. If that is null, no |
| `failed` | It was tried and gave nothing usable | null | No |
| `not_collected` | It was not tried | null | No |

A collection that is left out counts as `not_collected`, and so does every Person 2
collection if there is no `evidence.json`. Never report `complete` with `[]` when
something went wrong, because that says everything was removed.

### Values

- **All fields are required** unless a table says otherwise. Use null when a value is
  unknown. Unknown extra fields are an error.
- **Timestamps** are UTC in the form `2026-12-21T09:00:00Z`.
- **Paths** are relative to the repository root and use `/`.
- **Hashes** are lowercase SHA-256 hex, except Git commit hashes.

### Source positions

Exact positions are always an object with these fields, called `location`:

| Field | Meaning |
|---|---|
| `file_path` | File containing the range |
| `start_line`, `start_column` | First position in the range |
| `end_line`, `end_column` | Position just after the range |

Lines and columns start at 0, and columns count UTF-8 bytes. These are Tree-sitter's
rules. For an editor, add 1 to the line.

### No source text

The files must not contain source code, because it can include passwords.

- `source_hash` is the hash of the exact bytes of a file or an entity's `location`.
  The text can be read from Git with the commit, path and position.
- Names that are not plain dotted names are replaced by `<expression>`. For example,
  a call to `connect("secret").run` has the name `<expression>`.
- Parameter defaults, decorator arguments, call text, commit messages, issue bodies
  and test failure messages are left out.
- Relationships have a `location` but no hash. The hash of a very short text, such as
  `login("1234")`, could be reversed by guessing.
- Error messages must not quote source code. URLs must not contain tokens.

## 2. Record IDs

Every record has an `id`, unique within its file. The same thing gets the same ID in
every commit, except where the table shows that a commit or run is part of the ID.
Consumers must not take IDs apart to get data from them.

| Record | ID |
|---|---|
| File | `file:<path>` |
| Entity | `entity:<sha256>`. **Unchanged** from the current extractor: path, type, qualified name, occurrence number |
| Relationship | `relationship:<sha256>` of `[type, source_entity_id, target, occurrence]`, where `target` is `target_entity_id`, or `target_name` if that is null |
| Commit | `commit:<commit hash>` |
| Issue | `issue:<provider>:<number>` |
| Pull request | `pull_request:<provider>:<number>` |
| Dependency | `dependency:<sha256>` of `[manifest path, group, package, marker]`, where `package` is `package:<ecosystem>:<name>` |
| Test | `test:<framework>:<node_id>` |
| Test mapping | `test_mapping:<sha256>` of `[test_id, entity_id, method]` |
| CI run | `ci_run:<provider>:<run_id>:<attempt>` |
| Test result | `test_result:<sha256>` of `[run_id, test_id, case_id, attempt]`, using the full `ci_run:...` ID |
| Evidence | `evidence:<sha256>` of `[kind, source name, source locator, commit_hash]` |

- **`<sha256>`** is the hash of the list written as compact JSON: UTF-8, no spaces,
  non-ASCII characters escaped, null for missing values. The extractor's `_stable_id`
  already does this.
- **`occurrence`** counts repeats in source order from 0. Two calls from `f` to `g` are
  occurrences 0 and 1. Adding an earlier repeat shifts the later ones.
- **Relationship IDs change from today.** They currently include line numbers, so they
  change when code moves.
- **Moving or renaming code** gives it a new entity ID.
- **IDs do not include the repository.** Person 3 adds it as a prefix in the graph.

### References

Person 2 refers to code only by Person 1's **entity IDs**, copied from the
`code.json` of the same commit. Relationship IDs must not be referenced, because they
change when a link is resolved differently.

Every reference must match a record in the two files. If it does not:

- and the collection it points to is `complete`, the files are rejected as inconsistent
- otherwise, the link is skipped and listed in `skipped_records` of `graph.json`

## 3. Person 1: `code.json`

Collections: `files`, `entities`, `relationships`. The graph cannot be built if any
of them is `failed` or `not_collected`.

### `files`

Every tracked file, including those that are not Python.

| Field | Type | Meaning |
|---|---|---|
| `id` | string | See section 2 |
| `file_path` | string | |
| `language` | string or null | Such as `python` |
| `category` | string | `source`, `data`, `markup`, `documentation`, `config`, `binary`, `unknown` or `ambiguous` |
| `format` | string or null | Such as `json` or `markdown` |
| `size_bytes` | integer | |
| `source_hash` | string | Hash of the whole file |
| `parse_status` | string | `ok`, `syntax_errors`, or `not_parsed` for unsupported languages |
| `parse_errors` | list | `{error_type, location}`, with type `ERROR` or `MISSING` |

If any file has `syntax_errors`, `entities` and `relationships` are `partial` and list
that file in `incomplete_paths`. Files that are `not_parsed` do not make them partial.

### `entities`

| Field | Type | Meaning |
|---|---|---|
| `id` | string | See section 2 |
| `type` | string | `module`, `class`, `function` or `method` |
| `name` | string | |
| `qualified_name` | string | Such as `auth.hash_password` |
| `parent_entity_id` | string or null | Null for modules. For convenience: `CONTAINS` relationships are the authority |
| `location` | position | |
| `source_hash` | string | Hash of the bytes in `location` |
| `attributes` | object | Depends on the type, see below |

| Attribute | On | Meaning |
|---|---|---|
| `decorators` | class, function, method | `{name, location}` objects in source order |
| `base_names` | class | Names of the base classes |
| `parameters` | function, method | `{name, kind}` objects. Kinds are `positional_or_keyword`, `var_positional` and `var_keyword` |
| `is_async`, `is_pytest_fixture`, `is_parameterized_test` | function, method | Booleans |

### `relationships`

| Field | Type | Meaning |
|---|---|---|
| `id` | string | See section 2 |
| `type` | string | `CONTAINS`, `IMPORTS`, `CALLS` or `INHERITS` |
| `source_entity_id` | string | |
| `target_entity_id` | string or null | Set only if `resolved` |
| `target_name` | string or null | Name used in the code. Imports use `module:symbol`, with leading dots if relative. Null for `CONTAINS` |
| `resolution_status` | string | `resolved`, `unresolved` or `ambiguous` |
| `candidate_entity_ids` | list of strings | Possible targets if `ambiguous`. May be empty |
| `location` | position | The import, call, base class or definition |
| `attributes` | object | Imports: `imported_module`, `imported_symbol`, `alias`, `relative_level`. Calls: `call_category`. Otherwise empty |

`IMPORTS` means an import statement in the code. Installed packages are Person 2's
`dependencies`.

### Example

`auth.py` has one function, `tests/test_auth.py` tests it, and `legacy.py` has a syntax
error. Records are shortened here. See the
[complete file](examples/code.json).

<details>
<summary>code.json</summary>

```json
{
  "schema_version": "1.0",
  "repository": "demo-auth",
  "commit_hash": "3f6adfcb41cc4d6105ef8b6fefd585e7db1fdfd8",
  "producer": {
    "component": "code",
    "name": "evomind-code-extractor",
    "version": "0.1.0",
    "generated_at": "2026-12-21T09:05:00Z"
  },
  "collections": {
    "files": {
      "collection_status": "complete",
      "collected_at": "2026-12-21T09:05:00Z",
      "incomplete_paths": null,
      "errors": [],
      "records": [
        {
          "id": "file:auth.py",
          "file_path": "auth.py",
          "language": "python",
          "category": "source",
          "format": null,
          "size_bytes": 107,
          "source_hash": "f28599e5770db52a95f0339733f769eb6cbaf4fd4c95fd0fb3d8795838942972",
          "parse_status": "ok",
          "parse_errors": []
        },
        {
          "id": "file:legacy.py",
          "file_path": "legacy.py",
          "language": "python",
          "category": "source",
          "format": null,
          "size_bytes": 22,
          "source_hash": "6b8c8a725c23dc076d9a2c185ce4e02435746bc3b4f99906d13de360e56898c7",
          "parse_status": "syntax_errors",
          "parse_errors": [
            {
              "error_type": "MISSING",
              "location": {
                "file_path": "legacy.py",
                "start_line": 0,
                "start_column": 11,
                "end_line": 0,
                "end_column": 11
              }
            }
          ]
        }
      ]
    },
    "entities": {
      "collection_status": "partial",
      "collected_at": "2026-12-21T09:05:00Z",
      "incomplete_paths": ["legacy.py"],
      "errors": [{"code": "syntax_error", "message": "File contains syntax errors", "file_path": "legacy.py"}],
      "records": [
        {
          "id": "entity:1f96109e1eda7b9c28fa3494743b01b2813d56faaae79c7441f49f4ec3a8bdf1",
          "type": "function",
          "name": "hash_password",
          "qualified_name": "auth.hash_password",
          "parent_entity_id": "entity:6d0dde1dd4ab8a5e5d94469df36aeb381a8bf829093ca1da2331f6313faceed4",
          "location": {"file_path": "auth.py", "start_line": 3, "start_column": 0, "end_line": 4, "end_column": 54},
          "source_hash": "05cf364fbc8de6099c970b34900e80519e431cfd66ef7b0417900cb552f463ee",
          "attributes": {
            "decorators": [],
            "parameters": [
              {"name": "password", "kind": "positional_or_keyword"},
              {"name": "salt", "kind": "positional_or_keyword"}
            ],
            "is_async": false,
            "is_pytest_fixture": false,
            "is_parameterized_test": false
          }
        },
        {
          "id": "entity:7f574023a462ea9132dfdab9e1f6cbd6fb072adeacb84a939ad8d7b86cfa5b84",
          "type": "module",
          "name": "test_auth",
          "qualified_name": "tests.test_auth",
          "parent_entity_id": null,
          "location": {
            "file_path": "tests/test_auth.py",
            "start_line": 0,
            "start_column": 0,
            "end_line": 5,
            "end_column": 0
          },
          "source_hash": "7f5494a28b95790d8c24a0ad80e2d078b1e7a2c98688e5103408ab2b9edba051",
          "attributes": {}
        },
        {
          "id": "entity:49a500168d9ec820b927465563f3d4d48a4404bfa9ebcc7ee1f89f085d94f355",
          "type": "function",
          "name": "test_hash_is_hex",
          "qualified_name": "tests.test_auth.test_hash_is_hex",
          "parent_entity_id": "entity:7f574023a462ea9132dfdab9e1f6cbd6fb072adeacb84a939ad8d7b86cfa5b84",
          "location": {
            "file_path": "tests/test_auth.py",
            "start_line": 3,
            "start_column": 0,
            "end_line": 4,
            "end_column": 51
          },
          "source_hash": "6128e8c3f406254c2d4ff50f1a5496fffa9d253d41e77d594b0ae88a766607c4",
          "attributes": {
            "decorators": [],
            "parameters": [],
            "is_async": false,
            "is_pytest_fixture": false,
            "is_parameterized_test": false
          }
        }
      ]
    },
    "relationships": {
      "collection_status": "partial",
      "collected_at": "2026-12-21T09:05:00Z",
      "incomplete_paths": ["legacy.py"],
      "errors": [{"code": "syntax_error", "message": "File contains syntax errors", "file_path": "legacy.py"}],
      "records": [
        {
          "id": "relationship:eb6b25486d7823d7db05d32371f7e70dd061be790d8c99c837daea61dce9e945",
          "type": "IMPORTS",
          "source_entity_id": "entity:7f574023a462ea9132dfdab9e1f6cbd6fb072adeacb84a939ad8d7b86cfa5b84",
          "target_entity_id": "entity:1f96109e1eda7b9c28fa3494743b01b2813d56faaae79c7441f49f4ec3a8bdf1",
          "target_name": "auth:hash_password",
          "resolution_status": "resolved",
          "candidate_entity_ids": [],
          "location": {
            "file_path": "tests/test_auth.py",
            "start_line": 0,
            "start_column": 0,
            "end_line": 0,
            "end_column": 30
          },
          "attributes": {
            "imported_module": "auth",
            "imported_symbol": "hash_password",
            "alias": null,
            "relative_level": 0
          }
        },
        {
          "id": "relationship:9a7d8463fad5e725c5a780e1254da177c81981a3df8455cc0b6dde093118004c",
          "type": "CALLS",
          "source_entity_id": "entity:49a500168d9ec820b927465563f3d4d48a4404bfa9ebcc7ee1f89f085d94f355",
          "target_entity_id": null,
          "target_name": "len",
          "resolution_status": "unresolved",
          "candidate_entity_ids": [],
          "location": {
            "file_path": "tests/test_auth.py",
            "start_line": 4,
            "start_column": 11,
            "end_line": 4,
            "end_column": 45
          },
          "attributes": {"call_category": "direct"}
        },
        {
          "id": "relationship:3b16ce74f5ad0ef55386c259a3033a4b675d4bef53511440cca3083c0df2bf9b",
          "type": "CALLS",
          "source_entity_id": "entity:49a500168d9ec820b927465563f3d4d48a4404bfa9ebcc7ee1f89f085d94f355",
          "target_entity_id": "entity:1f96109e1eda7b9c28fa3494743b01b2813d56faaae79c7441f49f4ec3a8bdf1",
          "target_name": "hash_password",
          "resolution_status": "resolved",
          "candidate_entity_ids": [],
          "location": {
            "file_path": "tests/test_auth.py",
            "start_line": 4,
            "start_column": 15,
            "end_line": 4,
            "end_column": 44
          },
          "attributes": {"call_category": "direct"}
        }
      ]
    }
  }
}
```

</details>

## 4. Person 2: `evidence.json`

Collections: `commits`, `issues`, `pull_requests`, `dependencies`, `tests`,
`test_mappings`, `ci_runs`, `test_results`, `evidence`.

Every record except evidence has `evidence_ids`, a list of the evidence behind it. It
may be empty, except on test mappings.

### `commits`

Commits reachable from `commit_hash`. Once stored, commits stay in the graph, so later
files only need the new ones.

| Field | Type | Meaning |
|---|---|---|
| `id` | string | See section 2 |
| `commit_hash` | string | |
| `parent_hashes` | list of strings | |
| `authored_at`, `committed_at` | timestamp | |
| `changes` | list | `{file_path, change_type, previous_path}`. Types are `added`, `modified`, `deleted` and `renamed`. `previous_path` is null unless renamed |
| `fixes_issue_ids` | list of strings | |
| `evidence_ids` | list of strings | |

Author names and emails are left out because they are personal data.

### `issues`

| Field | Type | Meaning |
|---|---|---|
| `id` | string | See section 2 |
| `provider` | string | Such as `github` |
| `number` | integer | |
| `title` | string | |
| `state` | string | `open` or `closed` |
| `created_at` | timestamp | |
| `closed_at` | timestamp or null | |
| `url` | string | |
| `evidence_ids` | list of strings | |

### `pull_requests`

| Field | Type | Meaning |
|---|---|---|
| `id` | string | See section 2 |
| `provider` | string | |
| `number` | integer | |
| `title` | string | |
| `state` | string | `open`, `closed` or `merged` |
| `created_at` | timestamp | |
| `merged_at` | timestamp or null | |
| `merge_commit_hash` | string or null | |
| `fixes_issue_ids` | list of strings | |
| `url` | string | |
| `evidence_ids` | list of strings | |

### `dependencies`

Packages declared in files such as `requirements.txt` or `pyproject.toml`. These are
not code imports: a package can be declared and never imported, and its import name can
differ from its package name.

| Field | Type | Meaning |
|---|---|---|
| `id` | string | See section 2 |
| `package` | object | `{ecosystem, name}`, such as `pypi` and `requests`. Python names are normalized: lowercase, with `-` for `_` and `.` |
| `version_specifier` | string or null | As declared, such as `>=2.31` |
| `resolved_version` | string or null | Exact version from a lock file |
| `group` | string | `runtime`, `dev`, or the name of an optional group |
| `marker` | string or null | Condition, such as `python_version < "3.11"` |
| `is_direct` | boolean | False if it is only there because another package needs it |
| `location` | position | Where it is declared |
| `evidence_ids` | list of strings | |

### `tests`

Tests that **exist**, whether or not they were run.

| Field | Type | Meaning |
|---|---|---|
| `id` | string | See section 2 |
| `framework` | string | Such as `pytest` |
| `node_id` | string | The framework's name for the test, without parameters |
| `entity_id` | string or null | Person 1's entity for the test function. Null if the test is generated |
| `is_parameterized` | boolean | |
| `markers` | list of strings | Marker names only |
| `evidence_ids` | list of strings | |

A parameterized test is one record. Its cases appear in the results. Fixtures are not
tests.

### `test_mappings`

Which code a test covers. Similar names are not enough for a mapping.

| Field | Type | Meaning |
|---|---|---|
| `id` | string | See section 2 |
| `test_id` | string | |
| `entity_id` | string | Person 1's entity for the code under test |
| `method` | string | `coverage`, `static_call` or `manual` |
| `evidence_ids` | list of strings | **At least one** |

### `ci_runs`

| Field | Type | Meaning |
|---|---|---|
| `id` | string | See section 2 |
| `provider` | string | Such as `github_actions`, or `local` for a run on someone's computer |
| `run_id` | string | The provider's ID |
| `attempt` | integer | Starts at 1 |
| `commit_hash` | string | Commit that was tested. Must equal the header's |
| `workflow` | string | |
| `status` | string | `passed`, `failed`, `cancelled` or `error` |
| `started_at` | timestamp | |
| `finished_at` | timestamp or null | |
| `url` | string or null | |
| `evidence_ids` | list of strings | |

### `test_results`

What **happened** when a test was run.

| Field | Type | Meaning |
|---|---|---|
| `id` | string | See section 2 |
| `run_id` | string | ID of the `ci_runs` record |
| `test_id` | string | |
| `case_id` | string or null | Parameter case, such as `empty-input`. Must not contain secret values |
| `attempt` | integer | Starts at 1. Higher if the test was retried in the same run |
| `outcome` | string | `passed`, `failed`, `error`, `skipped`, `xfailed` or `xpassed` |
| `duration_ms` | integer or null | |
| `failure_type` | string or null | Exception name, such as `AssertionError` |
| `evidence_ids` | list of strings | |

### `evidence`

Where a fact came from.

| Field | Type | Meaning |
|---|---|---|
| `id` | string | See section 2 |
| `kind` | string | `coverage`, `test_report`, `ci_log`, `static_analysis`, `git`, `issue_tracker` or `manual` |
| `source` | object | `{name, version, locator}`: the tool, its version or null, and where its output is found |
| `collected_at` | timestamp | When this evidence was collected |
| `content_hash` | string or null | Hash of the original report, to detect changes |
| `location` | position or null | Source position it is about, if there is one |

### Example

This continues the example above. Pull requests failed to load, so that collection is
`failed` and not an empty list. [Complete file](examples/evidence.json).

<details>
<summary>evidence.json</summary>

```json
{
  "schema_version": "1.0",
  "repository": "demo-auth",
  "commit_hash": "3f6adfcb41cc4d6105ef8b6fefd585e7db1fdfd8",
  "producer": {
    "component": "evidence",
    "name": "evomind-evidence-collector",
    "version": "0.1.0",
    "generated_at": "2026-12-21T09:30:00Z"
  },
  "collections": {
    "commits": {
      "collection_status": "complete",
      "collected_at": "2026-12-21T09:30:00Z",
      "incomplete_paths": null,
      "errors": [],
      "records": [
        {
          "id": "commit:e0575773826e22cf75a0b9a0d4ac66b5d460c47c",
          "commit_hash": "e0575773826e22cf75a0b9a0d4ac66b5d460c47c",
          "parent_hashes": [],
          "authored_at": "2026-12-20T09:00:00Z",
          "committed_at": "2026-12-20T09:00:00Z",
          "changes": [
            {"file_path": "auth.py", "change_type": "added", "previous_path": null},
            {"file_path": "requirements.txt", "change_type": "added", "previous_path": null}
          ],
          "fixes_issue_ids": [],
          "evidence_ids": []
        },
        {
          "id": "commit:3f6adfcb41cc4d6105ef8b6fefd585e7db1fdfd8",
          "commit_hash": "3f6adfcb41cc4d6105ef8b6fefd585e7db1fdfd8",
          "parent_hashes": ["e0575773826e22cf75a0b9a0d4ac66b5d460c47c"],
          "authored_at": "2026-12-21T09:00:00Z",
          "committed_at": "2026-12-21T09:00:00Z",
          "changes": [
            {"file_path": "auth.py", "change_type": "modified", "previous_path": null},
            {"file_path": "legacy.py", "change_type": "added", "previous_path": null},
            {"file_path": "tests/test_auth.py", "change_type": "added", "previous_path": null}
          ],
          "fixes_issue_ids": ["issue:github:7"],
          "evidence_ids": []
        }
      ]
    },
    "issues": {
      "collection_status": "complete",
      "collected_at": "2026-12-21T09:30:00Z",
      "incomplete_paths": null,
      "errors": [],
      "records": [
        {
          "id": "issue:github:7",
          "provider": "github",
          "number": 7,
          "title": "Replace MD5 password hashing",
          "state": "closed",
          "created_at": "2026-12-20T10:00:00Z",
          "closed_at": "2026-12-21T09:01:00Z",
          "url": "https://github.com/example/demo-auth/issues/7",
          "evidence_ids": []
        }
      ]
    },
    "pull_requests": {
      "collection_status": "failed",
      "collected_at": "2026-12-21T09:30:00Z",
      "incomplete_paths": null,
      "errors": [{"code": "rate_limited", "message": "GitHub API returned 403", "file_path": null}],
      "records": null
    },
    "dependencies": {
      "collection_status": "complete",
      "collected_at": "2026-12-21T09:30:00Z",
      "incomplete_paths": null,
      "errors": [],
      "records": [
        {
          "id": "dependency:c2a2019b57942baf654c89e0a0b247a38c0506b3bd6a8a4512af9111d625a743",
          "package": {"ecosystem": "pypi", "name": "requests"},
          "version_specifier": ">=2.31",
          "resolved_version": null,
          "group": "runtime",
          "marker": null,
          "is_direct": true,
          "location": {
            "file_path": "requirements.txt",
            "start_line": 0,
            "start_column": 0,
            "end_line": 0,
            "end_column": 14
          },
          "evidence_ids": []
        }
      ]
    },
    "tests": {
      "collection_status": "complete",
      "collected_at": "2026-12-21T09:30:00Z",
      "incomplete_paths": null,
      "errors": [],
      "records": [
        {
          "id": "test:pytest:tests/test_auth.py::test_hash_is_hex",
          "framework": "pytest",
          "node_id": "tests/test_auth.py::test_hash_is_hex",
          "entity_id": "entity:49a500168d9ec820b927465563f3d4d48a4404bfa9ebcc7ee1f89f085d94f355",
          "is_parameterized": false,
          "markers": [],
          "evidence_ids": []
        }
      ]
    },
    "test_mappings": {
      "collection_status": "complete",
      "collected_at": "2026-12-21T09:30:00Z",
      "incomplete_paths": null,
      "errors": [],
      "records": [
        {
          "id": "test_mapping:d3d207cfb24b2abe26d7854c07283ffe2b431fc58ef55316ecd65af82741e4c7",
          "test_id": "test:pytest:tests/test_auth.py::test_hash_is_hex",
          "entity_id": "entity:1f96109e1eda7b9c28fa3494743b01b2813d56faaae79c7441f49f4ec3a8bdf1",
          "method": "coverage",
          "evidence_ids": ["evidence:855baf2b967fdec8fb181f4cfecad2d6e381e1339ec6090fba6721d29f586f27"]
        }
      ]
    },
    "ci_runs": {
      "collection_status": "complete",
      "collected_at": "2026-12-21T09:30:00Z",
      "incomplete_paths": null,
      "errors": [],
      "records": [
        {
          "id": "ci_run:github_actions:812345:1",
          "provider": "github_actions",
          "run_id": "812345",
          "attempt": 1,
          "commit_hash": "3f6adfcb41cc4d6105ef8b6fefd585e7db1fdfd8",
          "workflow": "tests",
          "status": "passed",
          "started_at": "2026-12-21T09:10:00Z",
          "finished_at": "2026-12-21T09:12:00Z",
          "url": "https://github.com/example/demo-auth/actions/runs/812345",
          "evidence_ids": []
        }
      ]
    },
    "test_results": {
      "collection_status": "complete",
      "collected_at": "2026-12-21T09:30:00Z",
      "incomplete_paths": null,
      "errors": [],
      "records": [
        {
          "id": "test_result:40980a20728e28b96ed5d5b4bb98fc62d760f86859d15dbbd070cfaee0df545c",
          "run_id": "ci_run:github_actions:812345:1",
          "test_id": "test:pytest:tests/test_auth.py::test_hash_is_hex",
          "case_id": null,
          "attempt": 1,
          "outcome": "passed",
          "duration_ms": 3,
          "failure_type": null,
          "evidence_ids": ["evidence:cc0e7953900ee437c269d094155ce9989be64084af5ba39cda45f9a456ac16ed"]
        }
      ]
    },
    "evidence": {
      "collection_status": "complete",
      "collected_at": "2026-12-21T09:30:00Z",
      "incomplete_paths": null,
      "errors": [],
      "records": [
        {
          "id": "evidence:855baf2b967fdec8fb181f4cfecad2d6e381e1339ec6090fba6721d29f586f27",
          "kind": "coverage",
          "source": {"name": "coverage.py", "version": "7.6.1", "locator": "github_actions/812345/coverage.json"},
          "collected_at": "2026-12-21T09:30:00Z",
          "content_hash": "633a4de404e2d8fa58cb4bdb968837068bb23e9f7688cbf1e5ec1670992cbe26",
          "location": null
        },
        {
          "id": "evidence:cc0e7953900ee437c269d094155ce9989be64084af5ba39cda45f9a456ac16ed",
          "kind": "test_report",
          "source": {"name": "pytest", "version": "8.3.4", "locator": "github_actions/812345/junit.xml"},
          "collected_at": "2026-12-21T09:30:00Z",
          "content_hash": "858e38374a6eb4684b4c2a699405026782801826779b7959c120a0577a297feb",
          "location": null
        }
      ]
    }
  }
}
```

</details>

## 5. Person 3: conversion and `graph.json`

`GraphSnapshot`, `GraphNode` and `GraphEdge` stay as they are in
[`knowledge_graph/model.py`](../../knowledge_graph/model.py), and remain the only form
the graph store accepts. A new converter builds a snapshot from the two input files.

### Steps

1. **Check** both files against this contract, and that their headers match.
2. **Prefix** each ID with `<repository>|` to make the graph `uid`.
3. **Convert** each record using the table below.
4. **Merge** records that give the same node or edge. List properties are combined, and
   conflicting values are an error.
5. **Build** the `GraphSnapshot`, which rejects unknown types and missing endpoints.
6. **Store** it, together with the collection statuses, using the rules in section 6.

### Mapping

| Record | Becomes |
|---|---|
| `files` | `File` node, `CONTAINS` from the repository |
| `entities` | `Module`, `Class`, `Function` or `Method` node, `DEFINES` from its file |
| `relationships`, resolved | Edge of the same type |
| `relationships`, import from outside the repository | `ExternalModule` node, `IMPORTS` edge |
| `relationships`, other unresolved or ambiguous | `CandidateClaim` node, `ABOUT` edge to the source entity. Never a fact |
| `commits` | `Commit` node, `MODIFIES` to each changed file that still exists, `FIXES` to issues |
| `issues`, `pull_requests` | `Issue` and `PullRequest` nodes, `FIXES` from pull request to issue |
| `dependencies` | `Package` node, `DEPENDS_ON` from the repository |
| `tests` | `Test` node, `ABOUT` edge to its own entity |
| `test_mappings` | `TESTS` edge from test to entity |
| `ci_runs` | `CIRun` node |
| `test_results` | `OBSERVED_IN` edge from test to CI run |
| `evidence` | `Evidence` node |
| `evidence_ids` | `SUPPORTED_BY` edges if the record is a node, or the `evidence_uids` property if it is an edge |

`Package` is the only new node label. `ABOUT` is now also used for tests.

An import counts as outside the repository if it is unresolved, not relative, and its
first name does not match any Python file or folder in `files`.

### Several records, one edge

The graph has one edge per type and pair of nodes, so some records are combined:

- **Repeated relationships** share an edge. `lines` has the start lines, and `locations`
  has every exact range as `"start_line:start_column-end_line:end_column"`.
- **Dependencies** on one package share an edge with lists of version specifiers, groups
  and record IDs.
- **Test results** of one test in one run share an edge. For each case, only the last
  attempt counts. The edge has a count per outcome, the highest attempt number and the
  total duration of all attempts. Its `outcome` is the worst case, in this order:
  `error`, `failed`, `xpassed`, `passed`, `xfailed`, `skipped`.

The input files keep the full detail.

### Properties added to nodes and edges

| Property | Meaning |
|---|---|
| `collections` | Every collection the fact depends on. An edge includes those of its endpoints |
| `extractors` | Names of the producers |
| `start_column`, `end_column` | On entities, next to the existing lines |
| `locations` | On edges and claims, as described above |

### `graph.json`

The same content as `GraphSnapshot.to_dict()`, plus information about its inputs. It is
an export for inspection and later phases, not an input to Persons 1 and 2.

| Field | Type | Meaning |
|---|---|---|
| Header | | As in section 1 |
| `inputs` | list | `{producer, file_hash}` for each input file |
| `collections` | object | `{collection_status, incomplete_paths}` for every collection |
| `skipped_records` | list | `{collection, record_id, reference}` for links skipped under section 2 |
| `nodes` | list | `{uid, label, properties}` |
| `edges` | list | `{uid, type, source_uid, target_uid, properties}` |

### Example

Built from the two examples above, shortened to four nodes and three edges.
[Complete file](examples/graph.json).

<details>
<summary>graph.json</summary>

```json
{
  "schema_version": "1.0",
  "repository": "demo-auth",
  "commit_hash": "3f6adfcb41cc4d6105ef8b6fefd585e7db1fdfd8",
  "producer": {
    "component": "graph",
    "name": "evomind-knowledge-graph",
    "version": "0.1.0",
    "generated_at": "2026-12-21T09:35:00Z"
  },
  "inputs": [
    {
      "producer": {
        "component": "code",
        "name": "evomind-code-extractor",
        "version": "0.1.0",
        "generated_at": "2026-12-21T09:05:00Z"
      },
      "file_hash": "328a902dcb1e97ac82fe724a0bc2407de422618a9fdd40c8fc12efb3054bce96"
    },
    {
      "producer": {
        "component": "evidence",
        "name": "evomind-evidence-collector",
        "version": "0.1.0",
        "generated_at": "2026-12-21T09:30:00Z"
      },
      "file_hash": "954c6bd67f012fb26d0e0a19311d4a1ee91fe99494e75ea549e8f09bb0725493"
    }
  ],
  "collections": {
    "files": {"collection_status": "complete", "incomplete_paths": null},
    "entities": {"collection_status": "partial", "incomplete_paths": ["legacy.py"]},
    "relationships": {"collection_status": "partial", "incomplete_paths": ["legacy.py"]},
    "commits": {"collection_status": "complete", "incomplete_paths": null},
    "issues": {"collection_status": "complete", "incomplete_paths": null},
    "pull_requests": {"collection_status": "failed", "incomplete_paths": null},
    "dependencies": {"collection_status": "complete", "incomplete_paths": null},
    "tests": {"collection_status": "complete", "incomplete_paths": null},
    "test_mappings": {"collection_status": "complete", "incomplete_paths": null},
    "ci_runs": {"collection_status": "complete", "incomplete_paths": null},
    "test_results": {"collection_status": "complete", "incomplete_paths": null},
    "evidence": {"collection_status": "complete", "incomplete_paths": null}
  },
  "skipped_records": [],
  "nodes": [
    {
      "uid": "demo-auth|entity:1f96109e1eda7b9c28fa3494743b01b2813d56faaae79c7441f49f4ec3a8bdf1",
      "label": "Function",
      "properties": {
        "name": "hash_password",
        "qualified_name": "auth.hash_password",
        "file_path": "auth.py",
        "start_line": 3,
        "start_column": 0,
        "end_line": 4,
        "end_column": 54,
        "source_hash": "05cf364fbc8de6099c970b34900e80519e431cfd66ef7b0417900cb552f463ee",
        "decorators": [],
        "parameter_count": 2,
        "is_async": false,
        "is_pytest_fixture": false,
        "is_parameterized_test": false,
        "collections": ["entities"],
        "extractors": ["evomind-code-extractor"]
      }
    },
    {
      "uid": "demo-auth|claim:938dd49c728d8d4d21f7f008429123a02fba8c8908f16144ee2454e65a6ffd0b",
      "label": "CandidateClaim",
      "properties": {
        "claim_type": "CALLS",
        "target_name": "len",
        "status": "unresolved",
        "candidate_uids": [],
        "file_path": "tests/test_auth.py",
        "lines": [4],
        "locations": ["4:11-4:45"],
        "collections": ["relationships"],
        "extractors": ["evomind-code-extractor"]
      }
    },
    {
      "uid": "demo-auth|evidence:855baf2b967fdec8fb181f4cfecad2d6e381e1339ec6090fba6721d29f586f27",
      "label": "Evidence",
      "properties": {
        "kind": "coverage",
        "source": "coverage.py",
        "source_version": "7.6.1",
        "locator": "github_actions/812345/coverage.json",
        "collected_at": "2026-12-21T09:30:00Z",
        "content_hash": "633a4de404e2d8fa58cb4bdb968837068bb23e9f7688cbf1e5ec1670992cbe26",
        "collections": ["evidence"],
        "extractors": ["evomind-evidence-collector"]
      }
    },
    {
      "uid": "demo-auth|test:pytest:tests/test_auth.py::test_hash_is_hex",
      "label": "Test",
      "properties": {
        "name": "test_hash_is_hex",
        "node_id": "tests/test_auth.py::test_hash_is_hex",
        "framework": "pytest",
        "is_parameterized": false,
        "markers": [],
        "file_path": "tests/test_auth.py",
        "collections": ["tests"],
        "extractors": ["evomind-evidence-collector"]
      }
    }
  ],
  "edges": [
    {
      "uid": "DEPENDS_ON|demo-auth|demo-auth|package:pypi:requests",
      "type": "DEPENDS_ON",
      "source_uid": "demo-auth",
      "target_uid": "demo-auth|package:pypi:requests",
      "properties": {
        "version_specifiers": [">=2.31"],
        "groups": ["runtime"],
        "record_ids": ["dependency:c2a2019b57942baf654c89e0a0b247a38c0506b3bd6a8a4512af9111d625a743"],
        "file_path": "requirements.txt",
        "lines": [0],
        "locations": ["0:0-0:14"],
        "collections": ["dependencies"],
        "extractors": ["evomind-evidence-collector"]
      }
    },
    {
      "uid": "TESTS|demo-auth|test:pytest:tests/test_auth.py::test_hash_is_hex|demo-auth|entity:1f96109e1eda7b9c28fa3494743b01b2813d56faaae79c7441f49f4ec3a8bdf1",
      "type": "TESTS",
      "source_uid": "demo-auth|test:pytest:tests/test_auth.py::test_hash_is_hex",
      "target_uid": "demo-auth|entity:1f96109e1eda7b9c28fa3494743b01b2813d56faaae79c7441f49f4ec3a8bdf1",
      "properties": {
        "methods": ["coverage"],
        "evidence_uids": ["demo-auth|evidence:855baf2b967fdec8fb181f4cfecad2d6e381e1339ec6090fba6721d29f586f27"],
        "collections": ["entities", "test_mappings", "tests"],
        "extractors": ["evomind-evidence-collector"]
      }
    },
    {
      "uid": "OBSERVED_IN|demo-auth|test:pytest:tests/test_auth.py::test_hash_is_hex|demo-auth|ci_run:github_actions:812345:1",
      "type": "OBSERVED_IN",
      "source_uid": "demo-auth|test:pytest:tests/test_auth.py::test_hash_is_hex",
      "target_uid": "demo-auth|ci_run:github_actions:812345:1",
      "properties": {
        "outcome": "passed",
        "passed_count": 1,
        "failed_count": 0,
        "error_count": 0,
        "skipped_count": 0,
        "xfailed_count": 0,
        "xpassed_count": 0,
        "max_attempt": 1,
        "duration_ms": 3,
        "evidence_uids": ["demo-auth|evidence:cc0e7953900ee437c269d094155ce9989be64084af5ba39cda45f9a456ac16ed"],
        "collections": ["ci_runs", "test_results", "tests"],
        "extractors": ["evomind-evidence-collector"]
      }
    }
  ]
}
```

</details>

## 6. Versioning with incomplete data

The graph records from which commit until which commit each fact was valid. Today, a
fact missing from a new snapshot is closed. That is only right if we looked for it and
it was not there, so closing will depend on the collection statuses.

### Rules

When a snapshot is stored, for each open fact that is **not** in it:

1. **Close it** if every collection in its `collections` confirms it is gone.
   - `complete` confirms it.
   - `partial` confirms it if `incomplete_paths` is not null, the fact or its endpoints
     have a `file_path`, and none of those paths is listed.
   - `failed` and `not_collected` never confirm it.
2. **Otherwise keep it open and unchanged.** Its `last_seen` still points to the last
   commit where it was observed.
3. **Close an edge if either endpoint closes**, whatever the statuses, except for the
   event edges in rule 5. A deleted function
   can no longer be tested.
4. **Close a `Test` or `CandidateClaim`** if the entity its `ABOUT` edge points to closes.
5. **Never close events:** commits, issues, pull requests, CI runs, evidence, and
   `MODIFIES`, `FIXES` and `OBSERVED_IN` edges.

Facts that **are** in the snapshot are opened or updated as they are today, even if their
collection is `partial`. If the stored fact also depends on a collection that is
incomplete this time, its earlier `collections`, `extractors` and `evidence_uids` are kept
and combined with the new ones.

The `Commit` node stores the names of its incomplete collections, so a query can tell
that a fact was carried forward and not confirmed at that commit.

### Example

| Commit | `tests` | Test A | Test B | In the graph |
|---|---|---|---|---|
| 0 | `complete` | found | found | Both open |
| 1 | `failed` | – | – | Both stay open, `last_seen` 0 |
| 2 | `partial`, `incomplete_paths` null | found | – | A is updated. B stays open, `last_seen` 0 |
| 3 | `complete` | found | – | B closes with `valid_to` 3 |

B was removed somewhere between commits 1 and 3. `valid_to` is the first commit where its
absence was **confirmed**. In the same way, `valid_from` is the first commit where a fact
was **observed**.

If the function behind test B had been deleted in commit 1, and `entities` was
`complete`, B would have closed at commit 1 by rule 4.

### Results that arrive late

CI often finishes after the code was analyzed. Store the same commit again with the new
`evidence.json`, which updates it in place. This only works until a later commit is
stored.

## 7. Changes needed after agreement

**Person 1**
- Write `code.json`, without the source text that `to_dict()` includes today.
- Use the new relationship ID and add `target_name`.
- Give typed parameters such as `a: int` their name. It is currently null.
- List candidate targets for ambiguous relationships. This can come later.

**Person 2**
- Write `evidence.json`.

**Person 3**
- Write the converter, and read the two files in place of the current `--facts` format.
- Add the `Package` label and the properties in section 5.
- Change the store to follow section 6.

Once agreed, any change to this contract needs a new `schema_version`: `1.1` for added
fields or collections, `2.0` for anything removed or given a new meaning. All three
parts switch together, because files with different versions cannot be combined.

## 8. Open questions

| # | Question | For | Suggested answer |
|---|---|---|---|
| 1 | Are the Person 2 record fields right, and can they all be collected? | Person 2 | Yes, with null where a value is unavailable |
| 2 | Is a `static_call` from a test enough evidence for a mapping? | Person 2 | Yes, with `static_analysis` evidence, but prefer `coverage` |
| 3 | Can relationship IDs change to the new form? | Person 1 | Yes, nothing depends on the old ones |
| 4 | Should `files` mark generated and vendored files? The Phase 1 plan asks for it | Person 1 | Yes, but in `1.1`, once detection exists |
| 5 | Are issue and pull request titles acceptable to store? | Everyone | Yes for public repositories |
| 6 | Should CI results be accepted for commits that are no longer the latest? | Person 3 | Not in `1.0` |

## Agreement

- [ ] Person 1
- [ ] Person 2
- [ ] Person 3
