from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from gnn import commit_diff
from gnn.change_labels import generate_function_labels
from gnn.commit_diff import GitHistoryError
from ingestion.language_detector import LanguageDetection


def _git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ("git", "-C", str(repository), *arguments),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _initialize_repository(path: Path) -> Path:
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, "config", "user.name", "Multilanguage Label Test")
    _git(path, "config", "user.email", "multilanguage-labels@example.invalid")
    return path


def _write(repository: Path, path: str, source: str) -> None:
    target = repository / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8", newline="")


def _commit(repository: Path, message: str) -> str:
    _git(repository, "add", "--all")
    _git(repository, "commit", "-q", "-m", message)
    return _git(repository, "rev-parse", "HEAD")


@pytest.mark.parametrize(
    ("language", "path", "before", "after"),
    [
        (
            "javascript",
            "sample.js",
            "function calculate(value) { return value + 1; }\n",
            "function calculate(value) { return value + 2; }\n",
        ),
        (
            "typescript",
            "sample.ts",
            "function calculate(value: number): number { return value + 1; }\n",
            "function calculate(value: number): number { return value + 2; }\n",
        ),
        (
            "java",
            "Sample.java",
            "class Sample { int calculate(int value) { return value + 1; } }\n",
            "class Sample { int calculate(int value) { return value + 2; } }\n",
        ),
        (
            "kotlin",
            "Sample.kt",
            (
                "class Sample {\n"
                "  fun calculate(value: Int): Int {\n"
                "    return value + 1\n"
                "  }\n"
                "}\n"
            ),
            (
                "class Sample {\n"
                "  fun calculate(value: Int): Int {\n"
                "    return value + 2\n"
                "  }\n"
                "}\n"
            ),
        ),
        (
            "go",
            "sample.go",
            "package sample\nfunc calculate(value int) int { return value + 1 }\n",
            "package sample\nfunc calculate(value int) int { return value + 2 }\n",
        ),
        (
            "rust",
            "sample.rs",
            "fn calculate(value: i32) -> i32 { value + 1 }\n",
            "fn calculate(value: i32) -> i32 { value + 2 }\n",
        ),
    ],
)
def test_adapter_languages_label_executable_function_changes(
    tmp_path: Path,
    language: str,
    path: str,
    before: str,
    after: str,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, path, before)
    _commit(repository, "parent")
    _write(repository, path, after)
    commit = _commit(repository, "modify function")

    result = generate_function_labels(str(repository), commit)

    assert len(result.labels) == 1
    label = result.labels[0]
    assert label.label == "positive"
    assert label.change_category == "executable_modified"
    assert label.function_provenance is not None
    assert label.function_provenance.language == language
    assert label.function_provenance.kind
    assert label.function_provenance.signature
    assert label.function_provenance.source_range
    assert label.parent_provenance is not None
    assert label.target_provenance is not None
    assert label.parent_provenance.language == language
    assert label.target_provenance.language == language
    assert label.parent_provenance.file_path == path
    assert label.target_provenance.file_path == path


def test_javascript_addition_deletion_and_unchanged_function_are_separate(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.js",
        (
            "class Legacy { removed(value) { return value + 1; } }\n"
            "function stable(value) { return value * 11; }\n"
        ),
    )
    _commit(repository, "parent")
    _write(
        repository,
        "sample.js",
        (
            "function added(value) { return value ** 3 - 17; }\n"
            "function stable(value) { return value * 11; }\n"
        ),
    )
    commit = _commit(repository, "replace one function")

    result = generate_function_labels(str(repository), commit)

    assert len(result.labels) == 3
    removed = next(
        label for label in result.labels
        if label.function_provenance.qualified_name.endswith(".removed")
    )
    added = next(
        label for label in result.labels
        if label.function_provenance.qualified_name.endswith(".added")
    )
    stable = next(
        label for label in result.labels
        if label.function_provenance.qualified_name.endswith(".stable")
    )
    assert (removed.label, removed.change_category) == ("positive", "deleted")
    assert (added.label, added.change_category) == ("positive", "added")
    assert (stable.label, stable.change_category) == ("negative", "unchanged")


def test_typescript_function_addition_and_deletion_are_labeled(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "module.ts",
        (
            "class Legacy {\n"
            "  removed(value: number): number { return value + 1; }\n"
            "}\n"
            "function stable(value: number): number { return value * 11; }\n"
        ),
    )
    _commit(repository, "parent")
    _write(
        repository,
        "module.ts",
        (
            "function added(value: number): number { return value ** 3 - 17; }\n"
            "function stable(value: number): number { return value * 11; }\n"
        ),
    )
    commit = _commit(repository, "replace TypeScript method")

    result = generate_function_labels(str(repository), commit)

    assert len(result.labels) == 3
    assert {label.function_provenance.language for label in result.labels} == {
        "typescript"
    }
    assert {label.change_category for label in result.labels} == {
        "added",
        "deleted",
        "unchanged",
    }
    assert all(
        label.label
        == ("negative" if label.change_category == "unchanged" else "positive")
        for label in result.labels
    )


def test_heuristic_rename_and_body_change_without_file_move_stays_unknown(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.js",
        "function removed(value) { return value + 1; }\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "sample.js",
        "function added(value) { return value ** 3 - 17; }\n",
    )
    commit = _commit(repository, "replace unrelated short function")

    result = generate_function_labels(str(repository), commit)

    assert len(result.labels) == 1
    label = result.labels[0]
    assert label.label == "unknown"
    assert label.change_category == "insufficient_match_evidence"
    assert label.match_status == "matched"
    assert label.match_score is not None
    assert label.parent_provenance is not None
    assert label.target_provenance is not None
    assert label.match_candidates
    assert not any(
        item.change_category in {"added", "deleted"} for item in result.labels
    )


def test_javascript_change_does_not_label_every_function_in_the_file(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.js",
        (
            "function changed(value) { return value + 1; }\n"
            "function untouched(value) { return value * 13; }\n"
        ),
    )
    _commit(repository, "parent")
    _write(
        repository,
        "sample.js",
        (
            "function changed(value) { return value + 2; }\n"
            "function untouched(value) { return value * 13; }\n"
        ),
    )
    commit = _commit(repository, "change one function")

    result = generate_function_labels(str(repository), commit)
    changed = [
        label for label in result.labels
        if label.function_provenance is not None
        and label.function_provenance.qualified_name.endswith(".changed")
    ]
    untouched = [
        label for label in result.labels
        if label.function_provenance is not None
        and label.function_provenance.qualified_name.endswith(".untouched")
    ]

    assert len(changed) == len(untouched) == 1
    assert changed[0].label == "positive"
    assert untouched[0].label == "negative"
    assert untouched[0].change_category == "unchanged"


def test_java_overload_addition_and_removal_are_not_body_modifications(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "Sample.java",
        "class Sample { int convert(int value) { return value; } }\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "Sample.java",
        (
            "class Sample {\n"
            "  int convert(int value) { return value; }\n"
            "  String convert(String value) { return value; }\n"
            "}\n"
        ),
    )
    added_commit = _commit(repository, "add overload")

    added_result = generate_function_labels(str(repository), added_commit)
    added = [
        label
        for label in added_result.labels
        if label.function_provenance is not None
        and label.function_provenance.language == "java"
    ]
    assert len(added) == 2
    assert sum(label.change_category == "added" for label in added) == 1
    assert sum(label.change_category == "unchanged" for label in added) == 1
    added_overload = next(label for label in added if label.change_category == "added")
    unchanged_overload = next(
        label for label in added if label.change_category == "unchanged"
    )
    assert added_overload.label == "positive"
    assert "String value" in " ".join(added_overload.function_provenance.signature)
    assert "int value" in " ".join(unchanged_overload.function_provenance.signature)
    assert added_overload.function_identity != unchanged_overload.function_identity

    _write(
        repository,
        "Sample.java",
        "class Sample { int convert(int value) { return value; } }\n",
    )
    removed_commit = _commit(repository, "remove overload")
    removed_result = generate_function_labels(str(repository), removed_commit)
    removed = [
        label
        for label in removed_result.labels
        if label.function_provenance is not None
        and label.function_provenance.language == "java"
    ]
    assert len(removed) == 2
    assert sum(label.change_category == "deleted" for label in removed) == 1
    assert sum(label.change_category == "unchanged" for label in removed) == 1


def test_java_signature_change_is_a_matched_executable_modification(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "Sample.java",
        "class Sample { String convert(CharSequence value) { return value.toString(); } }\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "Sample.java",
        "class Sample { String convert(String value) { return value.toString(); } }\n",
    )
    commit = _commit(repository, "change parameter signature")

    result = generate_function_labels(str(repository), commit)

    assert len(result.labels) == 1
    label = result.labels[0]
    assert label.label == "positive"
    assert label.change_category == "executable_modified"
    assert label.match_status == "matched"
    assert label.match_score is not None
    assert label.parent_provenance.signature != label.target_provenance.signature


def test_same_language_file_move_keeps_both_paths_and_matches(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    source = "export function calculate(value) { return value * 3 + 7; }\n"
    _write(repository, "old.js", source)
    _commit(repository, "parent")
    (repository / "old.js").unlink()
    _write(repository, "new.js", source)
    commit = _commit(repository, "move file")

    result = generate_function_labels(str(repository), commit)

    assert len(result.labels) == 1
    label = result.labels[0]
    assert label.label == "positive"
    assert label.change_category == "renamed_only"
    assert label.match_status == "matched"
    assert label.parent_provenance.file_path == "old.js"
    assert label.target_provenance.file_path == "new.js"


def test_recorded_same_language_file_move_can_be_renamed_and_modified(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "old.js",
        (
            "export function calculate(value) {\n"
            "  const intermediate = value + 1;\n"
            "  return intermediate * 2;\n"
            "}\n"
            "export function helper(value) { return value + 7; }\n"
        ),
    )
    _commit(repository, "parent")
    (repository / "old.js").unlink()
    _write(
        repository,
        "new.js",
        (
            "export function calculate(value) {\n"
            "  const intermediate = value * 5;\n"
            "  return intermediate - 9;\n"
            "}\n"
            "export function helper(value) { return value + 7; }\n"
        ),
    )
    commit = _commit(repository, "move and modify file")

    result = generate_function_labels(str(repository), commit)
    calculate = next(
        label
        for label in result.labels
        if label.function_provenance.qualified_name.endswith(".calculate")
    )

    assert calculate.label == "positive"
    assert calculate.change_category == "renamed_and_modified"
    assert calculate.match_status == "matched"
    assert calculate.parent_provenance.file_path == "old.js"
    assert calculate.target_provenance.file_path == "new.js"


def test_cross_language_file_move_is_unknown_not_addition_and_deletion(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    source = "export function calculate(value) { return value * 3 + 7; }\n"
    _write(repository, "old.js", source)
    _commit(repository, "parent")
    (repository / "old.js").unlink()
    _write(repository, "new.ts", source)
    commit = _commit(repository, "move function across languages")

    result = generate_function_labels(str(repository), commit)

    assert len(result.labels) == 2
    assert all(label.label == "unknown" for label in result.labels)
    assert all(label.change_category == "cross_language_move" for label in result.labels)
    assert all(label.match_status == "unmatched" for label in result.labels)
    assert not any(label.change_category in {"added", "deleted"} for label in result.labels)
    assert {
        label.function_provenance.language for label in result.labels
    } == {"javascript", "typescript"}
    assert all(
        "No cross-language function match is inferred."
        in " ".join(label.evidence)
        for label in result.labels
    )


def test_possible_cross_language_move_without_git_rename_is_still_unknown(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "old.js",
        (
            "function transform(value) {\n"
            "  const first = value + 1;\n"
            "  const second = first * 2;\n"
            "  const third = second - 3;\n"
            "  return third;\n"
            "}\n"
        ),
    )
    _commit(repository, "parent")
    (repository / "old.js").unlink()
    _write(
        repository,
        "new.ts",
        (
            "export function transform(values: number[]) {\n"
            "  const lookup = new Map<number, number>();\n"
            "  values.forEach((value, index) => lookup.set(index, value * 19));\n"
            "  return Array.from(lookup.values()).reduce((sum, value) => sum + value, 0);\n"
            "}\n"
        ),
    )
    commit = _commit(repository, "rewrite function in another language")

    result = generate_function_labels(str(repository), commit)

    assert not any(
        file.rename_from_path or file.rename_to_path for file in result.commit.files
    )
    assert len(result.labels) == 2
    assert all(label.label == "unknown" for label in result.labels)
    assert all(
        label.change_category == "possible_cross_language_move"
        for label in result.labels
    )
    assert not any(
        label.change_category in {"added", "deleted"} for label in result.labels
    )


def test_differently_named_cross_language_unmatched_functions_are_not_add_delete(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "old.js",
        (
            "function serialize(value) {\n"
            "  const encoded = String(value);\n"
            "  return encoded.split('').reverse().join('');\n"
            "}\n"
        ),
    )
    _commit(repository, "parent")
    (repository / "old.js").unlink()
    _write(
        repository,
        "new.ts",
        (
            "export function buildIndex(records: number[]) {\n"
            "  const buckets = new Map<number, number[]>();\n"
            "  records.forEach((record, position) => {\n"
            "    buckets.set(record, [...(buckets.get(record) ?? []), position]);\n"
            "  });\n"
            "  return buckets;\n"
            "}\n"
        ),
    )
    commit = _commit(repository, "replace source across languages")

    result = generate_function_labels(str(repository), commit)

    assert len(result.labels) == 2
    assert all(label.label == "unknown" for label in result.labels)
    assert all(
        label.change_category == "insufficient_match_evidence"
        for label in result.labels
    )
    assert not any(
        label.change_category in {"added", "deleted"} for label in result.labels
    )


def test_mixed_language_commit_labels_each_language_from_its_own_source(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "module.py", "def python_change():\n    return 1\n")
    _write(repository, "module.ts", "function tsChange() { return 1; }\n")
    _commit(repository, "parent")
    _write(repository, "module.py", "def python_change():\n    return 2\n")
    _write(repository, "module.ts", "function tsChange() { return 2; }\n")
    commit = _commit(repository, "mixed language changes")

    result = generate_function_labels(str(repository), commit)

    assert {label.function_provenance.language for label in result.labels} == {
        "python",
        "typescript",
    }
    assert all(label.label == "positive" for label in result.labels)


def test_ambiguous_language_file_makes_source_dependent_labels_unknown(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "module.py", "def calculate():\n    return 1\n")
    _write(repository, "public.h", "static inline int value(void) { return 1; }\n")
    _commit(repository, "parent")
    _write(repository, "module.py", "def calculate():\n    return 2\n")
    _write(repository, "public.h", "static inline int value(void) { return 2; }\n")
    commit = _commit(repository, "change Python and ambiguous header")

    result = generate_function_labels(str(repository), commit)

    assert not result.fully_observed
    assert any("ambiguous_language" in issue.message for issue in result.issues)
    assert result.labels
    assert all(label.label == "unknown" for label in result.labels)


def test_unsupported_source_language_propagates_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "module.py", "def calculate():\n    return 1\n")
    _write(repository, "module.f90", "program sample\nend program sample\n")
    _commit(repository, "parent")
    _write(repository, "module.py", "def calculate():\n    return 2\n")
    _write(repository, "module.f90", "program sample\nprint *, 2\nend program sample\n")
    commit = _commit(repository, "change supported and unsupported source")
    original_detect = commit_diff.detect_language

    def detect(path):
        if str(path).endswith(".f90"):
            return LanguageDetection("fortran", "source")
        return original_detect(path)

    monkeypatch.setattr(commit_diff, "detect_language", detect)
    result = generate_function_labels(str(repository), commit)

    assert not result.fully_observed
    assert any("unsupported_language" in issue.message for issue in result.issues)
    assert result.labels
    assert all(label.label == "unknown" for label in result.labels)


def test_partial_parse_failure_prevents_confident_negative_labels(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "module.py", "def calculate():\n    return 1\n")
    _write(repository, "broken.js", "function stable() { return 1; }\n")
    _commit(repository, "parent")
    _write(repository, "module.py", "def calculate():\n    return 2\n")
    _write(
        repository,
        "broken.js",
        "function stable() { return 1; }\nfunction malformed( {\n",
    )
    commit = _commit(repository, "partial JavaScript parse")

    result = generate_function_labels(str(repository), commit)

    assert not result.fully_observed
    assert result.issues
    assert result.labels
    assert all(label.label == "unknown" for label in result.labels)


def test_missing_changed_source_blob_prevents_confident_labels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "module.js", "function stable() { return 1; }\n")
    parent = _commit(repository, "parent")
    parent_blob_oid = _git(repository, "rev-parse", f"{parent}:module.js")
    _write(repository, "module.js", "function stable() { return 2; }\n")
    commit = _commit(repository, "modify JavaScript")
    original_git_bytes = commit_diff._git_bytes

    def fail_parent_blob(root: Path, *arguments: str) -> bytes:
        if (
            arguments[:2] == ("cat-file", "-t")
            and arguments[-1] == parent_blob_oid
        ):
            raise GitHistoryError("parent blob unavailable for test")
        return original_git_bytes(root, *arguments)

    monkeypatch.setattr(commit_diff, "_git_bytes", fail_parent_blob)
    result = generate_function_labels(str(repository), commit)

    assert not result.fully_observed
    assert any("parent blob unavailable" in issue.message for issue in result.issues)
    assert result.labels
    assert all(label.label == "unknown" for label in result.labels)


def test_duplicate_qualified_names_keep_ambiguous_candidate_provenance(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "Sample.java",
        (
            "class Sample {\n"
            "  int convert(int value) { return value + 1; }\n"
            "  int convert(int value) { return value + 1; }\n"
            "}\n"
        ),
    )
    _commit(repository, "parent")
    _write(
        repository,
        "Sample.java",
        (
            "class Sample {\n"
            "  int convert(int value) { return value + 2; }\n"
            "  int convert(int value) { return value + 2; }\n"
            "}\n"
        ),
    )
    commit = _commit(repository, "modify duplicate methods")

    result = generate_function_labels(str(repository), commit)
    ambiguous = [label for label in result.labels if label.match_status == "ambiguous"]

    assert ambiguous
    assert all(label.label == "unknown" for label in ambiguous)
    assert all(label.match_candidates for label in ambiguous)
    assert all(
        candidate.function_provenance is not None
        and candidate.function_provenance.language == "java"
        and candidate.function_provenance.kind
        and candidate.function_provenance.signature
        and candidate.function_provenance.source_range
        for label in ambiguous
        for candidate in label.match_candidates
    )


def test_output_order_is_deterministic(tmp_path: Path) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "module.ts",
        "function zeta(value: number) { return value + 1; }\n",
    )
    _write(
        repository,
        "module.py",
        "def alpha(value):\n    return value + 1\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "module.ts",
        "function zeta(value: number) { return value + 2; }\n",
    )
    _write(
        repository,
        "module.py",
        "def alpha(value):\n    return value + 2\n",
    )
    commit = _commit(repository, "modify two languages")

    first = generate_function_labels(str(repository), commit)
    second = generate_function_labels(str(repository), commit)

    assert first.labels == second.labels
