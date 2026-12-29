from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from gnn.change_labels import generate_function_labels
from gnn.commit_diff import MergeCommitError
from gnn.function_history import _match_score, read_historical_python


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
    _git(path, "config", "user.name", "Label Test")
    _git(path, "config", "user.email", "labels@example.invalid")
    return path


def _write(repository: Path, path: str, source: str) -> None:
    target = repository / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8", newline="")


def _commit(repository: Path, message: str) -> str:
    _git(repository, "add", "--all")
    _git(repository, "commit", "-q", "-m", message)
    return _git(repository, "rev-parse", "HEAD")


def _label_for(result, identity: str):
    return next(label for label in result.labels if label.function_identity == identity)


def test_added_and_deleted_functions_are_positive(tmp_path: Path) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.py",
        "class Previous:\n    def removed(self):\n        return 1\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "sample.py",
        "def added():\n"
        "    return sum(value * value for value in range(12))\n",
    )
    commit = _commit(repository, "replace function")

    result = generate_function_labels(str(repository), commit)

    assert _label_for(result, "method:sample.Previous.removed").label == "positive"
    assert _label_for(
        result, "method:sample.Previous.removed"
    ).change_category == "deleted"
    assert _label_for(result, "function:sample.added").label == "positive"
    assert _label_for(result, "function:sample.added").change_category == "added"
    assert result.fully_observed


def test_executable_modification_is_positive_with_changed_ranges(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "sample.py", "def calculate(value):\n    return value + 1\n")
    _commit(repository, "parent")
    _write(repository, "sample.py", "def calculate(value):\n    return value + 2\n")
    commit = _commit(repository, "modify function")

    result = generate_function_labels(str(repository), commit)
    label = _label_for(result, "function:sample.calculate")

    assert label.label == "positive"
    assert label.change_category == "executable_modified"
    assert label.commit_hash == commit
    assert label.parent_hash == result.commit.parent_hash
    assert label.parent_changed_ranges
    assert label.target_changed_ranges
    assert label.match_score == 1.0
    assert label.match_status == "exact_match"


def test_likely_rename_is_matched_across_file_paths(tmp_path: Path) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "old_module.py", "def old_name(value):\n    return value + 1\n")
    _commit(repository, "parent")
    (repository / "old_module.py").unlink()
    _write(repository, "new_module.py", "def new_name(value):\n    return value + 1\n")
    commit = _commit(repository, "rename function")

    result = generate_function_labels(str(repository), commit)

    assert len(result.labels) == 1
    label = result.labels[0]
    assert label.label == "positive"
    assert label.change_category == "renamed_only"
    assert label.match_status == "matched"
    assert label.match_score is not None
    assert label.parent_function_identity == "function:old_module.old_name"
    assert label.target_function_identity == "function:new_module.new_name"
    assert label.parent_changed_ranges
    assert label.target_changed_ranges
    selected_candidates = [
        candidate
        for candidate in label.match_candidates
        if candidate.match_status == "selected"
    ]
    assert len(selected_candidates) == 2
    assert {
        (candidate.revision_side, candidate.function_type, candidate.qualified_name)
        for candidate in selected_candidates
    } == {
        ("parent", "function", "old_module.old_name"),
        ("target", "function", "new_module.new_name"),
    }
    assert all(
        candidate.match_score == label.match_score
        for candidate in selected_candidates
    )


def test_renamed_function_with_executable_change_is_positive(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.py",
        "def old_name(value):\n"
        "    first = value + 1\n"
        "    second = first * 2\n"
        "    third = second - 3\n"
        "    fourth = third // 4\n"
        "    return fourth\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "sample.py",
        "def new_name(value):\n"
        "    first = value * 17\n"
        "    second = first + 9\n"
        "    third = second ** 2\n"
        "    fourth = third % 13\n"
        "    return abs(fourth)\n",
    )
    commit = _commit(repository, "rename and change function")

    result = generate_function_labels(str(repository), commit)

    assert len(result.labels) == 1
    assert result.labels[0].label == "positive"
    assert result.labels[0].change_category == "renamed_and_modified"
    assert result.labels[0].match_status == "matched"
    assert result.labels[0].parent_function_identity == "function:sample.old_name"


def test_rename_only_is_positive(tmp_path: Path) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "sample.py", "def old_name(value):\n    return value + 1\n")
    _commit(repository, "parent")
    _write(repository, "sample.py", "def new_name(value):\n    return value + 1\n")
    commit = _commit(repository, "rename only")

    result = generate_function_labels(str(repository), commit)

    assert len(result.labels) == 1
    label = result.labels[0]
    assert label.label == "positive"
    assert label.change_category == "renamed_only"
    assert label.match_status == "matched"
    assert label.match_score is not None
    assert label.parent_function_identity == "function:sample.old_name"
    assert label.target_function_identity == "function:sample.new_name"


def test_documentation_only_change_is_negative(tmp_path: Path) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "sample.py", 'def documented():\n    """Old text."""\n    return 1\n')
    _commit(repository, "parent")
    _write(repository, "sample.py", 'def documented():\n    """New text."""\n    return 1\n')
    commit = _commit(repository, "update documentation")

    result = generate_function_labels(str(repository), commit)
    label = _label_for(result, "function:sample.documented")

    assert label.label == "negative"
    assert label.change_category == "documentation_only"


@pytest.mark.parametrize(
    ("before_decorator", "after_decorator"),
    [
        ("", "@staticmethod\n"),
        ("@staticmethod\n", ""),
        ("@staticmethod\n", "@classmethod\n"),
    ],
    ids=("addition", "removal", "modification"),
)
def test_decorator_changes_are_positive_and_attributed(
    tmp_path: Path,
    before_decorator: str,
    after_decorator: str,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.py",
        f"{before_decorator}def operation():\n    return 1\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "sample.py",
        f"{after_decorator}def operation():\n    return 1\n",
    )
    commit = _commit(repository, "change decorator")

    result = generate_function_labels(str(repository), commit)

    assert _label_for(result, "function:sample.operation").label == "positive"
    assert _label_for(result, "function:sample.operation").change_category == (
        "executable_modified"
    )
    label = _label_for(result, "function:sample.operation")
    assert label.parent_changed_ranges
    assert label.target_changed_ranges
    assert not result.unattributed_changes


def test_multiple_functions_and_changes_outside_functions(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.py",
        "import os\n\n"
        "def changed():\n    return 1\n\n"
        "def untouched():\n    return 2\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "sample.py",
        "import sys\n\n"
        "def changed():\n    return 3\n\n"
        "def untouched():\n    return 2\n",
    )
    commit = _commit(repository, "change two regions")

    result = generate_function_labels(str(repository), commit)

    assert _label_for(result, "function:sample.changed").label == "positive"
    untouched = _label_for(result, "function:sample.untouched")
    assert untouched.label == "negative"
    assert untouched.change_category == "unchanged"
    assert result.unattributed_changes
    assert result.unattributed_changes[0].file_path == "sample.py"


def test_syntax_error_makes_source_dependent_labels_unknown(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "sample.py", "def valid():\n    return 1\n")
    _commit(repository, "parent")
    _write(repository, "sample.py", "def broken(:\n    return 2\n")
    commit = _commit(repository, "introduce syntax error")

    result = generate_function_labels(str(repository), commit)

    assert not result.fully_observed
    assert any(issue.file_path == "sample.py" for issue in result.issues)
    assert result.labels
    assert all(label.label == "unknown" for label in result.labels)


def test_ambiguous_matching_produces_unknown_labels(tmp_path: Path) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.py",
        "def cat():\n    return 1\n\n"
        "def dog():\n    return 1\n",
    )
    _commit(repository, "parent")
    _write(repository, "sample.py", "def fox():\n    return 1\n")
    commit = _commit(repository, "ambiguous rename")

    result = generate_function_labels(str(repository), commit)

    ambiguous = [label for label in result.labels if label.change_category == "ambiguous_match"]
    assert ambiguous
    assert all(label.label == "unknown" for label in ambiguous)
    assert all(label.match_status == "ambiguous" for label in ambiguous)
    assert all(label.match_score is not None for label in ambiguous)


def test_substantial_rename_with_competing_candidates_is_unknown(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    body = (
        "    first = value + 1\n"
        "    second = first * 2\n"
        "    third = second - 3\n"
        "    fourth = third // 4\n"
        "    fifth = fourth ** 2\n"
        "    sixth = fifth % 11\n"
        "    return sixth\n"
    )
    _write(repository, "sample.py", f"def old_name(value):\n{body}")
    _commit(repository, "parent")
    _write(
        repository,
        "sample.py",
        f"def candidate_one(value):\n{body}"
        f"\ndef candidate_two(value):\n{body}",
    )
    commit = _commit(repository, "ambiguous rename candidates")

    result = generate_function_labels(str(repository), commit)
    uncertain = [
        label
        for label in result.labels
        if label.change_category == "ambiguous_match"
    ]

    assert uncertain
    assert all(label.label == "unknown" for label in uncertain)
    assert all(label.match_status == "ambiguous" for label in uncertain)
    assert all(label.match_score is not None for label in uncertain)


def test_low_similarity_rename_is_ambiguous(tmp_path: Path) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.py",
        "def old_name(value):\n"
        "    first = value + 1\n"
        "    second = first * 2\n"
        "    third = second - 3\n"
        "    fourth = third // 4\n"
        "    fifth = fourth ** 2\n"
        "    sixth = fifth % 11\n"
        "    return sixth\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "sample.py",
        "def new_name(value):\n"
        "    first = value + 1\n"
        "    return first\n",
    )
    commit = _commit(repository, "low similarity rename")

    result = generate_function_labels(str(repository), commit)
    old_label = next(
        label
        for label in result.labels
        if label.parent_function_identity == "function:sample.old_name"
    )
    new_label = next(
        label
        for label in result.labels
        if label.target_function_identity == "function:sample.new_name"
    )

    assert old_label.label == new_label.label == "unknown"
    assert old_label.change_category == new_label.change_category == "ambiguous_match"
    assert old_label.match_status == new_label.match_status == "ambiguous"
    assert old_label.match_score is not None
    assert new_label.match_score is not None
    assert 0.55 < old_label.match_score < 0.72
    assert 0.55 < new_label.match_score < 0.72
    assert old_label.parent_changed_ranges
    assert new_label.target_changed_ranges
    assert all(
        label.change_category not in {"added", "deleted"}
        for label in result.labels
    )


def test_unrelated_addition_and_deletion_are_unmatched_without_scores(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "removed.py",
        "def obsolete(value):\n"
        "    return sum(value * value for value in range(17))\n",
    )
    _commit(repository, "parent")
    (repository / "removed.py").unlink()
    _write(
        repository,
        "added.py",
        "def initialize_database(connection, schema):\n"
        "    cursor = connection.cursor()\n"
        "    cursor.execute(schema)\n"
        "    return cursor.fetchall()\n",
    )
    commit = _commit(repository, "unrelated add and delete")

    result = generate_function_labels(str(repository), commit)

    deleted = next(label for label in result.labels if label.change_category == "deleted")
    added = next(label for label in result.labels if label.change_category == "added")
    assert deleted.label == added.label == "positive"
    assert deleted.match_status == added.match_status == "unmatched"
    assert deleted.match_score is added.match_score is None
    assert deleted.match_candidates == added.match_candidates == ()


def test_identical_functions_in_different_files_do_not_confuse_a_move(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    function_source = "def duplicate(value):\n    return value + 1\n"
    _write(repository, "old_module.py", function_source)
    _write(repository, "copy_module.py", function_source + "VERSION = 1\n")
    _commit(repository, "parent")
    (repository / "old_module.py").unlink()
    _write(repository, "new_module.py", function_source)
    _write(repository, "copy_module.py", function_source + "VERSION = 2\n")
    commit = _commit(repository, "move duplicate")

    result = generate_function_labels(str(repository), commit)

    moved = [
        label
        for label in result.labels
        if label.parent_function_identity
        == "function:old_module.duplicate"
    ]
    unchanged_copy = _label_for(result, "function:copy_module.duplicate")
    assert len(moved) == 1
    assert moved[0].label == "positive"
    assert moved[0].change_category == "renamed_only"
    assert moved[0].match_status == "matched"
    assert unchanged_copy.label == "negative"
    assert unchanged_copy.match_status == "exact_match"


def test_duplicate_qualified_names_remain_ambiguous_when_indistinguishable(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    duplicate_defs = (
        "def repeated(value):\n    return value + 1\n\n"
        "def repeated(value):\n    return value + 1\n"
    )
    _write(repository, "sample.py", duplicate_defs + "VERSION = 1\n")
    _commit(repository, "parent")
    _write(repository, "sample.py", duplicate_defs + "VERSION = 2\n")
    commit = _commit(repository, "update module constant")

    result = generate_function_labels(str(repository), commit)

    repeated = [
        label for label in result.labels
        if label.function_identity == "function:sample.repeated"
    ]
    assert len(repeated) == 4
    assert all(label.label == "unknown" for label in repeated)
    assert all(label.match_status == "ambiguous" for label in repeated)


def test_function_move_between_files_is_matched(tmp_path: Path) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    source = (
        "def calculate(value):\n"
        "    intermediate = value + 2\n"
        "    return intermediate * 3\n"
    )
    _write(repository, "old_module.py", source)
    _commit(repository, "parent")
    (repository / "old_module.py").unlink()
    _write(repository, "new_module.py", source)
    commit = _commit(repository, "move function")

    result = generate_function_labels(str(repository), commit)
    label = result.labels[0]

    assert len(result.labels) == 1
    assert label.label == "positive"
    assert label.change_category == "renamed_only"
    assert label.match_status == "matched"


def test_method_body_change_is_fingerprinted_and_labeled(tmp_path: Path) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.py",
        "class Worker:\n"
        "    def calculate(self, value):\n"
        "        return value + 1\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "sample.py",
        "class Worker:\n"
        "    def calculate(self, value):\n"
        "        return value + 2\n",
    )
    commit = _commit(repository, "modify method")

    result = generate_function_labels(str(repository), commit)
    label = _label_for(result, "method:sample.Worker.calculate")

    assert label.label == "positive"
    assert label.change_category == "executable_modified"
    assert label.match_status == "exact_match"
    assert label.match_score == 1.0


def test_nested_body_change_does_not_mark_outer_function_positive(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.py",
        "def outer(value):\n"
        "    def inner():\n"
        "        return value + 1\n"
        "    return inner()\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "sample.py",
        "def outer(value):\n"
        "    def inner():\n"
        "        return value + 2\n"
        "    return inner()\n",
    )
    commit = _commit(repository, "modify inner body")

    result = generate_function_labels(str(repository), commit)
    outer = _label_for(result, "function:sample.outer")
    inner = _label_for(result, "function:sample.outer.inner")

    assert inner.label == "positive"
    assert inner.change_category == "executable_modified"
    assert outer.label == "negative"
    assert outer.change_category == "non_executable_text_change"
    assert any("nested function bodies" in item for item in outer.evidence)


def test_outer_body_change_still_marks_outer_function_positive(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.py",
        "def outer(value):\n"
        "    def inner():\n"
        "        return value + 1\n"
        "    return inner() + 1\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "sample.py",
        "def outer(value):\n"
        "    def inner():\n"
        "        return value + 2\n"
        "    return inner() + 2\n",
    )
    commit = _commit(repository, "modify outer and inner")

    result = generate_function_labels(str(repository), commit)

    assert _label_for(result, "function:sample.outer").label == "positive"
    assert _label_for(result, "function:sample.outer.inner").label == "positive"


def test_outer_body_only_change_marks_outer_positive(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.py",
        "def outer(value):\n"
        "    def inner():\n"
        "        return value + 1\n"
        "    return inner() + 1\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "sample.py",
        "def outer(value):\n"
        "    def inner():\n"
        "        return value + 1\n"
        "    return inner() + 2\n",
    )
    commit = _commit(repository, "modify outer body only")

    result = generate_function_labels(str(repository), commit)
    outer = _label_for(result, "function:sample.outer")
    inner = _label_for(result, "function:sample.outer.inner")

    assert outer.label == "positive"
    assert outer.change_category == "executable_modified"
    assert outer.parent_changed_ranges
    assert outer.target_changed_ranges
    assert inner.label == "negative"
    assert inner.change_category == "unchanged"
    assert inner.parent_changed_ranges == ()
    assert inner.target_changed_ranges == ()
    assert not result.unattributed_changes


def test_partial_parse_failure_prevents_negatives_across_changed_files(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "valid.py", "def stable():\n    return 1\n")
    _write(repository, "broken.py", "def also_stable():\n    return 1\n")
    _commit(repository, "parent")
    _write(repository, "valid.py", "def stable():\n    return 2\n")
    _write(repository, "broken.py", "def malformed(:\n    return 3\n")
    commit = _commit(repository, "partial parse failure")

    result = generate_function_labels(str(repository), commit)

    assert not result.fully_observed
    assert result.issues
    assert result.labels
    assert all(label.label == "unknown" for label in result.labels)


def test_root_commit_has_no_parent_and_labels_functions_added(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "sample.py", "def initial():\n    return 1\n")
    commit = _commit(repository, "root")

    result = generate_function_labels(str(repository), commit)

    assert result.commit.is_root
    assert result.commit.parent_hash is None
    label = _label_for(result, "function:sample.initial")
    assert label.label == "positive"
    assert label.change_category == "added"
    assert label.match_status == "unmatched"
    assert label.match_score is None


def test_merge_commits_are_rejected(tmp_path: Path) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(repository, "sample.py", "def initial():\n    return 1\n")
    _commit(repository, "base")
    base_branch = _git(repository, "rev-parse", "--abbrev-ref", "HEAD")
    _git(repository, "checkout", "-q", "-b", "side")
    _write(repository, "side.py", "def side():\n    return 2\n")
    _commit(repository, "side")
    _git(repository, "checkout", "-q", base_branch)
    _write(repository, "main.py", "def main():\n    return 3\n")
    _commit(repository, "main")
    _git(repository, "merge", "--no-ff", "-q", "side", "-m", "merge side")
    merge_commit = _git(repository, "rev-parse", "HEAD")

    with pytest.raises(MergeCommitError):
        generate_function_labels(str(repository), merge_commit)


def test_ambiguous_candidates_retain_scores_and_deterministic_order(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.py",
        "def cat(value):\n"
        "    return value + 1\n\n"
        "def dog(value):\n"
        "    return value + 1\n",
    )
    parent = _commit(repository, "parent")
    _write(repository, "sample.py", "def fox(value):\n    return value + 1\n")
    commit = _commit(repository, "ambiguous candidates")

    result = generate_function_labels(str(repository), commit)
    fox = _label_for(result, "function:sample.fox")
    parent_functions = read_historical_python(
        str(repository), parent, "sample.py"
    ).functions
    target_fox = next(
        function
        for function in read_historical_python(
            str(repository), commit, "sample.py"
        ).functions
        if function.qualified_name == "sample.fox"
    )
    candidates = fox.match_candidates

    assert fox.label == "unknown"
    assert fox.match_status == "ambiguous"
    assert len(candidates) == 2
    assert all(candidate.match_status == "ambiguous" for candidate in candidates)
    assert all(candidate.revision_side == "parent" for candidate in candidates)
    assert all(candidate.reason for candidate in candidates)
    assert list(candidates) == sorted(
        candidates,
        key=lambda candidate: (
            -candidate.match_score,
            candidate.revision_side,
            candidate.file_path,
            candidate.function_type,
            candidate.qualified_name,
        ),
    )
    for candidate in candidates:
        parent_function = next(
            function
            for function in parent_functions
            if function.qualified_name == candidate.qualified_name
        )
        assert candidate.match_score == pytest.approx(
            _match_score(parent_function, target_fox)
        )

    for identity in ("function:sample.cat", "function:sample.dog"):
        label = _label_for(result, identity)
        assert label.label == "unknown"
        assert label.match_status == "ambiguous"
        assert len(label.match_candidates) == 1
        assert label.match_candidates[0].match_status == "ambiguous"
        assert label.match_candidates[0].match_score == label.match_score


def test_nested_function_ambiguity_retains_candidates_and_stays_unknown(
    tmp_path: Path,
) -> None:
    repository = _initialize_repository(tmp_path / "repo")
    _write(
        repository,
        "sample.py",
        "def outer(value):\n"
        "    def alpha(item):\n"
        "        return item + 1\n"
        "    def beta(item):\n"
        "        return item + 1\n"
        "    return alpha(value) + beta(value)\n",
    )
    _commit(repository, "parent")
    _write(
        repository,
        "sample.py",
        "def outer(value):\n"
        "    def gamma(item):\n"
        "        return item + 1\n"
        "    return gamma(value) * 2\n",
    )
    commit = _commit(repository, "rename nested functions ambiguously")

    result = generate_function_labels(str(repository), commit)
    nested_labels = [
        label
        for label in result.labels
        if label.function_identity in {
            "function:sample.outer.alpha",
            "function:sample.outer.beta",
            "function:sample.outer.gamma",
        }
    ]
    gamma = _label_for(result, "function:sample.outer.gamma")

    assert len(nested_labels) == 3
    assert all(label.label == "unknown" for label in nested_labels)
    assert all(
        label.change_category == "ambiguous_match" for label in nested_labels
    )
    assert all(label.match_status == "ambiguous" for label in nested_labels)
    assert len(gamma.match_candidates) == 2
    assert {
        candidate.qualified_name for candidate in gamma.match_candidates
    } == {"sample.outer.alpha", "sample.outer.beta"}
    assert all(
        candidate.match_status == "ambiguous"
        for candidate in gamma.match_candidates
    )
