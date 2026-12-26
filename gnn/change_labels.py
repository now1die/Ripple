"""Generate provenance-rich direct function-change labels from Git history."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from gnn.commit_diff import ChangedFile, CommitDiff, LineRange, extract_commit_diff
from gnn.function_history import (
    FunctionMatchingResult,
    HistoricalFunction,
    ParsedPythonFile,
    match_historical_functions,
    read_historical_python,
)

LabelValue = Literal["positive", "negative", "unknown"]
MatchStatus = Literal["exact_match", "matched", "ambiguous", "unmatched"]


@dataclass(frozen=True)
class FunctionChangeLabel:
    """A direct-change label with source provenance and non-probabilistic match data."""

    label: LabelValue
    change_category: str
    commit_hash: str
    parent_hash: str | None
    file_path: str
    function_identity: str
    function_entity_id: str
    function_revision_hash: str
    parent_function_identity: str | None
    target_function_identity: str | None
    parent_changed_ranges: tuple[LineRange, ...]
    target_changed_ranges: tuple[LineRange, ...]
    match_score: float | None
    match_status: MatchStatus
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class LabelIssue:
    """A source or parse problem that limits label certainty."""

    file_path: str
    revision: str
    message: str


@dataclass(frozen=True)
class UnattributedChange:
    """Changed Python lines not covered by an extracted function."""

    file_path: str
    parent_ranges: tuple[LineRange, ...]
    target_ranges: tuple[LineRange, ...]
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class FunctionLabelResult:
    """Labels and audit evidence for one ordinary Git commit."""

    commit: CommitDiff
    labels: tuple[FunctionChangeLabel, ...]
    issues: tuple[LabelIssue, ...]
    unattributed_changes: tuple[UnattributedChange, ...]

    @property
    def counts(self) -> dict[str, int]:
        return {
            value: sum(label.label == value for label in self.labels)
            for value in ("positive", "negative", "unknown")
        }

    @property
    def fully_observed(self) -> bool:
        return not self.issues


def _identity(function: HistoricalFunction) -> str:
    return f"{function.function_type}:{function.qualified_name}"


def _function_source_bounds(function: HistoricalFunction) -> tuple[int, int]:
    start = function.entity.start_line
    end = function.entity.end_line + 1
    decorators = function.entity.attributes.get("decorators", [])
    if isinstance(decorators, list):
        for decorator in decorators:
            if not isinstance(decorator, dict):
                continue
            decorator_start = decorator.get("start_line")
            decorator_end = decorator.get("end_line")
            if isinstance(decorator_start, int):
                start = min(start, decorator_start)
            if isinstance(decorator_end, int):
                end = max(end, decorator_end + 1)
    return start, end


def _range_overlaps_function(
    changed_range: LineRange,
    function: HistoricalFunction,
) -> bool:
    start, end = _function_source_bounds(function)
    if changed_range.start_line == changed_range.end_line:
        return start <= changed_range.start_line < end
    return changed_range.start_line < end and start < changed_range.end_line


def _ranges_for_function(
    function: HistoricalFunction | None,
    files_by_path: dict[str, ChangedFile],
    side: Literal["parent", "target"],
) -> tuple[LineRange, ...]:
    if function is None:
        return ()
    changed_file = files_by_path.get(function.file_path)
    if changed_file is None:
        return ()
    ranges = (
        changed_file.parent_ranges
        if side == "parent"
        else changed_file.target_ranges
    )
    return tuple(
        changed_range
        for changed_range in ranges
        if _range_overlaps_function(changed_range, function)
    )


def _make_label(
    *,
    diff: CommitDiff,
    files_by_path: dict[str, ChangedFile],
    label: LabelValue,
    category: str,
    function: HistoricalFunction,
    before: HistoricalFunction | None,
    after: HistoricalFunction | None,
    match_score: float | None,
    match_status: MatchStatus,
    evidence: tuple[str, ...],
) -> FunctionChangeLabel:
    return FunctionChangeLabel(
        label=label,
        change_category=category,
        commit_hash=diff.commit_hash,
        parent_hash=diff.parent_hash,
        file_path=function.file_path,
        function_identity=_identity(function),
        function_entity_id=function.entity.id,
        function_revision_hash=function.revision,
        parent_function_identity=_identity(before) if before else None,
        target_function_identity=_identity(after) if after else None,
        parent_changed_ranges=_ranges_for_function(
            before, files_by_path, "parent"
        ),
        target_changed_ranges=_ranges_for_function(
            after, files_by_path, "target"
        ),
        match_score=match_score,
        match_status=match_status,
        evidence=evidence,
    )


def _empty_file(path: str, revision: str) -> ParsedPythonFile:
    return ParsedPythonFile(path, revision, (), False)


def _read_sides(
    diff: CommitDiff,
    changed_files: tuple[ChangedFile, ...],
) -> tuple[
    dict[str, ParsedPythonFile],
    dict[str, ParsedPythonFile],
    tuple[LabelIssue, ...],
]:
    before_by_path: dict[str, ParsedPythonFile] = {}
    after_by_path: dict[str, ParsedPythonFile] = {}
    issues: list[LabelIssue] = []

    for changed_file in changed_files:
        if diff.parent_hash is None or changed_file.change_type == "A":
            before = _empty_file(changed_file.path, diff.parent_hash or "")
        else:
            before = read_historical_python(
                diff.repository_path, diff.parent_hash, changed_file.path
            )
        if changed_file.change_type == "D":
            after = _empty_file(changed_file.path, diff.commit_hash)
        else:
            after = read_historical_python(
                diff.repository_path, diff.commit_hash, changed_file.path
            )

        before_by_path[changed_file.path] = before
        after_by_path[changed_file.path] = after
        for parsed in (before, after):
            if parsed.source_error is not None:
                issues.append(
                    LabelIssue(parsed.file_path, parsed.revision, parsed.source_error)
                )
            elif parsed.has_syntax_error:
                detail = "; ".join(parsed.syntax_errors) or "Tree-sitter syntax error"
                issues.append(LabelIssue(parsed.file_path, parsed.revision, detail))

    return before_by_path, after_by_path, tuple(issues)


def _changed_function_ranges(
    changed_file: ChangedFile,
    parsed: ParsedPythonFile,
    side: Literal["parent", "target"],
) -> tuple[LineRange, ...]:
    changed_ranges = (
        changed_file.parent_ranges
        if side == "parent"
        else changed_file.target_ranges
    )
    return tuple(
        changed_range
        for changed_range in changed_ranges
        if not any(
            _range_overlaps_function(changed_range, function)
            for function in parsed.functions
        )
    )


def _unattributed_changes(
    changed_files: tuple[ChangedFile, ...],
    before_by_path: dict[str, ParsedPythonFile],
    after_by_path: dict[str, ParsedPythonFile],
    fully_observed: bool,
) -> tuple[UnattributedChange, ...]:
    if not fully_observed:
        return ()
    changes: list[UnattributedChange] = []
    for changed_file in changed_files:
        before = before_by_path[changed_file.path]
        after = after_by_path[changed_file.path]
        parent_ranges = (
            _changed_function_ranges(changed_file, before, "parent")
            if changed_file.change_type != "A"
            else ()
        )
        target_ranges = (
            _changed_function_ranges(changed_file, after, "target")
            if changed_file.change_type != "D"
            else ()
        )
        if parent_ranges or target_ranges:
            changes.append(
                UnattributedChange(
                    file_path=changed_file.path,
                    parent_ranges=parent_ranges,
                    target_ranges=target_ranges,
                    evidence=(
                        "Changed lines do not overlap any extracted function "
                        "on the corresponding revision.",
                    ),
                )
            )
    return tuple(changes)


def _matched_label(
    diff: CommitDiff,
    files_by_path: dict[str, ChangedFile],
    before: HistoricalFunction,
    after: HistoricalFunction,
    match_score: float | None,
    match_status: Literal["exact_match", "matched"],
    fully_observed: bool,
    issues: tuple[LabelIssue, ...],
) -> FunctionChangeLabel:
    renamed = (
        before.file_path != after.file_path
        or before.qualified_name != after.qualified_name
        or before.function_type != after.function_type
    )
    if not fully_observed:
        return _make_label(
            diff=diff,
            files_by_path=files_by_path,
            label="unknown",
            category="insufficient_source",
            function=after,
            before=before,
            after=after,
            match_score=match_score,
            match_status=match_status,
            evidence=(
                "At least one changed Python source could not be parsed or read; "
                "the candidate set is incomplete.",
                *(f"{issue.file_path}@{issue.revision}: {issue.message}" for issue in issues),
            ),
        )
    if (
        before.executable_fingerprint is None
        or after.executable_fingerprint is None
        or before.documentation_fingerprint is None
        or after.documentation_fingerprint is None
    ):
        return _make_label(
            diff=diff,
            files_by_path=files_by_path,
            label="unknown",
            category="unavailable_fingerprint",
            function=after,
            before=before,
            after=after,
            match_score=match_score,
            match_status=match_status,
            evidence=("A function fingerprint could not be computed safely.",),
        )

    if before.executable_fingerprint != after.executable_fingerprint:
        category = (
            "renamed_and_modified" if renamed else "executable_modified"
        )
        return _make_label(
            diff=diff,
            files_by_path=files_by_path,
            label="positive",
            category=category,
            function=after,
            before=before,
            after=after,
            match_score=match_score,
            match_status=match_status,
            evidence=(
                "The parsed executable AST or decorator fingerprint changed.",
                *(
                    ("The function was matched across a path or qualified-name change.",)
                    if renamed
                    else ()
                ),
            ),
        )

    if renamed:
        category = "renamed_only"
        evidence = (
            "A unique historical match changed path or qualified name.",
            "The normalized executable AST and decorators are unchanged.",
        )
    elif (
        before.documentation_fingerprint != after.documentation_fingerprint
    ):
        category = "documentation_only"
        evidence = (
            "The normalized executable AST and decorators are unchanged.",
            "Only docstrings or comments changed.",
        )
    elif before.source_range != after.source_range:
        category = "non_executable_text_change"
        evidence = (
            "The normalized executable AST and decorators are unchanged.",
            "Source bytes changed without a direct executable or documentation change; "
            "nested function bodies are fingerprinted independently.",
        )
    else:
        category = "unchanged"
        evidence = (
            "The function source and normalized executable AST are unchanged.",
            "The full changed-Python source candidate set parsed successfully.",
        )
    return _make_label(
        diff=diff,
        files_by_path=files_by_path,
        label="positive" if renamed else "negative",
        category=category,
        function=after,
        before=before,
        after=after,
        match_score=match_score,
        match_status=match_status,
        evidence=evidence,
    )


def generate_function_labels(
    repository_path: str,
    commit: str,
) -> FunctionLabelResult:
    """Generate direct Python function labels for one ordinary Git commit.

    Only files changed by the commit are read from the parent and target Git
    objects. No checkout, repository code execution, graph export, or model
    feature construction is performed. A negative label is emitted only after
    all changed Python files are available and parse without syntax errors.
    """
    diff = extract_commit_diff(repository_path, commit)
    changed_files = tuple(file for file in diff.files if file.is_python)
    before_by_path, after_by_path, issues = _read_sides(diff, changed_files)
    fully_observed = not issues
    files_by_path = {file.path: file for file in changed_files}
    before_functions = tuple(
        function
        for parsed in before_by_path.values()
        for function in parsed.functions
    )
    after_functions = tuple(
        function
        for parsed in after_by_path.values()
        for function in parsed.functions
    )
    matches: FunctionMatchingResult = match_historical_functions(
        before_functions, after_functions
    )

    labels: list[FunctionChangeLabel] = []
    for match in matches.matches:
        labels.append(
            _matched_label(
                diff,
                files_by_path,
                match.before,
                match.after,
                match.match_score,
                match.match_status,
                fully_observed,
                issues,
            )
        )

    for ambiguous in matches.ambiguous_before:
        function = ambiguous.function
        labels.append(
            _make_label(
                diff=diff,
                files_by_path=files_by_path,
                label="unknown",
                category="ambiguous_match",
                function=function,
                before=function,
                after=None,
                match_score=ambiguous.match_score,
                match_status="ambiguous",
                evidence=(
                    "Multiple plausible cross-revision matches prevent safe attribution.",
                ),
            )
        )
    for ambiguous in matches.ambiguous_after:
        function = ambiguous.function
        labels.append(
            _make_label(
                diff=diff,
                files_by_path=files_by_path,
                label="unknown",
                category="ambiguous_match",
                function=function,
                before=None,
                after=function,
                match_score=ambiguous.match_score,
                match_status="ambiguous",
                evidence=(
                    "Multiple plausible cross-revision matches prevent safe attribution.",
                ),
            )
        )

    for function in matches.unmatched_before:
        positive = fully_observed
        labels.append(
            _make_label(
                diff=diff,
                files_by_path=files_by_path,
                label="positive" if positive else "unknown",
                category="deleted" if positive else "insufficient_source",
                function=function,
                before=function,
                after=None,
                match_score=None,
                match_status="unmatched",
                evidence=(
                    "The function exists in the parent snapshot and has no "
                    "plausible counterpart among the fully parsed changed "
                    "Python files."
                    if positive
                    else "Incomplete changed-Python source prevents safe "
                    "addition/deletion attribution.",
                ),
            )
        )
    for function in matches.unmatched_after:
        positive = fully_observed
        labels.append(
            _make_label(
                diff=diff,
                files_by_path=files_by_path,
                label="positive" if positive else "unknown",
                category="added" if positive else "insufficient_source",
                function=function,
                before=None,
                after=function,
                match_score=None,
                match_status="unmatched",
                evidence=(
                    "The function exists in the target snapshot and has no "
                    "plausible counterpart among the fully parsed changed "
                    "Python files."
                    if positive
                    else "Incomplete changed-Python source prevents safe "
                    "addition/deletion attribution.",
                ),
            )
        )

    labels.sort(
        key=lambda item: (
            item.file_path,
            item.function_revision_hash,
            item.function_identity,
            item.change_category,
        )
    )
    unattributed = _unattributed_changes(
        changed_files,
        before_by_path,
        after_by_path,
        fully_observed,
    )
    return FunctionLabelResult(
        commit=diff,
        labels=tuple(labels),
        issues=issues,
        unattributed_changes=unattributed,
    )
