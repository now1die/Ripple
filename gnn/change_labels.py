"""Generate provenance-rich direct function-change labels from Git history."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from gnn.commit_diff import (
    ChangedFile,
    ChangedFileSide,
    CommitDiff,
    LineRange,
    extract_commit_diff,
)
from gnn.function_history import (
    CandidateMatchStatus,
    FunctionMatchCandidate,
    FunctionMatchingResult,
    HistoricalFunction,
    HistoricalExtractionStatus,
    ParsedHistoricalFile,
    match_historical_functions,
    parse_historical_source,
    read_historical_source,
)

LabelValue = Literal["positive", "negative", "unknown"]
MatchStatus = Literal["exact_match", "matched", "ambiguous", "unmatched"]


@dataclass(frozen=True)
class FunctionSourceProvenance:
    """Source identity and exact range for one side of a function label."""

    language: str
    function_type: str
    kind: str
    qualified_name: str
    file_path: str
    revision_hash: str
    entity_id: str
    signature: tuple[str, ...]
    source_range: bytes


@dataclass(frozen=True)
class MatchCandidateProvenance:
    """One scored candidate considered while matching a function."""

    function_type: str
    qualified_name: str
    file_path: str
    revision_side: Literal["parent", "target"]
    match_score: float
    match_status: CandidateMatchStatus
    reason: str
    function_provenance: FunctionSourceProvenance | None = None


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
    match_candidates: tuple[MatchCandidateProvenance, ...] = ()
    function_provenance: FunctionSourceProvenance | None = None
    parent_provenance: FunctionSourceProvenance | None = None
    target_provenance: FunctionSourceProvenance | None = None


@dataclass(frozen=True)
class LabelIssue:
    """A source or parse problem that limits label certainty."""

    file_path: str
    revision: str
    message: str


@dataclass(frozen=True)
class UnattributedChange:
    """Changed source lines not covered by an extracted function."""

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
    if function.language == "python":
        return f"{function.function_type}:{function.qualified_name}"
    return (
        f"{function.language}:{function.function_type}:{function.kind}:"
        f"{function.qualified_name}:{function.signature!r}"
    )


def _function_provenance(
    function: HistoricalFunction | None,
) -> FunctionSourceProvenance | None:
    if function is None:
        return None
    return FunctionSourceProvenance(
        language=function.language,
        function_type=function.function_type,
        kind=function.kind,
        qualified_name=function.qualified_name,
        file_path=function.file_path,
        revision_hash=function.revision,
        entity_id=function.entity.id,
        signature=function.signature,
        source_range=function.source_range,
    )


def _candidate_provenance(
    candidates: tuple[FunctionMatchCandidate, ...] = (),
) -> tuple[MatchCandidateProvenance, ...]:
    return tuple(
        MatchCandidateProvenance(
            function_type=candidate.function.function_type,
            qualified_name=candidate.function.qualified_name,
            file_path=candidate.function.file_path,
            revision_side=candidate.revision_side,
            match_score=candidate.match_score,
            match_status=candidate.match_status,
            reason=candidate.reason,
            function_provenance=_function_provenance(candidate.function),
        )
        for candidate in candidates
    )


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
    match_candidates: tuple[MatchCandidateProvenance, ...] = (),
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
        match_candidates=match_candidates,
        function_provenance=_function_provenance(function),
        parent_provenance=_function_provenance(before),
        target_provenance=_function_provenance(after),
    )


def _empty_file(
    path: str,
    revision: str,
    language: str | None = None,
    extraction_status: HistoricalExtractionStatus = "complete",
) -> ParsedHistoricalFile:
    return ParsedHistoricalFile(
        path,
        revision,
        (),
        False,
        language=language,
        extraction_status=extraction_status,
    )


def _side_issue(
    path: str,
    revision: str,
    message: str,
) -> LabelIssue:
    return LabelIssue(path, revision, message)


def _read_historical_side(
    diff: CommitDiff,
    changed_file: ChangedFile,
    side: ChangedFileSide | None,
    expected_revision: str | None,
) -> tuple[ParsedHistoricalFile, LabelIssue | None]:
    path = side.path if side is not None and side.path is not None else changed_file.path
    revision = (
        side.revision
        if side is not None and side.revision is not None
        else expected_revision
    )
    revision_text = revision or ""

    if side is None:
        parsed = _empty_file(path, revision_text, extraction_status="failed")
        return parsed, _side_issue(path, revision_text, "Changed-file side metadata is missing.")

    if side.path is None and side.detection_status == "missing":
        return _empty_file(path, revision_text, side.language), None
    if side.detection_status == "non_source":
        return _empty_file(
            path,
            revision_text,
            side.language,
            extraction_status="non_source",
        ), None

    if side.detection_status != "supported_source" or side.language is None:
        parsed = parse_historical_source(
            b"",
            path,
            revision_text,
            side.language,
            side.detection_status,
        )
        detail = side.detection_error or (
            f"Source language evidence is {side.detection_status!r}"
            + (f" for {side.language!r}." if side.language else ".")
        )
        return parsed, _side_issue(path, revision_text, detail)

    if revision is None:
        message = "A detected source side has no Git revision."
        return (
            ParsedHistoricalFile(
                path,
                revision_text,
                (),
                False,
                source_error=message,
                language=side.language,
                extraction_status="missing",
                extraction_errors=(message,),
            ),
            _side_issue(path, revision_text, message),
        )
    if side.blob_status != "available":
        message = side.blob_error or (
            f"Git source blob is {side.blob_status!r}."
        )
        return (
            ParsedHistoricalFile(
                path,
                revision_text,
                (),
                False,
                source_error=message,
                language=side.language,
                extraction_status="missing",
                extraction_errors=(message,),
            ),
            _side_issue(path, revision_text, message),
        )

    parsed = read_historical_source(
        diff.repository_path,
        revision,
        path,
        side.language,
        side.detection_status,
    )
    if parsed.complete:
        return parsed, None
    details = parsed.extraction_errors or parsed.syntax_errors
    message = parsed.source_error or "; ".join(details) or (
        f"Historical {side.language} extraction is {parsed.extraction_status}."
    )
    return parsed, _side_issue(path, revision_text, message)


def _read_sides(
    diff: CommitDiff,
    changed_files: tuple[ChangedFile, ...],
) -> tuple[
    dict[str, ParsedHistoricalFile],
    dict[str, ParsedHistoricalFile],
    tuple[LabelIssue, ...],
]:
    before_by_path: dict[str, ParsedHistoricalFile] = {}
    after_by_path: dict[str, ParsedHistoricalFile] = {}
    issues: list[LabelIssue] = []

    for changed_file in changed_files:
        before, before_issue = _read_historical_side(
            diff,
            changed_file,
            changed_file.parent_side,
            diff.parent_hash,
        )
        after, after_issue = _read_historical_side(
            diff,
            changed_file,
            changed_file.target_side,
            diff.commit_hash,
        )
        before_path = (
            changed_file.parent_side.path
            if changed_file.parent_side is not None
            and changed_file.parent_side.path is not None
            else changed_file.path
        )
        after_path = (
            changed_file.target_side.path
            if changed_file.target_side is not None
            and changed_file.target_side.path is not None
            else changed_file.path
        )
        before_by_path[before_path] = before
        after_by_path[after_path] = after
        if before_issue is not None:
            issues.append(before_issue)
        if after_issue is not None:
            issues.append(after_issue)

    return before_by_path, after_by_path, tuple(issues)


def _changed_function_ranges(
    changed_file: ChangedFile,
    parsed: ParsedHistoricalFile,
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
    before_by_path: dict[str, ParsedHistoricalFile],
    after_by_path: dict[str, ParsedHistoricalFile],
    fully_observed: bool,
    cross_language_rename_pairs: frozenset[tuple[str, str]],
) -> tuple[UnattributedChange, ...]:
    if not fully_observed:
        return ()
    changes: list[UnattributedChange] = []
    for changed_file in changed_files:
        if any(
            changed_file.path in pair
            for pair in cross_language_rename_pairs
        ):
            continue
        parent_side = changed_file.parent_side
        target_side = changed_file.target_side
        if not any(
            side is not None and side.detection_status == "supported_source"
            for side in (parent_side, target_side)
        ):
            continue
        parent_path = (
            parent_side.path
            if parent_side is not None and parent_side.path is not None
            else changed_file.path
        )
        target_path = (
            target_side.path
            if target_side is not None and target_side.path is not None
            else changed_file.path
        )
        before = before_by_path[parent_path]
        after = after_by_path[target_path]
        parent_ranges = (
            _changed_function_ranges(changed_file, before, "parent")
            if parent_side is not None
            and parent_side.detection_status == "supported_source"
            else ()
        )
        target_ranges = (
            _changed_function_ranges(changed_file, after, "target")
            if target_side is not None
            and target_side.detection_status == "supported_source"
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


def _cross_language_rename_pairs(
    changed_files: tuple[ChangedFile, ...],
) -> frozenset[tuple[str, str]]:
    parent_sides = {
        side.path: side
        for changed_file in changed_files
        if (side := changed_file.parent_side) is not None and side.path is not None
    }
    target_sides = {
        side.path: side
        for changed_file in changed_files
        if (side := changed_file.target_side) is not None and side.path is not None
    }
    pairs: set[tuple[str, str]] = set()
    for changed_file in changed_files:
        old_path = changed_file.rename_from_path
        new_path = changed_file.rename_to_path
        if old_path is None or new_path is None:
            continue
        parent = parent_sides.get(old_path)
        target = target_sides.get(new_path)
        if (
            parent is not None
            and target is not None
            and parent.language != target.language
        ):
            pairs.add((old_path, new_path))
    return frozenset(pairs)


def _same_language_rename_pairs(
    changed_files: tuple[ChangedFile, ...],
) -> frozenset[tuple[str, str]]:
    parent_sides = {
        side.path: side
        for changed_file in changed_files
        if (side := changed_file.parent_side) is not None and side.path is not None
    }
    target_sides = {
        side.path: side
        for changed_file in changed_files
        if (side := changed_file.target_side) is not None and side.path is not None
    }
    pairs: set[tuple[str, str]] = set()
    for changed_file in changed_files:
        old_path = changed_file.rename_from_path
        new_path = changed_file.rename_to_path
        if old_path is None or new_path is None:
            continue
        parent = parent_sides.get(old_path)
        target = target_sides.get(new_path)
        if (
            parent is not None
            and target is not None
            and parent.detection_status == "supported_source"
            and target.detection_status == "supported_source"
            and parent.language == target.language
        ):
            pairs.add((old_path, new_path))
    return frozenset(pairs)


def _cross_language_move_for_function(
    function: HistoricalFunction,
    revision_side: Literal["parent", "target"],
    pairs: frozenset[tuple[str, str]],
) -> tuple[str, str] | None:
    for old_path, new_path in sorted(pairs):
        if (
            revision_side == "parent" and function.file_path == old_path
        ) or (
            revision_side == "target" and function.file_path == new_path
        ):
            return old_path, new_path
    return None


def _potential_cross_language_function_ids(
    before: tuple[HistoricalFunction, ...],
    after: tuple[HistoricalFunction, ...],
) -> tuple[frozenset[int], frozenset[int]]:
    before_ids: set[int] = set()
    after_ids: set[int] = set()
    for old_function in before:
        for new_function in after:
            if (
                old_function.language != new_function.language
                and old_function.entity.name == new_function.entity.name
            ):
                before_ids.add(id(old_function))
                after_ids.add(id(new_function))
    return frozenset(before_ids), frozenset(after_ids)


def _unmatched_cross_language_function_ids(
    before: tuple[HistoricalFunction, ...],
    after: tuple[HistoricalFunction, ...],
) -> tuple[frozenset[int], frozenset[int]]:
    before_ids: set[int] = set()
    after_ids: set[int] = set()
    for old_function in before:
        for new_function in after:
            if old_function.language != new_function.language:
                before_ids.add(id(old_function))
                after_ids.add(id(new_function))
    return frozenset(before_ids), frozenset(after_ids)


def _matched_label(
    diff: CommitDiff,
    files_by_path: dict[str, ChangedFile],
    before: HistoricalFunction,
    after: HistoricalFunction,
    match_score: float | None,
    match_status: Literal["exact_match", "matched"],
    match_candidates: tuple[MatchCandidateProvenance, ...],
    fully_observed: bool,
    issues: tuple[LabelIssue, ...],
    recorded_same_language_move: bool = False,
) -> FunctionChangeLabel:
    renamed = (
        before.file_path != after.file_path
        or before.qualified_name != after.qualified_name
        or before.function_type != after.function_type
        or before.language != after.language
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
                "At least one changed source file could not be extracted completely; "
                "the candidate set is incomplete.",
                *(f"{issue.file_path}@{issue.revision}: {issue.message}" for issue in issues),
            ),
            match_candidates=match_candidates,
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
            match_candidates=match_candidates,
        )

    if (
        before.language != "python"
        and renamed
        and before.executable_fingerprint != after.executable_fingerprint
        and not recorded_same_language_move
    ):
        return _make_label(
            diff=diff,
            files_by_path=files_by_path,
            label="unknown",
            category="insufficient_match_evidence",
            function=after,
            before=before,
            after=after,
            match_score=match_score,
            match_status=match_status,
            evidence=(
                "A heuristic match changed both function identity and "
                "executable content, without a Git-recorded same-language "
                "file move; addition/deletion versus rename cannot be "
                "distinguished safely.",
            ),
            match_candidates=match_candidates,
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
            match_candidates=match_candidates,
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
            "The full changed-source candidate set parsed successfully.",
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
        match_candidates=match_candidates,
    )


def generate_function_labels(
    repository_path: str,
    commit: str,
) -> FunctionLabelResult:
    """Generate direct function labels for one ordinary Git commit.

    Only files changed by the commit are read from the parent and target Git
    objects. No checkout, repository code execution, graph export, or model
    feature construction is performed. A negative label is emitted only after
    all changed source files are available and extracted completely.
    """
    diff = extract_commit_diff(repository_path, commit)
    changed_files = diff.files
    before_by_path, after_by_path, issues = _read_sides(diff, changed_files)
    fully_observed = not issues
    files_by_path = {file.path: file for file in changed_files}
    cross_language_rename_pairs = _cross_language_rename_pairs(changed_files)
    same_language_rename_pairs = _same_language_rename_pairs(changed_files)
    before_functions = tuple(
        function
        for _, parsed in sorted(before_by_path.items())
        for function in parsed.functions
    )
    after_functions = tuple(
        function
        for _, parsed in sorted(after_by_path.items())
        for function in parsed.functions
    )
    cross_language_before = tuple(
        function
        for function in before_functions
        if _cross_language_move_for_function(
            function, "parent", cross_language_rename_pairs
        )
        is not None
    )
    cross_language_after = tuple(
        function
        for function in after_functions
        if _cross_language_move_for_function(
            function, "target", cross_language_rename_pairs
        )
        is not None
    )
    blocked_before_ids = {id(function) for function in cross_language_before}
    blocked_after_ids = {id(function) for function in cross_language_after}
    potential_cross_language_before_ids, potential_cross_language_after_ids = (
        _potential_cross_language_function_ids(
            tuple(
                function
                for function in before_functions
                if id(function) not in blocked_before_ids
            ),
            tuple(
                function
                for function in after_functions
                if id(function) not in blocked_after_ids
            ),
        )
    )
    potential_cross_language_before = tuple(
        function
        for function in before_functions
        if id(function) in potential_cross_language_before_ids
        and id(function) not in blocked_before_ids
    )
    potential_cross_language_after = tuple(
        function
        for function in after_functions
        if id(function) in potential_cross_language_after_ids
        and id(function) not in blocked_after_ids
    )
    blocked_before_ids.update(potential_cross_language_before_ids)
    blocked_after_ids.update(potential_cross_language_after_ids)
    matches: FunctionMatchingResult = match_historical_functions(
        tuple(
            function
            for function in before_functions
            if id(function) not in blocked_before_ids
        ),
        tuple(
            function
            for function in after_functions
            if id(function) not in blocked_after_ids
        ),
    )
    unmatched_cross_language_before_ids, unmatched_cross_language_after_ids = (
        _unmatched_cross_language_function_ids(
            matches.unmatched_before,
            matches.unmatched_after,
        )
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
                _candidate_provenance(match.candidates),
                fully_observed,
                issues,
                (match.before.file_path, match.after.file_path)
                in same_language_rename_pairs,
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
                match_candidates=_candidate_provenance(ambiguous.candidates),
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
                match_candidates=_candidate_provenance(ambiguous.candidates),
            )
        )

    unmatched_before = (
        *matches.unmatched_before,
        *cross_language_before,
        *potential_cross_language_before,
    )
    unmatched_after = (
        *matches.unmatched_after,
        *cross_language_after,
        *potential_cross_language_after,
    )
    for function in unmatched_before:
        cross_language_pair = _cross_language_move_for_function(
            function, "parent", cross_language_rename_pairs
        )
        possible_cross_language = (
            id(function) in potential_cross_language_before_ids
        )
        cross_language_alternative = (
            id(function) in unmatched_cross_language_before_ids
        )
        positive = (
            fully_observed
            and cross_language_pair is None
            and not possible_cross_language
            and not cross_language_alternative
        )
        if cross_language_pair is not None:
            category = "cross_language_move"
            evidence = (
                "Git records a path move across language identities "
                f"({cross_language_pair[0]} -> {cross_language_pair[1]}). "
                "No cross-language function match is inferred."
            )
        elif possible_cross_language:
            category = "possible_cross_language_move"
            evidence = (
                "A function with the same name exists in changed source "
                "under a different language; no cross-language match is "
                "inferred."
            )
        elif cross_language_alternative:
            category = "insufficient_match_evidence"
            evidence = (
                "Unmatched functions remain on both revisions in different "
                "languages; independent addition/deletion cannot be "
                "distinguished safely from a cross-language move."
            )
        elif positive:
            category = "deleted"
            evidence = (
                "The function exists in the parent snapshot and has no "
                "plausible counterpart among the fully extracted changed "
                "source files."
            )
        else:
            category = "insufficient_source"
            evidence = (
                "Incomplete changed-source evidence prevents safe "
                "addition/deletion attribution."
            )
        labels.append(
            _make_label(
                diff=diff,
                files_by_path=files_by_path,
                label="positive" if positive else "unknown",
                category=category,
                function=function,
                before=function,
                after=None,
                match_score=None,
                match_status="unmatched",
                evidence=(evidence,),
            )
        )
    for function in unmatched_after:
        cross_language_pair = _cross_language_move_for_function(
            function, "target", cross_language_rename_pairs
        )
        possible_cross_language = (
            id(function) in potential_cross_language_after_ids
        )
        cross_language_alternative = (
            id(function) in unmatched_cross_language_after_ids
        )
        positive = (
            fully_observed
            and cross_language_pair is None
            and not possible_cross_language
            and not cross_language_alternative
        )
        if cross_language_pair is not None:
            category = "cross_language_move"
            evidence = (
                "Git records a path move across language identities "
                f"({cross_language_pair[0]} -> {cross_language_pair[1]}). "
                "No cross-language function match is inferred."
            )
        elif possible_cross_language:
            category = "possible_cross_language_move"
            evidence = (
                "A function with the same name exists in changed source "
                "under a different language; no cross-language match is "
                "inferred."
            )
        elif cross_language_alternative:
            category = "insufficient_match_evidence"
            evidence = (
                "Unmatched functions remain on both revisions in different "
                "languages; independent addition/deletion cannot be "
                "distinguished safely from a cross-language move."
            )
        elif positive:
            category = "added"
            evidence = (
                "The function exists in the target snapshot and has no "
                "plausible counterpart among the fully extracted changed "
                "source files."
            )
        else:
            category = "insufficient_source"
            evidence = (
                "Incomplete changed-source evidence prevents safe "
                "addition/deletion attribution."
            )
        labels.append(
            _make_label(
                diff=diff,
                files_by_path=files_by_path,
                label="positive" if positive else "unknown",
                category=category,
                function=function,
                before=None,
                after=function,
                match_score=None,
                match_status="unmatched",
                evidence=(evidence,),
            )
        )

    labels.sort(
        key=lambda item: (
            item.file_path,
            item.function_revision_hash,
            item.function_identity,
            item.change_category,
            item.function_entity_id,
        )
    )
    unattributed = _unattributed_changes(
        changed_files,
        before_by_path,
        after_by_path,
        fully_observed,
        cross_language_rename_pairs,
    )
    return FunctionLabelResult(
        commit=diff,
        labels=tuple(labels),
        issues=issues,
        unattributed_changes=unattributed,
    )
