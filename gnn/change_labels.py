"""Generate provenance-rich direct function-change labels from Git history."""

from __future__ import annotations

import ast
import io
import symtable
import tokenize
from dataclasses import dataclass, replace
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
class FunctionDependencyEvidence:
    """Provenance for a dependency-based function label decision."""

    dependency_name: str
    dependency_kind: Literal["direct_call", "reference"]
    changed_function_provenance: tuple[FunctionSourceProvenance, ...]
    dependent_function_provenance: FunctionSourceProvenance
    source_revision: str
    disposition: Literal["affected", "uncertain"]
    reason: str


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
    dependency_evidence: tuple[FunctionDependencyEvidence, ...] = ()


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
class _ModuleContext:
    changed_bindings: frozenset[str]
    changed_functions: tuple["_ModuleFunctionBinding", ...]
    uncertainty_reasons: tuple[str, ...]


@dataclass(frozen=True)
class _ModuleFunctionDefinition:
    fingerprint: str
    function: HistoricalFunction | None


@dataclass(frozen=True)
class _ModuleFunctionBinding:
    name: str
    source_name: str
    source_names: tuple[str, ...]
    parent_provenance: tuple[FunctionSourceProvenance, ...]
    target_provenance: tuple[FunctionSourceProvenance, ...]
    ambiguous: bool


@dataclass(frozen=True)
class _ModuleFunctionAlias:
    source_names: tuple[str, ...]
    ambiguous: bool


@dataclass(frozen=True)
class _ResolvedImport:
    local_name: str
    module_name: str
    module_path: str | None
    candidate_paths: tuple[str, ...]
    imported_name: str | None
    access_prefix: tuple[str, ...] = ()
    module_suffix: tuple[str, ...] = ()
    ambiguous: bool = False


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


def _statement_overlaps_ranges(
    statement: ast.stmt,
    ranges: tuple[LineRange, ...],
) -> bool:
    start = getattr(statement, "lineno", 1) - 1
    end = getattr(statement, "end_lineno", start + 1)
    return any(
        start <= changed_range.start_line < end
        if changed_range.start_line == changed_range.end_line
        else changed_range.start_line < end and start < changed_range.end_line
        for changed_range in ranges
    )


def _simple_target_names(target: ast.expr) -> set[str] | None:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for item in target.elts:
            item_names = _simple_target_names(item)
            if item_names is None:
                return None
            names.update(item_names)
        return names
    return None


def _static_module_expression(node: ast.AST) -> bool:
    return not any(
        isinstance(
            child,
            (
                ast.Call,
                ast.Await,
                ast.Yield,
                ast.YieldFrom,
                ast.Attribute,
                ast.Subscript,
                ast.NamedExpr,
            ),
        )
        for child in ast.walk(node)
    )


def _module_statement_bindings(
    statement: ast.stmt,
) -> tuple[set[str] | None, str | None]:
    if isinstance(statement, ast.Import):
        return {
            alias.asname or alias.name.partition(".")[0]
            for alias in statement.names
        }, None
    if isinstance(statement, ast.ImportFrom):
        if any(alias.name == "*" for alias in statement.names):
            return None, "A changed star import has an unresolved module namespace."
        return {
            alias.asname or alias.name for alias in statement.names
        }, None
    if isinstance(statement, ast.Assign):
        targets = statement.targets
        value = statement.value
        expressions = (value,)
    elif isinstance(statement, ast.AnnAssign):
        targets = [statement.target]
        value = statement.value
        expressions = (value,)
    elif isinstance(statement, ast.AugAssign):
        targets = [statement.target]
        value = statement.value
        expressions = (value,)
    elif isinstance(statement, ast.Delete):
        targets = statement.targets
        value = None
        expressions = ()
    elif isinstance(statement, ast.Expr) and isinstance(
        statement.value, ast.Constant
    ) and isinstance(statement.value.value, str):
        return set(), None
    elif isinstance(statement, ast.Pass):
        return set(), None
    else:
        return None, (
            f"Changed module-level {type(statement).__name__} statements "
            "may have effects that cannot be attributed to specific bindings."
        )

    names: set[str] = set()
    for target in targets:
        target_names = _simple_target_names(target)
        if target_names is None:
            return None, (
                "A changed module-level assignment has a dynamic or "
                "attribute-based target."
            )
        names.update(target_names)
    for expression in expressions:
        if expression is not None and not _static_module_expression(expression):
            return None, (
                "A changed module-level assignment evaluates a call or "
                "dynamic attribute/subscript expression."
            )
    return names, None


def _module_context_side(
    parsed: ParsedHistoricalFile,
    ranges: tuple[LineRange, ...],
) -> tuple[
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
    frozenset[str],
    tuple[str, ...],
    dict[str, tuple[_ModuleFunctionDefinition, ...]],
]:
    source = parsed.source
    if source is None:
        return (
            {},
            {},
            frozenset(),
            ("Historical source bytes are unavailable.",),
            {},
        )
    try:
        tree = ast.parse(source)
    except (SyntaxError, TypeError, ValueError) as error:
        return (
            {},
            {},
            frozenset(),
            (f"Python AST parsing failed: {type(error).__name__}: {error}.",),
            {},
        )

    bindings: dict[str, list[str]] = {}
    annotations: dict[str, list[str]] = {}
    dynamic_annotations: set[str] = set()
    module_functions: dict[str, list[_ModuleFunctionDefinition]] = {}
    uncertainty: list[str] = []
    for statement in tree.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            matching_functions = [
                function
                for function in parsed.functions
                if function.function_type == "function"
                and function.entity.name == statement.name
                and function.entity.start_line + 1 == statement.lineno
            ]
            function = (
                matching_functions[0]
                if len(matching_functions) == 1
                else None
            )
            fingerprint = (
                function.executable_fingerprint
                if function is not None
                and function.executable_fingerprint is not None
                else ast.dump(statement, include_attributes=False)
            )
            if function is None or function.executable_fingerprint is None:
                uncertainty.append(
                    "A module-level function definition could not be "
                    "uniquely fingerprinted with historical provenance."
                )
            module_functions.setdefault(statement.name, []).append(
                _ModuleFunctionDefinition(fingerprint, function)
            )
            continue
        if not _statement_overlaps_ranges(statement, ranges):
            continue
        if isinstance(statement, ast.ClassDef):
            uncertainty.append(
                "Changed class-scope statements cannot be resolved as "
                "module-level bindings."
            )
            continue
        names, reason = _module_statement_bindings(statement)
        if reason is not None:
            uncertainty.append(reason)
        if names is None:
            continue
        fingerprint = ast.dump(statement, include_attributes=False)
        for name in names:
            bindings.setdefault(name, []).append(fingerprint)
        if isinstance(statement, ast.AnnAssign):
            annotation = ast.dump(statement.annotation, include_attributes=False)
            for name in names:
                annotations.setdefault(name, []).append(annotation)
            if not _static_module_expression(statement.annotation):
                dynamic_annotations.update(names)
    return (
        {name: tuple(sorted(values)) for name, values in bindings.items()},
        {name: tuple(sorted(values)) for name, values in annotations.items()},
        frozenset(dynamic_annotations),
        tuple(dict.fromkeys(uncertainty)),
        {name: tuple(values) for name, values in module_functions.items()},
    )


def _module_function_aliases(
    parsed: ParsedHistoricalFile,
    function_definitions: dict[str, tuple[_ModuleFunctionDefinition, ...]],
    changed_function_names: frozenset[str],
) -> dict[str, _ModuleFunctionAlias]:
    if parsed.source is None or not changed_function_names:
        return {}
    try:
        tree = ast.parse(parsed.source)
    except (SyntaxError, TypeError, ValueError):
        return {}

    module_bindings: dict[str, list[tuple[str | None, int]]] = {}
    for statement in tree.body:
        line = getattr(statement, "lineno", 1)
        if isinstance(
            statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            module_bindings.setdefault(statement.name, []).append((None, line))
        elif isinstance(statement, ast.Import):
            for alias in statement.names:
                name = alias.asname or alias.name.partition(".")[0]
                module_bindings.setdefault(name, []).append((None, line))
        elif isinstance(statement, ast.ImportFrom):
            for alias in statement.names:
                if alias.name != "*":
                    name = alias.asname or alias.name
                    module_bindings.setdefault(name, []).append((None, line))
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = (
                statement.targets
                if isinstance(statement, ast.Assign)
                else [statement.target]
            )
            value = statement.value
            target_names: set[str] = set()
            for target in targets:
                names = _simple_target_names(target)
                if names is None:
                    return {}
                target_names.update(names)
            alias_target = (
                value.id
                if len(target_names) == 1
                and isinstance(value, ast.Name)
                else None
            )
            for name in target_names:
                module_bindings.setdefault(name, []).append(
                    (alias_target, line)
                )
        elif isinstance(statement, ast.AugAssign):
            names = _simple_target_names(statement.target)
            if names is None:
                continue
            for name in names:
                module_bindings.setdefault(name, []).append((None, line))
        elif isinstance(statement, ast.Delete):
            for target in statement.targets:
                names = _simple_target_names(target)
                if names is None:
                    continue
                for name in names:
                    module_bindings.setdefault(name, []).append((None, line))
        elif isinstance(statement, ast.Pass) or (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            continue

    aliases: dict[str, _ModuleFunctionAlias] = {}
    for alias, events in module_bindings.items():
        source_names = {
            target
            for target, alias_line in events
            if target in changed_function_names
            and (
                (definitions := function_definitions.get(target, ()))
                and len(definitions) == 1
                and definitions[0].function is not None
                and definitions[0].function.entity.start_line + 1 < alias_line
            )
        }
        if source_names:
            aliases[alias] = _ModuleFunctionAlias(
                source_names=tuple(sorted(source_names)),
                ambiguous=(
                    len(events) != 1
                    or len(source_names) != 1
                    or any(
                        target not in source_names
                        for target, _ in events
                    )
                ),
            )
    return aliases


def _module_context(
    changed_file: ChangedFile,
    before: ParsedHistoricalFile,
    after: ParsedHistoricalFile,
) -> _ModuleContext:
    parent_ranges = (
        _changed_function_ranges(changed_file, before, "parent")
        if changed_file.parent_side is not None
        and changed_file.parent_side.detection_status == "supported_source"
        else ()
    )
    target_ranges = (
        _changed_function_ranges(changed_file, after, "target")
        if changed_file.target_side is not None
        and changed_file.target_side.detection_status == "supported_source"
        else ()
    )
    if (
        before.language != "python"
        or after.language != "python"
    ):
        if not parent_ranges and not target_ranges:
            return _ModuleContext(frozenset(), (), ())
        return _ModuleContext(
            frozenset(),
            (),
            ("Changed non-Python module context is not statically analyzed.",),
        )
    if (
        not parent_ranges
        and not target_ranges
        and not changed_file.parent_ranges
        and not changed_file.target_ranges
    ):
        return _ModuleContext(frozenset(), (), ())

    (
        before_bindings,
        before_annotations,
        before_dynamic_annotations,
        before_reasons,
        before_function_definitions,
    ) = _module_context_side(before, parent_ranges)
    (
        after_bindings,
        after_annotations,
        after_dynamic_annotations,
        after_reasons,
        after_function_definitions,
    ) = _module_context_side(after, target_ranges)
    changed_function_names = frozenset(
        name
        for name in before_function_definitions.keys()
        | after_function_definitions.keys()
        if tuple(
            definition.fingerprint
            for definition in before_function_definitions.get(name, ())
        )
        != tuple(
            definition.fingerprint
            for definition in after_function_definitions.get(name, ())
        )
    )
    changed_assignment_bindings = {
        name
        for name in before_bindings.keys() | after_bindings.keys()
        if before_bindings.get(name) != after_bindings.get(name)
    }
    module_function_bindings: dict[str, _ModuleFunctionBinding] = {}
    for name in changed_function_names:
        before_definitions = before_function_definitions.get(name, ())
        after_definitions = after_function_definitions.get(name, ())
        before_provenance = tuple(
            provenance
            for definition in before_definitions
            if (
                provenance := _function_provenance(definition.function)
            )
            is not None
        )
        after_provenance = tuple(
            provenance
            for definition in after_definitions
            if (
                provenance := _function_provenance(definition.function)
            )
            is not None
        )
        ambiguous = (
            len(before_definitions) > 1
            or len(after_definitions) > 1
            or len(before_provenance) != len(before_definitions)
            or len(after_provenance) != len(after_definitions)
        )
        if ambiguous:
            before_reasons = (
                *before_reasons,
                f"Changed module-level function {name!r} has ambiguous or "
                "incomplete definition provenance.",
            )
        module_function_bindings[name] = _ModuleFunctionBinding(
            name=name,
            source_name=name,
            source_names=(name,),
            parent_provenance=before_provenance,
            target_provenance=after_provenance,
            ambiguous=ambiguous,
        )

    before_aliases = _module_function_aliases(
        before, before_function_definitions, changed_function_names
    )
    after_aliases = _module_function_aliases(
        after, after_function_definitions, changed_function_names
    )
    alias_names = before_aliases.keys() | after_aliases.keys()
    for alias in alias_names:
        alias_bindings = tuple(
            binding
            for binding in (before_aliases.get(alias), after_aliases.get(alias))
            if binding is not None
        )
        targets = {
            target
            for binding in alias_bindings
            for target in binding.source_names
            if target in module_function_bindings
        }
        if alias in module_function_bindings or not targets:
            continue
        source_bindings = tuple(
            module_function_bindings[target] for target in sorted(targets)
        )
        module_function_bindings[alias] = _ModuleFunctionBinding(
            name=alias,
            source_name=source_bindings[0].source_name,
            source_names=tuple(sorted(targets)),
            parent_provenance=tuple(
                dict.fromkeys(
                    provenance
                    for binding in source_bindings
                    for provenance in binding.parent_provenance
                )
            ),
            target_provenance=tuple(
                dict.fromkeys(
                    provenance
                    for binding in source_bindings
                    for provenance in binding.target_provenance
                )
            ),
            ambiguous=(
                len(targets) != 1
                or any(binding.ambiguous for binding in source_bindings)
                or any(binding.ambiguous for binding in alias_bindings)
            ),
        )

    changed_bindings = frozenset(
        changed_assignment_bindings
        | set(changed_function_names)
        | set(module_function_bindings)
    )
    changed_annotations = {
        name
        for name in before_annotations.keys() | after_annotations.keys()
        if before_annotations.get(name) != after_annotations.get(name)
    }
    if changed_annotations & (
        before_dynamic_annotations | after_dynamic_annotations
    ):
        before_reasons = (
            *before_reasons,
            "A changed module-level annotation has dynamic evaluation.",
        )
    return _ModuleContext(
        changed_bindings,
        tuple(module_function_bindings[name] for name in sorted(module_function_bindings)),
        tuple(dict.fromkeys((*before_reasons, *after_reasons))),
    )


def _global_dependencies(
    parsed: ParsedHistoricalFile,
    function: HistoricalFunction,
    *,
    include_nested: bool = True,
) -> tuple[frozenset[str] | None, bool]:
    source = parsed.source
    if source is None:
        return None, False
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(source).readline)
        text = source.decode(encoding)
        module = symtable.symtable(text, parsed.file_path, "exec")
    except (SyntaxError, UnicodeError, LookupError, ValueError) as error:
        return None, False

    matching_tables: list[symtable.SymbolTable] = []

    def find_tables(table: symtable.SymbolTable) -> None:
        if (
            table.get_type() == "function"
            and table.get_name() == function.entity.name
            and table.get_lineno() == function.entity.start_line + 1
        ):
            matching_tables.append(table)
        for child in table.get_children():
            find_tables(child)

    find_tables(module)
    if len(matching_tables) != 1:
        return None, False

    dependencies: set[str] = set()
    dynamic_lookup = False

    def collect(table: symtable.SymbolTable) -> None:
        nonlocal dynamic_lookup
        for symbol in table.get_symbols():
            if symbol.is_global() and symbol.is_referenced():
                dependencies.add(symbol.get_name())
                if symbol.get_name() in {"eval", "exec", "globals"}:
                    dynamic_lookup = True
        if include_nested:
            for child in table.get_children():
                collect(child)

    collect(matching_tables[0])
    return frozenset(dependencies), dynamic_lookup


def _global_function_calls(
    parsed: ParsedHistoricalFile,
    function: HistoricalFunction,
    names: frozenset[str],
) -> frozenset[str] | None:
    source = parsed.source
    if source is None:
        return None
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(source).readline)
        text = source.decode(encoding)
        module = ast.parse(text)
        symbol_table = symtable.symtable(text, parsed.file_path, "exec")
    except (SyntaxError, UnicodeError, LookupError, ValueError) as error:
        return None

    matching_nodes = [
        node
        for node in ast.walk(module)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function.entity.name
        and node.lineno == function.entity.start_line + 1
    ]
    matching_tables: list[symtable.SymbolTable] = []

    def find_tables(table: symtable.SymbolTable) -> None:
        if (
            table.get_type() == "function"
            and table.get_name() == function.entity.name
            and table.get_lineno() == function.entity.start_line + 1
        ):
            matching_tables.append(table)
        for child in table.get_children():
            find_tables(child)

    find_tables(symbol_table)
    if len(matching_nodes) != 1 or len(matching_tables) != 1:
        return None

    function_node = matching_nodes[0]
    function_table = matching_tables[0]
    calls: set[str] = set()

    class DirectCallVisitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            if node is function_node:
                self.generic_visit(node)
                return
            for decorator in node.decorator_list:
                self.visit(decorator)
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default is not None:
                    self.visit(default)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            if node is function_node:
                self.generic_visit(node)
                return
            for decorator in node.decorator_list:
                self.visit(decorator)
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default is not None:
                    self.visit(default)

        def visit_Lambda(self, node: ast.Lambda) -> None:
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default is not None:
                    self.visit(default)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            for decorator in node.decorator_list:
                self.visit(decorator)
            for base in node.bases:
                self.visit(base)
            for keyword in node.keywords:
                self.visit(keyword.value)

        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Name) and node.func.id in names:
                try:
                    symbol = function_table.lookup(node.func.id)
                except KeyError:
                    symbol = None
                if symbol is not None and symbol.is_global():
                    calls.add(node.func.id)
            self.generic_visit(node)

    DirectCallVisitor().visit(function_node)
    return frozenset(calls)


def _python_module_name(path: str) -> str | None:
    normalized = path.replace("\\", "/")
    if not normalized.endswith(".py"):
        return None
    parts = normalized[:-3].split("/")
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) or None


def _resolve_import_module(
    module_name: str,
    level: int,
    caller_path: str,
    available_paths: tuple[str, ...],
) -> tuple[str | None, tuple[str, ...], bool]:
    requested = module_name
    if level:
        caller_module = _python_module_name(caller_path)
        if caller_module is None:
            return None, (), True
        caller_parts = caller_module.split(".")
        if not caller_path.replace("\\", "/").endswith("/__init__.py"):
            caller_parts.pop()
        ascend = level - 1
        if ascend > len(caller_parts):
            return None, (), True
        base = caller_parts[: len(caller_parts) - ascend]
        if not base:
            return None, (), True
        requested_parts = (*base, *(module_name.split(".") if module_name else ()))
        requested = ".".join(requested_parts)

    by_module: dict[str, list[str]] = {}
    for path in available_paths:
        module = _python_module_name(path)
        if module is not None:
            by_module.setdefault(module, []).append(path)
    exact = tuple(sorted(by_module.get(requested, ())))
    if len(exact) == 1:
        return exact[0], exact, False
    if len(exact) > 1:
        return None, exact, True

    suffix_matches = tuple(
        sorted(
            path
            for module, paths in by_module.items()
            if module.endswith(f".{requested}")
            for path in paths
        )
    )
    return None, suffix_matches, True


def _resolved_imports(
    parsed: ParsedHistoricalFile,
    available_paths: tuple[str, ...],
) -> tuple[_ResolvedImport, ...] | None:
    if parsed.source is None:
        return None
    try:
        tree = ast.parse(parsed.source)
    except (SyntaxError, TypeError, ValueError):
        return None

    imports: list[_ResolvedImport] = []
    for statement in ast.walk(tree):
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                module_name = alias.name
                module_path, candidates, ambiguous = _resolve_import_module(
                    module_name, 0, parsed.file_path, available_paths
                )
                access_prefix = (
                    (alias.asname,)
                    if alias.asname
                    else (module_name.partition(".")[0],)
                )
                module_suffix = (
                    ()
                    if alias.asname
                    else tuple(module_name.split(".")[1:])
                )
                imports.append(
                    _ResolvedImport(
                        local_name=alias.asname or module_name.partition(".")[0],
                        module_name=module_name,
                        module_path=module_path,
                        candidate_paths=candidates,
                        imported_name=None,
                        access_prefix=access_prefix,
                        module_suffix=module_suffix,
                        ambiguous=ambiguous,
                    )
                )
        elif isinstance(statement, ast.ImportFrom):
            module_name = statement.module or ""
            module_path, candidates, ambiguous = _resolve_import_module(
                module_name,
                statement.level,
                parsed.file_path,
                available_paths,
            )
            for alias in statement.names:
                imports.append(
                    _ResolvedImport(
                        local_name=alias.asname or alias.name,
                        module_name=module_name,
                        module_path=module_path,
                        candidate_paths=candidates,
                        imported_name=(
                            None if alias.name == "*" else alias.name
                        ),
                        ambiguous=ambiguous or alias.name == "*",
                    )
                )
    return tuple(imports)


def _function_ast_scope(
    parsed: ParsedHistoricalFile,
    function: HistoricalFunction,
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, symtable.SymbolTable] | None:
    if parsed.source is None:
        return None
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(parsed.source).readline)
        text = parsed.source.decode(encoding)
        module_ast = ast.parse(text)
        module_symbols = symtable.symtable(text, parsed.file_path, "exec")
    except (SyntaxError, UnicodeError, LookupError, ValueError):
        return None
    nodes = [
        node
        for node in ast.walk(module_ast)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function.entity.name
        and node.lineno == function.entity.start_line + 1
    ]
    tables: list[symtable.SymbolTable] = []

    def find_tables(table: symtable.SymbolTable) -> None:
        if (
            table.get_type() == "function"
            and table.get_name() == function.entity.name
            and table.get_lineno() == function.entity.start_line + 1
        ):
            tables.append(table)
        for child in table.get_children():
            find_tables(child)

    find_tables(module_symbols)
    if len(nodes) != 1 or len(tables) != 1:
        return None
    return nodes[0], tables[0]


def _invoked_nested_functions(
    parsed: ParsedHistoricalFile,
    function: HistoricalFunction,
) -> tuple[tuple[HistoricalFunction, bool], ...] | None:
    root_scope = _function_ast_scope(parsed, function)
    if root_scope is None:
        return None

    nested_functions = {
        (candidate.entity.name, candidate.entity.start_line + 1): candidate
        for candidate in parsed.functions
        if candidate.function_type == "function"
    }
    result: list[tuple[HistoricalFunction, bool]] = []
    seen: set[tuple[str, int]] = set()

    class ScopeVisitor(ast.NodeVisitor):
        def __init__(self, root: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            self.root = root
            self.definitions: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
            self.calls: set[str] = set()
            self.references: set[str] = set()
            self.stored_names: set[str] = set()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            if node is self.root:
                for statement in node.body:
                    self.visit(statement)
                return
            self.definitions.append(node)
            for decorator in node.decorator_list:
                self.visit(decorator)
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default is not None:
                    self.visit(default)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            if node is self.root:
                for statement in node.body:
                    self.visit(statement)
                return
            self.definitions.append(node)
            for decorator in node.decorator_list:
                self.visit(decorator)
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default is not None:
                    self.visit(default)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            del node
            return

        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Name):
                self.calls.add(node.func.id)
            self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> None:
            if isinstance(node.ctx, ast.Load):
                self.references.add(node.id)
            elif isinstance(node.ctx, (ast.Store, ast.Del)):
                self.stored_names.add(node.id)

    def visit_scope(
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        table: symtable.SymbolTable,
        inherited_confidence: bool,
    ) -> None:
        visitor = ScopeVisitor(node)
        visitor.visit(node)
        definition_counts: dict[str, int] = {}
        for child_node in visitor.definitions:
            definition_counts[child_node.name] = (
                definition_counts.get(child_node.name, 0) + 1
            )
        child_tables: dict[tuple[str, int], list[symtable.SymbolTable]] = {}
        for child_table in table.get_children():
            if child_table.get_type() == "function":
                child_tables.setdefault(
                    (child_table.get_name(), child_table.get_lineno()), []
                ).append(child_table)

        parameters = {
            argument.arg
            for argument in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            )
        }
        if node.args.vararg is not None:
            parameters.add(node.args.vararg.arg)
        if node.args.kwarg is not None:
            parameters.add(node.args.kwarg.arg)

        for child_node in visitor.definitions:
            identity = (child_node.name, child_node.lineno)
            child_function = nested_functions.get(identity)
            matching_tables = child_tables.get(identity, [])
            if child_function is None or len(matching_tables) != 1:
                continue
            if identity in seen:
                continue
            seen.add(identity)
            used = child_node.name in visitor.references
            if not used:
                continue

            try:
                symbol = table.lookup(child_node.name)
            except KeyError:
                symbol = None
            direct_call = child_node.name in visitor.calls
            binding_is_unique = (
                symbol is not None
                and symbol.is_local()
                and not symbol.is_parameter()
                and definition_counts[child_node.name] == 1
                and child_node.name not in parameters
                and child_node.name not in visitor.stored_names
            )
            confident = inherited_confidence and direct_call and binding_is_unique
            result.append((child_function, confident))
            visit_scope(child_node, matching_tables[0], confident)

    visit_scope(root_scope[0], root_scope[1], True)
    return tuple(result)


def _cross_module_dependency_evidence(
    parsed: ParsedHistoricalFile,
    scope_function: HistoricalFunction,
    dependent_provenance: FunctionSourceProvenance,
    changed_functions: tuple[_ModuleFunctionBinding, ...],
    available_paths: tuple[str, ...],
    *,
    invocation_confident: bool = True,
) -> tuple[FunctionDependencyEvidence, ...] | None:
    imports = _resolved_imports(parsed, available_paths)
    dependencies, _ = _global_dependencies(
        parsed, scope_function, include_nested=False
    )
    calls = (
        _global_function_calls(
            parsed,
            scope_function,
            frozenset(item.local_name for item in imports or ()),
        )
        if imports is not None
        else None
    )
    scope = _function_ast_scope(parsed, scope_function)
    if imports is None or dependencies is None or scope is None:
        return None
    function_node, function_table = scope

    module_accesses: dict[tuple[str, tuple[str, ...]], bool] = {}

    class ImportAccessVisitor(ast.NodeVisitor):
        def record_access(self, node: ast.expr, called: bool) -> None:
            parts: list[str] = []
            current = node
            while isinstance(current, ast.Attribute):
                parts.append(current.attr)
                current = current.value
            if not isinstance(current, ast.Name):
                return
            parts.reverse()
            try:
                symbol = function_table.lookup(current.id)
            except KeyError:
                symbol = None
            if symbol is not None and symbol.is_global():
                key = (current.id, tuple(parts))
                module_accesses[key] = module_accesses.get(key, False) or called

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            if node is function_node:
                for statement in node.body:
                    self.visit(statement)
                return
            for decorator in node.decorator_list:
                self.visit(decorator)
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default is not None:
                    self.visit(default)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            if node is function_node:
                for statement in node.body:
                    self.visit(statement)
                return
            for decorator in node.decorator_list:
                self.visit(decorator)
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default is not None:
                    self.visit(default)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            del node
            return

        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Attribute):
                self.record_access(node.func, True)
            self.generic_visit(node)

        def visit_Attribute(self, node: ast.Attribute) -> None:
            self.record_access(node, False)
            self.generic_visit(node)

    visitor = ImportAccessVisitor()
    visitor.visit(function_node)
    evidence: list[FunctionDependencyEvidence] = []

    def add_evidence(
        import_bindings: tuple[_ResolvedImport, ...],
        imported_name: str,
        local_name: str,
        called: bool,
        *,
        module_access: bool,
        binding_count: int,
    ) -> None:
        matching_imports = tuple(
            item
            for item in import_bindings
            if item.local_name == local_name
            and (
                item.imported_name == imported_name
                if not module_access
                else item.imported_name is None
            )
        )
        if not matching_imports:
            return
        for import_binding in matching_imports:
            possible_paths = (
                (import_binding.module_path,)
                if import_binding.module_path is not None
                else import_binding.candidate_paths
            )
            candidate_matches: list[
                tuple[_ModuleFunctionBinding, tuple[FunctionSourceProvenance, ...]]
            ] = []
            for binding in changed_functions:
                if binding.name != imported_name:
                    continue
                provenance = tuple(
                    item
                    for item in (
                        *binding.parent_provenance,
                        *binding.target_provenance,
                    )
                    if item.revision_hash == parsed.revision
                    and item.file_path in possible_paths
                )
                if provenance:
                    candidate_matches.append((binding, provenance))
            for binding, provenance in candidate_matches:
                unique_import = (
                    binding_count == 1
                    and not import_binding.ambiguous
                    and import_binding.module_path is not None
                )
                disposition = (
                    "affected"
                    if (
                        called
                        and unique_import
                        and not binding.ambiguous
                        and invocation_confident
                    )
                    else "uncertain"
                )
                if disposition == "affected":
                    reason = (
                        "A direct imported-function call resolves to changed "
                        f"module {import_binding.module_name!r} at "
                        f"{import_binding.module_path}; the helper's executable "
                        "definition changed."
                    )
                elif import_binding.ambiguous or not unique_import:
                    reason = (
                        "The imported function reference has ambiguous module "
                        "or binding provenance; it may resolve to the changed "
                        f"function in {import_binding.module_name!r}."
                    )
                elif not invocation_confident:
                    reason = (
                        "The changed helper is reached through a nested "
                        "function whose invocation or binding is ambiguous."
                    )
                elif not called:
                    reason = (
                        "The function references the changed imported "
                        "function without an unambiguous direct call."
                    )
                else:
                    reason = (
                        "The import resolves to a changed function, but its "
                        "definition identity is ambiguous."
                    )
                evidence.append(
                    FunctionDependencyEvidence(
                        dependency_name=local_name,
                        dependency_kind=(
                            "direct_call" if called else "reference"
                        ),
                        changed_function_provenance=tuple(provenance),
                        dependent_function_provenance=dependent_provenance,
                        source_revision=dependent_provenance.revision_hash,
                        disposition=disposition,
                        reason=reason,
                    )
                )

    # Direct imports use the local symbol table, so parameters and local
    # assignments that shadow an import are excluded here.
    for local_name in sorted(dependencies):
        matching_imports = tuple(
            item
            for item in imports
            if item.local_name == local_name
            and item.imported_name is not None
        )
        binding_count = len(matching_imports)
        for item in matching_imports:
            add_evidence(
                (item,),
                item.imported_name or "",
                local_name,
                calls is not None and local_name in calls,
                module_access=False,
                binding_count=binding_count,
            )

    for (local_name, attributes), is_call in module_accesses.items():
        try:
            symbol = function_table.lookup(local_name)
        except KeyError:
            symbol = None
        if symbol is None or not symbol.is_global():
            continue
        for item in imports:
            if item.local_name != local_name or item.imported_name is not None:
                continue
            if not attributes[: len(item.module_suffix)] == item.module_suffix:
                continue
            function_name = (
                attributes[len(item.module_suffix)]
                if len(attributes) > len(item.module_suffix)
                else ""
            )
            if function_name:
                binding_count = sum(
                    item.local_name == local_name
                    and item.imported_name is None
                    for item in imports
                )
                add_evidence(
                    (item,),
                    function_name,
                    local_name,
                    is_call,
                    module_access=True,
                    binding_count=binding_count,
                )

    return tuple(evidence)


def _contextualize_negative_labels(
    labels: list[FunctionChangeLabel],
    changed_files: tuple[ChangedFile, ...],
    before_by_path: dict[str, ParsedHistoricalFile],
    after_by_path: dict[str, ParsedHistoricalFile],
) -> list[FunctionChangeLabel]:
    contexts: dict[tuple[str, str], _ModuleContext] = {}
    before_functions: dict[tuple[str, str, str], HistoricalFunction] = {}
    after_functions: dict[tuple[str, str, str], HistoricalFunction] = {}
    for path, parsed in before_by_path.items():
        for function in parsed.functions:
            before_functions[(parsed.revision, path, function.entity.id)] = function
    for path, parsed in after_by_path.items():
        for function in parsed.functions:
            after_functions[(parsed.revision, path, function.entity.id)] = function

    for changed_file in changed_files:
        parent_path = (
            changed_file.parent_side.path
            if changed_file.parent_side is not None
            and changed_file.parent_side.path is not None
            else changed_file.path
        )
        target_path = (
            changed_file.target_side.path
            if changed_file.target_side is not None
            and changed_file.target_side.path is not None
            else changed_file.path
        )
        before = before_by_path.get(parent_path)
        after = after_by_path.get(target_path)
        if before is None or after is None:
            continue
        context = _module_context(changed_file, before, after)
        if context.changed_bindings or context.uncertainty_reasons:
            contexts[(parent_path, target_path)] = context
    all_changed_functions = tuple(
        binding
        for context in contexts.values()
        for binding in context.changed_functions
    )
    before_paths = tuple(before_by_path)
    after_paths = tuple(after_by_path)

    updated: list[FunctionChangeLabel] = []
    for label in labels:
        if (
            label.label != "negative"
            or label.parent_provenance is None
            or label.target_provenance is None
        ):
            updated.append(label)
            continue
        paths = (
            label.parent_provenance.file_path,
            label.target_provenance.file_path,
        )
        context = contexts.get(paths, _ModuleContext(frozenset(), (), ()))

        reasons = [
            "Module-level dependency analysis is incomplete: "
            + reason
            for reason in context.uncertainty_reasons
        ]
        dependency_evidence: list[FunctionDependencyEvidence] = []
        confident_function_dependency = False
        function_bindings = {
            binding.name: binding for binding in context.changed_functions
        }
        function_binding_names = frozenset(function_bindings)
        if context.changed_bindings or all_changed_functions:
            parent_function = before_functions.get(
                (
                    label.parent_provenance.revision_hash,
                    label.parent_provenance.file_path,
                    label.parent_provenance.entity_id,
                )
            )
            target_function = after_functions.get(
                (
                    label.target_provenance.revision_hash,
                    label.target_provenance.file_path,
                    label.target_provenance.entity_id,
                )
            )
            if parent_function is None or target_function is None:
                reasons.append(
                    "Function provenance could not be resolved to both "
                    "historically parsed AST scopes."
                )
            else:
                parent_dependencies, parent_dynamic = _global_dependencies(
                    before_by_path[paths[0]], parent_function
                )
                target_dependencies, target_dynamic = _global_dependencies(
                    after_by_path[paths[1]], target_function
                )
                parent_function_dependencies, _ = _global_dependencies(
                    before_by_path[paths[0]],
                    parent_function,
                    include_nested=False,
                )
                target_function_dependencies, _ = _global_dependencies(
                    after_by_path[paths[1]],
                    target_function,
                    include_nested=False,
                )
                if (
                    parent_dependencies is None
                    or target_dependencies is None
                    or parent_function_dependencies is None
                    or target_function_dependencies is None
                ):
                    reasons.append(
                        "Function scope could not be uniquely resolved for "
                        "module-level dependency analysis."
                    )
                else:
                    assignment_dependencies = (
                        parent_dependencies | target_dependencies
                    ) & (context.changed_bindings - function_binding_names)
                    if assignment_dependencies:
                        reasons.append(
                            "The function references changed module-level "
                            "binding(s): "
                            + ", ".join(sorted(assignment_dependencies))
                            + "."
                        )

                    function_dependencies = (
                        parent_function_dependencies
                        | target_function_dependencies
                    ) & function_binding_names
                    parent_calls = _global_function_calls(
                        before_by_path[paths[0]],
                        parent_function,
                        function_binding_names,
                    )
                    target_calls = _global_function_calls(
                        after_by_path[paths[1]],
                        target_function,
                        function_binding_names,
                    )
                    if (
                        function_dependencies
                        and (parent_calls is None or target_calls is None)
                    ):
                        reasons.append(
                            "Direct-call evidence could not be resolved "
                            "against both historical function scopes."
                        )

                    changed_provenance: dict[
                        tuple[str, str], FunctionSourceProvenance
                    ] = {}
                    for binding in context.changed_functions:
                        for provenance in (
                            *binding.parent_provenance,
                            *binding.target_provenance,
                        ):
                            changed_provenance[
                                (provenance.revision_hash, provenance.entity_id)
                            ] = provenance

                    for dependency_name in sorted(function_dependencies):
                        binding = function_bindings[dependency_name]
                        for dependency_side, dependencies, calls, provenance in (
                            (
                                "parent",
                                parent_function_dependencies,
                                parent_calls,
                                label.parent_provenance,
                            ),
                            (
                                "target",
                                target_function_dependencies,
                                target_calls,
                                label.target_provenance,
                            ),
                        ):
                            if (
                                dependency_name not in dependencies
                                or provenance is None
                            ):
                                continue
                            direct_call = (
                                calls is not None
                                and dependency_name in calls
                            )
                            disposition = (
                                "affected"
                                if direct_call
                                and not binding.ambiguous
                                and not context.uncertainty_reasons
                                else "uncertain"
                            )
                            reason = (
                                "A unique direct call resolves to a changed "
                                f"module-level function ({binding.source_name}); "
                                "the helper's executable definition changed."
                                if disposition == "affected"
                                else (
                                    (
                                        "The changed module-level function "
                                        f"{binding.source_name!r} has ambiguous "
                                        "definition identity."
                                        if binding.ambiguous
                                        else (
                                            "The dependency on the changed "
                                            "module-level function "
                                            f"({binding.source_name}) is "
                                            "plausible but its impact or identity "
                                            "cannot be established safely."
                                        )
                                    )
                                )
                            )
                            dependency_evidence.append(
                                FunctionDependencyEvidence(
                                    dependency_name=dependency_name,
                                    dependency_kind=(
                                        "direct_call"
                                        if direct_call
                                        else "reference"
                                    ),
                                    changed_function_provenance=tuple(
                                        changed_provenance[key]
                                        for key in sorted(changed_provenance)
                                        if changed_provenance[key]
                                        in (
                                            *binding.parent_provenance,
                                            *binding.target_provenance,
                                        )
                                    ),
                                    dependent_function_provenance=provenance,
                                    source_revision=provenance.revision_hash,
                                    disposition=disposition,
                                    reason=reason,
                                )
                            )

                    parent_nested = _invoked_nested_functions(
                        before_by_path[paths[0]], parent_function
                    )
                    target_nested = _invoked_nested_functions(
                        after_by_path[paths[1]], target_function
                    )
                    if parent_nested is None or target_nested is None:
                        if function_binding_names:
                            reasons.append(
                                "Nested function invocation could not be "
                                "resolved safely for changed-function dependencies."
                            )
                    else:
                        for parsed, nested_scopes, provenance in (
                            (
                                before_by_path[paths[0]],
                                parent_nested,
                                label.parent_provenance,
                            ),
                            (
                                after_by_path[paths[1]],
                                target_nested,
                                label.target_provenance,
                            ),
                        ):
                            for nested_function, invocation_confident in nested_scopes:
                                nested_dependencies, _ = _global_dependencies(
                                    parsed,
                                    nested_function,
                                    include_nested=False,
                                )
                                nested_calls = _global_function_calls(
                                    parsed,
                                    nested_function,
                                    function_binding_names,
                                )
                                if (
                                    nested_dependencies is None
                                    or nested_calls is None
                                ):
                                    if function_binding_names:
                                        reasons.append(
                                            "A referenced nested function's "
                                            "dependency scope could not be "
                                            "resolved safely."
                                        )
                                    continue
                                for dependency_name in sorted(
                                    nested_dependencies & function_binding_names
                                ):
                                    binding = function_bindings[dependency_name]
                                    direct_call = dependency_name in nested_calls
                                    disposition = (
                                        "affected"
                                        if (
                                            direct_call
                                            and invocation_confident
                                            and not binding.ambiguous
                                            and not context.uncertainty_reasons
                                        )
                                        else "uncertain"
                                    )
                                    reason = (
                                        "An invoked nested function "
                                        f"({nested_function.qualified_name}) "
                                        "directly calls changed module-level "
                                        f"function {binding.source_name!r}."
                                        if disposition == "affected"
                                        else (
                                            "A nested function references a "
                                            "changed module-level function, but "
                                            "the nested invocation or dependency "
                                            "identity is ambiguous."
                                        )
                                    )
                                    dependency_evidence.append(
                                        FunctionDependencyEvidence(
                                            dependency_name=dependency_name,
                                            dependency_kind=(
                                                "direct_call"
                                                if direct_call
                                                else "reference"
                                            ),
                                            changed_function_provenance=tuple(
                                                dict.fromkeys(
                                                    (
                                                        *binding.parent_provenance,
                                                        *binding.target_provenance,
                                                    )
                                                )
                                            ),
                                            dependent_function_provenance=provenance,
                                            source_revision=(
                                                provenance.revision_hash
                                                if provenance is not None
                                                else parsed.revision
                                            ),
                                            disposition=disposition,
                                            reason=reason,
                                        )
                                    )
                    for parsed, scope_function, nested_scopes, provenance, available_paths in (
                        (
                            before_by_path[paths[0]],
                            parent_function,
                            parent_nested,
                            label.parent_provenance,
                            before_paths,
                        ),
                        (
                            after_by_path[paths[1]],
                            target_function,
                            target_nested,
                            label.target_provenance,
                            after_paths,
                        ),
                    ):
                        scopes: tuple[tuple[HistoricalFunction, bool], ...] = (
                            ((scope_function, True),)
                            if nested_scopes is None
                            else ((scope_function, True), *nested_scopes)
                        )
                        for dependency_scope, invocation_confident in scopes:
                            dependent_provenance = (
                                _function_provenance(dependency_scope)
                            )
                            if dependent_provenance is None or provenance is None:
                                continue
                            imported_evidence = _cross_module_dependency_evidence(
                                parsed,
                                dependency_scope,
                                provenance,
                                all_changed_functions,
                                available_paths,
                                invocation_confident=invocation_confident,
                            )
                            if imported_evidence is None:
                                continue
                            dependency_evidence.extend(imported_evidence)

                    if parent_dynamic or target_dynamic:
                        reasons.append(
                            "The function uses eval, exec, or globals; "
                            "changed module bindings cannot be resolved "
                            "statically."
                        )
                    uncertain_dependencies = [
                        item
                        for item in dependency_evidence
                        if item.disposition == "uncertain"
                    ]
                    if uncertain_dependencies:
                        reasons.extend(
                            item.reason for item in uncertain_dependencies
                        )
                    affected_dependencies = [
                        item
                        for item in dependency_evidence
                        if item.disposition == "affected"
                    ]
                    if affected_dependencies and not (
                        assignment_dependencies
                        or parent_dynamic
                        or target_dynamic
                        or context.uncertainty_reasons
                        or uncertain_dependencies
                    ):
                        confident_function_dependency = True
                        reasons.extend(
                            item.reason for item in affected_dependencies
                        )
        if not reasons:
            updated.append(label)
            continue
        updated.append(
            replace(
                label,
                label=(
                    "positive"
                    if confident_function_dependency
                    else "unknown"
                ),
                change_category=(
                    "dependent_function_modified"
                    if confident_function_dependency
                    else "contextual_uncertainty"
                ),
                evidence=(*label.evidence, *tuple(dict.fromkeys(reasons))),
                dependency_evidence=tuple(dependency_evidence),
            )
        )
    return updated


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
    all changed source files are available and extracted completely, and
    changed module-level context can be shown not to affect that function.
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
    labels = _contextualize_negative_labels(
        labels,
        changed_files,
        before_by_path,
        after_by_path,
    )
    return FunctionLabelResult(
        commit=diff,
        labels=tuple(labels),
        issues=issues,
        unattributed_changes=unattributed,
    )
