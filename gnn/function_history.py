"""Historical Python function extraction and conservative cross-revision matching."""

from __future__ import annotations

import ast
import copy
import difflib
import io
import textwrap
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from extraction.ast_extractor import CodeEntity, extract_code_entities
from ingestion.parser import parse_source

from gnn.commit_diff import GitHistoryError, read_git_blob

_FUNCTION_TYPES = frozenset({"function", "method"})
_MATCH_THRESHOLD = 0.72
_POSSIBLE_MATCH_THRESHOLD = 0.55
_MATCH_MARGIN = 0.08


@dataclass(frozen=True)
class HistoricalFunction:
    """A parsed function and fingerprints used only for historical matching."""

    entity: CodeEntity
    revision: str
    file_path: str
    executable_fingerprint: str | None
    documentation_fingerprint: tuple[str, ...] | None
    token_fingerprint: tuple[str, ...] | None

    @property
    def function_type(self) -> str:
        return self.entity.type

    @property
    def qualified_name(self) -> str:
        return self.entity.qualified_name

    @property
    def source_range(self) -> bytes:
        return self.entity.source_range


@dataclass(frozen=True)
class ParsedPythonFile:
    """Source extraction outcome; syntax errors remain explicit."""

    file_path: str
    revision: str
    functions: tuple[HistoricalFunction, ...]
    has_syntax_error: bool
    syntax_errors: tuple[str, ...] = ()
    source_error: str | None = None

    @property
    def available(self) -> bool:
        return self.source_error is None


@dataclass(frozen=True)
class FunctionMatch:
    """A match with a heuristic score that is not a probability."""

    before: HistoricalFunction
    after: HistoricalFunction
    match_score: float | None
    match_status: Literal["exact_match", "matched"]


@dataclass(frozen=True)
class AmbiguousFunction:
    """An entity with plausible but inconclusive cross-revision candidates."""

    function: HistoricalFunction
    match_score: float


@dataclass(frozen=True)
class FunctionMatchingResult:
    """One-to-one matches and entities that must not be guessed."""

    matches: tuple[FunctionMatch, ...]
    unmatched_before: tuple[HistoricalFunction, ...]
    unmatched_after: tuple[HistoricalFunction, ...]
    ambiguous_before: tuple[AmbiguousFunction, ...]
    ambiguous_after: tuple[AmbiguousFunction, ...]


def _is_docstring(scope: ast.AST) -> bool:
    body = getattr(scope, "body", None)
    return bool(
        isinstance(body, list)
        and body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    )


def _executable_ast(source: bytes) -> tuple[str, tuple[str, ...]]:
    encoding, _ = tokenize.detect_encoding(io.BytesIO(source).readline)
    module = ast.parse(
        textwrap.dedent(source.decode(encoding)),
        type_comments=True,
    )
    function = next(
        (
            node
            for node in module.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ),
        None,
    )
    if function is None:
        raise ValueError("source range does not contain a top-level function.")

    executable = copy.deepcopy(function)
    executable.name = "<function>"

    class NestedFunctionBodyNormalizer(ast.NodeTransformer):
        def __init__(self, root: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            self.root = root

        def visit_FunctionDef(
            self,
            node: ast.FunctionDef,
        ) -> ast.FunctionDef:
            if node is self.root:
                return self.generic_visit(node)
            node.body = [ast.Pass()]
            return node

        def visit_AsyncFunctionDef(
            self,
            node: ast.AsyncFunctionDef,
        ) -> ast.AsyncFunctionDef:
            if node is self.root:
                return self.generic_visit(node)
            node.body = [ast.Pass()]
            return node

    executable = NestedFunctionBodyNormalizer(executable).visit(executable)
    if not isinstance(executable, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError("nested function normalization changed the root node.")
    for scope in ast.walk(executable):
        if _is_docstring(scope):
            scope.body = scope.body[1:]

    documentation: list[str] = []
    for scope in ast.walk(function):
        if _is_docstring(scope):
            documentation.append(ast.get_docstring(scope, clean=False) or "")
    documentation.sort()
    return ast.dump(executable, include_attributes=False), tuple(documentation)


def _tokens(source: bytes) -> tuple[str, ...]:
    tokens = [
        token
        for token in tokenize.tokenize(io.BytesIO(source).readline)
        if token.type
        not in {
            tokenize.ENCODING,
            tokenize.ENDMARKER,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.NEWLINE,
            tokenize.NL,
            tokenize.COMMENT,
        }
    ]
    for index, token in enumerate(tokens[:-1]):
        if token.type == tokenize.NAME and token.string == "def":
            following = tokens[index + 1]
            if following.type == tokenize.NAME:
                tokens[index + 1] = following._replace(string="<function>")
            break
    return tuple(token.string for token in tokens)


def _comment_fingerprint(source: bytes) -> tuple[str, ...]:
    comments = (
        token.string
        for token in tokenize.tokenize(io.BytesIO(source).readline)
        if token.type == tokenize.COMMENT
    )
    return tuple(sorted(comments))


def _decorator_fingerprint(entity: CodeEntity) -> tuple[str, ...]:
    decorators = entity.attributes.get("decorators", [])
    if not isinstance(decorators, list):
        return ()
    fingerprint: list[str] = []
    for decorator in decorators:
        if not isinstance(decorator, dict):
            continue
        name = decorator.get("name")
        arguments = decorator.get("arguments", [])
        argument_values: list[tuple[str, str, str]] = []
        if isinstance(arguments, list):
            for argument in arguments:
                if not isinstance(argument, dict):
                    continue
                argument_values.append(
                    (
                        str(argument.get("kind", "")),
                        str(argument.get("name", "")),
                        str(argument.get("value", "")),
                    )
                )
        fingerprint.append(repr((str(name or ""), tuple(argument_values))))
    return tuple(fingerprint)


def _function_record(
    entity: CodeEntity,
    revision: str,
    file_path: str,
) -> HistoricalFunction:
    try:
        executable, docstrings = _executable_ast(entity.source_range)
        decorators = _decorator_fingerprint(entity)
        documentation = (*docstrings, *_comment_fingerprint(entity.source_range))
        tokens = (*decorators, *_tokens(entity.source_range))
        executable = f"{decorators!r}\n{executable}"
    except (SyntaxError, UnicodeError, tokenize.TokenError, IndentationError, ValueError):
        executable = None
        documentation = None
        tokens = None
    return HistoricalFunction(
        entity=entity,
        revision=revision,
        file_path=file_path,
        executable_fingerprint=executable,
        documentation_fingerprint=documentation,
        token_fingerprint=tokens,
    )


def parse_historical_python(
    source: bytes,
    file_path: str,
    revision: str,
) -> ParsedPythonFile:
    """Parse historical source through Ripple's Tree-sitter extraction pipeline."""
    parsed = parse_source(source)
    extracted = extract_code_entities(parsed, file_path)
    functions = tuple(
        _function_record(entity, revision, file_path)
        for entity in extracted.entities
        if entity.type in _FUNCTION_TYPES
    )
    syntax_errors = tuple(
        f"{error.error_type} at {error.start_line}:{error.start_column}"
        for error in parsed.errors
    )
    return ParsedPythonFile(
        file_path=file_path,
        revision=revision,
        functions=functions,
        has_syntax_error=parsed.has_error,
        syntax_errors=syntax_errors,
    )


def read_historical_python(
    repository_path: str | Path,
    revision: str,
    file_path: str,
) -> ParsedPythonFile:
    """Read and parse a Python blob from Git, without touching the worktree."""
    try:
        source = read_git_blob(repository_path, revision, file_path)
    except GitHistoryError as error:
        return ParsedPythonFile(
            file_path=file_path,
            revision=revision,
            functions=(),
            has_syntax_error=False,
            source_error=str(error),
        )
    return parse_historical_python(source, file_path, revision)


def _similarity(left: tuple[str, ...] | str, right: tuple[str, ...] | str) -> float:
    return difflib.SequenceMatcher(None, left, right, autojunk=False).ratio()


def _match_score(
    before: HistoricalFunction,
    after: HistoricalFunction,
) -> float:
    if before.function_type != after.function_type:
        return 0.0
    if (
        before.executable_fingerprint is None
        or after.executable_fingerprint is None
        or before.token_fingerprint is None
        or after.token_fingerprint is None
    ):
        return 0.0
    source_score = _similarity(
        before.token_fingerprint,
        after.token_fingerprint,
    )
    structure_score = _similarity(
        before.executable_fingerprint,
        after.executable_fingerprint,
    )
    name_score = _similarity(before.entity.name, after.entity.name)
    qualified_name_score = _similarity(
        before.qualified_name,
        after.qualified_name,
    )
    path_score = float(before.file_path == after.file_path)
    return (
        0.40 * source_score
        + 0.40 * structure_score
        + 0.10 * path_score
        + 0.05 * name_score
        + 0.05 * qualified_name_score
    )


def _identity_key(function: HistoricalFunction) -> tuple[str, str, str]:
    return (
        function.file_path,
        function.function_type,
        function.qualified_name,
    )


def _best_with_margin(
    scores: list[tuple[int, float]],
) -> tuple[int, float] | None:
    if not scores:
        return None
    ordered = sorted(scores, key=lambda item: (-item[1], item[0]))
    if ordered[0][1] < _MATCH_THRESHOLD:
        return None
    if len(ordered) > 1 and ordered[0][1] - ordered[1][1] < _MATCH_MARGIN:
        return None
    return ordered[0]


def match_historical_functions(
    before: tuple[HistoricalFunction, ...],
    after: tuple[HistoricalFunction, ...],
) -> FunctionMatchingResult:
    """Match identities first, then unique candidates using heuristic thresholds."""
    before_remaining = set(range(len(before)))
    after_remaining = set(range(len(after)))
    matches: list[FunctionMatch] = []

    before_by_key: dict[tuple[str, str, str], list[int]] = {}
    after_by_key: dict[tuple[str, str, str], list[int]] = {}
    for index, function in enumerate(before):
        before_by_key.setdefault(_identity_key(function), []).append(index)
    for index, function in enumerate(after):
        after_by_key.setdefault(_identity_key(function), []).append(index)

    for key in sorted(before_by_key.keys() & after_by_key.keys()):
        old_indices = before_by_key[key]
        new_indices = after_by_key[key]
        if len(old_indices) == len(new_indices) == 1:
            old_index, new_index = old_indices[0], new_indices[0]
            matches.append(
                FunctionMatch(
                    before[old_index],
                    after[new_index],
                    1.0,
                    "exact_match",
                )
            )
            before_remaining.remove(old_index)
            after_remaining.remove(new_index)

    scores: dict[tuple[int, int], float] = {}
    for old_index in before_remaining:
        for new_index in after_remaining:
            score = _match_score(before[old_index], after[new_index])
            if score >= _POSSIBLE_MATCH_THRESHOLD:
                scores[(old_index, new_index)] = score

    old_candidates: dict[int, list[tuple[int, float]]] = {
        old_index: [
            (new_index, score)
            for (candidate_old, new_index), score in scores.items()
            if candidate_old == old_index
        ]
        for old_index in before_remaining
    }
    new_candidates: dict[int, list[tuple[int, float]]] = {
        new_index: [
            (old_index, score)
            for (old_index, candidate_new), score in scores.items()
            if candidate_new == new_index
        ]
        for new_index in after_remaining
    }
    old_best = {
        index: _best_with_margin(candidates)
        for index, candidates in old_candidates.items()
    }
    new_best = {
        index: _best_with_margin(candidates)
        for index, candidates in new_candidates.items()
    }

    matched_pairs: set[tuple[int, int]] = set()
    for old_index, best in old_best.items():
        if best is None:
            continue
        new_index, score = best
        reverse_best = new_best.get(new_index)
        if reverse_best is not None and reverse_best[0] == old_index:
            matched_pairs.add((old_index, new_index))
            matches.append(
                FunctionMatch(
                    before[old_index],
                    after[new_index],
                    score,
                    "matched",
                )
            )
    for old_index, new_index in matched_pairs:
        before_remaining.remove(old_index)
        after_remaining.remove(new_index)

    ambiguous_before = {
        old_index
        for old_index in before_remaining
        if old_candidates.get(old_index)
    }
    ambiguous_after = {
        new_index
        for new_index in after_remaining
        if new_candidates.get(new_index)
    }
    unmatched_before = before_remaining - ambiguous_before
    unmatched_after = after_remaining - ambiguous_after
    matches.sort(
        key=lambda match: (
            match.before.file_path,
            match.before.entity.start_line,
            match.after.file_path,
            match.after.entity.start_line,
        )
    )
    return FunctionMatchingResult(
        matches=tuple(matches),
        unmatched_before=tuple(
            before[index] for index in sorted(unmatched_before)
        ),
        unmatched_after=tuple(after[index] for index in sorted(unmatched_after)),
        ambiguous_before=tuple(
            AmbiguousFunction(
                before[index],
                max(score for _, score in old_candidates[index]),
            )
            for index in sorted(ambiguous_before)
        ),
        ambiguous_after=tuple(
            AmbiguousFunction(
                after[index],
                max(score for _, score in new_candidates[index]),
            )
            for index in sorted(ambiguous_after)
        ),
    )
