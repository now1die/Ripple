"""Historical function extraction and conservative cross-revision matching."""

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
from extraction.languages import adapter_for
from ingestion.parser import parse_source
from tree_sitter import Node

from gnn.commit_diff import GitHistoryError, read_git_blob

_FUNCTION_TYPES = frozenset({"function", "method"})
_MATCH_THRESHOLD = 0.72
_POSSIBLE_MATCH_THRESHOLD = 0.55
_MATCH_MARGIN = 0.08


CandidateMatchStatus = Literal["selected", "ambiguous", "rejected"]
CandidateRevisionSide = Literal["parent", "target"]
HistoricalExtractionStatus = Literal[
    "complete",
    "partial",
    "failed",
    "unsupported",
    "ambiguous",
    "non_source",
    "missing",
]
FunctionParseStatus = Literal["complete", "partial"]


@dataclass(frozen=True)
class HistoricalFunction:
    """A parsed function and fingerprints used only for historical matching."""

    entity: CodeEntity
    revision: str
    file_path: str
    executable_fingerprint: str | None
    documentation_fingerprint: tuple[str, ...] | None
    token_fingerprint: tuple[str, ...] | None
    language: str = "python"
    signature: tuple[str, ...] = ()
    parse_status: FunctionParseStatus = "complete"
    extraction_complete: bool = True
    fingerprint_error: str | None = None

    @property
    def function_type(self) -> str:
        return self.entity.type

    @property
    def kind(self) -> str:
        value = self.entity.attributes.get("kind")
        return value if isinstance(value, str) else self.entity.type

    @property
    def qualified_name(self) -> str:
        return self.entity.qualified_name

    @property
    def source_range(self) -> bytes:
        return self.entity.source_range


@dataclass(frozen=True)
class ParsedPythonFile:
    """Historical source extraction outcome; syntax errors remain explicit."""

    file_path: str
    revision: str
    functions: tuple[HistoricalFunction, ...]
    has_syntax_error: bool
    syntax_errors: tuple[str, ...] = ()
    source_error: str | None = None
    language: str | None = "python"
    extraction_status: HistoricalExtractionStatus = "complete"
    extraction_errors: tuple[str, ...] = ()
    source: bytes | None = None

    @property
    def available(self) -> bool:
        return self.source_error is None

    @property
    def complete(self) -> bool:
        return (
            self.extraction_status == "complete"
            and self.source_error is None
            and not self.has_syntax_error
            and all(function.extraction_complete for function in self.functions)
        )


ParsedHistoricalFile = ParsedPythonFile


@dataclass(frozen=True)
class FunctionMatch:
    """A match with a heuristic score that is not a probability."""

    before: HistoricalFunction
    after: HistoricalFunction
    match_score: float | None
    match_status: Literal["exact_match", "matched"]
    candidates: tuple[FunctionMatchCandidate, ...] = ()


@dataclass(frozen=True)
class FunctionMatchCandidate:
    """A scored cross-revision candidate and its disposition."""

    function: HistoricalFunction
    revision_side: CandidateRevisionSide
    match_score: float
    match_status: CandidateMatchStatus
    reason: str


@dataclass(frozen=True)
class AmbiguousFunction:
    """An entity with plausible but inconclusive cross-revision candidates."""

    function: HistoricalFunction
    match_score: float
    candidates: tuple[FunctionMatchCandidate, ...] = ()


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
        signature=_entity_signature(entity),
    )


def _entity_signature(entity: CodeEntity) -> tuple[str, ...]:
    parameters = entity.attributes.get("parameters")
    if not isinstance(parameters, list):
        return ()
    signature: list[str] = []
    for parameter in parameters:
        if not isinstance(parameter, dict):
            signature.append(repr(parameter))
            continue
        signature.append(
            repr(
                (
                    parameter.get("kind"),
                    parameter.get("name"),
                    parameter.get("type"),
                    parameter.get("source"),
                )
            )
        )
    return tuple(signature)


def _matching_node(root: Node, entity: CodeEntity) -> Node | None:
    nodes = [root]
    while nodes:
        node = nodes.pop()
        if (
            node.start_point.row == entity.start_line
            and node.start_point.column == entity.start_column
            and node.end_point.row == entity.end_line
            and node.end_point.column == entity.end_column
            and (node.text or b"") == entity.source_range
        ):
            return node
        nodes.extend(reversed(node.children))
    return None


def _declaration_name_node(root: Node, name: str) -> Node | None:
    direct_name = root.child_by_field_name("name")
    if direct_name is not None and (direct_name.text or b"").decode(
        "utf-8", errors="replace"
    ) == name:
        return direct_name
    nodes = [root]
    while nodes:
        node = nodes.pop()
        declarator = node.child_by_field_name("declarator")
        if declarator is not None:
            nodes.append(declarator)
        child_name = node.child_by_field_name("name")
        if child_name is not None and (child_name.text or b"").decode(
            "utf-8", errors="replace"
        ) == name:
            return child_name
        nodes.extend(reversed(node.children))
    return None


def _adapter_decorators(entity: CodeEntity) -> tuple[str, ...]:
    decorators = entity.attributes.get("decorators")
    if not isinstance(decorators, list):
        return ()
    normalized: list[str] = []
    for decorator in decorators:
        if isinstance(decorator, dict):
            normalized.append(
                repr((decorator.get("name"), decorator.get("arguments")))
            )
        else:
            normalized.append(str(decorator))
    return tuple(normalized)


def _adapter_fingerprints(
    root: Node,
    entity: CodeEntity,
    language: str,
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    node = _matching_node(root, entity)
    if node is None:
        raise ValueError("adapter source range did not match a syntax-tree node")
    name_node = _declaration_name_node(node, entity.name)
    tokens: list[str] = []
    comments: list[str] = []

    def visit(current: Node) -> None:
        node_type = current.type
        if "comment" in node_type.casefold():
            comments.append((current.text or b"").decode("utf-8", errors="replace"))
            return
        if node_type == "ERROR" or current.is_missing:
            raise ValueError("function syntax tree contains an error node")
        if current is name_node:
            tokens.append("<function_name>")
            return
        tokens.append(f"<{node_type}>")
        if current.child_count:
            for child in current.children:
                visit(child)
        else:
            tokens.append((current.text or b"").decode("utf-8", errors="replace"))
        tokens.append(f"</{node_type}>")

    visit(node)
    decorators = _adapter_decorators(entity)
    executable = repr((language, decorators, tuple(tokens)))
    comments.sort()
    return executable, tuple(comments), tuple(tokens)


def _adapter_function_record(
    entity: CodeEntity,
    revision: str,
    file_path: str,
    language: str,
    root: Node | None,
    parse_status: FunctionParseStatus,
) -> HistoricalFunction:
    fingerprint_error: str | None = None
    executable: str | None = None
    documentation: tuple[str, ...] | None = None
    tokens: tuple[str, ...] | None = None
    if root is None:
        fingerprint_error = "no supported syntax tree is available for fingerprinting"
    else:
        try:
            executable, documentation, tokens = _adapter_fingerprints(
                root, entity, language
            )
        except ValueError as error:
            fingerprint_error = str(error)
    return HistoricalFunction(
        entity=entity,
        revision=revision,
        file_path=file_path,
        executable_fingerprint=executable,
        documentation_fingerprint=documentation,
        token_fingerprint=tokens,
        language=language,
        signature=_entity_signature(entity),
        parse_status=(
            "partial" if parse_status == "partial" or fingerprint_error else "complete"
        ),
        extraction_complete=fingerprint_error is None and parse_status == "complete",
        fingerprint_error=fingerprint_error,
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
        extraction_status="partial" if parsed.has_error else "complete",
        source=source,
    )


def _extraction_status_for_missing_language(
    detection_status: str | None,
) -> HistoricalExtractionStatus:
    if detection_status == "ambiguous_language":
        return "ambiguous"
    if detection_status == "non_source":
        return "non_source"
    if detection_status == "missing":
        return "missing"
    if detection_status == "detection_error":
        return "failed"
    return "unsupported"


def parse_historical_source(
    source: bytes,
    file_path: str,
    revision: str,
    language: str | None,
    detection_status: str | None = None,
) -> ParsedHistoricalFile:
    """Extract functions with Ripple's adapter for a detected source language."""
    if language is None:
        status = _extraction_status_for_missing_language(detection_status)
        return ParsedHistoricalFile(
            file_path=file_path,
            revision=revision,
            functions=(),
            has_syntax_error=False,
            language=None,
            extraction_status=status,
            extraction_errors=(f"Function extraction unavailable: {status}.",),
        )
    if language == "python":
        return parse_historical_python(source, file_path, revision)

    adapter = adapter_for(language)
    if adapter is None:
        message = f"No Ripple language adapter is registered for {language!r}."
        return ParsedHistoricalFile(
            file_path=file_path,
            revision=revision,
            functions=(),
            has_syntax_error=False,
            language=language,
            extraction_status="unsupported",
            extraction_errors=(message,),
        )

    try:
        extracted = adapter.extract(source, file_path, language)
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        return ParsedHistoricalFile(
            file_path=file_path,
            revision=revision,
            functions=(),
            has_syntax_error=False,
            language=language,
            extraction_status="failed",
            extraction_errors=(message,),
        )

    parse_status: FunctionParseStatus = (
        "partial"
        if extracted.parse_status.has_error or not extracted.parse_status.success
        else "complete"
    )
    errors = tuple(
        f"{error.error_type} at {error.start_line}:{error.start_column}"
        for error in extracted.parse_status.errors
    )
    fingerprint_root = None
    fingerprint_error: str | None = None
    try:
        parsed = parse_source(source, language)
        fingerprint_root = parsed.root_node
        if parsed.has_error:
            parse_status = "partial"
            parser_errors = tuple(
                f"{error.error_type} at {error.start_line}:{error.start_column}"
                for error in parsed.errors
            )
            errors = tuple(dict.fromkeys((*errors, *parser_errors)))
    except Exception as error:
        fingerprint_error = (
            "Could not build a syntax tree for fingerprints: "
            f"{type(error).__name__}: {error}"
        )

    functions = tuple(
        _adapter_function_record(
            entity,
            revision,
            file_path,
            language,
            fingerprint_root,
            parse_status,
        )
        for entity in extracted.entities
        if entity.type in _FUNCTION_TYPES
    )
    extraction_errors = list(errors)
    if fingerprint_error:
        extraction_errors.append(fingerprint_error)
    if any(function.fingerprint_error for function in functions):
        extraction_errors.extend(
            f"{function.qualified_name}: {function.fingerprint_error}"
            for function in functions
            if function.fingerprint_error
        )
    if parse_status == "partial" or extraction_errors:
        extraction_status: HistoricalExtractionStatus = "partial"
    else:
        extraction_status = "complete"
    return ParsedHistoricalFile(
        file_path=file_path,
        revision=revision,
        functions=functions,
        has_syntax_error=parse_status == "partial",
        syntax_errors=errors,
        language=language,
        extraction_status=extraction_status,
        extraction_errors=tuple(extraction_errors),
    )


def read_historical_source(
    repository_path: str | Path,
    revision: str,
    file_path: str,
    language: str | None,
    detection_status: str | None = None,
) -> ParsedHistoricalFile:
    """Read and extract one historical Git blob without checking it out."""
    try:
        source = read_git_blob(repository_path, revision, file_path)
    except GitHistoryError as error:
        return ParsedHistoricalFile(
            file_path=file_path,
            revision=revision,
            functions=(),
            has_syntax_error=False,
            source_error=str(error),
            language=language,
            extraction_status="missing",
            extraction_errors=(str(error),),
        )
    return parse_historical_source(
        source, file_path, revision, language, detection_status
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
    if before.language != after.language:
        return 0.0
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
    if before.language == "python":
        return (
            0.40 * source_score
            + 0.40 * structure_score
            + 0.10 * path_score
            + 0.05 * name_score
            + 0.05 * qualified_name_score
        )
    if before.signature and after.signature:
        signature_score = _similarity(before.signature, after.signature)
    else:
        signature_score = float(not before.signature and not after.signature)
    kind_score = float(before.kind == after.kind)
    return (
        0.35 * source_score
        + 0.35 * structure_score
        + 0.10 * path_score
        + 0.05 * name_score
        + 0.05 * qualified_name_score
        + 0.08 * signature_score
        + 0.02 * kind_score
    )


def _identity_key(function: HistoricalFunction) -> tuple[object, ...]:
    identity: tuple[object, ...] = (
        function.language,
        function.file_path,
        function.function_type,
        function.qualified_name,
    )
    if function.language != "python":
        return (*identity, function.signature)
    return identity


def _partial_extraction_body(
    function: HistoricalFunction,
) -> tuple[tuple[ast.stmt, ...], frozenset[str], int] | None:
    if function.language != "python":
        return None
    try:
        module = ast.parse(function.source_range)
    except (SyntaxError, UnicodeError, ValueError):
        return None
    if len(module.body) != 1 or not isinstance(
        module.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        return None

    definition = module.body[0]
    body = tuple(
        definition.body[1:] if _is_docstring(definition) else definition.body
    )
    fragments = frozenset(
        ast.dump(node, include_attributes=False)
        for statement in body
        for node in ast.walk(statement)
    )
    node_count = sum(sum(1 for _ in ast.walk(statement)) for statement in body)
    return body, fragments, node_count


def _is_partial_extraction_candidate(
    before: HistoricalFunction,
    after: HistoricalFunction,
) -> bool:
    if (
        before.language != "python"
        or before.file_path != after.file_path
        or before.function_type != after.function_type
        or before.qualified_name.rpartition(".")[0]
        != after.qualified_name.rpartition(".")[0]
        or before.entity.name == after.entity.name
        or before.signature == after.signature
    ):
        return False

    before_body = _partial_extraction_body(before)
    after_body = _partial_extraction_body(after)
    if before_body is None or after_body is None:
        return False
    _, old_fragments, old_node_count = before_body
    new_statements, _, new_node_count = after_body
    if len(new_statements) < 2 or new_node_count >= old_node_count:
        return False

    for statement in new_statements:
        payload = statement.value if isinstance(statement, ast.Return) else statement
        if (
            payload is None
            or ast.dump(payload, include_attributes=False) not in old_fragments
        ):
            return False
    return True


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


def _candidate_order_key(
    candidate: FunctionMatchCandidate,
) -> tuple[float, str, str, str, str, str, tuple[str, ...], int, int, int, int]:
    function = candidate.function
    return (
        -candidate.match_score,
        candidate.revision_side,
        function.language,
        function.file_path,
        function.function_type,
        function.qualified_name,
        function.signature,
        function.entity.start_line,
        function.entity.start_column,
        function.entity.end_line,
        function.entity.end_column,
    )


def _ambiguous_candidate_reason(
    candidate_index: int,
    candidate_score: float,
    scores: list[tuple[int, float]],
    best: tuple[int, float] | None,
    reverse_best: tuple[int, float] | None,
    source_index: int,
    *,
    partial_extraction: bool = False,
) -> str:
    if partial_extraction:
        return (
            "The candidate body is a strict structural subset of the previous "
            "function with a changed signature. It may be a partial extraction, "
            "so identity remains ambiguous."
        )
    ordered = sorted(scores, key=lambda item: (-item[1], item[0]))
    if ordered[0][1] < _MATCH_THRESHOLD:
        return (
            "Plausible candidate is below the unique-match threshold; "
            "the label remains ambiguous."
        )
    if len(ordered) > 1 and ordered[0][1] - ordered[1][1] < _MATCH_MARGIN:
        if candidate_index in {ordered[0][0], ordered[1][0]}:
            return (
                "Top candidate scores are within the required match margin; "
                "the label remains ambiguous."
            )
        return (
            "Another candidate is among the top scores, whose difference is "
            "within the required match margin."
        )
    if best is not None and best[0] == candidate_index:
        if reverse_best is None:
            return (
                "This is the source's unique best candidate, but it is not "
                "the counterpart's unique best candidate."
            )
        if reverse_best[0] != source_index:
            return (
                "The counterpart's unique best candidate is a different "
                "function; this is not a reciprocal match."
            )
    return (
        f"Candidate score {candidate_score:.6f} did not establish a unique "
        "reciprocal match."
    )


def match_historical_functions(
    before: tuple[HistoricalFunction, ...],
    after: tuple[HistoricalFunction, ...],
) -> FunctionMatchingResult:
    """Match identities first, then unique candidates using heuristic thresholds."""
    before_remaining = set(range(len(before)))
    after_remaining = set(range(len(after)))
    matches: list[FunctionMatch] = []

    before_by_key: dict[tuple[object, ...], list[int]] = {}
    after_by_key: dict[tuple[object, ...], list[int]] = {}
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
                    (
                        FunctionMatchCandidate(
                            after[new_index],
                            "target",
                            1.0,
                            "selected",
                            "Unique identity matched on language, file path, "
                            "function type, qualified name, and signature when "
                            "available.",
                        ),
                    ),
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
    partial_extractions = {
        (old_index, new_index)
        for old_index, new_index in scores
        if _is_partial_extraction_candidate(before[old_index], after[new_index])
    }

    matched_pairs: set[tuple[int, int]] = set()
    for old_index, best in old_best.items():
        if best is None:
            continue
        new_index, score = best
        reverse_best = new_best.get(new_index)
        if (
            reverse_best is not None
            and reverse_best[0] == old_index
            and (old_index, new_index) not in partial_extractions
        ):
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

    for match_index, match in enumerate(matches):
        if match.match_status == "exact_match":
            continue
        old_index = next(
            index for index in range(len(before)) if before[index] is match.before
        )
        new_index = next(
            index for index in range(len(after)) if after[index] is match.after
        )
        candidates = [
            FunctionMatchCandidate(
                after[candidate_index],
                "target",
                score,
                "selected" if candidate_index == new_index else "rejected",
                (
                    "Selected as the reciprocal unique-best match."
                    if candidate_index == new_index
                    else "Not selected: the reciprocal unique-best candidate "
                    "met the match threshold and margin."
                ),
            )
            for candidate_index, score in old_candidates[old_index]
        ]
        candidates.extend(
            FunctionMatchCandidate(
                before[candidate_index],
                "parent",
                score,
                "selected" if candidate_index == old_index else "rejected",
                (
                    "Selected as the reciprocal unique-best match."
                    if candidate_index == old_index
                    else "Not selected: the reciprocal unique-best candidate "
                    "met the match threshold and margin."
                ),
            )
            for candidate_index, score in new_candidates[new_index]
        )
        matches[match_index] = FunctionMatch(
            match.before,
            match.after,
            match.match_score,
            match.match_status,
            tuple(sorted(candidates, key=_candidate_order_key)),
        )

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
                tuple(
                    sorted(
                        (
                            FunctionMatchCandidate(
                                after[candidate_index],
                                "target",
                                score,
                                "ambiguous",
                                _ambiguous_candidate_reason(
                                    candidate_index,
                                    score,
                                    old_candidates[index],
                                    old_best[index],
                                    new_best.get(candidate_index),
                                    index,
                                    partial_extraction=(
                                        index,
                                        candidate_index,
                                    )
                                    in partial_extractions,
                                ),
                            )
                            for candidate_index, score in old_candidates[index]
                        ),
                        key=_candidate_order_key,
                    )
                ),
            )
            for index in sorted(ambiguous_before)
        ),
        ambiguous_after=tuple(
            AmbiguousFunction(
                after[index],
                max(score for _, score in new_candidates[index]),
                tuple(
                    sorted(
                        (
                            FunctionMatchCandidate(
                                before[candidate_index],
                                "parent",
                                score,
                                "ambiguous",
                                _ambiguous_candidate_reason(
                                    candidate_index,
                                    score,
                                    new_candidates[index],
                                    new_best[index],
                                    old_best.get(candidate_index),
                                    index,
                                    partial_extraction=(
                                        candidate_index,
                                        index,
                                    )
                                    in partial_extractions,
                                ),
                            )
                            for candidate_index, score in new_candidates[index]
                        ),
                        key=_candidate_order_key,
                    )
                ),
            )
            for index in sorted(ambiguous_after)
        ),
    )
