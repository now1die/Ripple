"""Parse Python source with Tree-sitter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import tree_sitter_python
from tree_sitter import Language, Node, Parser, Tree


SyntaxErrorType = Literal["ERROR", "MISSING"]


class UnsupportedLanguageError(ValueError):
    """Raised when a source language is not supported by this parser."""


@dataclass(frozen=True)
class SyntaxErrorInfo:
    """A Tree-sitter syntax issue with zero-based, byte-based positions."""

    error_type: SyntaxErrorType
    start_line: int
    start_column: int
    end_line: int
    end_column: int
    source_range: bytes


@dataclass(frozen=True)
class ParseResult:
    """The Python syntax tree and any syntax issues found while parsing."""

    tree: Tree
    root_node: Node
    has_error: bool
    errors: tuple[SyntaxErrorInfo, ...]
    language: str
    success: bool


_PYTHON_LANGUAGE = Language(tree_sitter_python.language())


def _collect_syntax_errors(root_node: Node, source: bytes) -> tuple[SyntaxErrorInfo, ...]:
    errors: list[SyntaxErrorInfo] = []
    nodes = [root_node]

    while nodes:
        node = nodes.pop()
        if node.type == "ERROR" or node.is_missing:
            error_type: SyntaxErrorType = (
                "ERROR" if node.type == "ERROR" else "MISSING"
            )
            errors.append(
                SyntaxErrorInfo(
                    error_type=error_type,
                    start_line=node.start_point.row,
                    start_column=node.start_point.column,
                    end_line=node.end_point.row,
                    end_column=node.end_point.column,
                    source_range=source[node.start_byte : node.end_byte],
                )
            )

        nodes.extend(reversed(node.children))

    errors.sort(
        key=lambda error: (
            error.start_line,
            error.start_column,
            error.end_line,
            error.end_column,
            error.error_type,
        )
    )
    return tuple(errors)


def parse_source(source: str | bytes, language: str = "python") -> ParseResult:
    """Parse Python source and report Tree-sitter syntax errors.

    Error line and column positions are zero-based; columns count UTF-8 bytes,
    matching Tree-sitter's points. ``source_range`` contains the original
    bytes covered by the ERROR or MISSING node (empty for a missing node).
    Only the canonical language identifier ``"python"`` is supported.
    """
    if language != "python":
        raise UnsupportedLanguageError(
            f"Unsupported language {language!r}; only 'python' is supported."
        )

    source_bytes = source.encode("utf-8") if isinstance(source, str) else source
    parser = Parser(_PYTHON_LANGUAGE)
    tree = parser.parse(source_bytes)
    root_node = tree.root_node
    errors = _collect_syntax_errors(root_node, source_bytes)
    has_error = root_node.has_error

    return ParseResult(
        tree=tree,
        root_node=root_node,
        has_error=has_error,
        errors=errors,
        language=language,
        success=not has_error,
    )
