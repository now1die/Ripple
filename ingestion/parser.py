"""Parse source code with Tree-sitter."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import cache
from typing import Literal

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
    """The syntax tree and any syntax issues found while parsing."""

    tree: Tree
    root_node: Node
    has_error: bool
    errors: tuple[SyntaxErrorInfo, ...]
    language: str
    success: bool


# Detected language -> grammar package and the function that returns the grammar.
_GRAMMARS: dict[str, tuple[str, str]] = {
    "python": ("tree_sitter_python", "language"),
    "javascript": ("tree_sitter_javascript", "language"),
    "jsx": ("tree_sitter_javascript", "language"),
    "typescript": ("tree_sitter_typescript", "language_typescript"),
    "tsx": ("tree_sitter_typescript", "language_tsx"),
    "html": ("tree_sitter_html", "language"),
    "java": ("tree_sitter_java", "language"),
    "go": ("tree_sitter_go", "language"),
    "kotlin": ("tree_sitter_kotlin", "language"),
    "csharp": ("tree_sitter_c_sharp", "language"),
    "php": ("tree_sitter_php", "language_php"),
    "rust": ("tree_sitter_rust", "language"),
    "swift": ("tree_sitter_swift", "language"),
    "ruby": ("tree_sitter_ruby", "language"),
    "c": ("tree_sitter_c", "language"),
    "cpp": ("tree_sitter_cpp", "language"),
    "shell": ("tree_sitter_bash", "language"),
}


@cache
def _grammar(language: str) -> Language:
    """Load a grammar when it is first needed."""
    package, function = _GRAMMARS[language]
    return Language(getattr(importlib.import_module(package), function)())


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


def parse_source(
    source: str | bytes, language: str = "python", original: bytes | None = None
) -> ParseResult:
    """Parse source and report Tree-sitter syntax errors.

    Error line and column positions are zero-based; columns count UTF-8 bytes,
    matching Tree-sitter's points. ``source_range`` contains the original
    bytes covered by the ERROR or MISSING node (empty for a missing node).
    ``language`` is a name used by ``language_detector``. If ``source`` was changed
    before parsing, ``original`` is the unchanged code, with the same length.
    """
    if language not in _GRAMMARS:
        raise UnsupportedLanguageError(
            f"Unsupported language {language!r}; supported are "
            f"{', '.join(sorted(_GRAMMARS))}."
        )

    source_bytes = source.encode("utf-8") if isinstance(source, str) else source
    parser = Parser(_grammar(language))
    tree = parser.parse(source_bytes)
    root_node = tree.root_node
    errors = _collect_syntax_errors(root_node, original or source_bytes)
    has_error = root_node.has_error

    return ParseResult(
        tree=tree,
        root_node=root_node,
        has_error=has_error,
        errors=errors,
        language=language,
        success=not has_error,
    )
