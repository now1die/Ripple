"""Tests for the Tree-sitter Python parser."""

import pytest

from ingestion.parser import (
    ParseResult,
    UnsupportedLanguageError,
    parse_source,
)


def test_parses_valid_python_source() -> None:
    result = parse_source("value = 42\n")

    assert isinstance(result, ParseResult)
    assert result.success is True
    assert result.has_error is False
    assert result.errors == ()
    assert result.language == "python"
    assert result.root_node.type == "module"
    assert result.tree.root_node == result.root_node
    assert result.root_node.named_children[0].type == "expression_statement"


def test_parses_function_and_class_definitions() -> None:
    source = (
        "class Greeter:\n"
        "    def greet(self, name):\n"
        "        return f'Hello, {name}'\n"
        "\n"
        "def helper():\n"
        "    return Greeter()\n"
    )

    result = parse_source(source)

    assert result.success is True
    assert [node.type for node in result.root_node.named_children] == [
        "class_definition",
        "function_definition",
    ]
    assert result.root_node.named_children[0].child_by_field_name("name").text == b"Greeter"


def test_parses_import_statements() -> None:
    result = parse_source("import os\nfrom pathlib import Path\n")

    assert result.success is True
    assert [node.type for node in result.root_node.named_children] == [
        "import_statement",
        "import_from_statement",
    ]


def test_empty_source_is_valid_python() -> None:
    result = parse_source("")

    assert result.success is True
    assert result.has_error is False
    assert result.errors == ()
    assert result.root_node.type == "module"
    assert result.root_node.named_children == []


def test_reports_error_nodes_and_source_range() -> None:
    result = parse_source("x = [1,,]\n")

    assert result.success is False
    assert result.has_error is True
    assert len(result.errors) >= 1
    error = next(issue for issue in result.errors if issue.error_type == "ERROR")
    assert error.start_line == 0
    assert error.start_column == 7
    assert error.end_line == 0
    assert error.end_column == 8
    assert error.source_range == b","


def test_reports_missing_syntax_node_and_zero_based_location() -> None:
    result = parse_source("def f(:\n    return 1\n")

    assert result.success is False
    missing = [issue for issue in result.errors if issue.error_type == "MISSING"]
    assert len(missing) == 1
    assert missing[0].start_line == 0
    assert missing[0].start_column == 6
    assert missing[0].end_line == 0
    assert missing[0].end_column == 6
    assert missing[0].source_range == b""


def test_accepts_bytes_input() -> None:
    result = parse_source(b"value = 42\n")

    assert result.success is True
    assert result.root_node.named_children[0].type == "expression_statement"


def test_accepts_string_input() -> None:
    result = parse_source("value = 42\n")

    assert result.success is True
    assert result.root_node.named_children[0].type == "expression_statement"


def test_rejects_unsupported_language() -> None:
    with pytest.raises(UnsupportedLanguageError, match="only 'python' is supported"):
        parse_source("const value = 42;", language="javascript")


def test_reports_multiple_missing_nodes() -> None:
    source = "def f(:\n    pass\n\ndef g(:\n    pass\n"

    result = parse_source(source)

    missing = [issue for issue in result.errors if issue.error_type == "MISSING"]
    assert result.success is False
    assert len(missing) == 2
    assert [(issue.start_line, issue.start_column) for issue in missing] == [
        (0, 6),
        (3, 6),
    ]
