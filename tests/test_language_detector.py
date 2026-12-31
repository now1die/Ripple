"""Tests for source language and non-source format detection."""

from pathlib import Path

import pytest

from ingestion.language_detector import LanguageDetection, detect_language


@pytest.mark.parametrize(
    ("extension", "language"),
    [
        (".py", "python"),
        (".pyw", "python"),
        (".js", "javascript"),
        (".mjs", "javascript"),
        (".cjs", "javascript"),
        (".ts", "typescript"),
        (".mts", "typescript"),
        (".cts", "typescript"),
        (".tsx", "tsx"),
        (".jsx", "jsx"),
        (".java", "java"),
        (".c", "c"),
        (".cpp", "cpp"),
        (".cc", "cpp"),
        (".cxx", "cpp"),
        (".hpp", "cpp"),
        (".hh", "cpp"),
        (".hxx", "cpp"),
        (".go", "go"),
        (".rs", "rust"),
        (".rb", "ruby"),
        (".php", "php"),
        (".cs", "csharp"),
        (".swift", "swift"),
        (".kt", "kotlin"),
        (".kts", "kotlin"),
        (".sh", "shell"),
        (".bash", "shell"),
        (".html", "html"),
        (".htm", "html"),
        (".css", "css"),
        (".scss", "scss"),
        (".sass", "sass"),
        (".less", "less"),
    ],
)
def test_detects_supported_source_extensions(
    extension: str, language: str
) -> None:
    assert detect_language(f"source{extension}") == LanguageDetection(
        language=language,
        category="source" if extension not in {".html", ".htm"} else "markup",
    )


def test_reports_ambiguous_c_header_without_guessing() -> None:
    assert detect_language("include/api.h") == LanguageDetection(
        language=None,
        category="ambiguous",
        format="c-or-cpp-header",
    )


@pytest.mark.parametrize(
    ("file_path", "format_name", "category"),
    [
        ("data.json", "json", "data"),
        ("data.yaml", "yaml", "data"),
        ("data.yml", "yaml", "data"),
        ("settings.toml", "toml", "config"),
        ("document.xml", "xml", "markup"),
        ("README.md", "markdown", "documentation"),
        ("README.markdown", "markdown", "documentation"),
        ("guide.rst", "restructuredtext", "documentation"),
        ("notes.txt", "text", "documentation"),
        ("table.csv", "csv", "data"),
        ("table.tsv", "tsv", "data"),
        ("settings.ini", "ini", "config"),
        ("settings.cfg", "config", "config"),
        ("settings.conf", "config", "config"),
        ("app.properties", "properties", "config"),
        (".gitignore", "gitignore", "config"),
        (".dockerignore", "dockerignore", "config"),
        (".editorconfig", "editorconfig", "config"),
        (".env", "env", "config"),
        ("Dockerfile", "dockerfile", "config"),
        ("Makefile", "makefile", "config"),
        ("image.svg", "svg", "markup"),
        ("image.png", "png", "binary"),
        ("image.jpeg", "jpeg", "binary"),
        ("archive.zip", "zip", "binary"),
        ("application.exe", "executable", "binary"),
        ("module.pyc", "python-bytecode", "binary"),
    ],
)
def test_detects_known_non_source_formats(
    file_path: str, format_name: str, category: str
) -> None:
    assert detect_language(file_path) == LanguageDetection(
        language=None,
        category=category,
        format=format_name,
    )


def test_detects_uppercase_extension() -> None:
    assert detect_language("module.PY") == LanguageDetection("python", "source")


def test_detects_language_from_last_extension_of_compound_filename() -> None:
    assert detect_language("component.test.ts") == LanguageDetection(
        "typescript",
        "source",
    )


def test_detects_uppercase_non_source_extension() -> None:
    assert detect_language("CONFIG.JSON") == LanguageDetection(
        None,
        "data",
        "json",
    )


def test_pathlib_path_input() -> None:
    assert detect_language(Path("src") / "module.py") == LanguageDetection(
        "python",
        "source",
    )


@pytest.mark.parametrize(
    "file_path",
    [
        r"C:\projects\demo\module.PY",
        "C:/projects/demo/module.PY",
    ],
)
def test_detects_language_from_windows_style_paths(file_path: str) -> None:
    assert detect_language(file_path) == LanguageDetection("python", "source")


def test_detects_language_from_unix_style_path() -> None:
    assert detect_language("/projects/demo/module.py") == LanguageDetection(
        "python",
        "source",
    )


def test_hidden_unknown_file_is_not_mistaken_for_an_extension() -> None:
    assert detect_language(".gitignore.backup") == LanguageDetection(
        None,
        "unknown",
    )


def test_gitkeep_is_a_placeholder_only_with_empty_content() -> None:
    assert detect_language("output/.gitkeep") == LanguageDetection(
        None,
        "unknown",
    )
    assert detect_language("output/.gitkeep", content=b"") == LanguageDetection(
        None,
        "placeholder",
        "gitkeep",
    )
    assert detect_language(
        "output/.gitkeep",
        content=b"not empty",
    ) == LanguageDetection(None, "unknown")


@pytest.mark.parametrize("file_path", ["README", "LICENSE", ".hidden", ""])
def test_files_without_extensions_are_unknown(file_path: str) -> None:
    assert detect_language(file_path) == LanguageDetection(None, "unknown")


def test_unknown_extension_is_not_guessed_as_a_language() -> None:
    assert detect_language("source.unrecognized") == LanguageDetection(
        None,
        "unknown",
    )
