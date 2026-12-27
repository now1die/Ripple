"""Language adapters: one per group of languages that can refer to each other.

An adapter turns one file into an ``ExtractionResult`` and then links the
relationships between the files of its languages. Everything after that, such as
the graph and the exports, is shared and does not depend on the language.
"""

from __future__ import annotations

from extraction.languages.base import LanguageAdapter, Project
from extraction.languages.cfamily import CAdapter
from extraction.languages.csharp import CSharpAdapter
from extraction.languages.golang import GoAdapter
from extraction.languages.html import HtmlAdapter
from extraction.languages.javascript import JavaScriptAdapter
from extraction.languages.jvm import JvmAdapter
from extraction.languages.php import PhpAdapter
from extraction.languages.python import PythonAdapter
from extraction.languages.ruby import RubyAdapter
from extraction.languages.rust import RustAdapter
from extraction.languages.shell import ShellAdapter
from extraction.languages.styles import StyleAdapter
from extraction.languages.swift import SwiftAdapter

ADAPTERS: tuple[LanguageAdapter, ...] = (
    PythonAdapter(),
    JavaScriptAdapter(),
    HtmlAdapter(),
    StyleAdapter(),
    ShellAdapter(),
    JvmAdapter(),
    GoAdapter(),
    CSharpAdapter(),
    PhpAdapter(),
    RustAdapter(),
    SwiftAdapter(),
    RubyAdapter(),
    CAdapter(),
)

_ADAPTER_OF = {
    language: adapter for adapter in ADAPTERS for language in adapter.languages
}
SUPPORTED_LANGUAGES = frozenset(_ADAPTER_OF)


def adapter_for(language: str | None) -> LanguageAdapter | None:
    """Return the adapter of a detected language, or None if it is not analyzed."""
    return _ADAPTER_OF.get(language) if language is not None else None


__all__ = [
    "ADAPTERS",
    "LanguageAdapter",
    "Project",
    "SUPPORTED_LANGUAGES",
    "adapter_for",
]
