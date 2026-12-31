"""Identify source languages and common non-source file formats."""

from __future__ import annotations

import re
from dataclasses import dataclass
from os import fspath
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal


Category = Literal[
    "source",
    "data",
    "markup",
    "documentation",
    "config",
    "binary",
    "placeholder",
    "unknown",
    "ambiguous",
]


Origin = Literal["first_party", "generated", "vendored"]


@dataclass(frozen=True)
class FileOrigin:
    """Whether a file is the project's own code, and why if it is not."""

    origin: Origin = "first_party"
    reason: str | None = None


@dataclass(frozen=True)
class LanguageDetection:
    """The detected language or format and its broad file category."""

    language: str | None
    category: Category
    format: str | None = None


_EXTENSION_DETECTIONS: dict[str, LanguageDetection] = {
    ".py": LanguageDetection("python", "source"),
    ".pyw": LanguageDetection("python", "source"),
    ".js": LanguageDetection("javascript", "source"),
    ".mjs": LanguageDetection("javascript", "source"),
    ".cjs": LanguageDetection("javascript", "source"),
    ".ts": LanguageDetection("typescript", "source"),
    ".mts": LanguageDetection("typescript", "source"),
    ".cts": LanguageDetection("typescript", "source"),
    ".tsx": LanguageDetection("tsx", "source"),
    ".jsx": LanguageDetection("jsx", "source"),
    ".java": LanguageDetection("java", "source"),
    ".c": LanguageDetection("c", "source"),
    ".h": LanguageDetection(None, "ambiguous", "c-or-cpp-header"),
    ".cpp": LanguageDetection("cpp", "source"),
    ".cc": LanguageDetection("cpp", "source"),
    ".cxx": LanguageDetection("cpp", "source"),
    ".hpp": LanguageDetection("cpp", "source"),
    ".hh": LanguageDetection("cpp", "source"),
    ".hxx": LanguageDetection("cpp", "source"),
    ".go": LanguageDetection("go", "source"),
    ".rs": LanguageDetection("rust", "source"),
    ".rb": LanguageDetection("ruby", "source"),
    ".php": LanguageDetection("php", "source"),
    ".cs": LanguageDetection("csharp", "source"),
    ".swift": LanguageDetection("swift", "source"),
    ".kt": LanguageDetection("kotlin", "source"),
    ".kts": LanguageDetection("kotlin", "source"),
    ".sh": LanguageDetection("shell", "source"),
    ".bash": LanguageDetection("shell", "source"),
    ".html": LanguageDetection("html", "markup"),
    ".htm": LanguageDetection("html", "markup"),
    ".css": LanguageDetection("css", "source"),
    ".scss": LanguageDetection("scss", "source"),
    ".sass": LanguageDetection("sass", "source"),
    ".less": LanguageDetection("less", "source"),
    ".json": LanguageDetection(None, "data", "json"),
    ".yaml": LanguageDetection(None, "data", "yaml"),
    ".yml": LanguageDetection(None, "data", "yaml"),
    ".toml": LanguageDetection(None, "config", "toml"),
    ".xml": LanguageDetection(None, "markup", "xml"),
    ".md": LanguageDetection(None, "documentation", "markdown"),
    ".markdown": LanguageDetection(None, "documentation", "markdown"),
    ".rst": LanguageDetection(None, "documentation", "restructuredtext"),
    ".txt": LanguageDetection(None, "documentation", "text"),
    ".text": LanguageDetection(None, "documentation", "text"),
    ".csv": LanguageDetection(None, "data", "csv"),
    ".tsv": LanguageDetection(None, "data", "tsv"),
    ".ini": LanguageDetection(None, "config", "ini"),
    ".cfg": LanguageDetection(None, "config", "config"),
    ".conf": LanguageDetection(None, "config", "config"),
    ".properties": LanguageDetection(None, "config", "properties"),
    ".editorconfig": LanguageDetection(None, "config", "editorconfig"),
    ".svg": LanguageDetection(None, "markup", "svg"),
    ".png": LanguageDetection(None, "binary", "png"),
    ".jpg": LanguageDetection(None, "binary", "jpeg"),
    ".jpeg": LanguageDetection(None, "binary", "jpeg"),
    ".gif": LanguageDetection(None, "binary", "gif"),
    ".bmp": LanguageDetection(None, "binary", "bmp"),
    ".tif": LanguageDetection(None, "binary", "tiff"),
    ".tiff": LanguageDetection(None, "binary", "tiff"),
    ".webp": LanguageDetection(None, "binary", "webp"),
    ".ico": LanguageDetection(None, "binary", "ico"),
    ".icns": LanguageDetection(None, "binary", "icns"),
    ".pdf": LanguageDetection(None, "binary", "pdf"),
    ".zip": LanguageDetection(None, "binary", "zip"),
    ".gz": LanguageDetection(None, "binary", "gzip"),
    ".tar": LanguageDetection(None, "binary", "tar"),
    ".7z": LanguageDetection(None, "binary", "7zip"),
    ".rar": LanguageDetection(None, "binary", "rar"),
    ".exe": LanguageDetection(None, "binary", "executable"),
    ".dll": LanguageDetection(None, "binary", "shared-library"),
    ".so": LanguageDetection(None, "binary", "shared-library"),
    ".dylib": LanguageDetection(None, "binary", "shared-library"),
    ".o": LanguageDetection(None, "binary", "object-file"),
    ".obj": LanguageDetection(None, "binary", "object-file"),
    ".class": LanguageDetection(None, "binary", "java-class"),
    ".pyc": LanguageDetection(None, "binary", "python-bytecode"),
}

_SPECIAL_FILENAMES: dict[str, LanguageDetection] = {
    ".gitignore": LanguageDetection(None, "config", "gitignore"),
    ".dockerignore": LanguageDetection(None, "config", "dockerignore"),
    ".editorconfig": LanguageDetection(None, "config", "editorconfig"),
    ".env": LanguageDetection(None, "config", "env"),
    "dockerfile": LanguageDetection(None, "config", "dockerfile"),
    "makefile": LanguageDetection(None, "config", "makefile"),
}


def _path_parts(file_path: str | Path) -> tuple[str, str]:
    path_text = fspath(file_path)
    if "\\" in path_text or PureWindowsPath(path_text).drive:
        parsed_path = PureWindowsPath(path_text)
    else:
        parsed_path = PurePosixPath(path_text)
    return parsed_path.name.casefold(), parsed_path.suffix.casefold()


def detect_language(
    file_path: str | Path,
    *,
    content: bytes | None = None,
) -> LanguageDetection:
    """Detect a file's language or format from its path and optional content.

    Non-source files have ``language=None`` and identify their format in
    ``format``. Unknown extensions have ``category="unknown"``. The ``.h``
    extension is reported as ambiguous because it is commonly used by both C
    and C++ headers. An empty ``.gitkeep`` is recognized as a placeholder only
    when its verified content is provided.
    """
    file_name, extension = _path_parts(file_path)
    if file_name == ".gitkeep" and content == b"":
        return LanguageDetection(None, "placeholder", "gitkeep")
    detection = _SPECIAL_FILENAMES.get(file_name)
    if detection is not None:
        return detection
    return _EXTENSION_DETECTIONS.get(
        extension,
        LanguageDetection(None, "unknown"),
    )


_VENDOR_DIRECTORIES = {
    "_vendor",
    "bower_components",
    "node_modules",
    "site-packages",
    "third_party",
    "third-party",
    "thirdparty",
    "vendor",
    "vendored",
}
_GENERATED_SUFFIXES = (
    "_pb2.py",
    "_pb2.pyi",
    "_pb2_grpc.py",
    ".pb.go",
    ".pb.cc",
    ".pb.h",
    ".min.js",
    ".min.css",
)
# Markers count only in comments near the top, where generators put them.
_GENERATED_MARKER = re.compile(
    rb"^\s*(?:#|//|/\*|\*|--|;|<!--).*(?:@generated\b|\bdo not edit\b|"
    rb"\bauto-?generated\b|\bautomatically generated\b|\bcode generated by\b)",
    re.IGNORECASE,
)
_MARKER_LINES = 10


def detect_origin(file_path: str | Path, content: bytes) -> FileOrigin:
    """Identify vendored and generated files by common conventions.

    This is a label only: such files are still analyzed. Files that follow no
    known convention are reported as first party.
    """
    path_text = fspath(file_path).replace("\\", "/")
    parts = PurePosixPath(path_text.casefold()).parts
    for directory in parts[:-1]:
        if directory in _VENDOR_DIRECTORIES:
            return FileOrigin("vendored", f"directory:{directory}")
    for suffix in _GENERATED_SUFFIXES:
        if parts and parts[-1].endswith(suffix):
            return FileOrigin("generated", f"suffix:{suffix}")
    for line in content[:4096].splitlines()[:_MARKER_LINES]:
        if _GENERATED_MARKER.search(line):
            return FileOrigin("generated", "header_comment")
    return FileOrigin()
