"""CSS, SCSS, Sass and Less.

These have no classes or calls in the usual sense, so only imports, mixins and
functions are read. A small scanner finds them instead of Tree-sitter, whose SCSS
grammar rejects common code such as ``@use 'x' as y`` and which has no grammar for
indented Sass. It does not check syntax, so it never reports syntax errors.
The parse outcome remains unsuccessful to signal that the scan is not complete.
"""

from __future__ import annotations

import bisect
import posixpath
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import NamedTuple

from extraction.ast_extractor import CodeEntity, ExtractionResult, Relationship
from extraction.languages.base import Project
from extraction.languages.builder import Builder, Scope, parameter
from extraction.languages.linking import HIDDEN, Found, ImportLink, Linker, SourceFile
from ingestion.parser import ParseResult

_NAME = r"[A-Za-z_][\w-]*"
_COMMENT_OR_STRING = re.compile(
    r"""/\*.*?(?:\*/|\Z)|(?P<line>(?<!:)//[^\n]*)|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'""",
    re.DOTALL,
)
_IMPORT = re.compile(r"@(?P<rule>import|use|forward)\b(?P<rest>[^;{}\n]*(?:,\s*\n[^;{}\n]*)*)")
_STRING = re.compile(r"""url\(\s*(?P<url>[^'")\s]+)\s*\)|(?P<quote>["'])(?P<value>[^"'\n]*)(?P=quote)""")
_MIXIN = re.compile(rf"(?:@mixin\s+|^[ \t]*=)(?P<name>{_NAME})\s*(?P<args>\([^{{}}]*?\))?", re.MULTILINE)
_FUNCTION = re.compile(rf"@function\s+(?P<name>{_NAME})\s*(?P<args>\([^{{}}]*?\))?")
_INCLUDE = re.compile(rf"(?:@include\s+|^[ \t]*\+)(?P<name>{_NAME}(?:\.{_NAME})?)", re.MULTILINE)
_USE_FUNCTION = re.compile(rf"(?<![\w.@$-])(?P<name>(?:{_NAME}\.)?{_NAME})\(")
_LESS_MIXIN = re.compile(rf"(?m)^[ \t]*[.#](?P<name>{_NAME})\s*(?P<args>\([^{{}};]*?\))[^;{{}}]*\{{")
_LESS_CALL = re.compile(rf"(?m)(?:^|[;{{])[ \t]*[.#](?P<name>{_NAME})\s*(?:\([^{{}};]*\))?\s*(?:!important\s*)?;")


class _Point(NamedTuple):
    row: int
    column: int


@dataclass(frozen=True)
class _Range:
    """A part of the source, with what the builder needs of a syntax node."""

    text: bytes
    start_point: _Point
    end_point: _Point
    start: int
    end: int


class _Source:
    def __init__(self, content: bytes, line_comments: bool) -> None:
        # Latin-1 keeps one character for every byte, so offsets are byte offsets.
        self.content = content
        self.text = content.decode("latin-1")
        self.lines = [0, *(match.end() for match in re.finditer("\n", self.text))]

        def blank(match: re.Match[str]) -> str:
            value = match[0]
            if value.startswith("/*") or (match["line"] and line_comments):
                return re.sub(r"[^\n]", " ", value)
            return value

        self.code = _COMMENT_OR_STRING.sub(blank, self.text)

    def point(self, offset: int) -> _Point:
        row = bisect.bisect_right(self.lines, offset) - 1
        return _Point(row, offset - self.lines[row])

    def range(self, start: int, end: int) -> _Range:
        return _Range(self.content[start:end], self.point(start), self.point(end), start, end)

    def decode(self, value: str) -> str:
        return value.encode("latin-1").decode("utf-8", "replace")

    def block_end(self, offset: int, indented: bool) -> int:
        """Return where the block that starts after ``offset`` ends."""
        if indented:
            line = self.lines[self.point(offset).row]
            depth = len(self.code[line:]) - len(self.code[line:].lstrip(" \t"))
            for start in self.lines[self.point(offset).row + 1 :]:
                rest = self.code[start:].split("\n", 1)[0]
                if rest.strip() and len(rest) - len(rest.lstrip(" \t")) <= depth:
                    return start
            return len(self.code)
        level = 0
        for match in re.compile(r"[{}]").finditer(self.code, offset):
            level += 1 if match[0] == "{" else -1
            if level <= 0:
                return match.end()
        return len(self.code)


def _parameters(value: str | None) -> list[dict[str, object]]:
    items = [item.strip() for item in (value or "()")[1:-1].split(",") if item.strip()]
    return [
        parameter(
            item.split(":")[0].removesuffix("...").strip(),
            None,
            item,
            optional=":" in item,
            variadic=item.endswith("..."),
        )
        for item in items
    ]


class _StyleLinker(Linker):
    ecosystem = "css"

    def find_file(self, file: SourceFile, module: str) -> str | None:
        directory = posixpath.dirname(file.path)
        path = posixpath.normpath(posixpath.join(directory, module))
        if path in self.project.modules:
            return path
        folder, name = posixpath.split(path)
        for extension in (".scss", ".sass", ".less", ".css"):
            for candidate in (
                f"{path}{extension}",
                posixpath.join(folder, f"_{name}{extension}"),
                f"{path}/_index{extension}",
                f"{path}/index{extension}",
            ):
                if candidate in self.project.modules:
                    return candidate
        partial = posixpath.join(folder, f"_{name}")
        return partial if partial in self.project.modules else None

    def link_import(self, file: SourceFile, item: Relationship) -> ImportLink:
        module = item.attributes["imported_module"]
        rule, alias = item.attributes["style"], item.attributes["alias"]
        path = self.find_file(file, module) if "://" not in module else None
        target = self.project.modules.get(path or "")
        if rule == "use" and alias != "*":
            name = alias or posixpath.splitext(posixpath.basename(module))[0].lstrip("_")
            file.bindings[name.rpartition(":")[2]] = (target,) if target else HIDDEN
        elif target is not None and target.id in self.entities:
            self.opened.setdefault(file.module.id, []).append((rule, target))
        elif target is None:
            self.opened.setdefault(file.module.id, []).append((rule, None))
        if target is not None:
            return ImportLink(targets=(target,))
        if module.startswith("sass:"):
            return ImportLink(external=module)
        if match := re.match(r"(?:https?:)?//([^/?#]+)", module):
            return ImportLink(external=match[1])
        if module.startswith("~"):
            parts = module[1:].split("/")
            return ImportLink(external="/".join(parts[: 2 if parts[0].startswith("@") else 1]))
        return ImportLink()

    def is_standard_library(self, module: str) -> bool | None:
        return module.startswith("sass:")

    def offered(
        self, module: CodeEntity, name: str, seen: set[str], rules: set[str]
    ) -> tuple[list[CodeEntity], bool]:
        """Find a name in a file and in what it passes on, and say if some is unknown."""
        if module.id in seen:
            return [], False
        seen.add(module.id)
        if own := self.children[module.id].get(name):
            return own[-1:], False  # A later definition replaces an earlier one.
        found: list[CodeEntity] = []
        unknown = False
        for rule, target in self.opened.get(module.id, ()):
            if rule not in rules:
                continue
            if target is None:
                unknown = True
                continue
            more, more_unknown = self.offered(target, name, seen, {"import", "forward"})
            found.extend(more)
            unknown |= more_unknown
        return found, unknown

    def visible(self, file: SourceFile, entity: CodeEntity, name: str) -> Found:
        try:
            found, unknown = self.offered(file.module, name, set(), {"import", "use"})
        except RecursionError:
            return HIDDEN  # A very long chain of files.
        if found:
            return tuple({item.id: item for item in found}.values())
        return HIDDEN if unknown else None

    def module_member(self, module: CodeEntity, name: str) -> Found:
        try:
            return tuple(self.offered(module, name, set(), {"import", "forward"})[0]) or None
        except RecursionError:
            return HIDDEN

    def link(self) -> dict[str, ExtractionResult]:
        # File -> what it opens by "@import", "@use ... as *" and "@forward".
        self.opened: dict[str, list[tuple[str, CodeEntity | None]]] = {}
        linked = super().link()
        # Unknown functions are nearly always part of CSS, such as rgba().
        return {
            path: replace(
                result,
                relationships=tuple(
                    item
                    for item in result.relationships
                    if item.attributes.get("call_category") != "function"
                    or item.target_entity_id is not None
                ),
            )
            for path, result in linked.items()
        }


class StyleAdapter:
    languages = frozenset({"css", "scss", "sass", "less"})

    def extractor_name(self, language: str) -> str:
        return "style-scanner"

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        source = _Source(content, line_comments=language != "css")
        whole = source.range(0, len(content))
        builder = Builder(
            ParseResult(None, whole, False, (), language, False), file_path, file_path
        )
        blocks: list[tuple[int, int, Scope]] = []
        definitions = []
        if language in {"scss", "sass"}:
            definitions = [(_MIXIN, "mixin"), (_FUNCTION, "function")]
        elif language == "less":
            definitions = [(_LESS_MIXIN, "mixin")]
        for pattern, kind in definitions:
            for match in pattern.finditer(source.code):
                if match[0].lstrip().startswith("=") and language != "sass":
                    continue
                end = source.block_end(match.start("name"), language == "sass")
                blocks.append(
                    (
                        match.start(),
                        end,
                        builder.declare(
                            source.range(match.start(), end),
                            "function",
                            match["name"],
                            builder.root,
                            kind=kind,
                            parameters=_parameters(match["args"]),
                        ),
                    )
                )

        def scope_at(offset: int) -> Scope:
            around = [item for item in blocks if item[0] <= offset < item[1]]
            return max(around, key=lambda item: item[0])[2] if around else builder.root

        for match in _IMPORT.finditer(source.code):
            rest = match["rest"]
            if language == "sass" and not _STRING.search(rest):
                names = [(item.strip(), 0) for item in rest.split(",") if item.strip()]
            else:
                names = [
                    (item["url"] or item["value"], item.start())
                    for item in _STRING.finditer(rest.partition(" with ")[0])
                ]
            alias = re.search(r"\bas\s+(\*|[\w-]+)", rest)
            for name, _ in names:
                builder.add_import(
                    source.range(match.start(), match.end()),
                    scope_at(match.start()),
                    source.decode(name),
                    None,
                    alias[1] if alias and match["rule"] == "use" else None,
                    style=match["rule"],
                )
        calls = []
        if language in {"scss", "sass"}:
            calls = [(_INCLUDE, "include"), (_USE_FUNCTION, "function")]
        elif language == "less":
            calls = [(_LESS_CALL, "include")]
        for pattern, category in calls:
            for match in pattern.finditer(source.code):
                if match[0].lstrip().startswith("+") and language != "sass":
                    continue
                before = source.code[: match.start()].rstrip()[-12:]
                if category == "function" and before.endswith(("@mixin", "@function", "@include")):
                    continue
                builder.add_call(
                    source.range(match.start("name"), match.end("name")),
                    scope_at(match.start("name")),
                    match["name"],
                    None,
                    category,
                    match["name"].split("."),
                )
        return builder.finish()

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        return _StyleLinker(results, project).link()
