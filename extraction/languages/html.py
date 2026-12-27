"""HTML: the scripts and stylesheets that a page loads."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable, Mapping

from tree_sitter import Node

from extraction.ast_extractor import ExtractionResult, Relationship
from extraction.languages.base import Project
from extraction.languages.builder import Builder, Scope, children, text, walk
from extraction.languages.linking import ImportLink, Linker, SourceFile
from ingestion.parser import parse_source

_TEMPLATE = re.compile(r"\{\{|\{%|<%|\$\{|<\?")


def _attributes(tag: Node) -> dict[str, str]:
    found = {}
    for item in children(tag, "attribute"):
        name = text(next(children(item, "attribute_name"), None)).lower()
        value = next(children(item, "quoted_attribute_value", "attribute_value"), None)
        found[name] = text(value).strip("\"'")
    return found


class _HtmlLinker(Linker):
    ecosystem = "web"

    def link_import(self, file: SourceFile, item: Relationship) -> ImportLink:
        address = item.attributes["imported_module"]
        if match := re.match(r"(?:https?:)?//([^/?#]+)", address):
            return ImportLink(external=match[1])
        path = re.split(r"[?#]", address)[0]
        directory = posixpath.dirname(file.path)
        if not path.startswith("/"):
            found = self.project.modules.get(posixpath.normpath(posixpath.join(directory, path)))
            return ImportLink(targets=(found,)) if found else ImportLink()
        # "/main.js" starts at the site's root, which is a folder around the page.
        while True:
            found = self.project.modules.get(posixpath.join(directory, path[1:]))
            if found:
                return ImportLink(targets=(found,))
            if not directory:
                return ImportLink()
            directory = posixpath.dirname(directory)


class HtmlAdapter:
    languages = frozenset({"html"})

    def extractor_name(self, language: str) -> str:
        return "tree-sitter-html"

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        result = parse_source(content, language)
        builder = Builder(result, file_path, file_path)

        def visit(node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
            if node.type not in {"start_tag", "self_closing_tag"}:
                return None
            name = text(next(children(node, "tag_name"), None)).lower()
            attributes = _attributes(node)
            address = None
            if name == "script":
                address = attributes.get("src")
            elif name == "link" and "stylesheet" in attributes.get("rel", "").lower().split():
                address = attributes.get("href")
            # Addresses that a template fills in are not known here.
            if address and not _TEMPLATE.search(address) and not address.startswith("data:"):
                builder.add_import(node, scope, address, style=name)
            return []

        walk(result.root_node, builder.root, visit)
        return builder.finish()

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        return _HtmlLinker(results, project).link()
