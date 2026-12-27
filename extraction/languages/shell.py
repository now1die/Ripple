"""Shell scripts: functions, the commands that call them, and sourced files."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable, Mapping

from tree_sitter import Node

from extraction.ast_extractor import CodeEntity, ExtractionResult, Relationship
from extraction.languages.base import Project
from extraction.languages.builder import Builder, Scope, text, walk
from extraction.languages.linking import HIDDEN, Found, ImportLink, Linker, SourceFile
from ingestion.parser import parse_source

_COMMAND = re.compile(r"[A-Za-z_][\w:+-]*")
# "$(dirname "$0")/x.sh" and similar ways to say "next to this file".
_OWN_DIRECTORY = re.compile(
    r"""(?x)^(?:
        \$\(\s*dirname\s+(?:--\s+)?"?\$\{?(?:0|BASH_SOURCE(?:\[0\])?)\}?"?\s*\)
      | \$\{(?:0|BASH_SOURCE(?:\[0\])?)%/\*\}
    )/"""
)


class _ShellLinker(Linker):
    ecosystem = "shell"

    def link(self) -> dict[str, ExtractionResult]:
        self.sourced: dict[str, list[CodeEntity | None]] = {}
        return super().link()

    def link_import(self, file: SourceFile, item: Relationship) -> ImportLink:
        module = item.attributes["imported_module"]
        found = set()
        if not re.search(r"[$`*?]", module) and not module.startswith(("/", "~")):
            directory = posixpath.dirname(file.path)
            # A plain path starts where the script is run from, which is usually
            # its own folder or the top of the repository.
            for start in (directory,) if item.attributes["beside_file"] else (directory, ""):
                target = self.project.modules.get(posixpath.normpath(posixpath.join(start, module)))
                if target is not None:
                    found.add(target.id)
                    entity = target
        self.sourced.setdefault(file.module.id, []).append(entity if len(found) == 1 else None)
        if len(found) == 1:
            return ImportLink(targets=(entity,))
        return ImportLink(ambiguous=len(found) > 1)

    def visible(self, file: SourceFile, entity: CodeEntity, name: str) -> Found:
        seen = {file.module.id}
        queue = list(self.sourced.get(file.module.id, ()))
        found: list[CodeEntity] = []
        unknown = False
        while queue:
            module = queue.pop(0)
            if module is None:
                unknown = True
            elif module.id not in seen:
                seen.add(module.id)
                found.extend(self.children[module.id].get(name, ()))
                queue.extend(self.sourced.get(module.id, ()))
        return tuple(found) or (HIDDEN if unknown else None)


class ShellAdapter:
    languages = frozenset({"shell"})

    def extractor_name(self, language: str) -> str:
        return "tree-sitter-bash"

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        result = parse_source(content, language)
        builder = Builder(result, file_path, file_path)

        def visit(node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
            if node.type == "function_definition":
                name = text(node.child_by_field_name("name"))
                # Functions are global, wherever they are written.
                inner = builder.declare(node, "function", name, builder.root, kind="function")
                return [(child, inner) for child in node.children_by_field_name("body")]
            if node.type != "command":
                return None
            name = text(node.child_by_field_name("name"))
            arguments = node.children_by_field_name("argument")
            if name in {"source", "."} and arguments:
                path = text(arguments[0]).replace('"', "").replace("'", "")
                own = re.sub(r"\$\(\s*dirname\s+([^)]*)\)", r"$(dirname \1)", path)
                beside = _OWN_DIRECTORY.match(own)
                if beside:
                    path = own[beside.end() :]
                builder.add_import(
                    node, scope, path, style="source", beside_file=bool(beside)
                )
                return None
            path = [name] if _COMMAND.fullmatch(name) else None
            builder.add_call(node, scope, name if path else "$", len(arguments), "command", path)
            return None

        walk(result.root_node, builder.root, visit)
        return builder.finish()

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        return _ShellLinker(results, project).link()
