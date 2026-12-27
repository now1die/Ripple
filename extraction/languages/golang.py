"""Go."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable, Mapping

from tree_sitter import Node

from extraction.ast_extractor import CodeEntity, ExtractionResult, Relationship
from extraction.languages.base import Project
from extraction.languages.builder import (
    Builder,
    Scope,
    children,
    parameter,
    text,
    type_name,
    walk,
)
from extraction.languages.linking import HIDDEN, Found, ImportLink, Linker, Package, SourceFile
from ingestion.parser import parse_source

_TEST = re.compile(r"(?:Test|Benchmark|Fuzz|Example)(?![a-z])\w*")


def _package_key(directory: str, name: str) -> str:
    """Name a package by its folder, because different packages can share a name."""
    key = (directory or "(root)").replace(".", "·")
    return f"{key}_test" if name.endswith("_test") else key


def _plain_type(node: Node | None) -> str | None:
    """Return a type without pointers and type arguments."""
    value = re.sub(r"\[.*\]$", "", text(node).lstrip("*").strip(), flags=re.DOTALL)
    return type_name(value)


class _GoExtractor:
    def __init__(self, builder: Builder, is_test_file: bool) -> None:
        self.builder = builder
        self.is_test_file = is_test_file

    def parameters(self, node: Node | None) -> list[dict[str, object]]:
        found = []
        for item in children(node, "parameter_declaration", "variadic_parameter_declaration"):
            variadic = item.type == "variadic_parameter_declaration"
            declared = item.child_by_field_name("type")
            names = item.children_by_field_name("name") or [None]
            for name in names:
                found.append(
                    parameter(
                        text(name),
                        None if variadic else _plain_type(declared),
                        text(item),
                        variadic=variadic,
                    )
                )
        return found

    @staticmethod
    def result(node: Node) -> str | None:
        """Return the type of the first result, as in "(*Store, error)"."""
        result = node.child_by_field_name("result")
        if result is not None and result.type == "parameter_list":
            first = next(children(result), None)
            result = first.child_by_field_name("type") if first is not None else None
        return _plain_type(result)

    @staticmethod
    def value_type(node: Node | None) -> str | None:
        if node is not None and node.type == "unary_expression":
            node = node.child_by_field_name("operand")
        if node is None:
            return None
        if node.type == "composite_literal":
            return _plain_type(node.child_by_field_name("type"))
        if node.type == "call_expression":
            function = node.child_by_field_name("function")
            if text(function) == "new":
                return _plain_type(next(children(node.child_by_field_name("arguments")), None))
            return f"={text(function)}"
        return None

    def visit(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        kind = node.type
        if kind in {"function_declaration", "method_declaration"}:
            return self.visit_function(node, scope)
        if kind == "import_spec":
            path = text(node.child_by_field_name("path")).strip("\"`")
            self.builder.add_import(
                node, scope, path, None, text(node.child_by_field_name("name")) or None
            )
            return []
        if kind in {"type_spec", "type_alias"}:
            return self.visit_type(node, scope)
        if kind == "func_literal":
            inner = self.builder.anonymous(scope)
            for item in self.parameters(node.child_by_field_name("parameters")):
                self.builder.bind(inner, str(item["name"] or ""), item["type"])
            body = node.child_by_field_name("body")
            return [(body, inner)] if body is not None else []
        if kind in {"short_var_declaration", "range_clause", "receive_statement"}:
            left = list(children(node.child_by_field_name("left")))
            right = list(children(node.child_by_field_name("right")))
            if kind != "short_var_declaration":
                right = []
            for index, name in enumerate(left):
                if name.type != "identifier":
                    continue
                value = None
                if len(right) == len(left) or (index == 0 and len(right) == 1):
                    value = right[index]
                self.builder.bind(scope, text(name), self.value_type(value))
        elif kind in {"var_spec", "const_spec"}:
            declared = node.child_by_field_name("type")
            values = list(children(node.child_by_field_name("value")))
            names = node.children_by_field_name("name")
            for index, name in enumerate(names):
                value = values[index] if len(values) == len(names) else None
                self.builder.bind(
                    scope,
                    text(name),
                    _plain_type(declared) if declared is not None else self.value_type(value),
                )
        elif kind == "type_switch_statement":
            for name in children(node.child_by_field_name("alias"), "identifier"):
                self.builder.bind(scope, text(name))
        elif kind == "call_expression":
            arguments = node.child_by_field_name("arguments")
            values = [item for item in children(arguments) if item.type != "comment"]
            callee = re.sub(r"\[.*\]$", "", text(node.child_by_field_name("function")), flags=re.DOTALL)
            # f(g()) can pass several results, and f(list...) any number.
            is_countable = not (len(values) == 1 and values[0].type == "call_expression") and (
                not any(child.type == "..." for child in (arguments.children if arguments else ()))
            )
            self.builder.add_call(node, scope, callee, len(values) if is_countable else None)
        return None

    def visit_function(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        name = text(node.child_by_field_name("name"))
        receiver = next(children(node.child_by_field_name("receiver")), None)
        owner = _plain_type(receiver.child_by_field_name("type")) if receiver is not None else None
        is_test = self.is_test_file and owner is None and bool(_TEST.fullmatch(name))
        inner = self.builder.declare(
            node,
            "method" if owner else "function",
            name,
            scope,
            kind="method" if owner else "function",
            owner=owner,
            parameters=self.parameters(node.child_by_field_name("parameters")),
            is_test=is_test,
            returns=self.result(node),
            **({"test_framework": "go"} if is_test else {}),
        )
        if receiver is not None and owner:
            self.builder.bind(inner, text(receiver.child_by_field_name("name")), owner)
        body = node.child_by_field_name("body")
        return [(body, inner)] if body is not None else []

    def visit_type(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        declared = node.child_by_field_name("type")
        kinds = {"struct_type": "struct", "interface_type": "interface"}
        inner = self.builder.declare(
            node,
            "class",
            text(node.child_by_field_name("name")),
            scope,
            kind=kinds.get(declared.type if declared is not None else "", "type"),
        )
        if node.type == "type_alias" and (base := _plain_type(declared)):
            self.builder.add_base(declared, inner, base, "alias")
        if declared is None:
            return []
        for fields in children(declared, "field_declaration_list"):
            for item in children(fields, "field_declaration"):
                field_type = item.child_by_field_name("type")
                names = item.children_by_field_name("name")
                for name in names:
                    self.builder.bind(inner, text(name), _plain_type(field_type))
                if not names and (base := _plain_type(field_type)):
                    self.builder.add_base(item, inner, base, "embeds")
                    self.builder.bind(inner, base.rpartition(".")[2], base)
        for item in children(declared, "method_elem"):
            self.builder.declare(
                item,
                "method",
                text(item.child_by_field_name("name")),
                inner,
                kind="method",
                parameters=self.parameters(item.child_by_field_name("parameters")),
                returns=self.result(item),
            )
        for item in children(declared, "type_elem"):
            if item.named_child_count == 1 and (base := _plain_type(item)):
                self.builder.add_base(item, inner, base, "embeds")
        return []


class _GoLinker(Linker):
    checks_arguments = True
    ecosystem = "go"

    def __init__(self, results: Mapping[str, ExtractionResult], project: Project) -> None:
        super().__init__(results, project)
        # Module path -> folder.
        self.go_modules: dict[str, str] = {}
        for path, content in project.contents.items():
            if posixpath.basename(path) == "go.mod":
                match = re.search(rb"^\s*module\s+\"?([^\s\"]+)", content, re.MULTILINE)
                if match:
                    self.go_modules[match[1].decode("utf-8", "replace")] = posixpath.dirname(path)
        self.files_of: dict[str, list[SourceFile]] = {}
        for file in self.files.values():
            if not file.path.endswith("_test.go"):
                self.files_of.setdefault(file.package, []).append(file)

    def link_import(self, file: SourceFile, item: Relationship) -> ImportLink:
        path, alias = str(item.attributes["imported_module"]), item.attributes["alias"]
        module = max(
            (name for name in self.go_modules if path == name or path.startswith(f"{name}/")),
            key=len,
            default=None,
        )
        files: list[SourceFile] = []
        key = ""
        if module is not None:
            directory = posixpath.join(self.go_modules[module], path[len(module) :].strip("/"))
            key = _package_key(directory.rstrip("/"), "")
            files = self.files_of.get(key, [])
        if files:
            name = alias or str(files[0].module.attributes["package_name"])
            if name == ".":
                file.open_packages.append(key)
            elif name != "_":
                file.bindings[name] = (Package(key),)
            return ImportLink(targets=tuple(found.module for found in files))
        parts = path.split("/")
        last = parts[-1]
        if re.fullmatch(r"v\d+", last) and len(parts) > 1:
            last = parts[-2]
        file.bindings[alias or re.sub(r"\.v\d+$", "", last)] = HIDDEN
        return ImportLink() if module is not None else ImportLink(external=path)

    def visible(self, file: SourceFile, entity: CodeEntity, name: str) -> Found:
        return self.in_package(file.package, name)

    def descend(self, symbols, name: str) -> Found:
        # Other packages can only use names that start with a capital letter.
        if any(isinstance(item, Package) for item in symbols) and not name[:1].isupper():
            return HIDDEN
        return super().descend(symbols, name)

    def is_standard_library(self, module: str) -> bool | None:
        return "." not in module.split("/")[0]


class GoAdapter:
    languages = frozenset({"go"})

    def extractor_name(self, language: str) -> str:
        return "tree-sitter-go"

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        result = parse_source(content, language)
        clause = next(children(result.root_node, "package_clause"), None)
        package = text(next(children(clause), None))
        builder = Builder(
            result, file_path, _package_key(posixpath.dirname(file_path), package)
        )
        is_test_file = file_path.endswith("_test.go")
        builder.module.attributes |= {"package_name": package, "is_test_code": is_test_file}
        root = builder.root
        walk(
            result.root_node,
            Scope(root.draft, root.qualified_name, root.full_name, is_test_file),
            _GoExtractor(builder, is_test_file).visit,
        )
        return builder.finish()

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        return _GoLinker(results, project).link()
