"""Java."""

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
    decorator,
    has_token,
    parameter,
    text,
    walk,
)
from extraction.languages.linking import (
    HIDDEN,
    Found,
    ImportLink,
    Linker,
    Package,
    SourceFile,
    Symbol,
)
from ingestion.parser import parse_source

_TEST_ANNOTATIONS = {
    "Test", "ParameterizedTest", "RepeatedTest", "TestFactory", "TestTemplate", "Property",
}
_JAVA_CLASSES = {
    "class_declaration": "class",
    "interface_declaration": "interface",
    "enum_declaration": "enum",
    "record_declaration": "record",
    "annotation_type_declaration": "annotation",
}


def _is_test_path(path: str) -> bool:
    return bool(re.search(r"(^|/)src/[a-zA-Z]*[tT]est/|Tests?\.(java|kts?)$", path))


class _JavaExtractor:
    def __init__(self, builder: Builder, is_test_code: bool) -> None:
        self.builder = builder
        self.is_test_code = is_test_code
        self.anonymous_classes = 0

    def root(self) -> Scope:
        scope = self.builder.root
        self.builder.module.attributes["is_test_code"] = self.is_test_code
        return Scope(scope.draft, scope.qualified_name, scope.full_name, self.is_test_code)

    def extract(self, root: Node) -> None:
        package = next(children(root, "package_declaration"), None)
        if package is not None:
            name = next(children(package, "scoped_identifier", "identifier"), None)
            self.builder.set_root_name(re.sub(r"\s", "", text(name)))
        walk(root, self.root(), self.visit)

    def annotations(self, node: Node) -> list[dict[str, object]]:
        return [
            decorator(text(item.child_by_field_name("name")), item)
            for modifiers in children(node, "modifiers")
            for item in children(modifiers, "marker_annotation", "annotation")
        ]

    def parameters(self, node: Node | None) -> list[dict[str, object]]:
        found = []
        for item in children(node, "formal_parameter", "spread_parameter"):
            if item.type == "spread_parameter":
                name = next(children(item, "variable_declarator"), None)
                found.append(parameter(text(name), None, text(item), variadic=True))
            else:
                found.append(
                    parameter(
                        text(item.child_by_field_name("name")),
                        text(item.child_by_field_name("type")),
                        text(item),
                    )
                )
        return found

    def bases(self, node: Node, scope: Scope) -> None:
        for clause in children(node, "superclass", "super_interfaces", "extends_interfaces"):
            kind = "implements" if clause.type == "super_interfaces" else "extends"
            items = [
                item
                for child in children(clause)
                for item in (children(child) if child.type == "type_list" else [child])
            ]
            for item in items:
                self.builder.add_base(item, scope, text(item), kind)

    def anonymous_class(self, body: Node, scope: Scope, base: str | None, at: Node) -> Scope:
        self.anonymous_classes += 1
        inner = self.builder.declare(
            body, "class", f"${self.anonymous_classes}", scope, kind="anonymous"
        )
        if base:
            self.builder.add_base(at, inner, base)
        return inner

    def visit(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        kind = node.type
        if kind in _JAVA_CLASSES:
            inner = self.builder.declare(
                node,
                "class",
                text(node.child_by_field_name("name")),
                scope,
                kind=_JAVA_CLASSES[kind],
                decorators=self.annotations(node),
            )
            self.bases(node, inner)
            for item in self.parameters(node.child_by_field_name("parameters")):
                self.builder.bind(inner, str(item["name"]), item["type"])
            body = node.child_by_field_name("body")
            return [(body, inner)] if body is not None else []
        if kind in {
            "method_declaration", "constructor_declaration", "compact_constructor_declaration",
        }:
            return self.visit_method(node, scope)
        if kind == "import_declaration":
            self.visit_import(node, scope)
            return []
        if kind == "package_declaration":
            return []
        if kind in {"field_declaration", "local_variable_declaration", "constant_declaration"}:
            declared = text(node.child_by_field_name("type"))
            for item in node.children_by_field_name("declarator"):
                value = item.child_by_field_name("value")
                self.builder.bind(
                    scope,
                    text(item.child_by_field_name("name")),
                    self.value_type(value) if declared == "var" else declared,
                )
        elif kind in {"enhanced_for_statement", "resource", "instanceof_expression", "type_pattern"}:
            if (name := node.child_by_field_name("name")) is not None:
                declared = text(node.child_by_field_name("type"))
                self.builder.bind(scope, text(name), None if declared == "var" else declared)
        elif kind == "catch_formal_parameter":
            types = next(children(node, "catch_type"), None)
            self.builder.bind(scope, text(node.child_by_field_name("name")), text(types))
        elif kind == "lambda_expression":
            parameters = node.child_by_field_name("parameters")
            typed = self.parameters(parameters)
            names = [] if typed else re.findall(r"\w+", text(parameters))
            inner = self.builder.anonymous(scope, names)
            for item in typed:
                self.builder.bind(inner, str(item["name"]), item["type"])
            return [(body, inner) for body in node.children_by_field_name("body")]
        elif kind == "method_invocation":
            target = node.child_by_field_name("object")
            name = text(node.child_by_field_name("name"))
            arguments = node.child_by_field_name("arguments")
            self.builder.add_call(
                node,
                scope,
                f"{text(target)}.{name}" if target is not None else name,
                self.count(arguments),
            )
        elif kind == "object_creation_expression":
            created = text(node.child_by_field_name("type"))
            self.builder.add_call(
                node, scope, created, self.count(node.child_by_field_name("arguments")),
                "constructor",
            )
            return [
                (
                    child,
                    self.anonymous_class(child, scope, created, node)
                    if child.type == "class_body"
                    else scope,
                )
                for child in node.named_children
            ]
        elif kind == "enum_constant" and (body := node.child_by_field_name("body")):
            inner = self.anonymous_class(body, scope, scope.draft.name, node)
            return [(child, inner if child == body else scope) for child in node.named_children]
        return None

    @staticmethod
    def count(arguments: Node | None) -> int:
        return sum("comment" not in item.type for item in children(arguments))

    @staticmethod
    def value_type(value: Node | None) -> str | None:
        if value is not None and value.type == "object_creation_expression":
            return text(value.child_by_field_name("type"))
        if value is not None and value.type == "method_invocation":
            target = value.child_by_field_name("object")
            name = text(value.child_by_field_name("name"))
            return f"={text(target)}.{name}" if target is not None else f"={name}"
        return None

    def visit_method(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        annotations = self.annotations(node)
        name = text(node.child_by_field_name("name"))
        names = {str(item["name"]).rpartition(".")[2] for item in annotations}
        is_test = not names.isdisjoint(_TEST_ANNOTATIONS) or (
            # JUnit 3 has no annotations.
            name.startswith("test")
            and "TestCase" in scope.draft.attributes.get("base_names", ())
        )
        is_constructor = node.type != "method_declaration"
        inner = self.builder.declare(
            node,
            "method" if scope.draft.type == "class" else "function",
            name,
            scope,
            kind="constructor" if is_constructor else "method",
            parameters=self.parameters(node.child_by_field_name("parameters")),
            decorators=annotations,
            is_test=is_test,
            returns=text(node.child_by_field_name("type")),
            is_static=has_token(node, "static"),
            **({"test_framework": "junit"} if is_test else {}),
        )
        body = node.child_by_field_name("body")
        return [(body, inner)] if body is not None else []

    def visit_import(self, node: Node, scope: Scope) -> None:
        name = re.sub(r"\s", "", text(next(children(node, "scoped_identifier", "identifier"), None)))
        wildcard = next(children(node, "asterisk"), None) is not None
        self.builder.add_import(
            node,
            scope,
            name,
            "*" if wildcard else None,
            is_static=any(child.type == "static" for child in node.children),
        )


class _JvmLinker(Linker):
    implicit_this = True
    checks_arguments = True
    ecosystem = "jvm"

    def __init__(self, results: Mapping[str, ExtractionResult], project: Project) -> None:
        super().__init__(results, project)
        self.roots = {path: self.source_root(file) for path, file in self.files.items()}

    @staticmethod
    def source_root(file: SourceFile) -> str:
        """Return the folder that the file's package starts in."""
        directory = posixpath.dirname(file.path)
        folder = file.package.replace(".", "/")
        if folder and (directory == folder or directory.endswith(f"/{folder}")):
            return directory[: len(directory) - len(folder)].rstrip("/")
        return directory

    @staticmethod
    def project_of(root: str) -> str:
        """Return the project folder of a source root such as "app/src/main/java"."""
        return re.split(r"(?:^|/)src(?:/|$)", root)[0]

    def choose(self, file: SourceFile, found: tuple[Symbol, ...]) -> tuple[Symbol, ...]:
        """Prefer the same source folder, then the same project."""
        entities = [item for item in found if isinstance(item, CodeEntity)]
        if len(entities) < 2:
            return found
        root = self.roots[file.path]
        same_root = [
            item for item in entities if self.roots[self.file_of[item.id].path] == root
        ]
        if same_root:
            return tuple(same_root)
        project = self.project_of(root)
        same_project = [
            item
            for item in entities
            if self.project_of(self.roots[self.file_of[item.id].path]) == project
        ]
        return tuple(same_project) or found

    def link_import(self, file: SourceFile, item: Relationship) -> ImportLink:
        name = str(item.attributes["imported_module"])
        if item.attributes["imported_symbol"] == "*":
            if name in self.packages:
                file.open_packages.append(name)
                return ImportLink()
            return ImportLink(external=name)
        package, _, last = name.rpartition(".")
        alias = item.attributes["alias"] or last
        found = self.in_package(package, last)
        if found and not isinstance(found[0], Package):
            found = self.choose(file, found)
            file.bindings[alias] = found
            targets = tuple(entity for entity in found if isinstance(entity, CodeEntity))
            if len(targets) == 1 or (targets and self.is_one_type(list(targets))):
                return ImportLink(targets=targets[:1])
            return ImportLink(ambiguous=True)
        file.bindings[alias] = HIDDEN
        if package in self.packages:
            return ImportLink()  # Generated code, or an inherited static member.
        parts = name.split(".")
        size = next((i for i, part in enumerate(parts) if part[:1].isupper()), len(parts) - 1)
        return ImportLink(external=".".join(parts[:size]) or name)

    def visible(self, file: SourceFile, entity: CodeEntity, name: str) -> Found:
        found = self.in_package(file.package, name)
        if found and not isinstance(found[0], Package):
            return found
        if not name[:1].isupper() and name in self.packages:
            return (Package(name),)  # A name written in full, such as com.x.Cart.
        return None

    def is_standard_library(self, module: str) -> bool | None:
        return module.split(".")[0] in {"java", "javax", "kotlin", "jdk"} and module != "javax.inject"


class JvmAdapter:
    languages = frozenset({"java"})

    def extractor_name(self, language: str) -> str:
        return f"tree-sitter-{language}"

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        result = parse_source(content, language)
        builder = Builder(result, file_path)
        _JavaExtractor(builder, _is_test_path(file_path)).extract(result.root_node)
        return builder.finish()

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        return _JvmLinker(results, project).link()
