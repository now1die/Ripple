"""PHP."""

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
    type_name,
    walk,
)
from extraction.languages.linking import (
    HIDDEN,
    Found,
    ImportLink,
    Linker,
    Package,
    SourceFile,
)
from ingestion.parser import parse_source

_TYPES = {
    "class_declaration": "class",
    "interface_declaration": "interface",
    "trait_declaration": "trait",
    "enum_declaration": "enum",
}
_RECEIVERS = {"$this": "this", "self": "Self", "static": "Self", "parent": "super"}
_CALLS = {
    "function_call_expression", "member_call_expression",
    "nullsafe_member_call_expression", "scoped_call_expression",
}
_INCLUDES = {
    "require_expression", "require_once_expression", "include_expression",
    "include_once_expression",
}


def _name(node: Node | None) -> str:
    """Return a name with "." between its parts, and "global." in front if it is complete."""
    value = re.sub(r"\s+", "", text(node))
    if value.startswith("\\"):
        value = f"global{value}"
    return value.replace("\\", ".")


def _type(node: Node | None) -> str | None:
    value = re.sub(r"\s+", "", text(node)).removeprefix("?")
    value = re.sub(r"\|null$|^null\|", "", value)
    if value.startswith("\\"):
        value = f"global{value}"
    return value.replace("\\", ".") if re.fullmatch(r"[\w\\]+", value) else None


class _PhpExtractor:
    def __init__(self, builder: Builder) -> None:
        self.builder = builder

    def attributes(self, node: Node) -> list[dict[str, object]]:
        return [
            decorator(text(next(children(item), None)), item)
            for groups in children(node, "attribute_list")
            for group in children(groups, "attribute_group")
            for item in children(group, "attribute")
        ]

    def parameters(self, node: Node | None) -> list[dict[str, object]]:
        return [
            parameter(
                text(item.child_by_field_name("name")),
                _type(item.child_by_field_name("type")),
                text(item),
                optional=item.child_by_field_name("default_value") is not None,
                variadic=item.type == "variadic_parameter",
            )
            for item in children(
                node, "simple_parameter", "variadic_parameter", "property_promotion_parameter"
            )
        ]

    def callee(self, node: Node) -> str:
        """Return the called name with "." between its parts."""
        if node.type == "function_call_expression":
            return _name(node.child_by_field_name("function"))
        target = node.child_by_field_name("object") or node.child_by_field_name("scope")
        name = text(node.child_by_field_name("name"))
        return f"{self.target(target)}.{name}"

    def target(self, node: Node | None) -> str:
        if node is None:
            return "?"
        if node.type in {"member_access_expression", "nullsafe_member_access_expression"}:
            name = text(node.child_by_field_name("name"))
            return f"{self.target(node.child_by_field_name('object'))}.{name}"
        if node.type == "scoped_property_access_expression":
            name = text(node.child_by_field_name("name"))
            return f"{self.target(node.child_by_field_name('scope'))}.{name}"
        value = _name(node)
        return _RECEIVERS.get(value, value)

    def value_type(self, value: Node | None) -> str | None:
        while value is not None and value.type == "parenthesized_expression":
            value = next(children(value), None)
        if value is None:
            return None
        if value.type == "object_creation_expression":
            created = next(children(value), None)
            if created is not None and created.type in {"name", "qualified_name"}:
                return _name(created)
        if value.type in _CALLS:
            return f"={self.callee(value)}"
        return None

    def visit(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        kind = node.type
        if kind == "program":
            result, current = [], scope
            for child in children(node):
                if child.type == "namespace_definition":
                    name = _name(child.child_by_field_name("name"))
                    inner = self.builder.namespace(scope, name) if name else scope
                    body = child.child_by_field_name("body")
                    if body is None:
                        current = inner
                    else:
                        result.append((body, inner))
                else:
                    result.append((child, current))
            return result
        if kind in _TYPES:
            inner = self.builder.declare(
                node,
                "class",
                text(node.child_by_field_name("name")),
                scope,
                kind=_TYPES[kind],
                decorators=self.attributes(node),
            )
            return self.visit_type(node, inner)
        if kind == "object_creation_expression":
            created = next(children(node), None)
            if created is not None and created.type == "anonymous_class":
                return self.visit_type(created, self.builder.anonymous_class(created, scope))
            name = {"self": "Self", "static": "Self", "parent": "super"}.get(
                text(created), _name(created)
            )
            arguments = next(children(node, "arguments"), None)
            self.builder.add_call(node, scope, name, self.count(arguments), "constructor")
            return None
        if kind == "namespace_use_declaration":
            self.visit_use(node, scope)
            return []
        if kind in _INCLUDES:
            path = text(node).replace('"', "'").split("'")
            if len(path) == 3:
                name = path[1].lstrip("/") if "__DIR__" in path[0] else path[1]
                self.builder.add_import(node, scope, name, is_file=True)
            return None
        if kind in {"method_declaration", "function_definition"}:
            return self.visit_function(node, scope)
        if kind == "property_declaration":
            declared = _type(node.child_by_field_name("type"))
            is_static = has_token(node, "static", "static_modifier")
            for item in children(node, "property_element"):
                name = text(item.child_by_field_name("name"))
                self.builder.bind(scope, name if is_static else name.lstrip("$"), declared)
        elif kind == "assignment_expression":
            self.visit_assignment(node, scope)
        elif kind == "foreach_statement":
            body = node.child_by_field_name("body")
            for item in list(children(node))[1:]:
                if item != body:
                    for name in re.findall(r"\$\w+", text(item)):
                        self.builder.bind(scope, name)
        elif kind == "catch_clause":
            self.builder.bind(
                scope,
                text(node.child_by_field_name("name")),
                _type(node.child_by_field_name("type")),
            )
        elif kind in {"anonymous_function", "arrow_function"}:
            inner = self.builder.anonymous(scope)
            for item in self.parameters(node.child_by_field_name("parameters")):
                self.builder.bind(inner, str(item["name"] or ""), item["type"])
            body = node.child_by_field_name("body")
            return [(body, inner)] if body is not None else []
        elif kind in _CALLS:
            path = self.path(node)
            self.builder.add_call(
                node,
                scope,
                re.sub(r"\s+", "", text(node).partition("(")[0]) if path else "",
                self.count(node.child_by_field_name("arguments")),
                path=path,
            )
        return None

    def path(self, node: Node) -> list[str] | None:
        path = self.callee(node).split(".")
        return path if all(re.fullmatch(r"\$?\w+", part) for part in path) else None

    @staticmethod
    def count(arguments: Node | None) -> int:
        return sum(1 for _ in children(arguments, "argument"))

    def visit_assignment(self, node: Node, scope: Scope) -> None:
        left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
        if left is None:
            return
        if left.type == "variable_name":
            self.builder.bind(scope, text(left), self.value_type(right))
        elif left.type in {"list_literal", "array_creation_expression"}:
            for name in re.findall(r"\$\w+", text(left)):
                self.builder.bind(scope, name)
        elif left.type == "member_access_expression" and self.target(left).startswith("this."):
            # "$this->store = new Store()" tells the type of an undeclared field.
            owner = scope.draft.parent
            name = self.target(left).removeprefix("this.")
            if owner is not None and owner.type == "class" and name not in owner.names:
                owner.bind(name, type_name(self.value_type(right)))

    def visit_type(self, node: Node, inner: Scope) -> Iterable[tuple[Node, Scope]]:
        for clause in children(node, "base_clause", "class_interface_clause"):
            kind = "extends" if clause.type == "base_clause" else "implements"
            for item in children(clause):
                self.builder.add_base(item, inner, _name(item), kind)
        body = node.child_by_field_name("body") or next(children(node, "declaration_list"), None)
        for uses in children(body, "use_declaration"):
            for item in children(uses, "name", "qualified_name"):
                self.builder.add_base(item, inner, _name(item), "mixin")
        return [(child, inner) for child in children(node) if child.type != "attribute_list"]

    def visit_use(self, node: Node, scope: Scope) -> None:
        prefix = next(children(node, "namespace_name"), None)
        clauses = [
            *children(node, "namespace_use_clause"),
            *(
                item
                for group in children(node, "namespace_use_group")
                for item in children(group, "namespace_use_clause")
            ),
        ]
        for clause in clauses:
            alias = clause.child_by_field_name("alias")
            name = text(next((item for item in children(clause) if item != alias), None))
            if prefix is not None:
                name = f"{text(prefix)}\\{name}"
            self.builder.add_import(clause, scope, name.lstrip("\\"), None, text(alias) or None)

    def visit_function(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        name = text(node.child_by_field_name("name"))
        attributes = self.attributes(node)
        is_method = node.type == "method_declaration"
        is_test = is_method and self.is_test(node, name, attributes, scope)
        parameters = self.parameters(node.child_by_field_name("parameters"))
        inner = self.builder.declare(
            node,
            "method" if is_method else "function",
            name,
            scope,
            kind="constructor" if name == "__construct" else "method" if is_method else "function",
            parameters=parameters,
            decorators=attributes,
            is_test=is_test,
            returns=_type(node.child_by_field_name("return_type")),
            **({"test_framework": "phpunit"} if is_test else {}),
        )
        for item in children(
            node.child_by_field_name("parameters"), "property_promotion_parameter"
        ):
            self.builder.bind(
                scope,
                text(item.child_by_field_name("name")).lstrip("$"),
                _type(item.child_by_field_name("type")),
            )
        return [(child, inner) for child in children(node) if child.type != "attribute_list"]

    @staticmethod
    def is_test(
        node: Node, name: str, attributes: list[dict[str, object]], scope: Scope
    ) -> bool:
        if any(str(item["name"]).rpartition("\\")[2] == "Test" for item in attributes):
            return True
        bases = scope.draft.attributes.get("base_names", ())
        if not scope.draft.name.endswith("Test") and not any(
            str(base).endswith("TestCase") for base in bases
        ):
            return False
        comment = node.prev_named_sibling
        return name.startswith("test") or (
            comment is not None
            and comment.type == "comment"
            and re.search(r"@test\b", text(comment)) is not None
        )


class _PhpLinker(Linker):
    separates_tests = True
    ecosystem = "php"

    def link_import(self, file: SourceFile, item: Relationship) -> ImportLink:
        written = str(item.attributes["imported_module"])
        if item.attributes.get("is_file"):
            path = posixpath.normpath(posixpath.join(posixpath.dirname(file.path), written))
            other = self.files.get(path)
            return ImportLink(targets=(other.module,) if other is not None else ())
        name = written.replace("\\", ".")
        package, _, last = name.rpartition(".")
        alias = str(item.attributes["alias"] or last)
        found = self.in_package(package, last)
        file.bindings[alias] = found or HIDDEN
        if found:
            targets = tuple(entity for entity in found if isinstance(entity, CodeEntity))
            if len(targets) == 1:
                return ImportLink(targets=targets)
            return ImportLink(ambiguous=bool(targets))
        if package in self.packages and package:
            return ImportLink()
        return ImportLink(external=written.rpartition("\\")[0] or written)

    def visible(self, file: SourceFile, entity: CodeEntity, name: str) -> Found:
        if name == "global":
            return (Package(""),)
        namespace = self.namespace_of(entity)
        if found := self.in_package(namespace, name):
            return found
        # Functions, unlike classes, are also looked up in the global namespace.
        functions = [
            item for item in self.by_full_name.get(name, ()) if item.type == "function"
        ]
        return tuple(functions) or None

    def is_standard_library(self, module: str) -> bool | None:
        return "\\" not in module and module not in {"Composer", "PHPUnit", "Psr"} or None


class PhpAdapter:
    languages = frozenset({"php"})

    def extractor_name(self, language: str) -> str:
        return "tree-sitter-php"

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        result = parse_source(content, language)
        builder = Builder(result, file_path)
        is_test_code = bool(re.search(r"(^|/)tests?/|Test\.php$", file_path, re.IGNORECASE))
        builder.module.attributes["is_test_code"] = is_test_code
        root = builder.root
        walk(
            result.root_node,
            Scope(root.draft, root.qualified_name, root.full_name, is_test_code),
            _PhpExtractor(builder).visit,
        )
        return builder.finish()

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        return _PhpLinker(results, project).link()
