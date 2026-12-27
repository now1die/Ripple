"""Swift. All files of one target see each other's names without imports."""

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
from extraction.languages.linking import Found, ImportLink, Linker, SourceFile, Symbol
from ingestion.parser import parse_source

_FUNCTIONS = {
    "function_declaration", "init_declaration", "deinit_declaration",
    "protocol_function_declaration",
}
_TARGET = re.compile(
    r'\.(\w*[tT]arget)\(\s*name:\s*"([^"]+)"((?:[^()]|\((?:[^()]|\([^()]*\))*\))*)', re.DOTALL
)


def _callee(node: Node | None) -> str:
    return re.sub(r"^self(?=\b)", "this", re.sub(r"\s+", "", text(node)))


class _SwiftExtractor:
    def __init__(self, builder: Builder) -> None:
        self.builder = builder

    def attributes(self, node: Node) -> list[dict[str, object]]:
        return [
            decorator(text(next(children(item), None)), item)
            for modifiers in children(node, "modifiers")
            for item in children(modifiers, "attribute")
        ]

    @staticmethod
    def parameters(node: Node) -> list[dict[str, object]]:
        found: list[dict[str, object]] = []
        for index, item in enumerate(node.children):
            field = node.field_name_for_child(index)
            if item.type == "parameter":
                # The name and the type are both called "name" in the grammar.
                parts = item.children_by_field_name("name")
                name = text(parts[0]) if parts else ""
                declared = parts[1] if len(parts) > 1 else None
                is_variadic = has_token(item, "...") or text(item).endswith("...")
                found.append(
                    parameter(
                        name,
                        None if is_variadic else text(declared),
                        text(item),
                        variadic=is_variadic,
                    )
                )
                label = text(item.child_by_field_name("external_name")) or name
                found[-1]["label"] = None if label == "_" else label
                found[-1]["is_function"] = "->" in text(item)
            elif field == "default_value" and found:
                found[-1]["is_optional"] = True
            elif item.type == "..." and found:
                found[-1] |= {"is_optional": True, "kind": "var_positional", "type": None}
        return found

    def value_type(self, value: Node | None) -> str | None:
        while value is not None and value.type in {"try_expression", "await_expression"}:
            value = value.child_by_field_name("expr")
        if value is None:
            return None
        if value.type == "call_expression":
            return "=" + _callee(value.named_children[0])
        if value.type == "constructor_expression":
            return text(value.child_by_field_name("constructed_type"))
        if value.type == "as_expression":
            return text(value.child_by_field_name("name"))
        return None

    @staticmethod
    def names(pattern: Node) -> list[str]:
        """Return the variables that a pattern introduces."""
        found, stack = [], [pattern]
        while stack:
            node = stack.pop()
            bound = node.child_by_field_name("bound_identifier")
            if bound is not None:
                found.append(text(bound))
            elif node.type == "pattern" and [item.type for item in children(node)] == [
                "simple_identifier"
            ]:
                found.append(text(node))
            stack.extend(children(node, "pattern"))
        return found

    def visit(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        kind = node.type
        if kind in {"class_declaration", "protocol_declaration"}:
            return self.visit_type(node, scope)
        if kind in _FUNCTIONS:
            return self.visit_function(node, scope)
        if kind == "typealias_declaration":
            names = node.children_by_field_name("name")
            inner = self.builder.declare(node, "class", text(names[0]), scope, kind="type")
            if len(names) > 1:
                self.builder.add_base(node, inner, text(names[1]), "alias")
            return []
        if kind == "import_declaration":
            name = text(next(children(node, "identifier"), None))
            self.builder.add_import(node, scope, name)
            return []
        if kind == "property_declaration":
            self.visit_variables(node, scope)
        elif kind == "protocol_property_declaration":
            name = node.child_by_field_name("name")
            declared = next(children(node, "type_annotation"), None)
            if name is not None:
                self.builder.bind(
                    scope,
                    text(name.child_by_field_name("bound_identifier")),
                    text(declared).lstrip(": ") or None,
                )
        elif kind in {"if_statement", "guard_statement", "while_statement"}:
            name = None
            for index, child in enumerate(node.children):
                field = node.field_name_for_child(index)
                if field == "bound_identifier":
                    if name is not None:
                        self.builder.bind(scope, name)
                    name = text(child)
                elif field == "condition" and child.type != "value_binding_pattern" and name:
                    self.builder.bind(scope, name, self.value_type(child))
                    name = None
            if name is not None:
                self.builder.bind(scope, name)
        elif kind == "for_statement":
            for item in node.children_by_field_name("item"):
                for name in self.names(item):
                    self.builder.bind(scope, name)
        elif kind == "catch_block":
            self.builder.bind(scope, "error")
            if (error := node.child_by_field_name("error")) is not None:
                for name in self.names(error):
                    self.builder.bind(scope, name)
        elif kind == "switch_pattern":
            for item in children(node, "pattern"):
                for name in self.names(item):
                    self.builder.bind(scope, name)
        elif kind == "lambda_literal":
            return self.visit_closure(node, scope)
        elif kind == "call_expression":
            self.visit_call(node, scope)
        elif kind == "constructor_expression":
            suffix = next(children(node, "constructor_suffix"), None)
            self.builder.add_call(
                node,
                scope,
                text(node.child_by_field_name("constructed_type")),
                self.arguments(suffix)[0],
                "constructor",
            )
        return None

    def visit_closure(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        inner = self.builder.anonymous(scope, ["$0", "$1", "$2", "$3"])
        for declared in children(node, "lambda_function_type"):
            for group in children(declared, "lambda_function_type_parameters"):
                for item in children(group, "lambda_parameter"):
                    names = item.children_by_field_name("name")
                    if names:
                        given = text(names[1]) if len(names) > 1 else None
                        self.builder.bind(inner, text(names[0]), given)
        for captures in children(node, "capture_list"):
            for item in re.findall(r"(\w+)\s*=", text(captures)):
                self.builder.bind(inner, item)
        return [(child, inner) for child in children(node) if child.type != "lambda_function_type"]

    @staticmethod
    def arguments(suffix: Node | None) -> tuple[int, list[str | None], int]:
        """Return the number of arguments, their labels, and how many come after ")"."""
        labels = [
            text(item.child_by_field_name("name")) or None
            for arguments in children(suffix, "value_arguments")
            for item in children(arguments, "value_argument")
        ]
        trailing = sum(1 for _ in children(suffix, "lambda_literal"))
        return len(labels) + trailing, labels, trailing

    def visit_call(self, node: Node, scope: Scope) -> None:
        suffix = next(children(node, "call_suffix"), None)
        if text(suffix).startswith("["):
            return  # items[0]
        count, labels, trailing = self.arguments(suffix)
        callee = _callee(node.named_children[0])
        if callee.startswith("."):
            callee = ""  # ".make()" belongs to a type that the code does not name.
        self.builder.add_call(
            node,
            scope,
            callee,
            count,
            argument_labels=labels,
            trailing_closures=trailing,
        )

    def visit_variables(self, node: Node, scope: Scope) -> None:
        pattern, declared, value = None, None, None
        items: list[tuple[Node, Node | None, Node | None]] = []
        for index, child in enumerate(node.children):
            field = node.field_name_for_child(index)
            if field == "name" and child.type == "pattern":
                if pattern is not None:
                    items.append((pattern, declared, value))
                pattern, declared, value = child, None, None
            elif child.type == "type_annotation":
                declared = child
            elif field == "value":
                value = child
        if pattern is not None:
            items.append((pattern, declared, value))
        for pattern, declared, value in items:
            names = self.names(pattern)
            if len(names) == 1:
                given = re.sub(r"^:\s*(?:(?:any|some)\s+)?", "", text(declared))
                self.builder.bind(scope, names[0], given or self.value_type(value))
            else:
                for name in names:
                    self.builder.bind(scope, name)

    def visit_type(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        name = node.child_by_field_name("name")
        kind = "protocol" if node.type == "protocol_declaration" else "class"
        for word in ("struct", "enum", "actor", "extension"):
            if any(child.type == word for child in node.children):
                kind = word
        bases = [
            item.child_by_field_name("inherits_from")
            for item in children(node, "inheritance_specifier")
        ]
        body = node.child_by_field_name("body")
        if kind == "extension":
            extended = re.sub(r"<.*>", "", text(name), flags=re.DOTALL)
            for base in bases:
                self.builder.add_outside_base(node, scope, extended, text(base))
            inner = self.builder.namespace(scope, extended)
            return [(child, inner) for child in children(body)]
        inner = self.builder.declare(
            node, "class", text(name), scope, kind=kind, decorators=self.attributes(node)
        )
        for index, base in enumerate(bases):
            # Only a class can have a base class, and it comes first.
            is_class = kind == "protocol" or (kind == "class" and index == 0)
            self.builder.add_base(
                base or node, inner, text(base), "extends" if is_class else "implements"
            )
        return [(child, inner) for child in children(body)]

    def visit_function(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        root = self.builder.root
        owner = None
        if scope.draft is root.draft and scope.full_name:
            owner, scope = scope.full_name, Scope(
                root.draft, root.qualified_name, root.full_name, scope.is_test_code
            )
        name = {"init_declaration": "init", "deinit_declaration": "deinit"}.get(
            node.type, text(node.child_by_field_name("name"))
        )
        # The result type is also called "name" in the grammar.
        results = [
            item
            for item in node.children_by_field_name("name")
            if item != node.child_by_field_name("name") or name == "init"
        ]
        attributes = self.attributes(node)
        framework = self.test_framework(name, attributes, scope)
        is_method = owner is not None or scope.draft.type == "class"
        kind = "method" if is_method else "function"
        inner = self.builder.declare(
            node,
            kind,
            name,
            scope,
            kind="constructor" if name == "init" else kind,
            owner=owner,
            parameters=self.parameters(node),
            decorators=attributes,
            is_async=has_token(node, "async"),
            is_test=framework is not None,
            returns=text(results[-1]) if results and name != "init" else None,
            **({"test_framework": framework} if framework else {}),
        )
        parts = [*node.children_by_field_name("default_value"), node.child_by_field_name("body")]
        return [(part, inner) for part in parts if part is not None]

    @staticmethod
    def test_framework(
        name: str, attributes: list[dict[str, object]], scope: Scope
    ) -> str | None:
        if any(item["name"] == "Test" for item in attributes):
            return "swift-testing"
        bases = scope.draft.attributes.get("base_names", ())
        if (
            name.startswith("test")
            and scope.draft.type == "class"
            and (
                any(str(base).endswith("TestCase") for base in bases)
                or (scope.draft.name.endswith("Tests") and scope.is_test_code)
            )
        ):
            return "xctest"
        return None


class _SwiftLinker(Linker):
    implicit_this = True
    calls_create_objects = True
    checks_arguments = True
    separates_tests = True
    ecosystem = "swift"

    def __init__(self, results: Mapping[str, ExtractionResult], project: Project) -> None:
        super().__init__(results, project)
        self.targets: dict[str, str] = {}
        for path, content in project.contents.items():
            if posixpath.basename(path) != "Package.swift":
                continue
            folder = posixpath.dirname(path)
            for kind, name, rest in _TARGET.findall(content.decode("utf-8", "replace")):
                given = re.search(r'\bpath:\s*"([^"]+)"', rest)
                default = f"{'Tests' if kind == 'testTarget' else 'Sources'}/{name}"
                target = posixpath.join(folder, given[1] if given else default)
                self.targets[name] = posixpath.normpath(target)
        self.target_of = {path: self.find_target(path) for path in self.files}

    def find_target(self, path: str) -> str:
        folders = [
            folder
            for folder in self.targets.values()
            if folder == "." or path.startswith(f"{folder}/")
        ]
        if folders:
            return max(folders, key=len)
        match = re.match(r"(?:.*/)?(?:Sources|Tests)/[^/]+(?=/)", path)
        return match[0] if match else path.split("/")[0] if "/" in path else ""

    def choose(self, file: SourceFile, found: tuple[Symbol, ...]) -> tuple[Symbol, ...]:
        """Prefer the same target, then targets that the file imports."""
        entities = [item for item in found if isinstance(item, CodeEntity)]
        if len(entities) < 2:
            return found
        imported = {
            self.targets.get(str(item.attributes["imported_module"]))
            for item in file.result.relationships
            if item.type == "IMPORTS"
        }
        for targets in ({self.target_of[file.path]}, imported):
            same = [
                item for item in entities if self.target_of[self.file_of[item.id].path] in targets
            ]
            if same:
                return tuple(same)
        return found

    def link_import(self, file: SourceFile, item: Relationship) -> ImportLink:
        name = str(item.attributes["imported_module"]).split(".")[0]
        # A target has many files, so there is not one file to link to.
        return ImportLink() if name in self.targets else ImportLink(external=name)

    def visible(self, file: SourceFile, entity: CodeEntity, name: str) -> Found:
        return tuple(self.by_full_name.get(name, ())) or None

    def matches(self, candidate: Symbol, attributes: Mapping[str, object]) -> bool:
        """Compare argument labels, which are part of a function's name in Swift."""
        labels = attributes.get("argument_labels")
        if (
            labels is None
            or not isinstance(candidate, CodeEntity)
            or candidate.type not in {"function", "method"}
        ):
            return True
        remaining = list(labels)
        trailing = int(attributes.get("trailing_closures") or 0)
        skipped = 0
        for item in candidate.attributes["parameters"]:
            if remaining and remaining[0] == item.get("label"):
                remaining.pop(0)
                while item["kind"] == "var_positional" and remaining and remaining[0] is None:
                    remaining.pop(0)
            elif item["is_optional"]:
                skipped += 1
            elif trailing:
                trailing -= 1
            else:
                return False
        return not remaining and trailing <= skipped

    def is_standard_library(self, module: str) -> bool | None:
        return module in {"Swift", "Foundation", "Dispatch", "XCTest", "Testing"} or None


class SwiftAdapter:
    languages = frozenset({"swift"})

    def extractor_name(self, language: str) -> str:
        return "tree-sitter-swift"

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        result = parse_source(content, language)
        builder = Builder(result, file_path)
        is_test_code = bool(re.search(r"(^|/)\w*Tests?/|Tests?\.swift$", file_path))
        builder.module.attributes["is_test_code"] = is_test_code
        root = builder.root
        walk(
            result.root_node,
            Scope(root.draft, root.qualified_name, root.full_name, is_test_code),
            _SwiftExtractor(builder).visit,
        )
        return builder.finish()

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        return _SwiftLinker(results, project).link()
