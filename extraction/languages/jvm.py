"""Java and Kotlin, which can use each other's code."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable, Mapping

from tree_sitter import Node

from extraction.ast_extractor import (
    CodeEntity,
    ExtractionResult,
    Relationship,
    ResolutionStatus,
)
from extraction.languages.base import Project
from extraction.languages.builder import (
    Builder,
    Scope,
    children,
    decorator,
    has_token,
    parameter,
    split_name,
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


_SOURCE_ROOT = re.compile(r"(?:.*/)?src/[^/]+/(?:java|kotlin)(?=/)")
# In their blocks, names belong to the value first: "cart.apply { add() }".
_SCOPE_FUNCTIONS = {"apply", "run", "with"}
# The same for a library object. Only these names are likely to be meant for it.
_COLLECTION_BUILDERS = {"buildString", "buildList", "buildSet", "buildMap"}
_COLLECTION_METHODS = {
    "add", "addAll", "append", "appendLine", "clear", "insert", "put", "putAll", "remove",
}
# The type A in "A.() -> Unit".
_BLOCK_RECEIVER = re.compile(r"[\s(]*(?:suspend\b[\s(]*)?(?P<type>[\w.]+(?:<.*>)?\??)\s*\.\s*\(", re.DOTALL)
_KOTLIN_TYPES = ("user_type", "nullable_type", "function_type", "parenthesized_type")


def _is_test_path(path: str) -> bool:
    return bool(re.search(r"(^|/)src/[a-zA-Z]*[tT]est/|Tests?\.(java|kts?)$", path))


class _JavaExtractor:
    def __init__(self, builder: Builder, is_test_code: bool) -> None:
        self.builder = builder
        self.is_test_code = is_test_code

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
                    self.builder.anonymous_class(child, scope, created, node)
                    if child.type == "class_body"
                    else scope,
                )
                for child in node.named_children
            ]
        elif kind == "enum_constant" and (body := node.child_by_field_name("body")):
            inner = self.builder.anonymous_class(body, scope, scope.draft.name, node)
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


class _KotlinExtractor(_JavaExtractor):
    def __init__(self, builder: Builder, is_test_code: bool) -> None:
        super().__init__(builder, is_test_code)
        # What the names in a block may belong to, by the ID of the block's node.
        self.block_receivers: dict[int, dict[str, str | None]] = {}

    def extract(self, root: Node) -> None:
        header = next(children(root, "package_header"), None)
        if header is not None:
            self.builder.set_root_name(self.name(next(children(header), None)))
        walk(root, self.root(), self.visit)

    @staticmethod
    def name(node: Node | None) -> str:
        return re.sub(r"\s*\.\s*", ".", text(node)).replace("`", "")

    def annotations(self, node: Node) -> list[dict[str, object]]:
        found = []
        for modifiers in children(node, "modifiers"):
            for item in children(modifiers, "annotation"):
                match = re.match(r"@(?:\w+:)?([\w.]+)", text(item))
                if match:
                    found.append(decorator(match[1], item))
        return found

    @staticmethod
    def declared_type(node: Node | None) -> str | None:
        return text(next(children(node, *_KOTLIN_TYPES), None)) or None

    def parameters(self, node: Node | None) -> list[dict[str, object]]:
        found: list[dict[str, object]] = []
        is_variadic = False
        for item in node.children if node is not None else ():
            if item.type == "parameter_modifiers":
                is_variadic = "vararg" in text(item).split()
            elif item.type in {"parameter", "class_parameter"}:
                is_variadic |= has_token(item, "vararg")
                found.append(
                    parameter(
                        self.name(next(children(item, "identifier"), None)),
                        None if is_variadic else self.declared_type(item),
                        text(item),
                        variadic=is_variadic,
                        optional=has_token(item, "="),
                    )
                )
                is_variadic = False
            elif item.type == "=" and found:
                found[-1]["is_optional"] = True
        return found

    @staticmethod
    def value_type(value: Node | None) -> str | None:
        if value is None or value.type != "call_expression":
            return None
        callee = value.named_children[0]
        if callee.type == "call_expression":  # "make(x) { ... }"
            callee = callee.named_children[0]
        return "=" + text(callee).replace("!!", "")

    def bases(self, node: Node, scope: Scope) -> None:
        for item in children(node, "delegation_specifiers"):
            for specifier in children(item, "delegation_specifier"):
                child = next(children(specifier), None)
                name = child
                if child is not None and child.type != "user_type":
                    name = next(children(child, "user_type"), None)
                is_class = child is not None and child.type == "constructor_invocation"
                is_class |= scope.draft.attributes["kind"] == "interface"
                self.builder.add_base(
                    specifier, scope, text(name), "extends" if is_class else "implements"
                )

    def visit(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        kind = node.type
        if kind in {"class_declaration", "object_declaration"}:
            return self.visit_class(node, scope)
        if kind == "companion_object":
            return None  # Its members are used like static members of the class.
        if kind == "object_literal":
            inner = self.builder.anonymous_class(node, scope)
            self.bases(node, inner)
            return [(child, inner) for child in children(node)]
        if kind == "enum_entry" and (body := next(children(node, "class_body"), None)):
            inner = self.builder.anonymous_class(body, scope, scope.draft.name, node)
            return [(child, inner if child == body else scope) for child in children(node)]
        if kind == "type_alias":
            inner = self.builder.declare(
                node, "class", self.name(node.child_by_field_name("type")), scope, kind="type"
            )
            self.builder.add_base(node, inner, self.declared_type(node) or "", "alias")
            return []
        if kind in {"function_declaration", "secondary_constructor"}:
            return self.visit_function(node, scope)
        if kind == "import":
            name = next(children(node, "qualified_identifier"), None)
            alias = next(children(node, "identifier"), None)
            self.builder.add_import(
                node,
                scope,
                self.name(name),
                "*" if has_token(node, "*") else None,
                self.name(alias) or None,
            )
            return []
        if kind == "package_header":
            return []
        if kind == "property_declaration":
            for variable in children(node, "variable_declaration"):
                declared = self.declared_type(variable) or self.value_type(
                    next(children(node, "call_expression"), None)
                )
                self.builder.bind(scope, self.variable(variable), declared)
            for variables in children(node, "multi_variable_declaration"):
                for variable in children(variables, "variable_declaration"):
                    self.builder.bind(scope, self.variable(variable))
        elif kind == "for_statement":
            for variables in children(node, "variable_declaration", "multi_variable_declaration"):
                for variable in children(variables, "variable_declaration") or ():
                    self.builder.bind(scope, self.variable(variable))
                if variables.type == "variable_declaration":
                    self.builder.bind(
                        scope, self.variable(variables), self.declared_type(variables)
                    )
        elif kind == "catch_block":
            self.builder.bind(
                scope,
                self.name(next(children(node, "identifier"), None)),
                self.declared_type(node),
            )
        elif kind == "lambda_literal":
            names = [
                self.variable(item)
                for parameters in children(node, "lambda_parameters")
                for item in self.variables(parameters)
            ]
            receiver = self.block_receivers.pop(node.id, None)
            if not names and (receiver is None or "callee" in receiver):
                names = ["it"]
            inner = self.builder.anonymous(scope, names, receiver=receiver)
            return [(child, inner) for child in children(node) if child.type != "lambda_parameters"]
        elif kind == "anonymous_function":
            inner = self.builder.anonymous(scope)
            for item in self.parameters(next(children(node, "function_value_parameters"), None)):
                self.builder.bind(inner, str(item["name"] or ""), item["type"])
            return [(child, inner) for child in children(node, "function_body")]
        elif kind == "call_expression":
            return self.visit_call(node, scope)
        elif kind == "binary_expression":
            # The grammar reads "make<Cart>(1)" as "(make < Cart) > (1)".
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            if (
                left is not None
                and right is not None
                and left.type == "binary_expression"
                and right.type == "parenthesized_expression"
                and text(node.child_by_field_name("operator")) == ">"
                and text(left.child_by_field_name("operator")) == "<"
            ):
                callee = left.child_by_field_name("left")
                self.builder.add_call(node, scope, self.callee(callee), right.named_child_count)
                return [(callee, scope), (right, scope)] if callee is not None else None
        return None

    def variables(self, node: Node) -> Iterable[Node]:
        for child in children(node):
            if child.type == "variable_declaration":
                yield child
            elif child.type == "multi_variable_declaration":
                yield from children(child, "variable_declaration")

    def variable(self, node: Node) -> str:
        return self.name(next(children(node, "identifier"), None))

    @staticmethod
    def callee(node: Node | None) -> str:
        return text(node).replace("!!", "").replace("`", "")

    def visit_call(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        callee, *arguments = children(node)
        if (
            callee.type == "call_expression"
            and [item.type for item in arguments] == ["annotated_lambda"]
            and callee.named_children[-1].type == "value_arguments"
        ):
            # "make(1) { ... }" is one call, whose last argument is the block.
            callee, *inner_arguments = children(callee)
            arguments = [*inner_arguments, *arguments]
        count = 0
        is_countable = True
        for item in arguments:
            if item.type == "value_arguments":
                count += sum(1 for _ in children(item, "value_argument"))
                # "*list" passes any number of arguments.
                is_countable &= not any(
                    text(value).startswith("*") for value in children(item, "value_argument")
                )
            elif item.type == "annotated_lambda":
                count += 1
        blocks = [
            block
            for item in arguments
            for holder in [item, *children(item, "value_argument")]
            for block in children(holder, "lambda_literal")
        ]
        if blocks and (receiver := self.block_receiver(callee, arguments)):
            self.block_receivers |= {block.id: receiver for block in blocks}
        self.builder.add_call(node, scope, self.callee(callee), count if is_countable else None)
        return [(callee, scope), *((item, scope) for item in arguments)]

    def block_receiver(
        self, callee: Node, arguments: list[Node]
    ) -> dict[str, str | None] | None:
        """Say what the names in a block belong to that is passed to ``callee``."""
        name = self.callee(callee)
        last = re.split(r"\W", name)[-1]
        if last not in _SCOPE_FUNCTIONS:
            return {"callee": ".".join(path)} if (path := split_name(name)) else None
        value: Node | None = None
        if callee.type == "navigation_expression":
            value = callee.named_children[0]
        elif last == "with":
            values = next(children(arguments[0], "value_argument"), None) if arguments else None
            value = values.named_children[-1] if values is not None else None
        if value is None:
            return None  # "run { ... }" without a value.
        if path := split_name(self.callee(value)):
            return {"path": ".".join(path)}
        return {"type": self.value_type(value)}

    def visit_class(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        kind = "object" if node.type == "object_declaration" else "class"
        for word in ("interface", "enum", "annotation"):
            if has_token(node, word):
                kind = word
        inner = self.builder.declare(
            node,
            "class",
            self.name(node.child_by_field_name("name")),
            scope,
            kind=kind,
            decorators=self.annotations(node),
        )
        self.bases(node, inner)
        for constructor in children(node, "primary_constructor"):
            for parameters in children(constructor, "class_parameters"):
                for item in self.parameters(parameters):
                    self.builder.bind(inner, str(item["name"] or ""), item["type"])
        return [(child, inner) for child in children(node) if child.type != "modifiers"]

    def visit_function(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        name = self.name(node.child_by_field_name("name")) or scope.draft.name
        parameters = next(children(node, "function_value_parameters"), None)
        body = next(children(node, "function_body", "block"), None)
        types = list(children(node, *_KOTLIN_TYPES))
        start = parameters.start_byte if parameters is not None else node.end_byte
        receiver = next((text(item) for item in types if item.start_byte < start), None)
        returns = next((text(item) for item in types if item.start_byte > start), None)
        if returns is None and body is not None and body.type == "function_body":
            returns = self.value_type(next(children(body), None))
        annotations = self.annotations(node)
        names = {str(item["name"]).rpartition(".")[2] for item in annotations}
        is_test = not names.isdisjoint(_TEST_ANNOTATIONS)
        extended = type_name(receiver)
        is_method = scope.draft.type == "class" or extended is not None
        attributes: dict[str, object] = {"test_framework": "junit"} if is_test else {}
        if extended:
            attributes["extends_type"] = extended
        kind = "constructor" if node.type == "secondary_constructor" else "function"
        if kind != "constructor" and is_method:
            kind = "extension" if extended else "method"
        inner = self.builder.declare(
            node,
            "method" if is_method else "function",
            name,
            scope,
            kind=kind,
            owner=extended,
            parameters=self.parameters(parameters),
            decorators=annotations,
            is_async=has_token(node, "suspend"),
            is_test=is_test,
            returns=returns,
            **attributes,
        )
        return [(child, inner) for child in (parameters, body) if child is not None]


class _JvmLinker(Linker):
    calls_create_objects = True
    implicit_this = True
    checks_arguments = True
    separates_tests = True
    ecosystem = "jvm"

    def __init__(self, results: Mapping[str, ExtractionResult], project: Project) -> None:
        super().__init__(results, project)
        self.roots = {path: self.source_root(file) for path, file in self.files.items()}
        self.imported = {
            path: {
                item.attributes["imported_module"]
                for item in file.result.relationships
                if item.type == "IMPORTS"
            }
            for path, file in self.files.items()
        }

    @staticmethod
    def source_root(file: SourceFile) -> str:
        """Return the folder that the file's package starts in."""
        if match := _SOURCE_ROOT.match(file.path):
            return match[0]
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
        # Kotlin declares code for all platforms here, and implements it per platform.
        remaining = same_project or entities
        common = [item for item in remaining if "/commonMain/" in self.file_of[item.id].path]
        return tuple(common or remaining)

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
        if extensions := [
            item
            for item in self.extensions.get(last, ())
            if self.namespace_of(item) == package
        ]:
            chosen = self.choose(file, tuple(extensions))
            if len(chosen) == 1 and isinstance(chosen[0], CodeEntity):
                return ImportLink(targets=(chosen[0],))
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

    def resolve_call(
        self, file: SourceFile, entity: CodeEntity, item: Relationship
    ) -> tuple[CodeEntity | None, ResolutionStatus]:
        path = str(item.attributes.get("target_path") or "").split(".")
        receivers = item.attributes.get("block_receivers") or ()
        if (
            not receivers
            or item.attributes["is_local"]
            or path[0][:1].isupper()
            or (len(path) == 1 and self.is_local_function(entity, path[0]))
        ):
            return super().resolve_call(file, entity, item)
        is_this = path[0] == "this"
        for position, receiver in enumerate(receivers):
            others = receivers[position + 1 :]
            types = self.types_of_receiver(file, entity, receiver, others, path[0])
            if types is None:
                continue  # An ordinary block.
            if receiver.get("is_outside_class"):
                # The class inside the block comes first.
                if is_this:
                    break
                target, status = super().resolve_call(file, entity, item)
                own = self.ancestors(self.enclosing_classes(entity)[0])
                if target is None or target.attributes.get("parent_entity_id") in {
                    known.id for known in own
                }:
                    return target, status
                return None, "unresolved"
            if not types:
                return None, "unresolved"
            found = self.member_at(file, types, path[1:] if is_this else path)
            if found:
                return self.choose_call(file, found, item.attributes)
            if is_this or found is not None:
                return None, "unresolved"
        return super().resolve_call(file, entity, item)

    def is_local_function(self, entity: CodeEntity, name: str) -> bool:
        scope: CodeEntity | None = entity
        while scope is not None and scope.type in {"function", "method"}:
            if self.children[scope.id].get(name):
                return True
            scope = self.entities.get(str(scope.attributes.get("parent_entity_id")))
        return False

    def member_at(
        self, file: SourceFile, types: tuple[CodeEntity, ...], path: list[str]
    ) -> Found:
        """Look up a member, or a member of a field, of the value of a block."""
        for part in path[:-1]:
            declared = self.field_type(types, part)
            if declared is None:
                return self.member(types, part) and HIDDEN
            if not declared:
                return HIDDEN
            types = declared
        found = self.member(types, path[-1])
        return found or self.extension_methods(file, types, path[-1]) or found

    def types_of_receiver(
        self,
        file: SourceFile,
        entity: CodeEntity,
        receiver: Mapping[str, object],
        others: Iterable[Mapping[str, object]],
        name: str,
    ) -> tuple[CodeEntity, ...] | None:
        """Return the type of the value that a block works on.

        It is empty if the type is unknown, and None if the block has no such value.
        """
        is_local, local_type = bool(receiver["is_local"]), receiver.get("local_type")
        if callee := receiver.get("callee"):
            found = self.call_candidates(file, entity, str(callee), is_local, local_type, "call")
            declared = [
                (item, match["type"])
                for item in found or ()
                if isinstance(item, CodeEntity)
                for value in item.attributes.get("parameters") or ()
                if (match := _BLOCK_RECEIVER.match(str(value["type"] or "")))
            ]
            if declared:
                function, written = declared[0]
                return self.resolve_type(
                    self.file_of[function.id], function, type_name(written)
                )
            is_builder = str(callee) in _COLLECTION_BUILDERS and name in _COLLECTION_METHODS
            return () if not found and is_builder else None
        path = str(receiver["target_path"]).split(".")
        if (
            not is_local
            and not path[0][:1].isupper()
            and any("callee" not in other for other in others)
        ):
            return ()  # It may itself be a member of the value of a block around it.
        found, _ = self.receiver(file, entity, path, is_local, local_type)
        return tuple(
            item for item in found or () if isinstance(item, CodeEntity) and item.type == "class"
        )

    def sees_extension(self, file: SourceFile, extension: CodeEntity) -> bool:
        package = self.namespace_of(extension)
        return (
            file.language == "kotlin"
            and (package in {file.package, *file.open_packages})
            or f"{package}.{extension.name}".lstrip(".") in self.imported[file.path]
        )

    def is_standard_library(self, module: str) -> bool | None:
        return module.split(".")[0] in {"java", "kotlin", "jdk"}


class JvmAdapter:
    languages = frozenset({"java", "kotlin"})

    def extractor_name(self, language: str) -> str:
        return f"tree-sitter-{language}"

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        result = parse_source(content, language)
        builder = Builder(result, file_path)
        extractor = _JavaExtractor if language == "java" else _KotlinExtractor
        extractor(builder, _is_test_path(file_path)).extract(result.root_node)
        return builder.finish()

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        return _JvmLinker(results, project).link()
