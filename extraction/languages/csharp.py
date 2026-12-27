"""C#."""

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
    full_name,
)
from ingestion.parser import parse_source

_TYPES = {
    "class_declaration": "class",
    "interface_declaration": "interface",
    "struct_declaration": "struct",
    "record_declaration": "record",
    "enum_declaration": "enum",
    "delegate_declaration": "delegate",
}
_TESTS = {
    "Fact": "xunit",
    "Theory": "xunit",
    "Test": "nunit",
    "TestCase": "nunit",
    "TestCaseSource": "nunit",
    "TestMethod": "mstest",
    "DataTestMethod": "mstest",
}
_TEST_PATH = re.compile(r"(^|[/.])(tests?|specs?|unittests?)/|Tests?\.cs$", re.IGNORECASE)
_USING = re.compile(rb"<Using\s+Include\s*=\s*\"([\w.]+)\"")
_TASK = re.compile(r"(?:[\w.]+\.)?(?:Task|ValueTask)<(.+)>\??", re.DOTALL)


def _callee(node: Node | None) -> str:
    # Type arguments of a method can be left out, so they do not identify it.
    return re.sub(r"`\d+$", "", _name(node))


def _name(node: Node | str | None) -> str:
    """Return a name or a member access with ``base`` and ``global`` spelled our way.

    ``Cart`` and ``Cart<T>`` are different types, so the second one is written
    ``Cart`1``, as .NET does.
    """
    value = re.sub(r"\s+", "", node if isinstance(node, str) else text(node))
    before = None
    while before != value:
        before = value
        value = re.sub(r"(?<=[<,])\([^()<>]*\)", "tuple", value)
        value = re.sub(r"<([^<>]*)>", lambda match: f"`{match[1].count(',') + 1}", value)
    return re.sub(r"^base(?=[.?])", "super", re.sub(r"^global::", "global.", value))


class _CSharpExtractor:
    def __init__(self, builder: Builder) -> None:
        self.builder = builder

    def attributes(self, node: Node) -> list[dict[str, object]]:
        return [
            decorator(_name(item.child_by_field_name("name")), item)
            for group in children(node, "attribute_list")
            for item in children(group, "attribute")
        ]

    def parameters(self, node: Node | None) -> list[dict[str, object]]:
        found = []
        for item in children(node, "parameter"):
            found.append(
                parameter(
                    text(item.child_by_field_name("name")),
                    _name(item.child_by_field_name("type")),
                    text(item),
                    optional=has_token(item, "="),
                )
            )
            if has_token(item, "this"):
                found[-1]["is_receiver"] = True
        # The grammar has no node around "params int[] rest".
        if node is not None and (name := node.child_by_field_name("name")) is not None:
            found.append(parameter(text(name), None, f"params {text(name)}", variadic=True))
        return found

    def value_type(self, value: Node | None) -> str | None:
        while value is not None and value.type in {"await_expression", "parenthesized_expression"}:
            value = next(children(value), None)
        if value is None:
            return None
        if value.type in {"object_creation_expression", "cast_expression"}:
            return _name(value.child_by_field_name("type"))
        if value.type == "as_expression":
            return _name(value.child_by_field_name("right"))
        if value.type == "invocation_expression":
            return f"={_callee(value.child_by_field_name('function'))}"
        return None

    def bind(self, scope: Scope, name: Node | None, declared: Node | None, value: Node | None = None) -> None:
        if name is None:
            return
        if declared is None or declared.type == "implicit_type":
            self.builder.bind(scope, text(name), self.value_type(value))
        else:
            self.builder.bind(scope, text(name), _name(declared))

    @staticmethod
    def count(arguments: Node | None) -> int:
        return sum(1 for _ in children(arguments, "argument"))

    def visit(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        kind = node.type
        if kind in _TYPES:
            return self.visit_type(node, scope)
        if kind == "namespace_declaration":
            inner = self.builder.namespace(scope, _name(node.child_by_field_name("name")))
            return [(child, inner) for child in children(node.child_by_field_name("body"))]
        if kind == "file_scoped_namespace_declaration":
            inner = self.builder.namespace(scope, _name(node.child_by_field_name("name")))
            name = node.child_by_field_name("name")
            return [(child, inner) for child in children(node) if child != name]
        if kind == "compilation_unit":
            # In some versions of the grammar the code follows the namespace line.
            result, current = [], scope
            for child in children(node):
                result.append((child, current))
                if child.type == "file_scoped_namespace_declaration":
                    current = self.builder.namespace(
                        scope, _name(child.child_by_field_name("name"))
                    )
            return result
        if kind == "using_directive":
            alias = node.child_by_field_name("name")
            target = next((item for item in children(node) if item != alias), None)
            self.builder.add_import(
                node,
                scope,
                _name(target).removeprefix("global."),
                None,
                text(alias) or None,
                is_static=has_token(node, "static"),
                is_global=has_token(node, "global"),
            )
            return []
        if kind in {
            "method_declaration", "constructor_declaration", "destructor_declaration",
            "local_function_statement",
        }:
            return self.visit_method(node, scope)
        if kind == "variable_declaration":
            declared = node.child_by_field_name("type")
            result = []
            for item in children(node, "variable_declarator"):
                name = item.child_by_field_name("name")
                value = next((child for child in children(item) if child != name), None)
                self.bind(scope, name, declared, value)
                if value is not None:
                    result.append(self.created(value, declared, scope))
            return result
        if kind == "property_declaration":
            declared = node.child_by_field_name("type")
            self.bind(scope, node.child_by_field_name("name"), declared)
            value = node.child_by_field_name("value")
            return [
                self.created(child, declared, scope) if child == value else (child, scope)
                for child in children(node)
            ]
        if kind == "foreach_statement":
            self.bind(
                scope, node.child_by_field_name("left"), node.child_by_field_name("type")
            )
        elif kind in {
            "catch_declaration", "declaration_pattern", "declaration_expression",
            "recursive_pattern",
        }:
            self.bind(scope, node.child_by_field_name("name"), node.child_by_field_name("type"))
        elif kind in {"lambda_expression", "anonymous_method_expression"}:
            parameters = node.child_by_field_name("parameters")
            inner = self.builder.anonymous(scope)
            if parameters is not None and parameters.type != "parameter_list":
                self.builder.bind(inner, text(parameters))
            for item in self.parameters(parameters):
                self.builder.bind(inner, str(item["name"] or ""), item["type"])
            return [(child, inner) for child in children(node) if child != parameters]
        elif kind == "invocation_expression":
            callee = _callee(node.child_by_field_name("function"))
            if callee == "nameof":
                return []
            if callee.startswith("."):
                callee = self.conditional(node) + callee
            self.builder.add_call(
                node, scope, callee, self.count(node.child_by_field_name("arguments"))
            )
        elif kind == "object_creation_expression":
            self.builder.add_call(
                node,
                scope,
                _name(node.child_by_field_name("type")),
                self.count(node.child_by_field_name("arguments")),
                "constructor",
            )
        return None

    def created(self, value: Node, declared: Node | None, scope: Scope) -> tuple[Node, Scope]:
        """Report "Cart cart = new(1)", which names the type only on the left."""
        if value.type == "implicit_object_creation_expression" and declared is not None:
            self.builder.add_call(
                value,
                scope,
                _name(declared).rstrip("?"),
                self.count(next(children(value, "argument_list"), None)),
                "constructor",
            )
        return value, scope

    @staticmethod
    def conditional(node: Node) -> str:
        """Return what is in front of "?.Run()"."""
        prefix = ""
        child, parent = node, node.parent
        while parent is not None:
            if parent.type == "conditional_access_expression":
                condition = parent.child_by_field_name("condition")
                if condition != child:
                    prefix = _name(condition) + prefix
                    if not prefix.startswith("."):
                        break
            child, parent = parent, parent.parent
        return prefix

    def visit_type(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        kind = _TYPES[node.type]
        name = text(node.child_by_field_name("name"))
        generic = next(children(node, "type_parameter_list"), None)
        inner = self.builder.declare(
            node,
            "class",
            name,
            scope,
            lookup_name=f"{name}`{generic.named_child_count}" if generic is not None else None,
            kind=kind,
            decorators=self.attributes(node),
            is_partial=has_token(node, "partial"),
        )
        if kind == "delegate":
            return []
        for bases in children(node, "base_list"):
            for item in children(bases):
                if item.type == "argument_list":
                    continue
                base = item
                if item.type == "primary_constructor_base_type":
                    base = item.child_by_field_name("type") or item
                last = _name(base).rpartition(".")[2]
                # The code does not say which are interfaces, but the names do.
                is_interface = kind != "interface" and re.match(r"I[A-Z]", last)
                self.builder.add_base(
                    item, inner, _name(base), "implements" if is_interface else "extends"
                )
        for parameters in children(node, "parameter_list"):
            for item in self.parameters(parameters):
                self.builder.bind(inner, str(item["name"] or ""), item["type"])
        return [(child, inner) for child in children(node) if child.type != "attribute_list"]

    def visit_method(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        attributes = self.attributes(node)
        frameworks = [
            _TESTS[name]
            for item in attributes
            if (name := str(item["name"]).rpartition(".")[2].removesuffix("Attribute")) in _TESTS
        ]
        returns = text(node.child_by_field_name("returns") or node.child_by_field_name("type"))
        if match := _TASK.fullmatch(returns):
            returns = match[1]  # What "await" gives.
        returns = _name(returns)
        parameters = self.parameters(node.child_by_field_name("parameters"))
        extra: dict[str, object] = {"test_framework": frameworks[0]} if frameworks else {}
        if parameters and parameters[0].get("is_receiver"):
            extended = str(parameters[0]["type"])
            # In "Add<T>(this T builder) where T : Builder", Builder is extended.
            for clause in children(node, "type_parameter_constraints_clause"):
                name, *constraints = children(clause)
                if text(name) == extended and constraints:
                    extended = _name(constraints[0].child_by_field_name("type")) or extended
            parameters[0]["type"] = extended
            extra["extends_type"] = extended.rstrip("?")
        is_local = node.type == "local_function_statement"
        name = text(node.child_by_field_name("name"))
        kind = {
            "constructor_declaration": "constructor",
            "destructor_declaration": "destructor",
            "local_function_statement": "function",
        }.get(node.type, "method")
        inner = self.builder.declare(
            node,
            "function" if is_local or scope.draft.type != "class" else "method",
            f"~{name}" if kind == "destructor" else name,
            scope,
            kind=kind,
            parameters=parameters,
            decorators=attributes,
            is_async=has_token(node, "async"),
            is_test=bool(frameworks),
            returns=returns,
            **extra,
        )
        return [(child, inner) for child in children(node) if child.type != "attribute_list"]


class _CSharpLinker(Linker):
    implicit_this = True
    calls_create_objects = True
    checks_arguments = True
    separates_tests = True
    ecosystem = "dotnet"

    def __init__(self, results: Mapping[str, ExtractionResult], project: Project) -> None:
        super().__init__(results, project)
        folders = {
            posixpath.dirname(path) for path in project.contents if path.endswith(".csproj")
        }
        self.projects = {path: self.nearest(path, folders) for path in self.files}

    def after_imports(self) -> None:
        """Add the namespaces that project files import for all their code."""
        settings: dict[str, set[str]] = {}
        for path, content in self.project.contents.items():
            name = posixpath.basename(path)
            if name.endswith(".csproj") or name in {
                "Directory.Build.props", "Directory.Build.targets",
            }:
                settings.setdefault(posixpath.dirname(path), set()).update(
                    value.decode("utf-8", "replace") for value in _USING.findall(content)
                )
        for file in self.files.values():
            folder = posixpath.dirname(file.path)
            while True:
                file.open_packages.extend(
                    name
                    for name in sorted(settings.get(folder, ()))
                    if name not in file.open_packages
                    and (name in self.packages or name in self.by_full_name)
                )
                if not folder:
                    break
                folder = posixpath.dirname(folder)

    @staticmethod
    def nearest(path: str, folders: set[str]) -> str:
        folder = posixpath.dirname(path)
        while folder and folder not in folders:
            folder = posixpath.dirname(folder)
        return folder

    def choose(self, file: SourceFile, found: tuple[Symbol, ...]) -> tuple[Symbol, ...]:
        """Prefer the same project."""
        if len(found) < 2:
            return found
        own = self.projects[file.path]
        same = tuple(
            item
            for item in found
            if isinstance(item, CodeEntity) and self.projects[self.file_of[item.id].path] == own
        )
        return same or found

    def parts_of(self, entity: CodeEntity) -> tuple[CodeEntity, ...]:
        if not entity.attributes.get("is_partial"):
            return (entity,)
        own = self.projects[self.file_of[entity.id].path]
        return tuple(
            item
            for item in self.by_full_name[full_name(entity)]
            if item.type == "class"
            and item.attributes.get("is_partial")
            and self.projects[self.file_of[item.id].path] == own
        )

    def link_import(self, file: SourceFile, item: Relationship) -> ImportLink:
        if item.attributes["is_global"]:
            own = self.projects[file.path]
            for other in self.files.values():
                if other is not file and self.projects[other.path] == own:
                    self.open(other, item)
        return self.open(file, item)

    def open(self, file: SourceFile, item: Relationship) -> ImportLink:
        name, alias = str(item.attributes["imported_module"]), item.attributes["alias"]
        found = self.in_package(*name.rpartition(".")[::2])
        types = tuple(
            entity
            for entity in self.choose(file, found or ())
            if isinstance(entity, CodeEntity) and entity.type == "class"
        )
        if types:
            if alias:
                file.bindings[alias] = types
            elif item.attributes["is_static"]:
                file.open_packages.append(name)
            is_one = len(types) == 1 or self.is_one_type(list(types))
            return ImportLink(targets=types[:1]) if is_one else ImportLink(ambiguous=True)
        if found:
            # A namespace covers many files, so there is not one file to link to.
            if alias:
                file.bindings[alias] = found
            else:
                file.open_packages.append(name)
            return ImportLink()
        if alias:
            file.bindings[alias] = HIDDEN
        return ImportLink(external=name)

    def visible(self, file: SourceFile, entity: CodeEntity, name: str) -> Found:
        if name == "global":
            return (Package(""),)
        prefix = full_name(entity)
        while True:
            found = tuple(
                item
                for item in self.in_package(prefix, name) or ()
                if isinstance(item, Package) or item.type == "class"
            )
            if found:
                return found
            if not prefix:
                return None
            prefix = prefix.rpartition(".")[0]

    def sees_extension(self, file: SourceFile, extension: CodeEntity) -> bool:
        namespace = self.namespace_of(extension)
        if not namespace or namespace in file.open_packages:
            return True
        return any(
            f"{self.namespace_of(entity)}.".startswith(f"{namespace}.")
            for entity in file.result.entities[1:2]
        )

    def is_standard_library(self, module: str) -> bool | None:
        return module.split(".")[0] == "System"


class CSharpAdapter:
    languages = frozenset({"csharp"})

    def extractor_name(self, language: str) -> str:
        return "tree-sitter-csharp"

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        result = parse_source(content, language)
        builder = Builder(result, file_path)
        is_test_code = bool(_TEST_PATH.search(file_path))
        builder.module.attributes["is_test_code"] = is_test_code
        root = builder.root
        walk(
            result.root_node,
            Scope(root.draft, root.qualified_name, root.full_name, is_test_code),
            _CSharpExtractor(builder).visit,
        )
        return builder.finish()

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        return _CSharpLinker(results, project).link()
