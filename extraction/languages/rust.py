"""Rust.

What a name means depends on the module it is in, and the ``mod`` declarations say
which file is which module. One file does not show its own place in that tree, so the
full names are completed when the files are linked.
"""

from __future__ import annotations

import posixpath
import re
import tomllib
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace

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
    split_name,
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
    "struct_item": "struct",
    "enum_item": "enum",
    "union_item": "union",
    "trait_item": "trait",
    "type_item": "type",
}
_TESTS = {"test", "rstest", "test_case", "quickcheck", "proptest"}
_STANDARD = {"std", "core", "alloc", "proc_macro"}
_STANDARD_MACROS = set(
    "assert assert_eq assert_ne cfg column compile_error concat dbg debug_assert "
    "debug_assert_eq debug_assert_ne env eprint eprintln file format format_args include "
    "include_bytes include_str line matches module_path option_env panic print println "
    "stringify thread_local todo unimplemented unreachable vec write writeln".split()
)
_WRAPPERS = re.compile(r"(?:\w+::)*(?:Box|Rc|Arc|Result|Option)<(.*)>", re.DOTALL)
_POINTERS = re.compile(r"(?:\w+::)*(?:Box|Rc|Arc)<(.*)>", re.DOTALL)
_ROOT = "(crate)"


def _attributes(node: Node) -> list[Node]:
    """Return the attributes in front of an item."""
    found = []
    before = node.prev_named_sibling
    while before is not None and before.type in {"attribute_item", "line_comment", "block_comment"}:
        if before.type == "attribute_item":
            found.extend(children(before, "attribute"))
        before = before.prev_named_sibling
    return found[::-1]


def _first_argument(value: str) -> str:
    """Return ``A<B, C>`` of ``A<B, C>, D``."""
    depth = 0
    for index, character in enumerate(value):
        depth += (character in "<([") - (character in ">)]")
        if character == "," and depth == 0:
            return value[:index]
    return value


class _RustExtractor:
    def __init__(self, builder: Builder) -> None:
        self.builder = builder

    # Types

    def bounds(self, node: Node | None) -> dict[str, str]:
        """Return the trait of each type parameter that has exactly one."""
        found: dict[str, str] = {}
        while node is not None:
            pairs = [
                (item.child_by_field_name("name"), item.child_by_field_name("bounds"))
                for item in children(node.child_by_field_name("type_parameters"), "type_parameter")
            ]
            pairs += [
                (item.child_by_field_name("left"), item.child_by_field_name("bounds"))
                for clause in children(node, "where_clause")
                for item in children(clause, "where_predicate")
            ]
            for name, bounds in pairs:
                traits = [item for item in children(bounds) if item.type != "lifetime"]
                if len(traits) == 1 and traits[0].type != "function_type":
                    found.setdefault(text(name), text(traits[0]))
            node = node.parent
        return found

    def type(self, node: Node | None, bounds: Mapping[str, str], result: bool = False) -> str | None:
        """Return the type that a method call on the value reaches.

        For a ``result``, this is also what "?" takes out of Result and Option.
        """
        value = text(node)
        while True:
            value = re.sub(r"^(?:&|\s|'\w+|mut\b|dyn\b|impl\b)+", "", value).strip()
            match = (_WRAPPERS if result else _POINTERS).fullmatch(value)
            if match is None:
                break
            value = _first_argument(match[1])
        return bounds.get(value, value) or None

    def value_type(self, value: Node | None) -> str | None:
        while value is not None:
            if value.type in {
                "try_expression", "await_expression", "reference_expression",
                "parenthesized_expression",
            }:
                value = next(
                    (item for item in children(value) if item.type != "mutable_specifier"), None
                )
                continue
            if value.type == "struct_expression":
                return text(value.child_by_field_name("name"))
            if value.type == "call_expression":
                function = value.child_by_field_name("function")
                if (
                    function is not None
                    and function.type == "field_expression"
                    and text(function.child_by_field_name("field")) in {"unwrap", "expect"}
                ):
                    value = function.child_by_field_name("value")
                    continue
                path = self.path(function)
                return "=" + ".".join(path) if path else None
            return None
        return None

    # Names

    def path(self, node: Node | None) -> list[str] | None:
        """Return the parts of a called name.

        The object ``self`` becomes "this", because in "self::x" it is the module.
        """
        if node is None:
            return None
        if node.type == "generic_function":
            return self.path(node.child_by_field_name("function"))
        if node.type == "self":
            return ["this"]
        if node.type == "field_expression":
            front = self.path(node.child_by_field_name("value"))
            field = text(node.child_by_field_name("field"))
            return [*front, field] if front and not field.isdigit() else None
        if node.type in {"identifier", "scoped_identifier"}:
            match = re.match(r"<\s*([\w:]+)[^>]*\bas\b[^>]*>::(\w+)$", text(node))
            path = split_name(f"{match[1]}::{match[2]}" if match else text(node))
            if path and path[0] == "super":
                path[0] = "@super"
            return path
        return None

    def names(self, pattern: Node | None) -> Iterable[str]:
        """Return the variables that a pattern introduces."""
        stack = [pattern] if pattern is not None else []
        while stack:
            node = stack.pop()
            if node.type in {"identifier", "shorthand_field_identifier"}:
                if not text(node)[:1].isupper():
                    yield text(node)
                continue
            skipped = node.child_by_field_name("type")
            condition = node.child_by_field_name("condition")
            stack.extend(
                item
                for item in children(node)
                if item not in (skipped, condition) and item.type != "scoped_identifier"
            )

    def bind(
        self, scope: Scope, pattern: Node | None, declared: str | None = None
    ) -> None:
        if pattern is not None and pattern.type == "mut_pattern":
            pattern = next(children(pattern, "identifier"), pattern)
        if pattern is not None and pattern.type == "identifier":
            self.builder.bind(scope, text(pattern), declared)
            return
        for name in self.names(pattern):
            self.builder.bind(scope, name)

    def parameters(self, node: Node | None, bounds: Mapping[str, str]) -> list[dict[str, object]]:
        found = []
        for item in children(node, "parameter"):
            pattern = item.child_by_field_name("pattern")
            name = text(pattern) if pattern is not None and pattern.type == "identifier" else None
            found.append(
                parameter(name, self.type(item.child_by_field_name("type"), bounds), text(item))
            )
        return found

    # Syntax tree

    def visit(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        kind = node.type
        if kind in _TYPES:
            return self.visit_type(node, scope)
        if kind == "impl_item":
            return self.visit_impl(node, scope)
        if kind in {"function_item", "function_signature_item"}:
            return self.visit_function(node, scope, None)
        if kind == "mod_item":
            return self.visit_module(node, scope)
        if kind == "use_declaration":
            self.visit_use(node.child_by_field_name("argument"), [], node, scope)
            return []
        if kind == "extern_crate_declaration":
            name = text(node.child_by_field_name("name"))
            alias = text(node.child_by_field_name("alias")) or None
            self.add_use(node, scope, [name], alias or name, node)
            return []
        if kind == "attribute_item":
            return []
        if kind == "macro_definition":
            name = f"{text(node.child_by_field_name('name'))}!"
            self.builder.declare(node, "function", name, scope, kind="macro")
            return []
        if kind == "macro_invocation":
            name = text(node.child_by_field_name("macro"))
            if name.rpartition("::")[2] not in _STANDARD_MACROS:
                self.builder.add_call(node, scope, f"{name}!", None, "macro")
            for tokens in children(node, "token_tree"):
                self.visit_tokens(tokens, scope)
            return []
        if kind == "let_declaration":
            declared = node.child_by_field_name("type")
            value = node.child_by_field_name("value")
            self.bind(
                scope,
                node.child_by_field_name("pattern"),
                self.type(declared, self.bounds(node))
                if declared is not None
                else self.value_type(value),
            )
        elif kind in {"const_item", "static_item"}:
            self.builder.bind(
                scope,
                text(node.child_by_field_name("name")),
                self.type(node.child_by_field_name("type"), {}),
            )
        elif kind in {"let_condition", "for_expression", "match_arm"}:
            self.bind(scope, node.child_by_field_name("pattern"))
        elif kind == "closure_expression":
            inner = self.builder.anonymous(scope)
            parameters = node.child_by_field_name("parameters")
            bounds = self.bounds(node)
            for item in children(parameters):
                if item.type == "parameter":
                    self.bind(
                        inner,
                        item.child_by_field_name("pattern"),
                        self.type(item.child_by_field_name("type"), bounds),
                    )
                else:
                    self.bind(inner, item)
            return [(child, inner) for child in children(node) if child != parameters]
        elif kind == "call_expression":
            function = node.child_by_field_name("function")
            path = self.path(function)
            arguments = node.child_by_field_name("arguments")
            count = sum("comment" not in item.type for item in children(arguments))
            self.builder.add_call(
                node, scope, re.sub(r"\s+", "", text(function)) if path else "", count, path=path
            )
        elif kind == "struct_expression":
            self.builder.add_call(
                node, scope, text(node.child_by_field_name("name")), None, "constructor"
            )
        return None

    def visit_tokens(self, tokens: Node, scope: Scope) -> None:
        """Report calls inside a macro, whose arguments the grammar does not parse."""
        stack = [tokens]
        while stack:
            path: list[str] = []
            joined = False
            for item in stack.pop().children:
                kind, value = item.type, text(item)
                if kind in {"identifier", "self", "super", "crate"}:
                    path = [*path, value] if joined and path else [] if joined else [value]
                    joined = False
                elif value in {".", "::"}:
                    # After anything but a name, the call is on an unknown value.
                    if not path:
                        path = ["?"]
                    joined = True
                    if value == "." and path == ["self"]:
                        path = ["this"]
                elif kind == "token_tree":
                    if value.startswith("(") and path and "?" not in path and not joined:
                        if path[0] == "super":
                            path[0] = "@super"
                        self.builder.add_call(
                            item, scope, ".".join(path), None, path=path, is_in_macro=True
                        )
                    stack.append(item)
                    path, joined = ["?"], False
                else:
                    path, joined = [], False

    def visit_module(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        name = text(node.child_by_field_name("name"))
        body = node.child_by_field_name("body")
        attributes = _attributes(node)
        is_test_code = any(re.match(r"cfg\s*\(\s*test\b", text(item)) for item in attributes)
        if body is not None:
            return [(body, self.builder.namespace(scope, name, is_test_code))]
        path = next(
            (match[1] for item in attributes if (match := re.match(r'path\s*=\s*"(.+)"', text(item)))),
            None,
        )
        self.builder.add_import(
            node,
            scope,
            name,
            style="mod",
            namespace=self.namespace(node),
            **({"path": path} if path else {}),
        )
        return []

    @staticmethod
    def namespace(node: Node) -> str:
        """Return the modules around a node, inside its file."""
        names = []
        parent = node.parent
        while parent is not None:
            if parent.type == "mod_item":
                names.append(text(parent.child_by_field_name("name")))
            parent = parent.parent
        return ".".join(reversed(names))

    def visit_use(self, node: Node | None, prefix: list[str], statement: Node, scope: Scope) -> None:
        if node is None:
            return
        if node.type == "use_list":
            for item in children(node):
                self.visit_use(item, prefix, statement, scope)
        elif node.type == "scoped_use_list":
            path = [*prefix, *self.parts(node.child_by_field_name("path"))]
            self.visit_use(node.child_by_field_name("list"), path, statement, scope)
        elif node.type == "use_wildcard":
            path = [*prefix, *self.parts(next(children(node), None))]
            self.add_use(node, scope, path, "*", statement)
        elif node.type == "use_as_clause":
            path = [*prefix, *self.parts(node.child_by_field_name("path"))]
            self.add_use(node, scope, path, text(node.child_by_field_name("alias")), statement)
        elif node.type == "self":
            self.add_use(node, scope, prefix or ["self"], None, statement)
        else:
            self.add_use(node, scope, [*prefix, *self.parts(node)], None, statement)

    @staticmethod
    def parts(node: Node | None) -> list[str]:
        return [part for part in re.sub(r"\s+", "", text(node)).split("::") if part]

    def add_use(
        self, node: Node, scope: Scope, path: list[str], alias: str | None, statement: Node
    ) -> None:
        if not path:
            return
        self.builder.add_import(
            node,
            scope,
            "::".join(path),
            "*" if alias == "*" else None,
            alias if alias not in {None, "*", path[-1]} else None,
            style="use",
            namespace=self.namespace(statement),
            is_public=has_token(statement, "visibility_modifier"),
        )

    def visit_type(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        kind = _TYPES[node.type]
        inner = self.builder.declare(
            node,
            "class",
            text(node.child_by_field_name("name")),
            scope,
            kind=kind,
            decorators=[
                decorator(text(next(children(item), None)), item) for item in _attributes(node)
            ],
        )
        body = node.child_by_field_name("body")
        bounds = self.bounds(node)
        if kind == "type":
            aliased = self.type(node.child_by_field_name("type"), {})
            self.builder.add_base(node, inner, aliased or "", "alias")
            return []
        if kind == "trait":
            for item in children(node.child_by_field_name("bounds")):
                if item.type != "lifetime":
                    self.builder.add_base(item, inner, text(item))
            return [(item, inner) for item in children(body)]
        for item in children(body, "field_declaration"):
            self.builder.bind(
                inner,
                text(item.child_by_field_name("name")),
                self.type(item.child_by_field_name("type"), bounds),
            )
        return []

    def visit_impl(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        bounds = self.bounds(node)
        owner = self.type(node.child_by_field_name("type"), {})
        path = split_name(owner or "")
        trait = node.child_by_field_name("trait")
        if path and trait is not None and owner not in bounds:
            self.builder.add_outside_base(node, scope, ".".join(path), text(trait))
        result: list[tuple[Node, Scope]] = []
        for item in children(node.child_by_field_name("body")):
            if item.type == "function_item" and path:
                result.extend(self.visit_function(item, scope, ".".join(path)))
            else:
                result.append((item, scope))
        return result

    def visit_function(
        self, node: Node, scope: Scope, owner: str | None
    ) -> Iterable[tuple[Node, Scope]]:
        attributes = _attributes(node)
        names = [text(next(children(item), None)) for item in attributes]
        is_test = any(name.rpartition("::")[2] in _TESTS for name in names)
        parameters = node.child_by_field_name("parameters")
        bounds = self.bounds(node)
        is_method = owner is not None or scope.draft.type == "class"
        inner = self.builder.declare(
            node,
            "method" if is_method else "function",
            text(node.child_by_field_name("name")),
            scope,
            kind="method" if is_method else "function",
            owner=owner,
            parameters=self.parameters(parameters, bounds),
            decorators=[
                decorator(name, item) for name, item in zip(names, attributes, strict=True)
            ],
            is_async=has_token(node, "async"),
            is_test=is_test,
            returns=self.type(node.child_by_field_name("return_type"), bounds, result=True),
            **({"test_framework": "rust"} if is_test else {}),
        )
        for item in children(parameters, "parameter"):
            pattern = item.child_by_field_name("pattern")
            if pattern is not None and pattern.type != "identifier":
                self.bind(
                    inner, pattern, self.type(item.child_by_field_name("type"), bounds)
                )
        body = node.child_by_field_name("body")
        return [(body, inner)] if body is not None else []


class _RustLinker(Linker):
    separates_tests = True
    ecosystem = "rust"

    def __init__(self, results: Mapping[str, ExtractionResult], project: Project) -> None:
        # Library name -> full name of its root module.
        self.crates: dict[str, str] = {}
        # Module of a file, by "module.name" for files that are in several crates.
        self.shared: dict[str, str] = {}
        names = self.module_names(results, project)
        super().__init__(
            {path: self.renamed(result, names[path]) for path, result in results.items()},
            project,
        )
        self.module_files = {name: self.files[path] for path, name in names.items()}
        self.crate_of = {path: name.split(".")[0] for path, name in names.items()}
        # Module -> name -> path, and module -> paths of "use x::*".
        self.uses: dict[str, dict[str, list[list[str]]]] = defaultdict(lambda: defaultdict(list))
        self.globs: dict[str, list[list[str]]] = defaultdict(list)
        self.macros: dict[str, list[CodeEntity]] = defaultdict(list)
        for file in self.files.values():
            for item in file.result.relationships:
                if item.type == "IMPORTS" and item.attributes["style"] == "use":
                    path = str(item.attributes["imported_module"]).split("::")
                    module = self.module_of(file, item)
                    if item.attributes["imported_symbol"] == "*":
                        self.globs[module].append(path)
                    else:
                        name = str(item.attributes["alias"] or path[-1])
                        self.uses[module][name].append(path)
            for entity in file.result.entities:
                if entity.attributes.get("kind") == "macro":
                    self.macros[entity.name].append(entity)
        for file in self.files.values():
            for entity in file.result.entities:
                if "owner" in entity.attributes:
                    self.adopt(file, entity)

    # Module tree

    def module_names(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, str]:
        """Follow the "mod" declarations from each crate's first file."""
        declared: dict[str, list[tuple[str, str]]] = {}
        for path, result in results.items():
            declared[path] = [
                (
                    ".".join(
                        filter(None, [str(item.attributes["namespace"]), str(item.attributes["imported_module"])])
                    ),
                    str(item.attributes.get("path") or ""),
                )
                for item in result.relationships
                if item.type == "IMPORTS" and item.attributes["style"] == "mod"
            ]
        names: dict[str, str] = {}
        for root, crate in self.crate_roots(results, project):
            queue = [(root, crate)]
            while queue:
                path, name = queue.pop()
                if path in names:
                    if names[path] != name:
                        self.shared[name] = names[path]
                    continue
                names[path] = name
                folder = posixpath.dirname(path)
                inner = folder
                if path != root and posixpath.basename(path) != "mod.rs":
                    inner = posixpath.splitext(path)[0]
                for module, given in declared[path]:
                    relative = module.replace(".", "/")
                    options = [f"{inner}/{relative}.rs", f"{inner}/{relative}/mod.rs"]
                    if given:
                        options = [f"{folder}/{given}"]
                    for option in options:
                        child = posixpath.normpath(option).lstrip("/")
                        if child in results:
                            queue.append((child, f"{name}.{module}"))
                            break
        for path in results:
            names.setdefault(path, self.key(path))
        return names

    @staticmethod
    def key(path: str) -> str:
        return f"{_ROOT}{path}".replace(".", "·")

    def crate_roots(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> list[tuple[str, str]]:
        libraries, others = [], []
        for path, content in sorted(project.contents.items()):
            if posixpath.basename(path) != "Cargo.toml":
                continue
            try:
                data = tomllib.loads(content.decode("utf-8", "replace"))
            except (ValueError, RecursionError):
                continue
            folder = posixpath.dirname(path)
            package = data.get("package")
            if not isinstance(package, dict):
                continue
            library = data.get("lib") if isinstance(data.get("lib"), dict) else {}
            root = posixpath.normpath(
                posixpath.join(folder, str(library.get("path") or "src/lib.rs"))
            )
            name = str(library.get("name") or package.get("name")).replace("-", "_")
            if root in results:
                key = self.key(root)
                self.crates.setdefault(name, key)
                libraries.append((root, key))
            paths = [
                posixpath.normpath(posixpath.join(folder, str(item["path"])))
                for kind in ("bin", "test", "example", "bench")
                for item in data.get(kind) or ()
                if isinstance(item, dict) and item.get("path")
            ]
            prefix = f"{folder}/" if folder else ""
            pattern = re.compile(
                re.escape(prefix)
                + r"(build\.rs|src/main\.rs|(src/bin|tests|examples|benches)/([^/]+\.rs|[^/]+/main\.rs))"
            )
            paths += [item for item in sorted(results) if pattern.fullmatch(item)]
            others += [(item, self.key(item)) for item in paths if item in results]
        return libraries + others

    @staticmethod
    def renamed(result: ExtractionResult, name: str) -> ExtractionResult:
        return replace(
            result,
            entities=tuple(
                replace(
                    entity,
                    attributes={
                        **entity.attributes,
                        "full_name": f"{name}.{full_name(entity)}".rstrip("."),
                    },
                )
                for entity in result.entities
            ),
        )

    def module_of(self, file: SourceFile, item: Relationship) -> str:
        return f"{file.package}.{item.attributes['namespace']}".rstrip(".")

    def adopt(self, file: SourceFile, entity: CodeEntity) -> None:
        """Connect a method to its type, which can be in another module."""
        module = self.namespace_of(entity)
        found = self.resolve_path(module, str(entity.attributes["owner"]).split(".")) or ()
        classes = tuple(
            item for item in found if isinstance(item, CodeEntity) and item.type == "class"
        )
        if len(classes) != 1:
            return
        self.owners[entity.id] = classes
        path = f"{full_name(classes[0])}.{entity.name}"
        if path != full_name(entity):
            self.by_full_name[path].append(entity)

    # Names

    def resolve_path(
        self, module: str, path: list[str], seen: frozenset[tuple[str, str]] = frozenset()
    ) -> Found:
        """Resolve a path such as crate::a::B from inside a module."""
        found: Found
        head, rest = path[0], path[1:]
        if head == "crate":
            found = (Package(module.split(".")[0]),)
        elif head == "self":
            found = (Package(module),)
        elif head in {"super", "@super"}:
            found = (Package(module.rpartition(".")[0] or module),)
        else:
            found = self.module_item(module, head, seen)
            if found is None and head in self.crates:
                found = (Package(self.crates[head]),)
        for part in rest:
            if not found:
                return found
            result: list[Symbol] = []
            for symbol in found:
                if isinstance(symbol, Package):
                    if part in {"super", "@super"}:
                        item: Found = (Package(symbol.name.rpartition(".")[0]),)
                    else:
                        item = self.module_item(symbol.name, part, seen)
                elif symbol.type == "class":
                    item = self.member([symbol], part)
                else:
                    item = None
                if item is not None and not item:
                    return HIDDEN
                result.extend(item or ())
            found = tuple(result) or None
        return found

    def module_item(
        self, module: str, name: str, seen: frozenset[tuple[str, str]] = frozenset()
    ) -> Found:
        """Look up a name that a module declares or brings in with "use"."""
        if (module, name) in seen:
            return None
        seen |= {(module, name)}
        if found := self.in_package(module, name):
            return found
        if other := self.shared.get(f"{module}.{name}"):
            return (Package(other),)
        if module in self.uses and name in self.uses[module]:
            results: list[Symbol] = []
            for path in self.uses[module][name]:
                results.extend(self.resolve_path(module, path, seen) or ())
            return tuple({getattr(item, "id", item): item for item in results}.values())
        results = []
        for path in self.globs.get(module, ()):
            for symbol in self.resolve_path(module, path, seen) or ():
                if isinstance(symbol, Package):
                    results.extend(self.module_item(symbol.name, name, seen) or ())
                elif symbol.type == "class":
                    results.extend(self.by_full_name.get(f"{full_name(symbol)}.{name}", ()))
        return tuple({getattr(item, "id", item): item for item in results}.values()) or None

    def visible(self, file: SourceFile, entity: CodeEntity, name: str) -> Found:
        if name.endswith("!"):
            return tuple(
                item
                for item in self.macros.get(name, ())
                if self.crate_of[self.file_of[item.id].path] == self.crate_of[file.path]
            )
        return self.resolve_path(self.namespace_of(entity), [name])

    def descend(self, symbols: tuple[Symbol, ...], name: str) -> Found:
        packages = [item for item in symbols if isinstance(item, Package)]
        if packages:
            return self.resolve_path(packages[0].name, ["self", name])
        return super().descend(symbols, name)

    def link_import(self, file: SourceFile, item: Relationship) -> ImportLink:
        module = self.module_of(file, item)
        path = str(item.attributes["imported_module"]).split("::")
        if item.attributes["style"] == "mod":
            path = ["self", *path]
        found = self.resolve_path(module, path)
        if found:
            targets = []
            for symbol in found:
                if isinstance(symbol, CodeEntity):
                    targets.append(symbol)
                elif symbol.name in self.module_files:
                    targets.append(self.module_files[symbol.name].module)
            if len(targets) == 1:
                return ImportLink(targets=tuple(targets))
            return ImportLink(ambiguous=len(targets) > 1)
        if (
            path[0] in {"crate", "self", "super"}
            or path[0] in self.crates
            or self.in_package(module, path[0])
            or (path[0] in self.uses[module] and self.uses[module][path[0]] != [path])
        ):
            return ImportLink()
        return ImportLink(external=path[0])

    def is_standard_library(self, module: str) -> bool | None:
        return module in _STANDARD


class RustAdapter:
    languages = frozenset({"rust"})

    def extractor_name(self, language: str) -> str:
        return "tree-sitter-rust"

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        result = parse_source(content, language)
        builder = Builder(result, file_path)
        is_test_code = bool(re.search(r"(^|/)(tests|benches)/|(^|/)tests?\.rs$", file_path))
        builder.module.attributes["is_test_code"] = is_test_code
        root = builder.root
        walk(
            result.root_node,
            Scope(root.draft, root.qualified_name, root.full_name, is_test_code),
            _RustExtractor(builder).visit,
        )
        return builder.finish()

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        return _RustLinker(results, project).link()
