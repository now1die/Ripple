"""JavaScript and TypeScript, with JSX."""

from __future__ import annotations

import json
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
    split_name,
    text,
    walk,
)
from extraction.languages.linking import HIDDEN, Found, ImportLink, Linker, SourceFile
from ingestion.parser import parse_source

_FUNCTIONS = {
    "arrow_function",
    "function_expression",
    "function",
    "generator_function",
}
_CLASSES = {
    "class_declaration": "class",
    "abstract_class_declaration": "class",
    "class": "class",
    "interface_declaration": "interface",
    "enum_declaration": "enum",
}
_METHODS = {
    "method_definition",
    "method_signature",
    "abstract_method_signature",
}
_FIELDS = {"public_field_definition", "field_definition", "property_signature"}
_TEST_CALLS = {"it", "test", "specify"}
_TEST_GROUPS = {"describe", "suite", "context"}
_EXTENSIONS = (
    ".ts", ".tsx", ".mts", ".cts", ".d.ts", ".js", ".jsx", ".mjs", ".cjs",
)
# TypeScript files are imported by the name of the JavaScript that they produce.
_SOURCES_OF = {
    ".js": (".ts", ".tsx", ".d.ts"),
    ".jsx": (".tsx",),
    ".mjs": (".mts",),
    ".cjs": (".cts",),
}
_NODE_MODULES = frozenset(
    "assert async_hooks buffer child_process cluster console constants crypto dgram "
    "diagnostics_channel dns domain events fs http http2 https inspector module net os "
    "path perf_hooks process punycode querystring readline repl stream string_decoder "
    "sys timers tls trace_events tty url util v8 vm wasi worker_threads zlib".split()
)


def _string(node: Node | None) -> str | None:
    """Return the value of a plain string, or None for anything computed."""
    if node is None or node.type not in {"string", "template_string"}:
        return None
    if any(child.type == "template_substitution" for child in node.named_children):
        return None
    return text(node)[1:-1]


_WRAPPERS = {
    "parenthesized_expression",
    "as_expression",
    "satisfies_expression",
    "non_null_expression",
    "type_assertion",
}
# Calls that return the function they are given, as React components often use.
_FUNCTION_WRAPPERS = {"memo", "forwardRef", "React.memo", "React.forwardRef"}


def _unwrapped(node: Node | None) -> Node | None:
    """Remove what does not change a value, such as ``(x as Type)``."""
    while node is not None:
        if node.type in _WRAPPERS:
            inner = next(children(node), None)
            if node.type == "type_assertion":  # <Type>x
                inner = node.named_children[-1] if node.named_children else None
        elif (
            node.type == "call_expression"
            and text(node.child_by_field_name("function")) in _FUNCTION_WRAPPERS
        ):
            inner = next(children(node.child_by_field_name("arguments")), None)
        else:
            return node
        node = inner
    return None


class _Extractor:
    def __init__(self, builder: Builder) -> None:
        self.builder = builder
        # What the file offers: exported name -> how to find it.
        self.exports: list[dict[str, str | None]] = []
        builder.module.attributes["exports"] = self.exports
        # "const a = b", where a is another name for b.
        self.aliases: dict[str, str] = {}
        builder.module.attributes["aliases"] = self.aliases

    def parameters(self, node: Node | None, scope_names: list[str]) -> list[dict[str, object]]:
        found = []
        for child in children(node):
            if child.type in {"comment", "decorator"}:
                continue
            pattern = child.child_by_field_name("pattern") or child
            optional = child.type in {"optional_parameter", "assignment_pattern"} or (
                child.child_by_field_name("value") is not None
            )
            if child.type == "assignment_pattern":
                pattern = child.child_by_field_name("left") or child
            variadic = pattern.type == "rest_pattern"
            if variadic:
                pattern = next(children(pattern), pattern)
            declared = child.child_by_field_name("type")
            name = text(pattern) if pattern.type in {"identifier", "this"} else None
            if name is None:
                scope_names.extend(self.pattern_names(pattern))
            found.append(
                parameter(
                    name,
                    text(declared).lstrip(": ") if declared is not None else None,
                    text(child),
                    optional=optional,
                    variadic=variadic,
                )
            )
        return found

    def pattern_names(self, node: Node) -> Iterable[str]:
        """Yield the variables that a destructuring pattern creates."""
        stack = [node]
        while stack:
            item = stack.pop()
            if item.type in {"identifier", "shorthand_property_identifier_pattern"}:
                yield text(item)
            elif item.type == "pair_pattern":
                stack.append(item.child_by_field_name("value"))
            elif item.type in {"assignment_pattern", "object_assignment_pattern"}:
                stack.append(item.child_by_field_name("left"))
            else:
                stack.extend(item.named_children)

    def export(self, name: str, local: str | None, module: str | None = None) -> None:
        self.exports.append({"name": name, "local": local, "module": module})

    def function(
        self,
        node: Node,
        name: str,
        scope: Scope,
        *,
        declared_at: Node | None = None,
        kind: str = "function",
        is_method: bool = False,
        decorators: list[dict[str, object]] | None = None,
        **attributes: object,
    ) -> list[tuple[Node, Scope]]:
        """Declare a function and return its contents to visit."""
        names: list[str] = []
        parameters = self.parameters(node.child_by_field_name("parameters"), names)
        if single := node.child_by_field_name("parameter"):  # x => ...
            parameters = [parameter(text(single), None, text(single))]
        inner = self.builder.declare(
            declared_at or node,
            "method" if is_method else "function",
            name,
            scope,
            kind=kind,
            parameters=parameters,
            decorators=decorators,
            is_async=has_token(node, "async"),
            returns=text(node.child_by_field_name("return_type")).lstrip(": ") or None,
            **attributes,
        )
        inner.draft.has_own_this = not is_method and node.type != "arrow_function"
        for extra in names:
            inner.draft.bind(extra)
        return [
            (child, inner)
            for field in ("parameters", "body")
            if (child := node.child_by_field_name(field)) is not None
        ]

    def decorators(self, node: Node) -> list[dict[str, object]]:
        found = []
        for child in children(node, "decorator"):
            target = next(children(child), None)
            if target is not None and target.type == "call_expression":
                target = target.child_by_field_name("function")
            if target is not None:
                found.append(decorator(text(target), child))
        return found

    def visit(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        kind = node.type
        if kind in _CLASSES:
            return self.visit_class(node, scope)
        if kind in {
            "function_declaration", "generator_function_declaration", "function_signature",
        }:
            return self.function(node, text(node.child_by_field_name("name")), scope)
        if kind in _METHODS and scope.draft.type == "class":
            name = text(node.child_by_field_name("name"))
            following = self.function(
                node,
                name,
                scope,
                kind="constructor" if name == "constructor" else "method",
                is_method=True,
                decorators=self.decorators(node),
                is_static=has_token(node, "static"),
            )
            if name == "constructor":
                # "constructor(private api: Api)" also declares a field.
                for item in children(node.child_by_field_name("parameters")):
                    if has_token(item, "private", "public", "protected", "readonly"):
                        pattern = item.child_by_field_name("pattern")
                        declared = item.child_by_field_name("type")
                        self.builder.bind(scope, text(pattern), text(declared).lstrip(": "))
            return following
        if kind == "method_definition":  # In an object literal.
            return self.function(node, text(node.child_by_field_name("name")), scope)
        if kind in _FIELDS and scope.draft.type == "class":
            return self.visit_field(node, scope)
        if kind == "internal_module" or kind == "module":
            name = split_name(text(node.child_by_field_name("name")))
            body = node.child_by_field_name("body")
            if name and body is not None:
                return [(body, self.builder.namespace(scope, ".".join(name)))]
            return []
        if kind == "variable_declarator":
            return self.visit_variable(node, scope)
        if kind == "assignment_expression":
            return self.visit_assignment(node, scope)
        if kind == "pair":
            value = node.child_by_field_name("value")
            if value is not None and value.type in _FUNCTIONS:
                name = text(node.child_by_field_name("key")).strip("'\"")
                return self.function(value, name, scope, declared_at=node)
        elif kind in _FUNCTIONS:
            names: list[str] = []
            typed = self.parameters(node.child_by_field_name("parameters"), names)
            names.append(text(node.child_by_field_name("parameter")))
            inner = self.builder.anonymous(
                scope, names, has_own_this=node.type != "arrow_function"
            )
            for item in typed:
                self.builder.bind(inner, str(item["name"] or ""), item["type"])
            return [(child, inner) for child in node.named_children]
        elif kind == "catch_clause":
            if (item := node.child_by_field_name("parameter")) is not None:
                for name in self.pattern_names(item):
                    self.builder.bind(scope, name)
        elif kind == "for_in_statement":
            if node.child_by_field_name("kind") is not None:
                for name in self.pattern_names(node.child_by_field_name("left")):
                    self.builder.bind(scope, name)
        elif kind == "import_statement":
            self.visit_import(node, scope)
            return []
        elif kind == "export_statement":
            return self.visit_export(node, scope)
        elif kind == "call_expression":
            return self.visit_call(node, scope)
        elif kind == "new_expression":
            arguments = node.child_by_field_name("arguments")
            self.builder.add_call(
                node,
                scope,
                text(node.child_by_field_name("constructor")),
                arguments.named_child_count if arguments is not None else 0,
                "constructor",
            )
        elif kind in {"jsx_opening_element", "jsx_self_closing_element"}:
            name = text(node.child_by_field_name("name"))
            # Lowercase elements such as <div> are HTML.
            if name[:1].isupper() or "." in name:
                self.builder.add_call(node, scope, name, None, "jsx")
        return None

    def visit_class(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        name = text(node.child_by_field_name("name"))
        if not name:
            if node.parent is None or node.parent.type != "export_statement":
                return None
            name = "default"
        inner = self.builder.declare(
            node,
            "class",
            name,
            scope,
            kind=_CLASSES[node.type],
            decorators=self.decorators(node) + self.decorators(node.parent or node)
            if node.parent is not None and node.parent.type == "export_statement"
            else self.decorators(node),
        )
        following: list[tuple[Node, Scope]] = []
        for heritage in children(node, "class_heritage", "extends_type_clause"):
            clauses = list(children(heritage, "extends_clause", "implements_clause"))
            for clause in clauses or [heritage]:
                base_kind = "implements" if clause.type == "implements_clause" else "extends"
                for base in children(clause):
                    if base.type == "type_arguments":
                        continue
                    if split_name(text(base)):
                        self.builder.add_base(base, inner, text(base), base_kind)
                    else:
                        # "extends mixin(Base)" has a base that cannot be named.
                        inner.draft.attributes["has_unknown_base"] = True
                        following.append((base, scope))
        body = node.child_by_field_name("body")
        return following + ([(body, inner)] if body is not None else [])

    def visit_field(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        name = text(node.child_by_field_name("name") or node.child_by_field_name("property"))
        value = node.child_by_field_name("value")
        if value is not None and value.type in _FUNCTIONS:
            return self.function(
                value, name, scope, declared_at=node, kind="method", is_method=True,
                is_static=has_token(node, "static"),
            )
        self.builder.bind(scope, name, self.declared_type(node, value))
        return [(value, scope)] if value is not None else []

    @staticmethod
    def declared_type(node: Node, value: Node | None) -> str | None:
        declared = node.child_by_field_name("type")
        if declared is not None:
            return text(declared).lstrip(": ")
        if value is not None and value.type == "new_expression":
            return text(value.child_by_field_name("constructor"))
        if value is not None and value.type == "call_expression":
            return "=" + text(value.child_by_field_name("function"))
        return None

    def visit_variable(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        name = node.child_by_field_name("name")
        value = _unwrapped(node.child_by_field_name("value"))
        if name is None:
            return None
        plain = name.type == "identifier"
        if plain and value is not None and value.type in _FUNCTIONS:
            return self.function(value, text(name), scope, declared_at=node)
        if plain and value is not None and value.type == "class":
            inner = self.visit_class(value, scope)
            if inner is not None:
                return inner
        required = self.required_module(value)
        if value is not None and value.type == "member_expression" and plain:
            # const y = require('x').y
            module = self.required_module(value.child_by_field_name("object"))
            if module is not None and scope.draft.type == "module":
                symbol = text(value.child_by_field_name("property"))
                self.builder.add_import(
                    node, scope, module, symbol, text(name), style="require"
                )
                return []
        if plain and value is not None and value.type == "identifier":
            if scope.draft.type == "module":
                self.aliases[text(name)] = text(value)
                return []
        if required is not None and scope.draft.type == "module":
            if plain:
                self.builder.add_import(node, scope, required, None, text(name), style="require")
            elif name.type == "object_pattern":
                for item in name.named_children:
                    if item.type == "shorthand_property_identifier_pattern":
                        self.builder.add_import(
                            node, scope, required, text(item), None, style="require"
                        )
                    elif item.type == "pair_pattern":
                        self.builder.add_import(
                            node, scope, required,
                            text(item.child_by_field_name("key")),
                            text(item.child_by_field_name("value")),
                            style="require",
                        )
            return []
        if plain:
            self.builder.bind(scope, text(name), self.declared_type(node, value))
        else:
            for item in self.pattern_names(name):
                self.builder.bind(scope, item)
        return [(value, scope)] if value is not None else []

    @staticmethod
    def required_module(node: Node | None) -> str | None:
        """Return the module of ``require('x')`` or ``await import('x')``."""
        if node is not None and node.type == "await_expression":
            node = next(children(node), None)
        if node is None or node.type != "call_expression":
            return None
        if text(node.child_by_field_name("function")) not in {"require", "import"}:
            return None
        return _string(next(children(node.child_by_field_name("arguments")), None))

    def visit_assignment(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
        target = text(left)
        exported = None
        if target == "module.exports":
            exported = "default"
        elif match := re.fullmatch(r"(?:module\.)?exports\.([\w$]+)", target):
            exported = match[1]
        if right is None:
            return None
        if exported is not None:
            required = self.required_module(right)
            if required is not None:
                self.builder.add_import(node, scope, required, style="reexport")
                if exported == "default":
                    self.export("*", None, required)
                    self.export("default", None, required)
                else:
                    self.export(exported, "*", required)
                return []
            if right.type == "identifier":
                self.export(exported, text(right))
            elif right.type == "object" and exported == "default":
                for item in right.named_children:
                    if item.type == "shorthand_property_identifier":
                        self.export(text(item), text(item))
                    elif item.type == "pair":
                        value = item.child_by_field_name("value")
                        key = text(item.child_by_field_name("key"))
                        if value is not None and value.type == "identifier":
                            self.export(key, text(value))
                        else:
                            self.export(key, key)
                    elif item.type == "method_definition":
                        name = text(item.child_by_field_name("name"))
                        self.export(name, name)
            elif right.type in _FUNCTIONS or right.type == "class":
                name = text(right.child_by_field_name("name")) or exported
                self.export(exported, name)
                if right.type == "class":
                    return self.visit_class(right, scope) or [(right, scope)]
                return self.function(right, name, scope, declared_at=node)
            return [(right, scope)]
        if right.type in _FUNCTIONS and left is not None and left.type == "member_expression":
            path = split_name(target)
            if path and len(path) == 3 and path[1] == "prototype":
                return self.function(
                    right, path[2], scope, declared_at=node, kind="method",
                    is_method=True, owner=path[0],
                )
        return None

    def visit_import(self, node: Node, scope: Scope) -> None:
        module = _string(node.child_by_field_name("source"))
        clause = next(children(node, "import_clause", "import_require_clause"), None)
        if clause is not None and clause.type == "import_require_clause":
            module = _string(clause.child_by_field_name("source"))
            name = next(children(clause, "identifier"), None)
            self.builder.add_import(node, scope, module, None, text(name), style="require")
            return
        if module is None:
            return
        found = False
        for item in children(clause):
            if item.type == "identifier":
                self.builder.add_import(node, scope, module, "default", text(item))
                found = True
            elif item.type == "namespace_import":
                self.builder.add_import(
                    node, scope, module, "*", text(next(children(item), None))
                )
                found = True
            elif item.type == "named_imports":
                for specifier in children(item, "import_specifier"):
                    alias = specifier.child_by_field_name("alias")
                    self.builder.add_import(
                        node,
                        scope,
                        module,
                        text(specifier.child_by_field_name("name")).strip("'\""),
                        text(alias) or None,
                    )
                    found = True
        if not found:
            self.builder.add_import(node, scope, module)

    def visit_export(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        module = _string(node.child_by_field_name("source"))
        is_default = any(child.type == "default" for child in node.children)
        clause = next(children(node, "export_clause"), None)
        namespace = next(children(node, "namespace_export"), None)
        if clause is not None:
            for item in children(clause, "export_specifier"):
                name = text(item.child_by_field_name("name")).strip("'\"")
                alias = text(item.child_by_field_name("alias")).strip("'\"") or name
                self.export(alias, name, module)
                if module is not None:
                    self.builder.add_import(node, scope, module, name, style="reexport")
            return []
        if module is not None:
            name = text(next(children(namespace), None)) if namespace is not None else "*"
            self.export(name, "*" if namespace is not None else None, module)
            self.builder.add_import(node, scope, module, "*", style="reexport")
            return []
        if scope.draft.type != "module" or scope.full_name != self.builder.root.full_name:
            return None  # Inside a TypeScript namespace.
        declaration = node.child_by_field_name("declaration")
        value = node.child_by_field_name("value")
        if declaration is not None:
            for name in self.declared_names(declaration):
                self.export("default" if is_default else name, name)
        elif value is not None and is_default:
            if value.type in _FUNCTIONS:
                name = text(value.child_by_field_name("name")) or "default"
                self.export("default", name)
                return self.function(value, name, scope, declared_at=node)
            if value.type == "identifier":
                self.export("default", text(value))
            elif value.type == "class":
                self.export("default", text(value.child_by_field_name("name")) or "default")
            else:
                self.export("default", None)
        elif any(child.type == "=" for child in node.children):
            for item in children(node, "identifier"):  # export = Name
                self.export("default", text(item))
        return None

    def declared_names(self, node: Node) -> Iterable[str]:
        if node.type in {"lexical_declaration", "variable_declaration"}:
            for item in children(node, "variable_declarator"):
                yield from self.pattern_names(item.child_by_field_name("name"))
        elif node.type == "ambient_declaration":
            for item in children(node):
                yield from self.declared_names(item)
        else:
            name = text(node.child_by_field_name("name"))
            yield name or "default"

    def visit_call(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        function = node.child_by_field_name("function")
        arguments = node.child_by_field_name("arguments")
        callee = text(function)
        values = [item for item in children(arguments) if item.type != "comment"]
        if callee in {"require", "import"} and values:
            module = _string(values[0])
            if module is not None:
                self.builder.add_import(node, scope, module, style="require")
                return []
        head = re.split(r"[.(`]", callee, maxsplit=1)[0]
        if head in _TEST_CALLS | _TEST_GROUPS and len(values) >= 2:
            name = _string(values[0])
            body = next((item for item in values[1:] if item.type in _FUNCTIONS), None)
            if name is not None and body is not None:
                if head in _TEST_GROUPS:
                    inner = self.builder.namespace(scope, name.replace(".", "·"), True)
                    return [(child, inner) for child in body.named_children]
                return self.function(
                    body,
                    name,
                    scope,
                    declared_at=node,
                    kind="test",
                    is_test=True,
                    test_framework="javascript",
                )
        self.builder.add_call(node, scope, callee, len(values))
        return None


def _is_test_path(path: str) -> bool:
    name = posixpath.basename(path)
    return bool(re.search(r"\.(test|spec|cy|e2e)\.[cm]?[jt]sx?$", name)) or (
        "__tests__" in path.split("/")
    )


def _json_with_comments(content: bytes) -> object:
    """Read JSON that may have comments and trailing commas, as tsconfig.json does."""
    value = content.decode("utf-8-sig", "replace")
    value = re.sub(
        r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*.*?\*/',
        lambda match: match[1] or "",
        value,
        flags=re.DOTALL,
    )
    value = re.sub(r'("(?:\\.|[^"\\])*")|,(?=\s*[}\]])', lambda match: match[1] or "", value)
    try:
        return json.loads(value)
    except (ValueError, RecursionError):
        return None  # Not JSON, or nested too deeply.


class _JavaScriptLinker(Linker):
    ecosystem = "npm"

    def __init__(self, results: Mapping[str, ExtractionResult], project: Project) -> None:
        super().__init__(results, project)
        # Directory of each tsconfig.json or jsconfig.json, with its import aliases.
        self.aliases: dict[str, list[tuple[str, list[str]]]] = {}
        self.base_urls: dict[str, str] = {}
        # Packages of this repository, by name.
        self.local_packages: dict[str, list[tuple[str, dict[str, object]]]] = {}
        for path in project.contents:
            name = posixpath.basename(path)
            if "node_modules" in path.split("/"):
                continue
            if name in {"tsconfig.json", "jsconfig.json", "tsconfig.base.json"}:
                self._read_config(path)
            elif name == "package.json":
                data = _json_with_comments(project.contents[path])
                if isinstance(data, dict) and isinstance(data.get("name"), str):
                    self.local_packages.setdefault(data["name"], []).append(
                        (posixpath.dirname(path), data)
                    )
        self.exports_of = {
            file.module.id: file.module.attributes.get("exports") or []
            for file in self.files.values()
        }

    def _read_config(self, path: str) -> None:
        directory = posixpath.dirname(path)
        options: dict[str, object] = {}
        base_directory = directory
        seen: set[str] = set()
        current: str | None = path
        while current is not None and current not in seen and current in self.project.contents:
            seen.add(current)
            data = _json_with_comments(self.project.contents[current])
            if not isinstance(data, dict):
                break
            found = data.get("compilerOptions")
            if isinstance(found, dict):
                for key in ("baseUrl", "paths"):
                    if key in found and key not in options:
                        options[key] = found[key]
                        if key == "paths" or "paths" not in options:
                            base_directory = posixpath.dirname(current)
            parent = data.get("extends")
            current = None
            if isinstance(parent, str) and parent.startswith("."):
                current = posixpath.normpath(posixpath.join(posixpath.dirname(path), parent))
                if not current.endswith(".json"):
                    current += ".json"
        base = options.get("baseUrl")
        root = base_directory
        if isinstance(base, str):
            root = posixpath.normpath(posixpath.join(base_directory, base))
            self.base_urls[directory] = "" if root == "." else root
        paths = options.get("paths")
        if isinstance(paths, dict):
            self.aliases[directory] = [
                (pattern, [posixpath.normpath(posixpath.join(root, item)) for item in targets])
                for pattern, targets in paths.items()
                if isinstance(targets, list) and all(isinstance(item, str) for item in targets)
            ]

    def find_file(self, path: str) -> str | None:
        """Find the file that an import path means, as Node and TypeScript do."""
        path = posixpath.normpath(path)
        path = "" if path == "." else path
        modules = self.project.modules
        if path in modules:
            return path
        stem, extension = posixpath.splitext(path)
        for source in _SOURCES_OF.get(extension, ()):
            if stem + source in modules:
                return stem + source
        for extension in _EXTENSIONS:
            if path and path + extension in modules:
                return path + extension
        for extension in _EXTENSIONS:
            if (candidate := posixpath.join(path, "index" + extension)) in modules:
                return candidate
        return None

    def find_module(self, file: SourceFile, module: str) -> tuple[str | None, bool]:
        """Return the file an import leads to, and whether it must be in this repository."""
        directory = posixpath.dirname(file.path)
        module = module.partition("?")[0]
        if module.startswith("."):
            path = posixpath.normpath(posixpath.join(directory, module))
            return (None if path.startswith("..") else self.find_file(path)), True
        while True:
            for pattern, targets in self.aliases.get(directory, ()):
                prefix, star, suffix = pattern.partition("*")
                if star:
                    if not (
                        module.startswith(prefix)
                        and module.endswith(suffix)
                        and len(module) >= len(prefix) + len(suffix)
                    ):
                        continue
                    middle = module[len(prefix) : len(module) - len(suffix)]
                elif module != pattern:
                    continue
                else:
                    middle = ""
                for target in targets:
                    if found := self.find_file(target.replace("*", middle)):
                        return found, True
                if pattern != "*":
                    return None, True
            if directory in self.base_urls:
                if found := self.find_file(posixpath.join(self.base_urls[directory], module)):
                    return found, True
            if not directory:
                break
            directory = posixpath.dirname(directory)
        return self.find_package(file, module)

    def find_package(self, file: SourceFile, module: str) -> tuple[str | None, bool]:
        parts = module.split("/")
        size = 2 if module.startswith("@") else 1
        packages = self.local_packages.get("/".join(parts[:size]), [])
        if not packages:
            return None, False
        if len(packages) > 1:
            # A package that imports itself by name means the one it is in.
            around = [
                item
                for item in packages
                if not item[0] or file.path.startswith(f"{item[0]}/")
            ]
            if not around:
                return None, True
            packages = [max(around, key=lambda item: len(item[0]))]
        directory, data = packages[0]
        if len(parts) > size:
            rest = "/".join(parts[size:])
            candidates = [rest, f"src/{rest}"]
        else:
            candidates = [
                value for key in ("source", "module", "main", "types")
                if isinstance(value := data.get(key), str)
            ] + ["src/index", "index"]
        for candidate in candidates:
            if found := self.find_file(posixpath.join(directory, candidate)):
                return found, True
        return None, True

    def link_import(self, file: SourceFile, item: Relationship) -> ImportLink:
        attributes = item.attributes
        module, symbol = attributes["imported_module"], attributes["imported_symbol"]
        name = attributes["alias"] or (symbol if symbol not in {None, "*"} else None)
        is_reexport = attributes.get("style") == "reexport"
        path, is_local = self.find_module(file, module)
        if path is None:
            if name and not is_reexport:
                file.bindings[name] = HIDDEN
            if is_local:
                return ImportLink()
            if module.startswith(("http:", "https:", "data:", "virtual:", "#", "/")):
                return ImportLink()
            size = 2 if module.startswith("@") else 1
            package = "/".join(module.removeprefix("node:").split("/")[:size])
            return ImportLink(external=package)
        target = self.project.modules[path]
        if target.id not in self.entities:
            return ImportLink(targets=(target,))  # A stylesheet, for example.
        # What the name means is only known when all files are read.
        if name and not is_reexport:
            self.waiting.append((file, name, target, symbol, attributes.get("style")))
        found = None
        if symbol not in {None, "*"}:
            found = self.exported(target, symbol)
        if found and len(found) == 1 and isinstance(found[0], CodeEntity):
            return ImportLink(targets=(found[0],))
        if found and len(found) > 1:
            return ImportLink(ambiguous=True)
        # The name is a constant or type, so the import leads to the file.
        return ImportLink(targets=(target,))

    def link(self) -> dict[str, ExtractionResult]:
        self.waiting: list[tuple[SourceFile, str, CodeEntity, str | None, object]] = []
        return super().link()

    def after_imports(self) -> None:
        for file, name, target, symbol, style in self.waiting:
            if symbol == "*" or symbol is None:
                found: Found = (target,)
                if style == "require" and symbol is None:
                    # "const Cart = require('./cart')" may be one exported thing.
                    single = self.exported(target, "default")
                    found = single if single else found
                file.bindings[name] = found
            else:
                file.bindings[name] = self.exported(target, symbol) or HIDDEN

    def exported(
        self, module: CodeEntity, name: str, seen: set[tuple[str, str]] | None = None
    ) -> Found:
        """Find what a file exports under a name, following re-exports.

        ``seen`` has what this search already looked at, so that it visits every file
        once, however many ways lead there.
        """
        if seen is None:
            try:
                return self.exported(module, name, set())
            except RecursionError:
                return HIDDEN  # A very long chain of re-exports.
        if (module.id, name) in seen or module.id not in self.exports_of:
            return None
        seen.add((module.id, name))
        exports = self.exports_of[module.id]
        wildcards = []
        for item in exports:
            if item["name"] == "*":
                wildcards.append(item)
            if item["name"] != name:
                continue
            if item["module"] is not None:
                path, _ = self.find_module(self.file_of[module.id], item["module"])
                target = self.project.modules.get(path or "")
                if target is None:
                    return HIDDEN
                if item["local"] == "*":
                    return (target,)
                return self.exported(target, item["local"] or "default", seen)
            local = item["local"]
            if local is None:
                return HIDDEN
            return self.own_name(module, local, seen)
        candidates: list = []
        if name != "default":
            for item in wildcards:
                path, _ = self.find_module(self.file_of[module.id], item["module"])
                target = self.project.modules.get(path or "")
                if target is not None:
                    candidates.extend(self.exported(target, name, seen) or ())
        return tuple({entity.id: entity for entity in candidates}.values()) or None

    def own_name(
        self, module: CodeEntity, name: str, seen: set[tuple[str, str]]
    ) -> Found:
        """Find what a name means at the top level of a file."""
        aliases = module.attributes.get("aliases") or {}
        visited: set[str] = set()
        while not self.children[module.id].get(name) and name in aliases:
            if name in visited:
                return HIDDEN
            visited.add(name)
            name = aliases[name]
        if found := self.children[module.id].get(name):
            return tuple(found)
        return self.imported_name(module, name, seen)

    def visible(self, file: SourceFile, entity: CodeEntity, name: str) -> Found:
        if name in (file.module.attributes.get("aliases") or {}):
            try:
                return self.own_name(file.module, name, set()) or HIDDEN
            except RecursionError:
                return HIDDEN
        return None

    def imported_name(
        self, module: CodeEntity, name: str, seen: set[tuple[str, str]]
    ) -> Found:
        """Follow "import { a } from './x'; export { a }"."""
        file = self.file_of[module.id]
        for item in file.result.relationships:
            if item.type != "IMPORTS" or item.attributes.get("style") == "reexport":
                continue
            symbol = item.attributes["imported_symbol"]
            if (item.attributes["alias"] or symbol) != name:
                continue
            path, _ = self.find_module(file, item.attributes["imported_module"])
            target = self.project.modules.get(path or "")
            if target is None:
                return HIDDEN
            if symbol in {None, "*"}:
                return (target,)
            return self.exported(target, symbol, seen)
        return None

    def module_member(self, module: CodeEntity, name: str) -> Found:
        return self.exported(module, name)

    def missing_member(self, classes: Iterable[CodeEntity]) -> Found:
        if any(item.attributes.get("has_unknown_base") for item in classes):
            return HIDDEN
        return None

    def is_standard_library(self, module: str) -> bool | None:
        return module in _NODE_MODULES


class JavaScriptAdapter:
    languages = frozenset({"javascript", "jsx", "typescript", "tsx"})

    def extractor_name(self, language: str) -> str:
        grammar = "javascript" if language in {"javascript", "jsx"} else "typescript"
        return f"tree-sitter-{grammar}"

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        result = parse_source(content, language)
        builder = Builder(result, file_path, root_name=file_path)
        extractor = _Extractor(builder)
        root = builder.root
        if _is_test_path(file_path):
            root = Scope(root.draft, root.qualified_name, root.full_name, True)
            builder.module.attributes["is_test_code"] = True
        walk(result.root_node, root, extractor.visit)
        return builder.finish()

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        return _JavaScriptLinker(results, project).link()
