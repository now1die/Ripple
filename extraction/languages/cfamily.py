"""C and C++.

What a file can use follows from its ``#include`` lines, so a name is only linked if
its declaration is in the file or in something that the file includes. The function
itself can be in another source file. Macros are not expanded, and every branch of an
``#if`` counts.

Macros can make code unreadable for the parser. If it finds errors, it gets copies in
which such macros are replaced by spaces, and the copy with the fewest errors is used.
Positions stay the same, and the stored code is always the original.
"""

from __future__ import annotations

import posixpath
import re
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
    has_token,
    parameter,
    remove_type_arguments,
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
from ingestion.parser import ParseResult, parse_source

_TYPES = {
    "class_specifier": "class",
    "struct_specifier": "struct",
    "union_specifier": "union",
    "enum_specifier": "enum",
}
_WRAPPERS = {
    "pointer_declarator", "reference_declarator", "parenthesized_declarator",
    "init_declarator", "array_declarator", "attributed_declarator",
}
_GOOGLE_TESTS = {"TEST", "TEST_F", "TEST_P", "TYPED_TEST", "TYPED_TEST_P"}
_BOOST_TESTS = {"BOOST_AUTO_TEST_CASE", "BOOST_FIXTURE_TEST_CASE"}
_BLOCK_TESTS = {"TEST_CASE", "SCENARIO", "TEST_CASE_METHOD"}
_CASTS = {"static_cast", "dynamic_cast", "const_cast", "reinterpret_cast"}
_SMART_POINTERS = re.compile(r"(?:std::)?(?:unique_ptr|shared_ptr)<(.*)>", re.DOTALL)
_MAKERS = re.compile(r"(?:std::)?make_(?:unique|shared)<(.*)>", re.DOTALL)
_C_LIBRARY = set(
    "assert complex ctype errno fenv float inttypes iso646 limits locale math setjmp "
    "signal stdalign stdarg stdatomic stdbool stddef stdint stdio stdlib stdnoreturn "
    "string tgmath threads time uchar wchar wctype".split()
)


# "#if" and "#elif" with their condition, which can go over several lines.
_CONDITION = re.compile(
    rb"^([ \t]*#[ \t]*(?:el)?if)\b((?:[^\n\\/]|\\\r?\n|\\.|/(?!\*)|/\*[^\n]*?\*/)*)", re.MULTILINE
)
_BRANCH = re.compile(rb"^[ \t]*#[ \t]*(?:ifdef|ifndef|if|elif|else|endif)\b[^\n]*", re.MULTILINE)
_MACRO = rb"\b[A-Z][A-Z0-9]*_[A-Z0-9_]*"
# EXPORT(int) run(...)
_TYPE_MACRO = re.compile(
    rb"^((?:[ \t]*(?:static|extern|inline)\b)*[ \t]*" + _MACRO + rb"\()"
    rb"([\w \t*:<>]+)(\))(?=[ \t]*\**\s*[A-Za-z_]\w*\s*\()",
    re.MULTILINE,
)
# EXPORT int run(...), and a macro alone on its line
_WORD_MACRO = re.compile(
    rb"(?<![\w#])" + _MACRO + rb"(?=[ \t]+[A-Za-z_~\[])|(?<=\()" + _MACRO + rb"(?=[ \t]*\*[ \t]*\w)"
    rb"|^[ \t]*" + _MACRO + rb"[ \t]*$",
    re.MULTILINE,
)
_DEFINITION = re.compile(rb"^[ \t]*#(?:[^\n\\]|\\\r?\n|\\.)*", re.MULTILINE)
_LONE_MACRO = re.compile(rb"^[ \t]*(" + _MACRO + rb")[ \t]*\r?$", re.MULTILINE)
_NAMESPACE_MACRO = re.compile(
    rb"^[ \t]*#[ \t]*define[ \t]+(\w+)[ \t\\\r\n]+"
    rb"((?:(?:inline[ \t]+)?namespace\b[^{}\n]*\{[ \t\\\r\n]*)+|(?:\}[ \t\\\r]*\n?[ \t]*)+)(?=\n|$)",
    re.MULTILINE,
)


def _blank(value: bytes) -> bytes:
    return re.sub(rb"[^\r\n]", b" ", value)


def _without_conditions(content: bytes) -> bytes:
    return _CONDITION.sub(
        lambda match: match[1] + b" 1" + _blank(match[2])[2:] if len(match[2]) > 1 else match[0],
        content,
    )


def _without_macros(content: bytes) -> bytes:
    """Replace macros around declarations by spaces, but not in directives."""
    result, position = [], 0
    for directive in [*_DEFINITION.finditer(content), None]:
        end = directive.start() if directive else len(content)
        part = _TYPE_MACRO.sub(
            lambda match: re.sub(_MACRO + rb"\($", lambda name: _blank(name[0]), match[1])
            + match[2]
            + b" ",
            content[position:end],
        )
        result.append(_WORD_MACRO.sub(lambda match: _blank(match[0]), part))
        if directive:
            result.append(directive[0])
            position = directive.end()
    return b"".join(result)


def _error_size(root: Node) -> int:
    size, stack = 0, [root]
    while stack:
        node = stack.pop()
        if node.type == "ERROR" or node.is_missing:
            size += max(node.end_byte - node.start_byte, 1)
        elif node.has_error:
            stack.extend(node.children)
    return size


def _readable_parts(root: Node, language: str) -> list[Node]:
    """Return code inside unreadable regions that means the same without its surroundings.

    A C function does. A C++ function does not, as it may be in a namespace or class.
    """
    wanted = {"preproc_function_def", "preproc_include"}
    if language == "c":
        wanted |= {"function_definition", "struct_specifier", "type_definition"}
    found, stack = [], [(root, False)]
    while stack:
        node, inside = stack.pop()
        if inside and node.type in wanted:
            found.append(node)
        elif inside or node.has_error:
            inside = inside or node.type == "ERROR"
            stack.extend((child, inside) for child in reversed(node.children))
    return found


def _parse(content: bytes, language: str) -> ParseResult:
    best = parse_source(content, language)
    if not best.has_error:
        return best
    size = _error_size(best.root_node)
    changed = content
    for change in (
        _without_conditions,
        _without_macros,
        lambda code: _BRANCH.sub(lambda match: _blank(match[0]), code),
    ):
        changed = change(changed)
        result = parse_source(changed, language, original=content)
        if (new_size := _error_size(result.root_node)) < size:
            best, size = result, new_size
        if not size:
            break
    return best


def _inner_declarator(node: Node) -> Node | None:
    return node.child_by_field_name("declarator") or next(children(node), None)


def _declared(node: Node | None) -> tuple[Node | None, Node | None]:
    """Return the name in a declarator, and its parameters if it declares a function."""
    function = None
    while node is not None:
        if node.type == "function_declarator":
            function = node
            node = node.child_by_field_name("declarator")
        elif node.type in _WRAPPERS:
            if node.type != "parenthesized_declarator":
                function = None
            node = _inner_declarator(node)
        else:
            break
    if function is None:
        return node, None
    return node, function.child_by_field_name("parameters")


class _CExtractor:
    def __init__(self, builder: Builder) -> None:
        self.builder = builder
        attributes = builder.module.attributes
        # Functions declared here: full name, fewest and most arguments, line.
        self.declared: list[tuple[str, int, int, int]] = []
        self.namespaces: list[str] = []
        self.names: dict[str, str] = {}
        attributes["declared_functions"] = self.declared
        attributes["using_namespaces"] = self.namespaces
        attributes["using_names"] = self.names

    # Declarations

    @staticmethod
    def template_names(node: Node) -> set[str]:
        """Return the type parameters of the templates around a node."""
        found = set()
        parent = node.parent
        while parent is not None:
            if parent.type == "template_declaration":
                for item in children(parent.child_by_field_name("parameters")):
                    found.update(text(name) for name in children(item, "type_identifier"))
            parent = parent.parent
        return found

    def type(self, node: Node | None) -> str | None:
        """Return the type that a member access on the value reaches."""
        if node is None or node.type in {"primitive_type", "placeholder_type_specifier"}:
            return None
        if node.type in _TYPES:
            return text(node.child_by_field_name("name")) or None
        value = re.sub(r"\s+", " ", text(node))
        if match := _SMART_POINTERS.fullmatch(value):
            value = match[1]
        return None if value in self.template_names(node) else value

    def value_type(self, value: Node | None) -> str | None:
        if value is None:
            return None
        if value.type == "new_expression":
            return text(value.child_by_field_name("type"))
        if value.type == "call_expression":
            function = value.child_by_field_name("function")
            if match := _MAKERS.fullmatch(text(function)):
                return match[1]
            if function is not None and function.type == "template_function":
                if text(function.child_by_field_name("name")) in _CASTS:
                    kind = next(children(function.child_by_field_name("arguments")), None)
                    return text(kind).rstrip("*& ") or None
            path = self.path(function)
            return "=" + ".".join(path) if path else None
        return None

    def parameters(self, node: Node | None) -> list[dict[str, object]]:
        found = []
        for item in children(node):
            if item.type in {"variadic_parameter", "variadic_parameter_declaration"}:
                found.append(parameter(None, None, text(item), variadic=True))
            elif item.type in {"parameter_declaration", "optional_parameter_declaration"}:
                name, _ = _declared(item.child_by_field_name("declarator"))
                if text(item) == "void":
                    continue
                found.append(
                    parameter(
                        text(name) if name is not None and name.type == "identifier" else None,
                        self.type(item.child_by_field_name("type")),
                        text(item),
                        optional=item.type == "optional_parameter_declaration",
                    )
                )
        if any(child.type == "..." for child in (node.children if node is not None else ())):
            found.append(parameter(None, None, "...", variadic=True))
        return found

    @staticmethod
    def split(node: Node) -> tuple[str | None, str]:
        """Return the type or namespace, and the name, of a declared "A::B::name"."""
        owner = []
        while node.type == "qualified_identifier":
            scope = text(node.child_by_field_name("scope"))
            if scope:
                owner.append(re.sub(r"\s+", "", remove_type_arguments(scope)))
            inner = node.child_by_field_name("name")
            if inner is None:
                break
            node = inner
        if node.type in {"template_function", "template_method"}:
            node = node.child_by_field_name("name") or node
        name = re.sub(r"\s+", " ", text(node))
        return ".".join(owner) or None, name

    def path(self, node: Node | None) -> list[str] | None:
        value = re.sub(r"\btemplate\s+", "", text(node))
        path = split_name(value)
        if path and value.startswith("::"):
            return ["global", *path]
        return path

    # Syntax tree

    def visit(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        kind = node.type
        if kind == "preproc_include":
            path = node.child_by_field_name("path")
            if path is not None and path.type in {"string_literal", "system_lib_string"}:
                self.builder.add_import(
                    node,
                    self.builder.root,
                    text(path).strip('<>"'),
                    is_system=path.type == "system_lib_string",
                )
            return []
        if kind == "preproc_function_def":
            parameters = node.child_by_field_name("parameters")
            found = [
                parameter(text(item), None, text(item)) for item in children(parameters, "identifier")
            ]
            if text(parameters).rstrip(") ").endswith("..."):
                found.append(parameter(None, None, "...", variadic=True))
            self.builder.declare(
                node,
                "function",
                text(node.child_by_field_name("name")),
                self.builder.root,
                kind="macro",
                parameters=found,
            )
            return []
        if kind in {"preproc_def", "friend_declaration"}:
            return list((item, scope) for item in children(node, "function_definition"))
        if kind == "namespace_definition":
            name = text(node.child_by_field_name("name"))
            body = node.child_by_field_name("body")
            inner = scope
            # Names in an inline or nameless namespace are used without its name.
            if name and not has_token(node, "inline"):
                inner = self.builder.namespace(scope, re.sub(r"\s*::\s*", ".", name))
            return [(body, inner)] if body is not None else []
        if kind == "namespace_alias_definition":
            target = list(children(node))[-1]
            self.names[text(node.child_by_field_name("name"))] = ".".join(self.path(target) or [])
            return []
        if kind == "using_declaration":
            path = self.path(next(children(node), None))
            if path and scope.draft.type != "class":
                if has_token(node, "namespace"):
                    self.namespaces.append(".".join(path))
                else:
                    self.names[path[-1]] = ".".join(path)
            return []
        if kind in _TYPES:
            return self.visit_type(node, scope)
        if kind == "alias_declaration":
            inner = self.builder.declare(
                node, "class", text(node.child_by_field_name("name")), scope, kind="type"
            )
            aliased = text(node.child_by_field_name("type"))
            self.builder.add_base(node, inner, aliased, "alias")
            return []
        if kind == "type_definition":
            return self.visit_typedef(node, scope)
        if kind == "function_definition":
            return self.visit_function(node, scope)
        if kind in {"declaration", "field_declaration"}:
            return self.visit_declaration(node, scope)
        if kind == "parameter_declaration":  # In a catch clause.
            name, _ = _declared(node.child_by_field_name("declarator"))
            self.builder.bind(scope, text(name), self.type(node.child_by_field_name("type")))
        elif kind == "for_range_loop":
            name, _ = _declared(node.child_by_field_name("declarator"))
            if name is not None and name.type == "identifier":
                self.builder.bind(scope, text(name), self.type(node.child_by_field_name("type")))
            else:
                for item in children(name, "identifier"):
                    self.builder.bind(scope, text(item))
        elif kind == "lambda_expression":
            inner = self.builder.anonymous(scope)
            declarator = node.child_by_field_name("declarator")
            if declarator is not None:
                for item in self.parameters(declarator.child_by_field_name("parameters")):
                    self.builder.bind(inner, str(item["name"] or ""), item["type"])
            return [(child, inner) for child in children(node) if child != declarator]
        elif kind == "call_expression":
            self.visit_call(node, scope)
        elif kind == "new_expression":
            arguments = node.child_by_field_name("arguments")
            self.constructor(node, scope, node.child_by_field_name("type"), arguments)
        elif kind in {"translation_unit", "declaration_list", "compound_statement"}:
            return self.visit_block(node, scope)
        return None

    def constructor(
        self, node: Node, scope: Scope, declared: Node | None, arguments: Node | None
    ) -> None:
        if declared is not None and declared.type not in {
            "primitive_type", "sized_type_specifier", "placeholder_type_specifier",
        }:
            count = sum(item.type != "comment" for item in children(arguments))
            self.builder.add_call(node, scope, text(declared), count, "constructor")

    def visit_call(self, node: Node, scope: Scope) -> None:
        function = node.child_by_field_name("function")
        arguments = node.child_by_field_name("arguments")
        if function is None or function.type == "primitive_type":
            return
        if function.type == "template_function" and (
            text(function.child_by_field_name("name")) in _CASTS
        ):
            return
        values = [item for item in children(arguments) if item.type != "comment"]
        is_countable = not any(item.type == "parameter_pack_expansion" for item in values)
        path = self.path(function)
        self.builder.add_call(
            node,
            scope,
            re.sub(r"\s+", "", text(function)) if path else "",
            len(values) if is_countable else None,
            path=path,
        )

    def visit_block(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        """Visit statements, where 'TEST_CASE("x") {...}' looks like two of them."""
        result: list[tuple[Node, Scope]] = []
        test: Scope | None = None
        for child in children(node):
            if test is not None and child.type == "compound_statement":
                result.append((child, test))
                test = None
                continue
            test = None
            call = next(children(child, "call_expression"), None)
            if child.type == "expression_statement" and call is not None:
                name = text(call.child_by_field_name("function"))
                values = list(children(call.child_by_field_name("arguments")))
                following = child.next_named_sibling
                if (
                    name in _BLOCK_TESTS
                    and values
                    and following is not None
                    and following.type == "compound_statement"
                ):
                    title = next((item for item in values if item.type == "string_literal"), None)
                    test = self.test(following, text(title).strip('"') or name, scope, "catch2")
                    continue
            result.append((child, scope))
        return result

    def test(
        self, node: Node, name: str, scope: Scope, framework: str, owner: str | None = None
    ) -> Scope:
        return self.builder.declare(
            node,
            "method" if owner else "function",
            name,
            scope,
            kind="test",
            owner=owner,
            is_test=True,
            test_framework=framework,
        )

    def visit_type(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        body = node.child_by_field_name("body")
        name = node.child_by_field_name("name")
        if body is None:
            return []  # Only mentions the type.
        if name is None:
            return []
        return self.declare_type(node, name, scope)

    def declare_type(
        self, node: Node, name: Node, scope: Scope
    ) -> Iterable[tuple[Node, Scope]]:
        written = text(name)
        lookup = None
        if name.type == "template_type":
            # A specialization, which is not what the plain name means.
            written = text(name.child_by_field_name("name"))
            lookup = f"{written}<{node.start_point[0]}>"
        elif name.type == "qualified_identifier":
            owner, written = self.split(name)
            if owner:
                scope = self.builder.namespace(scope, owner)
        inner = self.builder.declare(
            node, "class", written, scope, kind=_TYPES[node.type], lookup_name=lookup
        )
        for clause in children(node, "base_class_clause"):
            for item in children(clause):
                if item.type not in {"access_specifier", "attribute_declaration"}:
                    self.builder.add_base(item, inner, text(item))
        if node.type == "enum_specifier":
            return []
        return [(child, inner) for child in children(node.child_by_field_name("body"))]

    def visit_typedef(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        declared = node.child_by_field_name("type")
        following: list[tuple[Node, Scope]] = []
        base = self.type(declared)
        names = []
        for declarator in node.children_by_field_name("declarator"):
            name, parameters = _declared(declarator)
            names.append((name, "(" in text(declarator) or parameters is not None))
        if declared is not None and declared.child_by_field_name("body") is not None:
            own_name = declared.child_by_field_name("name")
            if own_name is None and names and names[0][0] is not None:
                own_name, names = names[0][0], names[1:]
            if own_name is not None:
                following.extend(self.declare_type(declared, own_name, scope))
                base = text(own_name)
        for name, is_function in names:
            if name is None or text(name) == base:
                continue
            inner = self.builder.declare(node, "class", text(name), scope, kind="type")
            if base and not is_function:
                self.builder.add_base(node, inner, base, "alias")
        return following

    def visit_declaration(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        declared = node.child_by_field_name("type")
        result: list[tuple[Node, Scope]] = []
        if declared is not None and declared.type in _TYPES:
            result.append((declared, scope))
        is_member = scope.draft.type == "class"
        in_function = scope.draft.type in {"function", "method"}
        for item in node.children_by_field_name("declarator"):
            name, parameters = _declared(item)
            if name is None:
                continue
            value = item.child_by_field_name("value") if item.type == "init_declarator" else None
            if parameters is not None and not in_function:
                self.declare_function(node, name, parameters, scope, is_member)
                continue
            # Inside a function, "Cart cart(size)" is read as a function, but is a variable.
            given = self.type(declared)
            if name.type == "structured_binding_declarator":
                for part in children(name, "identifier"):
                    self.builder.bind(scope, text(part))
                name = None
            elif declared is None or declared.type == "placeholder_type_specifier":
                given = self.value_type(value)
            if name is not None and name.type in {"identifier", "field_identifier"}:
                self.builder.bind(scope, text(name), given)
            if value is not None:
                is_cpp = self.builder.result.language == "cpp"
                if value.type in {"argument_list", "initializer_list"} and in_function and is_cpp:
                    if item.child_by_field_name("declarator") == name:
                        self.constructor(item, scope, declared, value)
                result.append((value, scope))
        for value in node.children_by_field_name("default_value"):
            result.append((value, scope))
        return result

    def declare_function(
        self, node: Node, name: Node, parameters: Node, scope: Scope, is_member: bool
    ) -> None:
        """Report a function that is only declared here."""
        owner, plain = self.split(name)
        items = self.parameters(parameters)
        if is_member:
            is_constructor = plain == scope.draft.name
            self.builder.declare(
                node,
                "method",
                plain,
                scope,
                kind="declaration",
                parameters=items,
                returns=self.type(node.child_by_field_name("type")),
                lookup_name=f"{plain}()" if is_constructor else None,
            )
            return
        path = scope.join(f"{owner}.{plain}" if owner else plain)
        required = sum(not item["is_optional"] for item in items)
        is_variadic = any(item["kind"] == "var_positional" for item in items)
        most = 255 if is_variadic else len(items)
        self.declared.append((path, required, most, node.start_point[0]))

    def visit_function(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        name, parameters = _declared(node.child_by_field_name("declarator"))
        body = node.child_by_field_name("body")
        if name is None or parameters is None:
            if name is not None and name.type == "operator_cast":
                parameters = None
            else:
                return [(body, scope)] if body is not None else []
        values = [text(item) for item in children(parameters)]
        macro = text(name)
        if node.child_by_field_name("type") is None and body is not None:
            if macro in _GOOGLE_TESTS and len(values) == 2:
                if macro == "TEST":
                    scope = self.builder.namespace(scope, values[0], True)
                    return [(body, self.test(node, values[1], scope, "googletest"))]
                return [(body, self.test(node, values[1], scope, "googletest", values[0]))]
            if macro in _BOOST_TESTS and values:
                return [(body, self.test(node, values[0], scope, "boost-test"))]
        owner, plain = self.split(name)
        items = self.parameters(parameters)
        is_member = scope.draft.type == "class"
        around = scope.draft.name if is_member else (owner or "").rpartition(".")[2]
        is_constructor = bool(around) and plain == around
        kind = "function"
        if is_member or owner:
            kind = "constructor" if is_constructor else "method"
        inner = self.builder.declare(
            node,
            "method" if is_member or owner else "function",
            plain,
            scope,
            kind=kind,
            owner=owner,
            parameters=items,
            returns=self.type(node.child_by_field_name("type")),
            lookup_name=f"{plain}()" if is_constructor else None,
            is_static=any(
                text(item) == "static" for item in children(node, "storage_class_specifier")
            ),
        )
        return [
            (child, inner)
            for child in children(node)
            if child == body or child.type == "field_initializer_list"
        ]


class _CLinker(Linker):
    implicit_this = True
    calls_create_objects = True
    checks_arguments = True
    ecosystem = "c"

    def __init__(self, results: Mapping[str, ExtractionResult], project: Project) -> None:
        super().__init__(self.with_macro_namespaces(results), project)
        self.by_ending: dict[str, list[str]] = defaultdict(list)
        for path in self.files:
            self.by_ending[posixpath.basename(path)].append(path)
        self.includes: dict[str, set[str]] = defaultdict(set)
        self._reached: dict[str, frozenset[str]] = {}
        self._resolving: set[tuple[str, str]] = set()
        # Full name -> files that declare the function.
        self.declared_in: dict[str, set[str]] = defaultdict(set)
        # (full name, number of parameters) -> fewest arguments, because only the
        # declaration of a function has its default values.
        self.fewest: dict[tuple[str, int], int] = {}
        for file in self.files.values():
            for name, fewest, most, _ in file.module.attributes["declared_functions"]:
                self.declared_in[name].add(file.path)
                self._add_fewest(name, most, fewest)
            for entity in file.result.entities:
                if entity.attributes.get("kind") == "declaration":
                    items = entity.attributes["parameters"]
                    required = sum(not item["is_optional"] for item in items)
                    self._add_fewest(full_name(entity), len(items), required)

    @staticmethod
    def with_macro_namespaces(
        results: Mapping[str, ExtractionResult],
    ) -> Mapping[str, ExtractionResult]:
        """Complete the names of code between macros such as LIB_BEGIN_NAMESPACE."""
        # Macro -> the namespace it opens, and how many braces it opens or closes.
        macros: dict[str, tuple[str, int]] = {}
        for result in results.values():
            macros |= result.entities[0].attributes["namespace_macros"]
        if not any(namespace for namespace, _ in macros.values()):
            return results
        updated = {}
        for path, result in results.items():
            changes: list[tuple[int, str]] = []
            opened = 0
            for line, name in result.entities[0].attributes["lone_macros"]:
                namespace, braces = macros.get(name, ("", 0))
                if braces > 0 or (braces and braces == -opened):
                    changes.append((line, namespace))
                    opened = max(braces, 0)

            def complete(name: str, line: int, changes=changes) -> str:
                around = ""
                for start, namespace in changes:
                    if start < line:
                        around = namespace
                return f"{around}.{name}" if around else name

            if changes:
                module, *entities = result.entities
                attributes = {
                    **module.attributes,
                    "declared_functions": [
                        (complete(name, line), fewest, most, line)
                        for name, fewest, most, line in module.attributes["declared_functions"]
                    ],
                }
                entities = [
                    replace(
                        item,
                        attributes={
                            **item.attributes,
                            "full_name": complete(full_name(item), item.start_line),
                        },
                    )
                    for item in entities
                ]
                result = replace(
                    result, entities=(replace(module, attributes=attributes), *entities)
                )
            updated[path] = result
        return updated

    def canonical(self, entity: CodeEntity) -> str:
        """Return the full name, also for methods written outside the namespace."""
        if owner := self.owners.get(entity.id):
            return f"{full_name(owner[0])}.{full_name(entity).rpartition('.')[2]}"
        return full_name(entity)

    def _add_fewest(self, name: str, most: int, fewest: int) -> None:
        self.fewest[name, most] = min(fewest, self.fewest.get((name, most), fewest))

    # Includes

    def link_import(self, file: SourceFile, item: Relationship) -> ImportLink:
        name = posixpath.normpath(str(item.attributes["imported_module"]))
        is_system = bool(item.attributes["is_system"])
        found: list[str] = []
        if not is_system:
            path = posixpath.normpath(posixpath.join(posixpath.dirname(file.path), name))
            found = [path] if path in self.files else []
        if not found:
            ending = re.sub(r"^(\.\./)+", "", name)
            found = [
                path
                for path in self.by_ending[posixpath.basename(name)]
                if path == ending or path.endswith(f"/{ending}")
            ]
            if is_system and "/" not in name:
                # <string.h> is the system's, unless it is in a folder for includes.
                found = [
                    path
                    for path in found
                    if posixpath.basename(posixpath.dirname(path)) in {"include", "inc"}
                ]
        if len(found) > 1:
            shared = [len(posixpath.commonpath([file.path, path])) for path in found]
            found = [
                path for path, size in zip(found, shared, strict=True) if size == max(shared)
            ]
        if len(found) == 1:
            if found[0] == file.path:
                return ImportLink()
            self.includes[file.path].add(found[0])
            return ImportLink(targets=(self.files[found[0]].module,))
        return ImportLink(ambiguous=True) if found else ImportLink(external=name)

    def reached(self, path: str) -> frozenset[str]:
        """Return the file and everything it includes, directly or not."""
        if path not in self._reached:
            seen, queue = {path}, [path]
            while queue:
                for other in self.includes[queue.pop()] - seen:
                    seen.add(other)
                    queue.append(other)
            self._reached[path] = frozenset(seen)
        return self._reached[path]

    def after_imports(self) -> None:
        """Connect methods written outside their class, as in "void Cart::add() {}"."""
        for file in self.files.values():
            for entity in file.result.entities:
                owner = entity.attributes.get("owner")
                if not owner:
                    continue
                module = file.module
                found = self.resolve_name(file, module, str(owner).split(".")) or ()
                namespace = self.namespace_of(entity)
                while not found and namespace:
                    found = self.in_package(namespace, str(owner)) or ()
                    namespace = namespace.rpartition(".")[0]
                classes = tuple(
                    item
                    for item in self.choose(file, found)
                    if isinstance(item, CodeEntity) and item.type == "class"
                )
                if len(classes) == 1:
                    self.owners[entity.id] = classes
                    last = full_name(entity).rpartition(".")[2]
                    path = f"{full_name(classes[0])}.{last}"
                    if path != full_name(entity):
                        self.by_full_name[path].append(entity)

    # Names

    def can_see(self, file: SourceFile, target: CodeEntity) -> bool:
        """Say whether the file knows the target from itself or its includes."""
        reached = self.reached(file.path)
        path = self.file_of[target.id].path
        if path in reached:
            return True
        return (
            target.type != "class"
            and not target.attributes.get("is_static")
            and target.attributes.get("kind") != "macro"
            and not self.declared_in[full_name(target)].isdisjoint(reached)
        )

    def choose(self, file: SourceFile, found: tuple[Symbol, ...]) -> tuple[Symbol, ...]:
        """Drop types that the file does not include. Methods come from their type."""
        return tuple(
            item
            for item in found
            if not isinstance(item, CodeEntity)
            or item.type != "class"
            or self.can_see(file, item)
        )

    def member(
        self,
        classes: Iterable[Symbol],
        name: str,
        *,
        inherited_only: bool = False,
        seen: frozenset[str] = frozenset(),
    ) -> Found:
        classes = [item for item in classes if isinstance(item, CodeEntity)]
        if not inherited_only and classes:
            # Other programs in the repository can have a class with the same name.
            homes = {self.file_of[item.id].path for item in classes}
            own = tuple(
                child
                for full in dict.fromkeys(full_name(item) for item in classes)
                for child in self.by_full_name.get(f"{full}.{name}", ())
                if not homes.isdisjoint(self.reached(self.file_of[child.id].path))
            )
            if own:
                return own
            inherited_only = True
        return super().member(classes, name, inherited_only=inherited_only, seen=seen)

    def visible(self, file: SourceFile, entity: CodeEntity, name: str) -> Found:
        prefix = full_name(entity)
        while True:
            if found := self.usable(file, prefix, name):
                return found
            if not prefix:
                break
            prefix = prefix.rpartition(".")[0]
        if name == "global":
            return (Package(""),)
        key = (file.path, name)
        if key in self._resolving:
            return None
        self._resolving.add(key)
        try:
            found_here: list[Symbol] = []
            for path in sorted(self.reached(file.path)):
                attributes = self.files[path].module.attributes
                if target := attributes["using_names"].get(name):
                    symbols = self.resolve_name(file, entity, target.split("."))
                    if symbols is not None and not symbols:
                        return HIDDEN
                    found_here.extend(symbols or ())
                for namespace in attributes["using_namespaces"]:
                    found_here.extend(
                        self.usable(file, namespace.removeprefix("global."), name) or ()
                    )
            return tuple(
                {getattr(item, "id", item): item for item in found_here}.values()
            ) or None
        finally:
            self._resolving.discard(key)

    def usable(self, file: SourceFile, package: str, name: str) -> Found:
        """Look up a name in a namespace, without what the file cannot see."""
        is_class = any(
            item.type == "class" for item in self.by_full_name.get(package, ()) if package
        )
        return tuple(
            item
            for item in self.in_package(package, name) or ()
            if isinstance(item, Package)
            or (self.can_see(file, item) and not (is_class and item.type == "method"))
        )

    def matches(self, candidate: Symbol, attributes: Mapping[str, object]) -> bool:
        count = attributes.get("argument_count")
        if (
            isinstance(count, int)
            and isinstance(candidate, CodeEntity)
            and candidate.type != "class"
        ):
            total = len(candidate.attributes["parameters"])
            fewest = self.fewest.get((self.canonical(candidate), total))
            if fewest is not None and fewest <= count <= total:
                return True
        return super().matches(candidate, attributes)

    def narrow(self, file: SourceFile, candidates: list[CodeEntity]) -> list[CodeEntity]:
        """Choose the function that the linker of the C compiler would take."""
        functions = [item for item in candidates if item.type != "class"]
        if file.language == "c" or functions:
            candidates = functions  # In C, a struct and a function can share a name.
        candidates = [
            item for item in candidates if item.type == "method" or self.can_see(file, item)
        ]
        # A definition stands for its declaration.
        defined = {
            (item.name, len(item.attributes["parameters"]))
            for item in candidates
            if item.type != "class" and item.attributes["kind"] != "declaration"
        }
        candidates = [
            item
            for item in candidates
            if item.type == "class"
            or item.attributes["kind"] != "declaration"
            or (item.name, len(item.attributes["parameters"])) not in defined
        ]
        if len(candidates) > 1 and all(item.type == "function" for item in candidates):
            reached = self.reached(file.path)
            home = [item for item in candidates if self.file_of[item.id].path == file.path]
            included = [item for item in candidates if self.file_of[item.id].path in reached]
            # The file with the function normally includes its declaration.
            headers = self.declared_in[full_name(candidates[0])] & reached
            connected = [
                item
                for item in candidates
                if headers & self.reached(self.file_of[item.id].path)
            ]
            candidates = home or included or connected or candidates
        return candidates

    def is_standard_library(self, module: str) -> bool | None:
        stem, extension = posixpath.splitext(module)
        if not extension:
            return "/" not in module or None
        return True if extension == ".h" and stem in _C_LIBRARY else None


class CAdapter:
    languages = frozenset({"c", "cpp"})

    def extractor_name(self, language: str) -> str:
        return f"tree-sitter-{language}"

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        result = _parse(content, language)
        builder = Builder(result, file_path, source=content)
        # Macros that open or close a namespace, and the lines with only a macro.
        builder.module.attributes["namespace_macros"] = {
            match[1].decode(): (
                ".".join(
                    name.decode()
                    for inline, name in re.findall(rb"(inline\s+)?namespace\s+(\w+)", match[2])
                    if not inline
                ),
                match[2].count(b"{") - match[2].count(b"}"),
            )
            for match in _NAMESPACE_MACRO.finditer(content)
        }
        builder.module.attributes["lone_macros"] = [
            (content.count(b"\n", 0, match.start(1)), match[1].decode())
            for match in _LONE_MACRO.finditer(content)
        ]
        is_test_code = bool(
            re.search(r"(^|/)(tests?|unittests?)/|[_-](test|unittest)\.\w+$", file_path)
        )
        builder.module.attributes["is_test_code"] = is_test_code
        root = builder.root
        scope = Scope(root.draft, root.qualified_name, root.full_name, is_test_code)
        extractor = _CExtractor(builder)
        walk(result.root_node, scope, extractor.visit)
        for node in _readable_parts(result.root_node, language):
            walk(node, scope, extractor.visit)
        return builder.finish()

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        return _CLinker(results, project).link()
