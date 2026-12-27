"""Ruby. Classes and modules are global, and any file can add to them."""

from __future__ import annotations

import posixpath
import re
from collections import defaultdict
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
from extraction.languages.linking import (
    Found,
    ImportLink,
    Linker,
    Package,
    SourceFile,
    full_name,
)
from ingestion.parser import parse_source

_REQUIRES = {"require", "require_relative", "load", "autoload"}
_TEST_GROUPS = {"describe", "context", "feature", "RSpec.describe"}
_TEST_CALLS = {"it", "specify", "example", "scenario", "test", "should"}
_NOT_CALLS = {
    "attr_reader", "attr_writer", "attr_accessor", "private", "public", "protected",
    "module_function", "private_constant", "private_class_method", "alias_method",
    "raise", "puts", "print", "p", "lambda", "proc", "loop", "block_given?",
}
_TYPE_MAKERS = {"Struct.new", "Class.new", "Module.new", "Data.define"}


def _string(node: Node | None) -> str | None:
    """Return the value of a string without interpolation."""
    if node is None or node.type != "string" or next(children(node, "interpolation"), None):
        return None
    return "".join(text(item) for item in children(node, "string_content"))


def _constant(node: Node | None) -> str:
    value = re.sub(r"\s+", "", text(node))
    return re.sub(r"^::", "global.", value).replace("::", ".")


class _RubyExtractor:
    def __init__(self, builder: Builder) -> None:
        self.builder = builder

    @staticmethod
    def owner(scope: Scope) -> Scope | None:
        return scope if scope.draft.type == "class" else None

    @staticmethod
    def parameters(node: Node | None) -> list[dict[str, object]]:
        found = []
        for item in children(node):
            name = item if item.type == "identifier" else item.child_by_field_name("name")
            found.append(
                parameter(
                    text(name),
                    None,
                    text(item),
                    optional=item.child_by_field_name("value") is not None
                    or item.type == "block_parameter",
                    variadic="splat" in item.type,
                )
            )
        return found

    def path(self, node: Node | None) -> list[str] | None:
        """Return the parts of a receiver such as ``self.class`` or ``A::B``."""
        if node is None:
            return None
        if node.type == "self":
            return ["this"]
        if node.type in {"constant", "scope_resolution"}:
            path = _constant(node).split(".")
            return path if all(re.fullmatch(r"\w+", part) for part in path) else None
        if node.type == "identifier":
            return [text(node)]
        if node.type in {"instance_variable", "class_variable"}:
            return ["this", text(node).replace("@@", "@")]
        if node.type == "call" and text(node) == "self.class":
            return ["Self"]
        return None

    def value_type(self, value: Node | None) -> str | None:
        if value is None:
            return None
        if value.type == "binary" and text(value.child_by_field_name("operator")) == "||":
            return None
        if value.type != "call" or text(value.child_by_field_name("method")) != "new":
            return None
        path = self.path(value.child_by_field_name("receiver"))
        return ".".join(path) if path and (path[-1][:1].isupper()) else None

    def visit(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        kind = node.type
        if kind in {"class", "module"}:
            return self.visit_type(node, scope)
        if kind in {"method", "singleton_method"}:
            return self.visit_method(node, scope)
        if kind == "singleton_class":
            return [(child, scope) for child in children(node.child_by_field_name("body"))]
        if kind == "assignment":
            return self.visit_assignment(node, scope)
        if kind == "operator_assignment":
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            self.bind(scope, left, self.value_type(right))
        elif kind == "for":
            for name in re.findall(r"\w+", text(node.child_by_field_name("pattern"))):
                self.builder.bind(scope, name)
        elif kind == "exception_variable":
            self.builder.bind(scope, text(next(children(node), None)))
        elif kind in {"block", "do_block", "lambda"}:
            inner = self.builder.anonymous(scope)
            parameters = node.child_by_field_name("parameters")
            for name in re.findall(r"[a-z_]\w*", text(parameters)):
                self.builder.bind(inner, name)
            return [(child, inner) for child in children(node) if child != parameters]
        elif kind == "call":
            return self.visit_call(node, scope)
        elif kind == "super":
            self.super_call(node, scope, None)
        elif kind == "identifier":
            # This may be a variable, so it only counts if the file has such a method.
            self.builder.add_call(node, scope, text(node), 0, only_if_declared=True)
        elif kind in {"alias", "undef", "hash_key_symbol"}:
            return []
        return None

    def super_call(self, node: Node, scope: Scope, count: int | None) -> None:
        if scope.draft.type == "method":
            self.builder.add_call(
                node, scope, "super", count, path=["super", scope.draft.name]
            )

    def bind(self, scope: Scope, left: Node | None, declared: str | None = None) -> None:
        if left is None:
            return
        if left.type == "identifier":
            self.builder.bind(scope, text(left), declared)
        elif left.type in {"instance_variable", "class_variable"}:
            owner = scope.draft
            while owner is not None and owner.type != "class":
                owner = owner.parent
            if owner is not None:
                owner.bind(text(left).replace("@@", "@"), type_name(declared))
        elif left.type == "left_assignment_list":
            for item in children(left):
                self.bind(scope, item)

    def visit_assignment(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
        if left is not None and left.type == "constant" and right is not None:
            maker = f"{text(right.child_by_field_name('receiver'))}.{text(right.child_by_field_name('method'))}"
            if right.type == "call" and maker in _TYPE_MAKERS:
                kind = maker.split(".")[0].lower()
                inner = self.builder.declare(node, "class", text(left), scope, kind=kind)
                arguments = right.child_by_field_name("arguments")
                if maker == "Class.new":
                    for item in children(arguments, "constant", "scope_resolution"):
                        self.builder.add_base(item, inner, _constant(item))
                block = right.child_by_field_name("block")
                return [(child, inner) for child in children(block)]
        self.bind(scope, left, self.value_type(right))
        parts = [right] if right is not None else []
        if left is not None and left.type in {"call", "element_reference"}:
            parts.insert(0, left)
        return [(part, scope) for part in parts]

    def visit_type(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        *outer, name = _constant(node.child_by_field_name("name")).removeprefix("global.").split(".")
        for part in outer:
            scope = self.builder.namespace(scope, part)
        inner = self.builder.declare(node, "class", name, scope, kind=node.type)
        superclass = next(children(node.child_by_field_name("superclass")), None)
        if superclass is not None:
            if self.path(superclass) is not None:
                self.builder.add_base(superclass, inner, _constant(superclass))
            else:  # class Point < Struct.new(:x)
                self.builder.add_base(superclass, inner, "Object", "computed")
        body = node.child_by_field_name("body")
        return [(child, inner) for child in children(body)]

    def visit_method(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]]:
        name = text(node.child_by_field_name("name"))
        is_static = node.type == "singleton_method" or self.in_singleton_class(node)
        is_method = scope.draft.type == "class"
        bases = scope.draft.attributes.get("base_names", ())
        is_test = (
            is_method
            and name.startswith("test_")
            and (
                scope.draft.name.endswith("Test")
                or any(re.search(r"(Test|TestCase)$", str(base)) for base in bases)
            )
        )
        parameters = self.parameters(node.child_by_field_name("parameters"))
        inner = self.builder.declare(
            node,
            "method" if is_method else "function",
            name,
            scope,
            kind="constructor" if name == "initialize" else "method" if is_method else "function",
            parameters=parameters,
            is_test=is_test,
            is_static=is_static,
            **({"test_framework": "minitest"} if is_test else {}),
        )
        parts = [
            item.child_by_field_name("value")
            for item in children(node.child_by_field_name("parameters"))
        ]
        parts.append(node.child_by_field_name("body"))
        return [(part, inner) for part in parts if part is not None]

    @staticmethod
    def in_singleton_class(node: Node) -> bool:
        parent = node.parent
        while parent is not None and parent.type not in {"class", "module"}:
            if parent.type == "singleton_class":
                return True
            parent = parent.parent
        return False

    def visit_call(self, node: Node, scope: Scope) -> Iterable[tuple[Node, Scope]] | None:
        receiver = node.child_by_field_name("receiver")
        method = text(node.child_by_field_name("method"))
        arguments = node.child_by_field_name("arguments")
        block = node.child_by_field_name("block")
        values = [item for item in children(arguments) if item.type != "block_argument"]
        following = [
            (item, scope) for item in (receiver, arguments, block) if item is not None
        ]
        full = f"{text(receiver)}.{method}" if receiver is not None else method
        if receiver is None and method in _REQUIRES and values:
            self.visit_require(node, method, values[-1], scope)
            return []
        if receiver is None and method in {"include", "prepend", "extend"}:
            if (owner := self.owner(scope)) is not None:
                for item in values:
                    if self.path(item) is not None and item.type != "self":
                        self.builder.add_base(item, owner, _constant(item), "mixin")
                return []
        if full in _TEST_GROUPS and block is not None:
            title = _string(values[0]) if values else None
            name = title or text(values[0] if values else None) or method
            inner = self.builder.namespace(scope, name.replace(".", "·"), True)
            return [(child, inner) for child in children(block)]
        if receiver is None and method in _TEST_CALLS and block is not None:
            title = _string(values[0]) if values else method
            if title is not None:
                inner = self.builder.declare(
                    node,
                    "method" if scope.draft.type == "class" else "function",
                    title,
                    scope,
                    kind="test",
                    is_test=True,
                    is_static=False,
                    test_framework="minitest" if method in {"test", "should"} else "rspec",
                )
                return [(child, inner) for child in children(block)]
        count = None
        if not any("splat" in item.type or item.type == "pair" for item in values):
            count = len(values)
        if text(node) == "self.class":
            return []
        if method == "super":
            self.super_call(node, scope, count)
        elif receiver is None:
            if method not in _NOT_CALLS:
                self.builder.add_call(node, scope, method, count)
        else:
            path = self.path(receiver)
            is_type = path is not None and (path[-1][:1].isupper())
            if method == "new" and is_type:
                self.builder.add_call(
                    node, scope, text(receiver), count, "constructor", path=path
                )
            else:
                self.builder.add_call(
                    node,
                    scope,
                    f"{text(receiver)}.{method}" if path else "",
                    count,
                    path=[*path, method] if path else None,
                )
        if receiver is not None and receiver.type == "identifier":
            following = following[1:]
            self.builder.add_call(receiver, scope, text(receiver), 0, only_if_declared=True)
        return following

    def visit_require(self, node: Node, method: str, value: Node, scope: Scope) -> None:
        name = _string(value)
        style = method
        if name is None:
            # File.expand_path('../x', __FILE__) and similar.
            found = re.findall(r"""['"]([^'"#]+)['"]""", text(value))
            if len(found) != 1 or not re.search(r"__dir__|__FILE__", text(value)):
                return
            name, style = found[0].lstrip("/"), "require_relative"
            if "__FILE__" in text(value) and "dirname" not in text(value):
                name = re.sub(r"^\.\./?", "", name)
        self.builder.add_import(node, scope, name, style=style)


class _RubyLinker(Linker):
    implicit_this = True
    checks_arguments = False
    separates_tests = True
    ecosystem = "ruby"

    def __init__(self, results: Mapping[str, ExtractionResult], project: Project) -> None:
        super().__init__(results, project)
        self.required: dict[str, set[str]] = defaultdict(set)
        # "a/b" -> files such as "gem/lib/a/b.rb".
        self.loadable: dict[str, list[str]] = defaultdict(list)
        for path in self.files:
            parts = path.split("/")
            for index, part in enumerate(parts[:-1]):
                if part in {"lib", "test", "spec"}:
                    self.loadable["/".join(parts[index + 1 :]).removesuffix(".rb")].append(path)

    def parts_of(self, entity: CodeEntity) -> tuple[CodeEntity, ...]:
        """A class can be opened again in any file."""
        is_test = self.file_of[entity.id].module.attributes.get("is_test_code")
        return tuple(
            item
            for item in self.by_full_name[full_name(entity)]
            if item.type == "class"
            and (is_test or not self.file_of[item.id].module.attributes.get("is_test_code"))
        )

    def link_import(self, file: SourceFile, item: Relationship) -> ImportLink:
        name = str(item.attributes["imported_module"])
        if item.attributes["style"] in {"require_relative", "load"}:
            path = posixpath.normpath(posixpath.join(posixpath.dirname(file.path), name))
            found = [path] if path in self.files else [f"{path}.rb"]
            found = [path for path in found if path in self.files]
        else:
            found = self.loadable.get(name.removesuffix(".rb"), [])
            if len(found) > 1:
                # Several gems in one repository: take the one of this file.
                gem = re.split(r"(?:^|/)(?:lib|test|spec)/", file.path)[0]
                found = [path for path in found if path.startswith(f"{gem}/")] or found
        if len(found) == 1:
            self.required[file.path].add(found[0])
            return ImportLink(targets=(self.files[found[0]].module,))
        if found:
            return ImportLink(ambiguous=True)
        if item.attributes["style"] == "require_relative":
            return ImportLink()
        return ImportLink(external=name.split("/")[0])

    def visible(self, file: SourceFile, entity: CodeEntity, name: str) -> Found:
        if name == "global":
            return (Package(""),)
        if name[:1].isupper():
            prefix = full_name(entity)
            while True:
                found = tuple(
                    item
                    for item in self.in_package(prefix, name) or ()
                    if isinstance(item, Package) or item.type == "class"
                )
                if found or not prefix:
                    return found or None
                prefix = prefix.rpartition(".")[0]
        # Functions outside classes can be used wherever their file is loaded.
        reached, queue = {file.path}, [file.path]
        while queue:
            for path in self.required[queue.pop()] - reached:
                reached.add(path)
                queue.append(path)
        return tuple(
            item
            for item in self.by_full_name.get(name, ())
            if item.type == "function" and self.file_of[item.id].path in reached
        ) or None

    def call_candidates(
        self,
        file: SourceFile,
        entity: CodeEntity,
        target_path: str,
        is_local: bool,
        local_type: str | None,
        category: str,
    ) -> Found:
        found = super().call_candidates(
            file, entity, target_path, is_local, local_type, category
        )
        if category == "constructor":
            # A type can have its own "new".
            made = [
                item
                for item in self.member(found or (), "new") or ()
                if isinstance(item, CodeEntity) and item.attributes.get("is_static")
            ]
            return tuple(made) or found
        if not found:
            return found
        # "Cart.make" and "cart.make" are different methods.
        path = target_path.split(".")
        method: CodeEntity | None = entity
        while method is not None and method.type not in {"method", "class"}:
            parent = method.attributes.get("parent_entity_id")
            method = self.entities.get(str(parent)) if parent else None
        on_type = method is not None and (
            method.type == "class" or bool(method.attributes.get("is_static"))
        )
        if len(path) > 1 and path[-2] not in {"this", "super"}:
            on_type = path[-2][:1].isupper()
        same = tuple(
            item
            for item in found
            if not isinstance(item, CodeEntity)
            or item.type != "method"
            or bool(item.attributes.get("is_static")) == on_type
        )
        return same or (found if len(found) == 1 else same)


class RubyAdapter:
    languages = frozenset({"ruby"})

    def extractor_name(self, language: str) -> str:
        return "tree-sitter-ruby"

    def extract(self, content: bytes, file_path: str, language: str) -> ExtractionResult:
        result = parse_source(content, language)
        builder = Builder(result, file_path)
        is_test_code = bool(re.search(r"(^|/)(test|spec|features)/|_(test|spec)\.rb$", file_path))
        builder.module.attributes["is_test_code"] = is_test_code
        root = builder.root
        walk(
            result.root_node,
            Scope(root.draft, root.qualified_name, root.full_name, is_test_code),
            _RubyExtractor(builder).visit,
        )
        return builder.finish()

    def link(
        self, results: Mapping[str, ExtractionResult], project: Project
    ) -> dict[str, ExtractionResult]:
        return _RubyLinker(results, project).link()
