"""Collects the entities and relationships of one file, for all languages but Python.

Adapters walk the syntax tree and report what they see. The builder keeps track of
scopes, and at the end turns the reports into an ``ExtractionResult``. Nothing is
linked to other files here; ``linking.py`` does that from the attributes.

Attributes that the linker uses:
  full_name     the name code uses to refer to the entity, such as ``com.x.Cart.add``.
                Parts are always joined with "." whatever the language writes
  owner         for a method written outside its type, the name of the type
  field_types   declared types of a class's fields
  target_path   the called name, split at its separators and joined with "."
                It is absent if the call is on the result of an expression
  is_local      the call goes through a parameter or local variable
  local_type    the declared type of that variable, if there is one. "=make" stands
                for the type that ``make()`` returns
  returns       the declared result type of a function
  block_receivers  what an unqualified name in the call may belong to first, innermost
                first, because the call is in a block such as Kotlin's "x.apply { f() }".
                Each has the ``target_path``, ``is_local`` and ``local_type`` of the value,
                or the ``callee`` that got the block and decides what the receiver is
  extends_type  for a function that is called like a method of a type, that type.
                If the type is a parameter, that parameter has ``is_receiver``
A name that starts with "global." is complete, such as ``\\A\\B`` in PHP.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import PurePosixPath

from tree_sitter import Node

from extraction.ast_extractor import (
    CodeEntity,
    EntityType,
    ExtractionResult,
    ParseStatus,
    Relationship,
    RelationshipType,
    ResolutionStatus,
    _location,
    _make_entity,
    _normalize_file_path,
    _stable_id,
)
from ingestion.parser import ParseResult

_IDENTIFIER = re.compile(r"[@$#]?[^\W\d][\w$]*(?:[?!]|`\d+)?")
_SEPARATOR = re.compile(r"\?\.|!\.|::|\?->|->|\.|\\")
_DECLARED_TYPE = re.compile(r"[^\W\d][\w$]*(`\d+)?(\.[^\W\d][\w$]*(`\d+)?)*")


def text(node: Node | None) -> str:
    return (node.text or b"").decode("utf-8", "replace") if node is not None else ""


def remove_type_arguments(value: str) -> str:
    """Remove balanced ``<...>`` parts, such as in ``Map<String, List<X>>``."""
    while True:
        shorter = re.sub(r"(?:::)?<[^<>]*>", "", value)
        if shorter == value:
            return value
        value = shorter


def split_name(value: str) -> list[str] | None:
    """Split ``a.b``, ``A::B``, ``$a->b`` or ``A\\B``, or return None if it is not a name."""
    parts = _SEPARATOR.split(re.sub(r"\s+", "", remove_type_arguments(value)))
    if parts and not parts[0]:
        parts = parts[1:]  # A leading "\" or "::" means the global namespace.
    if not parts or not all(_IDENTIFIER.fullmatch(part) for part in parts):
        return None
    return parts


def type_name(value: str | None) -> str | None:
    """Return the name of a declared type, or None if it is not a single plain type.

    "=make" means the type of whatever ``make()`` returns.
    """
    if not value:
        return None
    if value.startswith("="):
        path = split_name(value[1:])
        return "=" + ".".join(path) if path else None
    value = remove_type_arguments(value)
    value = re.sub(r"\b(?:const|mut|dyn|struct|class|enum|final|readonly|typename)\b", " ", value)
    value = re.sub(r"[\s*&?!:]+$|^[\s*&?:]+", "", value.replace("::", ".").replace("\\", "."))
    value = value.strip().strip(".")
    return value if _DECLARED_TYPE.fullmatch(value) else None


@dataclass
class Block:
    """The variables of a function that has no name, such as a callback."""

    names: dict[str, str | None]
    parent: Block | None
    # The value whose members can be called without naming it: its "path" or "type",
    # or the "callee" that the block is passed to.
    receiver: Mapping[str, str | None] | None = None
    # "this" is whatever the caller of the block chooses.
    has_own_this: bool = False


def _bind(names: dict[str, str | None], name: str, declared_type: str | None) -> None:
    if name:
        if name in names and names[name] != declared_type:
            declared_type = None  # Bound twice with different types.
        names[name] = declared_type


@dataclass
class Draft:
    """An entity that is still being built."""

    type: EntityType
    name: str
    qualified_name: str
    node: Node
    parent: Draft | None
    attributes: dict[str, object]
    # Names bound here, with their declared types. For a class these are its fields.
    names: dict[str, str | None] = field(default_factory=dict)
    child_names: set[str] = field(default_factory=set)
    entity: CodeEntity | None = None
    # The nameless functions around it, inside its parent.
    block: Block | None = None
    has_own_this: bool = False

    def bind(self, name: str, declared_type: str | None = None) -> None:
        _bind(self.names, name, declared_type)


@dataclass(frozen=True)
class Scope:
    """A place in the code: the innermost entity plus any namespace around it."""

    draft: Draft
    qualified_name: str
    full_name: str
    is_test_code: bool = False
    block: Block | None = None

    def join(self, name: str) -> str:
        return f"{self.full_name}.{name}" if self.full_name else name


@dataclass
class _Pending:
    type: RelationshipType
    draft: Draft
    node: Node
    attributes: dict[str, object]
    block: Block | None
    only_if_declared: bool = False
    owner: str | None = None


class Builder:
    """Collects one file. ``root_name`` is the full name that the file's code starts with."""

    def __init__(
        self,
        result: ParseResult,
        file_path: str,
        root_name: str = "",
        source: bytes | None = None,
    ) -> None:
        self.result = result
        # The real code, if the parser was given a changed copy of the same length.
        self.source = source
        self.file_path = _normalize_file_path(file_path)
        path = PurePosixPath(self.file_path)
        name = path.stem or path.name or self.file_path
        qualified_name = path.with_suffix("").as_posix().replace("/", ".") or name
        self.module = Draft(
            "module",
            name,
            qualified_name,
            result.root_node,
            None,
            {"language": result.language, "full_name": root_name, "kind": "module"},
        )
        self.root = Scope(self.module, qualified_name, root_name)
        self._drafts = [self.module]
        self._pending: list[_Pending] = []
        self._anonymous_classes = 0

    # Reports from the adapter

    def set_root_name(self, name: str) -> Scope:
        """Set the package of the file, for languages that declare it in the code."""
        self.module.attributes["full_name"] = name
        self.root = Scope(self.module, self.root.qualified_name, name)
        return self.root

    def namespace(self, scope: Scope, name: str, is_test_code: bool = False) -> Scope:
        """Enter a namespace, which changes names but is not an entity itself."""
        return Scope(
            scope.draft,
            f"{scope.qualified_name}.{name}",
            scope.join(name),
            scope.is_test_code or is_test_code,
            scope.block,
        )

    def anonymous(
        self,
        scope: Scope,
        names: Iterable[str | None] = (),
        *,
        receiver: Mapping[str, str | None] | None = None,
        has_own_this: bool = False,
    ) -> Scope:
        """Enter a function without a name. Its code belongs to the entity around it."""
        block = Block(
            {name: None for name in names if name}, scope.block, receiver, has_own_this
        )
        return replace(scope, block=block)

    def anonymous_class(
        self, body: Node, scope: Scope, base: str | None = None, at: Node | None = None
    ) -> Scope:
        """Enter a class without a name, such as the body of ``new Base() {...}``."""
        self._anonymous_classes += 1
        inner = self.declare(
            body, "class", f"${self._anonymous_classes}", scope, kind="anonymous"
        )
        if base:
            self.add_base(at or body, inner, base)
        return inner

    def declare(
        self,
        node: Node,
        entity_type: EntityType,
        name: str,
        scope: Scope,
        *,
        kind: str,
        owner: str | None = None,
        parameters: list[dict[str, object]] | None = None,
        decorators: list[dict[str, object]] | None = None,
        is_async: bool = False,
        is_test: bool = False,
        returns: str | None = None,
        lookup_name: str | None = None,
        **attributes: object,
    ) -> Scope:
        """Report a class, function or method, and return the scope inside it.

        ``lookup_name`` is how code refers to it, if that is not only its name.
        """
        path = f"{owner}.{name}" if owner else name
        lookup_path = f"{owner}.{lookup_name or name}" if owner else lookup_name or name
        qualified_name = f"{scope.qualified_name}.{path}"
        full_name = scope.join(lookup_path)
        values: dict[str, object] = {
            "language": self.result.language,
            "kind": kind,
            "full_name": full_name,
            "decorators": decorators or [],
            "is_test_code": scope.is_test_code or is_test,
        }
        if entity_type == "class":
            values["base_names"] = []
        else:
            values |= {
                "parameters": parameters or [],
                "is_async": is_async,
                "is_pytest_fixture": False,
                "is_parameterized_test": False,
                "is_test": is_test,
                "returns": type_name(returns),
            }
        if owner:
            values["owner"] = owner
        if lookup_name:
            values["lookup_name"] = lookup_name
        draft = Draft(entity_type, name, qualified_name, node, scope.draft, values | attributes)
        draft.block = scope.block
        for parameter in parameters or []:
            draft.bind(str(parameter["name"] or ""), type_name(parameter["type"]))
        if not owner:
            scope.draft.child_names.add(name)
        self._drafts.append(draft)
        return Scope(draft, qualified_name, full_name, scope.is_test_code or is_test)

    def bind(self, scope: Scope, name: str, declared_type: str | None = None) -> None:
        """Report a variable, or a field if the scope is a class."""
        names = scope.block.names if scope.block is not None else scope.draft.names
        _bind(names, name, type_name(declared_type))

    def add_import(
        self,
        node: Node,
        scope: Scope,
        module: str | None,
        symbol: str | None = None,
        alias: str | None = None,
        **attributes: object,
    ) -> None:
        self._add(
            "IMPORTS",
            scope,
            node,
            {
                "imported_module": module,
                "imported_symbol": symbol,
                "alias": alias,
                "relative_level": 0,
                **attributes,
            },
        )

    def add_base(self, node: Node, scope: Scope, name: str, kind: str = "extends") -> None:
        """Report that the class of ``scope`` extends, implements or includes a type."""
        base = type_name(name)
        if base is None:
            return
        attributes: dict[str, object] = {"inheritance_kind": kind}
        if base.startswith("global."):
            attributes["is_absolute"] = True
            base = base.removeprefix("global.")
        scope.draft.attributes["base_names"].append(base)
        self._add("INHERITS", scope, node, {"base_name": base, **attributes})

    def add_outside_base(
        self, node: Node, scope: Scope, owner: str, name: str, kind: str = "implements"
    ) -> None:
        """Report a base type that is declared outside the type ``owner``.

        If ``owner`` is in another file, the linker finds it.
        """
        base, owner_name = type_name(name), type_name(owner)
        if base is not None and owner_name is not None:
            self._add(
                "INHERITS",
                scope,
                node,
                {"base_name": base, "inheritance_kind": kind, "owner": owner_name},
            )
            self._pending[-1].owner = scope.join(owner_name)

    def add_call(
        self,
        node: Node,
        scope: Scope,
        callee: str,
        argument_count: int | None,
        category: str = "call",
        path: list[str] | None = None,
        only_if_declared: bool = False,
        **attributes: object,
    ) -> None:
        """Report a call. ``path`` overrides how the callee's name is split.

        ``only_if_declared`` is for names that may also be something else: they count
        as calls only if the file has a function with that name.
        """
        path = path or split_name(callee)
        self._add(
            "CALLS",
            scope,
            node,
            {
                "callable_name": callee if path else "",
                "call_category": category if path else "dynamic",
                "target_path": ".".join(path) if path else None,
                "argument_count": argument_count,
                **attributes,
            },
        )
        self._pending[-1].only_if_declared = only_if_declared

    def _add(
        self,
        relationship_type: RelationshipType,
        scope: Scope,
        node: Node,
        attributes: dict[str, object],
    ) -> None:
        self._pending.append(
            _Pending(relationship_type, scope.draft, node, attributes, scope.block)
        )

    # Result

    def source_of(self, node: Node) -> bytes:
        if self.source is not None:
            return self.source[node.start_byte : node.end_byte]
        return node.text or b""

    def finish(self) -> ExtractionResult:
        occurrences: dict[tuple[object, ...], int] = {}
        repeated = Counter((draft.type, draft.qualified_name) for draft in self._drafts)
        types_here: dict[str, list[Draft]] = {}
        for draft in self._drafts:
            if draft.type == "class":
                types_here.setdefault(draft.attributes["full_name"], []).append(draft)
        relationships: dict[str, Relationship] = {}

        def add(
            relationship_type: RelationshipType,
            source: Draft,
            target: Draft | None,
            node: Node,
            attributes: dict[str, object],
        ) -> None:
            location = _location(node)
            status: ResolutionStatus = "resolved" if target else "unresolved"
            identifier = _stable_id(
                "relationship",
                [
                    relationship_type,
                    source.entity.id,
                    target.entity.id if target else None,
                    self.file_path,
                    location,
                    attributes,
                ],
            )
            relationships.setdefault(
                identifier,
                Relationship(
                    id=identifier,
                    type=relationship_type,
                    source_entity_id=source.entity.id,
                    target_entity_id=target.entity.id if target else None,
                    file_path=self.file_path,
                    **location,
                    attributes=attributes,
                    resolution_status=status,
                    source_range=self.source_of(node),
                ),
            )

        for draft in self._drafts:
            parent = draft.parent
            if owner := draft.attributes.get("owner"):
                owner_name = str(draft.attributes["full_name"]).rpartition(".")[0]
                found = types_here.get(owner_name, [])
                parent = found[0] if len(found) == 1 else parent
            if parent is not None:
                draft.parent = parent
                draft.attributes |= {
                    "parent_entity_id": parent.entity.id if parent.entity else None,
                    "parent_qualified_name": parent.qualified_name,
                }
            if draft.type == "class":
                draft.attributes["field_types"] = {
                    name: declared for name, declared in draft.names.items() if declared
                }
                draft.attributes["base_names"] = list(
                    dict.fromkeys(draft.attributes["base_names"])
                )
            key: tuple[object, ...] = (draft.type, draft.qualified_name)
            signature = None
            if repeated[key] > 1 and draft.type != "class":
                # Overloads. Counting them would give a new one the ID of another.
                signature = _signature(draft)
                key = (*key, *signature)
            index = occurrences.get(key, 0)
            occurrences[key] = index + 1
            draft.entity = _make_entity(
                entity_type=draft.type,
                name=draft.name,
                qualified_name=draft.qualified_name,
                file_path=self.file_path,
                node=draft.node,
                attributes=draft.attributes,
                occurrence_index=index,
                signature=signature,
            )
            if self.source is not None:
                draft.entity = replace(draft.entity, source_range=self.source_of(draft.node))
        for draft in self._drafts[1:]:
            # A method can come before its type, so this needs every entity's ID.
            draft.attributes["parent_entity_id"] = draft.parent.entity.id
            add("CONTAINS", draft.parent, draft, draft.node, {"child_type": draft.type})

        callables = {draft.name for draft in self._drafts if draft.type in {"function", "method"}}
        for item in self._pending:
            attributes = item.attributes
            source = item.draft
            if item.only_if_declared:
                name = str(attributes["target_path"])
                if name not in callables or self._variable(item, name) is not None:
                    continue
            if item.owner is not None and (found := types_here.get(item.owner)):
                source = found[0]
                attributes = {**attributes}
                del attributes["owner"]
                if attributes["base_name"] not in source.attributes["base_names"]:
                    source.attributes["base_names"].append(attributes["base_name"])
            if item.type == "CALLS":
                attributes = {
                    "call_expression": self.source_of(item.node).decode("utf-8", "replace"),
                    **attributes,
                    **self._local_variable(item),
                    **self._block_receivers(item),
                    "enclosing_entity_id": item.draft.entity.id,
                    "enclosing_qualified_name": item.draft.qualified_name,
                }
            add(item.type, source, None, item.node, attributes)

        return ExtractionResult(
            entities=tuple(draft.entity for draft in self._drafts),
            relationships=tuple(
                sorted(
                    relationships.values(),
                    key=lambda item: (
                        item.start_line,
                        item.start_column,
                        item.end_line,
                        item.end_column,
                        item.type,
                        item.id,
                    ),
                )
            ),
            parse_status=ParseStatus(
                language=self.result.language,
                success=self.result.success,
                has_error=self.result.has_error,
                errors=self.result.errors,
            ),
        )

    def _local_variable(self, item: _Pending) -> dict[str, object]:
        """Say whether a call goes through a variable, and the variable's type."""
        path = item.attributes["target_path"]
        if path and str(path).startswith("this.") and self._has_own_this(item):
            return {"is_local": False, "target_path": None}
        return self._variable_details(item.draft, item.block, str(path) if path else None)

    def _variable_details(
        self, draft: Draft, block: Block | None, path: str | None
    ) -> dict[str, object]:
        found = self._find_variable(draft, block, path.split(".")[0]) if path else None
        if found is None:
            return {"is_local": False}
        return {"is_local": True, "local_type": self._followed(draft, block, found[0])}

    def _followed(self, draft: Draft, block: Block | None, declared: str | None) -> str | None:
        """Drop a type that is the result of a call on another variable."""
        if declared is not None and declared.startswith("="):
            if self._find_variable(draft, block, declared[1:].split(".")[0]) is not None:
                return None
        return declared

    @staticmethod
    def _has_own_this(item: _Pending) -> bool:
        """Say whether "this" is not the object of the class around the call."""
        draft: Draft | None = item.draft
        block = item.block
        while draft is not None:
            while block is not None:
                if block.has_own_this:
                    return True
                block = block.parent
            if draft.has_own_this:
                return True
            if draft.type in {"class", "method"}:
                return False
            block = draft.block
            draft = draft.parent
        return False

    def _block_receivers(self, item: _Pending) -> dict[str, object]:
        path = item.attributes["target_path"]
        if not path:
            return {}
        found: list[dict[str, object]] = []
        draft: Draft | None = item.draft
        block = item.block
        is_outside = False
        while draft is not None:
            while block is not None:
                if (receiver := block.receiver) is not None:
                    entry: dict[str, object]
                    if value := receiver.get("path") or receiver.get("callee"):
                        name = "callee" if "callee" in receiver else "target_path"
                        entry = {name: value}
                        entry |= self._variable_details(draft, block.parent, value)
                    else:
                        declared = self._followed(
                            draft, block.parent, type_name(receiver.get("type"))
                        )
                        entry = {"target_path": "it", "is_local": True, "local_type": declared}
                    if is_outside:
                        entry["is_outside_class"] = True
                    found.append(entry)
                block = block.parent
            is_outside |= draft.type == "class"
            block = draft.block
            draft = draft.parent
        return {"block_receivers": found} if found else {}

    def _variable(self, item: _Pending, head: str) -> tuple[str | None] | None:
        return self._find_variable(item.draft, item.block, head)

    @staticmethod
    def _find_variable(
        draft: Draft | None, block: Block | None, head: str
    ) -> tuple[str | None] | None:
        """Return the type of a variable in a tuple, or None if it is no variable."""
        while draft is not None:
            while block is not None:
                if head in block.names:
                    return (block.names[head],)
                block = block.parent
            if head in draft.child_names:
                break  # A nested function or class, which is an entity.
            if draft.type != "class" and head in draft.names:
                return (draft.names[head],)
            block = draft.block
            draft = draft.parent
        return None


def _signature(draft: Draft) -> list[object]:
    """Return what tells overloads apart, including those of the functions around them.

    Parameters count as they are written, but without defaults, because Swift overloads
    can differ in their labels only.
    """
    found: list[object] = []
    current: Draft | None = draft
    while current is not None:
        if current.type not in {"class", "module"}:
            parameters = current.attributes["parameters"]
            found.append(
                [" ".join(str(item["source"]).split("=")[0].split()) for item in parameters]
            )
        current = current.parent
    return [json.dumps(found)]


Visitor = Callable[[Node, Scope], Iterable[tuple[Node, Scope]] | None]


def walk(root: Node, scope: Scope, visit: Visitor) -> None:
    """Visit nodes in source order, without recursion so that deep code is safe.

    ``visit`` returns what to visit next, or None for all named children in the
    same scope. Code that the parser could not understand is skipped.
    """
    stack = [(root, scope)]
    while stack:
        node, current = stack.pop()
        if node.type == "ERROR" or node.is_missing:
            continue
        following = visit(node, current)
        if following is None:
            following = [(child, current) for child in node.named_children]
        stack.extend(reversed(list(following)))


def children(node: Node | None, *types: str) -> Iterator[Node]:
    """Yield the named children, optionally only those of the given types."""
    if node is not None:
        for child in node.named_children:
            if not types or child.type in types:
                yield child


def has_token(node: Node, *tokens: str) -> bool:
    """Say whether a keyword such as ``async`` is a direct child or a modifier."""
    return any(
        child.type in tokens
        or ("modifier" in child.type and not set(text(child).split()).isdisjoint(tokens))
        for child in node.children
    )


def parameter(
    name: str | None,
    declared_type: str | None,
    source: str,
    *,
    optional: bool = False,
    variadic: bool = False,
) -> dict[str, object]:
    return {
        "name": name or None,
        "kind": "var_positional" if variadic else "positional_or_keyword",
        "type": declared_type or None,
        "is_optional": optional or variadic,
        "source": source,
    }


def decorator(name: str, node: Node) -> dict[str, object]:
    return {"name": name, "uses_attribute": "." in name, "arguments": [], **_location(node)}
