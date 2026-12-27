"""Extract Python code entities and relationships from Tree-sitter syntax trees.

All line and column positions are zero-based, matching Tree-sitter. End
positions are exclusive and columns count UTF-8 bytes. Raw source ranges are
retained as bytes; ``to_dict()`` represents them as base64 strings.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal

from tree_sitter import Node

from ingestion.parser import ParseResult, SyntaxErrorInfo


EntityType = Literal["module", "class", "function", "method"]
RelationshipType = Literal["CONTAINS", "IMPORTS", "CALLS", "INHERITS"]
ResolutionStatus = Literal["resolved", "unresolved", "ambiguous"]


def _encoded_source_range(source_range: bytes) -> dict[str, str]:
    return {
        "source_range": base64.b64encode(source_range).decode("ascii"),
        "source_range_encoding": "base64",
    }


@dataclass(frozen=True)
class CodeEntity:
    """An extracted module, class, function, or method."""

    id: str
    type: EntityType
    name: str
    qualified_name: str
    file_path: str
    start_line: int
    end_line: int
    start_column: int
    end_column: int
    attributes: dict[str, object]
    source_range: bytes

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible representation of this entity."""
        return {
            "id": self.id,
            "type": self.type,
            "name": self.name,
            "qualified_name": self.qualified_name,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "start_column": self.start_column,
            "end_column": self.end_column,
            "attributes": self.attributes,
            **_encoded_source_range(self.source_range),
        }


@dataclass(frozen=True)
class Relationship:
    """A relationship with source evidence and a validated target status.

    Resolved relationships require a target entity ID. Unresolved and
    ambiguous relationships must not contain one.
    """

    id: str
    type: RelationshipType
    source_entity_id: str
    target_entity_id: str | None
    file_path: str
    start_line: int
    end_line: int
    start_column: int
    end_column: int
    attributes: dict[str, object]
    resolution_status: ResolutionStatus
    source_range: bytes

    def __post_init__(self) -> None:
        if self.resolution_status not in ("resolved", "unresolved", "ambiguous"):
            raise ValueError(
                f"Unsupported relationship resolution status: "
                f"{self.resolution_status!r}"
            )
        if (self.resolution_status == "resolved") != (
            self.target_entity_id is not None
        ):
            raise ValueError(
                "Resolved relationships require a target; unresolved and "
                "ambiguous relationships must not have one."
            )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible representation of this relationship."""
        return {
            "id": self.id,
            "type": self.type,
            "source_entity_id": self.source_entity_id,
            "target_entity_id": self.target_entity_id,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "start_column": self.start_column,
            "end_column": self.end_column,
            "attributes": self.attributes,
            "resolution_status": self.resolution_status,
            **_encoded_source_range(self.source_range),
        }


@dataclass(frozen=True)
class ParseStatus:
    """Parse outcome and syntax issues copied from the parser result."""

    language: str
    success: bool
    has_error: bool
    errors: tuple[SyntaxErrorInfo, ...]

    def to_dict(self) -> dict[str, object]:
        """Return parser status with byte ranges encoded for JSON."""
        return {
            "language": self.language,
            "success": self.success,
            "has_error": self.has_error,
            "errors": [
                {
                    "error_type": error.error_type,
                    "start_line": error.start_line,
                    "start_column": error.start_column,
                    "end_line": error.end_line,
                    "end_column": error.end_column,
                    **_encoded_source_range(error.source_range),
                }
                for error in self.errors
            ],
        }


@dataclass(frozen=True)
class ExtractionResult:
    """Entities, relationships, and parser status for one source file."""

    entities: tuple[CodeEntity, ...]
    relationships: tuple[Relationship, ...]
    parse_status: ParseStatus

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible representation of the extraction."""
        return {
            "entities": [entity.to_dict() for entity in self.entities],
            "relationships": [
                relationship.to_dict() for relationship in self.relationships
            ],
            "parse_status": self.parse_status.to_dict(),
        }


@dataclass(frozen=True)
class _ClassRecord:
    entity: CodeEntity
    parent_scope_id: str


@dataclass(frozen=True)
class _PendingInheritance:
    derived: CodeEntity
    parent_scope_id: str
    base_node: Node


@dataclass(frozen=True)
class _PendingCall:
    node: Node
    scope: CodeEntity


def _normalize_file_path(file_path: str) -> str:
    normalized = file_path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _node_text(node: Node) -> bytes:
    return node.text or b""


def _node_string(node: Node) -> str:
    return _node_text(node).decode("utf-8", errors="replace")


def _location(node: Node) -> dict[str, int]:
    return {
        "start_line": node.start_point.row,
        "end_line": node.end_point.row,
        "start_column": node.start_point.column,
        "end_column": node.end_point.column,
    }


def _stable_id(prefix: str, values: object) -> str:
    encoded = json.dumps(
        values,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


def _make_entity(
    *,
    entity_type: EntityType,
    name: str,
    qualified_name: str,
    file_path: str,
    node: Node,
    attributes: dict[str, object],
    occurrence_index: int,
    signature: list[object] | None = None,
) -> CodeEntity:
    location = _location(node)
    entity_id = _stable_id(
        "entity",
        [
            file_path,
            entity_type,
            qualified_name,
            occurrence_index,
            *(signature or ()),
        ],
    )
    return CodeEntity(
        id=entity_id,
        type=entity_type,
        name=name,
        qualified_name=qualified_name,
        file_path=file_path,
        **location,
        attributes=attributes,
        source_range=_node_text(node),
    )


def _parameter_details(parameters_node: Node | None) -> list[dict[str, object]]:
    if parameters_node is None:
        return []

    parameter_types = {
        "identifier",
        "typed_parameter",
        "default_parameter",
        "typed_default_parameter",
        "list_splat_pattern",
        "dictionary_splat_pattern",
        "list_pattern",
        "tuple_pattern",
    }
    parameters: list[dict[str, object]] = []
    for node in parameters_node.named_children:
        if node.type not in parameter_types:
            continue

        name_node = node if node.type == "identifier" else node.child_by_field_name("name")
        if name_node is None and node.type in {
            "list_splat_pattern",
            "dictionary_splat_pattern",
        }:
            name_node = next(iter(node.named_children), None)

        # In "a: int" and "*args: int" the name or splat is the first child.
        pattern_type = node.type
        if node.type == "typed_parameter":
            name_node = next(iter(node.named_children), None)
            if name_node is not None and name_node.type in {
                "list_splat_pattern",
                "dictionary_splat_pattern",
            }:
                pattern_type = name_node.type
                name_node = next(iter(name_node.named_children), None)
        type_node = node.child_by_field_name("type")

        if pattern_type == "list_splat_pattern":
            kind = "var_positional"
        elif pattern_type == "dictionary_splat_pattern":
            kind = "var_keyword"
        else:
            kind = "positional_or_keyword"

        parameters.append(
            {
                "name": (
                    _node_string(name_node)
                    if name_node is not None and not name_node.is_missing
                    else None
                ),
                "kind": kind,
                "type": _node_string(type_node) if type_node is not None else None,
                "source": _node_string(node),
            }
        )
    return parameters


def _import_name(node: Node) -> tuple[str, str | None]:
    if node.type == "aliased_import":
        name_node = node.child_by_field_name("name")
        alias_node = node.child_by_field_name("alias")
        imported_name = _node_string(name_node) if name_node else ""
        alias = _node_string(alias_node) if alias_node else None
        return imported_name, alias
    if node.type == "wildcard_import":
        return "*", None
    return _node_string(node), None


def _relative_module(module_node: Node | None) -> tuple[str | None, int]:
    if module_node is None:
        return None, 0
    if module_node.type != "relative_import":
        return _node_string(module_node), 0

    prefix_node = next(
        (
            child
            for child in module_node.named_children
            if child.type == "import_prefix"
        ),
        None,
    )
    relative_level = (
        _node_text(prefix_node).count(b".") if prefix_node is not None else 0
    )
    module_name_node = next(
        (
            child
            for child in module_node.named_children
            if child.type != "import_prefix"
        ),
        None,
    )
    module_name = (
        _node_string(module_name_node) if module_name_node is not None else None
    )
    return module_name, relative_level


def _base_nodes(node: Node) -> list[Node]:
    superclasses = node.child_by_field_name("superclasses")
    if superclasses is None:
        return []
    return [
        child
        for child in superclasses.named_children
        if child.type != "keyword_argument" and not child.is_missing
    ]


def _base_name(node: Node) -> str | None:
    if node.type == "identifier":
        return _node_string(node)
    if node.type == "attribute":
        return _node_string(node)
    if node.type == "subscript":
        value_node = node.child_by_field_name("value")
        if value_node is not None and value_node.type in {"identifier", "attribute"}:
            return _node_string(value_node)
    return None


def _decorator_details(node: Node) -> list[dict[str, object]]:
    decorators: list[dict[str, object]] = []
    for decorator_node in node.named_children:
        if decorator_node.type != "decorator":
            continue

        expression = next(iter(decorator_node.named_children), None)
        if expression is None:
            continue

        callable_node = (
            expression.child_by_field_name("function")
            if expression.type == "call"
            else expression
        )
        if callable_node is None:
            continue

        arguments: list[dict[str, object]] = []
        argument_list = (
            expression.child_by_field_name("arguments")
            if expression.type == "call"
            else None
        )
        if argument_list is not None:
            for argument_node in argument_list.named_children:
                argument: dict[str, object] = {
                    "kind": "positional",
                    "value": _node_string(argument_node),
                    **_location(argument_node),
                    **_encoded_source_range(_node_text(argument_node)),
                }
                if argument_node.type == "keyword_argument":
                    name_node = argument_node.child_by_field_name("name")
                    value_node = argument_node.child_by_field_name("value")
                    argument = {
                        "kind": "keyword",
                        "name": (
                            _node_string(name_node) if name_node is not None else None
                        ),
                        "value": (
                            _node_string(value_node) if value_node is not None else ""
                        ),
                        **_location(argument_node),
                        **_encoded_source_range(_node_text(argument_node)),
                    }
                arguments.append(argument)

        decorators.append(
            {
                "name": _node_string(callable_node),
                "uses_attribute": callable_node.type == "attribute",
                "arguments": arguments,
                **_location(decorator_node),
                **_encoded_source_range(_node_text(decorator_node)),
            }
        )
    return decorators


_PYTEST_MODULES = {"pytest", "pytest_asyncio"}


def _canonical_name(name: object, imported_names: dict[str, str]) -> str:
    """Replace the first part of a dotted name by what it was imported as."""
    head, dot, rest = str(name).partition(".")
    return f"{imported_names.get(head, head)}{dot}{rest}"


def extract_code_entities(
    parse_result: ParseResult, file_path: str
) -> ExtractionResult:
    """Extract Python entities and relationships from a parser result.

    ``file_path`` is expected to be repository-relative. Locations use
    zero-based Tree-sitter coordinates with exclusive end positions. Calls and
    imports remain unresolved unless their targets can be established safely;
    calls are conservatively left unresolved. Every recognized class base
    produces an inheritance relationship; local bases are resolved when a
    unique preceding class definition in the same scope matches, and other
    bases remain unresolved for repository-level resolution. Entity IDs use
    file path, type, qualified name, and an occurrence index for duplicate
    identities. That index is assigned in source traversal order, so inserting
    a preceding duplicate can change the IDs of later duplicates. (The builder for
    other languages adds a signature for those.)
    """
    if parse_result.language != "python":
        raise ValueError(
            f"Unsupported parse language {parse_result.language!r}; "
            "only 'python' is supported."
        )

    normalized_path = _normalize_file_path(file_path)
    root_node = parse_result.root_node
    module_path = PurePosixPath(normalized_path)
    module_name = module_path.stem or module_path.name or normalized_path
    module_qualified_name = module_path.with_suffix("").as_posix().replace("/", ".")
    if not module_qualified_name:
        module_qualified_name = module_name

    identity_occurrences: dict[tuple[EntityType, str], int] = {}

    def make_entity(
        *,
        entity_type: EntityType,
        name: str,
        qualified_name: str,
        node: Node,
        attributes: dict[str, object],
    ) -> CodeEntity:
        identity = (entity_type, qualified_name)
        occurrence_index = identity_occurrences.get(identity, 0)
        identity_occurrences[identity] = occurrence_index + 1
        return _make_entity(
            entity_type=entity_type,
            name=name,
            qualified_name=qualified_name,
            file_path=normalized_path,
            node=node,
            attributes=attributes,
            occurrence_index=occurrence_index,
        )

    module_entity = make_entity(
        entity_type="module",
        name=module_name,
        qualified_name=module_qualified_name,
        node=root_node,
        attributes={"language": parse_result.language},
    )
    entities = [module_entity]
    relationships: list[Relationship] = []
    relationship_ids: set[str] = set()
    class_records: list[_ClassRecord] = []
    pending_inheritances: list[_PendingInheritance] = []
    pending_calls: list[_PendingCall] = []
    # Module-level names currently bound to pytest or something in it.
    pytest_names: dict[str, str] = {}

    def add_relationship(
        relationship_type: RelationshipType,
        source_entity: CodeEntity,
        target_entity: CodeEntity | None,
        node: Node,
        attributes: dict[str, object],
        resolution_status: ResolutionStatus,
    ) -> None:
        location = _location(node)
        relationship_id = _stable_id(
            "relationship",
            [
                relationship_type,
                source_entity.id,
                target_entity.id if target_entity is not None else None,
                normalized_path,
                location,
                attributes,
            ],
        )
        if relationship_id in relationship_ids:
            return
        relationship_ids.add(relationship_id)
        relationships.append(
            Relationship(
                id=relationship_id,
                type=relationship_type,
                source_entity_id=source_entity.id,
                target_entity_id=target_entity.id if target_entity is not None else None,
                file_path=normalized_path,
                **location,
                attributes=attributes,
                resolution_status=resolution_status,
                source_range=_node_text(node),
            )
        )

    def process_import(node: Node, scope: CodeEntity) -> None:
        if node.type == "import_statement":
            for imported in node.named_children:
                imported_name, alias = _import_name(imported)
                if scope.type == "module":
                    local_name = alias or imported_name.split(".")[0]
                    pytest_names.pop(local_name, None)
                    if imported_name in _PYTEST_MODULES:
                        pytest_names[local_name] = imported_name
                add_relationship(
                    "IMPORTS",
                    scope,
                    None,
                    node,
                    {
                        "imported_module": imported_name,
                        "imported_symbol": None,
                        "alias": alias,
                        "relative_level": 0,
                    },
                    "unresolved",
                )
            return

        module_node = node.child_by_field_name("module_name")
        imported_module, relative_level = _relative_module(module_node)
        for child in node.named_children:
            if child == module_node:
                continue
            imported_symbol, alias = _import_name(child)
            if scope.type == "module":
                pytest_names.pop(alias or imported_symbol, None)
                if imported_module in _PYTEST_MODULES and not relative_level:
                    pytest_names[alias or imported_symbol] = (
                        f"{imported_module}.{imported_symbol}"
                    )
            add_relationship(
                "IMPORTS",
                scope,
                None,
                node,
                {
                    "imported_module": imported_module,
                    "imported_symbol": imported_symbol,
                    "alias": alias,
                    "relative_level": relative_level,
                },
                "unresolved",
            )

    def walk(
        node: Node,
        scope: CodeEntity,
        decorators: list[dict[str, object]] | None = None,
    ) -> None:
        if node.type == "ERROR" or node.is_missing:
            return

        if node.type == "decorated_definition":
            decorator_details = _decorator_details(node)
            for child in node.named_children:
                if child.type == "decorator":
                    walk(child, scope)
                else:
                    walk(child, scope, decorator_details)
            return

        if node.type == "class_definition":
            name_node = node.child_by_field_name("name")
            if name_node is None or name_node.type != "identifier" or name_node.is_missing:
                return

            name = _node_string(name_node)
            if scope.type == "module":
                pytest_names.pop(name, None)
            qualified_name = f"{scope.qualified_name}.{name}"
            bases = _base_nodes(node)
            base_names = [
                base_name
                for base in bases
                if (base_name := _base_name(base)) is not None
            ]
            class_entity = make_entity(
                entity_type="class",
                name=name,
                qualified_name=qualified_name,
                node=node,
                attributes={
                    "parent_entity_id": scope.id,
                    "parent_qualified_name": scope.qualified_name,
                    "base_names": base_names,
                    "decorators": decorators or [],
                },
            )
            entities.append(class_entity)
            class_records.append(_ClassRecord(class_entity, scope.id))
            for base in bases:
                if _base_name(base) is not None:
                    pending_inheritances.append(
                        _PendingInheritance(class_entity, scope.id, base)
                    )
            add_relationship(
                "CONTAINS",
                scope,
                class_entity,
                node,
                {"child_type": "class"},
                "resolved",
            )

            body: Node | None = None
            for index, child in enumerate(node.children):
                if not child.is_named:
                    continue
                if node.field_name_for_child(index) == "body":
                    body = child
                else:
                    walk(child, scope)
            if body is not None:
                walk(body, class_entity)
            return

        if node.type == "function_definition":
            name_node = node.child_by_field_name("name")
            if name_node is None or name_node.type != "identifier" or name_node.is_missing:
                return

            name = _node_string(name_node)
            entity_type: EntityType = (
                "method" if scope.type == "class" else "function"
            )
            qualified_name = f"{scope.qualified_name}.{name}"
            parameters = _parameter_details(node.child_by_field_name("parameters"))
            is_async = any(child.type == "async" for child in node.children)
            decorator_names = {
                _canonical_name(decorator["name"], pytest_names)
                for decorator in decorators or []
            }
            if scope.type == "module":
                pytest_names.pop(name, None)
            function_entity = make_entity(
                entity_type=entity_type,
                name=name,
                qualified_name=qualified_name,
                node=node,
                attributes={
                    "parent_entity_id": scope.id,
                    "parent_qualified_name": scope.qualified_name,
                    "parameters": parameters,
                    "is_async": is_async,
                    "decorators": decorators or [],
                    "is_pytest_fixture": not decorator_names.isdisjoint(
                        {"pytest.fixture", "pytest_asyncio.fixture"}
                    ),
                    "is_parameterized_test": (
                        "pytest.mark.parametrize" in decorator_names
                    ),
                },
            )
            entities.append(function_entity)
            add_relationship(
                "CONTAINS",
                scope,
                function_entity,
                node,
                {"child_type": entity_type},
                "resolved",
            )

            body = None
            for index, child in enumerate(node.children):
                if not child.is_named:
                    continue
                if node.field_name_for_child(index) == "body":
                    body = child
                else:
                    walk(child, scope)
            if body is not None:
                walk(body, function_entity)
            return

        if node.type in {"import_statement", "import_from_statement"}:
            process_import(node, scope)
        elif node.type == "call":
            pending_calls.append(_PendingCall(node, scope))

        for child in node.named_children:
            walk(child, scope)

    walk(root_node, module_entity)

    for pending in pending_inheritances:
        base_name = _base_name(pending.base_node)
        if base_name is None:
            continue
        derived_position = (
            pending.derived.start_line,
            pending.derived.start_column,
        )
        candidates = [
            record.entity
            for record in class_records
            if record.parent_scope_id == pending.parent_scope_id
            and record.entity.name == base_name
            and record.entity.id != pending.derived.id
            and (record.entity.start_line, record.entity.start_column) < derived_position
        ]
        target = candidates[0] if len(candidates) == 1 else None
        status: ResolutionStatus = (
            "resolved"
            if target is not None
            else "ambiguous"
            if len(candidates) > 1
            else "unresolved"
        )
        add_relationship(
            "INHERITS",
            pending.derived,
            target,
            pending.base_node,
            {"base_name": base_name},
            status,
        )

    class_names = {record.entity.name for record in class_records}
    for pending in pending_calls:
        callable_node = pending.node.child_by_field_name("function")
        callable_name = (
            _node_string(callable_node) if callable_node is not None else ""
        )
        if callable_node is not None and callable_node.type == "attribute":
            call_category = "attribute"
        elif callable_node is not None and callable_node.type == "identifier":
            call_category = (
                "constructor_candidate"
                if callable_name in class_names
                else "direct"
            )
        else:
            call_category = "dynamic"

        add_relationship(
            "CALLS",
            pending.scope,
            None,
            pending.node,
            {
                "call_expression": _node_string(pending.node),
                "callable_name": callable_name,
                "call_category": call_category,
                "enclosing_entity_id": pending.scope.id,
                "enclosing_qualified_name": pending.scope.qualified_name,
            },
            "unresolved",
        )

    relationships.sort(
        key=lambda relationship: (
            relationship.start_line,
            relationship.start_column,
            relationship.end_line,
            relationship.end_column,
            relationship.type,
            relationship.id,
        )
    )
    return ExtractionResult(
        entities=tuple(entities),
        relationships=tuple(relationships),
        parse_status=ParseStatus(
            language=parse_result.language,
            success=parse_result.success,
            has_error=parse_result.has_error,
            errors=parse_result.errors,
        ),
    )
