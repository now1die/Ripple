"""Resolve Python imports and calls across per-file extraction results."""

from __future__ import annotations

import hashlib
import json
import symtable
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import Iterable, Literal

from extraction.ast_extractor import (
    CodeEntity,
    ExtractionResult,
    Relationship,
    ResolutionStatus,
)


_ImportKind = Literal["module", "symbol", "wildcard"]


@dataclass(frozen=True)
class _ModuleRecord:
    entity: CodeEntity
    result: ExtractionResult
    file_path: str
    module_path: str
    import_name: str | None
    import_names: tuple[str, ...]
    symbols: dict[str, tuple[CodeEntity, ...]]


@dataclass(frozen=True)
class _ImportBinding:
    scope_entity_id: str
    local_name: str | None
    kind: _ImportKind
    bound_module_name: str | None
    target_entity_id: str | None
    resolution_status: ResolutionStatus
    relationship: Relationship


@dataclass(frozen=True)
class _ScopeLookup:
    value: CodeEntity | _ImportBinding | None
    blocked: bool
    ambiguous: bool = False


def _normalize_file_path(file_path: str) -> str:
    normalized = file_path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _module_path(file_path: str) -> str:
    path = PurePosixPath(file_path)
    if path.suffix.casefold() == ".py":
        return path.with_suffix("").as_posix()
    return path.as_posix()


def _valid_package_directory(directory: PurePosixPath, python_files: set[str]) -> bool:
    module_path = directory.with_suffix(".py").as_posix()
    return module_path not in python_files


def _importable_module_name(
    file_path: str,
    python_files: set[str],
) -> str | None:
    path = PurePosixPath(file_path)
    if path.suffix.casefold() != ".py":
        return None

    directories = list(path.parts[:-1])
    if path.name.casefold() == "__init__.py":
        module_parts = directories
        package_directories = directories[:-1]
    else:
        module_parts = [*directories, path.stem]
        package_directories = directories

    for index in range(1, len(package_directories) + 1):
        directory = PurePosixPath(*package_directories[:index])
        if not _valid_package_directory(directory, python_files):
            return None

    return ".".join(module_parts) or None


def _src_layout_import_name(file_path: str, python_files: set[str]) -> str | None:
    """Return the name of a module below a ``src`` directory, as installed.

    ``src`` may be nested, as in ``packages/shop/src/shop/cart.py``. A ``src``
    directory with an ``__init__.py`` is a package itself, not a layout.
    """
    path = PurePosixPath(file_path)
    parts = path.parts
    if path.suffix.casefold() != ".py" or "src" not in parts[:-1]:
        return None
    position = parts.index("src")
    source_root = PurePosixPath(*parts[: position + 1])
    if (source_root / "__init__.py").as_posix() in python_files:
        return None
    module_parts = list(parts[position + 1 : -1])
    for end in range(1, len(module_parts) + 1):
        if not _valid_package_directory(
            source_root.joinpath(*module_parts[:end]), python_files
        ):
            return None
    if path.name.casefold() != "__init__.py":
        module_parts.append(path.stem)
    return ".".join(module_parts) or None


def _source_package_roots(
    python_files: set[str],
) -> dict[str, tuple[set[str], set[str]]]:
    roots_by_package: dict[str, set[str]] = defaultdict(set)
    for file_path in python_files:
        directories = PurePosixPath(file_path).parts[:-1]
        if len(directories) < 2:
            continue
        source_root, package_name = directories[:2]
        package_path = PurePosixPath(source_root, package_name)
        if (
            PurePosixPath(source_root, "__init__.py").as_posix() in python_files
            or not _valid_package_directory(package_path, python_files)
        ):
            continue
        roots_by_package[package_name].add(source_root)

    source_roots: dict[str, tuple[set[str], set[str]]] = {}
    for package_name, roots in roots_by_package.items():
        if len(roots) > 1:
            regular_roots = {
                source_root
                for source_root in roots
                if PurePosixPath(
                    source_root, package_name, "__init__.py"
                ).as_posix()
                in python_files
            }
            source_roots[package_name] = (roots, regular_roots)
    return source_roots


class _ModuleIndex:
    """Indexes extracted modules by repository path and importable name."""

    def __init__(self, extraction_results: tuple[ExtractionResult, ...]) -> None:
        module_inputs: list[tuple[CodeEntity, ExtractionResult, str]] = []
        python_files: set[str] = set()
        for result in extraction_results:
            modules = [entity for entity in result.entities if entity.type == "module"]
            if len(modules) != 1:
                continue
            module = modules[0]
            file_path = _normalize_file_path(module.file_path)
            module_inputs.append((module, result, file_path))
            if PurePosixPath(file_path).suffix.casefold() == ".py":
                python_files.add(file_path)

        self.python_files = python_files
        source_package_roots = _source_package_roots(python_files)
        self.records: list[_ModuleRecord] = []
        self.by_file_path: dict[str, list[_ModuleRecord]] = defaultdict(list)
        self.by_module_path: dict[str, list[_ModuleRecord]] = defaultdict(list)
        self.by_qualified_name: dict[str, list[_ModuleRecord]] = defaultdict(list)
        self.by_import_name: dict[str, list[_ModuleRecord]] = defaultdict(list)
        self.entities_by_id: dict[str, CodeEntity] = {}
        self.scope_entities: dict[str, CodeEntity] = {}
        self.definitions_by_parent: dict[tuple[str, str], list[CodeEntity]] = defaultdict(list)
        self.scope_symbols: dict[str, dict[str, symtable.Symbol] | None] = {}
        # Import statements at the top level of each module.
        self.module_imports: dict[str, list[Relationship]] = defaultdict(list)

        for module, result, file_path in module_inputs:
            symbols: dict[str, list[CodeEntity]] = defaultdict(list)
            for entity in result.entities:
                self.entities_by_id[entity.id] = entity
                if entity.type in {"class", "function", "method"}:
                    self.scope_entities[entity.id] = entity
                    parent_id = entity.attributes.get("parent_entity_id")
                    if isinstance(parent_id, str):
                        self.definitions_by_parent[(parent_id, entity.name)].append(entity)
                    if (
                        entity.type in {"class", "function"}
                        and parent_id == module.id
                    ):
                        symbols[entity.name].append(entity)

            for relationship in result.relationships:
                if (
                    relationship.type == "IMPORTS"
                    and relationship.source_entity_id == module.id
                ):
                    self.module_imports[module.id].append(relationship)

            self.scope_entities[module.id] = module
            import_name = _importable_module_name(file_path, python_files)
            import_names = tuple(
                dict.fromkeys(
                    name
                    for name in (
                        import_name,
                        *self._source_root_import_names(
                            file_path, python_files, source_package_roots
                        ),
                        self._src_import_name(
                            file_path, python_files, source_package_roots
                        ),
                    )
                    if name is not None
                )
            )
            record = _ModuleRecord(
                entity=module,
                result=result,
                file_path=file_path,
                module_path=_module_path(file_path),
                import_name=import_name,
                import_names=import_names,
                symbols={name: tuple(items) for name, items in symbols.items()},
            )
            self.records.append(record)
            self.by_file_path[file_path].append(record)
            self.by_module_path[record.module_path].append(record)
            self.by_qualified_name[module.qualified_name].append(record)
            for import_name in record.import_names:
                self.by_import_name[import_name].append(record)
                self.by_qualified_name[import_name].append(record)

    @staticmethod
    def _src_import_name(
        file_path: str,
        python_files: set[str],
        source_package_roots: dict[str, tuple[set[str], set[str]]],
    ) -> str | None:
        name = _src_layout_import_name(file_path, python_files)
        # Packages split over several top-level directories have their own rules.
        if (
            name is not None
            and PurePosixPath(file_path).parts[0] == "src"
            and name.split(".")[0] in source_package_roots
        ):
            return None
        return name

    @staticmethod
    def _source_root_import_names(
        file_path: str,
        python_files: set[str],
        source_package_roots: dict[str, tuple[set[str], set[str]]],
    ) -> tuple[str, ...]:
        path = PurePosixPath(file_path)
        if path.suffix.casefold() != ".py":
            return ()
        directories = path.parts[:-1]
        if len(directories) < 2:
            return ()

        source_root, package_name = directories[:2]
        roots = source_package_roots.get(package_name)
        if roots is None:
            return ()
        all_roots, regular_roots = roots
        visible_roots = regular_roots or all_roots
        if source_root not in visible_roots:
            return ()
        package_directories = directories[1:]
        for index in range(1, len(package_directories) + 1):
            directory = PurePosixPath(*package_directories[:index])
            if not _valid_package_directory(
                PurePosixPath(source_root, directory), python_files
            ):
                return ()
        module_parts = (
            package_directories
            if path.name.casefold() == "__init__.py"
            else (*package_directories, path.stem)
        )
        return (".".join(module_parts),) if module_parts else ()

    @staticmethod
    def _unique_record(records: Iterable[_ModuleRecord]) -> _ModuleRecord | None:
        unique = {record.entity.id: record for record in records}
        return next(iter(unique.values())) if len(unique) == 1 else None

    def module_by_import_name(self, module_name: str | None) -> _ModuleRecord | None:
        if not module_name:
            return None
        return self._unique_record(self.by_import_name.get(module_name, ()))

    def module_by_file_path(self, file_path: str) -> _ModuleRecord | None:
        return self._unique_record(
            self.by_file_path.get(_normalize_file_path(file_path), ())
        )

    def module_symbol(
        self, module: _ModuleRecord, symbol_name: str
    ) -> CodeEntity | None:
        candidates = module.symbols.get(symbol_name, ())
        unique = {entity.id: entity for entity in candidates}
        return next(iter(unique.values())) if len(unique) == 1 else None


def _relationship_id(
    relationship: Relationship,
    target_entity_id: str | None,
) -> str:
    identity = [
        relationship.type,
        relationship.source_entity_id,
        target_entity_id,
        relationship.file_path,
        {
            "start_line": relationship.start_line,
            "end_line": relationship.end_line,
            "start_column": relationship.start_column,
            "end_column": relationship.end_column,
        },
        relationship.attributes,
    ]
    encoded = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return f"relationship:{hashlib.sha256(encoded).hexdigest()}"


def _with_resolution(
    relationship: Relationship,
    target_entity_id: str | None,
    resolution_status: ResolutionStatus | None = None,
) -> Relationship:
    status = resolution_status or (
        "resolved" if target_entity_id is not None else "unresolved"
    )
    if (
        relationship.target_entity_id == target_entity_id
        and relationship.resolution_status == status
    ):
        return relationship
    return replace(
        relationship,
        id=_relationship_id(relationship, target_entity_id),
        target_entity_id=target_entity_id,
        resolution_status=status,
    )


def _package_context(
    file_path: str, python_files: set[str]
) -> tuple[str, ...] | None:
    path = PurePosixPath(file_path)
    if path.suffix.casefold() != ".py":
        return None
    package_parts = path.parts[:-1]
    if not package_parts:
        return None
    for index in range(1, len(package_parts) + 1):
        directory = PurePosixPath(*package_parts[:index])
        if not _valid_package_directory(directory, python_files):
            return None
    return package_parts


def _resolved_import_module(
    relationship: Relationship, index: _ModuleIndex
) -> str | None:
    attributes = relationship.attributes
    imported_module_value = attributes.get("imported_module")
    imported_module = (
        imported_module_value if isinstance(imported_module_value, str) else None
    )

    relative_level = attributes.get("relative_level", 0)
    if not isinstance(relative_level, int) or relative_level <= 0:
        return imported_module or None

    context = _package_context(relationship.file_path, index.python_files)
    if context is None or relative_level > len(context):
        return None

    package_prefix = context[: len(context) - relative_level + 1]
    module_parts = imported_module.split(".") if imported_module else []
    return ".".join((*package_prefix, *module_parts)) or None


def _local_import_name(relationship: Relationship) -> str | None:
    """Return the name an import statement binds in its own scope."""
    attributes = relationship.attributes
    alias = attributes.get("alias")
    if isinstance(alias, str):
        return alias
    name = attributes.get("imported_symbol") or attributes.get("imported_module")
    return name.split(".")[0] if isinstance(name, str) else None


def _reexported_symbol(
    module: _ModuleRecord,
    symbol_name: str,
    index: _ModuleIndex,
    visited: frozenset[tuple[str, str]],
) -> tuple[CodeEntity | None, ResolutionStatus] | None:
    """Follow a name that ``module`` imports at its top level.

    Returns None if the module does not import that name. The name stays
    unresolved if it may be rebound: by an assignment, by a later wildcard
    import, or because the module cannot be compiled.
    """
    imports = index.module_imports.get(module.entity.id, [])
    matching = [
        relationship
        for relationship in imports
        if relationship.attributes.get("imported_symbol") != "*"
        and _local_import_name(relationship) == symbol_name
    ]
    if not matching:
        return None
    key = (module.entity.id, symbol_name)
    if key in visited:
        # "from . import a" in a package, or a cycle: only a submodule can match.
        return None
    if module.entity.id not in index.scope_symbols:
        index.scope_symbols[module.entity.id] = _scope_symbol_table(module.entity)
    symbols = index.scope_symbols[module.entity.id]
    symbol = symbols.get(symbol_name) if symbols is not None else None
    first_line = min(relationship.start_line for relationship in matching)
    if (
        symbol is None
        or symbol.is_assigned()
        or any(
            relationship.attributes.get("imported_symbol") == "*"
            and relationship.start_line >= first_line
            for relationship in imports
        )
    ):
        return None, "unresolved"

    targets: dict[str, CodeEntity] = {}
    unresolved = False
    for relationship in matching:
        if (
            relationship.attributes.get("imported_symbol") is None
            and relationship.attributes.get("alias") is None
            and "." in str(relationship.attributes.get("imported_module"))
        ):
            # "import a.b" binds "a", not the module that it names.
            return None, "unresolved"
        try:
            target, _, status = _resolve_import_target(
                relationship, index, visited | {key}
            )
        except RecursionError:
            return None, "unresolved"  # A very long chain of imports.
        if status == "ambiguous":
            return None, "ambiguous"
        if target is None:
            unresolved = True
        else:
            targets[target.id] = target
    if len(targets) > 1 or (targets and unresolved):
        return None, "ambiguous"
    if not targets:
        return None, "unresolved"
    return next(iter(targets.values())), "resolved"


def _resolve_import_target(
    relationship: Relationship,
    index: _ModuleIndex,
    visited: frozenset[tuple[str, str]] = frozenset(),
) -> tuple[CodeEntity | None, str | None, ResolutionStatus]:
    attributes = relationship.attributes
    module_name = _resolved_import_module(relationship, index)
    module_candidates = {
        record.entity.id: record
        for record in index.by_import_name.get(module_name or "", ())
    }
    imported_symbol = attributes.get("imported_symbol")

    if imported_symbol is None:
        if len(module_candidates) > 1:
            return None, module_name, "ambiguous"
        module = index.module_by_import_name(module_name)
        if module is None:
            return None, module_name, "unresolved"
        return module.entity, module_name, "resolved"
    if not isinstance(imported_symbol, str) or imported_symbol == "*":
        return None, module_name, "unresolved"

    if not module_candidates:
        submodule_name = (
            f"{module_name}.{imported_symbol}" if module_name else imported_symbol
        )
        submodule_candidates = {
            record.entity.id: record
            for record in index.by_import_name.get(submodule_name, ())
        }
        if len(submodule_candidates) > 1:
            return None, module_name, "ambiguous"
        submodule = index.module_by_import_name(submodule_name)
        if submodule is not None:
            return submodule.entity, module_name, "resolved"
        return None, module_name, "unresolved"

    if len(module_candidates) > 1:
        symbol_candidates = {
            entity.id: entity
            for record in module_candidates.values()
            for entity in record.symbols.get(imported_symbol, ())
        }
        submodule_name = (
            f"{module_name}.{imported_symbol}" if module_name else imported_symbol
        )
        submodule_candidates = {
            record.entity.id: record
            for record in index.by_import_name.get(submodule_name, ())
        }
        if len(symbol_candidates) + len(submodule_candidates) > 1:
            return None, module_name, "ambiguous"
        return None, module_name, "unresolved"

    module = index.module_by_import_name(module_name)
    if module is None:
        return None, module_name, "unresolved"

    if imported_symbol in module.symbols:
        symbol_candidates = {
            entity.id: entity for entity in module.symbols[imported_symbol]
        }
        if len(symbol_candidates) > 1:
            return None, module_name, "ambiguous"
        if symbol_candidates:
            return next(iter(symbol_candidates.values())), module_name, "resolved"

    # An explicit import in the module hides a submodule with the same name.
    reexported = _reexported_symbol(module, imported_symbol, index, visited)
    if reexported is not None:
        target, status = reexported
        return target, module_name, status

    submodule_name = (
        f"{module_name}.{imported_symbol}" if module_name else imported_symbol
    )
    submodule_candidates = {
        record.entity.id: record
        for record in index.by_import_name.get(submodule_name, ())
    }
    if len(submodule_candidates) > 1:
        return None, module_name, "ambiguous"
    submodule = index.module_by_import_name(submodule_name)
    if submodule is None:
        return None, module_name, "unresolved"
    return submodule.entity, module_name, "resolved"


def _binding_for_import(
    relationship: Relationship,
    target: CodeEntity | None,
    resolved_module_name: str | None,
    resolution_status: ResolutionStatus,
    index: _ModuleIndex,
) -> _ImportBinding:
    attributes = relationship.attributes
    imported_module = attributes.get("imported_module")
    imported_symbol = attributes.get("imported_symbol")
    alias = attributes.get("alias")
    alias_name = alias if isinstance(alias, str) else None

    if imported_symbol is None:
        module_name = imported_module if isinstance(imported_module, str) else None
        local_name = alias_name or (module_name.split(".")[0] if module_name else None)
        bound_module_name = (
            module_name
            if alias_name
            else (module_name.split(".")[0] if module_name else None)
        )
        return _ImportBinding(
            scope_entity_id=relationship.source_entity_id,
            local_name=local_name,
            kind="module",
            bound_module_name=bound_module_name,
            target_entity_id=target.id if target is not None else None,
            resolution_status=resolution_status,
            relationship=relationship,
        )

    if imported_symbol == "*":
        return _ImportBinding(
            scope_entity_id=relationship.source_entity_id,
            local_name=None,
            kind="wildcard",
            bound_module_name=resolved_module_name,
            target_entity_id=None,
            resolution_status=resolution_status,
            relationship=relationship,
        )

    symbol_name = imported_symbol if isinstance(imported_symbol, str) else None
    local_name = alias_name or (symbol_name.split(".")[0] if symbol_name else None)
    target_module_name = resolved_module_name
    kind: _ImportKind = "symbol"
    if target is not None and target.type == "module":
        target_module = next(
            (record for record in index.records if record.entity.id == target.id),
            None,
        )
        if target_module is not None:
            kind = "module"
            symbol_name = imported_symbol if isinstance(imported_symbol, str) else None
            requested_submodule = (
                f"{resolved_module_name}.{symbol_name}"
                if resolved_module_name and symbol_name
                else None
            )
            target_module_name = (
                requested_submodule
                if requested_submodule in target_module.import_names
                else target_module.import_name
            )

    return _ImportBinding(
        scope_entity_id=relationship.source_entity_id,
        local_name=local_name,
        kind=kind,
        bound_module_name=target_module_name,
        target_entity_id=target.id if target is not None else None,
        resolution_status=resolution_status,
        relationship=relationship,
    )


def _prepare_import_resolutions(
    extraction_results: tuple[ExtractionResult, ...],
    index: _ModuleIndex,
) -> tuple[dict[int, tuple[str | None, ResolutionStatus]], list[_ImportBinding]]:
    targets: dict[int, tuple[str | None, ResolutionStatus]] = {}
    bindings: list[_ImportBinding] = []
    for result in extraction_results:
        for relationship in result.relationships:
            if relationship.type != "IMPORTS":
                continue
            target, module_name, status = _resolve_import_target(
                relationship, index
            )
            targets[id(relationship)] = (
                target.id if target is not None else None,
                status,
            )
            bindings.append(
                _binding_for_import(
                    relationship,
                    target,
                    module_name,
                    status,
                    index,
                )
            )
    return targets, bindings


def _scope_symbol_table(entity: CodeEntity) -> dict[str, symtable.Symbol] | None:
    try:
        source = entity.source_range.decode("utf-8")
        root_table = symtable.symtable(source, entity.file_path, "exec")
    except (SyntaxError, UnicodeError, ValueError):
        return None

    if entity.type == "module":
        scope_table = root_table
    else:
        candidates = [
            child
            for child in root_table.get_children()
            if child.get_name() == entity.name and child.get_lineno() == 1
        ]
        if len(candidates) != 1:
            return None
        scope_table = candidates[0]

    return {
        name: scope_table.lookup(name)
        for name in scope_table.get_identifiers()
    }


def _scope_chain(
    scope_entity_id: str,
    entities_by_id: dict[str, CodeEntity],
) -> list[str]:
    chain: list[str] = []
    current_id: str | None = scope_entity_id
    visited: set[str] = set()
    while current_id is not None and current_id not in visited:
        visited.add(current_id)
        current = entities_by_id.get(current_id)
        if current is None:
            break
        chain.append(current_id)

        parent_id = current.attributes.get("parent_entity_id")
        if not isinstance(parent_id, str):
            break
        parent = entities_by_id.get(parent_id)
        if (
            parent is not None
            and parent.type == "class"
            and current.type in {"class", "function", "method"}
        ):
            parent_id = parent.attributes.get("parent_entity_id")
            if not isinstance(parent_id, str):
                break
        current_id = parent_id
    return chain


def _position_precedes_or_matches(
    relationship: Relationship,
    call: Relationship,
) -> bool:
    return (relationship.start_line, relationship.start_column) <= (
        call.start_line,
        call.start_column,
    )


def _visible_import(
    bindings: list[_ImportBinding],
    call: Relationship,
    *,
    include_future_bindings: bool = False,
) -> tuple[_ImportBinding | None, bool]:
    eligible = (
        bindings
        if include_future_bindings
        else [
            binding
            for binding in bindings
            if _position_precedes_or_matches(binding.relationship, call)
        ]
    )
    if not eligible:
        return None, False
    if include_future_bindings:
        identities = {
            (
                binding.kind,
                binding.bound_module_name,
                binding.target_entity_id,
                binding.resolution_status,
            )
            for binding in eligible
        }
        return (eligible[0], False) if len(identities) == 1 else (None, True)

    latest_position = max(
        (binding.relationship.start_line, binding.relationship.start_column)
        for binding in eligible
    )
    latest = [
        binding
        for binding in eligible
        if (binding.relationship.start_line, binding.relationship.start_column)
        == latest_position
    ]
    identities = {
        (
            binding.kind,
            binding.bound_module_name,
            binding.target_entity_id,
            binding.resolution_status,
        )
        for binding in latest
    }
    return (latest[0], False) if len(identities) == 1 else (None, True)


def _visible_definition(
    definitions: list[CodeEntity],
    call: Relationship,
    *,
    include_future_definitions: bool = False,
) -> tuple[CodeEntity | None, bool]:
    eligible = (
        definitions
        if include_future_definitions
        else [
            entity
            for entity in definitions
            if (entity.start_line, entity.start_column)
            <= (call.start_line, call.start_column)
        ]
    )
    if not eligible:
        return None, False
    if include_future_definitions:
        unique = {entity.id: entity for entity in eligible}
        if len(unique) > 1:
            return None, True
        return next(iter(unique.values())), False

    latest_position = max(
        (entity.start_line, entity.start_column) for entity in eligible
    )
    latest = [
        entity
        for entity in eligible
        if (entity.start_line, entity.start_column) == latest_position
    ]
    unique = {entity.id: entity for entity in latest}
    return (next(iter(unique.values())), False) if len(unique) == 1 else (None, False)


def _lookup_name(
    name: str,
    call: Relationship,
    index: _ModuleIndex,
    bindings_by_scope: dict[tuple[str, str], list[_ImportBinding]],
    wildcard_scopes: set[str],
    *,
    scope_entity_id: str | None = None,
) -> _ScopeLookup:
    lookup_scope_id = (
        scope_entity_id if scope_entity_id is not None else call.source_entity_id
    )
    scope_chain = _scope_chain(lookup_scope_id, index.entities_by_id)
    has_deferred_scope = any(
        index.entities_by_id[scope_id].type in {"function", "method"}
        for scope_id in scope_chain
        if scope_id in index.entities_by_id
    )

    for scope_id in scope_chain:
        symbols = index.scope_symbols.get(scope_id)
        if symbols is None:
            return _ScopeLookup(None, True)

        symbol = symbols.get(name)
        scope_entity = index.entities_by_id[scope_id]
        include_future_bindings = (
            scope_entity.type == "module" and has_deferred_scope
        )
        if (
            symbol is not None
            and scope_entity.type != "module"
            and (symbol.is_global() or symbol.is_free())
        ):
            continue

        imports = bindings_by_scope.get((scope_id, name), [])
        if symbol is not None and symbol.is_parameter():
            return _ScopeLookup(None, True)
        if symbol is not None and symbol.is_imported():
            if symbol.is_assigned():
                return _ScopeLookup(None, True)
            binding, ambiguous = _visible_import(
                imports,
                call,
                include_future_bindings=include_future_bindings,
            )
            return _ScopeLookup(binding, True, ambiguous)

        definitions = index.definitions_by_parent.get((scope_id, name), [])
        if symbol is not None and symbol.is_namespace():
            if imports:
                return _ScopeLookup(None, True)
            definition, ambiguous = _visible_definition(
                definitions,
                call,
                include_future_definitions=include_future_bindings,
            )
            return _ScopeLookup(definition, True, ambiguous)
        if symbol is not None and symbol.is_local():
            return _ScopeLookup(None, True)
        if imports:
            binding, ambiguous = _visible_import(
                imports,
                call,
                include_future_bindings=include_future_bindings,
            )
            return _ScopeLookup(binding, True, ambiguous)
        if definitions:
            definition, ambiguous = _visible_definition(
                definitions,
                call,
                include_future_definitions=include_future_bindings,
            )
            return _ScopeLookup(definition, True, ambiguous)
        if scope_id in wildcard_scopes:
            return _ScopeLookup(None, True)

    return _ScopeLookup(None, False)


def _method_receiver_target(
    call: Relationship,
    callable_name: str,
    index: _ModuleIndex,
    bases_by_class: dict[str, list[tuple[str | None, ResolutionStatus]]],
) -> tuple[CodeEntity | None, bool]:
    parts = callable_name.split(".")
    if len(parts) != 2 or not all(part.isidentifier() for part in parts):
        return None, False
    receiver_name, method_name = parts
    current_id: str | None = call.source_entity_id
    visited: set[str] = set()

    while current_id is not None and current_id not in visited:
        visited.add(current_id)
        current = index.entities_by_id.get(current_id)
        if current is None:
            return None, False
        symbols = index.scope_symbols.get(current_id)
        if symbols is None:
            return None, False
        receiver_symbol = symbols.get(receiver_name)

        if current.type == "method":
            decorators = current.attributes.get("decorators", [])
            if isinstance(decorators, list) and any(
                isinstance(decorator, dict)
                and decorator.get("name") == "staticmethod"
                for decorator in decorators
            ):
                return None, False

            parameters = current.attributes.get("parameters", [])
            first_parameter = (
                parameters[0].get("name")
                if isinstance(parameters, list)
                and parameters
                and isinstance(parameters[0], dict)
                else None
            )
            if (
                first_parameter != receiver_name
                or receiver_symbol is None
                or not receiver_symbol.is_parameter()
                or receiver_symbol.is_assigned()
            ):
                return None, False
            class_id = current.attributes.get("parent_entity_id")
            if not isinstance(class_id, str):
                return None, False
            target_id, ambiguous = _inherited_method_target(
                class_id,
                method_name,
                index,
                bases_by_class,
            )
            return (
                index.entities_by_id[target_id] if target_id is not None else None,
                ambiguous,
            )

        if receiver_symbol is not None:
            if receiver_symbol.is_free():
                pass
            else:
                return None, False

        parent_id = current.attributes.get("parent_entity_id")
        current_id = parent_id if isinstance(parent_id, str) else None
    return None, False


def _inherited_method_target(
    class_id: str,
    method_name: str,
    index: _ModuleIndex,
    bases_by_class: dict[str, list[tuple[str | None, ResolutionStatus]]],
) -> tuple[str | None, bool]:
    direct_methods = [
        entity
        for entity in index.definitions_by_parent.get((class_id, method_name), ())
        if entity.type == "method"
    ]
    direct_ids = {entity.id for entity in direct_methods}
    if len(direct_ids) > 1:
        return None, True
    if direct_ids:
        return next(iter(direct_ids)), False

    candidates: set[str] = set()
    unknown = False
    ambiguous = False
    # Every class is visited once and without recursion, so that neither long chains
    # nor many paths to the same base are a problem. The flag marks leaving a class.
    stack = [(class_id, False)]
    active: set[str] = set()
    finished: set[str] = set()
    while stack:
        current_class_id, is_leaving = stack.pop()
        if is_leaving:
            active.discard(current_class_id)
            finished.add(current_class_id)
            continue
        if current_class_id in active:
            unknown = True  # The classes inherit from each other.
            continue
        if current_class_id in finished:
            continue
        active.add(current_class_id)
        stack.append((current_class_id, True))
        for base_id, status in bases_by_class.get(current_class_id, ()):
            if status == "ambiguous":
                ambiguous = True
                continue
            if status != "resolved" or base_id is None:
                unknown = True
                continue
            base_ids = {
                entity.id
                for entity in index.definitions_by_parent.get((base_id, method_name), ())
                if entity.type == "method"
            }
            if len(base_ids) > 1:
                ambiguous = True
            elif base_ids:
                candidates.update(base_ids)
            else:
                stack.append((base_id, False))

    if ambiguous or len(candidates) > 1:
        return None, True
    if unknown or not candidates:
        return None, False
    return next(iter(candidates)), False


def _resolve_module_attribute_target(
    call: Relationship,
    callable_name: str,
    index: _ModuleIndex,
    bindings_by_scope: dict[tuple[str, str], list[_ImportBinding]],
    wildcard_scopes: set[str],
    *,
    scope_entity_id: str | None = None,
) -> tuple[CodeEntity | None, bool]:
    parts = callable_name.split(".")
    if len(parts) < 2 or not all(part.isidentifier() for part in parts):
        return None, False

    lookup = _lookup_name(
        parts[0],
        call,
        index,
        bindings_by_scope,
        wildcard_scopes,
        scope_entity_id=scope_entity_id,
    )
    if lookup.ambiguous:
        return None, True
    if not isinstance(lookup.value, _ImportBinding):
        return None, False
    binding = lookup.value
    if binding.resolution_status == "ambiguous":
        return None, True
    if binding.kind != "module" or binding.bound_module_name is None:
        return None, False

    module_parts = binding.bound_module_name.split(".") + parts[1:]
    if len(module_parts) < 2:
        return None, False
    module_name = ".".join(module_parts[:-1])
    module_candidates = {
        record.entity.id
        for record in index.by_import_name.get(module_name, ())
    }
    if len(module_candidates) > 1:
        return None, True
    module = index.module_by_import_name(module_name)
    if module is None:
        return None, False

    symbol_name = module_parts[-1]
    if symbol_name in module.symbols:
        symbol_candidates = {
            entity.id: entity for entity in module.symbols[symbol_name]
        }
        if len(symbol_candidates) > 1:
            return None, True
        target = next(iter(symbol_candidates.values()), None)
        return (target, False)
    reexported = _reexported_symbol(module, symbol_name, index, frozenset())
    if reexported is not None:
        target, status = reexported
        return target, status == "ambiguous"
    submodule_name = f"{module_name}.{symbol_name}"
    submodule_candidates = {
        record.entity.id
        for record in index.by_import_name.get(submodule_name, ())
    }
    if len(submodule_candidates) > 1:
        return None, True
    submodule = index.module_by_import_name(submodule_name)
    return (submodule.entity, False) if submodule is not None else (None, False)


def _resolve_inheritance_target(
    relationship: Relationship,
    index: _ModuleIndex,
    bindings_by_scope: dict[tuple[str, str], list[_ImportBinding]],
    wildcard_scopes: set[str],
) -> tuple[str | None, ResolutionStatus]:
    base_name = relationship.attributes.get("base_name")
    derived = index.entities_by_id.get(relationship.source_entity_id)
    parent_scope_id = (
        derived.attributes.get("parent_entity_id") if derived is not None else None
    )
    if not isinstance(base_name, str) or not isinstance(parent_scope_id, str):
        return None, "unresolved"

    if "." in base_name:
        target, ambiguous = _resolve_module_attribute_target(
            relationship,
            base_name,
            index,
            bindings_by_scope,
            wildcard_scopes,
            scope_entity_id=parent_scope_id,
        )
        if ambiguous:
            return None, "ambiguous"
        if target is not None and target.type == "class":
            return target.id, "resolved"
        return None, "unresolved"

    lookup = _lookup_name(
        base_name,
        relationship,
        index,
        bindings_by_scope,
        wildcard_scopes,
        scope_entity_id=parent_scope_id,
    )
    if lookup.ambiguous:
        return None, "ambiguous"
    if isinstance(lookup.value, CodeEntity):
        if lookup.value.type == "class":
            return lookup.value.id, "resolved"
        return None, "unresolved"
    if isinstance(lookup.value, _ImportBinding):
        if lookup.value.resolution_status == "ambiguous":
            return None, "ambiguous"
        target_id = lookup.value.target_entity_id
        target = index.entities_by_id.get(target_id) if target_id is not None else None
        if target is not None and target.type == "class":
            return target.id, "resolved"
    return None, "unresolved"


def _resolve_call_target(
    call: Relationship,
    index: _ModuleIndex,
    bindings_by_scope: dict[tuple[str, str], list[_ImportBinding]],
    wildcard_scopes: set[str],
    bases_by_class: dict[str, list[tuple[str | None, ResolutionStatus]]],
) -> tuple[str | None, ResolutionStatus]:
    attributes = call.attributes
    callable_name = attributes.get("callable_name")
    call_category = attributes.get("call_category")
    if not isinstance(callable_name, str) or call_category == "dynamic":
        return None, "unresolved"
    if callable_name in {"__import__", "importlib.import_module"}:
        return None, "unresolved"

    if "." in callable_name:
        target, ambiguous = _resolve_module_attribute_target(
            call,
            callable_name,
            index,
            bindings_by_scope,
            wildcard_scopes,
        )
        if target is not None:
            return target.id, "resolved"
        if ambiguous:
            return None, "ambiguous"
        target, ambiguous = _method_receiver_target(
            call,
            callable_name,
            index,
            bases_by_class,
        )
        if target is not None:
            return target.id, "resolved"
        return None, "ambiguous" if ambiguous else "unresolved"

    lookup = _lookup_name(
        callable_name,
        call,
        index,
        bindings_by_scope,
        wildcard_scopes,
    )
    if lookup.ambiguous:
        return None, "ambiguous"
    if isinstance(lookup.value, CodeEntity):
        return lookup.value.id, "resolved"
    if isinstance(lookup.value, _ImportBinding):
        if lookup.value.resolution_status == "ambiguous":
            return None, "ambiguous"
        if lookup.value.target_entity_id is not None:
            return lookup.value.target_entity_id, "resolved"
    return None, "unresolved"


def _index_import_bindings(
    bindings: list[_ImportBinding],
) -> tuple[dict[tuple[str, str], list[_ImportBinding]], set[str]]:
    bindings_by_scope: dict[tuple[str, str], list[_ImportBinding]] = defaultdict(list)
    wildcard_scopes: set[str] = set()
    for binding in bindings:
        if binding.kind == "wildcard":
            wildcard_scopes.add(binding.scope_entity_id)
        elif binding.local_name is not None:
            bindings_by_scope[(binding.scope_entity_id, binding.local_name)].append(
                binding
            )
    return bindings_by_scope, wildcard_scopes


def _prepare_scope_symbols(index: _ModuleIndex) -> None:
    for entity_id, entity in index.scope_entities.items():
        index.scope_symbols[entity_id] = _scope_symbol_table(entity)


def _prepare_call_resolutions(
    extraction_results: tuple[ExtractionResult, ...],
    index: _ModuleIndex,
    bindings: list[_ImportBinding],
    inheritance_targets: dict[int, tuple[str | None, ResolutionStatus]],
) -> dict[int, tuple[str | None, ResolutionStatus]]:
    bindings_by_scope, wildcard_scopes = _index_import_bindings(bindings)
    _prepare_scope_symbols(index)
    bases_by_class: dict[str, list[tuple[str | None, ResolutionStatus]]] = defaultdict(list)
    for result in extraction_results:
        for relationship in result.relationships:
            if relationship.type == "INHERITS":
                bases_by_class[relationship.source_entity_id].append(
                    inheritance_targets.get(id(relationship), (None, "unresolved"))
                )

    targets: dict[int, tuple[str | None, ResolutionStatus]] = {}
    for result in extraction_results:
        for relationship in result.relationships:
            if relationship.type == "CALLS":
                targets[id(relationship)] = _resolve_call_target(
                    relationship,
                    index,
                    bindings_by_scope,
                    wildcard_scopes,
                    bases_by_class,
                )
    return targets


def _prepare_inheritance_resolutions(
    extraction_results: tuple[ExtractionResult, ...],
    index: _ModuleIndex,
    bindings: list[_ImportBinding],
) -> dict[int, tuple[str | None, ResolutionStatus]]:
    bindings_by_scope, wildcard_scopes = _index_import_bindings(bindings)
    _prepare_scope_symbols(index)
    targets: dict[int, tuple[str | None, ResolutionStatus]] = {}
    for result in extraction_results:
        for relationship in result.relationships:
            if relationship.type == "INHERITS":
                targets[id(relationship)] = _resolve_inheritance_target(
                    relationship,
                    index,
                    bindings_by_scope,
                    wildcard_scopes,
                )
    return targets


def resolve_cross_file_relationships(
    extraction_results: Iterable[ExtractionResult],
) -> tuple[ExtractionResult, ...]:
    """Resolve unambiguous Python imports, calls, and inheritance relationships.

    The returned tuple has the same order and entities as the input. Import,
    call, and inheritance targets are resolved only when a unique
    repository-local entity of the appropriate type can be established. Other
    relationship types and their IDs are preserved.
    """
    results = tuple(extraction_results)
    index = _ModuleIndex(results)
    import_targets, import_bindings = _prepare_import_resolutions(results, index)
    inheritance_targets = _prepare_inheritance_resolutions(
        results, index, import_bindings
    )
    call_targets = _prepare_call_resolutions(
        results, index, import_bindings, inheritance_targets
    )
    valid_entity_ids = set(index.entities_by_id)
    updated_results: list[ExtractionResult] = []

    for result in results:
        updated_relationships: list[Relationship] = []
        seen_ids: set[str] = set()
        for relationship in result.relationships:
            if relationship.type == "IMPORTS":
                target_entity_id, status = import_targets.get(
                    id(relationship),
                    (None, "unresolved"),
                )
                updated = _with_resolution(relationship, target_entity_id, status)
            elif relationship.type == "CALLS":
                target_entity_id, status = call_targets.get(
                    id(relationship),
                    (None, "unresolved"),
                )
                updated = _with_resolution(relationship, target_entity_id, status)
            elif relationship.type == "INHERITS":
                target_entity_id, status = inheritance_targets.get(
                    id(relationship),
                    (None, "unresolved"),
                )
                updated = _with_resolution(relationship, target_entity_id, status)
            elif (
                relationship.resolution_status == "resolved"
                and relationship.target_entity_id not in valid_entity_ids
            ):
                updated = _with_resolution(relationship, None)
            elif relationship.resolution_status in {"unresolved", "ambiguous"}:
                updated = _with_resolution(
                    relationship,
                    None,
                    relationship.resolution_status,
                )
            else:
                updated = relationship

            if updated.id not in seen_ids:
                seen_ids.add(updated.id)
                updated_relationships.append(updated)
        updated_results.append(
            replace(result, relationships=tuple(updated_relationships))
        )

    return tuple(updated_results)
