"""Resolves imports, base types and calls between files, for all languages but Python.

A link is only made if the code allows one answer. Names are looked up from the
innermost scope outwards, and the search stops at the first place that has the name.
If that place cannot be seen, for example a base class from a library, the reference
stays unresolved instead of being matched to something else with the same name.

Subclasses add what differs: how imports find files, and which names are visible
without being imported.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

from extraction.ast_extractor import (
    CodeEntity,
    ExtractionResult,
    Relationship,
    ResolutionStatus,
)
from extraction.cross_file_resolver import _with_resolution
from extraction.languages.base import Project

_CALLABLE = {"function", "method"}
# Where members come from first. Everything else, such as interfaces, comes last.
_BASE_ORDER = {"mixin": 0, "extends": 1}
_OWN_TYPE = {"Self", "self", "this", "static"}


@dataclass(frozen=True)
class Package:
    """A namespace, package or module that is a name but not one entity."""

    name: str


Symbol = CodeEntity | Package
# None: the name was not found, so keep looking. Empty: it exists but is not visible
# here, so stop. More than one: candidates.
Found = tuple[Symbol, ...] | None
HIDDEN: tuple[Symbol, ...] = ()


@dataclass
class SourceFile:
    path: str
    result: ExtractionResult
    module: CodeEntity
    # Names that the file's imports introduce.
    bindings: dict[str, Found] = field(default_factory=dict)
    # Packages whose names are all visible, as from "import a.b.*".
    open_packages: list[str] = field(default_factory=list)

    @property
    def language(self) -> str:
        return self.result.parse_status.language

    @property
    def package(self) -> str:
        return str(self.module.attributes.get("full_name") or "")


@dataclass(frozen=True)
class ImportLink:
    """Where an import leads. ``external`` names a module outside the repository."""

    targets: tuple[CodeEntity, ...] = ()
    external: str | None = None
    ambiguous: bool = False


def full_name(entity: CodeEntity) -> str:
    return str(entity.attributes.get("full_name") or "")


def lookup_name(entity: CodeEntity) -> str:
    return str(entity.attributes.get("lookup_name") or entity.name)


def unique(entities: Iterable[Symbol]) -> tuple[Symbol, ...]:
    return tuple(
        {item.id if isinstance(item, CodeEntity) else item: item for item in entities}.values()
    )


def _key(classes: Iterable[Symbol]) -> tuple[str, ...]:
    return tuple(item.id for item in classes if isinstance(item, CodeEntity))


class Linker:
    """Links the files of one group of languages."""

    # Methods can be called without "this.".
    implicit_this = False
    # "Cart()" creates an object, so a capitalized call can name a type.
    calls_create_objects = False
    # Overloads exist, and a call with the wrong number of arguments cannot match.
    checks_arguments = False
    # Code outside the tests cannot use code from the tests.
    separates_tests = False
    # Name of the ecosystem that external modules belong to.
    ecosystem = ""

    def __init__(self, results: Mapping[str, ExtractionResult], project: Project) -> None:
        self.project = project
        self.files = {
            path: SourceFile(path, result, result.entities[0])
            for path, result in results.items()
        }
        self.entities: dict[str, CodeEntity] = {}
        self.file_of: dict[str, SourceFile] = {}
        self.by_full_name: dict[str, list[CodeEntity]] = defaultdict(list)
        self.children: dict[str, dict[str, list[CodeEntity]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self.packages: set[str] = set()
        self.extensions: dict[str, list[CodeEntity]] = defaultdict(list)
        self._depth = 0
        self.bases: dict[str, list[tuple[str, Found]]] = defaultdict(list)
        # Name -> type -> member, kept once all base types are known.
        self._bases_are_known = False
        self._members: dict[str, dict[tuple[str, ...], Found]] = defaultdict(dict)
        # The types of methods that are written away from their type.
        self.owners: dict[str, tuple[CodeEntity, ...]] = {}
        for file in self.files.values():
            for entity in file.result.entities:
                self.entities[entity.id] = entity
                self.file_of[entity.id] = file
                if entity.type == "module":
                    continue
                self.by_full_name[full_name(entity)].append(entity)
                if "extends_type" in entity.attributes:
                    self.extensions[entity.name].append(entity)
                parent = entity.attributes.get("parent_entity_id")
                if isinstance(parent, str) and "owner" not in entity.attributes:
                    self.children[parent][lookup_name(entity)].append(entity)
                around = full_name(entity)
                if owner := entity.attributes.get("owner"):
                    # The owner is a type, even if it is not in this repository.
                    around = around.removesuffix(f"{owner}.{lookup_name(entity)}").rstrip(".")
                    self._add_package(around)
                else:
                    self._add_package(around.rpartition(".")[0])
            self._add_package(file.package)

    def _add_package(self, name: str) -> None:
        while name and name not in self.packages:
            self.packages.add(name)
            name = name.rpartition(".")[0]

    # Differences between languages

    def link_import(self, file: SourceFile, item: Relationship) -> ImportLink:
        """Resolve one import and add the names it introduces to ``file.bindings``."""
        raise NotImplementedError

    def visible(self, file: SourceFile, entity: CodeEntity, name: str) -> Found:
        """Look up a name that is visible in the file without being imported."""
        return None

    def module_member(self, module: CodeEntity, name: str) -> Found:
        """Look up a name that a file offers to others."""
        return self.children[module.id].get(name) or None

    def choose(self, file: SourceFile, found: tuple[Symbol, ...]) -> tuple[Symbol, ...]:
        """Drop candidates that cannot be meant, such as copies in another project."""
        return found

    def is_standard_library(self, module: str) -> bool | None:
        """Say whether an external module is part of the language, if that is known."""
        return None

    def sees_extension(self, file: SourceFile, extension: CodeEntity) -> bool:
        """Say whether a function that extends a type can be called in the file."""
        return False

    # Lookup

    def namespace_of(self, entity: CodeEntity) -> str:
        """Return the namespace or package that the entity is written in."""
        while entity.type != "module":
            parent = self.entities[str(entity.attributes["parent_entity_id"])]
            if parent.type == "module":
                path = f"{entity.attributes.get('owner', '')}.{lookup_name(entity)}".lstrip(".")
                return full_name(entity).removesuffix(path).rstrip(".")
            entity = parent
        return full_name(entity)

    def ancestors(self, classes: Iterable[Symbol]) -> list[CodeEntity]:
        """Return the types and all their known base types, nearest first."""
        found: dict[str, CodeEntity] = {}
        queue = list(classes)
        while queue:
            item = queue.pop(0)
            if isinstance(item, CodeEntity) and item.type == "class" and item.id not in found:
                found[item.id] = item
                for _, targets in self.bases[item.id]:
                    queue.extend(targets or ())
        return list(found.values())

    def extension_methods(
        self, file: SourceFile, classes: Iterable[Symbol], name: str
    ) -> tuple[CodeEntity, ...]:
        """Return the visible functions that add ``name`` to a type from outside it."""
        found = [item for item in self.extensions.get(name, ()) if self.sees_extension(file, item)]
        if not found:
            return ()
        types = {item.id for item in self.ancestors(classes)}
        return tuple(
            item
            for item in found
            for extended in self.resolve_type(
                self.file_of[item.id], item, str(item.attributes["extends_type"])
            )[:1]
            if extended.id in types
        )

    def in_package(self, package: str, name: str) -> Found:
        """Look up a direct member of a package or type by its full name."""
        path = f"{package}.{name}" if package else name
        if found := self.by_full_name.get(path):
            return tuple(found)
        return (Package(path),) if path in self.packages else None

    def enclosing_classes(self, entity: CodeEntity | None) -> list[tuple[CodeEntity, ...]]:
        """Return the types around an entity, innermost first, with all their parts."""
        found = []
        while entity is not None:
            if entity.type == "class":
                found.append(self.parts_of(entity))
            elif "owner" in entity.attributes:
                owner = self.by_full_name.get(full_name(entity).rpartition(".")[0], ())
                classes = self.owners.get(entity.id) or tuple(
                    item for item in owner if item.type == "class"
                )
                if classes := self.choose(self.file_of[entity.id], classes):
                    found.append(classes)
            parent = entity.attributes.get("parent_entity_id")
            entity = self.entities.get(parent) if isinstance(parent, str) else None
            if entity is not None and found and entity in found[-1]:
                parent = entity.attributes.get("parent_entity_id")
                entity = self.entities.get(parent) if isinstance(parent, str) else None
        return found

    def parts_of(self, entity: CodeEntity) -> tuple[CodeEntity, ...]:
        """Return a type and its other parts, such as a C# partial class."""
        return (entity,)

    def is_one_type(self, candidates: list[CodeEntity]) -> bool:
        """Say whether all candidates are parts of the same type."""
        if any(item.type != "class" for item in candidates):
            return False
        parts = {item.id for item in self.parts_of(candidates[0])}
        return parts.issuperset(item.id for item in candidates)

    def own_members(self, classes: tuple[CodeEntity, ...], name: str) -> tuple[Symbol, ...]:
        """Return the members that a type declares itself."""
        own = [
            child
            for full in dict.fromkeys(full_name(item) for item in classes)
            for child in self.by_full_name.get(f"{full}.{name}", ())
        ]
        return self.choose(self.file_of[classes[0].id], tuple(own)) if own else ()

    def missing_member(self, classes: Iterable[CodeEntity]) -> Found:
        """Return the result for a member that no known type has."""
        return None

    def member(
        self, classes: Iterable[Symbol], name: str, *, inherited_only: bool = False
    ) -> Found:
        """Look up a member of a type, then of its base types."""
        start = tuple(item for item in classes if isinstance(item, CodeEntity))
        if not start:
            return None
        if not inherited_only and (own := self.own_members(start, name)):
            return own
        # Every type is looked at once, bases first, so that neither long chains nor
        # many paths to the same base are a problem.
        found = self._members[name] if self._bases_are_known else {}
        first = _key(start)
        if inherited_only:
            first = ("inherited", *first)
        stack = [(first, start, False)]
        active: set[tuple[str, ...]] = set()
        while stack:
            key, current, is_ready = stack.pop()
            if is_ready:
                active.discard(key)
                found[key] = self._inherited(current, found)
                if found[key] is None:
                    found[key] = self.missing_member(current)
                continue
            if key in found or key in active:
                continue
            if key != first and (own := self.own_members(current, name)):
                found[key] = own
                continue
            active.add(key)
            stack.append((key, current, True))
            for item in current:
                for _, targets in self.bases[item.id]:
                    bases = tuple(base for base in targets or () if isinstance(base, CodeEntity))
                    if bases:
                        stack.append((_key(bases), bases, False))
        return found[first]

    def _inherited(
        self, classes: tuple[CodeEntity, ...], found: Mapping[tuple[str, ...], Found]
    ) -> Found:
        """Choose between what the direct bases have, which is already in ``found``."""
        # A class method wins over an interface method with the same name.
        for order in range(3):
            hidden = False
            candidates: list[Symbol] = []
            for item in classes:
                for kind, targets in self.bases[item.id]:
                    if _BASE_ORDER.get(kind, 2) != order:
                        continue
                    if not targets:
                        hidden = True
                        continue
                    # It is missing if the types extend each other in a circle.
                    result = found.get(_key(targets))
                    if result is not None:
                        hidden |= not result
                        candidates.extend(result)
            # If an unknown base type had the same member, the code would not compile.
            # Mixins are different: the last one wins.
            if candidates and not (hidden and order == 0):
                return unique(candidates)
            if hidden:
                return HIDDEN
        return None

    def lookup(
        self, file: SourceFile, entity: CodeEntity, name: str, outside: bool = False
    ) -> Found:
        """Look up a type, namespace or function by its first name.

        With ``outside``, the names inside the entity itself are not used.
        """
        scope: CodeEntity | None = entity
        if outside:
            scope = self.entities[str(entity.attributes["parent_entity_id"])]
        while scope is not None:
            nested = self.children[scope.id].get(name)
            if nested and scope.type != "class":
                return tuple(nested)
            if nested and (types := [item for item in nested if item.type == "class"]):
                return tuple(types)
            if scope.type == "class" and lookup_name(scope) == name:
                return (scope,)
            parent = scope.attributes.get("parent_entity_id")
            scope = self.entities.get(parent) if isinstance(parent, str) else None
        if name in file.bindings:
            return file.bindings[name]
        if (found := self.visible(file, entity, name)) is not None:
            return self.choose(file, found)
        candidates: list[Symbol] = []
        for package in file.open_packages:
            candidates.extend(self.in_package(package, name) or ())
        return self.choose(file, unique(candidates)) if candidates else None

    def descend(self, symbols: tuple[Symbol, ...], name: str) -> Found:
        """Look up ``name`` inside a namespace, file or type."""
        found: list[Symbol] = []
        for symbol in symbols:
            if isinstance(symbol, Package):
                result = self.in_package(symbol.name, name)
            elif symbol.type == "module":
                result = self.module_member(symbol, name)
            elif symbol.type == "class":
                result = self.member([symbol], name)
            else:
                result = None
            if result is not None and not result:
                return HIDDEN
            found.extend(result or ())
        return unique(found) or None

    def resolve_name(
        self, file: SourceFile, entity: CodeEntity, path: list[str], outside: bool = False
    ) -> Found:
        """Resolve a dotted name that does not involve a value, such as a type."""
        found = self.lookup(file, entity, path[0], outside)
        for part in path[1:]:
            if not found:
                return found
            found = self.descend(found, part)
        return self.choose(file, found) if found else found

    def resolve_type(
        self, file: SourceFile, entity: CodeEntity, name: str | None
    ) -> tuple[CodeEntity, ...]:
        """Return the parts of one type, or nothing if it is unknown or ambiguous."""
        if not name:
            return ()
        if name.startswith("="):
            return self.result_type(file, entity, name[1:])
        if name in _OWN_TYPE:
            enclosing = self.enclosing_classes(entity)
            return enclosing[0] if enclosing else ()
        found = self.resolve_name(file, entity, name.split(".")) or ()
        classes = [item for item in found if isinstance(item, CodeEntity) and item.type == "class"]
        if len(classes) == 1:
            return self.parts_of(classes[0])
        if classes and self.is_one_type(classes):
            return self.parts_of(classes[0])
        return ()

    def result_type(
        self, file: SourceFile, entity: CodeEntity, path: str
    ) -> tuple[CodeEntity, ...]:
        """Return the type that a call of ``path`` gives."""
        if self._depth > 4:
            return ()  # Types that are defined through each other.
        self._depth += 1
        try:
            found = self.call_candidates(file, entity, path, False, None, "call") or ()
            targets = self.narrow(
                file,
                [
                    item
                    for item in self.choose(file, unique(found))
                    if isinstance(item, CodeEntity)
                ],
            )
            results = []
            for target in targets[:10]:
                if target.type == "class":
                    results.append(self.parts_of(target))
                else:
                    returns = target.attributes.get("returns")
                    results.append(
                        self.resolve_type(self.file_of[target.id], target, returns)
                    )
            # Overloads are fine if they all return the same type.
            if not results or any(item != results[0] for item in results):
                return ()
            return results[0]
        finally:
            self._depth -= 1

    def field_type(self, classes: tuple[CodeEntity, ...], name: str) -> tuple[CodeEntity, ...] | None:
        """Return the type of a field, or None if there is no such field."""
        for item in self.ancestors(classes):
            declared = item.attributes.get("field_types") or {}
            if name in declared:
                return self.resolve_type(self.file_of[item.id], item, declared[name])
        return None

    # Calls

    def receiver(
        self,
        file: SourceFile,
        entity: CodeEntity,
        path: list[str],
        is_local: bool,
        local_type: str | None,
    ) -> tuple[Found, bool]:
        """Resolve what a member is called on, and whether only bases should be used."""
        enclosing = self.enclosing_classes(entity)
        inherited_only = False
        head, rest = path[0], path[1:]
        found: Found
        if head in {"this", "super", "Self"}:
            if not enclosing:
                return None, False
            found = enclosing[0]
            inherited_only = head == "super"
        elif is_local:
            found = self.resolve_type(file, entity, local_type)
        else:
            found = None
            if self.implicit_this:
                for classes in enclosing:
                    if (found := self.field_type(classes, head)) is not None:
                        break
            if found is None:
                found = self.lookup(file, entity, head)
        for part in rest:
            if not found:
                return found, False
            classes = tuple(
                symbol
                for symbol in found
                if isinstance(symbol, CodeEntity) and symbol.type == "class"
            )
            declared = self.field_type(classes, part) if classes else None
            found = declared if declared is not None else self.descend(found, part)
            inherited_only = False
        return found, inherited_only

    def call_candidates(
        self,
        file: SourceFile,
        entity: CodeEntity,
        target_path: str,
        is_local: bool,
        local_type: str | None,
        category: str,
    ) -> Found:
        path = target_path.split(".")
        name = path[-1]
        if category == "constructor" and path[0] in _OWN_TYPE:
            return self.resolve_type(file, entity, target_path)
        if category == "constructor":
            return tuple(
                symbol
                for symbol in self.resolve_name(file, entity, path) or ()
                if isinstance(symbol, CodeEntity) and symbol.type != "module"
            )
        if len(path) > 1:
            found, inherited_only = self.receiver(
                file, entity, path[:-1], is_local, local_type
            )
            if not found:
                return found
            if inherited_only:
                return self.member(found, name, inherited_only=True)
            members = self.descend(found, name)
            return members or self.extension_methods(file, found, name) or members

        if name in {"this", "super", "Self"} or is_local:
            return HIDDEN
        may_be_type = self.calls_create_objects and name[:1].isupper()
        scope: CodeEntity | None = entity
        while scope is not None and scope.type in _CALLABLE:
            if nested := self.children[scope.id].get(name):
                return tuple(nested)
            parent = scope.attributes.get("parent_entity_id")
            scope = self.entities.get(parent) if isinstance(parent, str) else None
        if self.implicit_this:
            for classes in self.enclosing_classes(entity):
                found = self.member(classes, name)
                if found == HIDDEN and file.bindings.get(name):
                    break  # Imported by name, so it is not from an unknown base type.
                if found or (found is not None and not may_be_type):
                    return found
        return self.lookup(file, entity, name)

    def _can_use(self, file: SourceFile, target: CodeEntity) -> bool:
        return (
            not self.separates_tests
            or bool(file.module.attributes.get("is_test_code"))
            or not self.file_of[target.id].module.attributes.get("is_test_code")
        )

    def matches(self, candidate: Symbol, attributes: Mapping[str, object]) -> bool:
        """Say whether the arguments of a call can belong to the candidate."""
        count = attributes.get("argument_count")
        if (
            not self.checks_arguments
            or count is None
            or not isinstance(candidate, CodeEntity)
            or candidate.type not in _CALLABLE
        ):
            return True
        parameters = candidate.attributes["parameters"]
        required = sum(
            not (item.get("is_optional") or item.get("is_receiver")) for item in parameters
        )
        variadic = any(item["kind"] == "var_positional" for item in parameters)
        return required <= count and (variadic or count <= len(parameters))

    def resolve_call(
        self, file: SourceFile, entity: CodeEntity, item: Relationship
    ) -> tuple[CodeEntity | None, ResolutionStatus]:
        attributes = item.attributes
        if attributes.get("target_path") is None:
            return None, "unresolved"
        found = self.call_candidates(
            file,
            entity,
            str(attributes["target_path"]),
            bool(attributes["is_local"]),
            attributes.get("local_type"),
            str(attributes["call_category"]),
        )
        return self.choose_call(file, found, attributes)

    def choose_call(
        self, file: SourceFile, found: Found, attributes: Mapping[str, object]
    ) -> tuple[CodeEntity | None, ResolutionStatus]:
        """Return the one candidate that a call can mean, if there is only one."""
        candidates = [
            symbol
            for symbol in self.choose(file, unique(found or ()))
            if isinstance(symbol, CodeEntity)
            and symbol.type != "module"
            and self._can_use(file, symbol)
            and self.matches(symbol, attributes)
        ]
        return self.one(self.narrow(file, candidates))

    def narrow(self, file: SourceFile, candidates: list[CodeEntity]) -> list[CodeEntity]:
        """Choose between functions that all fit a call."""
        return candidates

    def one(self, candidates: list[CodeEntity]) -> tuple[CodeEntity | None, ResolutionStatus]:
        if len(candidates) == 1:
            return candidates[0], "resolved"
        if candidates and self.is_one_type(candidates):
            return candidates[0], "resolved"
        return None, "ambiguous" if candidates else "unresolved"

    # Result

    def link(self) -> dict[str, ExtractionResult]:
        updated: dict[str, list[Relationship]] = {}
        for file in self.files.values():
            updated[file.path] = []
            for item in file.result.relationships:
                if item.type == "IMPORTS":
                    updated[file.path].extend(self._linked_import(file, item))
        self.after_imports()

        inherits: dict[str, Relationship] = {}
        self._link_bases(inherits)
        self._bases_are_known = True

        for file in self.files.values():
            for item in file.result.relationships:
                source = self.entities[item.source_entity_id]
                if item.type == "CALLS":
                    updated[file.path].append(
                        _linked(item, *self.resolve_call(file, source, item))
                    )
                elif item.type == "INHERITS":
                    if item.id in inherits:
                        updated[file.path].append(inherits[item.id])
                elif item.type == "CONTAINS":
                    updated[file.path].append(item)
        return {
            path: replace(
                self.files[path].result,
                relationships=tuple(
                    sorted(
                        {item.id: item for item in items}.values(),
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
            )
            for path, items in updated.items()
        }

    def after_imports(self) -> None:
        """Run when the names that every file imports are known."""

    def _link_bases(self, inherits: dict[str, Relationship]) -> None:
        for file in self.files.values():
            for item in file.result.relationships:
                if item.type != "INHERITS":
                    continue
                source = self.entities[item.source_entity_id]
                scope, outside, changed = source, True, False
                if owner := item.attributes.get("owner"):
                    # The type is in another file than this statement about it.
                    types = self.resolve_type(file, source, str(owner))
                    if not types:
                        continue
                    source, outside, changed = types[0], False, True
                    item = replace(item, source_entity_id=source.id)
                path = str(item.attributes["base_name"]).split(".")
                if item.attributes.get("is_absolute"):
                    path = ["global", *path]
                # A class is not its own base, even if the names are the same.
                found = self.resolve_name(file, scope, path, outside) or ()
                candidates = [
                    symbol
                    for symbol in found
                    if isinstance(symbol, CodeEntity)
                    and symbol.type == "class"
                    and symbol.id != source.id
                ]
                target, status = self.one(candidates)
                inherits[item.id] = _linked(item, target, status, changed)
                kind = str(item.attributes["inheritance_kind"])
                self.bases[source.id].append(
                    (kind, self.parts_of(target) if target is not None else HIDDEN)
                )

    def _linked_import(self, file: SourceFile, item: Relationship) -> list[Relationship]:
        found = self.link_import(file, item)
        if found.targets:
            # An import of a package with several files leads to each of them.
            return [_linked(item, target, "resolved") for target in unique(found.targets)]
        if found.external is not None:
            item = replace(
                item,
                attributes={
                    **item.attributes,
                    "external_module": found.external,
                    "ecosystem": self.ecosystem,
                    "is_standard_library": self.is_standard_library(found.external),
                },
            )
            return [_linked(item, None, "unresolved", changed=True)]
        return [_linked(item, None, "ambiguous" if found.ambiguous else "unresolved")]


def _linked(
    item: Relationship,
    target: CodeEntity | None,
    status: ResolutionStatus,
    changed: bool = False,
) -> Relationship:
    if changed:
        # The ID covers the attributes, so make it again.
        item = replace(item, resolution_status="ambiguous")
    return _with_resolution(item, target.id if target is not None else None, status)
