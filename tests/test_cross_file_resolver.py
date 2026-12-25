"""Tests for repository-level Python import and call resolution."""

import json
from pathlib import Path, PurePosixPath

from extraction.ast_extractor import ExtractionResult, extract_code_entities
from extraction.cross_file_resolver import resolve_cross_file_relationships
from ingestion.parser import parse_source


def _extract_repository(
    root: Path,
    files: dict[str, str],
) -> tuple[ExtractionResult, ...]:
    results = []
    for relative_path, source in sorted(files.items()):
        file_path = root.joinpath(*PurePosixPath(relative_path).parts)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(source.encode("utf-8"))
        results.append(
            extract_code_entities(
                parse_source(file_path.read_bytes()),
                relative_path,
            )
        )
    return tuple(results)


def _resolve(
    root: Path,
    files: dict[str, str],
) -> tuple[ExtractionResult, ...]:
    return resolve_cross_file_relationships(_extract_repository(root, files))


def _result_for(
    results: tuple[ExtractionResult, ...], file_path: str
) -> ExtractionResult:
    return next(
        result
        for result in results
        if result.entities[0].file_path == file_path
    )


def _module(results: tuple[ExtractionResult, ...], file_path: str):
    result = _result_for(results, file_path)
    return next(entity for entity in result.entities if entity.type == "module")


def _entity(
    results: tuple[ExtractionResult, ...],
    file_path: str,
    entity_type: str,
    name: str,
):
    result = _result_for(results, file_path)
    return next(
        entity
        for entity in result.entities
        if entity.type == entity_type and entity.name == name
    )


def _relationships(
    results: tuple[ExtractionResult, ...],
    file_path: str,
    relationship_type: str,
):
    return [
        relationship
        for relationship in _result_for(results, file_path).relationships
        if relationship.type == relationship_type
    ]


def _relationship_for(
    results: tuple[ExtractionResult, ...],
    file_path: str,
    relationship_type: str,
    **attributes: object,
):
    return next(
        relationship
        for relationship in _relationships(results, file_path, relationship_type)
        if all(relationship.attributes.get(key) == value for key, value in attributes.items())
    )


def test_resolves_direct_module_import(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "helpers.py": "def calculate():\n    return 1\n",
            "main.py": "import helpers\nhelpers.calculate()\n",
        },
    )

    imported_module = _relationship_for(
        results,
        "main.py",
        "IMPORTS",
        imported_module="helpers",
    )
    assert imported_module.target_entity_id == _module(results, "helpers.py").id
    assert imported_module.resolution_status == "resolved"
    call = _relationship_for(
        results, "main.py", "CALLS", callable_name="helpers.calculate"
    )
    assert call.target_entity_id == _entity(
        results, "helpers.py", "function", "calculate"
    ).id


def test_resolves_aliased_module_import_and_module_qualified_call(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "helpers.py": "def calculate_total(price, tax):\n    return price + tax\n",
            "main.py": "import helpers as h\nresult = h.calculate_total(100, 10)\n",
        },
    )

    module_import = _relationship_for(
        results,
        "main.py",
        "IMPORTS",
        alias="h",
    )
    call = _relationship_for(
        results,
        "main.py",
        "CALLS",
        callable_name="h.calculate_total",
    )
    target = _entity(results, "helpers.py", "function", "calculate_total")
    assert module_import.target_entity_id == _module(results, "helpers.py").id
    assert module_import.attributes["alias"] == "h"
    assert call.target_entity_id == target.id
    assert call.resolution_status == "resolved"


def test_resolves_nested_module_import(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": (
                "import services.calculator\n"
                "services.calculator.add(1, 2)\n"
            ),
            "services/__init__.py": "",
            "services/calculator.py": "def add(a, b):\n    return a + b\n",
        },
    )

    module_import = _relationship_for(
        results,
        "main.py",
        "IMPORTS",
        imported_module="services.calculator",
    )
    call = _relationship_for(
        results,
        "main.py",
        "CALLS",
        callable_name="services.calculator.add",
    )
    assert module_import.target_entity_id == _module(
        results, "services/calculator.py"
    ).id
    assert call.target_entity_id == _entity(
        results, "services/calculator.py", "function", "add"
    ).id


def test_resolves_function_and_class_symbol_imports(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "shapes.py": (
                "class Square:\n"
                "    pass\n"
                "\n"
                "def area():\n"
                "    return 1\n"
            ),
            "main.py": (
                "from shapes import Square, area\n"
                "square = Square()\n"
                "area()\n"
            ),
        },
    )

    square_import = _relationship_for(
        results, "main.py", "IMPORTS", imported_symbol="Square"
    )
    area_import = _relationship_for(
        results, "main.py", "IMPORTS", imported_symbol="area"
    )
    square_call = _relationship_for(
        results, "main.py", "CALLS", callable_name="Square"
    )
    area_call = _relationship_for(
        results, "main.py", "CALLS", callable_name="area"
    )
    assert square_import.target_entity_id == _entity(
        results, "shapes.py", "class", "Square"
    ).id
    assert area_import.target_entity_id == _entity(
        results, "shapes.py", "function", "area"
    ).id
    assert square_call.target_entity_id == square_import.target_entity_id
    assert area_call.target_entity_id == area_import.target_entity_id


def test_resolves_aliased_function_import_and_call(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "helpers.py": "def calculate(value):\n    return value\n",
            "main.py": (
                "from helpers import calculate as calc\n"
                "calc(5)\n"
            ),
        },
    )

    imported = _relationship_for(
        results, "main.py", "IMPORTS", imported_symbol="calculate"
    )
    call = _relationship_for(results, "main.py", "CALLS", callable_name="calc")
    target = _entity(results, "helpers.py", "function", "calculate")
    assert imported.attributes["alias"] == "calc"
    assert imported.target_entity_id == target.id
    assert call.target_entity_id == target.id


def test_resolves_multiple_symbols_imported_from_one_module(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "helpers.py": (
                "def first():\n    pass\n"
                "def second():\n    pass\n"
            ),
            "main.py": (
                "from helpers import first, second as other\n"
                "first()\n"
                "other()\n"
            ),
        },
    )

    calls = {
        relationship.attributes["callable_name"]: relationship
        for relationship in _relationships(results, "main.py", "CALLS")
    }
    assert calls["first"].target_entity_id == _entity(
        results, "helpers.py", "function", "first"
    ).id
    assert calls["other"].target_entity_id == _entity(
        results, "helpers.py", "function", "second"
    ).id


def test_resolves_package_import(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": "from services.calculator import add\nadd(1, 2)\n",
            "services/__init__.py": "",
            "services/calculator.py": "def add(left, right):\n    return left + right\n",
        },
    )

    imported = _relationship_for(
        results, "main.py", "IMPORTS", imported_symbol="add"
    )
    call = _relationship_for(results, "main.py", "CALLS", callable_name="add")
    target = _entity(results, "services/calculator.py", "function", "add")
    assert imported.target_entity_id == target.id
    assert call.target_entity_id == target.id


def test_resolves_single_dot_and_parent_package_relative_imports(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/common.py": "def utility():\n    return 1\n",
            "pkg/helpers.py": "def local_helper():\n    return 2\n",
            "pkg/sub/__init__.py": "",
            "pkg/sub/client.py": (
                "from . import sibling\n"
                "from ..common import utility\n"
                "sibling()\n"
                "utility()\n"
            ),
            "pkg/sub/sibling.py": "def sibling():\n    return 3\n",
        },
    )

    sibling_import = _relationship_for(
        results,
        "pkg/sub/client.py",
        "IMPORTS",
        imported_symbol="sibling",
    )
    utility_import = _relationship_for(
        results,
        "pkg/sub/client.py",
        "IMPORTS",
        imported_symbol="utility",
    )
    calls = {
        relationship.attributes["callable_name"]: relationship
        for relationship in _relationships(results, "pkg/sub/client.py", "CALLS")
    }
    assert sibling_import.attributes["relative_level"] == 1
    assert sibling_import.target_entity_id == _module(
        results, "pkg/sub/sibling.py"
    ).id
    assert utility_import.attributes["relative_level"] == 2
    assert utility_import.target_entity_id == _entity(
        results, "pkg/common.py", "function", "utility"
    ).id
    assert calls["sibling"].target_entity_id == sibling_import.target_entity_id
    assert calls["utility"].target_entity_id == utility_import.target_entity_id


def test_leaves_relative_import_unresolved_without_package_context(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": "from .helpers import work\nwork()\n",
            "helpers.py": "def work():\n    pass\n",
        },
    )

    imported = _relationship_for(
        results, "main.py", "IMPORTS", imported_symbol="work"
    )
    call = _relationship_for(results, "main.py", "CALLS", callable_name="work")
    assert imported.target_entity_id is None
    assert imported.resolution_status == "unresolved"
    assert call.target_entity_id is None


def test_resolves_namespace_package_portions_across_source_roots(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "src_one/acme/left.py": "def left():\n    pass\n",
            "src_two/acme/right.py": "def right():\n    pass\n",
            "main.py": (
                "from acme.left import left\n"
                "from acme import right as right_module\n"
                "left()\n"
                "right_module.right()\n"
            ),
        },
    )

    calls = {
        relationship.attributes["callable_name"]: relationship
        for relationship in _relationships(results, "main.py", "CALLS")
    }
    assert calls["left"].resolution_status == "resolved"
    assert calls["left"].target_entity_id == _entity(
        results, "src_one/acme/left.py", "function", "left"
    ).id
    assert calls["right_module.right"].resolution_status == "resolved"
    assert calls["right_module.right"].target_entity_id == _entity(
        results, "src_two/acme/right.py", "function", "right"
    ).id


def test_resolves_nested_namespace_package_and_relative_imports(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "src_one/acme/plugins/helpers.py": "def helper():\n    pass\n",
            "src_one/acme/plugins/first.py": (
                "from .helpers import helper\n"
                "def first():\n"
                "    helper()\n"
            ),
            "src_two/acme/plugins/second.py": "def second():\n    pass\n",
            "main.py": (
                "from acme.plugins.first import first\n"
                "from acme.plugins.second import second\n"
                "first()\n"
                "second()\n"
            ),
        },
    )

    relative_import = _relationship_for(
        results,
        "src_one/acme/plugins/first.py",
        "IMPORTS",
        imported_symbol="helper",
    )
    relative_call = _relationship_for(
        results,
        "src_one/acme/plugins/first.py",
        "CALLS",
        callable_name="helper",
    )
    calls = {
        relationship.attributes["callable_name"]: relationship
        for relationship in _relationships(results, "main.py", "CALLS")
    }

    assert relative_import.resolution_status == "resolved"
    assert relative_call.target_entity_id == _entity(
        results, "src_one/acme/plugins/helpers.py", "function", "helper"
    ).id
    assert calls["first"].resolution_status == "resolved"
    assert calls["second"].resolution_status == "resolved"


def test_competing_namespace_portions_make_imports_ambiguous(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "src_one/acme/widgets.py": "def build():\n    pass\n",
            "src_two/acme/widgets.py": "def build():\n    pass\n",
            "main.py": (
                "from acme.widgets import build\n"
                "from acme import widgets\n"
                "build()\n"
                "widgets.build()\n"
            ),
        },
    )

    imports = _relationships(results, "main.py", "IMPORTS")
    calls = _relationships(results, "main.py", "CALLS")
    assert len(imports) == 2
    assert all(
        relationship.resolution_status == "ambiguous"
        and relationship.target_entity_id is None
        for relationship in imports
    )
    assert len(calls) == 2
    assert all(
        relationship.resolution_status == "ambiguous"
        and relationship.target_entity_id is None
        for relationship in calls
    )


def test_namespace_packages_can_contain_regular_subpackages(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "workspace/acme/regular/__init__.py": "def regular():\n    pass\n",
            "workspace/acme/regular/child.py": "def child():\n    pass\n",
            "workspace/acme/loose.py": "def loose():\n    pass\n",
            "main.py": (
                "from workspace.acme.regular.child import child\n"
                "from workspace.acme.loose import loose\n"
                "child()\n"
                "loose()\n"
            ),
        },
    )

    calls = {
        relationship.attributes["callable_name"]: relationship
        for relationship in _relationships(results, "main.py", "CALLS")
    }
    assert calls["child"].target_entity_id == _entity(
        results, "workspace/acme/regular/child.py", "function", "child"
    ).id
    assert calls["loose"].target_entity_id == _entity(
        results, "workspace/acme/loose.py", "function", "loose"
    ).id


def test_regular_package_precedes_namespace_portions_from_other_roots(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "src_one/acme/__init__.py": "def regular():\n    pass\n",
            "src_one/acme/inside.py": "def inside():\n    pass\n",
            "src_two/acme/other.py": "def other():\n    pass\n",
            "main.py": (
                "from acme import regular\n"
                "from acme.inside import inside\n"
                "from acme.other import other\n"
                "regular()\n"
                "inside()\n"
                "other()\n"
            ),
        },
    )

    calls = {
        relationship.attributes["callable_name"]: relationship
        for relationship in _relationships(results, "main.py", "CALLS")
    }
    assert calls["regular"].resolution_status == "resolved"
    assert calls["regular"].target_entity_id == _entity(
        results, "src_one/acme/__init__.py", "function", "regular"
    ).id
    assert calls["inside"].resolution_status == "resolved"
    assert calls["inside"].target_entity_id == _entity(
        results, "src_one/acme/inside.py", "function", "inside"
    ).id
    assert calls["other"].resolution_status == "unresolved"
    assert calls["other"].target_entity_id is None


def test_duplicate_function_names_in_other_modules_resolve_by_import_path(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "first.py": "def process():\n    return 'first'\n",
            "main.py": "from first import process\nprocess()\n",
            "second.py": "def process():\n    return 'second'\n",
        },
    )

    call = _relationship_for(results, "main.py", "CALLS", callable_name="process")
    assert call.target_entity_id == _entity(
        results, "first.py", "function", "process"
    ).id
    assert call.target_entity_id != _entity(
        results, "second.py", "function", "process"
    ).id


def test_resolves_local_function_definition(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": "def helper():\n    pass\nhelper()\n",
        },
    )

    call = _relationship_for(results, "main.py", "CALLS", callable_name="helper")
    assert call.target_entity_id == _entity(
        results, "main.py", "function", "helper"
    ).id


def test_module_function_call_is_ambiguous_after_later_definition_rebinds_name(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": (
                "def target():\n"
                "    return 'first'\n"
                "def invoke():\n"
                "    target()\n"
                "def target():\n"
                "    return 'second'\n"
                "invoke()\n"
            ),
        },
    )

    call = _relationship_for(results, "main.py", "CALLS", callable_name="target")

    assert call.target_entity_id is None
    assert call.resolution_status == "ambiguous"


def test_function_call_is_ambiguous_after_later_import_rebinds_name(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "first.py": "def work():\n    return 'first'\n",
            "main.py": (
                "from first import work\n"
                "def invoke():\n"
                "    work()\n"
                "from second import work\n"
                "invoke()\n"
            ),
            "second.py": "def work():\n    return 'second'\n",
        },
    )

    call = _relationship_for(results, "main.py", "CALLS", callable_name="work")

    assert call.target_entity_id is None
    assert call.resolution_status == "ambiguous"


def test_local_function_definition_shadows_imported_function(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "helpers.py": "def process():\n    return 'external'\n",
            "main.py": (
                "from helpers import process\n"
                "def run():\n"
                "    def process():\n"
                "        return 'local'\n"
                "    process()\n"
            ),
        },
    )

    call = _relationship_for(results, "main.py", "CALLS", callable_name="process")
    assert call.target_entity_id == _entity(
        results, "main.py", "function", "process"
    ).id
    assert call.target_entity_id != _entity(
        results, "helpers.py", "function", "process"
    ).id


def test_local_variable_shadows_imported_function(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "helpers.py": "def process():\n    pass\n",
            "main.py": (
                "from helpers import process\n"
                "def run():\n"
                "    process = object\n"
                "    process()\n"
            ),
        },
    )

    call = _relationship_for(results, "main.py", "CALLS", callable_name="process")
    assert call.target_entity_id is None
    assert call.resolution_status == "unresolved"


def test_parameter_shadows_imported_function(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "helpers.py": "def process():\n    pass\n",
            "main.py": (
                "from helpers import process\n"
                "def run(process):\n"
                "    process()\n"
            ),
        },
    )

    call = _relationship_for(results, "main.py", "CALLS", callable_name="process")
    assert call.target_entity_id is None
    assert call.resolution_status == "unresolved"


def test_nested_function_can_resolve_imported_function(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "helpers.py": "def process():\n    pass\n",
            "main.py": (
                "from helpers import process\n"
                "def outer():\n"
                "    def inner():\n"
                "        process()\n"
                "    inner()\n"
            ),
        },
    )

    calls = {
        relationship.attributes["callable_name"]: relationship
        for relationship in _relationships(results, "main.py", "CALLS")
    }
    target = _entity(results, "helpers.py", "function", "process").id
    assert calls["process"].target_entity_id == target
    assert calls["inner"].target_entity_id == _entity(
        results, "main.py", "function", "inner"
    ).id


def test_resolves_self_method_but_not_arbitrary_attribute_call(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": (
                "class Worker:\n"
                "    def helper(self):\n"
                "        pass\n"
                "    def run(self, obj):\n"
                "        self.helper()\n"
                "        obj.helper()\n"
            ),
        },
    )

    calls = {
        relationship.attributes["call_expression"]: relationship
        for relationship in _relationships(results, "main.py", "CALLS")
    }
    helper = _entity(results, "main.py", "method", "helper")
    assert calls["self.helper()"].target_entity_id == helper.id
    assert calls["self.helper()"].resolution_status == "resolved"
    assert calls["obj.helper()"].target_entity_id is None


def test_resolves_single_inherited_method(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": (
                "class Base:\n"
                "    def run(self):\n"
                "        pass\n"
                "class Child(Base):\n"
                "    def invoke(self):\n"
                "        self.run()\n"
            ),
        },
    )

    call = _relationship_for(results, "main.py", "CALLS", callable_name="self.run")
    assert call.resolution_status == "resolved"
    assert call.target_entity_id == _entity(
        results, "main.py", "method", "run"
    ).id


def test_resolves_method_through_multilevel_inheritance(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": (
                "class Root:\n"
                "    def run(self):\n"
                "        pass\n"
                "class Middle(Root):\n"
                "    pass\n"
                "class Leaf(Middle):\n"
                "    def invoke(self):\n"
                "        self.run()\n"
            ),
        },
    )

    call = _relationship_for(results, "main.py", "CALLS", callable_name="self.run")
    assert call.resolution_status == "resolved"
    assert call.target_entity_id == _entity(
        results, "main.py", "method", "run"
    ).id


def test_subclass_override_takes_precedence_for_method_calls(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": (
                "class Base:\n"
                "    def run(self):\n"
                "        pass\n"
                "class Child(Base):\n"
                "    def run(self):\n"
                "        pass\n"
                "    def invoke(self):\n"
                "        self.run()\n"
            ),
        },
    )

    call = _relationship_for(results, "main.py", "CALLS", callable_name="self.run")
    child_id = _entity(results, "main.py", "class", "Child").id
    child_methods = [
        entity
        for entity in _result_for(results, "main.py").entities
        if entity.type == "method"
        and entity.name == "run"
        and entity.attributes["parent_entity_id"] == child_id
    ]
    assert len(child_methods) == 1
    assert call.resolution_status == "resolved"
    assert call.target_entity_id == child_methods[0].id


def test_multiple_inheritance_resolves_unique_methods_and_marks_competition(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": (
                "class Left:\n"
                "    def left(self):\n"
                "        pass\n"
                "    def shared(self):\n"
                "        pass\n"
                "class Right:\n"
                "    def right(self):\n"
                "        pass\n"
                "    def shared(self):\n"
                "        pass\n"
                "class Child(Left, Right):\n"
                "    def invoke(self):\n"
                "        self.left()\n"
                "        self.shared()\n"
            ),
        },
    )

    calls = {
        relationship.attributes["callable_name"]: relationship
        for relationship in _relationships(results, "main.py", "CALLS")
    }
    assert calls["self.left"].resolution_status == "resolved"
    assert calls["self.left"].target_entity_id == _entity(
        results, "main.py", "method", "left"
    ).id
    assert calls["self.shared"].resolution_status == "ambiguous"
    assert calls["self.shared"].target_entity_id is None


def test_unknown_base_does_not_guess_inherited_method_target(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": (
                "class Known:\n"
                "    def run(self):\n"
                "        pass\n"
                "class Child(Known, MissingBase):\n"
                "    def invoke(self):\n"
                "        self.run()\n"
            ),
        },
    )

    call = _relationship_for(results, "main.py", "CALLS", callable_name="self.run")
    assert call.resolution_status == "unresolved"
    assert call.target_entity_id is None


def test_staticmethod_receiver_name_does_not_resolve_to_class_method(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": (
                "class Service:\n"
                "    def helper(self):\n"
                "        pass\n"
                "    @staticmethod\n"
                "    def run(self):\n"
                "        self.helper()\n"
            ),
        },
    )

    call = _relationship_for(
        results, "main.py", "CALLS", callable_name="self.helper"
    )

    assert call.target_entity_id is None
    assert call.resolution_status == "unresolved"


def test_external_missing_wildcard_and_dynamic_imports_remain_unresolved(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": (
                "import requests\n"
                "from missing_package import work\n"
                "from helpers import *\n"
                "requests.get('/')\n"
                "work()\n"
                "provided()\n"
                "__import__('helpers')\n"
                "factory()()\n"
            ),
            "helpers.py": "def provided():\n    pass\n",
        },
    )

    imports = _relationships(results, "main.py", "IMPORTS")
    assert all(relationship.target_entity_id is None for relationship in imports)
    assert all(relationship.resolution_status == "unresolved" for relationship in imports)
    calls = _relationships(results, "main.py", "CALLS")
    assert calls
    assert all(relationship.target_entity_id is None for relationship in calls)
    assert all(relationship.resolution_status == "unresolved" for relationship in calls)


def test_competing_wildcard_reexports_remain_unresolved(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "first/__init__.py": "from .implementation import shared\n",
            "first/implementation.py": "def shared():\n    pass\n",
            "second/__init__.py": "from .implementation import shared\n",
            "second/implementation.py": "def shared():\n    pass\n",
            "main.py": (
                "from first import *\n"
                "from second import *\n"
                "shared()\n"
            ),
        },
    )

    wildcard_imports = [
        relationship
        for relationship in _relationships(results, "main.py", "IMPORTS")
        if relationship.attributes["imported_symbol"] == "*"
    ]
    call = _relationship_for(
        results, "main.py", "CALLS", callable_name="shared"
    )

    assert len(wildcard_imports) == 2
    assert all(
        relationship.target_entity_id is None
        and relationship.resolution_status == "unresolved"
        for relationship in wildcard_imports
    )
    assert call.target_entity_id is None
    assert call.resolution_status == "unresolved"


def test_malformed_module_and_package_layout_is_not_guessed(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "pkg.py": "def target():\n    pass\n",
            "pkg/child.py": "def target():\n    pass\n",
            "main.py": "from pkg.child import target\ntarget()\n",
        },
    )

    imported = _relationship_for(
        results, "main.py", "IMPORTS", imported_symbol="target"
    )
    call = _relationship_for(
        results, "main.py", "CALLS", callable_name="target"
    )

    assert imported.target_entity_id is None
    assert imported.resolution_status == "unresolved"
    assert call.target_entity_id is None
    assert call.resolution_status == "unresolved"


def test_missing_imported_symbol_and_call_remain_unresolved(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "helpers.py": "def present():\n    pass\n",
            "main.py": "from helpers import missing\nmissing()\n",
        },
    )

    imported = _relationship_for(
        results, "main.py", "IMPORTS", imported_symbol="missing"
    )
    call = _relationship_for(
        results, "main.py", "CALLS", callable_name="missing"
    )
    assert imported.target_entity_id is None
    assert imported.resolution_status == "unresolved"
    assert call.target_entity_id is None
    assert call.resolution_status == "unresolved"
    assert call.file_path == "main.py"
    assert call.start_line == 1
    assert call.attributes["callable_name"] == "missing"


def test_ambiguous_module_and_symbol_candidates_are_not_selected(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "ambiguous.py": "def work():\n    pass\ndef work():\n    pass\n",
            "main.py": (
                "import package\n"
                "from ambiguous import work\n"
                "from package import value\n"
                "from package import missing\n"
                "work()\n"
                "value()\n"
                "package.value()\n"
                "missing()\n"
            ),
            "package.py": "def value():\n    return 1\n",
            "package/__init__.py": "def value():\n    return 2\n",
        },
    )

    imports = _relationships(results, "main.py", "IMPORTS")
    calls = _relationships(results, "main.py", "CALLS")
    ambiguous_imports = [
        relationship
        for relationship in imports
        if relationship.attributes["imported_symbol"] in {None, "work", "value"}
    ]
    assert len(ambiguous_imports) == 3
    assert all(
        relationship.resolution_status == "ambiguous"
        and relationship.target_entity_id is None
        for relationship in ambiguous_imports
    )
    duplicate_work_definitions = [
        entity
        for entity in _result_for(results, "ambiguous.py").entities
        if entity.type == "function" and entity.name == "work"
    ]
    assert len(duplicate_work_definitions) == 2

    ambiguous_calls = [
        relationship
        for relationship in calls
        if relationship.attributes["callable_name"]
        in {"work", "value", "package.value"}
    ]
    assert len(ambiguous_calls) == 3
    assert all(
        relationship.resolution_status == "ambiguous"
        and relationship.target_entity_id is None
        for relationship in ambiguous_calls
    )
    assert all(
        relationship.source_entity_id == _module(results, "main.py").id
        for relationship in ambiguous_calls
    )
    missing_import = _relationship_for(
        results, "main.py", "IMPORTS", imported_symbol="missing"
    )
    missing_call = _relationship_for(
        results, "main.py", "CALLS", callable_name="missing"
    )
    assert missing_import.resolution_status == "unresolved"
    assert missing_import.target_entity_id is None
    assert missing_call.resolution_status == "unresolved"
    assert missing_call.target_entity_id is None

    resolved_again = resolve_cross_file_relationships(results)
    assert [
        (relationship.id, relationship.resolution_status, relationship.target_entity_id)
        for relationship in _relationships(resolved_again, "main.py", "IMPORTS")
    ] == [
        (relationship.id, relationship.resolution_status, relationship.target_entity_id)
        for relationship in imports
    ]
    assert [
        (relationship.id, relationship.resolution_status, relationship.target_entity_id)
        for relationship in _relationships(resolved_again, "main.py", "CALLS")
    ] == [
        (relationship.id, relationship.resolution_status, relationship.target_entity_id)
        for relationship in calls
    ]
    json.dumps([result.to_dict() for result in resolved_again])


def test_same_basename_in_distinct_packages_does_not_confuse_resolution(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "admin/__init__.py": "",
            "admin/user.py": "def identify():\n    return 'admin'\n",
            "main.py": (
                "from admin.user import identify as identify_admin\n"
                "from services.user import identify as identify_service\n"
                "identify_admin()\n"
                "identify_service()\n"
            ),
            "services/__init__.py": "",
            "services/user.py": "def identify():\n    return 'service'\n",
        },
    )

    calls = {
        relationship.attributes["callable_name"]: relationship
        for relationship in _relationships(results, "main.py", "CALLS")
    }
    assert calls["identify_admin"].target_entity_id == _entity(
        results, "admin/user.py", "function", "identify"
    ).id
    assert calls["identify_service"].target_entity_id == _entity(
        results, "services/user.py", "function", "identify"
    ).id


def test_preserves_containment_inheritance_and_source_evidence(tmp_path: Path) -> None:
    inputs = _extract_repository(
        tmp_path,
        {
            "base.py": "class Base:\n    pass\n",
            "main.py": (
                "from base import Base\n"
                "class Child(Base):\n"
                "    def run(self):\n"
                "        Base()\n"
            ),
        },
    )
    original_main = _result_for(inputs, "main.py")
    original_contains = _relationships(inputs, "main.py", "CONTAINS")
    original_inherits = _relationships(inputs, "main.py", "INHERITS")

    assert len(original_inherits) == 1
    assert original_inherits[0].resolution_status == "unresolved"
    assert original_inherits[0].target_entity_id is None

    resolved = resolve_cross_file_relationships(inputs)
    final_contains = _relationships(resolved, "main.py", "CONTAINS")
    final_inherits = _relationships(resolved, "main.py", "INHERITS")

    assert [(item.id, item.target_entity_id) for item in final_contains] == [
        (item.id, item.target_entity_id) for item in original_contains
    ]
    assert len(final_inherits) == 1
    assert final_inherits[0].resolution_status == "resolved"
    assert final_inherits[0].target_entity_id == _entity(
        resolved, "base.py", "class", "Base"
    ).id
    assert final_inherits[0].attributes["base_name"] == "Base"
    assert final_inherits[0].source_range == b"Base"
    assert final_inherits[0].file_path == "main.py"
    resolved_call = _relationship_for(
        resolved, "main.py", "CALLS", callable_name="Base"
    )
    assert resolved_call.target_entity_id == _entity(
        resolved, "base.py", "class", "Base"
    ).id
    assert resolved_call.source_range == b"Base()"
    assert resolved_call.file_path == "main.py"
    assert _result_for(resolved, "main.py").entities == original_main.entities


def test_resolves_same_file_inheritance(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": (
                "class Base:\n"
                "    pass\n"
                "class Child(Base):\n"
                "    pass\n"
            ),
        },
    )

    inheritance = _relationship_for(results, "main.py", "INHERITS")
    assert inheritance.resolution_status == "resolved"
    assert inheritance.target_entity_id == _entity(
        results, "main.py", "class", "Base"
    ).id


def test_resolves_aliased_imported_class_as_base(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "base.py": "class Base:\n    pass\n",
            "main.py": (
                "from base import Base as Parent\n"
                "class Child(Parent):\n"
                "    pass\n"
            ),
        },
    )

    inheritance = _relationship_for(
        results, "main.py", "INHERITS", base_name="Parent"
    )
    assert inheritance.resolution_status == "resolved"
    assert inheritance.target_entity_id == _entity(
        results, "base.py", "class", "Base"
    ).id


def test_resolves_single_dot_and_parent_relative_class_bases(
    tmp_path: Path,
) -> None:
    results = _resolve(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/base.py": "class Root:\n    pass\n",
            "pkg/sub/__init__.py": "",
            "pkg/sub/client.py": (
                "from .sibling import Sibling as LocalParent\n"
                "from ..base import Root as Parent\n"
                "class Child(LocalParent, Parent):\n"
                "    pass\n"
            ),
            "pkg/sub/sibling.py": "class Sibling:\n    pass\n",
        },
    )

    inheritances = _relationships(results, "pkg/sub/client.py", "INHERITS")
    assert [item.attributes["base_name"] for item in inheritances] == [
        "LocalParent",
        "Parent",
    ]
    assert all(item.resolution_status == "resolved" for item in inheritances)
    assert [item.target_entity_id for item in inheritances] == [
        _entity(results, "pkg/sub/sibling.py", "class", "Sibling").id,
        _entity(results, "pkg/base.py", "class", "Root").id,
    ]


def test_resolves_package_level_class_import_as_base(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": "from models import Base\nclass Child(Base):\n    pass\n",
            "models/__init__.py": "class Base:\n    pass\n",
        },
    )

    inheritance = _relationship_for(results, "main.py", "INHERITS")
    assert inheritance.resolution_status == "resolved"
    assert inheritance.target_entity_id == _entity(
        results, "models/__init__.py", "class", "Base"
    ).id


def test_resolves_multiple_inherited_classes_across_files(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "bases.py": (
                "class First:\n    pass\n"
                "class Second:\n    pass\n"
            ),
            "main.py": (
                "from bases import First, Second\n"
                "class Child(First, Second):\n"
                "    pass\n"
            ),
        },
    )

    inheritances = _relationships(results, "main.py", "INHERITS")
    assert [item.attributes["base_name"] for item in inheritances] == [
        "First",
        "Second",
    ]
    assert [item.target_entity_id for item in inheritances] == [
        _entity(results, "bases.py", "class", "First").id,
        _entity(results, "bases.py", "class", "Second").id,
    ]
    assert all(item.resolution_status == "resolved" for item in inheritances)


def test_ambiguous_imported_class_base_has_no_target(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": (
                "from models import Base as Parent\n"
                "class Child(Parent):\n"
                "    pass\n"
            ),
            "models.py": "class Base:\n    pass\n",
            "models/__init__.py": "class Base:\n    pass\n",
        },
    )

    inheritance = _relationship_for(
        results, "main.py", "INHERITS", base_name="Parent"
    )
    assert inheritance.resolution_status == "ambiguous"
    assert inheritance.target_entity_id is None


def test_unknown_and_external_bases_remain_unresolved(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": "class Child(object, ExternalBase):\n    pass\n",
        },
    )

    inheritances = _relationships(results, "main.py", "INHERITS")
    assert [item.attributes["base_name"] for item in inheritances] == [
        "object",
        "ExternalBase",
    ]
    assert all(item.resolution_status == "unresolved" for item in inheritances)
    assert all(item.target_entity_id is None for item in inheritances)


def test_resolves_only_imported_module_attribute_bases(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "main.py": (
                "import models as domain\n"
                "instance = object()\n"
                "class ImportedChild(domain.Base):\n"
                "    pass\n"
                "class AttributeChild(instance.Base):\n"
                "    pass\n"
            ),
            "models.py": "class Base:\n    pass\n",
        },
    )

    imported_base = _relationship_for(
        results, "main.py", "INHERITS", base_name="domain.Base"
    )
    attribute_base = _relationship_for(
        results, "main.py", "INHERITS", base_name="instance.Base"
    )
    assert imported_base.resolution_status == "resolved"
    assert imported_base.target_entity_id == _entity(
        results, "models.py", "class", "Base"
    ).id
    assert attribute_base.resolution_status == "unresolved"
    assert attribute_base.target_entity_id is None


def test_non_class_symbols_are_not_inheritance_targets(tmp_path: Path) -> None:
    results = _resolve(
        tmp_path,
        {
            "helpers.py": (
                "class Base:\n"
                "    pass\n"
                "def Factory():\n"
                "    pass\n"
            ),
            "main.py": (
                "from helpers import Factory, Base\n"
                "Local = object()\n"
                "def Callable():\n"
                "    pass\n"
                "Base = object()\n"
                "class FromFunction(Callable):\n"
                "    pass\n"
                "class FromImportedFunction(Factory):\n"
                "    pass\n"
                "class FromVariable(Local):\n"
                "    pass\n"
                "class FromShadowedImport(Base):\n"
                "    pass\n"
            ),
        },
    )

    inheritances = _relationships(results, "main.py", "INHERITS")
    assert [item.attributes["base_name"] for item in inheritances] == [
        "Callable",
        "Factory",
        "Local",
        "Base",
    ]
    assert all(item.resolution_status == "unresolved" for item in inheritances)
    assert all(item.target_entity_id is None for item in inheritances)


def test_resolution_is_idempotent_preserves_integrity_and_serialization(
    tmp_path: Path,
) -> None:
    initial = _extract_repository(
        tmp_path,
        {
            "helpers.py": "def work():\n    pass\n",
            "main.py": "from helpers import work\nwork()\n",
        },
    )
    once = resolve_cross_file_relationships(initial)
    twice = resolve_cross_file_relationships(once)
    entity_ids = {entity.id for result in twice for entity in result.entities}
    relationships = [
        relationship for result in twice for relationship in result.relationships
    ]

    assert [
        [(relationship.id, relationship.target_entity_id) for relationship in result.relationships]
        for result in once
    ] == [
        [(relationship.id, relationship.target_entity_id) for relationship in result.relationships]
        for result in twice
    ]
    assert [
        [entity.id for entity in result.entities] for result in initial
    ] == [
        [entity.id for entity in result.entities] for result in twice
    ]
    assert len([relationship.id for relationship in relationships]) == len(
        {relationship.id for relationship in relationships}
    )
    for relationship in relationships:
        if relationship.resolution_status == "resolved":
            assert relationship.target_entity_id in entity_ids
        else:
            assert relationship.target_entity_id is None
    json.dumps([result.to_dict() for result in twice])
