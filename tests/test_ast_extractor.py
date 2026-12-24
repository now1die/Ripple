"""Tests for AST-based code entity and relationship extraction."""

import base64
import json
from dataclasses import replace

import pytest

from extraction.ast_extractor import (
    ExtractionResult,
    extract_code_entities,
)
from ingestion.parser import parse_source


def _extract(source: str, file_path: str = "src/example.py") -> ExtractionResult:
    return extract_code_entities(parse_source(source), file_path)


def _entities(result: ExtractionResult, entity_type: str) -> list:
    return [entity for entity in result.entities if entity.type == entity_type]


def _relationships(result: ExtractionResult, relationship_type: str) -> list:
    return [
        relationship
        for relationship in result.relationships
        if relationship.type == relationship_type
    ]


def test_empty_source_returns_module_entity() -> None:
    result = _extract("")

    assert len(result.entities) == 1
    module = result.entities[0]
    assert (module.type, module.name, module.qualified_name) == (
        "module",
        "example",
        "src.example",
    )
    assert module.source_range == b""
    assert result.relationships == ()
    assert result.parse_status.success is True


def test_extracts_single_function_and_module_containment() -> None:
    result = _extract("def add(left, right):\n    return left + right\n")

    function = _entities(result, "function")[0]
    assert function.name == "add"
    assert function.qualified_name == "src.example.add"
    assert [parameter["name"] for parameter in function.attributes["parameters"]] == [
        "left",
        "right",
    ]
    assert function.attributes["is_async"] is False
    contains = _relationships(result, "CONTAINS")
    assert len(contains) == 1
    assert contains[0].source_entity_id == result.entities[0].id
    assert contains[0].target_entity_id == function.id
    assert contains[0].resolution_status == "resolved"


def test_extracts_parameter_annotations_defaults_and_variadics() -> None:
    result = _extract(
        "def collect(first, count: int = 2, *items, **options):\n    pass\n"
    )

    parameters = _entities(result, "function")[0].attributes["parameters"]
    assert [parameter["name"] for parameter in parameters] == [
        "first",
        "count",
        "items",
        "options",
    ]
    assert [parameter["kind"] for parameter in parameters] == [
        "positional_or_keyword",
        "positional_or_keyword",
        "var_positional",
        "var_keyword",
    ]
    assert parameters[1]["source"] == "count: int = 2"


def test_extracts_async_function() -> None:
    result = _extract("async def fetch(url):\n    return url\n")

    function = _entities(result, "function")[0]
    assert function.name == "fetch"
    assert function.attributes["is_async"] is True


def test_extracts_multiple_functions() -> None:
    result = _extract("def first():\n    pass\n\ndef second():\n    pass\n")

    assert [entity.name for entity in _entities(result, "function")] == [
        "first",
        "second",
    ]


def test_extracts_classes_bases_and_resolvable_inheritance() -> None:
    result = _extract("class Base:\n    pass\n\nclass Child(Base):\n    pass\n")

    base, child = _entities(result, "class")
    assert base.attributes["base_names"] == []
    assert child.attributes["base_names"] == ["Base"]
    inherits = _relationships(result, "INHERITS")
    assert len(inherits) == 1
    assert inherits[0].source_entity_id == child.id
    assert inherits[0].target_entity_id == base.id
    assert inherits[0].attributes["base_name"] == "Base"
    assert inherits[0].resolution_status == "resolved"


def test_does_not_create_inheritance_target_for_unknown_base() -> None:
    result = _extract("class Child(ExternalBase):\n    pass\n")

    assert _entities(result, "class")[0].attributes["base_names"] == ["ExternalBase"]
    inheritance = _relationships(result, "INHERITS")
    assert len(inheritance) == 1
    assert inheritance[0].attributes["base_name"] == "ExternalBase"
    assert inheritance[0].target_entity_id is None
    assert inheritance[0].resolution_status == "unresolved"


def test_extracts_each_recognized_base_with_source_evidence() -> None:
    result = _extract(
        "class First:\n    pass\n"
        "class Second:\n    pass\n"
        "class Child(First, module.Second, Generic[T]):\n    pass\n"
    )

    inheritance = _relationships(result, "INHERITS")
    assert [relationship.attributes["base_name"] for relationship in inheritance] == [
        "First",
        "module.Second",
        "Generic",
    ]
    assert inheritance[0].resolution_status == "resolved"
    assert inheritance[0].target_entity_id == _entities(result, "class")[0].id
    child_id = _entities(result, "class")[2].id
    assert all(
        relationship.source_entity_id == child_id for relationship in inheritance
    )
    assert all(relationship.source_range for relationship in inheritance)
    assert all(
        relationship.resolution_status == "unresolved"
        and relationship.target_entity_id is None
        for relationship in inheritance[1:]
    )


def test_identifies_methods_and_preserves_owning_class() -> None:
    result = _extract("class Worker:\n    def run(self, task):\n        return task\n")

    worker = _entities(result, "class")[0]
    method = _entities(result, "method")[0]
    assert method.name == "run"
    assert method.qualified_name == "src.example.Worker.run"
    assert method.attributes["parent_entity_id"] == worker.id
    assert [parameter["name"] for parameter in method.attributes["parameters"]] == [
        "self",
        "task",
    ]
    assert any(
        relationship.source_entity_id == worker.id
        and relationship.target_entity_id == method.id
        for relationship in _relationships(result, "CONTAINS")
    )


def test_nested_classes_and_methods_keep_lexical_ownership() -> None:
    result = _extract(
        "class Outer:\n"
        "    class Inner:\n"
        "        def run(self):\n"
        "            pass\n"
    )

    outer, inner = _entities(result, "class")
    method = _entities(result, "method")[0]
    assert inner.qualified_name == "src.example.Outer.Inner"
    assert inner.attributes["parent_entity_id"] == outer.id
    assert method.qualified_name == "src.example.Outer.Inner.run"
    assert method.attributes["parent_entity_id"] == inner.id


def test_nested_function_is_not_misclassified_as_a_method() -> None:
    result = _extract(
        "def outer():\n"
        "    def inner(value):\n"
        "        return value\n"
        "    return inner(1)\n"
    )

    outer, inner = _entities(result, "function")
    assert inner.qualified_name == "src.example.outer.inner"
    assert inner.attributes["parent_entity_id"] == outer.id
    assert _entities(result, "method") == []
    call = _relationships(result, "CALLS")[0]
    assert call.source_entity_id == outer.id
    assert call.attributes["callable_name"] == "inner"


def test_extracts_import_forms_aliases_and_relative_levels() -> None:
    source = (
        "import os\n"
        "import json as js\n"
        "from pkg.sub import thing\n"
        "from pkg import item as renamed\n"
        "from .relative import value as alias\n"
        "from .. import sibling\n"
        "from ...pkg.mod import *\n"
    )

    result = _extract(source)
    imports = _relationships(result, "IMPORTS")
    assert len(imports) == 7
    details = [relationship.attributes for relationship in imports]
    assert details == [
        {
            "imported_module": "os",
            "imported_symbol": None,
            "alias": None,
            "relative_level": 0,
        },
        {
            "imported_module": "json",
            "imported_symbol": None,
            "alias": "js",
            "relative_level": 0,
        },
        {
            "imported_module": "pkg.sub",
            "imported_symbol": "thing",
            "alias": None,
            "relative_level": 0,
        },
        {
            "imported_module": "pkg",
            "imported_symbol": "item",
            "alias": "renamed",
            "relative_level": 0,
        },
        {
            "imported_module": "relative",
            "imported_symbol": "value",
            "alias": "alias",
            "relative_level": 1,
        },
        {
            "imported_module": None,
            "imported_symbol": "sibling",
            "alias": None,
            "relative_level": 2,
        },
        {
            "imported_module": "pkg.mod",
            "imported_symbol": "*",
            "alias": None,
            "relative_level": 3,
        },
    ]
    assert all(relationship.target_entity_id is None for relationship in imports)
    assert all(relationship.resolution_status == "unresolved" for relationship in imports)


def test_extracts_call_categories_and_marks_calls_unresolved() -> None:
    source = (
        "class Widget:\n"
        "    pass\n"
        "\n"
        "def run():\n"
        "    helper()\n"
        "    obj.method()\n"
        "    module.function()\n"
        "    Widget()\n"
        "    dynamic_factory()()\n"
    )

    result = _extract(source)
    calls = _relationships(result, "CALLS")
    by_expression = {
        relationship.attributes["call_expression"]: relationship
        for relationship in calls
    }

    assert by_expression["helper()"].attributes["call_category"] == "direct"
    assert by_expression["obj.method()"].attributes["call_category"] == "attribute"
    assert by_expression["module.function()"].attributes["call_category"] == "attribute"
    assert (
        by_expression["Widget()"].attributes["call_category"]
        == "constructor_candidate"
    )
    assert by_expression["dynamic_factory()()"].attributes["call_category"] == "dynamic"
    assert len(calls) == 6
    assert all(relationship.target_entity_id is None for relationship in calls)
    assert all(relationship.resolution_status == "unresolved" for relationship in calls)
    run = next(entity for entity in _entities(result, "function") if entity.name == "run")
    assert all(
        relationship.source_entity_id == run.id
        for relationship in calls
    )


def test_source_locations_and_ranges_use_tree_sitter_coordinates() -> None:
    source = "\nclass Sample:\n    def run(self):\n        target()\n"
    result = _extract(source)

    sample = _entities(result, "class")[0]
    method = _entities(result, "method")[0]
    call = _relationships(result, "CALLS")[0]
    assert (sample.start_line, sample.start_column) == (1, 0)
    assert (sample.end_line, sample.end_column) == (3, 16)
    assert (method.start_line, method.start_column) == (2, 4)
    assert (method.end_line, method.end_column) == (3, 16)
    assert (call.start_line, call.start_column) == (3, 8)
    assert (call.end_line, call.end_column) == (3, 16)
    assert call.source_range == b"target()"
    assert call.file_path == "src/example.py"


def test_preserves_parse_errors_and_recovers_safe_entities() -> None:
    result = _extract("def broken(:\n    return 1\n")

    assert result.parse_status.success is False
    assert result.parse_status.has_error is True
    assert result.parse_status.errors
    assert [entity.name for entity in _entities(result, "function")] == ["broken"]
    assert result.parse_status.errors[0].error_type == "MISSING"


def test_entity_ids_are_stable_and_include_file_path() -> None:
    source = "def work():\n    pass\n"
    first = _extract(source, "pkg/work.py")
    repeated = _extract(source, "pkg/work.py")
    other_file = _extract(source, "pkg/other.py")

    assert [entity.id for entity in first.entities] == [
        entity.id for entity in repeated.entities
    ]
    assert [relationship.id for relationship in first.relationships] == [
        relationship.id for relationship in repeated.relationships
    ]
    assert [entity.id for entity in first.entities] != [
        entity.id for entity in other_file.entities
    ]


def test_serialization_is_json_compatible_and_preserves_ranges() -> None:
    source = b"def greet():\n    return 'hi'\n"
    result = extract_code_entities(parse_source(source), "greet.py")

    serialized = result.to_dict()
    encoded_json = json.dumps(serialized)
    decoded = json.loads(encoded_json)
    function = next(entity for entity in decoded["entities"] if entity["type"] == "function")

    assert function["source_range_encoding"] == "base64"
    assert base64.b64decode(function["source_range"]) == (
        b"def greet():\n    return 'hi'"
    )
    assert decoded["parse_status"]["success"] is True
    assert decoded["parse_status"]["errors"] == []


def test_relationship_ids_are_unique() -> None:
    result = _extract("import os\n\ndef run():\n    os.path.exists('x')\n")
    relationship_ids = [relationship.id for relationship in result.relationships]

    assert len(relationship_ids) == len(set(relationship_ids))


def test_function_without_decorators_has_empty_metadata() -> None:
    function = _entities(_extract("def run():\n    pass\n"), "function")[0]

    assert function.attributes["decorators"] == []
    assert function.attributes["is_pytest_fixture"] is False
    assert function.attributes["is_parameterized_test"] is False


def test_extracts_simple_function_decorator_and_source_location() -> None:
    function = _entities(_extract("@cached\ndef calculate():\n    pass\n"), "function")[0]
    decorator = function.attributes["decorators"][0]

    assert decorator["name"] == "cached"
    assert decorator["uses_attribute"] is False
    assert decorator["arguments"] == []
    assert function.attributes["is_pytest_fixture"] is False
    assert function.attributes["is_parameterized_test"] is False
    assert (
        decorator["start_line"],
        decorator["start_column"],
        decorator["end_line"],
        decorator["end_column"],
    ) == (0, 0, 0, 7)
    assert base64.b64decode(decorator["source_range"]) == b"@cached"


def test_recognizes_pytest_fixture_metadata() -> None:
    function = _entities(
        _extract("@pytest.fixture\ndef database():\n    pass\n"),
        "function",
    )[0]

    assert function.attributes["is_pytest_fixture"] is True
    assert function.attributes["is_parameterized_test"] is False
    assert function.attributes["decorators"][0]["name"] == "pytest.fixture"


def test_recognizes_pytest_parameterized_test_metadata() -> None:
    function = _entities(
        _extract(
            '@pytest.mark.parametrize("value", [1, 2])\n'
            "def test_value(value):\n"
            "    pass\n"
        ),
        "function",
    )[0]

    assert function.attributes["is_parameterized_test"] is True
    assert function.attributes["is_pytest_fixture"] is False
    assert function.attributes["decorators"][0]["name"] == (
        "pytest.mark.parametrize"
    )


def test_extracts_multiple_function_decorators_in_source_order() -> None:
    function = _entities(
        _extract("@first\n@pkg.second\ndef run():\n    pass\n"),
        "function",
    )[0]

    assert [decorator["name"] for decorator in function.attributes["decorators"]] == [
        "first",
        "pkg.second",
    ]
    assert [decorator["uses_attribute"] for decorator in function.attributes["decorators"]] == [
        False,
        True,
    ]


def test_extracts_decorated_class() -> None:
    class_entity = _entities(
        _extract("@custom_decorator\nclass Example:\n    pass\n"),
        "class",
    )[0]

    assert class_entity.attributes["decorators"][0]["name"] == "custom_decorator"
    assert class_entity.attributes["decorators"][0]["uses_attribute"] is False


def test_extracts_decorated_method() -> None:
    method = _entities(
        _extract(
            "class Calculator:\n"
            "    @staticmethod\n"
            "    def calculate(value):\n"
            "        return value\n"
        ),
        "method",
    )[0]

    assert method.attributes["decorators"][0]["name"] == "staticmethod"
    assert method.attributes["decorators"][0]["uses_attribute"] is False


def test_extracts_decorator_positional_and_keyword_arguments() -> None:
    function = _entities(
        _extract(
            '@pytest.mark.parametrize("value", [1, 2], ids="pair")\n'
            "def test_value(value):\n"
            "    pass\n"
        ),
        "function",
    )[0]
    decorator = function.attributes["decorators"][0]

    assert decorator["name"] == "pytest.mark.parametrize"
    assert decorator["uses_attribute"] is True
    arguments = decorator["arguments"]
    assert [argument["kind"] for argument in arguments] == [
        "positional",
        "positional",
        "keyword",
    ]
    assert [argument["value"] for argument in arguments] == [
        '"value"',
        "[1, 2]",
        '"pair"',
    ]
    assert arguments[2]["name"] == "ids"
    assert base64.b64decode(arguments[2]["source_range"]) == b'ids="pair"'
    assert arguments[2]["start_line"] == 0


def test_extracts_decorators_on_nested_functions() -> None:
    result = _extract(
        "def outer():\n"
        "    @inner.decorator(3)\n"
        "    def nested():\n"
        "        pass\n"
    )
    nested = next(
        function
        for function in _entities(result, "function")
        if function.name == "nested"
    )

    assert nested.attributes["parent_qualified_name"] == "src.example.outer"
    assert nested.attributes["decorators"][0]["name"] == "inner.decorator"
    assert nested.attributes["decorators"][0]["uses_attribute"] is True
    assert nested.attributes["decorators"][0]["arguments"][0]["value"] == "3"


def test_decorator_metadata_is_json_serializable_with_source_ranges() -> None:
    result = _extract("@pytest.fixture(scope='session')\ndef database():\n    pass\n")
    serialized = json.loads(json.dumps(result.to_dict()))
    function = next(
        entity for entity in serialized["entities"] if entity["type"] == "function"
    )
    decorator = function["attributes"]["decorators"][0]
    argument = decorator["arguments"][0]

    assert decorator["name"] == "pytest.fixture"
    assert base64.b64decode(decorator["source_range"]) == (
        b"@pytest.fixture(scope='session')"
    )
    assert base64.b64decode(argument["source_range"]) == b"scope='session'"
    assert function["attributes"]["is_pytest_fixture"] is True


def test_function_id_is_unchanged_when_blank_lines_are_inserted_before_it() -> None:
    original = _extract("def calculate():\n    return 10\n")
    modified = _extract("\n\n\ndef calculate():\n    return 10\n")

    original_function = _entities(original, "function")[0]
    modified_function = _entities(modified, "function")[0]
    assert original_function.id == modified_function.id


def test_unrelated_comments_do_not_change_existing_entity_ids() -> None:
    original = _extract(
        "class Example:\n"
        "    def run(self):\n"
        "        pass\n"
        "\n"
        "def display():\n"
        "    pass\n"
    )
    modified = _extract(
        "# unrelated file comment\n"
        "\n"
        "class Example:\n"
        "    def run(self):\n"
        "        pass\n"
        "\n"
        "# another unrelated comment\n"
        "def display():\n"
        "    pass\n"
    )

    assert {entity.qualified_name: entity.id for entity in original.entities} == {
        entity.qualified_name: entity.id for entity in modified.entities
    }


def test_blank_lines_inside_one_function_do_not_change_entity_ids() -> None:
    original = _extract(
        "def calculate():\n"
        "    value = 10\n"
        "    return value\n"
        "\n"
        "def display():\n"
        "    pass\n"
    )
    modified = _extract(
        "def calculate():\n"
        "    value = 10\n"
        "\n"
        "\n"
        "    return value\n"
        "\n"
        "def display():\n"
        "    pass\n"
    )

    assert {entity.qualified_name: entity.id for entity in original.entities} == {
        entity.qualified_name: entity.id for entity in modified.entities
    }


def test_file_path_changes_entity_ids() -> None:
    first = _extract("def work():\n    pass\n", "pkg/first.py")
    second = _extract("def work():\n    pass\n", "pkg/second.py")

    first_ids = {entity.id for entity in first.entities}
    second_ids = {entity.id for entity in second.entities}
    first_function = _entities(first, "function")[0]
    second_function = _entities(second, "function")[0]

    assert first_function.file_path != second_function.file_path
    assert first_function.id != second_function.id
    assert first_ids.isdisjoint(second_ids)


def test_module_class_function_and_method_ids_are_deterministic() -> None:
    source = (
        "class Worker:\n"
        "    def run(self):\n"
        "        pass\n"
        "\n"
        "def work():\n"
        "    pass\n"
    )
    first = _extract(source, "pkg/work.py")
    second = _extract(source, "pkg/work.py")

    identity = lambda entity: (entity.type, entity.qualified_name)
    first_ids = {identity(entity): entity.id for entity in first.entities}
    second_ids = {identity(entity): entity.id for entity in second.entities}

    assert {entity_type for entity_type, _ in first_ids} == {
        "module",
        "class",
        "method",
        "function",
    }
    assert first_ids == second_ids


def test_duplicate_qualified_names_have_distinct_repeatable_ids() -> None:
    source = (
        "def process():\n"
        "    pass\n"
        "\n"
        "def process():\n"
        "    return 10\n"
    )
    first = _entities(_extract(source), "function")
    repeated = _entities(_extract(source), "function")

    assert len(first) == 2
    assert first[0].qualified_name == first[1].qualified_name
    assert first[0].id != first[1].id
    assert [entity.id for entity in first] == [entity.id for entity in repeated]


def test_qualified_name_changes_entity_id() -> None:
    original = _entities(_extract("def calculate():\n    pass\n"), "function")[0]
    renamed = _entities(_extract("def compute():\n    pass\n"), "function")[0]

    assert original.qualified_name != renamed.qualified_name
    assert original.id != renamed.id


def test_relationship_ids_are_unique_and_entity_references_are_valid() -> None:
    result = _extract(
        "class Base:\n"
        "    pass\n"
        "\n"
        "class Child(Base):\n"
        "    def run(self):\n"
        "        helper()\n"
        "\n"
        "def helper():\n"
        "    pass\n"
        "\n"
        "from pkg import item\n"
    )
    entity_ids = {entity.id for entity in result.entities}
    relationship_ids = [relationship.id for relationship in result.relationships]

    assert len(relationship_ids) == len(set(relationship_ids))
    assert all(
        relationship.source_entity_id in entity_ids
        for relationship in result.relationships
    )
    assert all(
        relationship.target_entity_id is None
        or relationship.target_entity_id in entity_ids
        for relationship in result.relationships
    )


def test_relationship_status_validation_accepts_only_consistent_statuses() -> None:
    result = _extract("def run():\n    helper()\n")
    contains = _relationships(result, "CONTAINS")[0]
    call = _relationships(result, "CALLS")[0]
    ambiguous_call = replace(call, resolution_status="ambiguous")

    assert contains.resolution_status == "resolved"
    assert contains.target_entity_id is not None
    assert call.resolution_status == "unresolved"
    assert call.target_entity_id is None
    assert ambiguous_call.resolution_status == "ambiguous"
    assert ambiguous_call.target_entity_id is None
    with pytest.raises(ValueError, match="Unsupported relationship"):
        replace(call, resolution_status="invalid")
    with pytest.raises(ValueError, match="require a target"):
        replace(call, resolution_status="resolved")
    with pytest.raises(ValueError, match="must not have one"):
        replace(contains, resolution_status="ambiguous")


def test_relationship_statuses_are_json_serializable() -> None:
    result = _extract("def run():\n    helper()\n")
    call = _relationships(result, "CALLS")[0]
    ambiguous_call = replace(call, resolution_status="ambiguous")
    serialized = json.loads(
        json.dumps(
            [
                _relationships(result, "CONTAINS")[0].to_dict(),
                call.to_dict(),
                ambiguous_call.to_dict(),
            ]
        )
    )

    assert [relationship["resolution_status"] for relationship in serialized] == [
        "resolved",
        "unresolved",
        "ambiguous",
    ]
