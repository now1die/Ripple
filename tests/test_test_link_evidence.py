"""What a TESTS link says about how a test relates to the code."""

from __future__ import annotations

from pathlib import Path

from extraction.facts_export import build_facts
from knowledge_graph.model import GraphEdge
from tests.test_graph_normalization import _snapshot

CODE = (
    "def used(): pass\n"
    "def unused(): pass\n"
    "class Box:\n    def open(self): pass\n"
)


def _links(path: Path, test: str, code: str = CODE) -> dict[str, GraphEdge]:
    """Return the links of ``test_it`` by the name of their target."""
    _snapshot(path / "r", {"shop.py": code, "test_shop.py": test})
    snapshot, _ = build_facts(path / "r", "demo")
    names = {n.uid: n.properties.get("qualified_name") for n in snapshot.nodes}
    return {
        names[e.target_uid]: e
        for e in snapshot.edges
        if e.type == "TESTS" and names[e.source_uid] == "test_shop.test_it"
    }


def test_import_alone_is_not_reported_as_use(tmp_path: Path) -> None:
    link = _links(tmp_path, "from shop import unused\ndef test_it(): pass\n")["shop.unused"]

    assert link.properties["strength"] == "import"
    assert link.properties["exercised"] is False
    assert link.properties["import_lines"] == [0]
    assert link.properties["call_lines"] == []


def test_only_the_called_function_of_several_imports_is_exercised(tmp_path: Path) -> None:
    links = _links(
        tmp_path,
        "from shop import unused, used\n\ndef test_it():\n    used()\n",
    )

    assert {name: link.properties["exercised"] for name, link in links.items()} == {
        "shop.used": True,
        "shop.unused": False,
    }
    assert links["shop.used"].properties["strength"] == "call"
    assert links["shop.used"].properties["evidence_kinds"] == ["import", "call"]
    assert links["shop.used"].properties["call_lines"] == [3]
    assert links["shop.used"].properties["covered_lines"] == []


def test_method_call_on_an_object_links_only_what_is_known(tmp_path: Path) -> None:
    links = _links(
        tmp_path,
        "from shop import Box\ndef test_it():\n    box = Box()\n    box.open()\n",
    )

    # The class is created, but the type of "box" is not known statically.
    assert links["shop.Box"].properties["exercised"] is True
    assert "shop.Box.open" not in links


def test_indirect_and_unresolved_calls_are_not_reported_as_calls(tmp_path: Path) -> None:
    links = _links(
        tmp_path,
        "import shop\nfrom shop import used\n"
        "def test_it():\n    run = used\n    run()\n    getattr(shop, 'unused')()\n",
    )

    assert links["shop.used"].properties["exercised"] is False
    assert "shop.unused" not in links


def test_calls_made_by_a_fixture_are_not_reported_as_calls_of_the_test(
    tmp_path: Path,
) -> None:
    links = _links(
        tmp_path,
        "from pytest import fixture\nfrom shop import used\n"
        "@fixture\ndef thing():\n    return used()\n"
        "def test_it(thing): pass\n",
    )

    assert links["shop.used"].properties["strength"] == "import"
    assert links["shop.used"].properties["exercised"] is False


def test_matching_name_alone_is_not_reported_as_use(tmp_path: Path) -> None:
    link = _links(tmp_path, "def test_it(): pass\n", "def it(): pass\n")["shop.it"]

    assert link.properties["strength"] == "name"
    assert link.properties["exercised"] is False
