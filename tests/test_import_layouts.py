"""Import resolution for src layouts and names re-exported by packages."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_graph_normalization import _snapshot

CORE = "def work(): pass\nclass Tool:\n    def use(self): pass\n"
APP = "from shop import work, Tool\ndef run():\n    work()\n    Tool()\n"


def _links(path: Path, files: dict[str, str], edge_type: str) -> set[tuple[str, str]]:
    snapshot = _snapshot(path / "r", files)
    names = {n.uid: n.properties.get("qualified_name", n.uid) for n in snapshot.nodes}
    return {
        (names[e.source_uid], names[e.target_uid])
        for e in snapshot.edges
        if e.type == edge_type
    }


def _claims(path: Path, files: dict[str, str]) -> dict[tuple[str, str], str]:
    return {
        (n.properties["claim_type"], n.properties["target_name"]): n.properties["status"]
        for n in _snapshot(path / "r", files).nodes
        if n.label == "CandidateClaim"
    }


@pytest.mark.parametrize(
    ("root", "prefix"),
    [("", ""), ("src/", "src."), ("packages/shop/src/", "packages.shop.src.")],
)
def test_reexported_function_and_class_resolve_in_every_layout(
    tmp_path: Path, root: str, prefix: str
) -> None:
    files = {
        f"{root}shop/__init__.py": "from .core import work, Tool\n",
        f"{root}shop/core.py": CORE,
        "app.py": APP,
    }

    assert _links(tmp_path, files, "CALLS") == {
        ("app.run", f"{prefix}shop.core.work"),
        ("app.run", f"{prefix}shop.core.Tool"),
    }


def test_src_layout_resolves_modules_nested_packages_and_attributes(
    tmp_path: Path,
) -> None:
    files = {
        "src/shop/__init__.py": "",
        "src/shop/a/__init__.py": "",
        "src/shop/a/b.py": "from ..util import helper\ndef deep():\n    helper()\n",
        "src/shop/util.py": "def helper(): pass\n",
        "src/single.py": "def alone(): pass\n",
        "tests/test_all.py": (
            "import shop.a.b\nimport single\n"
            "def test_it():\n    shop.a.b.deep()\n    single.alone()\n"
        ),
    }

    assert _links(tmp_path, files, "CALLS") == {
        ("src.shop.a.b.deep", "src.shop.util.helper"),
        ("tests.test_all.test_it", "src.shop.a.b.deep"),
        ("tests.test_all.test_it", "src.single.alone"),
    }


def test_src_that_is_a_package_is_not_a_layout(tmp_path: Path) -> None:
    files = {
        "src/__init__.py": "",
        "src/shop.py": "def work(): pass\n",
        "app.py": "from shop import work\nfrom src.shop import work as ok\nwork()\nok()\n",
    }

    assert _links(tmp_path, files, "CALLS") == {("app", "src.shop.work")}
    assert _claims(tmp_path, files)[("CALLS", "work")] == "unresolved"


def test_same_name_in_src_and_at_the_top_is_ambiguous(tmp_path: Path) -> None:
    files = {
        "src/shop/core.py": "def work(): pass\n",
        "shop/core.py": "def work(): pass\n",
        "app.py": "from shop.core import work\nwork()\n",
    }

    assert _links(tmp_path, files, "CALLS") == set()
    assert _claims(tmp_path, files)[("CALLS", "work")] == "ambiguous"


def test_reexports_follow_aliases_chains_and_package_attributes(tmp_path: Path) -> None:
    files = {
        "shop/__init__.py": "from .api import act\nfrom . import core\n",
        "shop/api.py": "from .core import work as act\n",
        "shop/core.py": CORE,
        "app.py": (
            "import shop\nfrom shop import act, core\n"
            "def one():\n    act()\ndef two():\n    shop.act()\ndef three():\n    core.work()\n"
        ),
    }

    assert _links(tmp_path, files, "CALLS") == {
        ("app.one", "shop.core.work"),
        ("app.two", "shop.core.work"),
        ("app.three", "shop.core.work"),
    }


def test_reexported_function_wins_over_submodule_of_the_same_name(tmp_path: Path) -> None:
    files = {
        "shop/__init__.py": "from .work import work\n",
        "shop/work.py": "def work(): pass\n",
        "app.py": "from shop import work\ndef run():\n    work()\n",
    }

    assert ("app", "shop.work.work") in _links(tmp_path, files, "IMPORTS")
    assert _links(tmp_path, files, "CALLS") == {("app.run", "shop.work.work")}


def test_reexported_base_class_and_its_method_resolve(tmp_path: Path) -> None:
    files = {
        "src/shop/__init__.py": "from .core import Tool\n",
        "src/shop/core.py": CORE,
        "app.py": (
            "from shop import Tool\n"
            "class Mine(Tool):\n    def go(self):\n        self.use()\n"
        ),
    }

    assert _links(tmp_path, files, "INHERITS") == {("app.Mine", "src.shop.core.Tool")}
    assert _links(tmp_path, files, "CALLS") == {
        ("app.Mine.go", "src.shop.core.Tool.use")
    }


def test_circular_imports_end_and_real_targets_still_resolve(tmp_path: Path) -> None:
    files = {
        "a.py": "from b import ghost, real\n",
        "b.py": "from a import ghost\ndef real():\n    ghost()\n",
        "app.py": "from a import ghost, real\nghost()\nreal()\n",
    }

    assert _links(tmp_path, files, "CALLS") == {("app", "b.real")}
    assert _claims(tmp_path, files)[("CALLS", "ghost")] == "unresolved"


@pytest.mark.parametrize(
    ("init", "status"),
    [
        ("try:\n    from .a import f\nexcept ImportError:\n    from .b import f\n", "ambiguous"),
        ("from .a import f\nf = wrap(f)\n", "unresolved"),
        ("from .a import f\nfrom .b import *\n", "unresolved"),
        ("from .missing import f\n", "unresolved"),
        ("from external_package import f\n", "unresolved"),
        ("from .a import *\n", "unresolved"),
        ("from .a import f\nx = = 1\n", "unresolved"),
    ],
)
def test_uncertain_reexports_are_not_guessed(
    tmp_path: Path, init: str, status: str
) -> None:
    files = {
        "shop/__init__.py": init,
        "shop/a.py": "def f(): pass\n",
        "shop/b.py": "def f(): pass\n",
        "app.py": "from shop import f\nf()\n",
    }

    assert ("app", "shop.a.f") not in _links(tmp_path, files, "CALLS")
    assert _claims(tmp_path, files)[("CALLS", "f")] == status


def test_missing_modules_stay_unresolved(tmp_path: Path) -> None:
    files = {
        "src/shop/__init__.py": "",
        "app.py": "from shop.nowhere import f\nimport shop.gone\nf()\n",
    }

    claims = _claims(tmp_path, files)
    assert claims[("IMPORTS", "shop.nowhere:f")] == "unresolved"
    assert claims[("IMPORTS", "shop.gone")] == "unresolved"
    assert claims[("CALLS", "f")] == "unresolved"
