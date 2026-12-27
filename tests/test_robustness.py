"""Unusual input must neither stop the analysis, slow it down, nor change its meaning."""

from __future__ import annotations

import importlib.metadata
import re
import subprocess
import time
from pathlib import Path

import pytest

from extraction.facts_export import build_facts
from extraction.languages import python as python_adapter
from extraction.phase1_export import export_phase1
from ingestion.pipeline import analyze_repository
from main import main
from tests.language_helpers import analyze

ROOT = Path(__file__).parents[1]
# Nested more deeply than Python's recursion allows.
UNREADABLE = "x = " + "(" * 3000 + "1" + ")" * 3000 + "\n"


def _commit(root: Path, files: dict[str, str]) -> Path:
    if not (root / ".git").exists():
        root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
    for path, source in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(source, encoding="utf-8")
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "x"], check=True)
    return root


# Files that cannot be analyzed


def test_one_unreadable_file_does_not_stop_the_others(tmp_path: Path) -> None:
    root = _commit(
        tmp_path / "r",
        {
            "deep.py": UNREADABLE,
            "good.py": "def f(): pass\ndef g(): f()\n",
            "user.py": "from deep import x\n",
        },
    )
    analysis = analyze_repository(root)

    assert [file.file_path for file in analysis.failed_files] == ["deep.py"]
    assert "RecursionError" in analysis.failed_files[0].failure
    assert analysis.incomplete_files == ("deep.py",)

    snapshot, _ = build_facts(root, "demo")
    assert snapshot.collection_statuses["code"] == "partial"
    assert snapshot.incomplete_files["code"] == ["deep.py"]
    labels = {(node.label, node.properties.get("file_path")) for node in snapshot.nodes}
    assert ("Module", "deep.py") in labels
    assert ("Function", "good.py") in labels
    # The module exists, so an import of it must not look like a library.
    assert not [node for node in snapshot.nodes if node.label == "ExternalModule"]


def test_an_unreadable_file_keeps_the_id_of_its_module(tmp_path: Path) -> None:
    root = _commit(tmp_path / "r", {"pkg/deep.py": "x = 1\n"})
    [before] = analyze_repository(root).extraction_results
    _commit(root, {"pkg/deep.py": UNREADABLE})
    [after] = analyze_repository(root).extraction_results
    assert after.parse_status.has_error
    assert after.entities[0].id == before.entities[0].id


def test_unreadable_files_are_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _commit(tmp_path / "r", {"deep.py": UNREADABLE, "good.py": "x = 1\n"})
    assert main([str(root)]) == 0
    output = capsys.readouterr().out
    assert "Files that could not be analyzed: 1\n  deep.py: RecursionError" in output
    assert "Files with syntax errors: 0" in output

    export_phase1(root, tmp_path / "out", "demo")
    assert "Could not analyze deep.py: RecursionError" in capsys.readouterr().err


def test_running_out_of_memory_is_not_hidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object) -> None:
        raise MemoryError

    monkeypatch.setattr(python_adapter, "parse_source", fail)
    with pytest.raises(MemoryError):
        analyze_repository(_commit(tmp_path / "r", {"a.py": "x = 1\n"}))


@pytest.mark.parametrize(
    "files",
    [
        {"tsconfig.json": "[" * 100_000, "a.ts": "function f() {}\nfunction g() { f(); }"},
        {"package.json": '{"a":' * 100_000, "a.ts": "function f() {}\nfunction g() { f(); }"},
        {"Cargo.toml": "a = " + "[" * 50_000, "src/lib.rs": "fn f() {}\nfn g() { f(); }"},
        {"Cargo.toml": "a = " + "9" * 5000, "src/lib.rs": "fn f() {}\nfn g() { f(); }"},
    ],
    ids=["tsconfig", "package", "cargo", "cargo-number"],
)
def test_unreadable_settings_are_ignored(files: dict[str, str]) -> None:
    source = next(path for path in files if path.endswith((".ts", ".rs")))
    assert analyze(files).calls(source) == {"f": f"{source}::f"}


# Base types and re-exports

LEVELS = 40
LONG = 1500


def _lattice(first: str, both: str) -> str:
    """Return types that each have two bases, so 2**LEVELS ways lead to the first."""
    levels = [both.format(name=name, i=i, j=i - 1) for i in range(1, LEVELS) for name in "IJ"]
    return first + "".join(levels)


@pytest.mark.parametrize(
    ("path", "source"),
    [
        (
            "A.java",
            _lattice(
                "interface I0 { void z(); } interface J0 {}\n",
                "interface {name}{i} extends I{j}, J{j} {{}}\n",
            )
            + f"class M {{ void m(I{LEVELS - 1} i) {{ i.z(); }} }}",
        ),
        (
            "a.cpp",
            _lattice(
                "struct I0 { void z(); }; struct J0 {};\n",
                "struct {name}{i} : I{j}, J{j} {{}};\n",
            )
            + f"void m(I{LEVELS - 1} i) {{ i.z(); }}",
        ),
        (
            "a.py",
            _lattice(
                "class I0:\n    def z(self): pass\nclass J0: pass\n",
                "class {name}{i}(I{j}, J{j}): pass\n",
            )
            + f"class M(I{LEVELS - 1}):\n    def m(self): self.z()\n",
        ),
    ],
    ids=["java", "cpp", "python"],
)
def test_many_paths_to_a_base_type_are_fast(path: str, source: str) -> None:
    started = time.perf_counter()
    [target] = analyze({path: source}).calls(path).values()
    assert target == f"{path}::I0.z"
    assert time.perf_counter() - started < 10


def test_long_chains_of_base_types_are_followed() -> None:
    java = "class A0 { void z() {} }\n" + "".join(
        f"class A{i} extends A{i - 1} {{}}\n" for i in range(1, LONG)
    )
    python = "class A0:\n    def z(self): pass\n" + "".join(
        f"class A{i}(A{i - 1}): pass\n" for i in range(1, LONG)
    )
    found = analyze(
        {
            "A.java": java + f"class M {{ void m(A{LONG - 1} a) {{ a.z(); }} }}",
            "a.py": python + f"class M(A{LONG - 1}):\n    def m(self): self.z()\n",
        }
    )
    assert found.calls("A.java") == {"a.z": "A.java::A0.z"}
    assert found.calls("a.py") == {"self.z": "a.py::A0.z"}


def test_types_that_extend_each_other_end_the_search() -> None:
    source = "class A extends B {} class B extends A { void m() { z(); } }"
    assert analyze({"A.java": source}).calls("A.java") == {"z": "unresolved"}


def test_many_paths_to_an_export_are_fast() -> None:
    files = {
        f"{name}{i}.js": f"export * from './a{i + 1}.js';\nexport * from './b{i + 1}.js';"
        for i in range(LEVELS)
        for name in "ab"
    }
    files |= {
        f"a{LEVELS}.js": "export function f() {}",
        f"b{LEVELS}.js": "",
        "x.js": "import { f } from './a0.js';\nfunction g() { f(); }",
    }
    started = time.perf_counter()
    assert analyze(files).calls("x.js") == {"f": f"a{LEVELS}.js::f"}
    assert time.perf_counter() - started < 10


def test_very_long_chains_of_exports_stay_unresolved() -> None:
    files = {f"m{i}.js": f"export * from './m{i + 1}.js';" for i in range(LONG)}
    files |= {
        f"m{LONG}.js": "export function f() {}",
        "x.js": "import { f } from './m0.js';\nfunction g() { f(); }",
    }
    assert analyze(files).calls("x.js") == {"f": "unresolved"}


# Identities


def _ids(path: str, source: str) -> dict[tuple[object, ...], str]:
    return {
        (entity.qualified_name, *(item["source"] for item in entity.attributes["parameters"])):
        entity.id
        for entity in analyze({path: source}).results[path].entities
        if entity.type in {"function", "method"}
    }


@pytest.mark.parametrize(
    ("path", "overloads", "added", "wrap"),
    [
        ("A.java", ["void f(int x) {}", "void f(String x) {}"], "void f(long x) {}", "class A {{ {} }}"),
        ("a.kt", ["fun f(x: Int) {}", "fun f(x: String) {}"], "fun f(x: Long) {}", "class A {{\n{}\n}}"),
        ("a.cs", ["void F(int x) {}", "void F(string x) {}"], "void F(long x) {}", "class A {{ {} }}"),
        ("a.cpp", ["void f(int x) {}", "void f(char x) {}"], "void f(long x) {}", "struct A {{ {} }};"),
        ("a.swift", ["func f(x: Int) {}", "func f(x: String) {}"], "func f(x: Bool) {}", "class A {{\n{}\n}}"),
    ],
    ids=["java", "kotlin", "csharp", "cpp", "swift"],
)
def test_a_new_overload_does_not_take_the_id_of_another(
    path: str, overloads: list[str], added: str, wrap: str
) -> None:
    before = _ids(path, wrap.format("\n".join(overloads)))
    after = _ids(path, wrap.format("\n".join([added, *overloads])))
    assert len(before) == 2 and len(set(after.values())) == 3
    assert before.items() <= after.items()


def test_overloads_with_the_same_types_and_other_labels_are_told_apart() -> None:
    def ids(*labels: str) -> dict[object, str]:
        body = "\n".join(f"func f({label} x: Int) {{}}" for label in labels)
        entities = analyze({"a.swift": f"class A {{\n{body}\n}}"}).results["a.swift"].entities
        return {
            entity.source_range: entity.id for entity in entities if entity.type == "method"
        }

    before, after = ids("at", "by"), ids("of", "at", "by")
    assert len(set(after.values())) == 3
    assert before.items() <= after.items()


def test_a_function_without_overloads_keeps_its_id_when_its_types_change() -> None:
    before = _ids("A.java", "class A { void f(int x) {} }")
    after = _ids("A.java", "class A { void f(long x, int y) {} }")
    assert list(before.values()) == list(after.values())


# Dependencies


def test_the_grammar_versions_are_fixed_and_installed() -> None:
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    grammars = [line for line in lines if line.startswith("tree-sitter")]
    assert len(grammars) > 10
    for line in grammars:
        match = re.fullmatch(r"([\w-]+)==([\d.]+)", line)
        assert match, f"{line} has no exact version."
        assert importlib.metadata.version(match[1]) == match[2], f"Install {line}."
