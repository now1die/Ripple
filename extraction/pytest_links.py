"""Find pytest tests, link them to the code they exercise, and read test results.

Evidence for a TESTS edge, from weakest to strongest:
  name      test_authenticate and a function called authenticate
  import    the test (file) imports the entity, per the resolved IMPORTS edges
  call      the test calls the entity, per the resolved CALLS edges
  coverage  the test really executed lines of the entity (per-test coverage)
One edge is stored per (test, entity) pair and keeps its strongest evidence.

Lines from Person 1 are zero-based; coverage.py lines are one-based.
"""

from __future__ import annotations

import fnmatch
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path, PurePosixPath

from extraction.ast_extractor import CodeEntity
from extraction.evidence_collector import make_evidence
from knowledge_graph.entity_ids import node_uid
from knowledge_graph.model import GraphEdge, GraphNode, GraphSnapshot

EXTRACTOR = "pytest-links"
_RANK = {"name": 1, "import": 2, "call": 3, "coverage": 4}
_TARGET_TYPES = {"function", "method", "class"}


def is_test_file(path: str) -> bool:
    name = PurePosixPath(path).name
    return fnmatch.fnmatch(name, "test_*.py") or fnmatch.fnmatch(name, "*_test.py")


def _dotted(path: str) -> str:
    return PurePosixPath(path).with_suffix("").as_posix().replace("/", ".")


def run_tests_with_coverage(root: Path, out_dir: Path) -> tuple[Path, Path]:
    """Run the target repository's tests once; return (junit xml, coverage json)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    junit, coverage_json = out_dir / "junit.xml", out_dir / "coverage.json"
    env = dict(os.environ, COVERAGE_FILE=str(out_dir / ".coverage"))
    for stale in (junit, coverage_json):
        stale.unlink(missing_ok=True)
    subprocess.run(
        [
            sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
            f"--junitxml={junit}", "--cov=.", "--cov-context=test", "--cov-report=",
        ],
        cwd=root, env=env, check=False,
    )
    if not junit.exists():
        raise RuntimeError("pytest did not write a report; are the target repository's dependencies installed?")
    subprocess.run(
        [sys.executable, "-m", "coverage", "json", "--show-contexts", "-o", str(coverage_json)],
        cwd=root, env=env, check=False,
    )
    if not coverage_json.exists():
        raise RuntimeError("coverage did not write a report; run: pip install pytest-cov")
    return junit, coverage_json


class _Index:
    """Lookups over Person 1's entities."""

    def __init__(self, analysis) -> None:
        self.entities: dict[str, CodeEntity] = {}
        self.module_of_file: dict[str, CodeEntity] = {}
        for extraction in analysis.extraction_results:
            for entity in extraction.entities:
                self.entities[entity.id] = entity
                if entity.type == "module":
                    self.module_of_file[entity.file_path] = entity
        self.relationships = [
            rel for extraction in analysis.extraction_results for rel in extraction.relationships
        ]
        # test entity id -> (pytest id, class name or None)
        self.tests: dict[str, tuple[str, str | None]] = {}
        for entity in self.entities.values():
            if entity.type not in {"function", "method"} or not is_test_file(entity.file_path):
                continue
            if entity.attributes.get("is_pytest_fixture") or not entity.name.startswith("test"):
                continue
            parent = self.entities.get(entity.attributes.get("parent_entity_id"))
            if parent is None:
                continue
            if entity.type == "function" and parent.type == "module":
                self.tests[entity.id] = (f"{entity.file_path}::{entity.name}", None)
            elif entity.type == "method" and parent.type == "class" and parent.name.startswith("Test"):
                self.tests[entity.id] = (f"{entity.file_path}::{parent.name}::{entity.name}", parent.name)

    def owning_test(self, entity_id: str | None) -> str | None:
        """Return the test containing this entity (itself or an enclosing one)."""
        seen = 0
        while entity_id is not None and seen < 20:
            if entity_id in self.tests:
                return entity_id
            entity = self.entities.get(entity_id)
            entity_id = entity.attributes.get("parent_entity_id") if entity else None
            seen += 1
        return None

    def is_target(self, entity: CodeEntity | None, allow_module: bool = False) -> bool:
        if entity is None or is_test_file(entity.file_path):
            return False
        return entity.type in _TARGET_TYPES or (allow_module and entity.type == "module")


def _static_evidence(index: _Index) -> dict[tuple[str, str], dict[str, set[int]]]:
    """(test entity id, target entity id) -> {kind: lines}."""
    found: dict[tuple[str, str], dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    tests_of_file: dict[str, list[str]] = defaultdict(list)
    for test_id in index.tests:
        tests_of_file[index.entities[test_id].file_path].append(test_id)

    for rel in index.relationships:
        if rel.resolution_status != "resolved" or rel.target_entity_id is None:
            continue
        target = index.entities.get(rel.target_entity_id)
        if rel.type == "CALLS" and index.is_target(target):
            owner = index.owning_test(rel.source_entity_id)
            if owner is not None:
                found[(owner, target.id)]["call"].add(rel.start_line)
        elif rel.type == "IMPORTS" and index.is_target(target, allow_module=True):
            source = index.entities.get(rel.source_entity_id)
            if source is None:
                continue
            owner = index.owning_test(source.id)
            if owner is not None:
                owners = [owner]
            elif source.type == "module" and is_test_file(source.file_path):
                owners = tests_of_file.get(source.file_path, [])
            else:
                owners = []
            for test_id in owners:
                found[(test_id, target.id)]["import"].add(rel.start_line)

    # Name match: test_authenticate -> authenticate, only when it is not a guess.
    by_name: dict[str, list[CodeEntity]] = defaultdict(list)
    for entity in index.entities.values():
        if index.is_target(entity):
            by_name[entity.name].append(entity)
    for test_id in index.tests:
        test = index.entities[test_id]
        wanted = test.name.removeprefix("test").lstrip("_")
        candidates = by_name.get(wanted, []) if wanted else []
        imported = {t for (tid, t), kinds in found.items() if tid == test_id and "import" in kinds}
        imported_files = {index.entities[t].file_path for t in imported}
        if len(candidates) > 1:
            candidates = [c for c in candidates if c.file_path in imported_files]
        if len(candidates) == 1:
            found[(test_id, candidates[0].id)]["name"].add(test.start_line)
    return found


def _normalize_cov_path(path: str, root: Path) -> str:
    path = path.replace("\\", "/")
    if os.path.isabs(path):
        try:
            return Path(path).resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return path
    return path.removeprefix("./")


def _coverage_evidence(
    index: _Index, coverage_path: Path, root: Path, test_by_pytest_id: dict[str, str]
) -> dict[tuple[str, str], set[int]]:
    """(test entity id, target entity id) -> covered one-based lines."""
    data = json.loads(coverage_path.read_text(encoding="utf-8"))
    contexts_by_file = {
        _normalize_cov_path(path, root): info.get("contexts", {})
        for path, info in data.get("files", {}).items()
    }
    found: dict[tuple[str, str], set[int]] = defaultdict(set)
    for entity in index.entities.values():
        if entity.type not in {"function", "method"} or not index.is_target(entity):
            continue
        contexts = contexts_by_file.get(entity.file_path, {})
        # The def line runs at import time, so only body lines count.
        for line in range(entity.start_line + 2, entity.end_line + 2):
            for context in contexts.get(str(line), []):
                node_id, _, phase = context.partition("|")
                if phase != "run":
                    continue
                node_id = node_id.split("[", 1)[0]
                test_id = test_by_pytest_id.get(node_id)
                if test_id is not None:
                    found[(test_id, entity.id)].add(line)
    return found


def _resolve_testcase(classname: str, name: str, test_files: list[str]) -> str | None:
    """Turn a junit classname and name into a pytest id like tests/test_a.py::TestX::test_m."""
    parts = classname.split(".") if classname else []
    name = name.split("[", 1)[0]
    for size in range(len(parts), 0, -1):
        module = ".".join(parts[:size])
        matches = [f for f in test_files if _dotted(f) == module]
        if not matches:
            matches = [f for f in test_files if _dotted(f).endswith("." + module)]
        if len(matches) == 1:
            rest = parts[size:]
            return "::".join([matches[0], *rest, name])
    return None


def _read_junit(junit_path: Path, test_files: list[str]):
    root = ET.parse(junit_path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    cases: dict[str, dict] = {}
    summary = {"total": 0, "failures": 0, "errors": 0, "skipped": 0, "timestamp": ""}
    for suite in suites:
        summary["timestamp"] = summary["timestamp"] or suite.get("timestamp", "")
        for case in suite.iter("testcase"):
            pytest_id = _resolve_testcase(case.get("classname", ""), case.get("name", ""), test_files)
            if pytest_id is None:
                continue
            if case.find("failure") is not None:
                outcome = "failed"
            elif case.find("error") is not None:
                outcome = "error"
            elif case.find("skipped") is not None:
                outcome = "skipped"
            else:
                outcome = "passed"
            record = cases.setdefault(pytest_id, {"outcomes": [], "seconds": 0.0})
            record["outcomes"].append(outcome)
            record["seconds"] += float(case.get("time") or 0.0)
            summary["total"] += 1
            summary["failures"] += outcome == "failed"
            summary["errors"] += outcome == "error"
            summary["skipped"] += outcome == "skipped"
    return cases, summary


def _overall(outcomes: list[str]) -> str:
    for outcome in ("failed", "error"):
        if outcome in outcomes:
            return outcome
    return "skipped" if set(outcomes) == {"skipped"} else "passed"


def build_test_facts(
    analysis,
    snapshot: GraphSnapshot,
    junit_path: Path | None = None,
    coverage_path: Path | None = None,
    root: Path | None = None,
) -> tuple[list[GraphNode], list[GraphEdge], dict[str, int]]:
    """Return Test nodes, TESTS edges, and (with a report) CIRun and OBSERVED_IN facts."""
    repository = snapshot.repository
    index = _Index(analysis)
    root = root or Path(analysis.repository_path)
    nodes: dict[str, GraphNode] = {}
    edges: dict[str, GraphEdge] = {}
    test_uid: dict[str, str] = {}
    test_by_pytest_id: dict[str, str] = {}

    for entity_id, (pytest_id, class_name) in index.tests.items():
        entity = index.entities[entity_id]
        uid = node_uid(repository, f"test:{pytest_id}")
        test_uid[entity_id] = uid
        test_by_pytest_id[pytest_id] = entity_id
        properties = {
            "name": entity.name,
            "qualified_name": entity.qualified_name,
            "pytest_id": pytest_id,
            "file_path": entity.file_path,
            "start_line": entity.start_line,
            "end_line": entity.end_line,
            "entity_uid": node_uid(repository, entity.id),
            "is_parameterized": bool(entity.attributes.get("is_parameterized_test")),
            "extractors": [EXTRACTOR],
        }
        if class_name:
            properties["class_name"] = class_name
        nodes[uid] = GraphNode(uid, "Test", properties)

    static = _static_evidence(index)
    coverage: dict[tuple[str, str], set[int]] = {}
    extra_nodes: list[GraphNode] = []
    coverage_evidence_uid = None
    if coverage_path is not None:
        coverage = _coverage_evidence(index, coverage_path, root, test_by_pytest_id)
        evidence = make_evidence(snapshot, "coverage", tool="coverage.py", report=coverage_path.name)
        extra_nodes.append(evidence)
        coverage_evidence_uid = evidence.uid

    for key in sorted(set(static) | set(coverage)):
        test_id, target_id = key
        kinds = {kind: set(lines) for kind, lines in static.get(key, {}).items()}
        if key in coverage:
            kinds["coverage"] = coverage[key]
        strongest = max(kinds, key=_RANK.__getitem__)
        source_uid, target_uid = test_uid[test_id], node_uid(repository, target_id)
        properties = {
            "strength": strongest,
            "evidence_kinds": sorted(kinds, key=_RANK.__getitem__),
            "file_path": index.entities[test_id].file_path,
            "lines": sorted(kinds.get("call") or [index.entities[test_id].start_line]),
            "extractors": [EXTRACTOR] + (["coverage"] if "coverage" in kinds else []),
        }
        if "coverage" in kinds and coverage_evidence_uid:
            properties["evidence_uids"] = [coverage_evidence_uid]
        edge = GraphEdge("TESTS", source_uid, target_uid, properties)
        edges[edge.uid] = edge

    report = {"tests": len(index.tests), "tests_edges": len(edges), "unmatched_results": 0}
    if junit_path is not None:
        test_files = sorted({index.entities[t].file_path for t in index.tests})
        cases, summary = _read_junit(junit_path, test_files)
        evidence = make_evidence(snapshot, "pytest-junit", tool="pytest", report=junit_path.name)
        run_uid = node_uid(repository, f"cirun:{snapshot.commit_hash[:12]}:local-pytest")
        extra_nodes.append(evidence)
        extra_nodes.append(
            GraphNode(
                run_uid,
                "CIRun",
                {
                    "source": "local-pytest",
                    "commit_hash": snapshot.commit_hash,
                    "started_at": summary["timestamp"],
                    "total": summary["total"],
                    "failures": summary["failures"],
                    "errors": summary["errors"],
                    "skipped": summary["skipped"],
                    "evidence_uids": [evidence.uid],
                    "extractors": ["junit-xml"],
                },
            )
        )
        for pytest_id, record in cases.items():
            entity_id = test_by_pytest_id.get(pytest_id)
            if entity_id is None:
                report["unmatched_results"] += 1
                continue
            edge = GraphEdge(
                "OBSERVED_IN",
                test_uid[entity_id],
                run_uid,
                {
                    "outcome": _overall(record["outcomes"]),
                    "duration_seconds": round(record["seconds"], 4),
                    "case_count": len(record["outcomes"]),
                    "file_path": index.entities[entity_id].file_path,
                    "extractors": ["junit-xml"],
                    "evidence_uids": [evidence.uid],
                },
            )
            edges[edge.uid] = edge
    return [*nodes.values(), *extra_nodes], list(edges.values()), report
