"""Find tests, link them to the code they exercise, and read test results.

Evidence for a TESTS edge, from weakest to strongest:
  name      test_authenticate and a function called authenticate
  import    the test (file) imports the entity, per the resolved IMPORTS edges
  call      the test calls the entity, per the resolved CALLS edges
  coverage  the test really executed lines of the entity (per-test coverage)
One edge is stored per (test, entity) pair and keeps its strongest evidence.

Only the last two say that the test uses the entity, so only they set
``exercised``. A call seen in the source may still not run, for example in a
skipped test; only coverage shows execution. A name or import is just a hint. An
import at the top of a file is linked to every test in that file. Calls made by
fixtures, or on objects whose class is not known, are not linked to the test.

Tests are found for every analyzed language, by the adapters. Test names are only
compared, and results and coverage only read, for pytest.

Lines from Person 1 are zero-based; coverage.py lines are one-based.
"""

from __future__ import annotations

import fnmatch
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Literal, TypedDict

from extraction.ast_extractor import CodeEntity
from extraction.evidence_collector import make_evidence
from extraction.secret_redaction import redact_text
from knowledge_graph.entity_ids import node_uid
from knowledge_graph.model import GraphEdge, GraphNode, GraphSnapshot

EXTRACTOR = "pytest-links"
OTHER_EXTRACTOR = "test-links"
_RANK = {"name": 1, "import": 2, "call": 3, "coverage": 4}
_EXERCISING_KINDS = {"call", "coverage"}
_TARGET_TYPES = {"function", "method", "class"}


class TestFactsReport(TypedDict):
    tests: int
    tests_edges: int
    unmatched_results: int
    test_results_status: Literal["complete", "not_collected"]
    coverage_status: Literal["complete", "failed", "not_collected"]


def is_test_file(path: str) -> bool:
    name = PurePosixPath(path).name
    return fnmatch.fnmatch(name, "test_*.py") or fnmatch.fnmatch(name, "*_test.py")


def _dotted(path: str) -> str:
    return PurePosixPath(path).with_suffix("").as_posix().replace("/", ".")


def run_tests_with_coverage(
    root: Path,
    out_dir: Path,
    commit_hash: str | None = None,
) -> tuple[Path, Path]:
    """Run tests from a detached checkout of one commit.

    The reports are written outside the temporary checkout and remain available
    after it is removed.
    """
    root = root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    junit, coverage_json = out_dir / "junit.xml", out_dir / "coverage.json"
    env = dict(os.environ, COVERAGE_FILE=str(out_dir / ".coverage"))
    metadata_path = out_dir / "test-run.json"
    for stale in (junit, coverage_json, metadata_path):
        stale.unlink(missing_ok=True)

    if commit_hash is None:
        result = subprocess.run(
            ("git", "-C", str(root), "rev-parse", "--verify", "HEAD^{commit}"),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Could not identify the repository commit for tests: "
                f"{result.stderr.strip()}"
            )
        commit_hash = result.stdout.strip()

    run_id = uuid.uuid4().hex
    started_at = datetime.now(timezone.utc).isoformat()
    started_clock = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="evomind-test-checkout-") as directory:
        checkout = Path(directory) / "repository"
        clone = subprocess.run(
            ("git", "clone", "--shared", "--no-checkout", str(root), str(checkout)),
            capture_output=True,
            text=True,
            check=False,
        )
        if clone.returncode != 0:
            raise RuntimeError(f"Could not create committed test checkout: {clone.stderr.strip()}")
        checkout_result = subprocess.run(
            ("git", "-C", str(checkout), "checkout", "--detach", commit_hash),
            capture_output=True,
            text=True,
            check=False,
        )
        if checkout_result.returncode != 0:
            raise RuntimeError(
                f"Could not check out commit {commit_hash} for tests: "
                f"{checkout_result.stderr.strip()}"
            )
        checked_out_hash = subprocess.run(
            ("git", "-C", str(checkout), "rev-parse", "--verify", "HEAD^{commit}"),
            capture_output=True,
            text=True,
            check=False,
        )
        if checked_out_hash.returncode != 0 or checked_out_hash.stdout.strip() != commit_hash:
            raise RuntimeError(
                f"Test checkout does not match analyzed commit {commit_hash}."
            )

        pytest_command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"--junitxml={junit}",
            "--cov=.",
            "--cov-context=test",
            "--cov-report=",
        ]
        coverage_command = [
            sys.executable,
            "-m",
            "coverage",
            "json",
            "--show-contexts",
            "-o",
            str(coverage_json),
        ]
        pytest_result = subprocess.run(
            pytest_command,
            cwd=checkout,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        coverage_result = subprocess.run(
            coverage_command,
            cwd=checkout,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        finished_at = datetime.now(timezone.utc).isoformat()
        duration_seconds = round(time.monotonic() - started_clock, 4)
        checkout_commit_hash = checked_out_hash.stdout.strip()

    metadata_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "commit_hash": commit_hash,
                "tested_commit_sha": commit_hash,
                "checkout_commit_sha": checkout_commit_hash,
                "started_at": started_at,
                "finished_at": finished_at,
                "duration_seconds": duration_seconds,
                "pytest_exit_code": pytest_result.returncode,
                "coverage_exit_code": coverage_result.returncode,
                "junit_sha256": (
                    _sha256_file(junit) if junit.is_file() else None
                ),
                "coverage_sha256": (
                    _sha256_file(coverage_json)
                    if coverage_json.is_file()
                    else None
                ),
                "pytest_command": pytest_command,
                "coverage_command": coverage_command,
                "environment": {
                    "python_version": platform.python_version(),
                    "python_implementation": platform.python_implementation(),
                    "platform": platform.platform(),
                    "pytest_version": _distribution_version("pytest"),
                    "coverage_version": _distribution_version("coverage"),
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if not junit.exists():
        raise RuntimeError(
            "pytest did not write a report; are the target repository's "
            "dependencies installed? "
            f"Exit code: {pytest_result.returncode}. "
            f"{redact_text(pytest_result.stderr.strip())}"
        )
    if coverage_result.returncode == 0 and not coverage_json.exists():
        raise RuntimeError(
            "coverage exited successfully without writing its JSON report. "
            f"stderr: {redact_text(coverage_result.stderr.strip())}"
        )
    return junit, coverage_json


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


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
        # test entity id -> (test id, class name or None)
        self.tests: dict[str, tuple[str, str | None]] = {}
        self.pytest_tests: set[str] = set()
        self._add_marked_tests()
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

        self.pytest_tests = {
            test_id for test_id in self.tests if not self.entities[test_id].attributes.get("is_test")
        }

    def _add_marked_tests(self) -> None:
        """Add the tests that the language adapters found."""
        used: dict[str, int] = {}
        for entity in self.entities.values():
            if not entity.attributes.get("is_test"):
                continue
            module = self.module_of_file[entity.file_path]
            name = entity.qualified_name.removeprefix(f"{module.qualified_name}.")
            test_id = f"{entity.file_path}::{name}"
            used[test_id] = used.get(test_id, 0) + 1
            if used[test_id] > 1:
                test_id += f"#{used[test_id]}"
            self.tests[entity.id] = (test_id, None)

    @staticmethod
    def is_test_code(entity: CodeEntity) -> bool:
        return is_test_file(entity.file_path) or bool(entity.attributes.get("is_test_code"))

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
        if entity is None or self.is_test_code(entity):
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
            elif source.type == "module" and index.is_test_code(source):
                owners = tests_of_file.get(source.file_path, [])
            else:
                owners = []
            for test_id in owners:
                found[(test_id, target.id)]["import"].add(rel.start_line)

    # Name match: test_authenticate -> authenticate, only when it is not a guess.
    by_name: dict[str, list[CodeEntity]] = defaultdict(list)
    for entity in index.entities.values():
        if index.is_target(entity) and "language" not in entity.attributes:
            by_name[entity.name].append(entity)
    for test_id in index.pytest_tests:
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _coverage_evidence(
    index: _Index, coverage_path: Path, root: Path, test_by_pytest_id: dict[str, str]
) -> dict[tuple[str, str], set[int]]:
    """(test entity id, target entity id) -> covered one-based lines."""
    data = json.loads(coverage_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Coverage report {coverage_path} must be a JSON object.")
    metadata = data.get("meta", {})
    files = data.get("files", {})
    if not isinstance(metadata, dict) or not isinstance(files, dict):
        raise ValueError(f"Coverage report {coverage_path} has an invalid structure.")
    coverage_root = metadata.get("root") or str(root)
    if not isinstance(coverage_root, str):
        raise ValueError(f"Coverage report {coverage_path} has an invalid root.")
    contexts_by_file: dict[str, dict[str, list[str]]] = {}
    for path, info in files.items():
        if not isinstance(path, str) or not isinstance(info, dict):
            raise ValueError(
                f"Coverage report {coverage_path} has an invalid file entry."
            )
        contexts = info.get("contexts", {})
        if not isinstance(contexts, dict) or any(
            not isinstance(line, str)
            or not isinstance(found, list)
            or any(not isinstance(context, str) for context in found)
            for line, found in contexts.items()
        ):
            raise ValueError(
                f"Coverage report {coverage_path} has invalid test contexts."
            )
        contexts_by_file[
            _normalize_cov_path(path, Path(coverage_root))
        ] = contexts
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
    try:
        root = ET.parse(junit_path).getroot()
    except ET.ParseError as error:
        raise ValueError(f"Could not parse JUnit report {junit_path}: {error}") from error
    timestamp = next(
        (suite.get("timestamp", "") for suite in root.iter("testsuite") if suite.get("timestamp")),
        "",
    )
    unique_cases: dict[str, dict] = {}
    for case in root.iter("testcase"):
        classname = case.get("classname", "")
        name = case.get("name", "")
        pytest_id = _resolve_testcase(classname, name, test_files)
        base_name = name.split("[", 1)[0]
        parameter_suffix = name[len(base_name) :]
        case_id = (
            f"{pytest_id}{parameter_suffix}"
            if pytest_id is not None
            else f"{classname}::{name}"
        )
        if case.find("error") is not None:
            outcome = "error"
        elif case.find("failure") is not None:
            outcome = "failed"
        elif case.find("skipped") is not None:
            outcome = "skipped"
        else:
            outcome = "passed"
        try:
            duration = float(case.get("time") or 0.0)
        except ValueError as error:
            raise ValueError(
                f"JUnit testcase {case_id!r} has an invalid time value."
            ) from error
        record = unique_cases.setdefault(
            case_id,
            {"pytest_id": pytest_id, "outcomes": set(), "seconds": 0.0},
        )
        record["outcomes"].add(outcome)
        record["seconds"] = max(record["seconds"], duration)

    cases: dict[str, dict] = {}
    summary = {
        "total": len(unique_cases),
        "passed": 0,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
        "unmatched": 0,
        "timestamp": timestamp,
    }
    for record in unique_cases.values():
        outcome = _overall(list(record["outcomes"]))
        summary_key = {"failed": "failures", "error": "errors"}.get(outcome, outcome)
        summary[summary_key] += 1
        pytest_id = record["pytest_id"]
        if pytest_id is None:
            summary["unmatched"] += 1
            continue
        test_record = cases.setdefault(
            pytest_id,
            {"outcomes": [], "seconds": 0.0},
        )
        test_record["outcomes"].append(outcome)
        test_record["seconds"] += record["seconds"]
    return cases, summary


def _overall(outcomes: list[str]) -> str:
    for outcome in ("error", "failed"):
        if outcome in outcomes:
            return outcome
    return "skipped" if set(outcomes) == {"skipped"} else "passed"


def _read_run_metadata(
    report_path: Path,
    snapshot: GraphSnapshot,
    report_hash_field: Literal["junit_sha256", "coverage_sha256"],
) -> dict:
    metadata_path = report_path.with_name("test-run.json")
    if not metadata_path.exists():
        raise ValueError(
            f"Test report {report_path} requires matching test-run.json metadata "
            "to verify its source snapshot."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Test run metadata {metadata_path} must be a JSON object.")
    for key in ("commit_hash", "tested_commit_sha", "checkout_commit_sha"):
        if metadata.get(key) != snapshot.commit_hash:
            raise ValueError(
                "Test results were collected for a different commit than "
                f"the analyzed snapshot ({key})."
            )
    for key in ("pytest_exit_code", "coverage_exit_code"):
        value = metadata.get(key)
        if value is not None and type(value) is not int:
            raise ValueError(
                f"Test run metadata {metadata_path} has an invalid {key}."
            )
    run_id = metadata.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError(
            f"Test run metadata {metadata_path} has no valid run_id."
        )

    report_hash = metadata.get(report_hash_field)
    if report_path.is_file():
        if not isinstance(report_hash, str) or _sha256_file(report_path) != report_hash:
            raise ValueError(
                f"Test report {report_path} does not match its test-run.json metadata."
            )
    elif (
        report_hash is not None
        or report_hash_field != "coverage_sha256"
        or metadata.get("coverage_exit_code") in {None, 0}
    ):
        raise ValueError(
            f"Test report {report_path} is missing despite its test-run.json metadata."
        )
    return metadata


def build_test_facts(
    analysis,
    snapshot: GraphSnapshot,
    junit_path: Path | None = None,
    coverage_path: Path | None = None,
    root: Path | None = None,
) -> tuple[list[GraphNode], list[GraphEdge], TestFactsReport]:
    """Return Test nodes, TESTS edges, and (with a report) CIRun and OBSERVED_IN facts."""
    repository = snapshot.repository
    index = _Index(analysis)
    root = root or Path(analysis.repository_path)
    run_metadata = None
    if junit_path is not None:
        run_metadata = _read_run_metadata(
            junit_path,
            snapshot,
            "junit_sha256",
        )
    if coverage_path is not None:
        coverage_metadata = _read_run_metadata(
            coverage_path,
            snapshot,
            "coverage_sha256",
        )
        if (
            run_metadata is not None
            and run_metadata["run_id"] != coverage_metadata["run_id"]
        ):
            raise ValueError(
                "JUnit and coverage reports belong to different test runs."
            )
        run_metadata = run_metadata or coverage_metadata
    nodes: dict[str, GraphNode] = {}
    edges: dict[str, GraphEdge] = {}
    test_uid: dict[str, str] = {}
    test_by_pytest_id: dict[str, str] = {}

    for entity_id, (pytest_id, class_name) in index.tests.items():
        entity = index.entities[entity_id]
        uid = node_uid(repository, f"test:{pytest_id}")
        test_uid[entity_id] = uid
        is_pytest = entity_id in index.pytest_tests
        framework = "pytest" if is_pytest else entity.attributes["test_framework"]
        if is_pytest:
            test_by_pytest_id[pytest_id] = entity_id
        properties = {
            "name": entity.name,
            "qualified_name": entity.qualified_name,
            "test_id": pytest_id,
            "language": entity.attributes.get("language", "python"),
            "framework": framework,
            "file_path": entity.file_path,
            "start_line": entity.start_line,
            "end_line": entity.end_line,
            "entity_uid": node_uid(repository, entity.id),
            "is_parameterized": bool(entity.attributes.get("is_parameterized_test")),
            "extractors": [EXTRACTOR if is_pytest else OTHER_EXTRACTOR],
            "collection": "tests",
        }
        if is_pytest:
            properties["pytest_id"] = pytest_id
        if class_name:
            properties["class_name"] = class_name
        nodes[uid] = GraphNode(uid, "Test", properties)

    static = _static_evidence(index)
    coverage: dict[tuple[str, str], set[int]] = {}
    extra_nodes: list[GraphNode] = []
    coverage_evidence_uid = None
    coverage_status = "not_collected"
    if coverage_path is not None:
        coverage_exit_code = (
            run_metadata.get("coverage_exit_code")
            if run_metadata is not None
            else None
        )
        if coverage_exit_code is not None and coverage_exit_code != 0:
            coverage_status = "failed"
        else:
            coverage = _coverage_evidence(
                index, coverage_path, root, test_by_pytest_id
            )
            evidence = make_evidence(
                snapshot,
                "coverage",
                tool="coverage.py",
                report=coverage_path.name,
            )
            extra_nodes.append(evidence)
            coverage_evidence_uid = evidence.uid
            coverage_status = "complete"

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
            "exercised": strongest in _EXERCISING_KINDS,
            # Where each kind was seen. Covered lines are in the target's file, and
            # the others in the test's file. All are zero-based.
            "import_lines": sorted(kinds.get("import", ())),
            "call_lines": sorted(kinds.get("call", ())),
            "covered_lines": sorted(line - 1 for line in kinds.get("coverage", ())),
            "file_path": index.entities[test_id].file_path,
            "lines": sorted(kinds.get("call") or [index.entities[test_id].start_line]),
            "extractors": [
                EXTRACTOR if test_id in index.pytest_tests else OTHER_EXTRACTOR
            ]
            + (["coverage"] if "coverage" in kinds else []),
            "collection": "tests",
            "collections": sorted(
                {"tests"} | ({"coverage"} if "coverage" in kinds else set())
            ),
        }
        if "coverage" in kinds and coverage_evidence_uid:
            properties["evidence_uids"] = [coverage_evidence_uid]
        edge = GraphEdge("TESTS", source_uid, target_uid, properties)
        edges[edge.uid] = edge

    report: TestFactsReport = {
        "tests": len(index.tests),
        "tests_edges": len(edges),
        "unmatched_results": 0,
        "test_results_status": (
            "complete" if junit_path is not None else "not_collected"
        ),
        "coverage_status": coverage_status,
    }
    if junit_path is not None:
        test_files = sorted({index.entities[t].file_path for t in index.pytest_tests})
        cases, summary = _read_junit(junit_path, test_files)
        report["unmatched_results"] = summary["unmatched"]
        if run_metadata is not None:
            run_id = run_metadata.get("run_id")
            exit_code = run_metadata.get("pytest_exit_code")
            process_status = (
                "passed"
                if exit_code == 0
                else "failed"
                if exit_code is not None
                else "not_recorded"
            )
            started_at = run_metadata.get("started_at") or summary["timestamp"]
            if not isinstance(started_at, str):
                raise ValueError("Test run metadata has an invalid started_at.")
        else:
            report_hash = _sha256_file(junit_path)[:16]
            run_id = f"report-{report_hash}"
            exit_code = None
            process_status = "not_recorded"
            started_at = summary["timestamp"]
        coverage_exit_code = (
            run_metadata.get("coverage_exit_code")
            if run_metadata is not None
            else None
        )
        environment = (
            run_metadata.get("environment", {})
            if run_metadata is not None
            else {}
        )
        evidence = make_evidence(snapshot, "pytest-junit", tool="pytest", report=junit_path.name)
        run_uid = node_uid(repository, f"cirun:{run_id}")
        extra_nodes.append(evidence)
        extra_nodes.append(
            GraphNode(
                run_uid,
                "CIRun",
                {
                    "source": "local-pytest",
                    "commit_hash": snapshot.commit_hash,
                    "tested_commit_sha": (
                        run_metadata.get("tested_commit_sha", snapshot.commit_hash)
                        if run_metadata is not None
                        else snapshot.commit_hash
                    ),
                    "checkout_commit_sha": (
                        run_metadata.get("checkout_commit_sha", snapshot.commit_hash)
                        if run_metadata is not None
                        else None
                    ),
                    "run_id": run_id,
                    "process_status": process_status,
                    "exit_code": exit_code,
                    "coverage_exit_code": coverage_exit_code,
                    "coverage_status": coverage_status,
                    "environment_json": json.dumps(environment, sort_keys=True),
                    "pytest_command": (
                        run_metadata.get("pytest_command", [])
                        if run_metadata is not None
                        else []
                    ),
                    "coverage_command": (
                        run_metadata.get("coverage_command", [])
                        if run_metadata is not None
                        else []
                    ),
                    "started_at": started_at,
                    "finished_at": (
                        run_metadata.get("finished_at")
                        if run_metadata is not None
                        else None
                    ),
                    "duration_seconds": (
                        run_metadata.get("duration_seconds")
                        if run_metadata is not None
                        else None
                    ),
                    "total": summary["total"],
                    "passed": summary["passed"],
                    "failures": summary["failures"],
                    "errors": summary["errors"],
                    "skipped": summary["skipped"],
                    "unmatched": summary["unmatched"],
                    "evidence_uids": [evidence.uid],
                    "extractors": ["junit-xml"],
                    "collection": "test_results",
                },
            )
        )
        for pytest_id, record in cases.items():
            entity_id = test_by_pytest_id.get(pytest_id)
            if entity_id is None:
                report["unmatched_results"] += len(record["outcomes"])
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
                    "collection": "test_results",
                },
            )
            edges[edge.uid] = edge
    return [*nodes.values(), *extra_nodes], list(edges.values()), report
