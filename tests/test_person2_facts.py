"""Tests for Person 2's extractors: tests, dependencies, history and evidence."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from extraction.facts_export import build_facts
from extraction.evidence_collector import read_history
from extraction.pytest_links import _read_junit, run_tests_with_coverage

SOURCES = {
    "shop/__init__.py": "",
    "shop/crypto.py": (
        "import hashlib\n\n"
        "def hash_password(p):\n    return hashlib.sha256(p.encode()).hexdigest()\n"
    ),
    "shop/auth.py": (
        "from shop.crypto import hash_password\n\n"
        "def authenticate(user, password):\n    return hash_password(password) == user\n\n"
        "def logout(user):\n    return True\n"
    ),
}
TESTS = {
    "tests/test_auth.py": (
        "from shop.auth import authenticate\nfrom shop import auth\n\n"
        "def test_authenticate():\n    assert authenticate('a', 'b') is False\n\n"
        "def test_logout():\n    assert auth.logout('a')\n"
    ),
}


def _git(root: Path, *arguments: str) -> None:
    subprocess.run(
        ("git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t.t", *arguments),
        check=True,
        capture_output=True,
    )


def _write_test_run_metadata(
    repo: Path,
    output_dir: Path,
    *,
    junit_path: Path | None = None,
    coverage_path: Path | None = None,
    tested_commit_sha: str | None = None,
) -> None:
    commit_hash = subprocess.run(
        ("git", "-C", str(repo), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    metadata = {
        "run_id": "external-run",
        "commit_hash": commit_hash,
        "tested_commit_sha": tested_commit_sha or commit_hash,
        "checkout_commit_sha": tested_commit_sha or commit_hash,
        "pytest_exit_code": 0,
        "coverage_exit_code": 0,
        "junit_sha256": (
            hashlib.sha256(junit_path.read_bytes()).hexdigest()
            if junit_path is not None
            else None
        ),
        "coverage_sha256": (
            hashlib.sha256(coverage_path.read_bytes()).hexdigest()
            if coverage_path is not None
            else None
        ),
    }
    (output_dir / "test-run.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    for files, message in ((SOURCES, "Initial shop"), (TESTS, "Add tests, fixes #3 (#12)")):
        for path, text in files.items():
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path).write_text(text, encoding="utf-8")
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "commit", "-q", "-m", message)
    return tmp_path


def _uid(snapshot, qualified_name: str) -> str:
    return next(
        n.uid for n in snapshot.nodes if n.properties.get("qualified_name") == qualified_name
    )


def _edge(snapshot, kind: str, source: str, target: str):
    return next(
        (e for e in snapshot.edges if (e.type, e.source_uid, e.target_uid) == (kind, source, target)),
        None,
    )


def test_tests_are_found_and_linked_by_calls(repo):
    snapshot, report = build_facts(repo, "shop")
    tests = {n.properties["name"] for n in snapshot.nodes if n.label == "Test"}
    assert tests == {"test_authenticate", "test_logout"}
    test_uid = next(n.uid for n in snapshot.nodes if n.label == "Test" and n.properties["name"] == "test_authenticate")
    edge = _edge(snapshot, "TESTS", test_uid, _uid(snapshot, "shop.auth.authenticate"))
    assert edge is not None
    assert edge.properties["strength"] == "call"
    assert set(edge.properties["evidence_kinds"]) >= {"call", "import", "name"}


def test_every_test_states_its_language(repo):
    (repo / "web").mkdir()
    (repo / "web/cart.test.js").write_text("test('adds an item', () => {});\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "Add a JavaScript test")
    snapshot, _ = build_facts(repo, "demo")
    languages = {
        node.properties["file_path"]: node.properties["language"]
        for node in snapshot.nodes
        if node.label == "Test"
    }
    assert languages == {"tests/test_auth.py": "python", "web/cart.test.js": "javascript"}


def test_dependencies_between_modules_and_external_packages(repo):
    snapshot, _ = build_facts(repo, "shop")
    auth, crypto = _uid(snapshot, "shop.auth"), _uid(snapshot, "shop.crypto")
    assert _edge(snapshot, "DEPENDS_ON", auth, crypto) is not None
    assert any(e.type == "DEPENDS_ON" and e.source_uid == crypto and "external:hashlib" in e.target_uid
               for e in snapshot.edges)


def test_history_references_are_not_misrepresented_as_verified_entities(repo):
    snapshot, _ = build_facts(repo, "shop")
    subjects = {n.properties["subject"] for n in snapshot.nodes if n.label == "Commit" and "subject" in n.properties}
    assert "Initial shop" in subjects
    references = [
        node for node in snapshot.nodes if node.label == "IssueReference"
    ]
    assert {node.properties["number"] for node in references} == {3, 12}
    assert {
        node.properties["reference_type"] for node in references
    } == {"issue", "pull_request"}
    assert all(node.properties["verified"] is False for node in references)
    assert all(
        node.properties["source_type"] == "git_commit_message_reference"
        and node.properties["verification_status"] == "unverified"
        and node.properties["external_evidence_status"] == "not_collected"
        and node.properties["source_urls"] == []
        for node in references
    )
    assert not any(node.label in {"Issue", "PullRequest"} for node in snapshot.nodes)
    assert not any(edge.type == "FIXES" for edge in snapshot.edges)
    assert any(edge.type == "REFERENCES" for edge in snapshot.edges)
    assert any(e.type == "MODIFIES" and e.target_uid.endswith("file:shop/auth.py") for e in snapshot.edges)


def test_history_preserves_matching_urls_without_verifying_them(repo):
    _git(
        repo,
        "commit",
        "--allow-empty",
        "-m",
        "Fixes #88 https://github.com/acme/shop/issues/88",
    )

    snapshot, _ = build_facts(repo, "shop")
    [reference] = [
        node
        for node in snapshot.nodes
        if node.label == "IssueReference" and node.properties["number"] == 88
    ]

    assert reference.properties["source_urls"] == [
        "https://github.com/acme/shop/issues/88"
    ]
    assert reference.properties["verification_status"] == "unverified"
    assert reference.properties["external_evidence_status"] == "not_collected"
    assert reference.properties["verified"] is False


def test_junit_results_and_per_test_coverage(repo, tmp_path):
    junit = tmp_path / "junit.xml"
    junit.write_text(
        '<testsuites><testsuite timestamp="2026-12-24T10:00:00">'
        '<testcase classname="tests.test_auth" name="test_authenticate" time="0.01"/>'
        '<testcase classname="tests.test_auth" name="test_logout" time="0.02"><failure message="x"/></testcase>'
        "</testsuite></testsuites>",
        encoding="utf-8",
    )
    # coverage.py lines are one-based: line 4 is the body of authenticate in shop/auth.py.
    coverage = tmp_path / "coverage.json"
    coverage.write_text(
        json.dumps({"files": {"shop/auth.py": {"contexts": {"4": ["tests/test_auth.py::test_authenticate|run"]}}}}),
        encoding="utf-8",
    )
    _write_test_run_metadata(
        repo,
        tmp_path,
        junit_path=junit,
        coverage_path=coverage,
    )
    snapshot, report = build_facts(repo, "shop", junit, coverage)
    assert report["unmatched_results"] == 0
    outcomes = {e.source_uid.rsplit("::", 1)[1]: e.properties["outcome"] for e in snapshot.edges if e.type == "OBSERVED_IN"}
    assert outcomes == {"test_authenticate": "passed", "test_logout": "failed"}
    test_uid = next(n.uid for n in snapshot.nodes if n.label == "Test" and n.properties["name"] == "test_authenticate")
    edge = _edge(snapshot, "TESTS", test_uid, _uid(snapshot, "shop.auth.authenticate"))
    assert edge.properties["strength"] == "coverage"
    assert edge.properties["evidence_uids"]


@pytest.mark.parametrize("report_kind", ["junit", "coverage"])
def test_external_reports_without_run_identity_are_rejected(
    repo: Path, tmp_path: Path, report_kind: str
) -> None:
    report = tmp_path / ("junit.xml" if report_kind == "junit" else "coverage.json")
    report.write_text(
        "<testsuite />" if report_kind == "junit" else '{"files": {}}',
        encoding="utf-8",
    )
    arguments = (
        {"junit_path": report}
        if report_kind == "junit"
        else {"coverage_path": report}
    )

    with pytest.raises(ValueError, match="test-run.json"):
        build_facts(repo, "shop", **arguments)


def test_external_report_changed_after_run_metadata_is_rejected(
    repo: Path, tmp_path: Path
) -> None:
    junit = tmp_path / "junit.xml"
    junit.write_text("<testsuite />", encoding="utf-8")
    _write_test_run_metadata(repo, tmp_path, junit_path=junit)
    junit.write_text("<testsuite><testcase name='stale'/></testsuite>", encoding="utf-8")

    with pytest.raises(ValueError, match="does not match its test-run.json"):
        build_facts(repo, "shop", junit_path=junit)


def test_test_runner_uses_committed_checkout_and_records_exit_code(
    repo: Path, tmp_path: Path
) -> None:
    commit_hash = subprocess.run(
        ("git", "-C", str(repo), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    (repo / "shop" / "auth.py").write_text(
        "raise RuntimeError('working tree must not be used')\n",
        encoding="utf-8",
    )
    _git(repo, "add", "shop/auth.py")
    (repo / "tests" / "test_untracked.py").write_text(
        "def test_untracked_must_not_run():\n"
        "    raise AssertionError('untracked tests must not run')\n",
        encoding="utf-8",
    )

    junit, coverage = run_tests_with_coverage(
        repo,
        tmp_path / "run",
        commit_hash,
    )
    metadata = json.loads((junit.parent / "test-run.json").read_text())

    assert junit.is_file()
    assert coverage.is_file()
    assert metadata["commit_hash"] == commit_hash
    assert metadata["pytest_exit_code"] == 0
    assert metadata["coverage_exit_code"] == 0
    assert metadata["tested_commit_sha"] == commit_hash
    assert metadata["checkout_commit_sha"] == commit_hash
    assert metadata["junit_sha256"] == hashlib.sha256(junit.read_bytes()).hexdigest()
    assert metadata["coverage_sha256"] == hashlib.sha256(coverage.read_bytes()).hexdigest()
    assert metadata["environment"]["pytest_version"]
    assert metadata["environment"]["coverage_version"]
    assert metadata["run_id"]
    snapshot, _ = build_facts(
        repo,
        "shop",
        junit_path=junit,
        coverage_path=coverage,
    )
    run = next(node for node in snapshot.nodes if node.label == "CIRun")
    assert run.properties["commit_hash"] == commit_hash
    assert run.properties["process_status"] == "passed"
    assert run.properties["exit_code"] == 0
    assert run.properties["coverage_exit_code"] == 0
    assert run.properties["coverage_status"] == "complete"
    assert run.properties["run_id"] == metadata["run_id"]


def test_failed_pytest_run_is_recorded_as_failed(repo: Path, tmp_path: Path) -> None:
    (repo / "tests" / "test_failure.py").write_text(
        "def test_failure():\n    assert False\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tests/test_failure.py")
    _git(repo, "commit", "-q", "-m", "Add failing test")
    commit_hash = subprocess.run(
        ("git", "-C", str(repo), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    junit, coverage = run_tests_with_coverage(repo, tmp_path / "failed-run", commit_hash)
    metadata = json.loads((junit.parent / "test-run.json").read_text(encoding="utf-8"))
    snapshot, _ = build_facts(repo, "shop", junit_path=junit, coverage_path=coverage)
    run = next(node for node in snapshot.nodes if node.label == "CIRun")

    assert metadata["pytest_exit_code"] != 0
    assert metadata["coverage_exit_code"] == 0
    assert metadata["tested_commit_sha"] == commit_hash
    assert run.properties["process_status"] == "failed"
    assert run.properties["exit_code"] == metadata["pytest_exit_code"]


def test_each_test_run_gets_a_unique_id_for_the_same_commit(
    repo: Path, tmp_path: Path
) -> None:
    first_junit, _ = run_tests_with_coverage(repo, tmp_path / "run-one")
    first = json.loads((first_junit.parent / "test-run.json").read_text(encoding="utf-8"))
    second_junit, _ = run_tests_with_coverage(repo, tmp_path / "run-two")
    second = json.loads((second_junit.parent / "test-run.json").read_text(encoding="utf-8"))

    assert first["tested_commit_sha"] == second["tested_commit_sha"]
    assert first["run_id"] != second["run_id"]


def test_coverage_failure_is_recorded_and_not_marked_complete(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import extraction.pytest_links as pytest_links

    original_run = pytest_links.subprocess.run

    def fail_coverage(command, *args, **kwargs):
        if len(command) > 2 and command[2] == "coverage":
            return subprocess.CompletedProcess(command, 3, "", "coverage failed")
        return original_run(command, *args, **kwargs)

    monkeypatch.setattr(pytest_links.subprocess, "run", fail_coverage)
    junit, coverage = run_tests_with_coverage(repo, tmp_path / "coverage-failed")
    metadata = json.loads((junit.parent / "test-run.json").read_text(encoding="utf-8"))
    snapshot, _ = build_facts(repo, "shop", junit_path=junit, coverage_path=coverage)
    run = next(node for node in snapshot.nodes if node.label == "CIRun")

    assert not coverage.exists()
    assert metadata["coverage_exit_code"] == 3
    assert snapshot.collection_statuses["coverage"] == "failed"
    assert run.properties["coverage_status"] == "failed"
    assert not any(
        node.label == "Evidence" and node.properties.get("source") == "coverage"
        for node in snapshot.nodes
    )


def test_nested_junit_suites_count_each_case_once(tmp_path: Path) -> None:
    junit = tmp_path / "junit.xml"
    junit.write_text(
        "<testsuites><testsuite name='outer'><testsuite name='inner'>"
        "<testcase classname='tests.test_auth' name='test_authenticate'/>"
        "</testsuite></testsuite></testsuites>",
        encoding="utf-8",
    )

    cases, summary = _read_junit(junit, ["tests/test_auth.py"])

    assert list(cases) == ["tests/test_auth.py::test_authenticate"]
    assert summary["total"] == 1
    assert summary["unmatched"] == 0


def test_junit_deduplicates_testcase_ids_across_suites_and_counts_outcomes(
    tmp_path: Path,
) -> None:
    junit = tmp_path / "junit.xml"
    junit.write_text(
        "<testsuites>"
        "<testsuite name='first' timestamp='2026-12-24T10:00:00'>"
        "<testcase classname='tests.test_auth' name='test_authenticate' time='0.1'>"
        "<failure message='assertion'/></testcase>"
        "<testcase classname='tests.test_auth' name='test_logout'>"
        "<error message='error'/></testcase>"
        "<testsuite name='nested'>"
        "<testcase classname='tests.test_auth' name='test_authenticate' time='0.2'>"
        "<failure message='assertion'/></testcase>"
        "</testsuite></testsuite>"
        "<testsuite name='second'>"
        "<testcase classname='tests.test_auth' name='test_logout'>"
        "<error message='duplicate'/></testcase>"
        "<testcase classname='tests.test_auth' name='test_logout[param]' time='0.3'>"
        "<skipped/></testcase>"
        "</testsuite></testsuites>",
        encoding="utf-8",
    )

    cases, summary = _read_junit(junit, ["tests/test_auth.py"])

    assert summary == {
        "total": 3,
        "passed": 0,
        "failures": 1,
        "errors": 1,
        "skipped": 1,
        "unmatched": 0,
        "timestamp": "2026-12-24T10:00:00",
    }
    assert cases["tests/test_auth.py::test_authenticate"]["outcomes"] == ["failed"]
    assert cases["tests/test_auth.py::test_logout"]["outcomes"] == [
        "error",
        "skipped",
    ]


def test_unmatched_junit_cases_are_counted(tmp_path: Path) -> None:
    junit = tmp_path / "junit.xml"
    junit.write_text(
        "<testsuite><testcase classname='unknown.module' name='test_missing'/>"
        "</testsuite>",
        encoding="utf-8",
    )

    cases, summary = _read_junit(junit, ["tests/test_auth.py"])

    assert cases == {}
    assert summary["total"] == 1
    assert summary["unmatched"] == 1


def test_malformed_junit_report_has_a_clear_error(tmp_path: Path) -> None:
    junit = tmp_path / "junit.xml"
    junit.write_text("<testsuite>", encoding="utf-8")

    with pytest.raises(ValueError, match="Could not parse JUnit report"):
        _read_junit(junit, ["tests/test_auth.py"])


@pytest.mark.skipif(os.name == "nt", reason="Windows forbids newline in file names")
def test_history_preserves_newline_in_tracked_path(repo: Path) -> None:
    unusual_path = "line\nbreak.py"
    (repo / unusual_path).write_text("value = 1\n", encoding="utf-8")
    _git(repo, "add", unusual_path)
    _git(repo, "commit", "-q", "-m", "Add unusual path")
    commit_hash = subprocess.run(
        ("git", "-C", str(repo), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    history = read_history(repo, commit_hash, 1)

    assert history[0]["files"] == [unusual_path]


def test_test_results_from_another_commit_are_rejected(
    repo: Path, tmp_path: Path
) -> None:
    junit = tmp_path / "junit.xml"
    junit.write_text("<testsuite/>", encoding="utf-8")
    _write_test_run_metadata(
        repo,
        tmp_path,
        junit_path=junit,
        tested_commit_sha="0" * 40,
    )

    with pytest.raises(ValueError, match="different commit"):
        build_facts(repo, "shop", junit_path=junit)


def test_malformed_coverage_contexts_have_a_clear_error(
    repo: Path, tmp_path: Path
) -> None:
    coverage = tmp_path / "coverage.json"
    coverage.write_text(
        json.dumps({"files": {"shop/auth.py": {"contexts": []}}}),
        encoding="utf-8",
    )
    _write_test_run_metadata(repo, tmp_path, coverage_path=coverage)

    with pytest.raises(ValueError, match="invalid test contexts"):
        build_facts(repo, "shop", coverage_path=coverage)
