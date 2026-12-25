"""Tests for Person 2's extractors: tests, dependencies, history and evidence."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from extraction.facts_export import build_facts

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


def test_dependencies_between_modules_and_external_packages(repo):
    snapshot, _ = build_facts(repo, "shop")
    auth, crypto = _uid(snapshot, "shop.auth"), _uid(snapshot, "shop.crypto")
    assert _edge(snapshot, "DEPENDS_ON", auth, crypto) is not None
    assert any(e.type == "DEPENDS_ON" and e.source_uid == crypto and "external:hashlib" in e.target_uid
               for e in snapshot.edges)


def test_history_issue_and_pull_request_facts(repo):
    snapshot, _ = build_facts(repo, "shop")
    subjects = {n.properties["subject"] for n in snapshot.nodes if n.label == "Commit" and "subject" in n.properties}
    assert "Initial shop" in subjects
    assert {n.properties["number"] for n in snapshot.nodes if n.label == "Issue"} == {3}
    assert {n.properties["number"] for n in snapshot.nodes if n.label == "PullRequest"} == {12}
    assert any(e.type == "FIXES" for e in snapshot.edges)
    assert any(e.type == "MODIFIES" and e.target_uid.endswith("file:shop/auth.py") for e in snapshot.edges)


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
    snapshot, report = build_facts(repo, "shop", junit, coverage)
    assert report["unmatched_results"] == 0
    outcomes = {e.source_uid.rsplit("::", 1)[1]: e.properties["outcome"] for e in snapshot.edges if e.type == "OBSERVED_IN"}
    assert outcomes == {"test_authenticate": "passed", "test_logout": "failed"}
    test_uid = next(n.uid for n in snapshot.nodes if n.label == "Test" and n.properties["name"] == "test_authenticate")
    edge = _edge(snapshot, "TESTS", test_uid, _uid(snapshot, "shop.auth.authenticate"))
    assert edge.properties["strength"] == "coverage"
    assert edge.properties["evidence_uids"]
