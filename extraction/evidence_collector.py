"""Git history, unverified issue references, and Evidence nodes."""

from __future__ import annotations

import os
import re
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

from knowledge_graph.entity_ids import commit_uid, file_uid, node_uid
from knowledge_graph.model import GraphEdge, GraphNode, GraphSnapshot

EXTRACTOR = "git-history"
_CLOSING = re.compile(
    r"\b(?:fix(?:e[sd])?|close[sd]?|resolve[sd]?)\s*:?\s+(?:[\w.-]+/[\w.-]+)?#(\d+)",
    re.IGNORECASE,
)
_MENTION = re.compile(r"(?<![\w/&])#(\d+)\b")
_PULL_REQUEST = re.compile(
    r"\(#(\d+)\)\s*$|^Merge pull request #(\d+)", re.IGNORECASE | re.MULTILINE
)
_GITHUB_REFERENCE_URL = re.compile(
    r"https://github\.com/[\w.-]+/[\w.-]+/(?:issues|pull)/\d+(?:[?#][^\s]*)?",
    re.IGNORECASE,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_evidence(
    snapshot: GraphSnapshot, kind: str, **properties: str | int | float | bool
) -> GraphNode:
    """Create an Evidence node that records where a batch of facts came from."""
    collection = {
        "git-log": "history",
        "coverage": "coverage",
        "pytest-junit": "test_results",
    }.get(kind, "evidence")
    collected_at = utc_now()
    uid = node_uid(
        snapshot.repository,
        f"evidence:{kind}:{snapshot.commit_hash[:12]}:{uuid.uuid4().hex}",
    )
    return GraphNode(
        uid,
        "Evidence",
        {
            "source": kind,
            "commit_hash": snapshot.commit_hash,
            "collected_at": collected_at,
            "collection": collection,
            "collections": sorted({collection, "evidence"}),
            **properties,
        },
    )


def _git(root: Path, *arguments: str) -> str:
    result = subprocess.run(
        ("git", "-C", str(root), *arguments),
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {arguments[0]} failed: {result.stderr.strip()}")
    return result.stdout


def _git_bytes(root: Path, *arguments: str) -> bytes:
    result = subprocess.run(
        ("git", "-C", str(root), *arguments),
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        details = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"git {arguments[0]} failed: {details}")
    return result.stdout


def _repository_path(path: str) -> str:
    return path.encode("utf-8", "backslashreplace").decode("utf-8")


def read_history(root: Path, commit_hash: str, limit: int) -> list[dict]:
    """Return the latest ``limit`` commits reachable from ``commit_hash``."""
    separator, field, end = "\x1e", "\x1f", "\x1d"
    output = _git(
        root,
        "log",
        f"--max-count={limit}",
        f"--format={separator}%H{field}%aI{field}%s{field}%b{end}",
        commit_hash,
    )
    commits = []
    for chunk in output.split(separator):
        if not chunk.strip():
            continue
        head, _, _ = chunk.partition(end)
        commit, date, subject, body = (head.split(field) + ["", "", "", ""])[:4]
        commit_hash = commit.strip()
        changed_paths = _git_bytes(
            root,
            "diff-tree",
            "--root",
            "--no-commit-id",
            "--name-only",
            "-z",
            "-r",
            commit_hash,
        )
        commits.append({
            "hash": commit_hash,
            "date": date,
            "subject": subject,
            "body": body,
            "files": [
                _repository_path(os.fsdecode(path))
                for path in changed_paths.split(b"\0")
                if path
            ],
        })
    return commits


def build_history_facts(
    root: Path, snapshot: GraphSnapshot, limit: int = 200
) -> tuple[list[GraphNode], list[GraphEdge]]:
    """Commits, MODIFIES and unverified REFERENCES facts, plus Evidence.

    The commit being analyzed gets no node here, because the graph store
    creates it. Files that are no longer in the snapshot are skipped.
    """
    repository = snapshot.repository
    current = commit_uid(repository, snapshot.commit_hash)
    file_uids = {node.uid for node in snapshot.nodes if node.label == "File"}
    evidence = make_evidence(snapshot, "git-log", tool="git log", commit_limit=limit)
    nodes: dict[str, GraphNode] = {evidence.uid: evidence}
    edges: dict[tuple[str, str, str], GraphEdge] = {}
    cite = {"evidence_uids": [evidence.uid], "extractors": [EXTRACTOR]}

    def add_edge(kind: str, source: str, target: str, **extra) -> None:
        edges[(kind, source, target)] = GraphEdge(
            kind,
            source,
            target,
            {**extra, **cite, "collection": "history"},
        )

    for commit in read_history(root, snapshot.commit_hash, limit):
        uid = commit_uid(repository, commit["hash"])
        if uid != current:
            nodes[uid] = GraphNode(
                uid,
                "Commit",
                {
                    "commit_hash": commit["hash"],
                    "authored_at": commit["date"],
                    "subject": commit["subject"][:200],
                    "extractors": [EXTRACTOR],
                    "collection": "history",
                },
            )
        for path in commit["files"]:
            target = file_uid(repository, path)
            if target in file_uids:
                add_edge("MODIFIES", uid, target)

        message = commit["subject"] + "\n" + commit["body"]
        closed = {int(n) for n in _CLOSING.findall(message)}
        pulls = {int(n) for pair in _PULL_REQUEST.findall(message) for n in pair if n}
        mentioned = {int(n) for n in _MENTION.findall(message)}
        for number in sorted(closed | pulls | mentioned):
            reference_type = (
                "pull_request"
                if number in pulls
                else "issue"
                if number in closed
                else "unknown"
            )
            reference_kind = (
                "closing"
                if number in closed
                else "pull_request"
                if number in pulls
                else "mention"
            )
            source_urls = sorted(
                url
                for url in _GITHUB_REFERENCE_URL.findall(message)
                if (
                    url.rstrip("/")
                    .rsplit("/", 1)[-1]
                    .split("#", 1)[0]
                    .split("?", 1)[0]
                    == str(number)
                )
            )
            key = f"issue-reference:{commit['hash']}:{reference_type}:{number}"
            target = node_uid(repository, key)
            nodes.setdefault(
                target,
                GraphNode(
                    target,
                    "IssueReference",
                    {
                        "number": number,
                        "reference_type": reference_type,
                        "reference_kind": reference_kind,
                        "verified": False,
                        "source_type": "git_commit_message_reference",
                        "verification_status": "unverified",
                        "source_urls": source_urls,
                        "external_evidence_status": "not_collected",
                        "commit_hash": commit["hash"],
                        "extractors": [EXTRACTOR],
                        "collection": "history",
                    },
                ),
            )
            add_edge(
                "REFERENCES",
                uid,
                target,
                reference_type=reference_type,
                reference_kind=reference_kind,
            )
    return list(nodes.values()), list(edges.values())
