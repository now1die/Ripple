"""Git history, issue and pull request references, and Evidence nodes."""

from __future__ import annotations

import re
import subprocess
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


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_evidence(
    snapshot: GraphSnapshot, kind: str, **properties: str | int | float | bool
) -> GraphNode:
    """Create an Evidence node that records where a batch of facts came from."""
    uid = node_uid(snapshot.repository, f"evidence:{kind}:{snapshot.commit_hash[:12]}")
    return GraphNode(
        uid,
        "Evidence",
        {
            "source": kind,
            "commit_hash": snapshot.commit_hash,
            "collected_at": utc_now(),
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


def read_history(root: Path, commit_hash: str, limit: int) -> list[dict]:
    """Return the latest ``limit`` commits reachable from ``commit_hash``."""
    separator, field, end = "\x1e", "\x1f", "\x1d"
    output = _git(
        root,
        "log",
        f"--max-count={limit}",
        f"--format={separator}%H{field}%aI{field}%s{field}%b{end}",
        "--name-only",
        commit_hash,
    )
    commits = []
    for chunk in output.split(separator):
        if not chunk.strip():
            continue
        head, _, files = chunk.partition(end)
        commit, date, subject, body = (head.split(field) + ["", "", "", ""])[:4]
        commits.append(
            {
                "hash": commit.strip(),
                "date": date,
                "subject": subject,
                "body": body,
                "files": [line.strip() for line in files.splitlines() if line.strip()],
            }
        )
    return commits


def build_history_facts(
    root: Path, snapshot: GraphSnapshot, limit: int = 200
) -> tuple[list[GraphNode], list[GraphEdge]]:
    """Commits, MODIFIES, FIXES and ABOUT facts, plus their Evidence node.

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
        edges[(kind, source, target)] = GraphEdge(kind, source, target, {**extra, **cite})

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
            is_pull = number in pulls and number not in closed
            label, key = ("PullRequest", f"pr:{number}") if is_pull else ("Issue", f"issue:{number}")
            target = node_uid(repository, key)
            nodes.setdefault(
                target,
                GraphNode(target, label, {"number": number, "extractors": [EXTRACTOR]}),
            )
            add_edge("FIXES" if number in closed else "ABOUT", uid, target)
    return list(nodes.values()), list(edges.values())
