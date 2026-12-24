"""Node labels, relationship types and identifiers used by the graph."""

from __future__ import annotations

import re

SCHEMA_VERSION = "1.0"

# Every versioned node also carries this label, so one constraint covers them all.
BASE_LABEL = "GraphNode"

ENTITY_LABELS = {
    "module": "Module",
    "class": "Class",
    "function": "Function",
    "method": "Method",
}

NODE_LABELS = frozenset(
    {
        "File",
        *ENTITY_LABELS.values(),
        "ExternalModule",
        "CandidateClaim",
        # Reserved for test mapping and evidence.
        "Test",
        "Evidence",
    }
)

EDGE_TYPES = frozenset(
    {
        "CONTAINS",
        "DEFINES",
        "IMPORTS",
        "CALLS",
        "INHERITS",
        "ABOUT",
        # Reserved for test mapping and evidence.
        "TESTS",
        "DEPENDS_ON",
        "SUPPORTED_BY",
    }
)

CONSTRAINTS = (
    "CREATE CONSTRAINT evomind_repository_uid IF NOT EXISTS "
    "FOR (n:Repository) REQUIRE n.uid IS UNIQUE",
    "CREATE CONSTRAINT evomind_commit_uid IF NOT EXISTS "
    "FOR (n:Commit) REQUIRE n.uid IS UNIQUE",
    f"CREATE CONSTRAINT evomind_node_uid IF NOT EXISTS "
    f"FOR (n:{BASE_LABEL}) REQUIRE n.uid IS UNIQUE",
    f"CREATE INDEX evomind_node_repository IF NOT EXISTS "
    f"FOR (n:{BASE_LABEL}) ON (n.repository)",
)

_REPOSITORY_NAME = re.compile(r"[\w.-]+(/[\w.-]+)*")


def validate_repository_name(name: str) -> str:
    """Return ``name`` if it is usable as an identifier prefix."""
    if not _REPOSITORY_NAME.fullmatch(name):
        raise ValueError(
            f"Invalid repository name {name!r}; use letters, digits, '.', '_', "
            "'-' and '/'."
        )
    return name


def node_uid(repository: str, key: str) -> str:
    """Return a node identifier that is unique across repositories."""
    return f"{repository}|{key}"


def edge_uid(edge_type: str, source_uid: str, target_uid: str) -> str:
    """Return an edge identifier that does not depend on source locations."""
    return f"{edge_type}|{source_uid}|{target_uid}"
