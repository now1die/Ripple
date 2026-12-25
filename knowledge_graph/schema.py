"""Node labels, relationship types and constraints of the knowledge graph."""

from __future__ import annotations

SCHEMA_VERSION = "1.3"

COLLECTION_NAMES = frozenset(
    {
        "code",
        "dependencies",
        "tests",
        "test_results",
        "coverage",
        "history",
        "evidence",
    }
)
COLLECTION_STATUSES = frozenset(
    {"complete", "partial", "failed", "not_collected"}
)
DEFAULT_COLLECTION_STATUSES = {
    name: "not_collected" for name in COLLECTION_NAMES
}

# Every versioned node also carries this label, so one constraint covers them all.
BASE_LABEL = "GraphNode"

ENTITY_LABELS = {
    "module": "Module",
    "class": "Class",
    "function": "Function",
    "method": "Method",
}

# Records of things that happened. They stay valid once stored, while other
# facts end when a later snapshot no longer contains them.
EVENT_LABELS = frozenset(
    {"Commit", "CIRun", "Issue", "PullRequest", "IssueReference", "Evidence"}
)
EVENT_EDGE_TYPES = frozenset(
    {"MODIFIES", "FIXES", "REFERENCES", "OBSERVED_IN"}
)

# The Repository node is created by the store and is not part of a snapshot.
NODE_LABELS = EVENT_LABELS | {
    "File",
    *ENTITY_LABELS.values(),
    "ExternalModule",
    "Test",
    "CandidateClaim",
}

EDGE_TYPES = EVENT_EDGE_TYPES | {
    "CONTAINS",
    "DEFINES",
    "IMPORTS",
    "CALLS",
    "INHERITS",
    "DEPENDS_ON",
    "TESTS",
    "SUPPORTED_BY",
    "ABOUT",
}

# Set by the store, so facts must not supply them.
RESERVED_PROPERTIES = frozenset(
    {
        "uid",
        "repository",
        "schema_version",
        "sequence",
        "valid_from",
        "valid_to",
        "last_seen",
        "last_write",
        "collection_statuses",
    }
)

CONSTRAINTS = (
    "CREATE CONSTRAINT evomind_repository_uid IF NOT EXISTS "
    "FOR (n:Repository) REQUIRE n.uid IS UNIQUE",
    f"CREATE CONSTRAINT evomind_node_uid IF NOT EXISTS "
    f"FOR (n:{BASE_LABEL}) REQUIRE n.uid IS UNIQUE",
    f"CREATE INDEX evomind_node_repository IF NOT EXISTS "
    f"FOR (n:{BASE_LABEL}) ON (n.repository)",
)
