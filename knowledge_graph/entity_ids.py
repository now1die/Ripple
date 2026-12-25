"""Canonical identifiers.

Identifiers never contain a revision or line number, so an entity keeps its
identity from commit to commit. The revision is stored as validity instead.
"""

from __future__ import annotations

import re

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
    """Return a node identifier that is unique across repositories.

    For a code entity, ``key`` is the ``CodeEntity.id`` from the extractor.
    """
    return f"{repository}|{key}"


def file_uid(repository: str, file_path: str) -> str:
    """Return the identifier of a file, given its repository-relative path."""
    return node_uid(repository, f"file:{file_path}")


def commit_uid(repository: str, commit_hash: str) -> str:
    """Return the identifier of a commit, given its full hash."""
    return node_uid(repository, f"commit:{commit_hash}")


def edge_uid(edge_type: str, source_uid: str, target_uid: str) -> str:
    """Return an edge identifier that does not depend on source locations."""
    return f"{edge_type}|{source_uid}|{target_uid}"
