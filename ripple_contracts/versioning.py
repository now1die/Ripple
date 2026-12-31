"""Supported shared-contract versions."""

from __future__ import annotations

import re

CONTRACT_VERSION = "1.0"
SUPPORTED_CONTRACT_VERSIONS = frozenset({CONTRACT_VERSION})
SUPPORTED_MANIFEST_VERSIONS = frozenset({"1.0"})

_VERSION_PATTERN = re.compile(r"^[0-9]+\.[0-9]+$")


def require_supported_version(
    value: object, *, field_name: str, supported: frozenset[str]
) -> str:
    """Return a supported version or raise an actionable validation error."""
    if not isinstance(value, str) or not _VERSION_PATTERN.fullmatch(value):
        raise ValueError(
            f"Field '{field_name}' must be a version string in 'major.minor' form."
        )
    if value not in supported:
        supported_values = ", ".join(sorted(supported))
        raise ValueError(
            f"Unsupported {field_name} {value!r}; supported version(s): "
            f"{supported_values}."
        )
    return value
