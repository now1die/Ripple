"""Shared test setup."""

from __future__ import annotations

import importlib.util
import os

import pytest


def pytest_configure() -> None:
    """Fail instead of skipping the Neo4j tests where they are required, as in CI."""
    if os.environ.get("EVOMIND_REQUIRE_NEO4J") != "1":
        return
    if not os.environ.get("NEO4J_TEST_URI"):
        raise pytest.UsageError("EVOMIND_REQUIRE_NEO4J=1 needs NEO4J_TEST_URI.")
    if importlib.util.find_spec("neo4j") is None:
        raise pytest.UsageError("EVOMIND_REQUIRE_NEO4J=1 needs the neo4j driver.")
