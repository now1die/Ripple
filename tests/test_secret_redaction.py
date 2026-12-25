"""Which values are redacted, and which ordinary code is kept."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import pytest

from extraction.phase1_export import export_phase1, validate_documents
from extraction.secret_redaction import redact_artifacts, redact_text
from tests.test_graph_normalization import _snapshot


@pytest.mark.parametrize(
    "source",
    [
        'password = "SECRET"',
        "password = 'SECRET'",
        'PASSWORD="SECRET"',
        'DB_PASSWORD = "SECRET"',
        'self._password = "SECRET"',
        'password: str = "SECRET"',
        'password = """SECRET"""',
        "password = b'SECRET'",
        "password = (\"SECRET\")",
        "connect(user='me', password='SECRET')",
        'if password == "SECRET": pass',
        'config = {"password": "SECRET"}',
        'os.environ["DB_PASSWORD"] = "SECRET"',
        'os.getenv("DB_PASSWORD", "SECRET")',
        'os.environ.get("API_TOKEN", "SECRET")',
        "client_secret = 'SECRET'",
        'url = "postgresql://admin:SECRET@db.example/app"',
        'dsn = "Server=db;User=me;Password=SECRET;Port=1"',
    ],
)
@pytest.mark.parametrize("secret", ["hunter2", "it-s_l0ng3r-value"])
def test_credentials_are_redacted(source: str, secret: str) -> None:
    redacted = redact_text(source.replace("SECRET", secret))

    assert secret not in redacted
    assert redacted == source.replace("SECRET", "[REDACTED]")


@pytest.mark.parametrize("secret", ["it's", r"a\"b", "with space", "p@ss:w/rd"])
def test_unusual_password_characters_are_redacted(secret: str) -> None:
    assert redact_text(f'password = "{secret}"') == 'password = "[REDACTED]"'


@pytest.mark.parametrize(
    "source",
    [
        'api_key = "VALUE"',
        'SERVICE_API_KEY = "VALUE"',
        'access_token = "VALUE"',
        'token = "VALUE"',
        "SECRET_KEY = 'VALUE'",
        "API_KEY=VALUE",
    ],
)
def test_keys_and_tokens_are_redacted(source: str) -> None:
    redacted = redact_text(source.replace("VALUE", "a1b2c3d4e5f6a7b8c9d0"))

    assert redacted == source.replace("VALUE", "[REDACTED]")


@pytest.mark.parametrize(
    "source",
    [
        'password = os.environ["DB_PASSWORD"]',
        'password = os.getenv("DB_PASSWORD")',
        "password = get_password_from_vault_2()",
        "api_key = load_configuration_key_v2(path)",
        "password = settings.DATABASE_PASSWORD_1",
        'password = ""',
        'password = "${DB_PASSWORD}"',
        'message = f"password={password}"',
        'password = "{password}"',
        'password_field = "login"',
        'secret_name = "database"',
        'token_type = "bearer"',
        'token = ","',
        'token: str',
        "def login(user, password): pass",
        "def login(password: str | None = None): pass",
        'name = "hunter2"',
        'url = "https://example.com/path:8080/x@y"',
        'url = "postgresql://user:{password}@host/db"',
        'print("Enter your password: ")',
    ],
)
def test_ordinary_code_is_kept(source: str) -> None:
    assert redact_text(source) == source


@pytest.mark.parametrize(
    "text",
    [
        "a_" * 50_000,
        "password " * 20_000,
        "password=" * 20_000,
        'password="' * 20_000,
        "password=(" + "\\a" * 50_000,
        "a-" * 50_000 + "://",
        "x://a:" * 20_000,
        "token='" + "a" * 100_000,
        "api_key=" + "a" * 100_000,
        "password: " + "a " * 50_000,
    ],
)
def test_long_input_is_handled_quickly(text: str) -> None:
    started = time.perf_counter()
    redact_text(text)
    assert time.perf_counter() - started < 5


def test_keyword_argument_split_into_name_and_value_is_redacted() -> None:
    argument = {"kind": "keyword", "name": "password", "value": "'hunter2'"}

    document = redact_artifacts({"code": {"arguments": [argument]}})["code"]

    assert document["arguments"][0]["value"] == "'[REDACTED]'"
    assert document["source_redaction"]["redacted_occurrences"] == 1


def test_kept_placeholders_are_not_counted_as_redacted() -> None:
    document = redact_artifacts({"code": {"text": 'password = "${DB_PASSWORD}"'}})["code"]

    assert document["source_redaction"]["redacted_occurrences"] == 0


def _all_text(value: object) -> str:
    if isinstance(value, dict):
        text = "\n".join(_all_text(item) for item in value.values())
        if "source_range" in value:
            text += base64.b64decode(value["source_range"]).decode()
        return text
    if isinstance(value, list):
        return "\n".join(_all_text(item) for item in value)
    return str(value)


def test_exported_files_do_not_contain_the_password(tmp_path: Path) -> None:
    source = (
        'password = "hunter2"\n'
        "@connect(password='hunter2')\n"
        "def login(user, password='hunter2'):\n"
        "    return open_database(user, password='hunter2')\n"
    )
    _snapshot(tmp_path / "r", {"a.py": source})
    paths = export_phase1(tmp_path / "r", tmp_path / "out", "demo")

    documents = {name: json.loads(path.read_text()) for name, path in paths.items()}
    text = "\n".join(_all_text(document) for document in documents.values())
    assert "hunter2" not in text
    # The structure is still there, and the export is still source code.
    assert "open_database" in text and "def login(user" in text


def test_validation_errors_do_not_quote_values(tmp_path: Path) -> None:
    _snapshot(tmp_path / "r", {"a.py": "x = 1\n"})
    paths = export_phase1(tmp_path / "r", tmp_path / "out", "demo")
    documents = {name: json.loads(path.read_text()) for name, path in paths.items()}
    documents["code"]["files"][0]["path"] = ["hunter2"]

    with pytest.raises(ValueError, match="files.0.path") as error:
        validate_documents(documents)
    assert "hunter2" not in str(error.value)


def test_very_long_quoted_secret_is_redacted() -> None:
    assert "x" * 100 not in redact_text('password = "' + "x" * 20_000 + '"')
