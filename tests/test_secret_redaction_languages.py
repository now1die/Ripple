"""Secrets in the notations of the analyzed languages other than Python."""

from __future__ import annotations

import time

import pytest

from extraction.secret_redaction import redact_text


@pytest.mark.parametrize(
    "code",
    [
        'const password = "hunter2";',
        "const password = `hunter2`;",
        'const password: string = "hunter2";',
        'process.env.DB_PASSWORD || "hunter2"',
        'password ?? "hunter2"',
        'private static final String DB_PASSWORD = "hunter2";',
        'String password = new String("hunter2");',
        'password := "hunter2"',
        'val password: String? = "hunter2"',
        'val password = given.password ?: "hunter2"',
        'public string Password { get; set; } = "hunter2";',
        'string password = @"hunter2";',
        "$password = 'hunter2';",
        "'password' => 'hunter2',",
        'define("DB_PASSWORD", "hunter2");',
        "@password = 'hunter2'",
        ':password => "hunter2"',
        'ENV.fetch("DB_PASSWORD", "hunter2")',
        'let password: &str = "hunter2";',
        'static PASSWORD: &str = r#"hunter2"#;',
        'let password = String::from("hunter2");',
        'char *password = "hunter2";',
        'char password[] = "hunter2";',
        'char password[16] = "hunter2";',
        '#define DB_PASSWORD "hunter2"',
        'std::string password{"hunter2"};',
        'const char* password = u8"hunter2";',
        "export DB_PASSWORD=hunter2",
        "DB_PASSWORD=hunter2",
        '<input type="password" name="p" value="hunter2">',
    ],
)
def test_password_is_redacted(code: str) -> None:
    redacted = redact_text(code)
    assert "hunter2" not in redacted
    assert "[REDACTED]" in redacted


@pytest.mark.parametrize(
    "code",
    [
        'password_field := "name"',
        "const password = readPassword();",
        "export DB_PASSWORD=$1",
        'export DB_PASSWORD="${DB_PASSWORD}"',
        "PASSWORD=$(cat file)",
        "    PASSWORD=config.password",
        "if (password) { show('login'); }",
        "class Password { public void Check(string password) { } }",
        '<input type="password" name="password">',
        "input[type=password] { color: red; }",
        "func check(password string) bool { return len(password) > 8 }",
        "fn check(password: &str) -> bool { true }",
        '#define PASSWORD_LENGTH 8',
    ],
)
def test_ordinary_code_is_kept(code: str) -> None:
    assert redact_text(code) == code


@pytest.mark.parametrize(
    "part",
    ["password", "password:", "password {", "PASSWORD=a", 'type="password" ', "password: &'<", "#define a"],
)
def test_repeated_text_is_not_slow(part: str) -> None:
    start = time.perf_counter()
    redact_text(part * 4000)
    assert time.perf_counter() - start < 5
