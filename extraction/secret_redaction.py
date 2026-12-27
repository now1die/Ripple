"""Conservative secret detection for Phase 1 JSON artifacts."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from typing import Callable


_REDACTION_MARKER = b"[REDACTED]"
_RULESET = "evomind-secret-v4"
_PROTECTED_KEYS = {
    "base_commit_hash",
    "blob_hash",
    "category",
    "collection",
    "commit_hash",
    "extractors",
    "file_path",
    "format",
    "generated_at",
    "id",
    "label",
    "language",
    "path",
    "repository",
    "repository_path",
    "schema_version",
    "snapshot_id",
    "snapshot_kind",
    "source_hash",
    "source_range_encoding",
    "status",
    "type",
    "uid",
}


@dataclass(frozen=True)
class SecretRedactionConfig:
    enabled: bool = True
    custom_values: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("Secret redaction enabled must be a boolean.")
        if not isinstance(self.custom_values, tuple) or any(
            not isinstance(value, str) or not value
            for value in self.custom_values
        ):
            raise ValueError("Custom secret values must be non-empty strings.")


@dataclass(frozen=True)
class _Rule:
    name: str
    pattern: re.Pattern[bytes]
    replacement: Callable[[re.Match[bytes]], bytes] | None = None


# Repetitions are bounded, and two that can match the same text never follow each other,
# so that no input can make matching slow.
#
# The name may end a longer one, such as DB_PASSWORD, but not start one:
# "password_field" and "secret_name" do not match.
_NAME_START = rb"(?<![A-Za-z0-9])"
_NAME_PREFIX = rb"[A-Za-z0-9_-]{0,64}" + _NAME_START
# The value of these is a credential whatever it looks like.
# "pass" alone has many other meanings, so it needs a word such as "db" before it.
_PASSWORD_NAME = (
    rb"(?:password|passwd|pwd|passphrase|passcode|secret|"
    rb"(?:db|database|user|admin|root|login|auth|smtp|mail|email|ftp|ssh|mysql|postgres|pg|"
    rb"redis|mongo|ldap|proxy)_?pass)"
)
# Other names are common in ordinary code, so their values must look like a key.
_KEY_NAME = (
    rb"(?:api[_-]?key|api[_-]?token|access[_-]?key|access[_-]?token|"
    rb"auth[_-]?key|auth[_-]?token|refresh[_-]?token|session[_-]?token|"
    rb"client[_-]?secret|secret[_-]?key|private[_-]?key|encryption[_-]?key|"
    rb"signing[_-]?key|token|credentials?)"
)
# "=", ":", "==", an annotation ("name: str ="), or the end of a dictionary key. Other
# languages also have ":=", "=>", "name[] =", "name { get; set; } =", "name{...}", and
# defaults such as "name ?? value".
_SEPARATOR = (
    rb"(?P<separator>(?:['\"]?\]?|\[\w{0,20}\])[ \t]{0,40}"
    rb"(?:[=!]={1,2}|=>|:=|\?\?=?|\|\|=?|\?:|=|\{(?:[ \t]{0,8}[\w; \t]{1,60}\}[ \t]{0,8}=)?|"
    rb":(?:[ \t]{0,8}[\w.\[\], |&'<>?*:]{1,80}=)?)[ \t]{0,200}"
    rb"(?:(?:\(|\{|(?:new[ \t]{1,8})?(?:std::)?[sS]tring(?:::from)?\()[ \t]{0,40})?)"
)
_OPEN_STRING = (
    rb"(?P<prefix>(?:u8|[bcr]{1,2}\#{1,3}|[bBrRuUfFcL@$]{0,2}))"
    rb"(?P<quote>\"\"\"|'''|\"|'|`)"
)
_STRING_BODY = rb"(?:\\[^\r\n]|(?!(?P=quote))[^\\\r\n])"
_ONE_WORD = rb"(?P<quoted>(?:(?!\s)" + _STRING_BODY + rb")+)(?P=quote)"
# References such as "${DB_PASSWORD}" or "{password}" name a secret, not hold it.
_PLACEHOLDER = re.compile(
    rb"\$\{?\w+(?::?-)?\}?|\{\{?\s*[\w.\[\]]*\s*\}?\}|%\(\w+\)s|%s|<[\w -]+>|\*+"
)


def _credential_assignment(match: re.Match[bytes]) -> bytes:
    groups = match.groupdict()
    value = groups.get("quoted") or groups.get("bare") or b""
    if _PLACEHOLDER.fullmatch(value) or value == _REDACTION_MARKER:
        return match.group(0)
    quote = groups.get("quote") or b""
    return (
        match.group("field")
        + match.group("separator")
        + (groups.get("prefix") or b"")
        + quote
        + _REDACTION_MARKER
        + quote
    )


_BUILT_IN_RULES = (
    _Rule(
        "private-key",
        re.compile(
            rb"-----BEGIN (?:ENCRYPTED |RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
            rb".*?-----END (?:ENCRYPTED |RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
            re.DOTALL,
        ),
    ),
    _Rule(
        "password-assignment",
        re.compile(
            rb"(?i)(?P<field>" + _NAME_START + _PASSWORD_NAME + rb"\d*)" + _SEPARATOR
            + _OPEN_STRING + rb"(?P<quoted>" + _STRING_BODY + rb"+)(?P=quote)"
        ),
        _credential_assignment,
    ),
    _Rule(
        "key-assignment",
        re.compile(
            rb"(?i)(?P<field>" + _NAME_START + _KEY_NAME + rb"\d*)" + _SEPARATOR
            + _OPEN_STRING + rb"(?P<quoted>(?:(?![\s])" + _STRING_BODY
            + rb"){8,})(?P=quote)"
        ),
        _credential_assignment,
    ),
    _Rule(
        # An unquoted value, as in .env files. It needs a digit and must not be
        # followed by more code, so that names and calls are kept.
        "bare-credential",
        re.compile(
            rb"(?i)(?P<field>" + _NAME_START + rb"(?:" + _PASSWORD_NAME + rb"|" + _KEY_NAME
            + rb")\d*)(?P<separator>[ \t]*[=:][ \t]*)"
            rb"(?=[A-Za-z_+/-]{0,4096}\d)(?P<bare>[A-Za-z0-9_+/-]{16,4096}={0,2})(?![\w.(\[+/=-])"
        ),
        _credential_assignment,
    ),
    _Rule(
        # export DB_PASSWORD=value, and the same without "export" on its own line.
        "shell-password",
        re.compile(
            rb"(?m)(?P<field>(?:\b(?:export|readonly|local|declare(?: -\w+)?)[ \t]+|^[ \t]*)"
            rb"(?:[A-Z0-9_]{0,64}(?<![A-Z0-9]))?(?:PASSWORD|PASSWD|PWD|PASSPHRASE|SECRET))"
            rb"(?P<separator>=)(?P<bare>[^\s'\"`$();,.\[\]{}]{1,1024})(?=[ \t]*(?:$|[;#&]))"
        ),
        _credential_assignment,
    ),
    _Rule(
        # #define DB_PASSWORD "value"
        "macro-password",
        re.compile(
            rb"(?i)(?P<field>\#[ \t]*define[ \t]+" + _NAME_PREFIX + _PASSWORD_NAME
            + rb"\d*)(?P<separator>[ \t]+\(?)"
            + _OPEN_STRING + rb"(?P<quoted>" + _STRING_BODY + rb"+)(?P=quote)"
        ),
        _credential_assignment,
    ),
    _Rule(
        # <input type="password" value="value">
        "form-password",
        re.compile(
            rb"(?i)(?P<field>\btype=['\"]?password\b[^<>]{0,300}?\bvalue)(?P<separator>=)"
            + _OPEN_STRING + rb"(?P<quoted>" + _STRING_BODY + rb"+)(?P=quote)"
        ),
        _credential_assignment,
    ),
    _Rule(
        # The default in os.getenv("DB_PASSWORD", "value"), define() in PHP, and
        # functions that store a value under a name, such as os.Setenv() in Go.
        "environment-default",
        re.compile(
            rb"(?i)(?P<field>(?:getenv|environ\.get|setdefault|\bdefine|\bfetch|\benv|getOrDefault|getProperty|"
            rb"setenv|putenv|set_var|SetEnvironmentVariable|setProperty|\bset|\bput|\badd)"
            rb"\([ \t]*['\"]"
            + _NAME_PREFIX + rb"(?:" + _PASSWORD_NAME + rb"|" + _KEY_NAME
            + rb")\d*['\"])(?P<separator>[ \t]*,[ \t]*)"
            + _OPEN_STRING + rb"(?P<quoted>" + _STRING_BODY + rb"+)(?P=quote)"
        ),
        _credential_assignment,
    ),
    _Rule(
        # connection.setPassword("value"), set_db_password("value"), .password("value").
        # Texts for people, such as prompt.password("Your password:"), have spaces.
        "password-setter",
        re.compile(
            rb"(?i)(?P<field>(?:\b(?:set|with|use)\w{0,64}?|[.>:])" + _PASSWORD_NAME
            + rb"\d*)(?P<separator>[ \t]{0,8}\([ \t]{0,40})" + _OPEN_STRING + _ONE_WORD
        ),
        _credential_assignment,
    ),
    _Rule(
        # The third argument of functions that connect to a database.
        "connection-password",
        re.compile(
            rb"(?i)(?P<field>\b(?:PDO|getConnection|mysqli|mysqli?_p?connect))"
            rb"(?P<separator>\((?:[^,()\n]{0,200},){2}[ \t]{0,40})" + _OPEN_STRING + _ONE_WORD
        ),
        _credential_assignment,
    ),
    _Rule(
        # curl -u user:value
        "curl-password",
        re.compile(
            rb"(?P<field>\bcurl\b[^\n|;]{0,300}?[ \t](?:-u|--user)[ =]?['\"]?[^\s:'\"$]{1,100})"
            rb"(?P<separator>:)(?P<bare>[^\s'\"]{1,1024})"
        ),
        _credential_assignment,
    ),
    _Rule(
        # mysql -pvalue, sshpass -p value, and --password=value of any program.
        "password-option",
        re.compile(
            rb"(?P<field>\b(?:mysql|mysqldump|mysqladmin|mariadb)\b[^\n|;&]{0,300}?[ \t]-p|"
            rb"\bsshpass[ \t]{1,8}-p|(?<![\w-])--(?:password|passwd|passphrase))"
            rb"(?P<separator>(?:(?<=sshpass -p)[ \t]?|(?<=[dse])=|(?<=-p)))"
            rb"(?P<bare>[^\s'\"`;|&)]{1,1024})"
        ),
        _credential_assignment,
    ),
    _Rule(
        # <meta name="api-key" content="value">
        "html-credential",
        re.compile(
            rb"(?i)(?P<field>\b(?:name|id)=['\"]?" + _NAME_PREFIX + rb"(?:" + _PASSWORD_NAME
            + rb"|" + _KEY_NAME + rb")\d*['\"]?[ \t][^<>]{0,100}?\b(?:content|value))"
            rb"(?P<separator>=)" + _OPEN_STRING
            + rb"(?P<quoted>(?:(?!\s)" + _STRING_BODY + rb"){8,})(?P=quote)"
        ),
        _credential_assignment,
    ),
    _Rule(
        # The short names "pass" and "pw", if the value looks like a password.
        "short-name-password",
        re.compile(
            rb"(?i)(?P<field>" + _NAME_START + rb"(?:pass|pw))" + _SEPARATOR + _OPEN_STRING
            + rb"(?=[^\s'\"`]{0,200}\d)(?P<quoted>(?:(?!\s)" + _STRING_BODY
            + rb"){8,})(?P=quote)"
        ),
        _credential_assignment,
    ),
    _Rule(
        # The password in scheme://user:password@host.
        "url-password",
        re.compile(
            rb"(?P<field>\b[A-Za-z][A-Za-z0-9+.-]{0,30}://[^\s:/@'\"]{0,256})(?P<separator>:)"
            rb"(?P<bare>[^\s/@'\"]{1,1024})(?=@)"
        ),
        _credential_assignment,
    ),
    _Rule(
        # Password=value; in a database connection string.
        "connection-string-password",
        re.compile(
            rb"(?i)(?P<field>\b(?:password|pwd))(?P<separator>=)"
            rb"(?P<bare>[^;'\"\s()]{1,1024})(?=;)"
        ),
        _credential_assignment,
    ),
    _Rule(
        "github-token",
        re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    ),
    _Rule(
        "gitlab-token",
        re.compile(rb"\bglpat-[A-Za-z0-9_-]{20,}\b"),
    ),
    _Rule(
        "slack-token",
        re.compile(rb"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    ),
    _Rule(
        "bearer-token",
        re.compile(rb"(?i)\bBearer[ \t]+[A-Za-z0-9._~+/-]{16,}"),
    ),
    _Rule(
        "google-api-key",
        re.compile(rb"\bAIza[0-9A-Za-z_-]{35}\b"),
    ),
    _Rule(
        "aws-access-key-id",
        re.compile(rb"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ),
    _Rule(
        "stripe-secret-key",
        re.compile(rb"\b(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{16,}\b"),
    ),
    _Rule(
        "openai-token",
        re.compile(rb"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    ),
    _Rule(
        "npm-token",
        re.compile(rb"\bnpm_[A-Za-z0-9]{36}\b"),
    ),
    _Rule(
        "jwt",
        re.compile(
            rb"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{8,}\."
            rb"[A-Za-z0-9_-]{8,}\b"
        ),
    ),
)


def _rules_for(config: SecretRedactionConfig) -> tuple[_Rule, ...]:
    if not config.enabled:
        return ()
    custom_rules = tuple(
        _Rule(
            f"custom-{index}",
            re.compile(re.escape(value.encode("utf-8"))),
        )
        for index, value in enumerate(config.custom_values, start=1)
    )
    return (*_BUILT_IN_RULES, *custom_rules)


def _redact_bytes(
    value: bytes,
    rules: tuple[_Rule, ...],
) -> tuple[bytes, int]:
    redacted_count = 0
    for rule in rules:
        if rule.replacement is None:
            value, count = rule.pattern.subn(_REDACTION_MARKER, value)
        else:
            count = 0

            def replace_match(match: re.Match[bytes]) -> bytes:
                nonlocal count
                replacement = rule.replacement(match)
                count += replacement != match.group(0)
                return replacement

            value = rule.pattern.sub(replace_match, value)
        redacted_count += count
    return value, redacted_count


_CREDENTIAL_NAME = re.compile(
    rb"(?i)" + _NAME_PREFIX + rb"(?:" + _PASSWORD_NAME + rb"|" + _KEY_NAME + rb")\d*"
)
_QUOTED = re.compile(_OPEN_STRING + rb"(?P<quoted>" + _STRING_BODY + rb"+)(?P=quote)")


def redact_text(value: str) -> str:
    """Return text, such as an error message, without recognized secrets."""
    redacted, _ = _redact_bytes(
        value.encode("utf-8", "surrogateescape"), _BUILT_IN_RULES
    )
    return redacted.decode("utf-8", "replace")


def _redact_named_value(name: object, value: object) -> object:
    """Redact the string in a keyword argument that is split into name and value."""
    if (
        isinstance(name, str)
        and isinstance(value, str)
        and _CREDENTIAL_NAME.fullmatch(name.encode("utf-8"))
        and (match := _QUOTED.fullmatch(value.encode("utf-8")))
        and not _PLACEHOLDER.fullmatch(match["quoted"])
        and match["quoted"] != _REDACTION_MARKER
    ):
        quote = match["quote"].decode()
        return f"{match['prefix'].decode()}{quote}{_REDACTION_MARKER.decode()}{quote}"
    return value


def redact_artifacts(
    documents: dict[str, dict[str, object]],
    config: SecretRedactionConfig | None = None,
) -> dict[str, dict[str, object]]:
    """Return sanitized artifacts and explicit per-artifact redaction metadata."""
    effective_config = config or SecretRedactionConfig()
    rules = _rules_for(effective_config)
    sanitized_documents: dict[str, dict[str, object]] = {}

    def sanitize(value: object) -> tuple[object, int]:
        if isinstance(value, dict):
            sanitized: dict[str, object] = {}
            count = 0
            if rules and value.get("kind") == "keyword":
                redacted_value = _redact_named_value(
                    value.get("name"), value.get("value")
                )
                if redacted_value != value.get("value"):
                    value = {**value, "value": redacted_value}
                    count += 1
            for key, item in value.items():
                if (
                    key in _PROTECTED_KEYS
                    or key.endswith(("_id", "_uid", "_hash"))
                ):
                    sanitized[key] = item
                    continue
                if (
                    key == "source_range"
                    and isinstance(item, str)
                    and value.get("source_range_encoding") == "base64"
                    and rules
                ):
                    decoded = base64.b64decode(item, validate=True)
                    redacted, item_count = _redact_bytes(decoded, rules)
                    sanitized[key] = base64.b64encode(redacted).decode("ascii")
                    count += item_count
                else:
                    sanitized_item, item_count = sanitize(item)
                    sanitized[key] = sanitized_item
                    count += item_count
            return sanitized, count
        if isinstance(value, (list, tuple)):
            sanitized_items: list[object] = []
            count = 0
            for item in value:
                sanitized_item, item_count = sanitize(item)
                sanitized_items.append(sanitized_item)
                count += item_count
            return sanitized_items, count
        if isinstance(value, str) and rules:
            redacted, count = _redact_bytes(value.encode("utf-8"), rules)
            return redacted.decode("utf-8"), count
        return value, 0

    for name, document in documents.items():
        sanitized, count = sanitize(document)
        if not isinstance(sanitized, dict):
            raise ValueError(f"{name}.json must be a JSON object.")
        sanitized["source_redaction"] = {
            "enabled": effective_config.enabled,
            "ruleset": _RULESET,
            "redacted_occurrences": count,
            "custom_values_configured": len(effective_config.custom_values),
        }
        sanitized_documents[name] = sanitized
    return sanitized_documents
