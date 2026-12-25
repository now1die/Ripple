"""Conservative secret detection for Phase 1 JSON artifacts."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from typing import Callable


_REDACTION_MARKER = b"[REDACTED]"
_RULESET = "evomind-secret-v1"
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


def _credential_assignment(match: re.Match[bytes]) -> bytes:
    quote = match.group("quote") or b""
    return (
        match.group("field")
        + match.group("separator")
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
        "credential-assignment",
        re.compile(
            rb"(?i)(?P<field>\b(?:password|passwd|pwd|secret|api[_-]?key|"
            rb"api[_-]?token|access[_-]?token|auth[_-]?token|"
            rb"client[_-]?secret|private[_-]?key|"
            rb"aws[_-]?secret[_-]?access[_-]?key)\b)"
            rb"(?P<separator>[ \t]*(?:=|:[ \t]*)[ \t]*)"
            rb"(?:(?P<quote>['\"])(?P<quoted>[^'\"\\\r\n]{8,})(?P=quote)"
            rb"|(?P<bare>[A-Za-z0-9_+/=-]{16,}))"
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
            value, count = rule.pattern.subn(rule.replacement, value)
        redacted_count += count
    return value, redacted_count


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
