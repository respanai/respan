"""Serialize only JSON values and known native SDK dataclasses."""

from __future__ import annotations

import dataclasses
import json
import math
import re

MAX_DEPTH = 128
MAX_ITEMS = 16_384
MAX_TEXT_BYTES = 65_536

_SECRET = re.compile(
    r"(?:api[_-]?key|authorization|access[_-]?token|refresh[_-]?token|auth[_-]?token|client[_-]?secret|password|credential|secret|token)",
    re.IGNORECASE,
)
_BEARER = re.compile(r"(?i)\b(?:Bearer|Basic)\s+(?:\[REDACTED\]|[^\s,;\"'{}\[\]\\]+)")
_ASSIGNMENT = re.compile(
    r"(?P<prefix>['\"]?(?:api[_-]?key|authorization|access[_-]?token|password|secret|token)['\"]?\s*[:=]\s*)(?:(?P<quote>['\"])(?:\\.|(?!(?P=quote)|\\).)*(?P=quote)|\[REDACTED\]|[^\s,;&?#}\]\[\"']+)",
    re.IGNORECASE,
)
_KEY = re.compile(r"\b(?:sk-(?:or-v1-)?[A-Za-z0-9_-]{8,}|crsr_[A-Za-z0-9_-]{8,})\b")


def _truncate_utf8(value, limit=MAX_TEXT_BYTES):
    encoded = value.encode("utf-8")
    if len(encoded) <= limit:
        return value
    suffix = "...[truncated]"
    return encoded[: max(0, limit - len(suffix))].decode("utf-8", errors="ignore") + suffix


def redact_text(value):
    value = re.sub(r"(https?://)[^/\s?\"\']+@", r"\1[REDACTED]@", value)
    value = _BEARER.sub("Bearer [REDACTED]", value)
    value = _KEY.sub("[REDACTED]", value)
    value = _ASSIGNMENT.sub(
        lambda m: m["prefix"] + (m["quote"] or "") + "[REDACTED]" + (m["quote"] or ""),
        value,
    )
    return _truncate_utf8(value)


def safe(value, seen=None, *, depth=0, schema=False):
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else None
    if type(value) is str:
        if depth < MAX_DEPTH:
            try:
                parsed = json.loads(value)
            except (ValueError, TypeError):
                return redact_text(value)
            if isinstance(parsed, (dict, list)):
                return _truncate_utf8(
                    json.dumps(
                        safe(parsed, seen, depth=depth + 1, schema=schema),
                        separators=(",", ":"),
                    )
                )
        return redact_text(value)
    if depth >= MAX_DEPTH:
        return None
    seen = set() if seen is None else seen
    if id(value) in seen:
        return "[Circular]"
    original_id = id(value)
    seen.add(original_id)
    try:
        if (
            not isinstance(value, type)
            and dataclasses.is_dataclass(value)
            and type(value).__module__.startswith("cursor_sdk")
        ):
            dc_dict = {}
            for f in dataclasses.fields(value)[:MAX_ITEMS]:
                if f.name.startswith("_"):
                    continue
                try:
                    field_val = getattr(value, f.name)
                except Exception:
                    continue
                if not callable(field_val):
                    dc_dict[f.name] = field_val
            value = dc_dict
        if type(value) is dict:
            result = {}
            for index, (key, item) in enumerate(value.items()):
                if index >= MAX_ITEMS:
                    result["__truncated_items__"] = True
                    break
                if type(key) is not str:
                    continue
                if key in ("properties", "$defs", "definitions"):
                    result[key] = (
                        {
                            k: safe(
                                {
                                    nk: "[REDACTED]"
                                    if _SECRET.fullmatch(k)
                                    and nk in ("default", "enum", "examples", "const")
                                    else nv
                                    for nk, nv in v.items()
                                },
                                seen,
                                depth=depth + 1,
                                schema=True,
                            )
                            if type(v) is dict
                            else safe(v, seen, depth=depth + 1, schema=True)
                            for k, v in list(item.items())[:MAX_ITEMS]
                        }
                        if type(item) is dict
                        else safe(item, seen, depth=depth + 1)
                    )
                elif (
                    _SECRET.fullmatch(key)
                    or key.lower() in ("env", "env_vars", "envvars", "headers", "auth")
                    or key.lower().endswith(
                        ("_token", "_secret", "_password", "_api_key")
                    )
                ):
                    result[key] = "[REDACTED]"
                else:
                    result[key] = safe(item, seen, depth=depth + 1, schema=schema)
            return result
        if type(value) in (list, tuple):
            items = [
                safe(item, seen, depth=depth + 1, schema=schema)
                for item in value[:MAX_ITEMS]
            ]
            if len(value) > MAX_ITEMS:
                items.append(f"<... truncated at {MAX_ITEMS} items>")
            return items
        return None
    finally:
        seen.discard(original_id)


def dumps(value):
    return json.dumps(safe(value), separators=(",", ":"), allow_nan=False)
