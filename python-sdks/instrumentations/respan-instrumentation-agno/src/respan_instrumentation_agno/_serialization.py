"""Bounded content serialization for provider and user payloads."""

from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from itertools import islice
import json
import math
from pathlib import PurePath
import re
from typing import Any
from uuid import UUID

MAX_ITEMS = 64
_MAX_SERIALIZATION_DEPTH = 32
_SECRET = re.compile(
    r"authorization|api[_-]?key|access[_-]?token|password|secret|"
    r"cookie|token|credential|private[_-]?key|headers|dsn",
    re.IGNORECASE,
)
_INLINE = re.compile(
    r"(?i)\b(bearer\s+|(?:api[_-]?key|password|secret)\s*[:=]\s*)[^\s,;]+"
)


def safe_text(value: str) -> str:
    return _INLINE.sub(lambda m: m.group(1) + "[REDACTED]", value[:8192])


def safe_value(
    value: Any,
    depth: int = 0,
    _seen: set[int] | None = None,
) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Enum):
        return safe_value(value.value, depth, _seen=_seen)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return safe_text(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (UUID, Decimal, PurePath)):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{type(value).__name__}: {len(value)} bytes>"

    if depth >= _MAX_SERIALIZATION_DEPTH:
        return f"<{type(value).__name__}>"

    seen = set() if _seen is None else _seen
    obj_id = id(value)
    if obj_id in seen:
        return f"<Circular {type(value).__name__}>"

    seen.add(obj_id)
    try:
        if isinstance(value, Mapping):
            return {
                str(key): "[REDACTED]"
                if _SECRET.search(str(key))
                else safe_value(item, depth + 1, _seen=seen)
                for key, item in islice(value.items(), MAX_ITEMS)
                if isinstance(key, (str, int, bool))
            }
        if (
            isinstance(value, Sequence)
            and not isinstance(value, (str, bytes, bytearray, memoryview))
        ) or isinstance(value, (set, frozenset)):
            return [
                safe_value(item, depth + 1, _seen=seen)
                for item in islice(value, MAX_ITEMS)
            ]

        if not isinstance(value, type):
            if is_dataclass(value):
                return safe_value(
                    {f.name: getattr(value, f.name) for f in fields(value)[:MAX_ITEMS]},
                    depth + 1,
                    _seen=seen,
                )
            if type(value).__module__.startswith("agno."):
                method = getattr(value, "to_dict", None)
                if callable(method):
                    try:
                        dumped = method()
                    except Exception:
                        return f"<{type(value).__name__}>"
                    return safe_value(dumped, depth + 1, _seen=seen)

            from pydantic import BaseModel

            if isinstance(value, BaseModel):
                try:
                    dumped = value.model_dump()
                except Exception:
                    return f"<{type(value).__name__}>"
                return safe_value(dumped, depth + 1, _seen=seen)

            tolist = getattr(value, "tolist", None)
            if callable(tolist):
                try:
                    converted = tolist()
                except Exception:
                    return f"<{type(value).__name__}>"
                return safe_value(converted, depth + 1, _seen=seen)
    finally:
        seen.discard(obj_id)

    return f"<{type(value).__name__}>"


def json_string(value: Any) -> str:
    try:
        result = json.dumps(
            safe_value(value), ensure_ascii=False, separators=(",", ":")
        )
    except Exception:  # noqa: BLE001 - telemetry must not break user serialization
        return json.dumps(f"<{type(value).__name__}>")
    if len(result.encode("utf-8")) > 16384:
        return json.dumps(
            {"preview": result[:2048], "truncated": True}, ensure_ascii=False
        )
    return result


def exception_text(exception: BaseException) -> str:
    for arg in exception.args:
        if isinstance(arg, str):
            return safe_text(arg)
    return type(exception).__name__
