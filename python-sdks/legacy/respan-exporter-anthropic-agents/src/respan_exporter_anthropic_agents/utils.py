"""Utility helpers for Anthropic Agent SDK exporter."""

from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
import math
from pathlib import PurePath
from typing import Any, Dict, List, Optional
from uuid import UUID

from respan_sdk.constants.tracing_constants import (
    RESPAN_TRACING_INGEST_ENDPOINT,
    resolve_tracing_ingest_endpoint,
)


def resolve_export_endpoint(base_url: Optional[str]) -> str:
    """Resolve tracing ingest endpoint from a base URL or full ingest URL."""
    if not base_url:
        return RESPAN_TRACING_INGEST_ENDPOINT
    return resolve_tracing_ingest_endpoint(base_url=base_url)


from datetime import datetime, timezone  # keep timezone for utc_now
_MAX_SERIALIZATION_DEPTH = 32


def utc_now() -> datetime:
    """Return current UTC datetime."""
    return datetime.now(timezone.utc)


def coerce_int(value: Any) -> Optional[int]:
    """Convert value to int if possible."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_trace_name_from_prompt(prompt: Any) -> Optional[str]:
    """Create a readable trace name from user prompt text."""
    if not isinstance(prompt, str):
        return None
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        return None
    return cleaned_prompt[:120]


def _serialize_value(
    value: Any,
    *,
    seen: set[int],
    depth: int,
) -> Any:
    if value is None or isinstance(value, bool):
        return value

    if isinstance(value, Enum):
        return _serialize_value(value.value, seen=seen, depth=depth)

    if isinstance(value, (str, int)):
        return value

    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, (UUID, Decimal, PurePath)):
        return str(value)

    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{type(value).__name__}: {len(value)} bytes>"

    if depth >= _MAX_SERIALIZATION_DEPTH:
        return f"<{type(value).__name__}>"

    obj_id = id(value)
    if obj_id in seen:
        return f"<Circular {type(value).__name__}>"

    seen.add(obj_id)
    try:
        if isinstance(value, Mapping):
            return {
                str(key): _serialize_value(
                    nested_value, seen=seen, depth=depth + 1
                )
                for key, nested_value in value.items()
            }

        if (
            isinstance(value, Sequence)
            and not isinstance(value, (str, bytes, bytearray, memoryview))
        ) or isinstance(value, (set, frozenset)):
            return [
                _serialize_value(nested_value, seen=seen, depth=depth + 1)
                for nested_value in value
            ]

        if not isinstance(value, type):
            model_dump = getattr(value, "model_dump", None)
            if callable(model_dump):
                try:
                    dumped = model_dump()
                except Exception:
                    return f"<{type(value).__name__}>"
                return _serialize_value(dumped, seen=seen, depth=depth + 1)

            tolist = getattr(value, "tolist", None)
            if callable(tolist):
                try:
                    converted = tolist()
                except Exception:
                    return f"<{type(value).__name__}>"
                return _serialize_value(converted, seen=seen, depth=depth + 1)

            if is_dataclass(value):
                return {
                    field.name: _serialize_value(
                        getattr(value, field.name), seen=seen, depth=depth + 1
                    )
                    for field in fields(value)
                }
    finally:
        seen.discard(obj_id)

    return f"<{type(value).__name__}>"


def serialize_value(value: Any) -> Any:
    """Convert complex payload values into bounded, JSON-serializable structures."""
    return _serialize_value(value, seen=set(), depth=0)


def serialize_metadata(value: Any) -> Optional[Dict[str, Any]]:
    """Normalize metadata field for Respan payload."""
    serialized_value = serialize_value(value=value)
    if serialized_value is None:
        return None
    if isinstance(serialized_value, dict):
        return serialized_value
    return {"value": serialized_value}


def serialize_tool_calls(value: Any) -> Optional[List[Dict[str, Any]]]:
    """Normalize tool calls into list[dict]."""
    serialized_value = serialize_value(value=value)
    if serialized_value is None:
        return None
    if isinstance(serialized_value, list):
        normalized_list: List[Dict[str, Any]] = []
        for item in serialized_value:
            if isinstance(item, dict):
                normalized_list.append(item)
            else:
                normalized_list.append({"value": item})
        return normalized_list
    if isinstance(serialized_value, dict):
        return [serialized_value]
    return [{"value": serialized_value}]


def extract_session_id_from_system_message(system_message: Any) -> Optional[str]:
    """Extract session id from a SystemMessage payload."""
    system_data = getattr(system_message, "data", None) or {}
    raw_session_id = (
        system_data.get("session_id")
        or system_data.get("sessionId")
        or system_data.get("id")
    )
    if raw_session_id:
        return str(raw_session_id)
    return None
