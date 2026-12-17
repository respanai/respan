from dataclasses import fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
import math
from pathlib import PurePath
from typing import Any
from uuid import UUID

_MAX_SERIALIZATION_DEPTH = 32
_BOUNDED_SERIALIZATION = True


def json_serial(obj):
    """JSON serializer for objects not serializable by default json code"""

    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    raise TypeError("Type %s not serializable" % type(obj))


def _serialize_value(value: Any, *, seen: set[int], depth: int) -> Any:
    if value is None:
        return None

    if isinstance(value, bool):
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
        if isinstance(value, dict):
            return {
                str(key): _serialize_value(nested_value, seen=seen, depth=depth + 1)
                for key, nested_value in value.items()
            }

        if isinstance(value, (list, tuple, set, frozenset)):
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
    """Convert payload values into bounded, JSON-serializable structures."""
    return _serialize_value(value, seen=set(), depth=0)
