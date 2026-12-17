"""Bounded JSON serialization helpers for respan-tracing."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
import inspect
from itertools import islice
import json
import math
from pathlib import PurePath
import types
from typing import Any
from uuid import UUID

from respan_sdk.utils import serialization as respan_sdk_serialization

_MAX_SERIALIZATION_DEPTH = 32
_MAX_COLLECTION_ITEMS = 16_384
_MAX_STRING_BYTES = 65_536
_TRUNCATED_SUFFIX = "...[truncated]"

_CALLABLE_MEMBER_TYPES = (
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    classmethod,
    staticmethod,
)


def _type_name(value: Any) -> str:
    return type.__dict__["__name__"].__get__(type(value))


def _safe_bound_method(value: Any, name: str) -> Any:
    try:
        static_attr = inspect.getattr_static(value, name, None)
    except Exception:
        return None
    if static_attr is None or not isinstance(static_attr, _CALLABLE_MEMBER_TYPES):
        return None
    try:
        method = getattr(value, name, None)
    except Exception:
        return None
    return method if callable(method) else None


def _truncate_utf8(value: str, max_bytes: int = _MAX_STRING_BYTES) -> str:
    if max_bytes <= 0:
        return ""
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    suffix_bytes = len(_TRUNCATED_SUFFIX.encode("utf-8"))
    if max_bytes <= suffix_bytes:
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    return (
        encoded[: max_bytes - suffix_bytes].decode("utf-8", errors="ignore")
        + _TRUNCATED_SUFFIX
    )


def _safe_key_name(key: Any) -> str:
    if isinstance(key, Enum):
        return _safe_key_name(key.value)
    if isinstance(key, str):
        return _truncate_utf8(key)
    if key is None or isinstance(key, (bool, int, UUID, Decimal, PurePath)):
        return str(key)
    if isinstance(key, float):
        return str(key)
    return f"<{_type_name(key)}>"


def _serialize_bounded_fallback(
    value: Any,
    *,
    seen: set[int],
    depth: int,
    max_depth: int = _MAX_SERIALIZATION_DEPTH,
    max_items: int = _MAX_COLLECTION_ITEMS,
    max_string_bytes: int = _MAX_STRING_BYTES,
) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, Enum):
        return _serialize_bounded_fallback(
            value.value,
            seen=seen,
            depth=depth,
            max_depth=max_depth,
            max_items=max_items,
            max_string_bytes=max_string_bytes,
        )
    if isinstance(value, str):
        return _truncate_utf8(value, max_bytes=max_string_bytes)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (UUID, Decimal, PurePath)):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{_type_name(value)}: {len(value)} bytes>"

    if depth >= max(0, max_depth):
        return f"<{_type_name(value)}>"

    obj_id = id(value)
    if obj_id in seen:
        return f"<Circular {_type_name(value)}>"

    seen.add(obj_id)
    try:
        bound = max(0, max_items)
        if isinstance(value, dict):
            result: dict[str, Any] = {}
            truncated = False
            for index, (key, nested_value) in enumerate(
                islice(dict.items(value), bound + 1)
            ):
                if index >= bound:
                    truncated = True
                    break
                result[_safe_key_name(key)] = _serialize_bounded_fallback(
                    nested_value,
                    seen=seen,
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_items=max_items,
                    max_string_bytes=max_string_bytes,
                )
            if truncated:
                result["__truncated_items__"] = True
            return result

        if isinstance(value, (list, tuple, set, frozenset)):
            if isinstance(value, list):
                iterator = list.__iter__(value)
            elif isinstance(value, tuple):
                iterator = tuple.__iter__(value)
            elif isinstance(value, set):
                iterator = set.__iter__(value)
            else:
                iterator = frozenset.__iter__(value)
            items: list[Any] = []
            truncated = False
            for index, nested_value in enumerate(islice(iterator, bound + 1)):
                if index >= bound:
                    truncated = True
                    break
                items.append(
                    _serialize_bounded_fallback(
                        nested_value,
                        seen=seen,
                        depth=depth + 1,
                        max_depth=max_depth,
                        max_items=max_items,
                        max_string_bytes=max_string_bytes,
                    )
                )
            if truncated:
                items.append(f"<... truncated at {bound} items>")
            return items

        if not isinstance(value, type):
            model_dump = _safe_bound_method(value, "model_dump")
            if model_dump is not None:
                try:
                    dumped = model_dump()
                except Exception:
                    return f"<{_type_name(value)}>"
                return _serialize_bounded_fallback(
                    dumped,
                    seen=seen,
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_items=max_items,
                    max_string_bytes=max_string_bytes,
                )

            tolist = _safe_bound_method(value, "tolist")
            if tolist is not None:
                try:
                    converted = tolist()
                except Exception:
                    return f"<{_type_name(value)}>"
                return _serialize_bounded_fallback(
                    converted,
                    seen=seen,
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_items=max_items,
                    max_string_bytes=max_string_bytes,
                )

            if is_dataclass(value):
                dc_result: dict[str, Any] = {}
                for index, field in enumerate(fields(value)):
                    if index >= bound:
                        dc_result["__truncated_items__"] = True
                        break
                    try:
                        field_val = getattr(value, field.name)
                    except Exception:
                        dc_result[field.name] = f"<{_type_name(value)}>"
                        continue
                    dc_result[field.name] = _serialize_bounded_fallback(
                        field_val,
                        seen=seen,
                        depth=depth + 1,
                        max_depth=max_depth,
                        max_items=max_items,
                        max_string_bytes=max_string_bytes,
                    )
                return dc_result
    finally:
        seen.discard(obj_id)

    return f"<{_type_name(value)}>"


def bounded_serialize(value: Any, *, redact_secrets: bool = True) -> Any:
    """Serialize with respan-sdk when available, falling back to a bounded local serializer."""
    if getattr(respan_sdk_serialization, "_BOUNDED_SERIALIZATION", False):
        if redact_secrets:
            return respan_sdk_serialization.serialize_value(value=value)
        try:
            return respan_sdk_serialization.serialize_value(
                value=value, redact_secrets=False
            )
        except TypeError:
            return respan_sdk_serialization.serialize_value(value=value)
    return _serialize_bounded_fallback(value, seen=set(), depth=0)


def safe_json_dumps(
    value: Any,
    *,
    indent: int | None = None,
    sort_keys: bool = False,
    ensure_ascii: bool = True,
    redact_secrets: bool = True,
) -> str:
    """Serialize value to JSON using bounded serialization instead of default=str."""
    return json.dumps(
        bounded_serialize(value, redact_secrets=redact_secrets),
        indent=indent,
        sort_keys=sort_keys,
        ensure_ascii=ensure_ascii,
    )
