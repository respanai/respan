"""Turn Playwright call arguments and results into the JSON Respan renders."""

from __future__ import annotations

import inspect
import json
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from itertools import islice
from typing import Any, Optional

from respan_sdk.utils.serialization import (
    _REDACTED,
    _SECRET_PLACEHOLDER_RE,
    is_sensitive_key,
)

from respan_instrumentation_playwright._constants import (
    MASKED_TEXT,
    OUTPUT_TEXT_LIMIT,
    SCREENSHOT_METHOD,
    TRUNCATED_SUFFIX,
)

_MAX_DEPTH = 8
_MAX_ITEMS = 16_384


def _safe_type_name(value: Any) -> str:
    return type.__dict__["__name__"].__get__(type(value))


def _safe_impl_obj(value: Any) -> Any:
    """Read Playwright's ``_impl_obj`` from instance storage without running descriptors or ``__getattr__``."""
    try:
        instance_dict = object.__getattribute__(value, "__dict__")
    except AttributeError:
        return None
    if not isinstance(instance_dict, dict):
        return None
    return dict.get(instance_dict, "_impl_obj")


def _safe_callable_name(value: Any) -> str:
    try:
        name = object.__getattribute__(value, "__name__")
    except AttributeError:
        return _safe_type_name(value)
    return name if isinstance(name, str) else _safe_type_name(value)


def _safe_key_text(key: Any) -> str:
    if isinstance(key, str):
        return _text(key)
    if key is None or isinstance(key, (bool, int)):
        return str(key)
    if isinstance(key, float):
        return str(key)
    return f"<{_safe_type_name(key)}>"


def _is_preserved_placeholder(value: Any) -> bool:
    return isinstance(value, str) and (
        value == MASKED_TEXT or bool(_SECRET_PLACEHOLDER_RE.match(value))
    )


def _text(value: str) -> str:
    if len(value) <= OUTPUT_TEXT_LIMIT:
        return value
    return value[:OUTPUT_TEXT_LIMIT] + TRUNCATED_SUFFIX.format(size=len(value))


def _describe(impl: Any) -> dict[str, Any]:
    """A Playwright object, from attributes it keeps locally (no browser round trip)."""
    kind = _safe_type_name(impl)
    described: dict[str, Any] = {"type": kind}
    if selector := getattr(impl, "_selector", None):
        described["selector"] = selector
    for name in ("url", "status", "method", "suggested_filename"):
        value = getattr(type(impl), name, None)
        if isinstance(value, property):
            try:
                described[name] = getattr(impl, name)
            except Exception:  # noqa: BLE001 - telemetry must fail open
                continue
    return described


def jsonable(
    value: Any,
    *,
    depth: int = 0,
    seen: set[int] | None = None,
    max_depth: int = _MAX_DEPTH,
    max_items: int = _MAX_ITEMS,
) -> Any:
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, str):
        return _text(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, bytes | bytearray | memoryview):
        return {"type": "bytes", "length": len(value)}
    if isinstance(value, re.Pattern):
        return value.pattern
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if depth >= max(0, max_depth):
        return {"type": _safe_type_name(value), "truncated": True}

    active_seen = seen if seen is not None else set()
    obj_id = id(value)
    if obj_id in active_seen:
        return {"type": _safe_type_name(value), "circular": True}

    active_seen.add(obj_id)
    try:
        if (impl := _safe_impl_obj(value)) is not None:
            return _describe(impl)
        if isinstance(value, Mapping):
            bound = max(0, max_items)
            result: dict[str, Any] = {}
            truncated = False
            for index, (k, v) in enumerate(islice(value.items(), bound + 1)):
                if index >= bound:
                    truncated = True
                    break
                key_name = _safe_key_text(k)
                if is_sensitive_key(k) and not _is_preserved_placeholder(v):
                    result[key_name] = _REDACTED
                else:
                    result[key_name] = jsonable(
                        v,
                        depth=depth + 1,
                        seen=active_seen,
                        max_depth=max_depth,
                        max_items=max_items,
                    )
            if truncated:
                result["__truncated_items__"] = True
            return result
        if isinstance(value, Sequence):
            bound = max(0, max_items)
            items: list[Any] = []
            truncated = False
            for index, v in enumerate(islice(value, bound + 1)):
                if index >= bound:
                    truncated = True
                    break
                items.append(
                    jsonable(
                        v,
                        depth=depth + 1,
                        seen=active_seen,
                        max_depth=max_depth,
                        max_items=max_items,
                    )
                )
            if truncated:
                items.append({"type": "truncated", "max_items": bound})
            return items
        if callable(value):
            return {"type": "function", "name": _safe_callable_name(value)}
    finally:
        active_seen.discard(obj_id)
    return {"type": _safe_type_name(value)}


def json_string(value: Any) -> str:
    return json.dumps(jsonable(value), ensure_ascii=False)


@cache
def _signature(function: Callable[..., Any]) -> inspect.Signature:
    return inspect.signature(function)


def call_arguments(
    function: Callable[..., Any], public: Any, args: tuple, kwargs: dict
) -> dict[str, Any]:
    """The arguments the caller passed, by name (defaults and ``None`` left out)."""
    try:
        bound = _signature(function).bind(public, *args, **kwargs)
        arguments = {
            name: jsonable(value)
            for name, value in list(bound.arguments.items())[1:]
            if value is not None
        }
    except Exception:  # noqa: BLE001 - telemetry must fail open
        return {}
    # A Locator call acts on the locator's own selector, like the trace viewer shows.
    if (selector := getattr(getattr(public, "_impl_obj", None), "_selector", None)) and (
        "selector" not in arguments
    ):
        arguments = {"locator": selector, **arguments}
    return arguments


def call_result(
    result: Any, *, screenshot: Callable[[bytes], Optional[dict[str, Any]]]
) -> Any:
    """The call's return value; image bytes become an inline JPEG image part."""
    if result is None:
        return None
    if isinstance(result, bytes) and _is_image(result):
        part = screenshot(result)
        return {SCREENSHOT_METHOD: part} if part else jsonable(result)
    return jsonable(result)


def _is_image(data: bytes) -> bool:
    return data[:8] == b"\x89PNG\r\n\x1a\n" or data[:3] == b"\xff\xd8\xff"
