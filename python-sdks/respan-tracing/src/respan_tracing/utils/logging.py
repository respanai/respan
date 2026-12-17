"""
Logging utilities for Respan tracing.

This module provides a consistent way to create child loggers that properly
inherit from the main Respan logger, avoiding the confusing dependency
on __name__ matching the logger prefix.
"""

import json
import logging
from respan_tracing.constants.generic_constants import LOGGER_NAME
from typing import Any, Dict, List
from opentelemetry.trace import SpanContext
from opentelemetry.semconv_ai import SpanAttributes

from respan_tracing.constants.respan_config import (
    HIGHLIGHTED_ATTRIBUTE_KEY_SUBSTRINGS,
)


def get_respan_logger(name: str) -> logging.Logger:
    """
    Create a child logger under the Respan logger hierarchy.

    This ensures proper inheritance regardless of the LOGGER_NAME value
    and makes the hierarchy explicit and intentional.

    Args:
        name: The child logger name (e.g., 'core.exporter', 'core.client')

    Returns:
        A logger that inherits from the main Respan logger

    Example:
        # In exporter.py
        from respan_tracing.utils.logging import get_respan_logger
        logger = get_respan_logger('core.exporter')

        # In client.py
        logger = get_respan_logger('core.client')
    """
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


def get_main_logger() -> logging.Logger:
    """
    Get the main Respan logger.

    Returns:
        The main Respan logger instance
    """
    return logging.getLogger(LOGGER_NAME)


def _safe_value_for_preview(value: Any) -> Any:
    """Safely convert values for debug preview, truncating large content."""
    from respan_tracing.utils.serialization import bounded_serialize

    try:
        serialized = bounded_serialize(value)
        if isinstance(serialized, (list, tuple)):
            return [
                item if isinstance(item, (bool, int, float)) or item is None else str(item)[:500]
                for item in serialized[:100]
            ]
        if isinstance(serialized, dict):
            return {
                str(k): (
                    v if isinstance(v, (bool, int, float)) or v is None else str(v)[:500]
                )
                for k, v in list(serialized.items())[:100]
            }
        if isinstance(serialized, str):
            return serialized if len(serialized) <= 1000 else serialized[:1000] + "...<truncated>"
        return serialized
    except Exception:
        return "<unserializable>"


def build_spans_export_preview(spans: List[Any]) -> str:
    """
    Build a sanitized preview for spans about to be exported.

    Returns a JSON string of dicts with name, ids, key attributes, and highlighted attributes.
    """
    from respan_tracing.utils.serialization import safe_json_dumps

    preview: List[Dict[str, Any]] = []
    for s in spans:
        try:
            ctx: SpanContext = s.get_span_context()  # type: ignore[attr-defined]
            attrs: Dict[str, Any] = getattr(s, "attributes", {}) or {}

            highlighted_keys = [
                k
                for k in attrs.keys()
                if any(
                    x in str(k).lower() for x in HIGHLIGHTED_ATTRIBUTE_KEY_SUBSTRINGS
                )
            ]
            preview.append(
                {
                    "name": getattr(s, "name", "<unknown>"),
                    "trace_id": format(ctx.trace_id, "032x") if ctx else None,
                    "span_id": format(ctx.span_id, "016x") if ctx else None,
                    "parent_span_id": getattr(s._parent, "span_id", None),
                    "kind": attrs.get(SpanAttributes.TRACELOOP_SPAN_KIND),
                    "entity_path": attrs.get(SpanAttributes.TRACELOOP_ENTITY_PATH),
                    "attributes_count": len(attrs),
                    "highlighted_attributes": {
                        str(k): _safe_value_for_preview(attrs.get(k))
                        for k in highlighted_keys
                    },
                }
            )
        except Exception as e:
            preview.append({"error": f"failed_to_preview_span: {type(e).__name__}"})

    return safe_json_dumps(preview, indent=2)
