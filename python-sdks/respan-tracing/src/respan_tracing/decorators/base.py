from dataclasses import fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
import inspect
import json
import math
from pathlib import PurePath
from functools import wraps
from typing import Any, Awaitable, Callable, Optional, ParamSpec, TypeVar
from uuid import UUID

from opentelemetry.semconv_ai import SpanAttributes
from opentelemetry.trace.status import Status, StatusCode
from respan_sdk import FilterParamDict
from respan_sdk.utils import serialization as respan_sdk_serialization

from respan_tracing.constants.generic_constants import LOGGER_NAME_DECORATORS
from respan_tracing.utils.auto_flush import (
    flush_after_span,
    has_recording_parent_span,
)
from respan_tracing.utils.context import is_content_tracing_enabled
from respan_tracing.utils.logging import get_respan_logger
from respan_tracing.utils.span_setup import LinksParam, cleanup_span, setup_span

logger = get_respan_logger(LOGGER_NAME_DECORATORS)


P = ParamSpec("P")
R = TypeVar("R")
F = TypeVar("F", bound=Callable[P, R | Awaitable[R]])


def _is_json_size_valid(json_str: str) -> bool:
    """Check if JSON string size is less than 1MB"""
    return len(json_str) < 1_000_000


# Published instrumentations (crewai, agentspec, haystack <= their current
# releases) import this private name; keep it as an alias.
_should_send_prompts = is_content_tracing_enabled


def _is_async_method(fn):
    """Check if function is async or async generator"""
    return inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn)


def _setup_span(
    entity_name: str,
    span_kind: str,
    version: Optional[int] = None,
    processors=None,
    export_filter: Optional[FilterParamDict] = None,
    links: LinksParam = None,
    sample_rate: Optional[float] = None,
):
    """Setup OpenTelemetry span and context.

    Delegates to the shared setup_span() utility.
    Returns (span, ctx_token) for backward compatibility with existing callers.
    Context tokens for entity_name/entity_path are tracked internally and
    cleaned up in _cleanup_span().
    """
    span, ctx_token, entity_name_token, entity_path_token = setup_span(
        entity_name=entity_name,
        span_kind=span_kind,
        version=version,
        processors=processors,
        export_filter=export_filter,
        links=links,
        sample_rate=sample_rate,
    )
    # Store extra tokens on the span object for _cleanup_span to detach
    span._entity_name_token = entity_name_token
    span._entity_path_token = entity_path_token
    return span, ctx_token


def _handle_span_input(span, args, kwargs):
    """Handle entity input logging"""
    try:
        if is_content_tracing_enabled():
            json_input = json.dumps(
                {
                    "args": [_serialize_entity_value(value) for value in args],
                    "kwargs": {
                        str(key): _serialize_entity_value(value)
                        for key, value in kwargs.items()
                    },
                }
            )
            if _is_json_size_valid(json_input):
                span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_INPUT, json_input)
    except (RecursionError, TypeError, ValueError) as error:
        logger.debug("Skipping span input that could not be serialized: %s", error)


_MAX_SERIALIZATION_DEPTH = 32


def _serialize_bounded_fallback(value: Any, *, seen: set[int], depth: int) -> Any:
    """Bounded serializer fallback when paired with an older respan-sdk release."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, Enum):
        return _serialize_bounded_fallback(value.value, seen=seen, depth=depth)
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
                str(key): _serialize_bounded_fallback(
                    nested_value, seen=seen, depth=depth + 1
                )
                for key, nested_value in value.items()
            }
        if isinstance(value, (list, tuple, set, frozenset)):
            return [
                _serialize_bounded_fallback(nested_value, seen=seen, depth=depth + 1)
                for nested_value in value
            ]

        if not isinstance(value, type):
            model_dump = getattr(value, "model_dump", None)
            if callable(model_dump):
                try:
                    dumped = model_dump()
                except Exception:
                    return f"<{type(value).__name__}>"
                return _serialize_bounded_fallback(dumped, seen=seen, depth=depth + 1)

            tolist = getattr(value, "tolist", None)
            if callable(tolist):
                try:
                    converted = tolist()
                except Exception:
                    return f"<{type(value).__name__}>"
                return _serialize_bounded_fallback(
                    converted, seen=seen, depth=depth + 1
                )

            if is_dataclass(value):
                return {
                    field.name: _serialize_bounded_fallback(
                        getattr(value, field.name), seen=seen, depth=depth + 1
                    )
                    for field in fields(value)
                }
    finally:
        seen.discard(obj_id)

    return f"<{type(value).__name__}>"


def _serialize_entity_value(value: Any) -> Any:
    """Bound arbitrary runtime objects without traversing private client state."""
    if getattr(respan_sdk_serialization, "_BOUNDED_SERIALIZATION", False):
        return respan_sdk_serialization.serialize_value(value=value)
    return _serialize_bounded_fallback(value, seen=set(), depth=0)


_serialize_input_value = _serialize_entity_value


def _handle_span_output(span, result):
    """Handle entity output logging"""
    try:
        if is_content_tracing_enabled():
            json_output = json.dumps(_serialize_entity_value(result))
            if _is_json_size_valid(json_output):
                span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_OUTPUT, json_output)
    except (RecursionError, TypeError, ValueError) as error:
        logger.debug("Skipping span output that could not be serialized: %s", error)


def _cleanup_span(span, ctx_token, *, is_root_boundary: bool = False):
    """End span and detach all context tokens."""
    cleanup_span(
        span,
        ctx_token,
        entity_name_token=getattr(span, "_entity_name_token", None),
        entity_path_token=getattr(span, "_entity_path_token", None),
    )
    flush_after_span(is_root_boundary)


def _handle_generator(span, ctx_token, generator, *, is_root_boundary: bool = False):
    """Handle generator functions"""
    try:
        for item in generator:
            yield item
    except Exception as e:
        span.set_status(Status(StatusCode.ERROR, str(e)))
        span.record_exception(e)
        raise
    finally:
        _cleanup_span(span, ctx_token, is_root_boundary=is_root_boundary)


async def _ahandle_generator(
    span, ctx_token, async_generator, *, is_root_boundary: bool = False
):
    """Handle async generator functions"""
    try:
        async for item in async_generator:
            yield item
    except Exception as e:
        span.set_status(Status(StatusCode.ERROR, str(e)))
        span.record_exception(e)
        raise
    finally:
        _cleanup_span(span, ctx_token, is_root_boundary=is_root_boundary)


def create_entity_method(
    name=None,
    version: Optional[int] = None,
    method_name: Optional[str] = None,
    span_kind: str = "task",
    processors=None,
    export_filter: Optional[FilterParamDict] = None,
    links: LinksParam = None,
    sample_rate: Optional[float] = None,
) -> Callable[[F], F]:
    """Create entity decorator for methods or classes"""

    if method_name is not None:
        # Class decorator
        return _create_entity_class(
            name=name,
            version=version,
            method_name=method_name,
            span_kind=span_kind,
            processors=processors,
            export_filter=export_filter,
            links=links,
            sample_rate=sample_rate,
        )
    else:
        # Method decorator
        return _create_entity_method_decorator(
            name=name,
            version=version,
            span_kind=span_kind,
            processors=processors,
            export_filter=export_filter,
            links=links,
            sample_rate=sample_rate,
        )


def _create_entity_method_decorator(
    name=None,
    version: Optional[int] = None,
    span_kind: str = "task",
    processors=None,
    export_filter: Optional[FilterParamDict] = None,
    links: LinksParam = None,
    sample_rate: Optional[float] = None,
) -> Callable[[F], F]:
    """Create method decorator.

    Args:
        name: Span name. Can be:
            - str: static name used for all invocations
            - callable: called with (*args, **kwargs) at each invocation,
              must return a str. Useful for dynamic span names based on
              runtime arguments (e.g., evaluator config).
            - None: defaults to the decorated function's __name__
    """

    def decorator(fn: F) -> F:
        # Static name resolved once; callable resolved per-call below
        is_name_callable = callable(name)
        static_name = None if is_name_callable else (name or fn.__name__)

        def _resolve_name(*args, **kwargs) -> str:
            if is_name_callable:
                try:
                    return name(*args, **kwargs)
                except Exception as e:
                    logger.warning(
                        f"Dynamic span name callable failed for {fn.__name__}: {e}. "
                        f"Falling back to function name."
                    )
                    return fn.__name__
            return static_name

        if _is_async_method(fn):
            if inspect.isasyncgenfunction(fn):
                # Async generator
                @wraps(fn)
                async def async_gen_wrapper(*args: Any, **kwargs: Any) -> Any:
                    entity_name = _resolve_name(*args, **kwargs)
                    is_root_boundary = not has_recording_parent_span()
                    span, ctx_token = _setup_span(
                        entity_name=entity_name,
                        span_kind=span_kind,
                        version=version,
                        processors=processors,
                        export_filter=export_filter,
                        links=links,
                        sample_rate=sample_rate,
                    )
                    _handle_span_input(span, args, kwargs)

                    cleanup_owned_by_generator = False
                    try:
                        result = fn(*args, **kwargs)
                        cleanup_owned_by_generator = True
                        async for item in _ahandle_generator(
                            span,
                            ctx_token,
                            result,
                            is_root_boundary=is_root_boundary,
                        ):
                            yield item
                    except Exception as e:
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        span.record_exception(e)
                        if not cleanup_owned_by_generator:
                            _cleanup_span(
                                span,
                                ctx_token,
                                is_root_boundary=is_root_boundary,
                            )
                        raise

                return async_gen_wrapper
            else:
                # Regular async function
                @wraps(fn)
                async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                    entity_name = _resolve_name(*args, **kwargs)
                    is_root_boundary = not has_recording_parent_span()
                    span, ctx_token = _setup_span(
                        entity_name=entity_name,
                        span_kind=span_kind,
                        version=version,
                        processors=processors,
                        export_filter=export_filter,
                        links=links,
                        sample_rate=sample_rate,
                    )
                    _handle_span_input(span, args, kwargs)

                    try:
                        result = await fn(*args, **kwargs)
                        _handle_span_output(span, result)
                        return result
                    except Exception as e:
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        span.record_exception(e)
                        raise
                    finally:
                        _cleanup_span(
                            span, ctx_token, is_root_boundary=is_root_boundary
                        )

                return async_wrapper
        else:
            # Sync function
            @wraps(fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                entity_name = _resolve_name(*args, **kwargs)
                is_root_boundary = not has_recording_parent_span()
                span, ctx_token = _setup_span(
                    entity_name=entity_name,
                    span_kind=span_kind,
                    version=version,
                    processors=processors,
                    export_filter=export_filter,
                    links=links,
                    sample_rate=sample_rate,
                )
                _handle_span_input(span, args, kwargs)

                try:
                    result = fn(*args, **kwargs)

                    # Handle generators
                    if inspect.isgeneratorfunction(fn):
                        return _handle_generator(
                            span,
                            ctx_token,
                            result,
                            is_root_boundary=is_root_boundary,
                        )
                    else:
                        _handle_span_output(span, result)
                        return result
                except Exception as e:
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    span.record_exception(e)
                    raise
                finally:
                    if not inspect.isgeneratorfunction(fn):
                        _cleanup_span(
                            span, ctx_token, is_root_boundary=is_root_boundary
                        )

            return sync_wrapper

    return decorator


def _create_entity_class(
    name: Optional[str],
    version: Optional[int],
    method_name: str,
    span_kind: str = "task",
    processors=None,
    export_filter: Optional[FilterParamDict] = None,
    links: LinksParam = None,
    sample_rate: Optional[float] = None,
):
    """Create class decorator"""

    def decorator(cls):
        entity_name = name or cls.__name__

        # Get the original method
        original_method = getattr(cls, method_name)

        # Create decorated method
        decorated_method = _create_entity_method_decorator(
            name=entity_name,
            version=version,
            span_kind=span_kind,
            processors=processors,
            export_filter=export_filter,
            links=links,
            sample_rate=sample_rate,
        )(original_method)

        # Replace the method
        setattr(cls, method_name, decorated_method)

        return cls

    return decorator
