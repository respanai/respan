"""Grouping and secret masking for spans other instrumentations start inside a
browser-use 1.x run.

On 1.x the model-request and tool spans come from Pydantic AI, not from this
package, so they miss what ``agent_span`` gives this package's own spans: the
Agent's session as thread / session / trace group, and ``sensitive_data``
values masked. While a run is active two span processors are registered on the
tracer provider; they act only on spans started in the run's context:

* the start processor runs after every other one (like ``apply_grouping`` after
  ``start_span``), so a caller's propagated grouping still wins;
* the end processor runs before every other one, so the masked attributes are
  what later processors and exporters see.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor
from respan_tracing.utils.agent_instrumentation import (
    AgentScope,
    safely,
    secret_replacements,
)

Replacements = tuple[tuple[str, str], ...]

# The running 1.x Agent's sensitive_data replacements; None outside a run.
_RUN: ContextVar[Replacements | None] = ContextVar(
    "respan_browser_use_v1_run", default=None
)


def _mask_value(value: Any, replacements: Replacements) -> Any:
    if isinstance(value, str):
        for secret, placeholder in replacements:
            value = value.replace(secret, placeholder)
        return value
    if isinstance(value, (tuple, list)):
        return tuple(_mask_value(item, replacements) for item in value)
    return value


def _mask_attributes(span: Any, replacements: Replacements) -> None:
    attributes = getattr(span, "_attributes", None)
    if not attributes:
        return
    # Ended spans are read-only through the API; processors that rewrite them
    # (PydanticAISpanProcessor too) replace the attribute mapping.
    span._attributes = {
        key: _mask_value(value, replacements) for key, value in attributes.items()
    }


def _span_key(span: Any) -> tuple[int, int]:
    context = span.get_span_context()
    return context.trace_id, context.span_id


class _StartProcessor(SpanProcessor):
    def __init__(self, scope: AgentScope, pending: dict[tuple[int, int], Replacements]):
        self._scope = scope
        self._pending = pending

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        replacements = _RUN.get()
        if replacements is None:
            return
        safely(partial(self._scope.apply_grouping, span))
        if replacements:
            self._pending[_span_key(span)] = replacements


class _EndProcessor(SpanProcessor):
    def __init__(self, pending: dict[tuple[int, int], Replacements]):
        self._pending = pending

    def on_end(self, span: Any) -> None:
        replacements = self._pending.pop(_span_key(span), None)
        if replacements:
            safely(partial(_mask_attributes, span, replacements))


class RunScope:
    """Registers the processors for the duration of each run (refcounted)."""

    def __init__(self, scope: AgentScope) -> None:
        self._pending: dict[tuple[int, int], Replacements] = {}
        self._start = _StartProcessor(scope, self._pending)
        self._end = _EndProcessor(self._pending)
        self._lock = threading.Lock()
        self._providers: dict[int, list[Any]] = {}  # id -> [provider, active runs]

    @contextmanager
    def run(self, sensitive_data: Any) -> Iterator[None]:
        provider = trace.get_tracer_provider()
        self._acquire(provider)
        token = _RUN.set(secret_replacements(sensitive_data))
        try:
            yield
        finally:
            _RUN.reset(token)
            self._release(provider)

    @staticmethod
    def _multi(provider: Any) -> Any:
        multi = getattr(provider, "_active_span_processor", None)
        if getattr(multi, "_span_processors", None) is None:
            return None  # not an SDK provider: nothing is recorded anyway
        return multi

    def _acquire(self, provider: Any) -> None:
        with self._lock:
            entry = self._providers.get(id(provider))
            if entry is not None:
                entry[1] += 1
                return
            self._providers[id(provider)] = [provider, 1]
            if (multi := self._multi(provider)) is not None:
                multi._span_processors = (
                    self._end,
                    *multi._span_processors,
                    self._start,
                )

    def _release(self, provider: Any) -> None:
        with self._lock:
            entry = self._providers.get(id(provider))
            if entry is None:
                return
            entry[1] -= 1
            if entry[1]:
                return
            del self._providers[id(provider)]
            if (multi := self._multi(provider)) is not None:
                multi._span_processors = tuple(
                    p
                    for p in multi._span_processors
                    if p is not self._end and p is not self._start
                )
            if not self._providers:
                self._pending.clear()  # spans that never ended
