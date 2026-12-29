"""Respan — unified entry point for tracing and instrumentation plugins."""

# Re-export decorators and client from respan-tracing
from respan_tracing import (
    RespanClient,
    agent,
    get_client,
    respan_span_attributes,
    task,
    tool,
    workflow,
)
from respan_tracing.exporters import propagate_attributes

from ._auto_instrumentation_registry import (
    AUTO_INSTRUMENTATION_REGISTRY,
    AutoInstrumentationSpec,
    AutoInstrumentationStatus,
    list_auto_instrumentation_specs,
)
from ._core import Respan as RespanTracing
from ._otel_instrumentor import OTELInstrumentor
from ._types import Instrumentation

__all__ = [
    "AUTO_INSTRUMENTATION_REGISTRY",
    "AutoInstrumentationSpec",
    "AutoInstrumentationStatus",
    "Instrumentation",
    "OTELInstrumentor",
    "RespanTracing",
    "RespanClient",
    "agent",
    "get_client",
    "list_auto_instrumentation_specs",
    "propagate_attributes",
    "respan_span_attributes",
    "task",
    "tool",
    "workflow",
]
