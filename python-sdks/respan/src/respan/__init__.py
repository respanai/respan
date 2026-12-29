"""Load legacy tracing exports only when requested, including for respan.models users."""

import sys
from typing import TYPE_CHECKING

from .models import AsyncRespan, Respan

if TYPE_CHECKING:
    from ._tracing_exports import *

__all__ = [
    "AUTO_INSTRUMENTATION_REGISTRY",
    "AutoInstrumentationSpec",
    "AutoInstrumentationStatus",
    "Instrumentation",
    "OTELInstrumentor",
    "Respan",
    "AsyncRespan",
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


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(name)
    if sys.version_info >= (3, 14):
        raise ImportError(
            "Respan tracing requires Python 3.11–3.13. Use 'from respan import Respan' for inference."
        )
    from . import _tracing_exports

    value = getattr(_tracing_exports, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
