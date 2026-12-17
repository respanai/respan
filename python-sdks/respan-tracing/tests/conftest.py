import pytest
from opentelemetry import trace
from opentelemetry.instrumentation.threading import ThreadingInstrumentor

import respan_tracing.main as respan_tracing_main
from respan_tracing.core.tracer import RespanTracer

try:
    from opentelemetry.instrumentation.openai import OpenAIInstrumentor
    from opentelemetry.instrumentation.openai.shared import chat_wrappers as _openai_cw

    _ORIGINAL_CHAT_HANDLE_REQUEST = _openai_cw._handle_request
except ImportError:
    OpenAIInstrumentor = None
    _openai_cw = None
    _ORIGINAL_CHAT_HANDLE_REQUEST = None


def reset_global_tracing_state() -> None:
    RespanTracer.reset_instance()
    respan_tracing_main._global_client = None

    threading_inst = ThreadingInstrumentor()
    if threading_inst.is_instrumented_by_opentelemetry:
        threading_inst.uninstrument()

    if OpenAIInstrumentor is not None:
        openai_inst = OpenAIInstrumentor()
        if openai_inst.is_instrumented_by_opentelemetry:
            openai_inst.uninstrument()
    if _openai_cw is not None and _ORIGINAL_CHAT_HANDLE_REQUEST is not None:
        _openai_cw._handle_request = _ORIGINAL_CHAT_HANDLE_REQUEST

    trace._TRACER_PROVIDER = None
    trace._TRACER_PROVIDER_SET_ONCE._done = False


@pytest.fixture(scope="module", autouse=True)
def _isolate_tracing_module():
    reset_global_tracing_state()
    yield
    reset_global_tracing_state()
