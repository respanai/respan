import asyncio
from dataclasses import dataclass, field
from datetime import date
import json
import threading

from opentelemetry.semconv_ai import SpanAttributes

from respan_sdk.utils import serialization as respan_sdk_serialization
from respan_tracing import RespanTelemetry, task, workflow
from respan_tracing.core.tracer import RespanTracer
from respan_tracing.decorators.base import (
    _handle_span_input,
    _handle_span_output,
    _serialize_entity_value,
    _should_send_prompts,
)
from respan_tracing.testing import InMemorySpanExporter


class RecordingSpan:
    def __init__(self):
        self.attributes = {}

    def set_attribute(self, key, value):
        self.attributes[key] = value


class ChromaLikeResult:
    def model_dump(self):
        return {
            "ids": ["doc-1", "doc-2"],
            "embeddings": ArrayLike(),
        }


class ArrayLike:
    def tolist(self):
        return [[0.1, 0.2], [0.3, 0.4]]


class FakeClient:
    def __init__(self, api_key="must-not-leak"):
        self.api_key = api_key
        self._headers = {"authorization": f"Bearer {api_key}"}


class Assistant:
    def __init__(self):
        self.client = FakeClient()
        self.model = "gpt-4o"


@dataclass
class OutputContainer:
    created_on: date
    client: FakeClient
    lock: threading.RLock = field(default_factory=threading.RLock)


def test_span_output_serializes_nested_sdk_and_array_values(monkeypatch):
    monkeypatch.delenv("TRACELOOP_TRACE_CONTENT", raising=False)
    span = RecordingSpan()

    _handle_span_output(
        span,
        {
            "count": 2,
            "peek": ChromaLikeResult(),
        },
    )

    assert json.loads(span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]) == {
        "count": 2,
        "peek": {
            "ids": ["doc-1", "doc-2"],
            "embeddings": [[0.1, 0.2], [0.3, 0.4]],
        },
    }


def test_trace_content_environment_disables_decorator_output(monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    span = RecordingSpan()

    assert _should_send_prompts() is False
    _handle_span_output(span, {"secret": "must not be recorded"})

    assert SpanAttributes.TRACELOOP_ENTITY_OUTPUT not in span.attributes


def test_span_input_bounds_runtime_clients_without_serializing_private_state(
    monkeypatch,
):
    class Client:
        def __init__(self):
            self.api_key = "must-not-leak"

    monkeypatch.delenv("TRACELOOP_TRACE_CONTENT", raising=False)
    span = RecordingSpan()

    _handle_span_input(span, (Client(), "invoice extraction"), {})

    assert json.loads(span.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT]) == {
        "args": ["<Client>", "invoice extraction"],
        "kwargs": {},
    }
    assert "must-not-leak" not in span.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT]


def test_span_output_bounds_runtime_clients_and_nested_wrappers(monkeypatch):
    monkeypatch.delenv("TRACELOOP_TRACE_CONTENT", raising=False)
    span = RecordingSpan()

    _handle_span_output(span, Assistant())
    assert json.loads(span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]) == "<Assistant>"
    assert "must-not-leak" not in span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]

    nested_span = RecordingSpan()

    class ModelWithClient:
        def model_dump(self):
            return {"status": "ready", "client": FakeClient()}

    _handle_span_output(
        nested_span,
        {
            "assistant": Assistant(),
            "clients": [FakeClient()],
            "dataclass": OutputContainer(
                created_on=date(2026, 8, 17),
                client=FakeClient(),
            ),
            "model": ModelWithClient(),
        },
    )

    payload = json.loads(nested_span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT])
    assert payload == {
        "assistant": "<Assistant>",
        "clients": ["<FakeClient>"],
        "dataclass": {
            "created_on": "2026-08-17",
            "client": "<FakeClient>",
            "lock": "<RLock>",
        },
        "model": {
            "status": "ready",
            "client": "<FakeClient>",
        },
    }
    assert (
        "must-not-leak"
        not in nested_span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]
    )


def test_span_input_and_output_share_bounded_serialization_parity(monkeypatch):
    monkeypatch.delenv("TRACELOOP_TRACE_CONTENT", raising=False)
    cyclic = {"k": "v"}
    cyclic["self"] = cyclic

    samples = [
        date(2026, 8, 17),
        ChromaLikeResult(),
        OutputContainer(created_on=date(2026, 8, 17), client=FakeClient()),
        Assistant(),
        cyclic,
    ]

    for sample in samples:
        in_span = RecordingSpan()
        out_span = RecordingSpan()
        _handle_span_input(in_span, (sample,), {})
        _handle_span_output(out_span, sample)

        in_value = json.loads(in_span.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT])[
            "args"
        ][0]
        out_value = json.loads(
            out_span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]
        )
        assert in_value == out_value


def test_task_and_workflow_decorators_bound_client_outputs_on_real_spans(monkeypatch):
    monkeypatch.delenv("TRACELOOP_TRACE_CONTENT", raising=False)
    RespanTracer.reset_instance()
    exporter = InMemorySpanExporter()
    telemetry = RespanTelemetry(
        app_name="decorator-serialization-tests",
        is_enabled=True,
        is_batching_enabled=False,
    )
    telemetry.add_processor(exporter=exporter, is_batching_enabled=False)

    try:
        @task(name="build_assistant")
        def build_assistant():
            return Assistant()

        @workflow(name="run_workflow")
        async def run_workflow():
            return build_assistant()

        result = asyncio.run(run_workflow())
        assert isinstance(result, Assistant)

        spans = exporter.get_finished_spans()
        assert len(spans) == 2
        for span in spans:
            output_attr = span.attributes.get(SpanAttributes.TRACELOOP_ENTITY_OUTPUT)
            assert json.loads(output_attr) == "<Assistant>"
            assert "must-not-leak" not in output_attr
    finally:
        exporter.clear()
        RespanTracer.reset_instance()


def test_fallback_serializer_bounds_objects_when_unpatched_respan_sdk(monkeypatch):
    monkeypatch.delenv("TRACELOOP_TRACE_CONTENT", raising=False)
    monkeypatch.setattr(
        respan_sdk_serialization, "_BOUNDED_SERIALIZATION", False, raising=False
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("unbounded serialize_value must not be called")

    monkeypatch.setattr(respan_sdk_serialization, "serialize_value", fail_if_called)

    assert _serialize_entity_value(Assistant()) == "<Assistant>"
    assert _serialize_entity_value(
        OutputContainer(created_on=date(2026, 8, 17), client=FakeClient())
    ) == {
        "created_on": "2026-08-17",
        "client": "<FakeClient>",
        "lock": "<RLock>",
    }

    span = RecordingSpan()
    _handle_span_output(span, Assistant())
    assert json.loads(span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]) == "<Assistant>"
