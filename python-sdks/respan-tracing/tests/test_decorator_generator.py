import pytest

from respan_tracing import RespanTelemetry, task
from respan_tracing.core.tracer import RespanTracer
from respan_tracing.testing import InMemorySpanExporter


def test_task_preserves_generator_send_and_return_value():
    """Wrapping a generator should preserve its values and finish its span."""
    RespanTracer.reset_instance()
    exporter = InMemorySpanExporter()
    telemetry = RespanTelemetry(
        app_name="generator-decorator-test",
        is_enabled=True,
        is_batching_enabled=False,
    )
    telemetry.add_processor(exporter=exporter, is_batching_enabled=False)

    @task(name="invoice_batch")
    def invoice_batch():
        invoice_id = yield "waiting for invoice"
        yield {"invoice_id": invoice_id}
        return 1

    try:
        stream = invoice_batch()
        assert next(stream) == "waiting for invoice"
        result = stream.send("00042")
        with pytest.raises(StopIteration) as completed:
            next(stream)
        assert result == {"invoice_id": "00042"}
        assert completed.value.value == 1
        telemetry.flush()
        assert [span.name for span in exporter.get_finished_spans()] == [
            "invoice_batch.task"
        ]
    finally:
        RespanTracer.reset_instance()
