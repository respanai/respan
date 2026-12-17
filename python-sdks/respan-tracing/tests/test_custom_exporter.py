from unittest.mock import patch

import pytest
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from respan_tracing import RespanTelemetry
from tests.conftest import reset_global_tracing_state


@pytest.fixture(autouse=True)
def _reset_tracer():
    reset_global_tracing_state()
    yield
    reset_global_tracing_state()


class MockExporter(SpanExporter):
    """Mock exporter for testing"""

    def __init__(self):
        self.exported_spans = []

    def export(self, spans):
        self.exported_spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=30000):
        return True


def test_custom_exporter_used():
    """Test that custom exporter is used when added via add_processor"""
    mock_exporter = MockExporter()

    telemetry = RespanTelemetry(
        app_name="test-app",
        is_enabled=True,
    )
    telemetry.add_processor(exporter=mock_exporter, is_batching_enabled=False)

    # Create a processable span
    tracer = telemetry.tracer.get_tracer()
    with tracer.start_as_current_span("test_span") as span:
        span.set_attribute("respan.entity.log_type", "task")
        span.set_attribute("test", "value")

    # Flush to ensure export
    telemetry.flush()

    # Verify custom exporter was called
    assert len(mock_exporter.exported_spans) > 0
    assert any(s.name == "test_span" for s in mock_exporter.exported_spans)


def test_default_exporter_when_no_custom():
    """Test that default HTTP exporter is used when api_key is provided"""
    with patch("respan_tracing.exporters.RespanSpanExporter") as mock_exporter_class:
        RespanTelemetry(
            app_name="test-app",
            api_key="test-key",
            base_url="https://test.api",
            is_enabled=True,
        )

        # Verify default exporter was created
        mock_exporter_class.assert_called_once()


def test_custom_exporter_ignores_api_settings():
    """Test that no default exporter is created when api_key is omitted"""
    mock_exporter = MockExporter()

    with patch("respan_tracing.exporters.RespanSpanExporter") as mock_exporter_class:
        telemetry = RespanTelemetry(
            app_name="test-app",
            is_enabled=True,
        )
        telemetry.add_processor(exporter=mock_exporter, is_batching_enabled=False)
        mock_exporter_class.assert_not_called()

    # Should still work with custom exporter
    tracer = telemetry.tracer.get_tracer()
    with tracer.start_as_current_span("test_span") as span:
        span.set_attribute("respan.entity.log_type", "task")

    telemetry.flush()
    assert len(mock_exporter.exported_spans) > 0

