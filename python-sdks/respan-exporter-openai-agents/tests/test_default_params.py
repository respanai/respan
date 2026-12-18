"""Tests for the ``default_params`` merge on ``RespanSpanExporter.export``.

The exporter accepts a generic ``default_params`` mapping that is merged into
every exported span payload. Span-provided keys must win so real converted
data is never clobbered; the defaults only fill fields a span did not set.
"""

from unittest.mock import MagicMock

from respan_exporter_openai_agents import RespanSpanExporter


def _exporter_with_spans(spans, default_params):
    """Build an exporter whose conversion yields ``spans`` and capture the POST."""
    exporter = RespanSpanExporter(api_key="test-key", default_params=default_params)
    # Bypass real Trace/Span conversion — return the prepared dicts in order.
    iterator = iter(spans)
    exporter._respan_export = lambda item: next(iterator)  # type: ignore[method-assign]
    # Capture the HTTP call instead of hitting the network.
    mock_client = MagicMock()
    mock_client.post.return_value = MagicMock(status_code=200)
    exporter._client = mock_client
    # ``items`` length only needs to match ``spans`` — contents are ignored.
    exporter.export(items=[object() for _ in spans])
    return mock_client.post.call_args.kwargs["json"]["data"]


def test_default_params_fill_missing_keys():
    data = _exporter_with_spans(
        spans=[{"span_unique_id": "a"}],
        default_params={"is_event_dispatch_enabled": False},
    )
    assert data[0]["is_event_dispatch_enabled"] is False
    assert data[0]["span_unique_id"] == "a"


def test_span_keys_win_over_defaults():
    data = _exporter_with_spans(
        spans=[{"span_unique_id": "a", "environment": "prod"}],
        default_params={"environment": "default"},
    )
    assert data[0]["environment"] == "prod"


def test_defaults_applied_to_every_span():
    data = _exporter_with_spans(
        spans=[{"span_unique_id": "a"}, {"span_unique_id": "b"}],
        default_params={"is_event_dispatch_enabled": False},
    )
    assert all(row["is_event_dispatch_enabled"] is False for row in data)


def test_no_default_params_leaves_payload_untouched():
    data = _exporter_with_spans(
        spans=[{"span_unique_id": "a"}],
        default_params=None,
    )
    assert data[0] == {"span_unique_id": "a"}


def test_serialize_bounds_arbitrary_objects_cycles_and_depth():
    import json
    from pydantic import BaseModel, ConfigDict
    from respan_exporter_openai_agents.respan_openai_agents_exporter import _serialize

    class FakeClient:
        def __init__(self):
            self.api_key = "sk-secret-123"
            self._headers = {"Authorization": "Bearer secret"}

    class BrokenModel(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)
        label: str
        client: FakeClient

        def model_dump(self, *args, **kwargs):
            raise RuntimeError("MockValSer")

    client = FakeClient()
    assert _serialize(client) == "<FakeClient>"

    broken = BrokenModel(label="ok", client=client)
    broken_serialized = _serialize(broken)
    assert broken_serialized == {"label": "ok", "client": "<FakeClient>"}
    assert "sk-secret-123" not in json.dumps(broken_serialized)
    assert "Bearer secret" not in json.dumps(broken_serialized)

    cyclic = {"name": "root"}
    cyclic["self"] = cyclic
    assert _serialize(cyclic) == {"name": "root", "self": "<Circular dict>"}

    deep = "leaf"
    for _ in range(40):
        deep = {"child": deep}
    assert "<dict>" in json.dumps(_serialize(deep))


def test_exporter_and_processor_never_fall_back_to_openai_env_vars(monkeypatch):
    from respan_exporter_openai_agents import RespanTraceProcessor

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret-should-not-leak")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-openai-should-not-leak")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-openai-should-not-leak")
    monkeypatch.delenv("RESPAN_API_KEY", raising=False)

    exporter = RespanSpanExporter()
    assert exporter.api_key is None
    assert exporter.organization is None
    assert exporter.project is None

    mock_client = MagicMock()
    exporter._client = mock_client
    exporter._respan_export = lambda item: {"span_unique_id": "a"}  # type: ignore[method-assign]
    exporter.export(items=[object()])
    mock_client.post.assert_not_called()

    processor = RespanTraceProcessor()
    try:
        assert processor._respan_exporter.api_key is None
        assert processor._respan_exporter.organization is None
        assert processor._respan_exporter.project is None
    finally:
        processor.shutdown()

    monkeypatch.setenv("RESPAN_API_KEY", "respan-env-key")
    assert exporter.api_key == "respan-env-key"
    assert processor._respan_exporter.api_key == "respan-env-key"

    explicit = RespanSpanExporter(
        api_key="explicit-respan-key",
        organization="respan-org",
        project="respan-proj",
    )
    assert explicit.api_key == "explicit-respan-key"
    assert explicit.organization == "respan-org"
    assert explicit.project == "respan-proj"


def test_exporter_retries_on_http_request_error():
    from respan_exporter_openai_agents.respan_openai_agents_exporter import (
        _REQUEST_ERRORS,
    )

    assert _REQUEST_ERRORS

    exporter = RespanSpanExporter(
        api_key="test-key",
        max_retries=2,
        base_delay=0.0,
        max_delay=0.0,
    )
    exporter._respan_export = lambda item: {"span_unique_id": "a"}  # type: ignore[method-assign]
    mock_client = MagicMock()
    mock_client.post.side_effect = [
        _REQUEST_ERRORS[0]("transient network error"),
        MagicMock(status_code=200),
    ]
    exporter._client = mock_client

    exporter.export(items=[object()])
    assert mock_client.post.call_count == 2
