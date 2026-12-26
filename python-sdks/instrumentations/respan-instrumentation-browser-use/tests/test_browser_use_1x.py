"""browser-use 1.x: a real Agent on a local Chromium, driven by a scripted
Pydantic AI ``FunctionModel`` (the model browser-use resolves any Pydantic AI
``Model`` to). Collected only when browser-use 1.x is installed (conftest).
"""

from __future__ import annotations

import json
import logging
import sys
from contextlib import ExitStack
from typing import Any

import pytest
from browser_use import Agent, Browser
from opentelemetry.semconv_ai import SpanAttributes
from opentelemetry.trace import StatusCode
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from respan_instrumentation_browser_use import BrowserUseInstrumentor, _instrumentation
from respan_instrumentation_browser_use._constants import ATTR_SESSION_ID
from respan_instrumentation_pydantic_ai import PydanticAIInstrumentor
from respan_sdk.constants.span_attributes import (
    RESPAN_LOG_TYPE,
    RESPAN_METADATA,
    RESPAN_SESSION_ID,
    RESPAN_THREADS_ID,
)
from respan_tracing.testing import UNREACHABLE_BASE_URL, capture_exported_spans

from respan import Respan

from .conftest import chrome_path

needs_chrome = pytest.mark.skipif(
    chrome_path() is None, reason="needs a local Chrome/Chromium"
)

TASK = "Compute six times seven"
CELL = "print(6 * 7)"
ANSWER = "The answer is 42"
SECRET = "s3cr3t-value-7781-xyz"


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    # No anonymous telemetry or update check from the browser-use under test.
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "false")
    monkeypatch.setenv("BROWSER_USE_NO_UPDATE_CHECK", "1")


def scripted(*cells: str, answer: str = ANSWER) -> FunctionModel:
    """One python cell per model turn, then finish(answer)."""
    turns = [ToolCallPart("python", {"code": cell}) for cell in cells]
    turns.append(ToolCallPart("finish", {"result": answer, "success": True}))

    def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[turns.pop(0)])

    return FunctionModel(respond, model_name="scripted-1")


def make_agent(tmp_path, llm: Any, *, name: str = "run", **kwargs: Any) -> Agent:
    return Agent(
        TASK,
        llm=llm,
        browser=Browser(
            "chromium",
            headless=True,
            executable_path=kwargs.pop("executable_path", None) or chrome_path(),
            user_data_dir=str(tmp_path / f"profile-{name}"),
        ),
        workspace=tmp_path / f"workspace-{name}",
        judge=False,
        **kwargs,
    )


def by_name(spans: list[Any], name: str) -> list[Any]:
    return [span for span in spans if span.name == name]


def agent_span(spans: list[Any]) -> Any:
    (span,) = by_name(spans, "browser_use.agent")
    return span


def under(span: Any, ancestor: Any, spans: list[Any]) -> bool:
    parents = {s.context.span_id: s for s in spans}
    while span.parent is not None:
        if span.parent.span_id == ancestor.context.span_id:
            return True
        span = parents.get(span.parent.span_id)
        if span is None:
            return False
    return False


def spy_suppression(monkeypatch) -> list[bool]:
    """Record each time a run enters provider SDK span suppression."""
    entered: list[bool] = []
    real = _instrumentation.suppress_provider_llm_spans

    def suppress() -> Any:
        entered.append(True)
        return real()

    monkeypatch.setattr(_instrumentation, "suppress_provider_llm_spans", suppress)
    return entered


def output(span: Any) -> dict[str, Any]:
    return json.loads(span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT])


@needs_chrome
async def test_run_traces_agent_chat_and_python_cell_spans(
    tmp_path, exporter, instrumentor
):
    agent = make_agent(tmp_path, scripted(CELL))

    result = await agent.run(max_steps=5)

    assert result.final_result() == ANSWER
    spans = exporter.get_finished_spans()
    root = agent_span(spans)
    attrs = root.attributes
    assert attrs[RESPAN_LOG_TYPE] == "agent"
    assert attrs[SpanAttributes.LLM_REQUEST_MODEL] == "scripted-1"
    assert attrs[ATTR_SESSION_ID]
    assert json.loads(attrs[SpanAttributes.TRACELOOP_ENTITY_INPUT]) == {"task": TASK}
    out = output(root)
    assert out["status"] == "completed"
    assert out["is_done"] is True
    assert out["is_successful"] is True
    assert out["steps"] == 2
    assert out["usage"]["requests"] == 2
    assert out["final_result"] == ANSWER
    assert root.status.status_code != StatusCode.ERROR

    chats = [s for s in spans if s.attributes.get(RESPAN_LOG_TYPE) == "chat"]
    assert len(chats) == 2
    for chat in chats:
        assert under(chat, root, spans)
        assert chat.attributes[SpanAttributes.LLM_REQUEST_MODEL] == "scripted-1"
        assert any(key.startswith("gen_ai.prompt.") for key in chat.attributes)
    assert TASK in chats[0].attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT]

    tools = {
        s.attributes.get(SpanAttributes.TRACELOOP_ENTITY_NAME): s
        for s in spans
        if s.attributes.get(RESPAN_LOG_TYPE) == "tool"
    }
    cell = tools["python"]
    assert under(cell, root, spans)
    assert json.loads(cell.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT]) == {
        "name": "python",
        "arguments": {"code": CELL},
    }
    assert "42" in cell.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]
    assert under(tools["finish"], root, spans)


@needs_chrome
async def test_capture_content_off_keeps_structure_without_content(tmp_path, exporter):
    instrumentor = BrowserUseInstrumentor(capture_content=False)
    instrumentor.activate()
    try:
        await make_agent(tmp_path, scripted(CELL)).run(max_steps=5)
    finally:
        instrumentor.deactivate()

    spans = exporter.get_finished_spans()
    root = agent_span(spans)
    assert SpanAttributes.TRACELOOP_ENTITY_INPUT not in root.attributes
    out = output(root)
    assert out["status"] == "completed" and out["steps"] == 2
    assert "final_result" not in out
    chats = [s for s in spans if s.attributes.get(RESPAN_LOG_TYPE) == "chat"]
    assert len(chats) == 2
    tools = [s for s in spans if s.attributes.get(RESPAN_LOG_TYPE) == "tool"]
    assert tools
    for span in chats + tools:
        assert under(span, root, spans)
        dumped = json.dumps(dict(span.attributes))
        assert CELL not in dumped and ANSWER not in dumped and TASK not in dumped


@needs_chrome
async def test_follow_up_run_is_traced_grouped_and_released(
    tmp_path, exporter, instrumentor
):
    # A follow-up run skips Agent._build: the Pydantic AI agent the first run
    # built is instrumented when the run starts.
    turns = [
        ToolCallPart("finish", {"result": "first", "success": True}),
        ToolCallPart("finish", {"result": "second", "success": True}),
    ]

    def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[turns.pop(0)])

    agent = make_agent(tmp_path, FunctionModel(respond, model_name="scripted-1"))
    await agent.run(max_steps=5)
    pydantic_agent = agent._agent
    # Released after the run: the Pydantic AI agent is not kept instrumented.
    assert pydantic_agent.instrument is None
    assert id(pydantic_agent) not in PydanticAIInstrumentor._specific_agents
    agent.add_new_task("Again")
    await agent.run(max_steps=5)

    spans = exporter.get_finished_spans()
    roots = by_name(spans, "browser_use.agent")
    assert [output(root)["final_result"] for root in roots] == ["first", "second"]
    assert (
        roots[0].attributes[RESPAN_SESSION_ID] == roots[1].attributes[RESPAN_SESSION_ID]
    )
    chats = [s for s in spans if s.attributes.get(RESPAN_LOG_TYPE) == "chat"]
    assert [sum(under(chat, root, spans) for chat in chats) for root in roots] == [1, 1]
    # Pydantic AI's spans are grouped with the Agent's runs like this package's own.
    session = roots[0].attributes[RESPAN_SESSION_ID]
    for span in spans:
        assert span.attributes.get(RESPAN_SESSION_ID) == session, span.name
        assert span.attributes.get(RESPAN_THREADS_ID) == session, span.name


@needs_chrome
async def test_sensitive_data_is_masked_in_pydantic_ai_spans(
    tmp_path, exporter, instrumentor
):
    # The model echoes the secret in a cell and in its answer; Pydantic AI records
    # the raw tool-call arguments and messages.
    llm = scripted(f'token = "{SECRET}"', answer=f"Used {SECRET}")
    agent = make_agent(tmp_path, llm, sensitive_data={"api_token": SECRET})

    await agent.run(max_steps=5)

    spans = exporter.get_finished_spans()
    dumps = {span: json.dumps(dict(span.attributes)) for span in spans}
    for span, dumped in dumps.items():
        assert SECRET not in dumped, span.name
    children = [
        span
        for span in spans
        if span.attributes.get(RESPAN_LOG_TYPE) in ("chat", "tool")
    ]
    assert children
    assert any("<secret>api_token</secret>" in dumps[span] for span in children)


async def test_error_result_marks_agent_span_failed(
    tmp_path, exporter, instrumentor, monkeypatch
):
    # browser-use 1.x returns a browser that fails to start as status 'error'.
    missing = str(tmp_path / "no-such-chrome")
    agent = make_agent(tmp_path, scripted(CELL), executable_path=missing)
    suppressed = spy_suppression(monkeypatch)

    result = await agent.run(max_steps=5)

    assert result.status == "error"
    # With the [v1] extra, provider SDK spans are suppressed for the run.
    assert suppressed == [True]
    root = agent_span(exporter.get_finished_spans())
    assert root.status.status_code == StatusCode.ERROR
    assert root.status.description.startswith("agent run failed: ")
    assert "no-such-chrome" in root.status.description
    out = output(root)
    assert out["status"] == "error" and out["is_done"] is False
    assert out["errors"] == [result.error]


async def test_error_result_message_withheld_when_content_off(tmp_path, exporter):
    instrumentor = BrowserUseInstrumentor(capture_content=False)
    instrumentor.activate()
    try:
        missing = str(tmp_path / "no-such-chrome")
        await make_agent(tmp_path, scripted(CELL), executable_path=missing).run(
            max_steps=5
        )
    finally:
        instrumentor.deactivate()

    root = agent_span(exporter.get_finished_spans())
    assert root.status.status_code == StatusCode.ERROR
    assert root.status.description == "agent run failed"
    assert "errors" not in output(root)


async def test_missing_v1_extra_warns_once_and_keeps_agent_span(
    tmp_path, exporter, instrumentor, monkeypatch, caplog
):
    # Without the [v1] extra the Pydantic AI instrumentation cannot be imported.
    monkeypatch.setitem(sys.modules, "respan_instrumentation_pydantic_ai", None)
    monkeypatch.setattr(
        _instrumentation, "_PYDANTIC_AI_INSTRUMENTOR", _instrumentation._UNSET
    )
    suppressed = spy_suppression(monkeypatch)
    missing = str(tmp_path / "no-such-chrome")
    agents = [
        make_agent(tmp_path, scripted(CELL), name=name, executable_path=missing)
        for name in ("first", "second")
    ]

    with caplog.at_level(logging.WARNING, logger=_instrumentation.__name__):
        for agent in agents:
            await agent.run(max_steps=5)

    warnings = [r for r in caplog.records if "[v1]" in r.getMessage()]
    assert len(warnings) == 1
    assert (
        'pip install "respan-instrumentation-browser-use[v1]"'
        in warnings[0].getMessage()
    )
    # Agent._build ran; its Pydantic AI agent was left uninstrumented.
    assert all(
        agent._agent is not None and agent._agent.instrument is None for agent in agents
    )
    roots = by_name(exporter.get_finished_spans(), "browser_use.agent")
    assert [output(root)["status"] for root in roots] == ["error", "error"]
    # Provider SDK spans are all there is without the extra: never suppressed.
    assert suppressed == []
    # The failed import is cached, not retried per run.
    assert _instrumentation._PYDANTIC_AI_INSTRUMENTOR is None


async def test_exceptions_propagate_with_error_status(tmp_path, exporter, instrumentor):
    agent = make_agent(tmp_path, scripted(CELL))

    with pytest.raises(ValueError, match="max_steps"):
        await agent.run(max_steps=0)

    root = agent_span(exporter.get_finished_spans())
    assert root.status.status_code == StatusCode.ERROR
    assert root.status.description.startswith("ValueError")


def test_deactivate_restores_originals_and_1x_patches_only_run_and_build(exporter):
    run, build, close = (Agent.__dict__[name] for name in ("run", "_build", "close"))
    instrumentor = BrowserUseInstrumentor(record_session=True)
    instrumentor.activate()
    try:
        assert Agent.__dict__["run"] is not run
        assert Agent.__dict__["_build"] is not build
        # No session replay on 1.x: close stays browser-use's own.
        assert Agent.__dict__["close"] is close
    finally:
        instrumentor.deactivate()
    assert Agent.__dict__["run"] is run
    assert Agent.__dict__["_build"] is build


@needs_chrome
async def test_respan_pipeline_exports_nested_spans_with_caller_metadata(tmp_path):
    with ExitStack() as stack:
        client, spans = stack.enter_context(
            capture_exported_spans(
                lambda on_export: Respan(
                    api_key="test-key",
                    base_url=UNREACHABLE_BASE_URL,
                    instrumentations=[BrowserUseInstrumentor()],
                    span_postprocess_callback=on_export,
                )
            )
        )
        with client.propagate_attributes(metadata={"agent_id": "a1"}):
            await make_agent(tmp_path, scripted(CELL)).run(max_steps=5)

    root = agent_span(spans)
    kinds = [s.attributes.get(RESPAN_LOG_TYPE) for s in spans]
    assert kinds.count("chat") == 2
    assert "tool" in kinds
    for span in spans:
        assert span.attributes.get(f"{RESPAN_METADATA}.agent_id") == "a1", span.name
        if span is not root:
            assert under(span, root, spans), span.name
