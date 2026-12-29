"""Native browser-use spans for both browser-use lines.

browser-use 0.x (``Agent.step`` exists): agent run -> step -> LLM call / browser
action. browser-use ships its own ``observe`` decorators, but they only emit when
the Laminar SDK is installed. This instrumentation wraps the same seams directly:

* ``Agent.run``            -> ``agent`` span (task in, final result out)
* ``Agent.step``           -> ``task`` span per step (page URL, reasoning, screenshot)
* ``Tools.act``            -> ``tool`` span per browser action (click, navigate, ...)
* ``<llm class>.ainvoke``  -> ``chat`` span for every model call, any provider

With ``record_session=True`` the run is also recorded with rrweb over browser-use's
own CDP connection (see ``_recording``) and every span links to the replay at
the moment it started.

LLM classes are patched just before ``TokenCost.register_llm`` captures the bound
``ainvoke``: every model browser-use uses (main, extraction, judge, fallback,
compaction) passes through it, and patching later would miss the captured method.

browser-use 1.x is a Pydantic AI agent that writes Python cells; there are no
steps or browser actions to wrap:

* ``Agent.run``    -> ``agent`` span (task in, status / usage / final result out)
* ``Agent._build`` -> the Pydantic AI agent it builds is instrumented for the run
  with ``respan-instrumentation-pydantic-ai``: its ``chat`` spans (model calls) and
  ``tool`` spans (``python`` cells, ``finish``, custom tools) nest under the run.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import threading
import uuid
import weakref
from contextlib import nullcontext
from contextvars import ContextVar
from functools import partial, wraps
from typing import Any

from opentelemetry import trace
from opentelemetry.semconv_ai import (
    SpanAttributes,
)
from opentelemetry.trace import Status, StatusCode
from respan_sdk.constants.llm_logging import (
    LOG_TYPE_AGENT,
    LOG_TYPE_CHAT,
    LOG_TYPE_TASK,
    LOG_TYPE_TOOL,
)
from respan_tracing import is_content_tracing_enabled
from respan_tracing.core.tracer import RespanTracer
from respan_tracing.utils.agent_instrumentation import (
    PATCH_MARKER,
    AgentScope,
    MethodPatcher,
    agent_span,
    compact_image_data_url,
    safely,
    set_error,
    suppress_provider_llm_spans,
)
from respan_tracing.utils.session_recording import is_session_recording_requested

from respan_instrumentation_browser_use._constants import (
    AGENT_MODULE,
    AGENT_NAME_DETAIL,
    ANTHROPIC_USAGE_MODULES,
    ATTR_ACTION_NAME,
    ATTR_AGENT_ID,
    ATTR_PAGE_TITLE,
    ATTR_PAGE_URL,
    ATTR_SESSION_ID,
    ATTR_STEP_NUMBER,
    INSTRUMENTATION_NAME,
    RERUN_NAME_DETAIL,
    SESSION_MANAGER_MODULE,
    SPAN_ACTION,
    SPAN_AGENT,
    SPAN_LLM,
    SPAN_RERUN,
    SPAN_STEP,
    TOKENS_MODULE,
    TOOLS_MODULE,
    TRACER_NAME,
)
from respan_instrumentation_browser_use._recording import CURRENT as _RECORDING
from respan_instrumentation_browser_use._recording import (
    RunRecording,
    on_target_attached,
)
from respan_instrumentation_browser_use._run_scope import RunScope
from respan_instrumentation_browser_use._serialization import (
    content_text,
    json_string,
    jsonable,
    message_dicts,
)

logger = logging.getLogger(__name__)
_LOCK = threading.RLock()
_RUNTIME: _Runtime | None = None
# Fallback / wrapper models call an inner model's ainvoke; only the outer call is a span.
_IN_LLM: ContextVar[bool] = ContextVar("respan_browser_use_in_llm", default=False)
# The running Agent's session id (default thread / session / trace group of every
# span, so follow-up runs of the same Agent group together) and its sensitive_data.
# browser-use masks secrets only in what it sends the model; its action results and
# errors (e.g. "Navigation to https://...?token=<real value> blocked") carry them.
_SCOPE = AgentScope("respan_browser_use")
# browser-use 1.x Agents have no session id: one per Agent groups its follow-up
# runs (add_new_task) the way 0.x's agent.session_id does.
_V1_SESSIONS: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()
# Pydantic AI instrumentors activated for the current browser-use 1.x run, so the
# Agent._build patch can add the one for the agent it builds (None outside a run).
_RUN_INSTRUMENTORS: ContextVar[list[Any] | None] = ContextVar(
    "respan_browser_use_run_instrumentors", default=None
)
# Grouping and sensitive_data masking for the Pydantic AI (and any other) spans
# started inside a 1.x run.
_RUN_SCOPE = RunScope(_SCOPE)
_UNSET = object()
# The [v1] extra's PydanticAIInstrumentor class, None when missing; resolved once.
_PYDANTIC_AI_INSTRUMENTOR: Any = _UNSET


def _pydantic_ai_instrumentor() -> Any:
    """The Pydantic AI instrumentor class, or None without the ``[v1]`` extra.

    Imported lazily and once: browser-use 0.13 users never install the Pydantic
    AI support (full pydantic-ai cannot be installed next to browser-use 0.13's
    pins), and a missing extra is reported once per process.
    """
    global _PYDANTIC_AI_INSTRUMENTOR
    if _PYDANTIC_AI_INSTRUMENTOR is _UNSET:
        with _LOCK:
            if _PYDANTIC_AI_INSTRUMENTOR is _UNSET:
                try:
                    from respan_instrumentation_pydantic_ai import (
                        PydanticAIInstrumentor,
                    )
                except ImportError:
                    PydanticAIInstrumentor = None
                    logger.warning(
                        "browser-use 1.x runs are traced without model-call and Python "
                        'cell spans: pip install "respan-instrumentation-browser-use[v1]" '
                        "to add them"
                    )
                _PYDANTIC_AI_INSTRUMENTOR = PydanticAIInstrumentor
    return _PYDANTIC_AI_INSTRUMENTOR


def _content_allowed(runtime: _Runtime) -> bool:
    return runtime.capture_content and is_content_tracing_enabled()


def _non_negative_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _agent_scope(agent: Any) -> Any:
    return _SCOPE.run(agent.session_id, getattr(agent, "sensitive_data", None))


def _v1_session_id(agent: Any) -> str:
    with _LOCK:
        session = _V1_SESSIONS.get(agent)
        if session is None:
            session = _V1_SESSIONS[agent] = uuid.uuid4().hex
        return session


def _v1_agent_scope(agent: Any) -> Any:
    return _SCOPE.run(_v1_session_id(agent), getattr(agent, "sensitive_data", None))


def _v1_model_name(agent: Any) -> str | None:
    # Agent._build sets _model_name; before the first run only the llm argument is known.
    if model := getattr(agent, "_model_name", None):
        return str(model)
    llm = getattr(agent, "llm", None)
    if isinstance(llm, str):
        return llm
    model = getattr(llm, "model_name", None) or getattr(llm, "model", None)
    return str(model) if model else None


async def _recording_call(method: str) -> None:
    """Run a recorder hook of the current run; telemetry never fails the agent."""
    recording = _RECORDING.get()
    if recording is None:
        return
    try:
        await getattr(recording, method)()
    except Exception:
        logger.debug("session recording %s failed open", method, exc_info=True)


def _link_to_replay(span: Any, kind: str, label: Any) -> None:
    """Link a span of a recorded run to the replay at the moment it starts."""
    recording = _RECORDING.get()
    if recording is not None:
        safely(lambda: recording.links.stamp(span, kind=kind, label=str(label)))


async def _reserve_recording(recording: RunRecording, span: Any) -> None:
    try:
        await recording.reserve(span)
    except Exception:
        logger.debug("session recording reserve failed open", exc_info=True)


async def _finish_recording(recording: RunRecording, span: Any) -> None:
    try:
        await recording.finish(span)
    except Exception:
        logger.debug("session recording finish failed open", exc_info=True)


class _Runtime:
    def __init__(
        self, *, capture_content: bool, capture_screenshots: bool, record_session: bool
    ) -> None:
        self.capture_content = capture_content
        self.capture_screenshots = capture_screenshots
        self.record_session = record_session
        self.active = True
        self.count = 1
        self.patcher = MethodPatcher()
        # Pydantic AI instrumentors of in-flight browser-use 1.x runs.
        self.pydantic_instrumentors: set[Any] = set()

    @property
    def tracer(self) -> trace.Tracer:
        # Resolved per call so a provider installed after activation is honoured.
        return trace.get_tracer(TRACER_NAME)

    def span(self, name: str, log_type: str, *, detail: str | None = None) -> Any:
        return agent_span(
            self.tracer,
            name,
            log_type,
            scope=_SCOPE,
            content_allowed=partial(_content_allowed, self),
            detail=detail,
        )

    # -- agent ---------------------------------------------------------------

    def wrap_run(self, original: Any) -> Any:
        runtime = self

        @wraps(original)
        async def run(agent: Any, *args: Any, **kwargs: Any) -> Any:
            if not runtime.active:
                return await original(agent, *args, **kwargs)
            with (
                _agent_scope(agent),
                runtime.span(
                    SPAN_AGENT, LOG_TYPE_AGENT, detail=AGENT_NAME_DETAIL
                ) as span,
            ):
                # Follow-up runs (add_new_task) append to the same history.
                before = len(agent.history.history)
                safely(lambda: runtime._agent_start(span, agent))
                # Content off records nothing: a replay is all page content.
                recording = (
                    RunRecording(agent)
                    if runtime.record_session and _content_allowed(runtime)
                    else None
                )
                if recording is not None:
                    await _reserve_recording(recording, span)
                token = _RECORDING.set(recording)
                try:
                    history = await original(agent, *args, **kwargs)
                finally:
                    _RECORDING.reset(token)
                    if recording is not None:
                        # Upload before the span ends so it can carry the link.
                        await _finish_recording(recording, span)
                safely(lambda: runtime._agent_end(span, history, before))
                return history

        return run

    def wrap_rerun(self, original: Any) -> Any:
        runtime = self

        @wraps(original)
        async def rerun_history(
            agent: Any, history: Any, *args: Any, **kwargs: Any
        ) -> Any:
            if not runtime.active:
                return await original(agent, history, *args, **kwargs)
            # A replay executes the recorded actions directly; without its own
            # root span each action would export as a separate one-span trace.
            with (
                _agent_scope(agent),
                runtime.span(
                    SPAN_RERUN, LOG_TYPE_AGENT, detail=RERUN_NAME_DETAIL
                ) as span,
            ):
                safely(lambda: runtime._rerun_start(span, agent, history))
                results = await original(agent, history, *args, **kwargs)
                safely(lambda: runtime._rerun_end(span, results))
                return results

        return rerun_history

    def _rerun_start(self, span: Any, agent: Any, history: Any) -> None:
        span.set_attribute(ATTR_AGENT_ID, str(agent.id))
        span.set_attribute(ATTR_SESSION_ID, str(agent.session_id))
        replayed = {"steps": len(getattr(history, "history", ()) or ())}
        if _content_allowed(self):
            replayed["task"] = agent.task
        span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_INPUT, json_string(replayed))

    def _rerun_end(self, span: Any, results: Any) -> None:
        results = list(results or ())
        errors = [r.error for r in results if getattr(r, "error", None)]
        output: dict[str, Any] = {
            "actions": len(results),
            "failed_actions": len(errors),
        }
        if _content_allowed(self) and errors:
            output["errors"] = errors
        span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_OUTPUT, json_string(output))

    def _agent_start(self, span: Any, agent: Any) -> None:
        span.set_attribute(ATTR_AGENT_ID, str(agent.id))
        span.set_attribute(ATTR_SESSION_ID, str(agent.session_id))
        llm = getattr(agent, "llm", None)
        if model := getattr(llm, "model", None):
            span.set_attribute(SpanAttributes.LLM_REQUEST_MODEL, str(model))
        if _content_allowed(self):
            span.set_attribute(
                SpanAttributes.TRACELOOP_ENTITY_INPUT, json_string({"task": agent.task})
            )

    def _agent_end(self, span: Any, history: Any, before: int) -> None:
        is_successful = history.is_successful()
        items = history.history[before:]
        output: dict[str, Any] = {
            "is_done": history.is_done(),
            "is_successful": is_successful,
            "steps": len(items),
            "duration_seconds": sum(
                item.metadata.duration_seconds for item in items if item.metadata
            ),
        }
        # browser-use's built-in judge (use_judge=True by default) grades the run.
        if (validated := history.is_validated()) is not None:
            output["judge_verdict"] = validated
        if _content_allowed(self):
            output["final_result"] = history.final_result()
            if judgement := history.judgement():
                output["judgement"] = judgement
            errors = [e for e in history.errors() if e]
            if errors:
                output["errors"] = errors
        if (usage := getattr(history, "usage", None)) is not None:
            output["usage"] = jsonable(usage)
        span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_OUTPUT, json_string(output))
        if is_successful is False:
            span.set_status(Status(StatusCode.ERROR, "agent reported failure"))

    # -- browser-use 1.x -----------------------------------------------------

    def wrap_run_v1(self, original: Any) -> Any:
        runtime = self

        @wraps(original)
        async def run(agent: Any, *args: Any, **kwargs: Any) -> Any:
            if not runtime.active:
                return await original(agent, *args, **kwargs)
            owned: list[Any] = []
            with (
                _v1_agent_scope(agent),
                _RUN_SCOPE.run(getattr(agent, "sensitive_data", None)),
                runtime.span(
                    SPAN_AGENT, LOG_TYPE_AGENT, detail=AGENT_NAME_DETAIL
                ) as span,
            ):
                safely(lambda: runtime._v1_agent_start(span, agent))
                # A follow-up run reuses the Pydantic AI agent the first run built;
                # a first run builds it inside run() (see wrap_build_v1).
                runtime.instrument_pydantic_agent(getattr(agent, "_agent", None), owned)
                token = _RUN_INSTRUMENTORS.set(owned)
                try:
                    # Pydantic AI's chat spans carry each model call; the provider
                    # SDK's own instrumentation would log it a second time. Without
                    # the [v1] extra the provider SDK spans are all there is.
                    with (
                        suppress_provider_llm_spans()
                        if _pydantic_ai_instrumentor() is not None
                        else nullcontext()
                    ):
                        result = await original(agent, *args, **kwargs)
                finally:
                    _RUN_INSTRUMENTORS.reset(token)
                    runtime.release_pydantic_instrumentors(owned)
                safely(lambda: runtime._v1_agent_end(span, agent, result))
                return result

        return run

    def wrap_build_v1(self, original: Any) -> Any:
        runtime = self

        @wraps(original)
        def _build(agent: Any, *args: Any, **kwargs: Any) -> Any:
            result = original(agent, *args, **kwargs)
            owned = _RUN_INSTRUMENTORS.get()
            if runtime.active and owned is not None:
                runtime.instrument_pydantic_agent(getattr(agent, "_agent", None), owned)
            return result

        return _build

    def instrument_pydantic_agent(self, pydantic_agent: Any, owned: list[Any]) -> None:
        """Trace one run of a browser-use 1.x Agent's Pydantic AI agent.

        Activated per run and released when it ends: an instrumented Pydantic AI
        agent stays referenced until its instrumentor is deactivated, and a
        process creating an Agent per request would otherwise keep every one.
        """
        if pydantic_agent is not None and not any(
            instrumentor._agent is pydantic_agent for instrumentor in owned
        ):
            safely(partial(self._instrument_pydantic_agent, pydantic_agent, owned))

    def _instrument_pydantic_agent(self, pydantic_agent: Any, owned: list[Any]) -> None:
        instrumentor_cls = _pydantic_ai_instrumentor()
        if instrumentor_cls is None:
            return
        content = _content_allowed(self)
        instrumentor = instrumentor_cls(
            agent=pydantic_agent,
            include_content=content,
            # Screenshots reach the model as binary parts of the python tool result.
            include_binary_content=content and self.capture_screenshots,
        )
        instrumentor.activate()
        owned.append(instrumentor)
        self.pydantic_instrumentors.add(instrumentor)

    def release_pydantic_instrumentors(
        self, instrumentors: list[Any] | None = None
    ) -> None:
        """Deactivate a run's Pydantic AI instrumentors, or every live one (deactivate)."""
        for instrumentor in list(
            self.pydantic_instrumentors if instrumentors is None else instrumentors
        ):
            self.pydantic_instrumentors.discard(instrumentor)
            safely(instrumentor.deactivate)

    def _v1_agent_start(self, span: Any, agent: Any) -> None:
        span.set_attribute(ATTR_SESSION_ID, _v1_session_id(agent))
        if model := _v1_model_name(agent):
            span.set_attribute(SpanAttributes.LLM_REQUEST_MODEL, model)
        if _content_allowed(self):
            span.set_attribute(
                SpanAttributes.TRACELOOP_ENTITY_INPUT, json_string({"task": agent.task})
            )

    def _v1_agent_end(self, span: Any, agent: Any, result: Any) -> None:
        if model := getattr(agent, "_model_name", None):
            span.set_attribute(SpanAttributes.LLM_REQUEST_MODEL, str(model))
        status = result.status
        is_successful = result.is_successful()
        output: dict[str, Any] = {
            "status": status,
            "is_done": result.is_done(),
            "is_successful": is_successful,
            "steps": result.steps,
            "duration_seconds": result.duration_s,
            "usage": result.usage,
            "cost_usd": result.cost_usd,
        }
        # browser-use's built-in judge (judge=True by default) grades the run.
        judgement = result.judgement
        if judgement is not None:
            output["judge_verdict"] = judgement.success
        content = _content_allowed(self)
        if content:
            output["final_result"] = result.final_result()
            if judgement is not None:
                output["judgement"] = judgement
            if errors := result.errors():
                output["errors"] = errors
        span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_OUTPUT, json_string(output))
        # 1.x returns provider, preflight and browser-start failures as status
        # 'error' instead of raising.
        if status == "error":
            set_error(
                span,
                "agent run failed",
                result.error,
                with_message=content,
                mask=_SCOPE.mask,
            )
        elif is_successful is False:
            span.set_status(Status(StatusCode.ERROR, "agent reported failure"))

    # -- step ----------------------------------------------------------------

    def wrap_step(self, original: Any) -> Any:
        runtime = self

        @wraps(original)
        async def step(agent: Any, *args: Any, **kwargs: Any) -> Any:
            if not runtime.active:
                return await original(agent, *args, **kwargs)
            history = getattr(agent, "history", None)
            before = len(getattr(history, "history", ()) or ())
            number = _non_negative_int(
                getattr(getattr(agent, "state", None), "n_steps", None)
            )
            with runtime.span(SPAN_STEP, LOG_TYPE_TASK) as span:
                if number is not None:
                    span.set_attribute(ATTR_STEP_NUMBER, number)
                _link_to_replay(
                    span, "step", f"step {number}" if number is not None else "step"
                )
                await _recording_call("ensure_started")
                result = await original(agent, *args, **kwargs)
                await _recording_call("drain")
                safely(lambda: runtime._step_end(span, agent, before))
                return result

        return step

    def _step_end(self, span: Any, agent: Any, before: int) -> None:
        items = agent.history.history
        if len(items) <= before:
            return  # the step failed before browser-use recorded it
        item = items[-1]
        state = item.state
        # browser-use catches step failures and records them as result errors.
        if item.result and all(result.error for result in item.result):
            set_error(
                span,
                "step failed",
                item.result[0].error,
                with_message=_content_allowed(self),
                mask=_SCOPE.mask,
            )
        if not _content_allowed(self):
            return  # URLs carry magic-link tokens and session ids in query strings
        if state.url:
            span.set_attribute(ATTR_PAGE_URL, state.url)
        if state.title:
            span.set_attribute(ATTR_PAGE_TITLE, state.title)
        span.set_attribute(
            SpanAttributes.TRACELOOP_ENTITY_INPUT,
            json_string({"url": state.url, "title": state.title}),
        )
        output: dict[str, Any] = {}
        model_output = item.model_output
        if model_output is not None:
            for field in (
                "thinking",
                "evaluation_previous_goal",
                "memory",
                "next_goal",
            ):
                if value := getattr(model_output, field, None):
                    output[field] = value
            output["actions"] = [
                jsonable(action) for action in getattr(model_output, "action", ()) or ()
            ]
        output["results"] = [_action_result(result) for result in item.result]
        if self.capture_screenshots and (screenshot := state.get_screenshot()):
            # A data-URI image part: Respan's ingest lifts it into media storage and
            # the log view renders it, so no separate upload API is needed.
            output["screenshot"] = {
                "type": "image_url",
                "image_url": {
                    "url": compact_image_data_url(f"data:image/png;base64,{screenshot}")
                },
            }
        span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_OUTPUT, json_string(output))

    # -- action --------------------------------------------------------------

    def wrap_act(self, original: Any) -> Any:
        runtime = self

        @wraps(original)
        async def act(tools: Any, action: Any, *args: Any, **kwargs: Any) -> Any:
            if not runtime.active:
                return await original(tools, action, *args, **kwargs)
            name, params = _action_call(action)
            # Drain before acting: a click or navigate replaces the document, and
            # whatever the page buffered since the last drain goes with it.
            await _recording_call("ensure_started")
            await _recording_call("drain")
            with runtime.span(name or SPAN_ACTION, LOG_TYPE_TOOL) as span:
                if name:
                    span.set_attribute(ATTR_ACTION_NAME, name)
                _link_to_replay(span, "tool", name or SPAN_ACTION)
                if _content_allowed(runtime):
                    # Params are captured before browser-use substitutes sensitive_data,
                    # so secrets stay as their <secret>name</secret> placeholders.
                    span.set_attribute(
                        SpanAttributes.TRACELOOP_ENTITY_INPUT, json_string(params)
                    )
                result = await original(tools, action, *args, **kwargs)
                safely(lambda: runtime._act_end(span, result))
                return result

        return act

    def _act_end(self, span: Any, result: Any) -> None:
        # browser-use returns action failures as ActionResult.error, not exceptions.
        if error := getattr(result, "error", None):
            set_error(
                span,
                "action error",
                error,
                with_message=_content_allowed(self),
                mask=_SCOPE.mask,
            )
        if _content_allowed(self):
            span.set_attribute(
                SpanAttributes.TRACELOOP_ENTITY_OUTPUT,
                json_string(_action_result(result)),
            )

    # -- session recording ----------------------------------------------------

    def wrap_close(self, original: Any) -> Any:
        @wraps(original)
        async def close(agent: Any, *args: Any, **kwargs: Any) -> Any:
            # Agent.run's finally closes (and usually kills) the browser: the last
            # drain has to happen first.
            await _recording_call("stop")
            return await original(agent, *args, **kwargs)

        return close

    def wrap_target_attached(self, original: Any) -> Any:
        @wraps(original)
        async def handle_target_attached(
            manager: Any, event: Any, *args: Any, **kwargs: Any
        ) -> Any:
            result = await original(manager, event, *args, **kwargs)
            try:
                await on_target_attached(manager, event)
            except Exception:
                logger.debug("session recording attach failed open", exc_info=True)
            return result

        return handle_target_attached

    # -- llm -----------------------------------------------------------------

    def wrap_register_llm(self, original: Any) -> Any:
        runtime = self

        @wraps(original)
        def register_llm(service: Any, llm: Any, *args: Any, **kwargs: Any) -> Any:
            if runtime.active and llm is not None:
                safely(lambda: runtime.patch_llm_class(type(llm)))
            result = original(service, llm, *args, **kwargs)
            if runtime.active and llm is not None:
                safely(lambda: runtime.wrap_llm_instance(llm))
            return result

        return register_llm

    def wrap_llm_instance(self, llm: Any) -> None:
        """Trace calls through the ainvoke browser-use stored on the instance.

        TokenCost replaces ``llm.ainvoke`` with a closure over whatever bound method
        existed when the model was first registered. A model registered before
        activation (or before a deactivate/reactivate) therefore never reaches the
        class patch; wrapping the instance attribute covers it, and _IN_LLM keeps
        the class patch from opening a second span when both are on the path.
        """
        current = llm.__dict__.get("ainvoke")
        if current is None or getattr(current, PATCH_MARKER, None) is self:
            return
        runtime = self

        @wraps(current)
        async def ainvoke(messages: Any, *args: Any, **kwargs: Any) -> Any:
            return await runtime.traced_llm_call(llm, current, messages, args, kwargs)

        setattr(ainvoke, PATCH_MARKER, self)
        # Pydantic-backed models reject plain setattr; browser-use patches the same way.
        object.__setattr__(llm, "ainvoke", ainvoke)

    def patch_llm_class(self, cls: type) -> None:
        # Patch the class that defines ainvoke, so subclasses share one wrapper.
        for owner in cls.__mro__:
            if "ainvoke" in owner.__dict__:
                if inspect.iscoroutinefunction(owner.__dict__["ainvoke"]):
                    self.patch(owner, "ainvoke", self.wrap_ainvoke)
                return

    def wrap_ainvoke(self, original: Any) -> Any:
        runtime = self

        @wraps(original)
        async def ainvoke(llm: Any, messages: Any, *args: Any, **kwargs: Any) -> Any:
            return await runtime.traced_llm_call(
                llm, partial(original, llm), messages, args, kwargs
            )

        return ainvoke

    async def traced_llm_call(
        self, llm: Any, call: Any, messages: Any, args: tuple, kwargs: dict
    ) -> Any:
        if not self.active or _IN_LLM.get():
            return await call(messages, *args, **kwargs)
        with self.span(SPAN_LLM, LOG_TYPE_CHAT) as span:
            safely(lambda: self._llm_start(span, llm, messages))
            _link_to_replay(span, "llm", getattr(llm, "model", None) or SPAN_LLM)
            in_llm = _IN_LLM.set(True)
            try:
                with suppress_provider_llm_spans():
                    response = await call(messages, *args, **kwargs)
            finally:
                _IN_LLM.reset(in_llm)
            safely(lambda: self._llm_end(span, llm, response))
            return response

    def _llm_start(self, span: Any, llm: Any, messages: Any) -> None:
        span.set_attribute(SpanAttributes.LLM_REQUEST_TYPE, "chat")
        if model := getattr(llm, "model", None):
            span.set_attribute(SpanAttributes.LLM_REQUEST_MODEL, str(model))
        if provider := getattr(llm, "provider", None):
            span.set_attribute(SpanAttributes.LLM_SYSTEM, str(provider))
        if not _content_allowed(self):
            return
        prompts = message_dicts(messages, keep_images=self.capture_screenshots)
        for index, message in enumerate(prompts):
            prefix = f"{SpanAttributes.LLM_PROMPTS}.{index}"
            span.set_attribute(f"{prefix}.role", str(message.get("role") or "user"))
            span.set_attribute(
                f"{prefix}.content", content_text(message.get("content"))
            )
            if tool_calls := message.get("tool_calls"):
                span.set_attribute(f"{prefix}.tool_calls", json_string(tool_calls))

    def _llm_end(self, span: Any, llm: Any, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is not None:
            prompt_tokens, total_tokens = usage.prompt_tokens, usage.total_tokens
            if _reports_anthropic_usage(llm):
                # browser-use's native Anthropic clients leave cache writes out of
                # prompt_tokens (and all cache tokens out of total_tokens). Respan
                # prices prompt_tokens as the full prompt minus both cache counts,
                # so without this cache-write calls are under-billed.
                prompt_tokens += usage.prompt_cache_creation_tokens or 0
                total_tokens = prompt_tokens + usage.completion_tokens
            for value, key in (
                (prompt_tokens, SpanAttributes.LLM_USAGE_PROMPT_TOKENS),
                (usage.completion_tokens, SpanAttributes.LLM_USAGE_COMPLETION_TOKENS),
                (total_tokens, SpanAttributes.LLM_USAGE_TOTAL_TOKENS),
                (
                    usage.prompt_cached_tokens,
                    SpanAttributes.LLM_USAGE_CACHE_READ_INPUT_TOKENS,
                ),
                (
                    usage.prompt_cache_creation_tokens,
                    SpanAttributes.LLM_USAGE_CACHE_CREATION_INPUT_TOKENS,
                ),
            ):
                if (count := _non_negative_int(value)) is not None:
                    span.set_attribute(key, count)
        if not _content_allowed(self):
            return
        completion = getattr(response, "completion", None)
        prefix = f"{SpanAttributes.LLM_COMPLETIONS}.0"
        span.set_attribute(f"{prefix}.role", "assistant")
        span.set_attribute(
            f"{prefix}.content",
            completion if isinstance(completion, str) else json_string(completion),
        )


def _reports_anthropic_usage(llm: Any) -> bool:
    return any(
        owner.__module__ in ANTHROPIC_USAGE_MODULES for owner in type(llm).__mro__
    )


def _action_call(action: Any) -> tuple[str | None, Any]:
    """An ActionModel holds exactly one set field: {action_name: params}."""
    dumped = action.model_dump(exclude_unset=True)
    for name, params in dumped.items():
        if params is not None:
            return name, params
    return None, dumped


def _action_result(result: Any) -> dict[str, Any]:
    data = jsonable(result)
    if not isinstance(data, dict):
        return {"result": data}
    # Inline attachment images are already in the step screenshot / LLM prompt.
    if images := data.pop("images", None):
        data["images"] = [image.get("name") for image in images]
    return data


class BrowserUseInstrumentor:
    """Trace browser-use agents: runs, steps, LLM calls and browser actions."""

    name = INSTRUMENTATION_NAME

    def __init__(
        self,
        *,
        capture_content: bool = True,
        capture_screenshots: bool = True,
        record_session: bool | None = None,
    ) -> None:
        """``record_session``: record each run with rrweb and link the replay from
        the agent span (``respan.metadata.session_replay_url``). Defaults to the
        ``RESPAN_RECORD_SESSION`` env var; never records with content capture off.
        browser-use 1.x runs are not recorded yet: they are traced without a replay."""
        self._capture_content = capture_content
        self._capture_screenshots = capture_screenshots
        self._record_session = is_session_recording_requested(record_session)
        self._runtime: _Runtime | None = None

    def activate(self) -> None:
        global _RUNTIME
        with _LOCK:
            if self._runtime is not None:
                return
            tracer = getattr(RespanTracer, "_instance", None)
            if tracer is not None and not getattr(tracer, "is_enabled", True):
                return
            if _RUNTIME is not None:
                if (
                    _RUNTIME.capture_content,
                    _RUNTIME.capture_screenshots,
                    _RUNTIME.record_session,
                ) != (
                    self._capture_content,
                    self._capture_screenshots,
                    self._record_session,
                ):
                    raise ValueError(
                        "browser-use instrumentation is already active with different settings"
                    )
                _RUNTIME.count += 1
                self._runtime = _RUNTIME
                return
            try:
                agent_module = importlib.import_module(AGENT_MODULE)
                # 0.x defines Agent.step; 1.x answers it only through an instance
                # __getattr__ that raises the "removed in 1.0" error.
                legacy = hasattr(agent_module.Agent, "step")
                if legacy:
                    tools_module = importlib.import_module(TOOLS_MODULE)
                    tokens_module = importlib.import_module(TOKENS_MODULE)
                    session_manager_module = importlib.import_module(
                        SESSION_MANAGER_MODULE
                    )
            except ImportError:
                logger.debug("browser-use is not installed; instrumentation skipped")
                return
            runtime = _Runtime(
                capture_content=self._capture_content,
                capture_screenshots=self._capture_screenshots,
                record_session=self._record_session,
            )
            try:
                if not legacy:
                    runtime.patcher.patch(
                        agent_module.Agent, "run", runtime.wrap_run_v1
                    )
                    runtime.patcher.patch(
                        agent_module.Agent, "_build", runtime.wrap_build_v1
                    )
                    if runtime.record_session:
                        logger.debug(
                            "session replay is not supported on browser-use 1.x; runs are "
                            "traced without a recording"
                        )
                else:
                    runtime.patcher.patch(agent_module.Agent, "run", runtime.wrap_run)
                    runtime.patcher.patch(
                        agent_module.Agent, "rerun_history", runtime.wrap_rerun
                    )
                    runtime.patcher.patch(agent_module.Agent, "step", runtime.wrap_step)
                    runtime.patcher.patch(tools_module.Tools, "act", runtime.wrap_act)
                    runtime.patcher.patch(
                        tokens_module.TokenCost,
                        "register_llm",
                        runtime.wrap_register_llm,
                    )
                    if runtime.record_session:
                        runtime.patcher.patch(
                            agent_module.Agent, "close", runtime.wrap_close
                        )
                        runtime.patcher.patch(
                            session_manager_module.SessionManager,
                            "_handle_target_attached",
                            runtime.wrap_target_attached,
                        )
            except Exception:
                runtime.patcher.restore()
                raise
            _RUNTIME = runtime
            self._runtime = runtime

    def deactivate(self) -> None:
        global _RUNTIME
        with _LOCK:
            runtime, self._runtime = self._runtime, None
            if runtime is None:
                return
            runtime.count -= 1
            if runtime.count:
                return
            runtime.active = False
            runtime.patcher.restore()
            runtime.release_pydantic_instrumentors()
            if _RUNTIME is runtime:
                _RUNTIME = None
