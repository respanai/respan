from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

from .answer import observation_from_answer
from .errors import SpanError
from .events import EventFired, SignalEvent, StateStarted, Verification
from .signals import Signal, signal_for
from .signals.verify import VerifierContext
from .timeline import SignalTimeline, Timeline

__all__ = ["FilterEngine"]


def _require_mapping(value: object) -> None:
    if not isinstance(value, Mapping):
        raise SpanError(
            "filters and per-question options must be mappings", code="invalid_config"
        )


def stream_filters(
    questions: Sequence[Mapping[str, Any]],
    filters: Mapping[str, Mapping[str, Any]] | None,
) -> FilterEngine:
    if filters is not None:
        _require_mapping(filters)
    configured = [q for q in questions if filters is not None and q["id"] in filters]
    return FilterEngine(configured, filters)


def _extract_min_conf(opts: Mapping[str, Any]) -> float | None:
    if "min_conf" in opts and "minConf" in opts:
        raise ValueError("duplicate min_conf")
    return opts.get("min_conf", opts.get("minConf"))


class FilterEngine:
    """Pure Python client-side 8-filter perception engine backed by :mod:`respan.span03.signals`.

    Runs :class:`StateSignal`, :class:`EventSignal`, :class:`CountSignal`, and
    :class:`LocationSignal` over incoming v2 ``FrameResult`` answers, maintaining live
    ``values`` and a :class:`~respan.span03.timeline.Timeline`.
    """

    def __init__(
        self,
        questions: Sequence[Mapping[str, Any]],
        filters: Mapping[str, Mapping[str, Any]] | None = None,
        *,
        timeline_max_seconds: float | None = 3600.0,
        gate_events: bool = True,
    ) -> None:
        if filters is not None:
            _require_mapping(filters)
        flt_map = filters or {}
        self._order: list[str] = []
        self._generation = 0
        self._signals: dict[str, Signal] = {}
        self._kinds: dict[str, str] = {}
        self._gate_events = gate_events
        self.timeline: Timeline = SignalTimeline(timeline_max_seconds, self._signals)

        _expected_signal_by_kind = {
            "yes_no": "state",
            "choice": "state",
            "moment": "event",
            "count": "count",
            "points": "location",
            "boxes": "location",
        }

        for q in questions:
            qid = str(q.get("id", "")).strip()
            if qid in self._signals:
                raise SpanError(f"duplicate question id {qid!r}", code="invalid_config")
            opts = flt_map.get(qid, {})
            _require_mapping(opts)
            declared_signal = opts.get("signal")
            try:
                options = dict(opts)
                options.pop("signal", None)
                options["min_conf"] = _extract_min_conf(opts)
                options.pop("minConf", None)
                signal = signal_for(q, **options)
            except (TypeError, ValueError, OverflowError) as exc:
                raise SpanError(str(exc), code="invalid_config") from exc

            kind = signal.kind
            if declared_signal is not None and declared_signal != _expected_signal_by_kind[kind]:
                raise SpanError(
                    f"signal {declared_signal!r} is incompatible with question type {kind!r}",
                    code="invalid_config",
                )
            self._order.append(qid)
            self._kinds[qid] = kind
            self._signals[qid] = signal

        for key in flt_map:
            if key not in self._signals:
                raise SpanError(
                    f"filter references unknown question id {key!r}", code="invalid_config"
                )

    @property
    def question_kinds(self) -> dict[str, str]:
        """Mapping of question id to canonical v2 question kind."""
        return dict(self._kinds)

    def signal(self, question_id: str) -> Signal:
        """Return the underlying :class:`Signal` for ``question_id``."""
        return self._signals[question_id]

    def process_result(self, frame_result: Mapping[str, Any]) -> list[SignalEvent]:
        """Feed one ``FrameResult`` dict through all matching signals and return emitted events."""
        t = float(frame_result.get("t", 0.0))
        raw_answers = frame_result.get("answers")
        answers: Sequence[Any] = (
            cast("Sequence[Any]", raw_answers)
            if isinstance(raw_answers, Sequence) and not isinstance(raw_answers, str | bytes)
            else ()
        )
        emitted: list[SignalEvent] = []
        for ans in answers:
            if isinstance(ans, Mapping):
                emitted.extend(self.process_answer(t, cast("Mapping[str, Any]", ans)))
        return emitted

    async def process_verified(
        self,
        frame_result: Mapping[str, Any],
        context: VerifierContext,
        _emit: Callable[[SignalEvent], None] | None = None,
    ) -> list[SignalEvent]:
        """Publish committed events in order, verifying each onset before delivery."""
        if not self._signals:
            return []
        generation = self._generation
        accepted: list[SignalEvent] = []

        def publish(event: SignalEvent) -> None:
            self.timeline.add_event(event)
            accepted.append(event)
            if _emit is not None:
                _emit(event)

        t = float(frame_result.get("t", 0))
        for answer in frame_result.get("answers") or ():
            if not isinstance(answer, Mapping):
                continue
            for event in self._observe(t, cast(Mapping[str, Any], answer)):
                if isinstance(event, StateStarted | EventFired):
                    signal = self.signal(event.name)
                    if self._gate_events and not signal.can_deliver(event.t):
                        continue
                    if signal.verifier is not None:
                        settle = signal.begin_verification(event)
                        try:
                            verdict = await signal.verifier(event, context)
                            if generation != self._generation:
                                return accepted
                            if (
                                not isinstance(cast(object, verdict), Verification)
                                or type(verdict.passed) is not bool
                            ):
                                raise TypeError("invalid verification result")
                        except asyncio.CancelledError:
                            settle("abort")
                            raise
                        except Exception as exc:
                            if generation != self._generation:
                                return accepted
                            if settle("abort") is None:
                                continue
                            raise SpanError(
                                f"verification failed for {event.name}: {exc}",
                                code="verification_error",
                            ) from exc
                        if signal.require_verification and not verdict.passed:
                            continue
                        prior = settle("commit")
                        if prior is None:
                            continue
                        for ended in prior:
                            publish(ended)
                        event = replace(event, verification=verdict)
                    if (self._gate_events or signal.require_verification) and not signal.admit(
                        event.t
                    ):
                        continue
                publish(event)
        return accepted

    def process_answer(self, t: float, answer: Mapping[str, Any]) -> list[SignalEvent]:
        signal = self._signals.get(str(answer.get("question", "")))
        if signal is not None and signal.verifier is not None:
            raise SpanError(
                "use await process_verified(result, context) with verified signals",
                code="invalid_config",
            )
        events = self._observe(t, answer)
        if signal is not None and self._gate_events:
            events = [event for event in events if signal.admit(event.t)]
        for event in events:
            self.timeline.add_event(event)
        return events

    def _observe(self, t: float, answer: Mapping[str, Any]) -> list[SignalEvent]:
        """Feed one v2 ``Answer`` dict at video time ``t`` into its signal."""
        qid = str(answer.get("question", ""))
        signal = self._signals.get(qid)
        if signal is None:
            return []

        obs = observation_from_answer(t, qid, signal.kind, answer)
        if obs is None:
            return []

        self.timeline.add_observation(obs)
        return signal.update(obs)

    def finish(self, reason: str = "stream_ended") -> list[SignalEvent]:
        """Close any active states and record their :class:`StateEnded` events."""
        self._generation += 1
        emitted: list[SignalEvent] = []
        for qid in self._order:
            for ev in self._signals[qid].finish(reason):
                self.timeline.add_event(ev)
                emitted.append(ev)
        return emitted

    @property
    def values(self) -> dict[str, Any]:
        """Snapshot of current filtered values per question id."""
        return {qid: self._signals[qid].current_value for qid in self._order}

    def timeline_text(self) -> str:
        """Render the :class:`Timeline` as compact human- and LLM-readable text."""
        return self.timeline.to_text()
